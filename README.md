# `ethrexdb`

[![Formal Verification, VOPR & CI](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml/badge.svg)](https://github.com/lambdaclass/ethrexdb/actions/workflows/formal-verify.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)
[![Rust 2024](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)

An Ethereum-native, **4 KiB copy-on-write (CoW) + Linux `io_uring` `O_DIRECT`** live-state database written in pure Rust for [`ethrex`](https://github.com/lambdaclass/ethrex).

**0.5.0** adds [deeper storage Merkle reuse and parallel hashing](./docs/merkle-skew.md) without requiring a Block-Level Access List. See the [changelog](./CHANGELOG.md) for the two new telemetry fields and the [prepared reads guide](./docs/prepared-reads.md) for the 0.4.0 API. The mainnet measurements below are from M58 and predate both releases.

> **Why build a purpose-built Ethereum state DB?**
> General-purpose LSM engines store Ethereum flat state and Merkle Patricia Trie (MPT) nodes across separate column families with heavy compaction, space amplification (`470+ GiB`), and tail-latency spikes (`270–530 ms` p99). `ethrexdb` co-designs the 4 KiB NVMe page format, inline Merkle anchors, empty-slot filters, bytecode slab, and 1-hop leaf index specifically for Ethereum's access patterns — cutting live Ethereum Mainnet state to **`148.29 GiB` (`3.17×` smaller than RocksDB)** with **`4.8×–6.5×` lower tail latency** and **`-40%` to `-44%` lower RAM**, while maintaining **100% bit-identical Ethereum Yellow Paper `state_root`s and `eth_getProof`s**.

---

## 496 GiB Ethereum Mainnet Highlights (`435.64M` Accounts, `1.703B` Storage Slots)

Measured end-to-end replaying **128 real Ethereum Mainnet blocks (`26539878..=26540005`, `128/128` bit-identical block hashes & canonical `state_root`s)** on identical `ethrex@a44c747c` (`concrete-ci2`, NVMe, serialized `AB/BA` pairs):

| Metric (496 GiB Real Ethereum Mainnet) | `12 GiB` RocksDB (`io_uring`) | **`ethrexdb` Format v6 + M58** | Delta |
|---|---:|---:|---|
| **Live State Disk Size** | `470.11 GiB` | **`148.29 GiB`** *(+`401 MiB` `.lidx`, `67 MiB` `.sflt`)* | **`3.17×` smaller (`-68.5%`)** |
| **Warm `16c` Steady Mean** *(4 GiB vs 12 GiB)* | `13.79 ms` | **`13.41 ms`** (`e=9.40 vs 10.00 ms`) | **`-0.38 ms` (`-2.8%`) WIN!** |
| **Warm `16c` `all128` Mean** | `34.20 ms` | **`28.83 ms`** | **`-5.37 ms` (`-15.7%`) WIN!** |
| **Warm `16c` `all128` p99** | `272.40 ms` | **`42.18 ms`** | **`6.46×` lower tail!** |
| **Warm `16c` Peak RSS** | `10.33 GiB` | **`9.10 GiB`** | **`-1.23 GiB` (`-11.9%`) less RAM** |
| **Cold `6c` Steady Mean** *(1 GiB `O_DIRECT` vs 12 GiB buf)* | `35.53 ms` | **`34.86 ms`** *(tel `33.75 ms`, drain `7.00 vs 8.67 ms`)* | **`-0.67 ms` (`-1.9%`) WIN!** |
| **Cold `6c` `all128` Mean** | `66.46 ms` | **`53.77 ms`** *(tel `52.70 ms`)* | **`-12.69 ms` (`-19.1%`) WIN!** |
| **Cold `6c` `all128` p99** | `507.85 ms` | **`136.97 ms`** *(r2 `106.81 ms`)* | **`3.71×` lower tail!** |
| **Cold `6c` Peak RSS** | `10.27 GiB` | **`6.42 GiB`** | **`-3.85 GiB` (`-37.5%`) less RAM** |

> **9/9 clean sweep vs `12 GiB` RocksDB `a44c747c`** across warm steady, warm `all128`, warm `p99`, warm RSS, cold steady, cold `all128`, cold `p99`, cold RSS, and disk size — with zero disk-format changes. Full chronological benchmark history across all 58 milestones is tracked in [`docs/logs/EXPERIMENT_LOG.md`](./docs/logs/EXPERIMENT_LOG.md) and [`CHANGELOG.md`](./CHANGELOG.md).

---

## Architecture Overview

`ethrexdb` owns **live Ethereum state** (accounts, storage slots, inline MPT anchors, and contract bytecode via `CodeSlab`), leaving append-only historical/archival tables (`HEADERS`, `BODIES`, `RECEIPTS`, `TRANSACTION_LOCATIONS`) on cold storage.

### On-Disk Format (Format v6)
- **Dual-Tree Atomic CoW `RootPage` (`src/page.rs`, `src/db.rs`):** Alternating CRC32C-checksummed superblocks (`Page 0` / `Page 1`, `generation % 2`, zero WAL) atomically committing two B+ trees:
  - `physical_root`: pure flat accounts (`SlimAccount`), storage slots (with 64-bit `SELFDESTRUCT`+recreate `storage_generation` tokens), and co-located leaf-level `SplitBranch16` anchors (`is_leaf_split()`).
  - `merkle_root`: compact upper-level adaptive MPT subtree summaries (`D = 0..=7`, only **`2.37 GiB`** for the entire 496 GiB Ethereum Mainnet!).
- **Compressed 4 KiB `DataV5` Leaf Pages (`src/page.rs`):** Per-page Owner Dictionary deduplicating repeated 32-byte `AccountHash` prefixes across storage rows, 4-byte tightly packed directory slots, 0-byte `storage_generation == 1` elision + canonical LEB128 varints, and trailing-zero `U256` trimming with zero-allocation stack reads (`148.29 GiB` for the entire 496 GiB Ethereum Mainnet live state, beating `12 GiB` RocksDB on warm steady `13.20 vs 13.52 ms`).
- **256-Way `FanOutPage` + Compact `BranchV3` (`src/page.rs`, `src/tree.rs`):** Shallow `H = 5` tree over `2.16B+` mainnet rows (`38.0M` leaf pages @ `~86%` fill, `253k` `L1` branches).

### Hot-Path Storage, Caching & Sidecars
- **1-Hop Compact `.lidx` Leaf Directory (`src/leaf_dir.rs`, `ethrexdb-lidx`):** Optional `8 B/leaf` directory (`400.57 MiB` RAM for all `38.0M` Mainnet leaves, built strictly from `L1` branches in **`0.75 s`** with zero `L0` leaf reads) with persistent 2-level CoW `RetiredLeafSet` bitmaps and strict live-leaf interior verification — cutting cold `SLOAD`/`get_account` NVMe hops from 2–3 down to **1 single 4 KiB read**.
- **L3-Resident Empty-Slot Ribbon Filter (`.sflt`, `src/storage_filter.rs`, `ethrexdb-filter`):** Lock-free `64 MiB` L3-Hot Ribbon filter trained on top empty-SLOAD mainnet contracts, rejecting absent `SLOAD`s in `~10–14 ns` with 0% false negatives and zero NVMe I/O.
- **Append-Only Bytecode `CodeSlab` (`.code` + `.cidx`, `src/code_slab.rs`):** Zero-copy CRC32C-verified bytecode slab with 16-shard SIEVE cache and sharded index.
- **Bf-Tree Authenticated Mini-Buckets (`src/hot_subtree_cache.rs`):** 64-shard SIEVE `HotStorageBucketCache` + `HotStateBucketCache` caching `548 B` `Copy` `StorageBucketAuth` (`[MptChildRef; 16]`) with O(1) epoch-seqlock MVCC invalidation and equal-RAM auto-tiering (`0 B` on `< 2 GiB` cold nodes).
- **Fixed-Budget `S3FifoPageCache` + `PrefixJumpTable` (`src/cache.rs`, `src/tree.rs`):** Sharded S3-FIFO with lock-free `UpperTreePinSnapshot`, `Clock-LRU` pinned `merkle_root` leaves, and pointer-swizzled `L2`/`L3` jump table.
- **Inline Streaming Merkleization (`src/merkle_v2.rs`, `src/keccak_simd.rs`):** Persistent `V2WorkerPool` with LPT work-stealing, 4-shard `V2SessionActor`, Wave-1 `t = 2 ms` `V2SessionPrefetchHandle` + idle-slot `prewarm_merkle_working_set`, and **`#![forbid(unsafe_code)]` AVX-512VL 1/2/4/8-lane / AVX2 4-lane Keccak-256** (`pulp`).
- **Lock-Free MVCC, `O(1)` Reorg Ring & Async Checkpointing (`src/ring.rs`, `src/db.rs`, `src/alloc.rs`):** `ArcSwap<Published>` snapshots, O(1) prefix-indexed `CommitOverlay` ring (`accounts_d2_offsets` + `AccountStorageSorted` + `OverlayBloom`), `O(1)` amortized `EpochAllocator`, online compaction + MVCC-safe tail truncation, and `nice +19` Core-0-yielding background `CheckpointActor`.
- **Pluggable `PageStore` Backends (`src/io/`):** Linux `io_uring` `O_DIRECT` / buffered (`src/io/uring.rs`), portable POSIX (`src/io/posix.rs`), and deterministic torn-write / `ENOSPC` / `EIO` fault injector (`src/io/fault.rs`).

---

## Safety, Formal Verification & Testing Posture

`ethrexdb` follows a **TigerBeetle / FoundationDB-inspired verification discipline**:

- **Memory Safety:** `#![deny(unsafe_code)]` at crate root, `#![forbid(unsafe_code)]` across all core modules (`key`, `codec`, `page`, `tree`, `bulk`, `leaf_dir`, `hot_subtree_cache`, `keccak_simd`, `merkle_v2`, `storage_filter`, `code_slab`, `ethrex_adapter`, `alloc`, `cache`, `ring`, `diff`, `db`, `io/posix`, `io/fault`), with minimal audited `unsafe` confined strictly to `src/io/uring.rs` — **enforced in CI**.
- **7 Formal TLA+ Specifications Verified by TLC in CI (`specs/*.tla` — `2.99M` generated / `480,633` distinct states, 26 safety invariants + temporal liveness):**
  - `DoubleRootAndEpochAlloc.tla` — 4-step double-buffered `RootPage` commit & epoch page reclamation under power loss.
  - `AsyncCheckpointAndReorg.tla` — background `CheckpointActor` rebasing, backpressure, and `O(1)` rollback safety.
  - `CompactionAndTailTruncate.tla` — online page relocation and MVCC-safe physical file tail truncation.
  - `FormatV4DualTreeCommit.tla` — atomic `physical_root` + `merkle_root` CoW root flips & post-crash quarantine.
  - `StorageFilterAndWipeCoherence.tla` — `.sflt` release-before-publish, `HotRowCache` seqlock, and `SELFDESTRUCT` incarnation monotonicity.
  - `CodeSlabCrashRecovery.tla` — torn-tail bytecode slab & atomic `.cidx` recovery.
  - `LeafDirAndHotBucketCoherence.tla` — 1-hop `.lidx` `LiveLeafInteriorTheorem`, MVCC `RetiredLeafSet`, and `Hot{Storage,State}BucketCache` epoch-seqlock coherence (`376,546` distinct states + temporal liveness `AlwaysEventuallyQuiescent`, exact bijection with Rust BFS).
- **Deterministic Swarm VOPR (`ethrexdb-sim`, `src/sim.rs`):** Multi-format (`v1`–`v6`) randomized simulation injecting commits, sessions, aborts, multi-block reorgs, async checkpoints, online compaction, offline outages, `ENOSPC`/`EIO` faults, 512-byte sector-tear power-loss crashes, bitrot, live `.sflt`/`.lidx` checks, and full Yellow Paper `state_root` + `eth_getProof` verification (`240/240` all-format + `100/100` deep async v6 soak PASS).
- **283+ Release Tests + Un-Bypassable Model–Implementation Drift Guard:** Including `tests/soundness_drift_guard.rs` (compile-time exhaustive enum/struct/fingerprint locks, bidirectional TLA+ `.tla`/`.cfg`/BFS/refinement registry lock, and comment-stripped protocol-ordering anchors), Format v1–v6, 1-hop `.lidx` + M58 `DeltaLeafOverlay`, TLA+ BFS Rust model checkers, 7/7 live refinement trace validators, `loom` concurrency checks, Jepsen-style crash loops, adversarial `DataV5`/`.lidx` corruption fail-closed tests, and multi-process real `SIGKILL` (`kill -9`) recovery tests.

---

## Quickstart

```bash
# Lint across library, binaries, examples, and tests (0 warnings)
cargo clippy --all-targets -- -D warnings

# Run the full release test suite (257 tests across all suites)
cargo test --release

# Run all-format deterministic async Swarm VOPR (v1..v6 + .lidx + .sflt)
cargo run --release --bin ethrexdb-sim -- \
  --format all --seeds 40 --steps 80 --async-ckpt --quiet
```

### CLI Tools

| Binary | Purpose |
|---|---|
| `ethrexdb-sim` | Deterministic Swarm VOPR fault-injection & crash simulator (`--format v1..v6\|all`) |
| `ethrexdb-bench` | Real-disk `io_uring` / POSIX micro & block-commit benchmark suite |
| `ethrexdb-migrate` | Streaming zero-sort DB format conversion & bulk loader |
| `ethrexdb-verify` | Parallel structural, CRC32C, allocator `[2, next_id)`, and Yellow Paper `state_root` verifier |
| `ethrexdb-filter` | Parallel 4,096-sub-shard L3-Hot / AllStorage Ribbon `.sflt` builder |
| `ethrexdb-lidx` | Fast offline read-only 1-hop `.lidx` Leaf Directory builder & verifier (`L1`-only, `< 1 s` on Mainnet) |
| `ethrexdb-snapshot` | Snapshot inspection & export utility |

---

## Documentation

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Binary page formats, CoW tree/split algorithms, crash-safety proofs, and crate specification.
- [`ROADMAP.md`](./ROADMAP.md) — [Ranked performance experiments and papers](./ROADMAP.md#performance-priorities-for-full-nodes), verification and rollout.
- [`CHANGELOG.md`](./CHANGELOG.md) — Detailed milestone-by-milestone engineering changelog.
- [`docs/state-branches.md`](./docs/state-branches.md) — Experimental private in-memory state branches for candidate roots, proofs, and replay benchmarking.
- [`docs/logs/EXPERIMENT_LOG.md`](./docs/logs/EXPERIMENT_LOG.md) — Full 496 GiB Mainnet benchmark & profiling ledger (including dead-ends and reverts).

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](./LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](./LICENSE-MIT))

at your option.
