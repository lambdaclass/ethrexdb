# `ethrexdb` Roadmap

> **Mission:** Build an Ethereum-native, 4 KiB copy-on-write (CoW) + `io_uring` `O_DIRECT` live-state database in Rust for [`ethrex`](https://github.com/lambdaclass/ethrex) — eliminating LSM read/write amplification and background compaction storms on 32 GiB `SIGMA` nodes and scaling cleanly into the **Glamsterdam / Gigagas** era.

## Core Strategy: The Smart Shortcut
`ethrexdb` does **not** replace all of RocksDB. Instead, RocksDB remains responsible for cold/archival data (`HEADERS`, `BODIES`, `RECEIPTS`, `TRANSACTION_LOCATIONS`, `CODE`), while **`ethrexdb` exclusively owns live Ethereum state**:
- **Accounts** (packed 32-byte `keccak256(address)` keys + slim account encoding omitting empty storage root / empty code hash)
- **Storage Slots** (packed 64-byte `keccak256(address) || keccak256(slot)` keys + wipe-safe storage generations)
- **Path-Addressed Merkle Trie Nodes / Hashes** (co-located in 4 KiB CoW pages alongside flat state for single-read locality)

This eliminates ~50% of storage-engine surface area while delivering ~95% of the `SIGMA` (32 GiB / 6t), `UTILITY` (64+ GiB / 16t), and Gigagas performance upside.

---

## Target Module & LOC Budget (Reference: Nethermind Paprika ≈ 16–18k core LOC / 27–30k total LOC)

| Module | Phase 1 (v0.1 MVP Prototype) | Phase 2–3 (Mainnet Production) |
|---|---:|---:|
| 4 KiB page store + `io_uring` `O_DIRECT` + double-buffered atomic root commit | `~900` | `~2,000` |
| CoW page allocator + epoch-based free-list reclamation | `~500` | `~1,800` |
| Unified 4 KiB page format (packed flat acct/slot + inline nibble routing + splits) | `~1,500` | `~3,000` |
| Fixed-budget userspace page cache (S3-FIFO / Clock, zero OS page-cache thrash) | `~400` | `~1,000` |
| In-RAM `O(1)` reorg ring (`64–128` blocks) + lock-free MVCC read snapshots | `~400` | `~1,800` |
| Bulk snap-sync / fast sorted initial state importer | *(snapshot converter)* | `~1,500` |
| `ethrex` `Store` / `TrieDB` adapter + BAL / stateless witness hooks | `~800` | `~1,500` |
| **Core Rust Engine Total** | **`~4,500` LOC** | **`~12,600` LOC** |
| Crash/power-loss fault-injection + differential + reorg + parity test suites | `~1,500` | `~10,000` |
| **Grand Total** | **`~6,000` LOC** | **`~22,000–25,000` LOC** |

---

## Phased Delivery Plan

### Phase 1 — v0.1 MVP & Benchmark Proof *(Now → 3–4 Weeks)*
**Goal:** Ship a real, crash-safe, verifiable v0.1 engine in `lambdaclass/ethrexdb` and prove its cold `O_DIRECT` `MultiGet` and block-commit advantage head-to-head against RocksDB `#7872` (`8 KiB` SST + `r=8` + `HyperClock`) on `concrete-ci2`.

- [x] **Architecture Specification ([`ARCHITECTURE.md`](./ARCHITECTURE.md)):** Complete 4 KiB binary layouts, double-root CRC32C superblock, packed key/slim-account codecs, CoW page-split & epoch reclamation invariants, and `PageStore` / `Db` contracts.
- [x] **v0.1 Core Engine Implementation:**
  - [x] 4 KiB page format (`RootPage`, `BranchPage`, `DataPage`, `FreeListPage`) with CRC32C checksums.
  - [x] Double-buffered atomic root flip (`Page 0` / `Page 1`, strict `fdatasync` ordering, zero WAL).
  - [x] Epoch-based CoW page allocator & free-page reclamation (safe with active MVCC readers).
  - [x] Fixed-budget userspace page cache (S3-FIFO / Clock) immune to OS page-cache eviction.
  - [x] In-RAM `O(1)` reorg ring + wipe-safe storage generations (`SELFDESTRUCT` / recreate safety).
  - [x] `PageStore` backends: `PosixFileStore`, Linux `IoUringDirectStore` (`O_DIRECT` batched cross-page `read_pages`), and `FaultInjectingMemoryStore`.
- [x] **Day-1 Verification & Correctness Gates:**
  - [x] Randomized differential equivalence tests against reference `BTreeMap` state model (accounts, storage, zero-deletes, wipes/recreates, multi-block reorgs).
  - [x] Deterministic power-loss crash simulator dropping/reordering unsynced writes at every commit boundary and asserting exact recovery to `gen` or `gen - 1`.
  - [x] Zero-leak page accounting invariant (`reachable_pages + free_pages + retired_pages == allocated_pages`).
- [x] **Head-to-Head Micro & Macro Benchmarks (v0.2):**
  - [x] Built-in `MultiGet-64` / `MultiGet-256` (cold `O_DIRECT`, constrained cache, warm) and `BlockCommit` (500–2,000 mutated slots/block) benchmark suite.
  - [x] Streaming sorted bottom-up bulk loader (`src/bulk.rs`, `~86.3–89.2%` fill, `1.50M rows/s`) + `ethrex` `StateView` / `TrieDB` / `AccountUpdate` adapter (`src/ethrex_adapter.rs`).
  - [x] Head-to-head 2M-row NVMe benchmark + 128-block real mainnet gas/tx profile (`26539878..=26540005`) vs RocksDB `#7872` (`8 KiB` + `r=8` + `HyperClock 8K` + `io_uring`): **`-27.3%` avg / `-33.3%` p99 (`-26.8%` avg / `-41.4%` p99 on `45M+`)** under `16 MiB` constrained RAM.
  - [x] **v0.3 Async Background Checkpoint Worker (`src/db.rs`, `tests/async_ckpt.rs`):** Off-critical-path 4-step CoW checkpoint worker with configurable `checkpoint_lag`, bounded backpressure, mid-I/O rollback-safe rebasing, zero-rescan cached page routing, clean `shutdown()`/`Drop`, and two-round `gpt-6.2-astra` `xhigh` concurrency audit — slashing `BlockCommit` critical-path p50 **`37.5×–38.1×`** (`11.3–40.7 ms` → **`0.30–1.07 ms`**) while boosting sustained durable block rate **`1.82×–1.95×`** and cutting write amplification **`-35%` to `-44%`**.
- [x] **Unprivileged ethPandaOps Performance Stack (standard `ext4`/`xfs`/`btrfs` files — zero raw devices or root privileges):**
  - [x] **Per-thread `io_uring` zero-copy rings (`src/io/uring.rs`):** Dedicated per-thread slots (`SINGLE_ISSUER | COOP_TASKRUN | DEFER_TASKRUN` with graceful older-kernel fallback), registered fixed file (`register_files` / `Fixed(0)`), registered fixed page buffer (`register_buffers` / `ReadFixed` / `WriteFixed` with `RLIMIT_MEMLOCK` fallback), ascending contiguous run coalescing (up to `64 KiB`), and adaptive chunked `fallocate` extent preallocation (`src/io/posix.rs`).
  - [x] **Zero-copy, read-mostly `S3FifoPageCache` (`src/cache.rs`), O(1) verified-cached page views & raw-byte suffix search (`src/page.rs`), and zero-allocation `multi_get_with` (`src/tree.rs`, `src/io/`):** `Arc<AlignedPage>` returned directly from `ReadBatch` (eliminating the `Box -> Arc` 4 KiB double-copy), 64-shard `RwLock` + saturated `AtomicU8` frequency counters, fast integer hasher, `KvPageView::from_verified_cached_checked` skipping redundant CRC32C/O(n) re-scans, raw packed-byte suffix binary search, flat sorted frontier with zero-`Vec<u8>` inline decoding, and parallel CoW page encoding/CRC32C (`std::thread::scope`).
  - [x] **Two-tier `SIGMA`/`UTILITY` RAM layout (`src/cache.rs`, `src/row_cache.rs`, `src/db.rs`):** Pinned upper-tree `BranchPage` protection (`level >= 1` immune to cold leaf scans while 100% of unused upper capacity serves leaves) + compact MVCC-safe, wipe-safe decoded `HotRowCache` (~32–40× denser than 4 KiB pages) + ultra-compact `OwnerGen` (`AccountHash -> Option<u64>`, ~56 B/contract) table eliminating extra `flat_account` leaf fetches on cold storage lookups (`+71.8%` throughput / `-46.3%` p50 on 80% hot-set within the same 8 MiB budget; `2.01×` faster 1t warm and `3.86M keys/s` at 16t).
  - [x] **Zero-decoding coalesced `prefetch` API (`src/tree.rs`, `src/db.rs`, `src/ethrex_adapter.rs`):** `ReadSnapshot::prefetch_{accounts,storage,trie_nodes,mixed}` and `EthrexStateView::prefetch_block_access_hints` ready for pre-BAL speculative parallel tx warming today and EIP-7928 BAL post-fork.
- [x] **Phase-1 Exit Gate (v0.3 Part B live `ethrex` integration):** Wired opt-in hybrid `EthrexDbHybridBackend` + `RocksDB -> ethrexdb` real-mainnet closure extractor (`1,624,073` rows, `H = 4`) in an isolated `ethrex` prototype and proved **`128/128` bit-identical real mainnet block hashes & state roots** (`26539878..=26540005`) across 40/40 dead-idle runs (`ccd16`, `mask6t`, `cold_mask6t`) on `AMD Ryzen 9 7950X3D` + Micron 7450 NVMe (`+1.4%` warm `all128`, `-3.3%` to `-9.2%` `merkle drain`, `-1.3%` to `-19.6%` `store`, `-21.4%` cold Peak RSS vs RocksDB `#7872`).

---

### Phase 2 — Mainnet Hardening & Live Shadow Node *(Months 2–4)*
**Goal:** Harden all 5 database failure modes (crash safety, page defragmentation, concurrent RPC readers, bulk snap-sync, and consensus edge cases) under real 24/7 live traffic.

- [x] **Format v2 — Unified Inline-Merkle 4 KiB Pages + Mainnet-Scale & Gigagas Engine (Milestones 2–6, `src/merkle_v2.rs`, `src/ring.rs`, `src/diff.rs`, `src/db.rs`, `src/tree.rs`, `src/page.rs`, `src/io/uring.rs`, `src/ethrex_adapter.rs`, `src/bin/ethrexdb-verify.rs`, `tests/merkle_v2.rs`, `tests/adapter.rs`, `tests/sigkill_crash.rs`):** Cleanly versioned `FORMAT_MAJOR_V2 = 2` eliminating separate `StateTrieNodes` and `StorageTrieNodes` RLP tables completely (`3.50×` smaller live state / `-71.4%` vs L6 RocksDB, `128/128` bit-identical mainnet Yellow Paper roots across 3,584 blocks on `stabileo-ci1`) via ~38 B monoidal `SubtreeSummary` anchors (`Tag 4`/`Tag 5`), recursive inline-16 `SplitBranch16` (`Arc`-shared child summaries at threshold `20`, zero sibling anchor disk reads through `D = 6` for 300M-account mainnet), O(log N) indexed `CommitOverlay` + L1 zero-hash `5.1 KiB` `OverlayBloom` (`~1.5 ns` 16-layer `SLOAD` bypass) + checkpoint `HotRowCache` write-through, in-RAM `V2StateAnchorCache` dirty-only zero-clone ancestor bubbling, persistent 100%-safe `V2WorkerPool`, full `V2BlockCommitSession` exec/merkle overlap (`prefetch_touched` + `submit_storage_deltas` + `submit_account_deltas` + `submit_contract_update` + Condvar `finish` O(1) reuse), single-pass `O(1/4096)` streaming bulk loader (`bulk_load_v2_streaming`), constant-RAM streaming verifier & cursor (`visit_durable_entries_streaming` / `verify_inline_merkle_v2`), deep-split-aware `D = 3..=6` co-located `prefetch_ranges` + buffered 1-page `pread` fast path + `64/4` `io_uring` defaults + coalesced cold `OwnerGen` misses, O(1) split-chain Yellow Paper `eth_getProof` (`get_proof_v2` + `verify_mpt_proof`, `2.6×` faster live proof throughput), first-class `EthrexStateStore` Format v2 adapter, background auto-compaction (`set_auto_compact_policy`), Gigagas stress bench (`67.4 blks/s` / `67.4k` merkleized writes/s + `1.22–1.31M` concurrent reader ops/s + `8.4–8.9k` live verified proofs; `1.33 ms` p50 at `50k/200k` and `5.21 ms` p50 at `360k/360k` `lag=16`), and real OS `SIGKILL` recovery (`54/54` release tests passing).
- [x] **Bulk Snap-Sync / State Loader (`src/bulk.rs`):** Streaming sorted bottom-up 4 KiB page builder (`O(height)` RAM, `~86–89%` fill, `1.50M rows/s`, full v1 codec + owner/incarnation + root-hash validation).
- [x] **Online Page Compaction, Defragmentation & Crash-Safe Tail Shrink (`src/tree.rs`, `src/alloc.rs`, `src/db.rs`, `src/io/`):** `Database::compact_underfilled_pages` merges underfilled sibling leaves, relocates stranded high-`PageId` tail pages into low free holes while preserving active overlays and MVCC snapshots, and shrinks the physical file via `PageStore::truncate_len` once both alternating root slots and all live snapshots advance past the old high-water mark.
- [x] **Zero-Alloc `TrieDB`/MPT Reads, Buffered `io_uring`, Lazy Caches, O(1) Prefix Jump Table & Native Direct Typed Reads (`src/io/uring.rs`, `src/page.rs`, `src/cache.rs`, `src/row_cache.rs`, `src/tree.rs`, `src/codec.rs`, `src/diff.rs`, `src/db.rs`, `src/ethrex_adapter.rs`):** Added buffered `io_uring` (`open_buffered` / `direct_io: bool`, **`14.0×` faster** than sync `Posix` on cold `DONTNEED` `MultiGet-64`), demand-growing lazy `S3FifoPageCache` & `HotRowCache` (`25.2 MiB` RSS with `512 MiB` configured cap), lock-free O(1) 16-bit `PrefixJumpTable` (**`6.21M keys/s`** at 16t, `+60.9%`), native zero-RLP `get_account_direct`/`get_storage_direct` (`73 ns/op`, `13.65M ops/s`), stack-only `tree::point_get_with`, `NodeValue::decode_rlp_fast`, and `ParsedBranch` L1 routing.
- [x] **Concurrent Lock-Free MVCC Snapshots & On-Demand `eth_getProof`:** Verified 16-thread concurrent `get_account_direct` / `get_storage_direct` / `get_proof_v2` isolation against active async `commit_flat_v2` + background checkpoints without stalling block commits (`tests/merkle_v2.rs`, `tests/async_ckpt.rs`).
- [ ] **Adversarial Verification:**
  - [x] Real OS-level `SIGKILL` (`kill -9`) crash-recovery harness (`tests/sigkill_crash.rs`) across `PosixFileStore`, Linux `IoUringDirectStore` (`O_DIRECT`), and Format v2 Inline-Merkle (`uring-buffered`) with full state, Yellow Paper inline-Merkle, proof, and `[2, next_id)` allocator verification.
  - [ ] `dm-flakey` kernel block-layer power-loss loop harness.
  - [ ] Full Hive / Ethereum Execution Spec Test (EEST) + `Storage integrity checker` + BAL / stateless witness parity.
- [ ] **24/7 Live Shadow Nodes:** Run opt-in `--storage-backend ethrexdb` on Hoodi and live mainnet `SIGMA` (32 GiB / 6t) and `UTILITY` (64+ GiB / 16t) nodes, tracking `avg/p50/p95/p99`, RSS, disk growth, and zero corruption.

---

### Phase 3 — Production Default & Glamsterdam / Gigagas Scale *(Months 4–6+)*
**Goal:** Graduate `ethrexdb` to production-ready default for `ethrex` L1 & L2 nodes.

- [ ] **Multi-Month Zero-Corruption Soak:** Verified zero disk creep, zero RSS creep, and clean restart/recovery across upgrades on both `amd64` and `arm64`.
- [ ] **Zero-Downtime Tooling:** Online checkpoint/backup, DB version migration, and [x] `ethrexdb-verify` offline integrity scrubber CLI (`src/bin/ethrexdb-verify.rs`).
- [ ] **Glamsterdam / BAL & Gigagas Tuning:** Parallel BAL-driven multi-page `io_uring` prefetch + lock-free parallel state-root commits targeting `100–1000 Mgas/s` sustained throughput with flat `p99` latency.

---

## Expected Performance Trajectory

| Target | Tuned RocksDB (`8 KB` + packed keys + leaf recon) | `ethrexdb` (Production) |
|---|---|---|
| **Warm `UTILITY` (16t, 64+ GiB)** | `~11.5–13.5 ms` | **`~10–12 ms`** (`-5% to -15%`, flatter `p99`) |
| **32 GiB `SIGMA` (6t)** | `~15.5–18.5 ms` | **`~11–14 ms`** (`-25% to -40%`, `45M+` `-40% to -60%`, zero compaction storms) |
| **Disk / RAM Footprint** | Separate `FLATKV` + `TRIE_NODES` + LSM space amp | **`40–60%` smaller**, fixed userspace cache budget |
| **Gigagas Sustained Throughput** | LSM write/compaction amplification wall | **`2–4×` higher** sustained throughput & NVMe endurance |
