# Changelog

All notable changes to `ethrexdb` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — Phase 2 Hardening, Online Compaction, `ParsedBranch` & Real `SIGKILL` Harness

### Fixed
- **S3-FIFO Premature Eviction Below 100% Occupancy (`src/cache.rs`, `tests/perf_stack.rs`):**
  - Fixed leaf admission in `Shard::insert` to consume all `free_slots` before triggering `evict_small`, and updated `evict_small` to return an evicted `main` slot immediately rather than double-evicting while free capacity remains. Previously, first-touch cold pages were evicted into `ghost` as soon as `small` hit 10% of cache capacity (leaving up to 90% of `free_slots` empty on first pass, hurting `O_DIRECT` warmup on `ccd16` and `cold_mask6t`).
  - Improved 1-thread `MultiGet-64` (`64 MiB` cache, 500k rows) p50 `386.2 µs` → **`298.0 µs` (-22.8%)**, `160.4k` → **`176.5k keys/s`**, and 160k `PointGet` (`80%` hot) to **`14.54 ms` (`91 ns/op`, `11.00M ops/s`, `6.3×` faster)** / `trie_db_get_with` **`21.44 ms` (`134 ns/op`, `7.46M ops/s`, `5.1×` faster)**.

### Added
- **Milestone 4 — Cold-Mainnet & Gigagas Performance, Constant-RAM Streaming Verification, `ethrex` Format v2 Direct Adapter & `stabileo-ci1` Tuning (`src/io/uring.rs`, `src/page.rs`, `src/tree.rs`, `src/db.rs`, `src/ethrex_adapter.rs`, `src/bin/ethrexdb-bench.rs`, `tests/merkle_v2.rs`, `tests/adapter.rs`):**
  - **Warm 1-Page Buffered `pread` Fast Path (`src/io/uring.rs`):** Added direct `read_at` (`pread`) fast path inside `IoUringDirectStore::read_pages` when `!self.direct_io && ids.len() == 1` (skipping `io_uring_enter`, fixed-buffer copy, and lazy per-thread ring creation for warm 1-page lookups while keeping batched `io_uring` `ReadFixed` for `len() >= 2` and all `O_DIRECT` reads — combining POSIX's fastest warm latency with `uring-buffered`'s `-17.6%` cold batched `p99` win!).
  - **Right-Sized `ethrex` Ring Defaults (`RECOMMENDED_ETHREX_QUEUE_DEPTH = 64`, `RECOMMENDED_ETHREX_WORKERS = 4`):** Wired directly into `EthrexStateStore::{open_buffered_path, create_v2_buffered_path, bulk_load_v2_streaming_path}` to save `~120–248 MiB` Peak RSS across `ethrex`'s ~60 worker threads with zero throughput loss.
  - **Coalesced Cold `OwnerGen` Misses + Parallel Batch Sharding (`src/db.rs`, `src/ethrex_adapter.rs`):** Cold `OwnerGen` misses in `ReadSnapshot::storage` now coalesce `[FlatAccount(a), FlatStorage(a, s)]` into ONE `multi_get_with_jump` traversal (1 co-located page read on Format v2 small contracts, or 1 batched `io_uring_enter` round across 2 pages!), and `EthrexStateView::{account_states_batch, storage_slots_batch}` parallel-shard batches `> 16` keys across up to 4 threads.
  - **Unified Co-Located Block Prefetch, Parallel Storage-Root Hashing, Batched Sibling Anchors & Zero-`BTreeMap` Sorted Merges (`src/page.rs`, `src/tree.rs`, `src/db.rs`):**
    - Added O(log n) `ParsedBranch::overlapping_children`, `KvPageView::lower_bound`, `tree::scan_range_with_jump`, and `tree::prefetch_ranges` (with parallel CRC32C page verification).
    - Upgraded `build_v2_inline_merkle_overlay` with single-wave co-located `D = 3` bucket prefetch, parallel per-contract storage merkleization (`std::thread::scope`), batched sibling `Tag 4`/`Tag 5` anchor lookups (`multi_get_with_jump`), zero-`BTreeMap` `merge_sorted_kv`, and post-checkpoint dirty leaf pre-admission (up to 256 hot CoW `DataPage`s).
  - **Constant-RAM (`O(height)`) Streaming B+ Tree Cursor & Verifier (`tree::visit_all_entries_streaming`, `Database::visit_durable_entries_streaming`, `Database::verify_inline_merkle_v2`):** Rewrote `verify_inline_merkle_v2` on a 64-page read-ahead streaming cursor (~1–8 MiB RAM even on a 500 GB mainnet DB!), cutting verification time **`4.6–5.3×`** (`826 ms → 162.9–181.5 ms`) and slashing benchmark Peak RSS **`-49%`** (`231 → 117.6 MiB`)!
  - **First-Class Format v2 `EthrexStateStore` Adapter (`src/ethrex_adapter.rs`):** Added `apply_account_updates_v2`, `build_flat_block_update_from_account_updates`, `EthrexStateView::{get_proof_v2, get_proof_v2_hashed}`, `open_buffered_path`, `create_v2_buffered_path`, `bulk_load_v2_streaming_path`, `verify_inline_merkle_v2`, and `set_auto_compact_policy`.
  - **Gigagas / Mega-Contract Stress Benchmark (`--workload gigagas-v2`):** Benchmarked `25 blocks × 1,000 mutated slots/block` over `50k` accounts + `4 × 10,000`-slot mega-contracts (`295,192` entries, `25.31 MiB`) alongside **8 concurrent reader + verified-proof threads**: **`18.3–18.5 blks/s` (`18,299–18,548` merkleized writes/s)** with **`1.00–1.06M reader ops/s`** and **`10,579–11,327` Yellow Paper proofs verified live**, matching warm throughput even when starting cold (`DONTNEED`, `p50 31.30 ms`), and `49/49` release tests passing (`0` clippy warnings).
- **Milestone 3 — Production Mainnet-Scale Format v2 (`src/merkle_v2.rs`, `src/db.rs`, `src/lib.rs`, `tests/merkle_v2.rs`, `tests/sigkill_crash.rs`):**
  - **In-RAM `V2StateAnchorCache` (`D = 3` / 4,096 buckets, ~200 KiB) with Dirty-Only Ancestor Bubbling:** Eliminated reloading all 4,096 `Tag 4` anchors from the B+ tree and cloning the 4,096-entry table on every `commit_flat_v2` block, rebubbling ONLY modified `D=3 -> 2 -> 1 -> 0` ancestors in-memory and incrementally updating on background checkpoint flips. Slashed `MerkleV2` (`50k` accts / `200k` slots, 30 blocks × 100 ops, `UringBuffered`, `--async-checkpoint`) per-block `commit_v2 p50` **`3.52×`** from `10.41 ms` → **`2.96 ms` (`p95 3.18 ms`, `p99 3.21 ms`, `-71.6%`)** and boosted sustained throughput **`3.0×`** from `61.4` → **`183.1 blks/s`** (`wall 0.16 s`)!
  - **Adaptive Sub-Bucket Splitting (`SubtreeSummary::SplitBranchAt`, wire tag `3`) for Dense State Prefixes & Mega-Contracts:** Automatically splits dense `Tag 4` state buckets exceeding `128` accounts (`D = 3 -> 4..=6`) and mega-contract `Tag 5` storage tries exceeding `64` slots (`D = 0 -> 1..=6`) so 1-slot `SSTORE`s on 10M-slot contracts (USDT/WETH) and 300M-account mainnet prefixes touch only `O(1)` co-located 4 KiB leaf pages instead of scanning the entire contract or bucket, cleanly collapsing back to unsplit leaves when deleted.
  - **True Single-Pass `O(1/4096)` Streaming Bulk Loader (`Database::bulk_load_v2_streaming`):** Streams strictly sorted `BulkFlatAccount` iterators buffering at most ONE `D = 3` bucket (`1/4096`th of state) in RAM at a time — enabling 500 GB+ mainnet snapshot conversion on 32 GiB `SIGMA` hardware while emitting adaptive `Tag 4`/`Tag 5` anchors, verifying strict ordering, computing exact `state_root`, and pre-seeding `V2StateAnchorCache` (`254 ms` bulk load for 250k rows at `87.4%` fill).
  - **On-Demand Yellow Paper `eth_getProof` Engine (`ReadSnapshot::get_proof_v2` + `verify_mpt_proof`):** Synthesizes canonical Yellow Paper MPT inclusion AND cryptographic non-existence proofs (`AccountProofV2`, `StorageProofV2`) on demand from co-located 4 KiB pages + cached `D = 3` anchors (zero stored `StateTrieNodes`/`StorageTrieNodes`!), backed by an independent Yellow Paper proof verifier (`verify_mpt_proof` rejecting tampered nodes with `ProofError::HashMismatch`).
  - **Automatic Idle Background Sibling Compaction (`Database::set_auto_compact_policy`):** Opt-in background worker pass (`min_fill_pct`, `max_merges`) that merges fragmented sibling leaves and shrinks physical file tails automatically when the checkpoint worker is idle without stalling block commits or readers.
  - **Format v2 Production Verification (`tests/merkle_v2.rs`, `tests/sigkill_crash.rs`):** Added adaptive split & mega-contract differential oracle tests, inclusion/exclusion/tamper proof tests, background auto-compaction test, 16-thread concurrent reader/proof + async writer stress test, and real OS-level `SIGKILL` (`kill -9`) Format v2 crash-recovery tests on Linux buffered `io_uring` (`47/47` release tests passing, `0` clippy warnings, `0` `unsafe` outside `src/io/uring.rs`).
- **Milestone 2 — Format v2: Unified Inline-Merkle 4 KiB Pages (`src/merkle_v2.rs`, `src/page.rs`, `src/key.rs`, `src/tree.rs`, `src/ring.rs`, `src/bulk.rs`, `src/db.rs`, `src/bin/ethrexdb-verify.rs`, `tests/merkle_v2.rs`):**
  - **Cleanly versioned Format v2 (`FORMAT_MAJOR_V2 = 2`)** alongside Format v1 (`FORMAT_MAJOR = 1`), preserving full double-buffered `RootPage` CRC32C crash safety, `ReorgRing` overlays, MVCC snapshots, async background checkpoints, online compaction, and `ethrexdb-verify` offline integrity scrubbing (auto-detecting `format=v1|v2` and verifying every contract `storage_root` + full `state_root` bit-for-bit on v2 DBs).
  - **Eliminates separate `StateTrieNodes` & `StorageTrieNodes` RLP tables completely:** introduces compact `KeyTag::StateMerkleAnchor (4)` and `KeyTag::StorageMerkleAnchor (5)` storing ~38-byte monoidal `SubtreeSummary` anchors (`Empty | SingleLeaf | BranchAt`) at upper prefix depth `D = 3` (`4,096` buckets, ~155 KiB total) and `D = 1` for mega-contracts (`> 64` slots), cutting trie metadata rows by **>99%** (`254,096` total rows / `23.05 MiB` at `87.4%` fill for `50k` accounts + `200k` slots vs ~`600k–700k` rows with v1 RLP trie nodes).
  - **Zero-heap-churn stack-only Yellow Paper MPT engine (`src/merkle_v2.rs`):** computes exact Ethereum Appendix C/D `storage_root`s and `state_root` directly in-page from co-located sorted `FlatAccount` + `FlatStorage` 4 KiB `DataPage`s via `tree::scan_range` and parallel `std::thread::scope` dirty-bucket hashing (including exact `< 32`-byte RLP inline embedding, branch collapse on deletion, and `SELFDESTRUCT` storage wipes).
  - **New Format v2 APIs:** `Database::create_v2`, `Database::bulk_load_v2`, `Database::commit_flat_v2(FlatBlockUpdate) -> Result<V2CommitReceipt>`, `Database::verify_inline_merkle_v2`, `Database::format_major` / `is_format_v2`, and `--workload merkle-v2` in `ethrexdb-bench` (`61.4 blks/s`, `10.41 ms` p50 full flat+Merkle block commit on 250k-row DB).
  - **Independent Yellow Paper MPT Oracle Suite (`tests/merkle_v2.rs`):** proves 100% bit-for-bit identical `state_root` and per-contract `storage_root` values across empty/single-leaf/63-nibble-prefix/`< 32 B` inline RLP edge cases and a 40-block randomized differential run with deletes, branch collapses, wipes, mega-contracts (`> 64` slots), rollbacks, checkpoints, and disk reopen.
- **Milestone 1 — Buffered `io_uring`, Lazy Cache Allocation, O(1) Upper-Prefix Jump Table & Native Zero-RLP Typed Reads (`src/io/uring.rs`, `src/cache.rs`, `src/row_cache.rs`, `src/tree.rs`, `src/db.rs`, `src/ethrex_adapter.rs`):**
  - **Buffered `io_uring` (`direct_io: bool` on `IoUringDirectStore`):** Added `open_buffered`, `create_new_buffered`, `open_with_options`, `create_new_with_options`, and `is_direct_io()` (plus `--backend uring-buffered` in `ethrexdb-bench`), combining Linux OS page cache + readahead with batched 1-syscall `io_uring` `ReadFixed`/`WriteFixed` + contiguous coalescing. On cold `DONTNEED` `MultiGet-64` (500k rows, `64 MiB` cache), `UringBuffered` beats sync `Posix` by **`14.0×` (`p50 6,949.7 → 510.4 µs`, `p99 9,590.0 → 568.3 µs`, `8.8k → 123.7k keys/s`)**!
  - **Lazy / demand-growing `S3FifoPageCache` & `HotRowCache`:** Eliminated eager `cap`-sized frame, branch, metadata, hash-index, and decoded-row backing allocations at startup — a `512 MiB` configured cache now commits only **`25.2 MiB` total Peak RSS** on a `4 MiB` working set, growing strictly on demand up to `cache_bytes`.
  - **Lock-free O(1) 16-bit `PrefixJumpTable` (`~138 KiB`, L2-resident):** Built via provably-exact `O(m log 65536)` divide-and-conquer (~30 µs) on `open`/`bulk_load`/background checkpoint flips and shared via `ArcSwapOption` (zero locks/atomics on reads); jumps >99% of keys directly past root & level-2 branches while coalescing mixed-level cold leaves in `multi_get_with_jump`/`prefetch_keys_with_jump` into strictly `<= 1` `io_uring_enter` round. Boosted 16-thread concurrent `MultiGet-64` from `3.86M` → **`6.21M keys/s` (+60.9%)** at `112.4 µs` p50!
  - **Native Zero-RLP Typed Direct Reads:** Added `get_account_direct`, `get_account_by_bytes`, `get_storage_direct`, and `get_storage_by_bytes` on `ReadSnapshot` and `EthrexStateView` (**`73 ns/op`, `13.65M ops/s`**, `11.72 ms` for 160k Zipf `SLOAD`s).
- **Zero-Allocation Single-Key Point-Read Fast Path & `get_pinned`-Style Callbacks (`src/tree.rs`, `src/db.rs`, `src/ethrex_adapter.rs`, `src/codec.rs`, `src/diff.rs`):**
  - Added stack-only `tree::point_get_with` (zero `Vec`s, zero `HashMap`s, zero heap allocations on cache hits) routing cached `BranchPage`s through `ParsedBranch` and probing `DataPage`s via raw packed-byte suffix binary search.
  - Wired `ReadSnapshot::{account_row, storage, trie_node, trie_db_get}` and `ParentStateView::{parent_state_node, parent_storage_node}` directly onto `tree::point_get_with` instead of wrapping 1-key lookups in `multi_get_*`.
  - Added zero-copy callback APIs `ReadSnapshot::{trie_node_with, trie_db_get_with}`, `EthrexStateView::trie_node_with`, and `EthrexTrieDb::get_with`, backed by stack-only RLP encoders (`AccountState::encode_rlp_stack`, `rlp_encode_u256_stack`) and direct `pack_64_nibbles_to_h256` ethrex key translation (`4.6×` faster key translation).
  - Added `NodeValue::decode_rlp_fast` / `StorageNodeRow::decode_fast` to extract MPT node RLP slices directly from hardware-CRC32C-verified 4 KiB pages without redundant per-read `keccak256(rlp)` (preserving full `NodeValue::decode` keccak verification for bulk load & `ethrexdb-verify`).
  - Added `Config::effective_cache_budgets()` auto-carving `HotRowCache` (`15%`, capped at `64 MiB`) + `OwnerGen` (`5%`, capped at `16 MiB`) strictly inside `cache_bytes` when `cache_bytes >= 32 MiB` (and `5%` `OwnerGen` for `16..32 MiB`) whenever explicit row/owner-gen budgets are `0` — zero extra RAM while giving every caller ~`100 ns/op` warm `storage()` / `account()` reads out of the box.
  - Sharded `S3FifoPageCache` hit/miss atomic counters per shard (`src/cache.rs`) to eliminate cross-thread atomic cache-line bouncing on hot upper branches.
  - Added `--workload point-get` benchmark to `ethrexdb-bench`: on 160,000 single-key `exec`-style `SLOAD`s (500k-row `H=4` DB, default `64 MiB` cache, 80% hot set), `storage()` dropped from `91.70 ms` (`573 ns/op`) → **`16.49 ms` (`103 ns/op`, `9.70M ops/s`, `5.56×` faster)** and `trie_db_get` / `trie_db_get_with` dropped from `109.78 ms` (`686 ns/op`) → **`22.56–23.64 ms` (`141–148 ns/op`, `6.77–7.09M ops/s`, `4.7×–4.9×` faster)**.
- **L1-Cache-Resident `ParsedBranch` Index (`src/page.rs`, `src/cache.rs`, `src/tree.rs`):**
  - Materializes a compact big-endian `u64` separator-prefix + `PageRef` routing table whenever a `BranchPage` (`level >= 1`) enters `S3FifoPageCache`, turning pinned upper-tree routing into dense `u64` L1-cache binary search (falling back to exact packed suffix comparison only on 64-bit ties).
- **Online Sibling Compaction, Tail Relocation & Crash-Safe Physical File Truncation (`src/tree.rs`, `src/alloc.rs`, `src/db.rs`, `src/io/`):**
  - Added `Database::compact_underfilled_pages(target_fill_pct, max_merges) -> Result<CompactionReport>` merging underfilled sibling leaves and relocating stranded high-`PageId` tail pages into low eligible free holes without disturbing active uncheckpointed overlays or live MVCC snapshots.
  - Added `EpochAllocator::lowest_eligible_free_id` + automatic tail `next_id` reclamation in `finalize_checkpoint`, plus `PageStore::truncate_len` invoked strictly after BOTH alternating root slots and all live MVCC snapshots advance below the old high-water mark (100% crash- & MVCC-safe).
- **Offline Integrity Scrubber CLI (`src/bin/ethrexdb-verify.rs`):**
  - Standalone `ethrexdb-verify <DB_PATH> [--uring] [--json]` binary verifying both alternating `RootPage` superblocks, full `[2, next_id)` allocator partition (0 leaks/cycles/corrupt pages), and CoW B+ tree shape & fill factor.
- **Real OS-Level `SIGKILL` (`kill -9`) Crash-Recovery Test Suite (`tests/sigkill_crash.rs`):**
  - Spawns real child processes committing & async-checkpointing blocks to on-disk `PosixFileStore` and Linux `IoUringDirectStore` (`O_DIRECT`) files, kills them mid-flight with `SIGKILL`, and verifies exact deterministic state recovery, `[2, next_id)` allocator integrity, and post-recovery continuation across multiple kill cycles.

### Changed
- **Zero-Alloc `TrieDB` / MPT & Diff-Normalization Reads (`src/db.rs`):**
  - Upgraded `ReadSnapshot::multi_get_trie_nodes_with_stats`, `multi_get_trie_db_keys_with_stats`, and `ParentStateView::parent_accounts_batch` to use zero-allocation `tree::multi_get_with`, `FastBuildHasher`, and `HotRowCache` / `OwnerGen`.

### Benchmarks (End-to-End `ethrex@06f728fd` 128-Block Mainnet Replay on `stabileo-ci1`, Format v2 Milestones 1–4 `d47f8be` vs RocksDB `#7872`+`#7875`+`#7876`+`#7878`)
- Verified **`128/128` bit-identical Yellow Paper `state_root`s** (`ethrex_trie` `ConcurrentMerkleizer` vs `Database::commit_flat_v2`, `26539877`: `0x8b35…ffc0` → `26540005`: `0xda24…c253`) + **`128/128` bit-identical real mainnet block hashes** across **28/28 dead-idle `stabileo-ci1` runs (`3,584` blocks)** + constant-RAM streaming **`verify_inline_merkle_v2()` PASS** (`0.64 s`) on identical cryptographically root-verified mainnet state (`360,738` live accounts + `295,012` live slots, ZERO `StateTrieNodes` / `StorageTrieNodes` / `MerkleScheduler`):
  - **Disk Footprint & Build Speed:** Format v2 `ethrexdb.dat` shrinks to **`51.80 MiB`** (`692,478` entries = `655,750` flat + `36,728` compact anchors, `H = 4`, `13,127` leaves @ `86.8%` fill) — **`-75.2%` (`4.03×` smaller) vs Format v1 (`208.82 MiB`)**, **`-71.4%` (`3.50×` smaller live state) vs L6-compacted RocksDB (`181.26 MiB` live / `227.29 MiB` total)**, **`-57.0%` total DB (`97.83 MiB`)**, bulk-loaded in **`1.36 s` (`2.32×` faster than RocksDB `3.16 s`)**.
  - **Pre-Exec Setup & Cold `SIGMA` Memory:** Cuts `setup_ms` (`trie_root_wait`) by **`47×`** (`0.519 → 0.011 ms` on `ccd16`, `0.0 ms` wait), cuts kernel `io_uring` rings by **`-44%` to `-51%`** (`51–65 → 26–32`), and **beats RocksDB `06f728fd` on `cold_mask6t` Peak RSS** by **`-129.2 MB` (`-10.3%`, `1,250 → 1,121 MB` buffered; `-88.3 MB / -7.0%` `O_DIRECT`)**.
  - **Measured Latency & Empirical Bottleneck Attribution:** `ccd16` steady `33.09 ms` (`exec 7.38` + `commit_flat_v2 24.84` + `store 0.34 ms` vs RocksDB `8.48 ms`), `mask6t` `34.93 ms` (`exec 7.98` + `commit_flat_v2 26.10 ms` vs `8.44 ms`), `cold_mask6t` `36.84 ms` buffered / `47.79 ms` `O_DIRECT` (vs `8.65 ms`). Setting `ETHREXDB_CHECKPOINT_LAG=1` on `ccd16` immediately cut `commit_flat_v2` by **`-10.47 ms` (`-43.4%`, `24.15 → 13.68 ms`)**, directly proving that linear `CommitOverlay` scanning across `16` lag layers (`src/db.rs:5573`) accounts for `~43%` of commit latency, with the remaining `~13.7 ms` driven by unsplit `D = 3` bucket re-hashing (`88 < 128` threshold) and `0%` exec/merkle pipeline overlap — establishing the exact Milestone 5 optimization targets.

### Benchmarks (End-to-End `ethrex@06f728fd` 128-Block Mainnet Replay on `stabileo-ci1`, Milestone 1 `58da13a` vs RocksDB `#7872`+`#7875`+`#7876`+`#7878` & `d653a90`)
- Verified **`128/128` bit-identical real mainnet block hashes** across **48/48 final runs (`6,144` blocks; `80/80` runs / `10,240` blocks incl. tuning)** on the identical `1,622,750`-row real mainnet state (`H = 4`, `391.05 MiB` `ethrexdb.dat`, allocator audit PASS) with buffered `io_uring` default (`direct_io = false`, `queue_depth = 64`, `workers = 4`), lazy S3-FIFO/`HotRowCache`, O(1) `PrefixJumpTable`, and native zero-RLP typed flat-state reads (`get_account_by_bytes`/`get_storage_by_bytes` + parallel sharded typed batches):
  - **`cold_mask6t` (`64 MiB`, `DONTNEED`, `uring-buffered`):** slashes `all128 p99` by **`-17.6%`** (`63.85 -> 52.62 ms`, `-11.23 ms` vs `d653a90` POSIX), improves `all128 avg` (`29.38 -> 29.01 ms`), `all128 p95` (`41.08 -> 38.60 ms`, `-6.0%`), and `steady p99` (`20.87 -> 20.18 ms`, `-3.3%`), while **beating RocksDB `06f728fd`** on **`merkle drain` (`1.25 -> 0.94 ms`, `-24.9%`)**, **`store` (`-2.3%`)**, and **`Peak RSS` (`1,727 -> 1,377 MB`, `-350 MB / -20.3%` while running 61 `io_uring` rings)**!
  - **`mask6t` (`512 MiB`, `uring-buffered`):** **beats RocksDB `06f728fd`** on `all128 p99` (`30.26 -> 29.62 ms`, `-2.1%`), `steady p99` (`17.66 -> 17.60 ms`, `-0.3%`), `merkle drain` (`-0.2%`), and `store` (`-0.9%`), while cutting `Peak RSS` by **`-102 MB`** (`2,057 -> 1,954 MB`) vs `d653a90` POSIX; in `posix` mode, beats RocksDB on `all128 avg` (`-0.04%`), `all128 p50` (`-0.7%`), `steady p50` (`-0.5%`), `steady p99` (`17.82 -> 17.43 ms`, `-2.2%`), and `Peak RSS` drops `-111 MB` (`2,057 -> 1,946 MB`).
  - **`ccd16` (`512 MiB`, `uring-buffered`):** **beats RocksDB `06f728fd`** on `all128 p99` (`30.18 -> 29.16 ms`, `-3.4%`) and `store` (`-3.4%`), cutting `Peak RSS` by **`-122 MB`** (`2,180 -> 2,058 MB` vs `d653a90` POSIX; `-135 MB` in `posix` mode to `2,045 MB`).
  - **Strict `O_DIRECT` + `io_uring` (`uring-direct` vs `d653a90` `O_DIRECT`):** cuts `Peak RSS` by **`-248 MB` (`-10.7%`, `2,327 -> 2,080 MB`)** on `ccd16` and **`-115 MB` (`-7.7%`, `1,497 -> 1,382 MB`, `-352 MB / -20.3%` below RocksDB!)** on `cold_mask6t`, while improving `ccd16` `steady p50` (`-1.5%`) / `steady p99` (`26.21 -> 25.69 ms`, `-2.0%`) and `cold_mask6t` `all128 p99` (`65.31 -> 63.81 ms`, `-2.3%`), `steady p50` (`-1.9%`), `merkle drain` (`-3.1%`), and `store` (`-15.8%` vs RocksDB).

### Benchmarks (End-to-End `ethrex@06f728fd` 128-Block Mainnet Replay on `stabileo-ci1`, `d653a90` vs RocksDB `#7872`+`#7875`+`#7876`+`#7878`)
- Verified **`128/128` bit-identical real mainnet block hashes** across **44/44 runs (`5,632` blocks)** on the identical `1,627,206`-row real mainnet state (`H = 4`, `392.27 MiB` `ethrexdb.dat`, allocator audit PASS):
  - **`mask6t` (`512 MiB`, POSIX):** `ethrexdb@d653a90` **beats RocksDB `06f728fd`** on `all128 avg` (`25.40 -> 25.25 ms`, `-0.6%`), `all128 p99` (`30.48 -> 28.52 ms`, `-6.4%`), `steady avg` (`9.33 -> 9.31 ms`, `-0.3%`), `steady p50` (`9.31 -> 9.25 ms`, `-0.6%`), `merkle drain` (`-6.3%`), and `store` (`-4.0%`).
  - **`ccd16` (`512 MiB`, POSIX):** dead tie on `all128 avg` (`24.60 -> 24.61 ms`, `+0.04%`), beating RocksDB on `all128 p95` (`-6.0%`), `all128 p99` (`-1.9%`), `steady p99` (`18.72 -> 17.73 ms`, `-5.3%`), and `store` (`-2.9%`) — `-9.8%` faster `steady avg` vs `33cfe01`.
  - **`cold_mask6t` (`64 MiB`, POSIX):** beats RocksDB on `merkle drain` (`1.25 -> 0.94 ms`, `-25.1%`), `store` (`-7.5%`), and `Peak RSS` (`1,739 -> 1,371 MB`, `-368 MB / -21.2%`); `all128 p99` `-31.3%` vs `33cfe01`.
  - **Strict `O_DIRECT` + `io_uring` (`d653a90` vs `33cfe01`):** `steady avg` dropped `-17.3%` to `-18.1%` (`ccd16 14.34 -> 11.83 ms`, `mask6t 14.99 -> 12.28 ms`, `cold_mask6t 25.35 -> 20.96 ms`) and `steady p99` plunged `-38.0%` to `-48.6%` (`cold_mask6t 90.14 -> 46.36 ms`, `Peak RSS -239 MB / -13.8%` vs RocksDB).

---

## [0.3.1] — 2026-12-09 (Unprivileged ethPandaOps Performance Stack)

All optimizations below run 100% unprivileged on standard Linux filesystems (`ext4`/`xfs`/`btrfs`) with zero raw block devices or root privileges, targeting ethPandaOps `SIGMA` (32 GiB / 6–8c) and `UTILITY` (64–128 GiB / 16c) hardware.

### Added
- **Compact MVCC- & Wipe-Safe `HotRowCache` + `OwnerGen` Index (`src/row_cache.rs`):**
  - Sharded (`RwLock` + fast non-cryptographic integer hasher + `AtomicU8` Clock) decoded cache for hot `FlatAccountRow`s, `U256` storage slots (~32–40× denser than 4 KiB pages), and an ultra-compact `AccountHash -> Option<u64>` `OwnerGen` table (~56 B/contract, ~85× denser than 4 KiB pages) that eliminates the extra `flat_account` NVMe page read on cold storage slot lookups.
  - Even/odd seqlock generation guard ensures historical MVCC snapshots bypass the row cache in 1 atomic load and checkpoint invalidations are strictly linearizable.
  - Storage entries bind `verified_owner_gen`, making `SELFDESTRUCT` / storage wipes instantaneously stale-proof in `O(1)` without scanning evicted slots.
  - Configurable via `Config::row_cache_bytes`, `Config::owner_gen_cache_bytes`, and `Config::with_two_tier_cache(page_bytes, row_bytes)`, observable via `Database::row_cache_stats()` and `EthrexStateStore::row_cache_stats()`.
- **Pinned Upper-Branch Tier (`src/cache.rs`, `Config::pin_upper_branches`):**
  - Protects `BranchPage`s (`level >= 1`) from cold leaf scan eviction while keeping 100% of unused upper capacity available for leaves, guaranteeing strictly 1 NVMe read per cold leaf lookup once upper levels are warm.
  - Automatically pre-admits verified root pages on `Database::open` and newly written CoW `BranchPage`s after Barrier 2 on checkpoint.
- **Zero-Decoding Coalesced Prefetch API (`src/tree.rs`, `src/db.rs`, `src/ethrex_adapter.rs`):**
  - `tree::prefetch_keys`, `ReadSnapshot::prefetch_{accounts,storage,trie_nodes,mixed}`, and `EthrexStateView::prefetch_{accounts,storage_slots,block_access_hints}` skip overlay/row-cache/page-cache hits and fetch remaining missing leaf pages in 1 coalesced `io_uring` wave without allocating or decoding return values.
  - Supports pre-BAL speculative parallel tx warming today and upgrades seamlessly to EIP-7928 Block Access Lists (BAL).
- **Multi-Threaded & Zipfian Benchmark Controls (`src/bin/ethrexdb-bench.rs`):**
  - Added true concurrent `--readers N` execution, `--row-cache-bytes N`, `--no-pin-upper`, and `--hot-pct N` (Zipfian 2% hot working set).
- **Integration Test Suite (`tests/perf_stack.rs`):**
  - Verifies pinned upper-branch survival under leaf floods (`<= 1` cold round), `HotRowCache` MVCC + `SELFDESTRUCT` wipe soundness, zero-I/O post-prefetch reads, and 16-thread Linux `io_uring` `SINGLE_ISSUER` + `ReadFixed`/`WriteFixed` + contiguous coalescing.

### Changed
- **Per-Thread Zero-Copy `IoUringDirectStore` (`src/io/uring.rs`, `src/io/mod.rs`):**
  - Replaced mutex round-robin workers with 64 dense per-thread `SINGLE_ISSUER | COOP_TASKRUN | DEFER_TASKRUN` ring slots (graceful older-kernel & overflow fallback, synchronous `unregister_buffers`/`unregister_files` + `flock` unlock on `Drop`).
  - Registered the DB fd (`register_files` / `types::Fixed(0)`) and aligned page pool (`register_buffers` / `ReadFixed` / `WriteFixed`, graceful fallback on tight `RLIMIT_MEMLOCK`).
  - Added ascending contiguous page run coalescing (up to `16` pages / `64 KiB` per SQE) on reads and writes with exact per-page error isolation fallback.
  - Added `uring_fixed_sqes` and `uring_coalesced_pages` counters to `IoStatsSnapshot`.
- **Adaptive Chunked `fallocate` Extent Preallocation (`src/io/posix.rs`, `src/io/uring.rs`):**
  - Extended `ensure_len` on Linux to allocate contiguous extents via `fallocate` + adaptive `KEEP_SIZE` lookahead (4 MiB / 32 MiB chunks above 1 MiB) and atomic logical length tracking to avoid redundant `fstat` syscalls and `ext4`/`xfs` journal stalls on `fdatasync`.
- **Zero-Copy, Read-Mostly `S3FifoPageCache`, Fast Raw-Byte Search, Zero-Alloc `multi_get_with` & Parallel CoW Encoding (`src/cache.rs`, `src/page.rs`, `src/tree.rs`, `src/io/`):**
  - Changed `ReadBatch` to return `Arc<AlignedPage>` directly, eliminating the intermediate `Box -> Arc` 4 KiB heap allocation and `memcpy` on every cold NVMe read.
  - Switched page cache shards from `Mutex` + SipHash + 4 KiB `memcpy` to 64-shard `RwLock` + fast non-cryptographic integer hasher + immutable `Arc<AlignedPage>` frames + saturated read-before-write `AtomicU8` frequency counters.
  - Added `KvPageView::from_verified_cached` (O(1) cached view skipping redundant CRC32C/O(n) re-scans) and raw packed-byte suffix binary search in `KvPageView::get` / `child_for` (eliminating nibble unpacking and `prefix.concat` on every probe step).
  - Added `tree::multi_get_with` with a flat sorted frontier and zero-`Vec<u8>` inline value decoding directly from borrowed 4 KiB page slices.
  - Parallelized dirty 4 KiB page encoding & CRC32C checksum computation during checkpoints (`std::thread::scope` when `>= 64` dirty pages) and sorted dirty pages ascending by `PageId` to maximize `io_uring` `WriteFixed` run coalescing.

### Performance (Measured on Linux 6.18 NVMe, 500k rows / 43 MiB bulk-loaded DB, `MultiGet-64`)
- **1-thread warm-upper (`4 MiB` cache, cold leaves):** p50 `834.7 µs` → **`497.4 µs` (-40.4%)**, p99 `1,088.3 µs` → **`603.9 µs` (-44.5%)**, throughput `75,035` → **`127,608 keys/s` (+70.1%)**, max rounds `4` → **`2`**.
- **1-thread warm (`64 MiB` cache):** p50 `795.5 µs` → **`386.2 µs` (-51.5%)**, throughput `79,780` → **`160,415 keys/s` (2.01× faster)**.
- **16-thread concurrent (`64 MiB` / `8 MiB` cache):** **`3.86M keys/s`** at **`116.8 µs` p50** (warm) / **`725.9k keys/s`** (`8 MiB` constrained).
- **16-thread Zipfian 80% hot set (same `8 MiB` total budget):** splitting `4 MiB` page cache + `4 MiB` `HotRowCache` vs `8 MiB` page-only improved p50 `631.2 µs` → **`338.7 µs` (-46.3%)**, throughput `1.45M` → **`2.49M keys/s` (+71.8%)**, and cut NVMe page reads `21.2` → **`14.3 pages/batch` (-32.5%)**.
- **Crash test suite (`tests/crash.rs`):** `3.05 s` → **`0.02 s` (~150× faster)** from eliminating redundant CRC32C/O(n) re-scans on cache hits.

---

## [0.3.0] — 2026-12-09

### Added
- **Async Background Checkpoint Worker (`src/db.rs`, `tests/async_ckpt.rs`):** Off-critical-path 4-step CoW checkpoint worker with configurable `checkpoint_lag`, bounded backpressure (`max_pending_sealed` + `overlay_budget_bytes`), per-request completion waiters, mid-I/O rollback-safe rebasing, `wait_idle()`, sync fallback (`Config::async_checkpoint(false)`), and graceful serialized `shutdown()`/`Drop`.
- **Prevalidated Fast Commit Path (`commit_block_prevalidated`):** Avoids redundant MPT checks for already-authenticated `ethrex` merkleizer commits.
- **Zero-Rescan Cached Page Routing & Audit Hardening:** Exclusive per-backing-store `StoreLease` held through worker exit & last `ReadSnapshot`, recovery root rewrite + `sync_data()` barrier on `open()`, CRC-before-version/features root validation, out-of-lock diff normalization, crate-private `ReorgRing` mutators, and reentrant shutdown protection.

### Performance (`fede` NVMe `O_DIRECT`, `BlockCommit` `500`/`1,000`/`2,000` slots/block)
- **`commit_block` critical-path p50:** `11.3–40.7 ms` → **`0.30–1.07 ms` (`37.5×–38.1×` faster)**.
- **Sustained durable block rate:** **`+82%` to `+95%`**, physical write amplification **`-35%` to `-44%`**.

---

## [0.2.0] — 2026-12-09

### Added
- **Streaming Sorted Bottom-Up Bulk Loader (`src/bulk.rs`, `tests/bulk.rs`):** `O(height)` RAM (~2–4 MiB) 4 KiB page builder targeting 88% leaf / 90% branch fill (`1.50M rows/s`, `-42.7%` DB file size vs random inserts) with streaming v1 codec + owner/incarnation + root-hash validation.
- **`ethrex` Storage & Trie Integration Adapter (`src/ethrex_adapter.rs`, `tests/adapter.rs`):** `EthrexStateStore`, `EthrexStateView`, and `EthrexTrieDb` mirroring `ethrex`'s batch read, `TrieDB` canonical full-RLP boundary, and producer-ordered `AccountUpdate` contracts.
- **Head-to-Head NVMe Benchmarks vs RocksDB `#7872` (`README.md`):** Verified `-27.3%` avg / `-33.3%` to `-53.2%` p99 on constrained-RAM 128-block mainnet gas/tx profile replay (`26539878..=26540005`) and `-23%` to `-45%` lower NVMe read I/O.

### Fixed
- Resolved all P0/P1/P2 findings from the independent security & soundness audit (including `STATX_DIOALIGN` validation, sound `io_uring` worker retirement on fatal submission errors, and store initialization leases).

---

## [0.1.0] — 2026-12-09

### Added
- Initial pure-Rust 4 KiB CoW live-state database engine (`src/key.rs`, `src/codec.rs`, `src/page.rs`, `src/tree.rs`, `src/alloc.rs`, `src/cache.rs`, `src/ring.rs`, `src/diff.rs`, `src/db.rs`).
- Double-buffered CRC32C-checksummed alternating `RootPage` superblocks (`Page 0` / `Page 1`, zero WAL) with strict 2-barrier `fdatasync` commit protocol.
- Pluggable `PageStore` backends: Linux `IoUringDirectStore` (`O_DIRECT` + batched `io_uring`), portable `PosixFileStore`, and deterministic 512-byte sector-tear `FaultInjectingMemoryStore`.
- Epoch-based CoW page allocator with `[2, next_id)` partition auditor, fixed-budget `S3FifoPageCache`, lock-free MVCC via `ArcSwap`, and `O(1)` in-RAM reorg ring (`K=64`) with wipe-safe `storage_generation` incarnation tokens.
- Verification suites (`tests/format.rs`, `tests/io.rs`, `tests/model.rs`, `tests/crash.rs`) and `ethrexdb-bench` CLI.
