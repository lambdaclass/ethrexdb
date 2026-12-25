# `ethrexdb` Architecture (Format v6 / M58)

`ethrexdb` is an Ethereum-native, **4 KiB copy-on-write (CoW) + Linux `io_uring` `O_DIRECT` / buffered** live-state database written in pure Rust (`#![deny(unsafe_code)]`, `#![forbid(unsafe_code)]` across all core modules; audited `unsafe` confined strictly to `src/io/uring.rs`).

> **Core design principle:** `ethrexdb` owns **live Ethereum state** (accounts, storage slots, inline MPT anchors, and contract bytecode via `CodeSlab`), leaving append-only archival tables (`HEADERS`, `BODIES`, `RECEIPTS`, `TRANSACTION_LOCATIONS`) on cold storage. A block has two independently observable states: **visible** (lock-free MVCC overlays) and **durable** (atomic alternating 4 KiB CoW `RootPage` superblock flip after two `fdatasync` barriers, zero WAL).

---

## 1. High-Level Dataflow

```text
  ethrex LEVM / Merkle / RPC                    ethrex RPC / eth_getProof / MEV Builder
  V2BlockCommitSession / FlatBlockUpdate        begin_read(At::Head | BlockHash | StateRoot)
                    |                                         |               |
                    v                                         v               v
          V2SessionActor (4-shard)                     ReadSnapshot     StateBranch (PR #1)
          V2WorkerPool (LPT + SIMD Keccak)             (ArcSwap<Published>)   (private CoW)
                    |                                         |
                    +--------------> ReorgRing <--------------+
                                   CommitOverlay[K] (O(1) prefix-indexed + bloom)
                                   sealed prefix              | unresolved keys
                                         |                    v
                                 CheckpointActor        1. StorageSlotFilter (.sflt, 64 MiB L3 Ribbon)
                                 (nice +19, !Core0)     2. HotRowCache (SIEVE) / Hot{Storage,State}BucketCache
                                         |              3. LeafDirectory (.lidx, 1-hop) + DeltaLeafOverlay
                                         v              4. S3FifoPageCache (128-shard + PrefixJumpTable)
                                 Dual-Tree CoW 4 KiB Pages     |
                                 physical_root (DataV5/FanOut/BranchV3)
                                 merkle_root   (upper MPT anchors, ~2.37 GiB Mainnet)
                                                   |
                                               PageStore
                                  +----------------+----------------+
                                  |                |                |
                           IoUringDirectStore  PosixFileStore  FaultInjecting
                           Linux io_uring      pread/pwrite    MemoryStore
                           (O_DIRECT/buffered)

  CodeSlab (.code + .cidx): append-only CRC32C-verified bytecode slab (16-shard SIEVE).
  Cold RocksDB: append-only HEADERS, BODIES, RECEIPTS, TRANSACTION_LOCATIONS.
```

---

## 2. On-Disk Format (Format v6 — `148.29 GiB` for 496 GiB Ethereum Mainnet)

### Dual-Tree Alternating `RootPage` (`Page 0` / `Page 1`, zero WAL)
- Every durable checkpoint writes CoW dirty pages into free/new 4 KiB page IDs, issues **Barrier 1 `fdatasync`**, writes the new `RootPage` to slot `generation % 2` (208-byte Format v4–v6 header with CRC32C, `db_uuid`, `genesis_hash`, `block_number`, `block_hash`, canonical `state_root`, `physical_root: PageRef`, `merkle_root: PageRef`, `free_list_head: PageRef`, `next_id`), and issues **Barrier 2 `fdatasync`**.
- Any Barrier-2 failure taints the writer fail-closed (`DbError::WriterTainted`). Power loss at any byte leaves either `gen` or `gen - 1` 100% consistent.

### `physical_root` vs `merkle_root` Co-Location Invariant
- **`physical_root` (`148.29 GiB` on Mainnet, `38.0M` `DataV5` leaves @ `~86%` fill, `253k` `L1` `BranchV3` pages, `H = 5`):**
  - Stores packed flat accounts (`KeyTag::FlatAccount`, `SlimAccount` with 0-byte 2-bit `StorageAnchorLoc` placement hint), storage slots (`KeyTag::FlatStorage`, with 64-bit `SELFDESTRUCT`+recreate `storage_generation` tokens; `gen == 1` elided to 0 bytes; trailing-zero `U256` trimmed), AND **co-located leaf-level `SplitBranch16` anchors (`is_leaf_split()`)** directly adjacent to their flat rows on the same 4 KiB `DataV5` page.
  - **`DataV5` 4 KiB Leaf Compression (`src/page.rs`):** Per-page Owner Dictionary deduplicating repeated 32-byte `AccountHash` prefixes across storage rows, 4-byte tightly packed slot directory, canonical LEB128 varints, and zero-allocation stack reads.
- **`merkle_root` (`2.37 GiB` on Mainnet):**
  - Stores compact upper-level adaptive MPT subtree summaries (`State D = 3` and non-leaf `SplitBranch16` anchors up to `D = 7`), pinned in dedicated Clock-LRU `QueueKind::PinnedLeaf` cache slots.

### Epoch-Based CoW Allocator & Online Compaction (`src/alloc.rs`, `src/tree.rs`)
- **O(1) Amortized `EpochAllocator`:** Partitions free-list reuse into low-LBA hot churn (`PageLifetime::Hot`) vs cold leaves (`PageLifetime::Cold`) with strict MVCC + dual-root quarantine (`NoPrematurePageReuse`: freed pages cannot be reused until `safe_floor >= death_generation`).
- **Online Compaction & Tail Shrink:** Merges underfilled leaves, relocates high-`PageId` tail pages into low holes, detaches `.lidx` before physical truncation, and truncates the file safely once both root slots and all live snapshots advance.

---

## 3. Hot-Path Caching, Sidecars & Streaming Merkleization

| Component | Module | Role & Soundness Contract |
|---|---|---|
| **1-Hop `.lidx` Leaf Directory + `DeltaLeafOverlay`** | `src/leaf_dir.rs`, `src/bin/ethrexdb-lidx.rs` | `8 B/leaf` (`400.57 MiB` RAM for `38.0M` Mainnet leaves, built from `L1` in `0.75 s` with zero `L0` reads). Persistent 2-level CoW `RetiredLeafSet` + M58 256-bucket `DeltaLeafOverlay` (`<= 250k` spans) enforcing separate base (`<= snapshot_gen`) vs delta (`<= bound_disk_gen`) birth-gen bounds and `LiveLeafInteriorTheorem`, with authoritative B+ tree fallback. |
| **L3-Hot Empty-Slot Ribbon Filter (`.sflt`)** | `src/storage_filter.rs`, `src/bin/ethrexdb-filter.rs` | Lock-free `64 MiB` Ribbon filter bound to `(db_uuid, generation, physical_root, state_root)` with release-before-publish fence; rejects absent `SLOAD`s in `~10–14 ns` with 0% false negatives. |
| **Bf-Tree Authenticated Mini-Buckets** | `src/hot_subtree_cache.rs` | 64-shard SIEVE `HotStorageBucketCache` + `HotStateBucketCache` caching `548 B` `Copy` `StorageBucketAuth` (`[MptChildRef; 16]`) with O(1) epoch-seqlock MVCC invalidation (`64 MiB` within a `1 GiB` cache budget, disabled below `1 GiB`). |
| **Fixed-Budget `S3FifoPageCache` + `PrefixJumpTable`** | `src/cache.rs`, `src/tree.rs` | 128-shard S3-FIFO with lock-free `UpperTreePinSnapshot`, `.lidx`-aware `upper_pin_cap` right-sizing (`7/8 -> 3/8` on `< 2 GiB` via lock-free `set_lidx_desired` + post-`pub_lock` `apply_lidx_policy`, protecting `L2+`), and pointer-swizzled `L2`/`L3` jump table. |
| **`CodeSlab` (`.code` + `.cidx`)** | `src/code_slab.rs` | Append-only CRC32C-verified bytecode slab with atomic `.cidx` rename recovery and 16-shard SIEVE cache. After a failed writeback it stays closed (`.taint`) until `CodeSlab::acknowledge_writeback_recovery`. |
| **Streaming Merkle & AVX-512VL SIMD Keccak** | `src/merkle_v2.rs`, `src/keccak_simd.rs` | Persistent `V2WorkerPool` (LPT work-stealing), 4-shard `V2SessionActor`, Wave-1 `t = 2 ms` `V2SessionPrefetchHandle`, idle-slot `prewarm_merkle_working_set`, and `#![forbid(unsafe_code)]` 1/2/4/8-lane AVX-512VL / AVX2 Keccak-256 (`pulp`). |
| **Isolated Snapshot Branches (PR #1)** | `src/db/branch.rs`, `docs/state-branches.md` | Private copy-on-write state forks over immutable `ReadSnapshot`s for MEV candidate block root & proof evaluation without mutating canonical state. |

---

## 4. Formal Verification & Un-Bypassable Model–Code Drift Guard

- **8 Formal TLA+ Specifications (`specs/*.tla` — `2.997M` generated / `481,386` distinct states in CI):**
  1. `DoubleRootAndEpochAlloc.tla`
  2. `AsyncCheckpointAndReorg.tla`
  3. `CompactionAndTailTruncate.tla`
  4. `FormatV4DualTreeCommit.tla`
  5. `StorageFilterAndWipeCoherence.tla`
  6. `CodeSlabCrashRecovery.tla`
  7. `LeafDirAndHotBucketCoherence.tla`
  8. `BlockJournalCrashAndReorg.tla`
- **Model–Implementation Drift Guard (`tests/soundness_drift_guard.rs`, `15/15`):** Zero-runtime-overhead compile-time exhaustive enum/struct/fingerprint locks, bidirectional `.tla` ↔ `.cfg` ↔ Rust BFS ↔ 8/8 live refinement trace registry lock, and comment-stripped protocol-ordering anchors. Any protocol edit fails CI until the TLA+ spec and soundness tests are updated together.
- **Deterministic Swarm VOPR (`ethrexdb-sim`) & `SIGKILL` Fortress (`tests/soundness_fortress.rs`):** Multi-format (`v1..v6`) randomized fault-injection simulator + real OS `kill -9` crash cycles + adversarial page/sidecar corruption fail-closed suites.
