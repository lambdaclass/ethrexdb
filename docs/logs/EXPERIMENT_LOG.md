# Experiment & Benchmark Log (`ethrex` + `ethrexdb`)

> Comprehensive chronological log of every optimization, architectural change, benchmark result, flamegraph discovery, and dead-end / revert tested across **496 GiB Real Ethereum Mainnet (`26539878..=26540005`, `435.64M` accounts, `1.703B` slots)** and live **Eth Labs (`UTILITY` 64 GiB 16c / `SIGMA` 32 GiB 6c)**.

---

## Track 1 — `lambdaclass/ethrexdb` (Custom 4 KiB CoW + `io_uring` `O_DIRECT` State Engine)

### Current Standing vs `12 GiB` RocksDB (`496 GiB` Real Mainnet, `26539878..=26540005`, `128/128` Bit-Identical)

| Metric | `12 GiB` RocksDB (`#7875` `io_uring`) | `ethrexdb` Format v6 + M32 (`a435784`) | Delta |
|---|---:|---:|---|
| **Live DB Size (Disk)** | `470.11 GiB` (`496.08 GiB` total) | **`148.29 GiB`** (`merkle_root` only `2.37 GiB`) | **`3.17×` smaller (`-68.5%`)** |
| **Cold `6c` `O_DIRECT` `all128` mean** | `64.79 ms` | **`67.33 ms`** (`telem`: **`66.53 ms`**) | **Within `+1.7–2.5 ms`** |
| **Cold `6c` `O_DIRECT` `all128 p95`** | `113.33 ms` | **`104.37 ms`** (`r2`: **`100.08 ms`**) | **WIN (`-8.96 ms`!)** |
| **Cold `6c` `O_DIRECT` `all128 p99`** | `545.74 ms` | **`125.61 ms`** (`r2`: **`114.50 ms`**) | **`4.34×–4.78×` lower tail** |
| **Cold `6c` `O_DIRECT` `15–30M` mean** | `76.44 ms` | **`73.46 ms`** (`1 GiB` cache) | **`-2.98 ms` (`-3.9%`) WIN** |
| **Cold `6c` Peak RSS** | `13.35 GiB` | **`5.63 GiB`** | **`-57.8%` RAM (`-7.71 GiB`)** |
| **Cold `6c` `steady` mean** | `34.72 ms` (`e=24.80 / d=8.26`) | **`47.95 ms`** (`p50=44.19`, **`d=14.34`**, `-1.19 ms` vs M31!) | Attacking mega-contract `stor_m` (`4.70 ms`) & `v4w` (`3.41 ms`) in M33 |
| **Warm `16c` `all128` mean** | `35.35 ms` | **`35.81 ms`** (`r1`: **`35.56 ms`** vs `35.32 ms`!) | **Only `+0.24–0.46 ms` away!** |
| **Warm `16c` `all128 15–30M` / `45+M`** | `50.60 ms` / `35.65 ms` | **`48.11 ms` / `35.51 ms`** (`4 GiB` cache) | **WIN BOTH (`-2.49 ms` / `-0.14 ms`)** |
| **Warm `16c` `all128 p99`** | `367.48 ms` | **`49.41 ms`** (`4 GiB` cache) | **`7.44×` lower tail!** |
| **Warm `16c` Peak RSS** | `13.41 GiB` | **`9.41 GiB`** | **`-29.9%` RAM (`-4.01 GiB`)** |
| **Warm `16c` `setup + exec`** | `10.66 ms` (`0.89 + 9.77`) | **`11.24 ms`** (`0.011 + 11.23`) | **Essentially tied (`+0.58 ms`)** |
| **Warm `16c` `steady` mean** | `13.34 ms` (`e=9.77 / d=1.92`) | **`20.88 ms`** (`r1`: **`20.57 ms`**, **`p50 = 18.57 ms`**, **`d = 8.48–8.73 ms`**!) | Attacking mega-contract `stor_m` (`2.38 ms` / `6–9.6 ms` spikes) in M33 |

### Chronological Wins & Format Progression

| Milestone / Format | Commit | Key Change | Measured Outcome / Verdict |
|---|---|---|---|
| **Format v2 + M8–M13** | `6f64668`..`f5a5f1a` | Inline Merkle anchors (`Tag 4`/`5`), 2nd-miss ghost filter on `HotRowCache`, two-phase coalesced `io_uring`, exact-order `V2WorkerPool::map_batch` consensus fix | First 496 GiB Mainnet conversion (`161.59 GiB`, `2.91×` smaller than RocksDB), `3.63×` lower cold `all128 p99`, `-49%` RAM |
| **Milestone 14** | `d58172b` | Lock-free cache-line-blocked `.sflt` empty-slot filter + `#![forbid(unsafe_code)]` AVX-512 8-lane / AVX2 4-lane SIMD Keccak-256 (`pulp`) | `7.38×–7.50×` faster Keccak-256; `1,723×` faster cold absent SLOAD (`23.35 µs → 14 ns`, `100%` I/O eliminated) |
| **Format v4** | `273432c` | Dual-tree atomic CoW `RootPage` (`physical_root` pure flat + dedicated `merkle_root`), compact `wire tag 5`, single-wave unified `merkle_root` fetch | `-3.0%` smaller than v3; cold blk1 `-42.9%` buffered / `-20.5%` `O_DIRECT`; `159.01 GiB` Mainnet DB |
| **Milestone 15–16** | `42e8a7d`, `563269b` | 256-subtree parallel `.sflt` builder, `.sflt` `0→X` leaf pre-warming, `FastBuildHasher` overlays + `OverlayBloom`, RAM-guided conditional `d=3..5`, `87.5%` `up_pin` + `level>=2` branch protection | Eliminated SipHash overlay storm & blind `d=3..5` probes; full TigerBeetle/Jepsen/SIGKILL v4 parity |
| **Milestone 17–19** | `6f71df6`, `b2e3025`, `5ffaeae` | 4-shard `V2SessionActor`, parallel `D=1` mega overlap, `L3-Hot 64 MiB Ribbon` `.sflt`, `CodeSlab`, O(1) epoch-versioned seqlock `V2DeepAnchorCache`, 4-lane `V2WorkerPool` + exec cap, `HotContractPinTable` D=0..3 | Drain `-33.7%` (`15.75 → 10.45 ms` on 496 GiB `ccd16`), `66.8 MiB` L3-Hot Ribbon beat `1.61 GiB` AllStorage Ribbon (`25.88 ms` steady, `63.95 ms` `all128 p99`), `5,760/5,760` bit-identical blocks |
| **Format v5 + M20–M25** | `...`..`d96c734` | `PageKind::DataV5` (Owner Dict + 4B slots + gen==1 elision + TZ U256 trim), `50×` parallel `ethrexdb-verify` (`2.71 GB/s`), `PageFramePool`, `PrevEpochDirtySet` 2-epoch MVCC, `StripedCounter` + lock-free `UpperTreePinSnapshot`, **`AlignedPage` `align(4096)→align(16)`** | `-49.8%` page-cache RSS (`Arc<AlignedPage>` `8,192 B → 4,112 B` + fixed LLVM 21 `movaps` SIGSEGV!), `-16–18.6%` 16t `MultiGet-64` p50 |
| **Format v6** | `...` | True co-located leaf-Merkle (`is_leaf_split()` anchors co-located on `physical_root` `DataV5` leaf pages), `D=7` adaptive splitting, `0 B` 2-bit `StorageAnchorLoc` hints | **`148.29 GiB`** 496 GiB Mainnet DB (`merkle_root` shrank **`~6×` to `2.37 GiB`**!), `VERIFY PASS` in `150.67 s` (`0` leaks) |
| **Milestone 26 / 26b / 26c** | `7c691af`, `ddb64cf`, `c3d5cd0` | All 16 Codex `gpt-6.2-astra xhigh` findings fixed + **`O(1)` `EpochAllocator` (`43.0%` CPU flamegraph bomb → `0%`!)** + off-Core-0 `SpeculativeBundle` drop + in-RAM `Empty`/`SingleLeaf` direct deltas | **-40.6% to -41.5% total CPU** (`13,913 → 8,263` ccd16, `18,841 → 11,031` cold); **first-ever `all128` mean win over `12 GiB` RocksDB (`69.76 vs 70.26 ms`)**; new warm `ccd16` record **`23.65 ms`** (`p50 = 20.93 ms`) |
| **Milestone 27** | `cd0ac6d` | Zero-copy in-place `KvPageView::decode`, eliminated `506 ms` redundant `CowTx` `KvPageView::decode`, zero-merge sharded `SpeculativeBundle` + bounded off-Core-0 `FlatBlockUpdate` drop, parallel `v6_coloc_phys_keys`, `4×` L1 anchor `OverlayBloom` + zero-clone RAM probes, AVX-512 pure-leaf child branch batching + batched `split_accums` | `199/199` tests, `300/300` VOPR, `0` P0/P1 Astra findings; **496 GiB Mainnet benchmark + fresh flamegraph queued on `concrete-ci2`** |
| **Milestone 28** | `01a7973` | Non-cancelling promoted `finish()` drain (`promote_speculative_queue_for`, isolated `prefetch_cancelled`, `SpecJobRunningGuard`, `FinishCleanupGuard`), full wall-clock `V2SessionTelemetry` phase breakdown, `map_batch` `catch_unwind` panic-deadlock fix, lock-checked `!cancelled` speculative enqueues | `200/200` tests, `300/300` VOPR (v6 `4.23 s`, v5 `4.25 s`, v4 `4.13 s`), `0` clippy warnings, `9/9` two-round Codex Astra findings fixed |
| **Milestone 29** | `302d0b3` | Zero-Core-0-I/O `submit_contract_storage_overlap[_owned]` (`ContractAccountUpdate::Unchanged`, 100% non-blocking shard actor), parent-location-first `coalesce_job` routing Format v6 `CoLocated` `D=0` & `CoLocatedSplitBranchAt` `D=1..=2` straight into `physical_root`'s coalesced `io_uring` wave | **496 GiB Mainnet 2-round `AB/BA` NEW RECORDS:** `ccd16` `steady = 22.17 ms` (`-4.00 ms` / `-15.3%` vs M26b; `SPEC=64 W=4` **`21.76 ms`**, `all128 p99 = 57.50 ms` = **`6.31×` better than RocksDB**, `setup+exec = 11.33 vs 11.12 ms`!); `cold_mask6t` `steady = 47.85 ms` (`-2.84 ms` vs M26b, `all128 = 67.11 ms` / `66.41 ms` tuned, `p99 = 127.30 ms` = **`4.41×` better**, `5.12 GiB` RSS **`-61.6%`**); `M28_TELEM` exposed exact `finish()` split (`v4_wave = 2.90/4.37 ms`, `stor_m = 2.32/4.85 ms`, `state_m = 1.23/2.55 ms`, `parent = 0.04 ms`!) |
| **Milestone 30** | `d9e54d2` | Single-descent range-partitioned `CowTx::apply_ops_batch` & `apply_ops_batch_root` (linear `O(N+M)` leaf merge, attacking `CheckpointActor` `35.6%` CPU) + all 5 Codex Astra fixes (P0 2-leaf FanOut committed-sibling collapse, P1 multi-level delete-all seam rebalance, interior split rebalance, v6 bulk co-location, `shrink_to_fit`) | `202/202` tests, `300/300` async Swarm VOPR, `720/720` deep all-format VOPR, `0` clippy warnings, `0` unsafe outside `uring.rs` |
| **Milestone 31** | `f30c167` | Dedicated O(1) Clock-LRU `QueueKind::PinnedLeaf` (`Shard::pinned_leaves`) with `25%` `pinned_leaf_floor` against retired CoW branches, monotonic CAS `bump_freq_saturating`, complete Format v6 `merkle_root` wiring (incl. checkpoint dirty leaf admit `512 -> 8,192` & `CowTx::read_committed`), `run_unified_wave` `n >= 16` parallelization, zero-clone `stor_deep_seeds` + all 6 Codex Astra P2s | **496 GiB Mainnet NEW WARM RECORDS:** `ccd16` `steady = 21.02 ms` telem / `21.63 ms` 2-round AB/BA (**`p50 = 19.52 ms`** — first sub-20 ms p50!, `all128 = 36.28 vs 35.85 ms` RocksDB — only `+0.43 ms` away!, `all128 15-30M = 48.29 vs 51.63 ms` `-3.34 ms` WIN, `all128 p99 = 48.34–53.83 ms` = **`6.84×–7.5×` lower tail**!); per-block telemetry exposed the **Format v6 `D = 2..6` storage anchor prefetch black-hole** (`blk 26539932`: `b=696/706`, `sr=219/227` yet `v4w=6.22 ms / 1002k`!) |
| **Milestone 32** | `a435784` | Fixed Format v6 `batch_prefetch_storage_anchors_guided` `D = 2..6` drop-bug + `CoLocatedSplitBranchAt` warming in `V2PrefetchActor`/`SessionContractUpdate`, fixed cold-v6 `prefetched_storage_anchors` dedup poisoning & overlay-first `D=0` lookup, anti-starvation 1-worker `prefetch_jobs` lane (`effective_exec_spec_cap >= 2`) + `catch_unwind` worker panic containment, `hit_nib_mask` skip in `v4w`/`coloc`, raised `admit_missing_leaves_pinned` scoped-thread threshold `16 -> 96` | **496 GiB Mainnet 2-round `AB/BA` ALL-TIME RECORDS (128/128 bit-identical):** `ccd16` `steady = 20.88 ms` (`r1`: **`20.57 ms`**, **`p50 = 18.57 ms`**, `drain = 8.48–8.73 ms` `-0.67 ms` vs M31, `all128 = 35.81 vs 35.35 ms` RocksDB, WIN `15-30M` `48.11 vs 50.60 ms` & `45+M` `35.51 vs 35.65 ms`, `all128 p99 = 49.41 vs 367.48 ms` **`7.44×` lower**!); `cold_mask6t` `steady = 47.95 ms` (`telem`: **`47.58 ms`**, `p50 = 44.19 ms`, **`drain = 14.34 ms`** `-1.19 ms` vs M31, `all128 p95 = 104.37 vs 113.33 ms` `-8.96 ms` WIN, `all128 p99 = 125.61 vs 545.74 ms` **`4.34×` lower**!); `[M28_TELEM]` confirmed `v4w_k` slashed **`-40.3%`** (`211→126` warm / `361→216` cold) & `blk 26539932` `v4w_k` `-82.7%` (`1002→173`)! |
| **Milestone 33** | *(committing)* | `merkle_root`-first `V2PrefetchActor` ordering (keeping `prefetch_account_ranges` strictly `account_only=true`), 2-worker `prefetch_jobs` reservation on `>=12c` (`max_exec_spec_workers >= 6`), single `v4_{stor,state}_ram` preloaded map (zero double clones, leaving unconfirmed deep-cache misses `Vacant`), exact `D=4` `hit_b4` filter (fixing `precombined_l3` false-skip on late `storage_work` contracts), `next_keys.is_empty()` descent fix + periodic incremental mega-contract speculative submits in `ethrexdb_hybrid.rs` | `205/205` tests, `300/300` async Swarm VOPR, `0` clippy warnings, `0` unsafe outside `uring.rs`, all 5 Codex Astra findings resolved (1 P1 + 4 P2s); **496 GiB Mainnet build & A/B (`MEGA=0` vs `MEGA=12 STRIDE=6`) launching next** |

### `ethrexdb` Dead-Ends / Lessons Learned
1. **1.61 GiB AllStorage Ribbon `.sflt` vs 64 MiB L3-Hot Ribbon:** On 496 GiB Mainnet, training a `64–67 MiB` Ribbon filter strictly on top empty-SLOAD DeFi contracts (`~816–880` contracts, `~71.7M` slots) beat the `1.61 GiB` AllStorage Ribbon on BOTH `ccd16` and `cold_mask6t` while saving `~1.55 GiB` RAM (stays L3-hot + leaves RAM for `S3FifoPageCache`).
2. **`ethrexdb-filter --budget-mib 64` naive slot-count Top-K:** Greedily picking the largest contracts by total slot count picked only 3 giant contracts (`68.5M` slots) instead of the `816` contracts actually causing empty SLOAD misses — `empty_sload_tracker`-guided `build_storage_filter_l3_hot` is strictly superior.
3. **`AlignedPage` `#[repr(C, align(4096))]`:** Silently doubled `Arc<AlignedPage>` heap footprint (`8,192 B` per 4 KiB page) AND triggered LLVM 21 / `rustc 1.93` dynamic stack-realignment `movaps` SIGSEGV. Keep `AlignedPage` `align(16)` and isolate 4 KiB DMA alignment strictly to heap-only `DmaPage` inside `src/io/uring.rs`.
4. **Strict `spec_state > spec_storage` priority under exec worker cap (M19):** Starved heavy mega-contract `SessionContractUpdate` (`stor_ready` fell `75.1% → 31.8%`); fixed with alternating 1:1 / adaptive backlog scheduling in M20b/M25.
5. **Unbounded `O(N^2)` linear extent scans in `EpochAllocator` under pinned snapshots:** Invisible in small unit tests, burned `43.0%` of ALL 16-core CPU on real 496 GiB Mainnet checkpoints until caught by `pprof` flamegraph and replaced by `O(1)` amortized `min_death_generation` + monotonic cursors in M26b.

---

## Track 2 — `lambdaclass/ethrex` (Live Eth Labs `UTILITY` 64 GiB 16c & `SIGMA` 32 GiB 6c vs Nethermind / Reth)

### Current Live Eth Labs Standing (`aff30915` / `#7907`)

| Tier | `ethrex` | Nethermind | Reth | Status |
|---|---:|---:|---:|---|
| **`UTILITY` (64 GiB, 16c)** | **`14.22 ms`** (`2,143 Mgas/s`) | `15.79 ms` | `~33.5 ms` | **#1 (`-9.93%` vs NM, `2.36×` vs Reth)** |
| **`SIGMA` (32 GiB, 6c)** | `22.54 ms` (`1,349 Mgas/s`, **`p99 70 ms`**) | `21.13 ms` (`p99 85 ms`) | `~29.8 ms` | **Win `p99` (`-17.6%`), closing `+1.41 ms` (`+6.67%`) mean gap** |

### Chronological `ethrex` PRs & Outcomes

| PR / Commit | Summary | Verdict |
|---|---|---|
| `#7881` (`1405eaa6`) | Head-sync mempool seeding, `SpeculativeSlotIndex` publish, priority-tiered trie prewarming | **MERGED (WIN)** |
| `#7885` (`78012c5d`) | Unified per-account storage slot metadata in 48 B `SlotEntry` | **MERGED (WIN)** |
| `#7886` (`158f334c`) | Removed unbounded RocksDB trie fallback after handoff budget exhaustion | **MERGED (WIN)** |
| `#7887` → reverted `#7888` (`867988d5`) | Same-block cold trie batching + cold burst slot coalescing + high-gas receipts streaming | **REVERTED** — regressed live mainnet Eth Labs `15–30M` warm blocks due to false-positive cold-streak triggering |
| `#7890` (`10de4df4`) | Fused top-15 Solidity/Yul superinstructions inline in LEVM TCO dispatch | **MERGED (WIN)** |
| `#7891` (`40adf1a7`) | Single-pass streaming `engine_newPayloadV3/V4` ingress + overlapped withdrawals root | **MERGED (WIN)** |
| `#7893` (`e3824c80`) | Cached `disk_state_root` for zero-snapshot checks + persistent merkle/warmer coordinator threads | **MERGED (WIN)** |
| `#7894` (`65fc5eeb`) | Unified per-tx `VmScratch` & `execute_fresh`, deferred `Code::clone` in `CALL`, `SpeculativeSlotIndex` bloom | **MERGED (WIN)** |
| `#7895` (`a7e057cf`) | Compact inline `Nibbles` (`48 → 32 B`) + allocation-free `prefetch_sorted` / `multi_get_decoded` | **MERGED (WIN)** |
| `#7901` (`2da476c3`) | Fixed state CF L0 compaction trigger, 2 GiB base level, flush cache warming, I/O starvation | **MERGED (WIN)** |
| `#7903` (`463279a2`) | 6-core SIGMA merkle worker budgets `(2, 4, 6)` + `PrewarmedTrieHandoff` tuning | **MERGED (WIN)** |
| `#7907` (`aff30915`) | Zero-store-probe `WarmedTx` apply, single-probe holds, flat `AccountSlotReads` | **MERGED (WIN — pushed UTILITY to `14.22 ms`, `#1` by `-9.93%`!)** |
| **SIGMA PR A (`use_direct_reads = true`)** | Constrained `<= 32 GiB` RocksDB `use_direct_reads = true` (tested at `14 GiB` on `cold_mask6t`) | **REJECTED (DEAD-END)** — Confirmed Codex Astra's RocksDB `10.4.2` blocking `MultiRead` finding: faster `exec` (`23.80 vs 24.30 ms`) & cold `all128` (`64.85 ms`), **but regressed `drain` `+1.49 ms` (`7.99 vs 6.50 ms`) and `steady` `+1.04 ms` (`33.25 vs 32.21 ms`)** |
| **SIGMA PR C (`trie_cold` + Wave-1→2 pivot)** | Decoupled `SpeculativeTrieBatch` via `account_trie_cold_streak` + adaptive Wave-1→2 pivot on `<= 7` CPUs | **REJECTED (DEAD-END)** — Regressed `cold_mask6t` by **`+7.17 ms` isolated (`39.63 vs 32.46 ms`)** and **`+0.86 ms` stacked (`33.07 vs 32.21 ms`)** (same warm-block contention trap as reverted `#7887`) |
| **SIGMA `14 GiB` Buffered `HyperClockCache`** | Raise `24..=32 GiB` SIGMA `HyperClockCache` cap `10 → 14 GiB` (buffered, zero `O_DIRECT`) | **NO SIGNAL ON 128-BLOCK REPLAY (NOT SHIPPED)** — Clean pair `r1` was flat (`base_10g 34.33 ms` vs `base_14g 34.72 ms`, `all128 71.20 vs 71.25 ms`, `+1.47 GiB` RSS); `r2` had a `gha` NVMe spike on `base_10g` (`39.85 ms`). Do not ship speculative cache increases without verified steady-state gain |
