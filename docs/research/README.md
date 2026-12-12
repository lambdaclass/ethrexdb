# Performance Research & Idea Triage (`ethrex` + `ethrexdb`)

> Organized evaluation of proposed optimization ideas across both `ethrexdb` and `lambdaclass/ethrex` (`SIGMA` 32 GiB / `UTILITY` 64 GiB), separating real measured bottlenecks from low-ROI microbenchmarks.

## Folder Structure
- [`docs/logs/EXPERIMENT_LOG.md`](../logs/EXPERIMENT_LOG.md): Chronological record of all shipped optimizations, exact 496 GiB Mainnet & Eth Labs A/B numbers, flamegraph findings, and dead-ends/reverts.
- [`docs/research/README.md`](./README.md): Architecture notes and ROI/soundness triage for candidate performance ideas.
- Root repo docs (`README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `ROADMAP.md`): Core specification, release changelog, and roadmap.

---

## Triage of Proposed `ethrex` Ideas (Dec 2026)

| Idea | Soundness | Real-World ROI | Priority | Assessment |
|---|---|---|---|---|
| **1. Deletion-aware trie prefetching** (anticipate untouched sibling read when deleting a 2-child branch) | **Sound** | `~0.1–0.3 ms` SIGMA, `~0.02 ms` UTILITY | **Medium-Low (After SIGMA PR A+B+C)** | Valid MPT collapse case, but only ~10–15% of Mainnet SSTOREs are `X → 0` deletions and only a fraction hit a cold 2-child branch. Cross-contract level-batched `STORAGE_TRIE_NODES` BFS (PR B) hits *every* 1–7 slot contract on *every* block first (`-0.4 to -0.9 ms`). |
| **2. Event-driven Wave-2 speculation** (64 KiB reverse dependency bitmap instead of scanning `<= 128` upcoming txs) | **Watch staleness/locking** | Low unless `pprof` proves Wave-2 scan `> 0.2 ms` | **Low (Defer)** | `ethrex` already ships `SpeculativeSlotIndex` bloom (`#7894`), so scanning `<= 128` txs in L1 is only `~5–15 µs`. On 6-core SIGMA the real Wave-2 bottleneck is that concurrent Wave-2 is disabled until 100% of Wave-1 finishes (`fast_cpus >= 8`) — dynamic Wave-2 pivot (PR C) fixes the real stall directly. |
| **3. Direct encoded RLP branch mutation** (`127 ns → 56 ns` in-place RLP splicing) | **High consensus-bug surface** | `~0.03–0.05 ms` wall time (`80 ns × 2,000 / 4–8 threads`) | **Very Low (Skip)** | Variable-length RLP list prefixes (`0xf8`/`0xf9`) + `< 32 B` inline vs `0xa0 || 32 B` hash splicing add high consensus risk for negligible wall-time gain. `ethrexdb` Format v6 already bypasses RocksDB trie nodes entirely, and RocksDB wall time is dominated by NVMe I/O + Keccak-256. |

---

## Active Top-Priority Queue (Highest Measured Millisecond ROI)

### Track A — `ethrexdb` (Beat `12 GiB` RocksDB on Steady Mean Too)
1. **Milestone 27 (`cd0ac6d`, benchmarking now on 496 GiB Mainnet):** Zero-copy `KvPageView::decode`, `CowTx` verified cached views (`-506 ms` CheckpointActor CPU), zero-merge sharded `SpeculativeBundle`, parallel `v6_coloc_phys_keys`, `4×` L1 anchor `OverlayBloom` + zero-clone RAM probes, AVX-512 pure-leaf child branch batching.
2. **Next (Guided by M27 `pprof` flamegraph):** Eliminate remaining `exec` cold I/O waits (pre-block batched `io_uring` `multi_get_mixed_direct` warmer + zero-RLP direct LEVM reads) and push `v4_wave`/`finish()` drain under `5 ms`.

### Track B — `lambdaclass/ethrex` (`SIGMA` 32 GiB vs Nethermind, Closing `+1.41 ms`)
1. **PR A (In Progress):** Constrained `<= 32 GiB` `use_direct_reads = true` + `14 GiB` `HyperClockCache` (`-0.8 to -1.8 ms` SIGMA, `0` UTILITY change).
2. **PR B (In Progress):** Cross-contract level-batched `STORAGE_TRIE_NODES` BFS for local 1–7 slot storage tries (`-0.4 to -0.9 ms` SIGMA).
3. **PR C (Next):** `account_trie_cold_streak`-gated `SpeculativeTrieBatch` + dynamic Wave-2 worker pivot on 6-core SIGMA (`-0.5 to -1.1 ms` live SIGMA).
4. **PR D (Optional):** `verify_checksums = false` on Keccak-authenticated trie CFs + `prewarm_pool_threads(6) = 3` + deletion-aware sibling prefetch.
