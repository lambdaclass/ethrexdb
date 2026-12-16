# Sharing warm Merkle work

The clearest repeatable improvement in this experiment was full snapshot verification. Warm Merkle drain also fell, but the sixteen-thread replay is still well above the 1.5 ms goal. Cold six-thread p99 needs more work.

## Block replay

Four alternating three-way rounds on Ethrex `03fce6d3`. All times are milliseconds per block, averaged over the last 100 blocks in each run. The arrows compare `bc4ee89` with this branch. The last two columns give the RocksDB reference on the same client revision.

| Profile | Block time | Exposed Merkle drain | p95 | p99 | RocksDB block | RocksDB drain |
|---|---:|---:|---:|---:|---:|---:|
| Warm 6 | 20.819 → 18.798 | 4.186 → 3.641 | 38.20 → 34.28 | 41.71 → 38.15 | 28.756 | 5.035 |
| Warm 16 | 12.668 → 12.652 | 2.478 → 2.466 | 23.68 → 23.23 | 26.32 → 26.52 | 14.043 | 2.491 |
| Cold 6 | 29.252 → 29.343 | 5.464 → 5.398 | 56.18 → 56.86 | 62.80 → 65.34 | 45.222 | 10.048 |
| Cold 16 | 19.876 → 19.880 | 3.590 → 3.497 | 42.67 → 42.30 | 49.55 → 48.99 | 25.126 | 5.116 |

The warm six-thread candidate won all four rounds. Execution alone moved from 16.005 to 14.569 ms, accounting for most of that difference. In a separate four-round head-to-head repeat, execution was stable (13.866 → 13.865 ms), drain fell from 3.517 to 3.349 ms, and block time fell from 17.932 to 17.762 ms. The repeat is a better guide to the direct Merkle effect than attributing the entire 2.02 ms difference to the scheduler.

The warm sixteen-thread comparison split two wins each. Across those four pairs and another eight head-to-head pairs, mean block time moved from 12.599 to 12.551 ms and drain from 2.426 to 2.370 ms. Drain fell in nine pairs. Mean p99 rose from 26.44 to 26.88 ms. This is a small effect with a mixed tail.

The four cold six-thread rounds and eight additional pairs showed a small slowdown over the last 100 blocks (30.031 → 30.125 ms). Across all 128 blocks the average was flat (32.825 → 32.806 ms). Mean p99 fell by 0.62 ms, but one pair improved by 27.63 ms. The median paired p99 change was **+1.52 ms** and only four of twelve pairs improved. The cold non-regression goal is unproven.

Both EthrexDB builds finished blocks faster than RocksDB in all four profiles on this window. The results depend on the client revision, memory budgets and I/O modes. They cannot isolate the cost of an SSTORE or predict live client rankings.

Across all [128 recorded runs](./merkle-workers.csv), all 16,384 executions matched the 128 reference block hashes and state roots. The final candidate accounted for 40 runs (5,120 executions). Every EthrexDB run ended with zero prepared-read and snapshot pins. Peak process RSS on the six-thread candidate was 4,322.4 MiB, below the 8 GiB budget. These counts exclude warm-ups and separate CPU sampling runs.

## Where the warm time went

One additional instrumented replay per build and profile measured these means in microseconds. The timers nest. The shard wait includes indexing. Storage time includes preparation, running tasks and combining results. Adding the rows together would double-count work.

| Stage | 6 threads | 16 threads |
|---|---:|---:|
| Index during shard drain | 213 → 200 | 306 → 289 |
| Receive after indexing | 169 → 207 | 222 → 171 |
| Shard drain including setup and cleanup | 422 → 425 | 545 → 477 |
| Storage preparation | 183 → 210 | 180 → 246 |
| Worker phase including ready accounts | 2,035 → 1,955 | 726 → 724 |
| Longest individual task | 567 → 282 | 480 → 230 |
| Combining storage results | 41 → 68 | 25 → 74 |
| Total storage Merkle | 2,280 → 2,255 | 957 → 1,068 |
| Account Merkle | 251 → 233 | 121 → 122 |
| Publication | 177 → 172 | 233 → 249 |

Both warm builds skipped the bulk prefetch on all 100 measured blocks. On six and sixteen threads respectively the new planner reused 43.44 and 50.64 depth-two groups per block and split 0.01 and 1.18 depth-two parents into depth-three work. Both counters were zero on the baseline.

The longest task roughly halved. More work went into planning and recombination, and the entire sixteen-thread worker phase barely changed. Lowering the split threshold further is unlikely to be enough. The next experiment should measure how much useful work each split removes against the cost of preparing and combining its children.

## Full snapshot verification

In a separate AB/BA comparison, the mean fell from **66.79 to 50.19 seconds** (24.9% less time). The two baseline times were 69.60 and 63.98 seconds. The two candidate times were 50.41 and 49.96 seconds. Each rebuilt the same root at block 26,539,877. Peak verifier RSS rose from 455.7 to 493.3 MiB. Total process CPU time rose from 1,059 to 1,184 CPU-seconds on average. The verifier trades more parallel CPU work for shorter wall time. The 15–25 second target remains open.

The main scan schedules up to 24 workers on disjoint account partitions. It can also reserve four hash lanes for a large contract. Each scanner splits a depth-three account bucket into 256 depth-five groups, keeping at most 1,024 accounts per active batch and two branch frames. Each contract's storage root is still checked before its account enters the batch. Small storage groups batch up to 256 slots. Each extra hash lane can batch up to 32,768 slots. Larger groups replay the buffered prefix into the ordered streaming fold and continue there. Trees without a disjoint fan-out root retain the ordered scan.

For this test the process saw 30 logical CPUs. Build the library in release mode. Open a restored snapshot using `IoUringDirectStore::open_with_options("ethrexdb.dat", 256, 4, true)` with automatic and asynchronous checkpoints disabled. Time only `Database::verify_inline_merkle_v2()` and require equality with `head_block().state_root` (`0x9b5a03b481f4835d3ca9575c84654c73ea96d6502e6cf614d4eac671e5b18f45`). Measure process memory and CPU with `/usr/bin/time -v`.

## CPU profile

One separate warm pass per build and thread count sampled userspace cycles at 999 Hz with `perf record`. Shares are relative to the indicated thread group. The profiles include startup and all 128 blocks. A change in share alone does not establish a change in absolute cost.

| Threads | Coordinator single-input Keccak | Worker single-input Keccak | Worker batch Keccak |
|---|---:|---:|---:|
| 6 | 23.45% → 22.36% | 14.65% → 14.13% | 2.23% → 2.81% |
| 16 | 15.17% → 17.00% | 10.57% → 9.80% | 1.76% → 1.72% |

The previous overlay index function accounted for 3.86% and 5.05% of coordinator samples respectively. It no longer appeared separately in the candidate profile. Inlining can move those samples into callers. Single-input Keccak remains a major cost on both profiles. The measurements do not show a general shift to full SIMD lanes.

## Why the warm plan changed

In `bc4ee89`, a warm session bypasses the bulk read of Merkle anchors. That saved I/O preparation time, but the scheduler also lost the branch summaries it needed to divide work. A worker could end up hashing an entire contract prefix alone.

The new planner looks for interior branches in the pinned overlays and a cache bound to the same physical root. It checks the storage generation and honors tombstones. A missing branch, a co-located branch or a wipe stays on the ordinary path. Only a changed group needs inspection. A speculative result is reusable only for the same generation and identical ordered writes, including deletions.

The previous [depth-three trace](./merkle-drain.md) found at most 18 writes under one depth-two prefix. The old threshold was at least 32. On warm sessions the new minimum is eight, rising with the number of pending writes per worker. A split needs at least two different children. At most twice the worker count in depth-two parents can split one level deeper. Deliberately concentrated writes exercise this path in [the rollback and proof test](../tests/merkle_skew.rs).

Workers share ranges in one sorted write vector per split contract. The queue consumes the original task vector in weight order and restores results to their input positions. The indexer reuses a bounded owner table, skips sorting ordered input and reconstructs each slot hash from the full path. The overlay index can extend an exact sequence of immutable layers. Replacing any layer or shortening the sequence forces a rebuild. Weak references protect the identity comparison without retaining live state.

Two-leaf account and storage tries now batch independent leaf hashes. Inline values stay inline. The AVX-512 implementation has a two-lane tail for pairs. Larger groups can use four or eight lanes. A parent still needs the encoded child references before its hash can start. Account buckets with no pending storage already run alongside storage work. Dependent account buckets still wait for their storage roots.

Wide, warm pools with promoted jobs wait up to 650 µs from the start of finish, down from 1,200 µs. Small pools keep 450 µs. Direct I/O retains its previous deadlines. The scheduler still uses a mutex, and some task cleanup still runs on the caller.

## What happened to the earlier cold p99 spike

In [round 10 of finalsix12](./merkle-drain.csv), the six-thread p99 moved from 62.03 to 73.35 ms. The two percentiles refer to different blocks. Comparing each block with itself puts the extra time in execution.

| Mainnet height | Block time, ms | Execution, ms | Exposed drain, ms |
|---|---:|---:|---:|
| 26,539,919 | 58.18 → 73.35 | 37.60 → 54.96 | 20.07 → 17.77 |
| 26,539,932 | 62.03 → 73.89 | 53.39 → 65.05 | 8.06 → 8.24 |

The [per-block counters](./merkle-cold-tail.csv) show more cold reads after read-ahead began on both blocks (91 → 233 and 78 → 185). In the new four-round comparison, block 26,539,919 had two slow executions on the candidate and one on the baseline. The three slow executions recorded 612–644 late reads and took 80.80–86.09 ms. The other five recorded 73–174 late reads and took 33.83–45.05 ms.

On eight additional pairs, the correlation between execution time and late reads at 26,539,919 was 0.996. At 26,539,932 it was −0.018. This suggests a specific read-ahead problem worth reproducing at the first height. The second block needs separate investigation.

Ethrex [counts late reads](https://github.com/lambdaclass/ethrex/blob/03fce6d3/crates/vm/backends/levm/mod.rs#L6197-L6226) after read-ahead starts for an armed transaction. These are client classifications. A cold read need not be a physical device operation. The next useful trace would join transaction position, prediction time, page readiness and first consumption. The existing logs cannot separate queueing, eviction or lock contention.

## Reproduction

Follow the [previous replay protocol](./merkle-drain.md#how-to-reproduce-the-replay) with Ethrex `03fce6d3`, EthrexDB `bc4ee89` as the baseline and this branch as the candidate. Both executables log successful state root validation. Both EthrexDB configurations use 4 GiB with the same leaf directory and trained filter. RocksDB uses the baseline executable with a 4 GiB block cache on six threads and 12 GiB on sixteen. The host was shared. The lock serializes benchmark runs but cannot remove all system load.

Restore the parent at 26,539,877 before every run. For warm measurements first run two untimed passes per arm. Cold measurements request file cache eviction and use direct I/O for EthrexDB. RocksDB uses buffered I/O. Each run covers the same 128 blocks through 26,540,005. Discard 28 for timing and use all 128 for validation. The SHA-256 of the ordered height and root pairs is `4f5a73dd34a0e7cd3574b0718ad7153d8ac1f10aa8768bf1f53aec695deb2f03` using the previous serialization.

[Per-run CSV](./merkle-workers.csv) preserves run order within each profile. The final series alternates baseline, candidate, RocksDB and the reverse order over four rounds. The reported p95 and p99 are means of per-run percentiles. The diagnostic series enable the existing M28 telemetry and stay separate from latency comparisons.

| Series | Build |
|---|---|
| `anatomy` | Baseline diagnostics |
| `metrics`, `pilot` | Selective branches, paired leaves and owner indexing |
| `metrics2`, `pilot2` | Also reuse the overlay index and consume the queue in place |
| `metrics3`, `pilot3` | Also share mutation ranges and test shorter 650 and 330 µs deadlines |
| `trace`, `final` | Retain 450 µs on small pools and use 650 µs on wide warm pools with promoted work |

The two-round pilots informed tuning. Only the final four-round comparison estimates the combined effect. The snapshot verifier runs separately from normal block commits.

The `repeat` series adds four warm six-thread pairs and eight warm sixteen-thread pairs without RocksDB. The `tail` series adds eight cold six-thread pairs.

An unrelated log message interrupted one copy of a RocksDB root in the last warm six-thread round. Another copy of that root matched. We excluded the run and restarted that three-way round under the benchmark lock. The new parser requires a complete 64-digit hash. Every retained run must contain all 128 heights in order.

| Release executable | SHA-256 |
|---|---|
| Baseline and RocksDB | `6dbf9b3444eec79e72113dbc01df79d5d6dd9276a8c3ac76623aae19c83e6417` |
| Candidate | `c12f1006bc7a62cd79f4f4d80f8c91ed70f9390d7515818aead1ccd1195ab1c5` |
