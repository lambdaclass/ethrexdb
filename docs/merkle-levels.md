# Merkle scheduling and snapshot verification

The warm sixteen-core replay missed the 1.5 ms drain target. On sixteen threads the combined candidate moved warm drain from 2.351 to 2.346 ms. It reduced cold six-thread p99 by 6.34 ms but increased warm six-thread p99 by 1.74 ms. Keep the scheduler and publication changes experimental. Snapshot verification saved 16.38 seconds on the full database. Its separate cold replay missed the p99 gate.

## What changed

All measurements use `5dfbc5a` as the replay baseline. The builds are separate comparisons against that baseline. Subtracting the changes across different pairs would mix results from different runs.

* `6ab8801` is the [snapshot verifier](https://github.com/lambdaclass/ethrexdb/pull/5) alone. It groups complete account prefixes and verifies every account's storage root before consuming it. Large inputs fall back to ordered streaming.
* `8eb8614` fills SIMD lanes across independent parents already available at a common reduction level. It batches leaf and extension references for split storage contracts and the upper account trie. Small contracts processed in separate recursive worker calls still hash independently.
* `67b1237` adds atomic task claims, preserves ordered results and defers disposal of bounded batches on the existing worker pool.
* `622a875` also assembles private account anchor maps while storage or account work remains. Late updates and tombstones take precedence. The maps become visible only with the completed overlay.
* `5d38412` updates only the test harness. All four concurrent storage filter readers must observe a live head before the remaining commits.

## Paired Mainnet replay

Ethrex `03fce6d3` replayed Mainnet blocks 26,539,878 through 26,540,005 on concrete-ci2 with a 4 GiB cache, the leaf index and a trained 64 MiB storage filter. Warm runs used buffered reads after two untimed warmups per binary. Cold runs used direct I/O. Even rounds ran baseline first and odd rounds ran candidate first. No timing probes or CPU profiling were enabled in timed trials.

[Individual timed runs](./merkle-levels.csv) include CPU seconds for the process and peak RSS. Latency is the average across runs of each statistic on the final 100 blocks. The p99 column reports the mean of the per-run percentiles. The same blocks recur, so these are repeated timings of one workload. Wins count pairs with lower mean block time. Values run from baseline to candidate.

| Build | Profile | Pairs | Block ms | Drain ms | p95 ms | p99 ms | CPU s | Peak MiB | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6ab8801 | Warm 6 | 4 | 18.993 → 19.011 | 3.997 → 4.026 | 34.447 → 35.800 | 39.060 → 38.465 | 14.798 → 14.801 | 4195 | 2 |
| 6ab8801 | Warm 16 | 4 | 11.784 → 11.733 | 2.309 → 2.275 | 22.845 → 22.678 | 25.725 → 24.723 | 18.485 → 18.287 | 4342 | 3 |
| 6ab8801 | Cold 6 | 12 | 29.760 → 29.826 | 5.864 → 5.884 | 59.053 → 59.620 | 66.705 → 68.151 | 18.674 → 18.603 | 4258 | 5 |
| 6ab8801 | Cold 16 | 12 | 19.831 → 20.061 | 3.696 → 3.761 | 42.817 → 43.005 | 48.623 → 51.978 | 22.067 → 22.252 | 4420 | 3 |
| 8eb8614 | Warm 6 | 6 | 19.119 → 19.122 | 4.015 → 4.097 | 34.725 → 34.582 | 39.508 → 38.918 | 14.840 → 14.829 | 4187 | 4 |
| 8eb8614 | Warm 16 | 6 | 11.693 → 11.629 | 2.292 → 2.242 | 22.138 → 21.808 | 24.880 → 24.178 | 18.277 → 18.269 | 4350 | 3 |
| 8eb8614 | Cold 6 | 4 | 30.789 → 30.566 | 6.290 → 6.261 | 60.450 → 60.583 | 75.897 → 67.638 | 18.925 → 19.086 | 4221 | 3 |
| 8eb8614 | Cold 16 | 4 | 19.790 → 19.841 | 3.678 → 3.752 | 43.145 → 42.465 | 49.370 → 47.892 | 22.017 → 22.114 | 4372 | 1 |
| 67b1237 | Warm 6 | 2 | 18.065 → 18.578 | 3.564 → 3.734 | 33.170 → 35.405 | 38.265 → 39.040 | 14.288 → 14.639 | 4230 | 0 |
| 67b1237 | Warm 16 | 2 | 12.003 → 11.994 | 2.373 → 2.365 | 21.635 → 23.505 | 25.735 → 24.945 | 18.532 → 18.560 | 4332 | 1 |
| 622a875 | Warm 6 | 4 | 19.095 → 19.253 | 4.034 → 4.127 | 34.350 → 34.278 | 37.707 → 39.445 | 14.854 → 14.941 | 4183 | 1 |
| 622a875 | Warm 16 | 4 | 11.870 → 11.874 | 2.351 → 2.346 | 22.668 → 22.047 | 24.370 → 24.998 | 18.498 → 18.454 | 4335 | 2 |
| 622a875 | Cold 6 | 4 | 31.146 → 30.926 | 6.392 → 6.371 | 61.852 → 59.682 | 74.882 → 68.545 | 19.114 → 19.054 | 4220 | 3 |
| 622a875 | Cold 16 | 4 | 19.570 → 19.610 | 3.519 → 3.533 | 42.015 → 41.883 | 50.010 → 50.227 | 21.844 → 21.756 | 4386 | 2 |

All 18,432 timed block executions returned the expected full state root for their height and ended with zero snapshot and prepared-read pins. Peak six-thread process RSS across all builds was 4,258 MiB. These counts exclude warmups, timing probes and CPU profiling.

The verifier comparison includes eight extra cold pairs per profile after the first four pairs. SIMD alone includes two preliminary warm pairs and four further pairs per profile. The scheduler screening used two warm pairs. The combined build used four pairs per profile.

## Where the drain went

Separate warm runs of the combined build used timing probes around the coordinator, the overlay builder and the session return. They are diagnostic runs, excluded from the latency comparisons. The table shows mean microseconds across the final 100 blocks. Stages are consecutive. In the existing telemetry, indexing is inside shard drain and prefetch is inside storage Merkle. Adding those timers separately double counts both.

| Stage | 6 threads | 16 threads |
|---|---:|---:|
| Shard dispatch, indexing, replies and cancellation | 446.7 | 588.9 |
| Parent lookup and overlay setup | 184.4 | 230.2 |
| Storage Merkle including prep | 2708.2 | 1019.8 |
| Account Merkle | 316.3 | 138.0 |
| Partition summaries and prepare maps | 16.6 | 10.7 |
| Recompute the upper trie | 118.1 | 138.7 |
| Finish state and storage maps | 47.0 | 67.0 |
| Assemble overlay | 2.3 | 3.1 |
| Other build work and scope cleanup | 26.1 | 34.9 |
| Final publication, commit bookkeeping and return | 13.1 | 20.1 |
| Client drain outside the session timer | 234.9 | 102.5 |
| Total exposed drain | 4113.6 | 2353.9 |

Another diagnostic replay with the existing M28 timers recorded 310 µs of indexing and dispatch plus 331 µs waiting for shard replies on sixteen threads, compared with 312 and 288 µs on the baseline. On six threads the corresponding times were 231 and 207 µs, compared with 227 and 179 µs. The atomic cursor schedules Merkle tasks after shard replies. It cannot remove this earlier wait.

The time outside `finish()` is the difference between the client's drain timer and the session timer. It can include client work, thread wakeup, scheduling and measurement overhead. It does not measure mutex contention directly. The measured final publication and cleanup are too small to account for the originally suspected 450–500 µs gap.

A separate CPU profile sampled userspace cycles at 799 Hz during all 128 blocks, including startup. Each percentage is relative to the named group. Batch Keccak accounted for more coordinator cycles as a percentage of the total. Workers still spent a large share of cycles in single-input hashing. These samples do not establish an absolute time saving.

| Threads | Thread group | Single-input Keccak | Batch Keccak |
|---|---|---:|---:|
| 6 | Coordinator | 23.73% → 24.11% | 2.53% → 2.84% |
| 6 | Workers | 16.80% → 15.10% | 2.22% → 2.43% |
| 16 | Coordinator | 13.95% → 13.26% | 3.11% → 4.54% |
| 16 | Workers | 10.22% → 10.08% | 2.16% → 1.43% |

## Full snapshot verification

The verifier independently reconstructed the root of the snapshot at block 26,539,877 in all four runs, with 30 CPUs available. The snapshot root was `0x9b5a03b481f4835d3ca9575c84654c73ea96d6502e6cf614d4eac671e5b18f45`.

| Verifier | AB seconds | BA seconds | Mean seconds | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Baseline | 64.57 | 63.73 | 64.15 | 457 |
| Verifier only | 47.69 | 47.85 | 47.77 | 494 |

The **25.5% verification reduction** is independent of the bulk build. Ordinary replay never calls the snapshot verifier. The verifier build nevertheless measured higher cold p99 across twelve pairs per profile. The six-thread differences span −7.91 to +18.20 ms. The sixteen-thread differences span −6.70 to +9.92 ms. These timings do not identify the cause or establish zero regression.

## Bulk load

The complete original Snap Sync staging files were unavailable. The controlled comparison exported one complete first-byte subtree per shard (00, 10, …, f0) from the same Mainnet parent. This preserved all storage for each of 27,223,985 accounts, including 105,590,848 slots. The subset has its own root and may miss unusually large contracts or whole-database memory and I/O effects.

Each run rebuilt a new database with the same 16 input shards, 16 bulk workers and direct I/O. The build timer covers `bulk_load_v6_sharded_parallel`. A separate timer covers `verify_inline_merkle_v2`. The compaction control reverts only the change to `into_split16_v6_owned` on top of `5dfbc5a`.

| Comparison | Build | AB build s | BA build s | Mean build s | Mean verify s | Mean total s |
|---|---|---:|---:|---:|---:|---:|
| Requested revisions | 109dca4 | 19.813 | 20.549 | 20.181 | 7.612 | 27.794 |
| Requested revisions | 5dfbc5a | 20.564 | 19.985 | 20.275 | 6.523 | 26.798 |
| Reported upgrade | 109dca4 | 20.114 | 20.219 | 20.167 | 7.649 | 27.815 |
| Reported upgrade | 8b5fddc | 20.555 | 20.570 | 20.562 | 7.654 | 28.216 |
| Compaction control | 5dfbc5a with old compaction | 20.472 | 20.443 | 20.457 | 6.416 | 26.873 |
| Compaction control | 5dfbc5a | 20.171 | 20.277 | 20.224 | 6.455 | 26.679 |

All twelve builds produced 135,689,178 entries, 2,401,240 pages, a 9,835,487,232-byte file and subset root `0xd8b9b6d540deeaeb05939fd2133cd1a18727200df1e2f832598ef49e60d4a4fb`. Each verifier returned that root. Reverting only compaction made the build 0.23 seconds slower on average.

Separate build-only profiles at 997 Hz found similar shares on `109dca4` and `5dfbc5a`. Single-input Keccak was 20.11% and 20.35%, batch Keccak 16.34% and 16.21%, memory moves 8.66% and 8.81%, and the streaming storage builder's slot insertion 4.52% and 4.59%.

The reported upgrade added 0.40 seconds to the sample build and verification combined. This sample did not reproduce the reported 583 to 690.5 second increase. A full comparison needs identical staged inputs and separate times for staging reads, each shard's last write, durable sync and verification. In particular, the difference between the slowest shard and the median shard can reveal a delay that a balanced subset misses.
