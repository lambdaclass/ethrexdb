# Storage Merkle hashing under uneven writes

A late transaction can change a single slot after a session has already hashed a large contract. EthrexDB previously reused the result for the whole contract or for a matching first hex digit of the storage key. A mismatch could leave one worker hashing a large part of the tree while the others waited.

## What changes

- **Reuse at depth two.** When a first-digit branch misses, compare the sorted writes under each two-digit prefix against the speculative writes for the same parent, account and storage generation. Reuse the child summary and its descendant anchor changes only on an exact match, including values and deletions. Start the other children from the original parent. Recompute the shared branch after the workers finish. `stor_d2_hits` counts the extra children reused.
- **Parallel hashing at depth three.** A two-digit prefix qualifies if it spans multiple third digits and has at least `max(32, ceil(pending mutations / (2 × workers)))` writes. This limits the number of additional branches to twice the available parallelism, including the caller. Each qualifying branch creates at most 16 independent jobs on the existing pool. `stor_d3_splits` counts the branches subdivided.

These paths use resolved interior branches in memory. Fresh or wiped storage, co-located branches and missing or stale parent data fall back to the existing paths. The planner adds no persistent cache or format change. Neither path requires a Block-Level Access List. Only the reuse path needs speculative work.

## Reproducing the comparison

Run `cargo run --release --locked --example merkle_skew`. For a baseline, copy the same [example](../examples/merkle_skew.rs) into a checkout of `651cc52` and build it there as well. Pin both executables to the same CPUs with `taskset -c`, alternating which executable runs first in successive pairs.

The example uses one checkpointed v6 contract with 17,920 slots on an in-memory store. Each run discards five warmups, measures 40 calls to `session.finish()` per case, compares every result to a separately computed trie root and rolls back to the same parent. The timer excludes setup, speculative hashing before finish, root verification and rollback.

| Case | Writes | Distribution |
| --- | ---: | --- |
| Light | 4 | Four distinct first bytes |
| Spread | 256 | One write per first byte |
| One byte | 256 | One first byte, 16 third digits, no speculation |
| Late overwrite | 256 | One first digit, 16 second digits, one value changed after a 5 ms speculative window |

## Local results

On a Ryzen 9 9950X with Rust 1.99.1, each cell reports the median of eight paired speedups (baseline p50 divided by candidate p50). Higher is faster. Column headings are logical CPU masks. The last column uses both hardware threads on eight cores.

| Case | `2-7` | `10-15` | `0-15` | `8-15,24-31` |
| --- | ---: | ---: | ---: | ---: |
| Light | 1.02× | 0.98× | 1.00× | 1.00× |
| Spread | 1.02× | 0.99× | 1.01× | 1.01× |
| One byte | 2.20× | 2.13× | 1.72× | 2.27× |
| Late overwrite | 1.60× | 1.54× | 1.54× | 1.52× |

For example, on CPUs `10-15` the median run p50 dropped from 242 to 114 µs for one byte and from 286 to 189 µs for a late overwrite. The median run p95 fell from 256 to 128 µs and from 379 to 284 µs respectively. Spread p95 increased from 339 to 354 µs on that mask.

Both targeted cases improved in every pair. The controls were sensitive to system load. In an earlier trial on CPUs `0-15` before the final grouping change, spread measured 0.74× and baseline p50 varied from 344 to 703 µs. The slowdown did not repeat on that mask in the final run. Keep measuring tail latency under contention.

The keys deliberately share prefixes. A large contract with uniformly distributed hashed slots may rarely trigger the deeper split. The late overwrite also assumes enough time for speculative work to complete. Mainnet replay is still needed to measure how often each case occurs, the total CPU cost and the impact on block latency.

## Dependency-driven state hashing

Set `ETHREXDB_DEPENDENCY_MERKLE=1` before opening a v6 database to try the [data-driven task scheduling](https://www.cs.rice.edu/~vs3/PDF/DDT-ICPP2011.pdf) experiment. It defaults to off. The same binary can switch between runs using `Database::set_dependency_merkle_enabled(bool)`. The switch applies to all clones. Sample `Database::dependency_merkle_buckets()` before and after a run to count completed buckets, including any discarded builds. No new receipt fields, BALs or file changes are required.

The [plan](../src/db/state_plan.rs) counts outstanding whole-contract roots by three-nibble account prefix. The worker finishing the last input hashes that state bucket immediately against the pinned parent. A single owner needs no join lock. Shared buckets gather final edits under a per-bucket lock, then release it before sorting and hashing. The coordinator retains all account rows and skips only hashes returned by successful workers. Errors abort the build. There is no cross-block reuse of pending work.

The pilot requires the v6 anchor prefetch path, at least two workers and at least two tasks. Buckets containing split contracts, already-resolved speculative edits, deletions of accounts or other account-only edits stay on the existing path. Private branches keep their caller-controlled scheduler. The worker path can move work from state time to storage time and forgo some late prefetch or speculative reuse. Compare total drain and validation latency.

### Reproduce the warm experiment

```sh
cargo build --release --locked --example dependency_merkle
taskset -c 2-7 target/release/examples/dependency_merkle
```

The [example](../examples/dependency_merkle.rs) checkpoints 8,192 accounts in 128 deliberately populated buckets on an in-memory store. It adds one slot per modified owner, with no speculative hits. It alternates AB/BA on the same parent, discards ten warm-up pairs and times 100 pairs per workload. Each run checks both the state root against a separately constructed trie and the exact number of buckets executed by the pilot. The timer covers only `session.finish()`.

Median of four runs on six Ryzen 9 9950X cores. Percentages use the median of the four within-run reductions in p50.

| Dirty buckets | Owners per bucket | Baseline p50 (µs) | Pilot p50 (µs) | Reduction |
|---:|---:|---:|---:|---:|
| 8 | 1 | 37.45 | 30.60 | 18.2% |
| 32 | 1 | 91.45 | 74.20 | 18.3% |
| 32 | 2 | 137.60 | 115.10 | 16.0% |
| 128 | 1 | 278.85 | 225.70 | 19.1% |

All 16 p50 comparisons improved. One eight-bucket run had slightly worse p95 (43.4 to 43.5 µs). Every dirty bucket qualifies by construction. Before enabling by default, compare the same binary with the switch off and on over four paired Mainnet AB/BA rounds. Hold the read arena setting fixed within a pair. Record eligible work using the counter delta, total dirty buckets, warm and cold drain, end-to-end p50 and p99, CPU, RSS, I/O and snapshot pins. Require identical roots, receipts and validation decisions. Measure six cores first and sixteen second.
