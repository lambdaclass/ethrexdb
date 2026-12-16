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

We retired the [data-driven scheduling](https://www.cs.rice.edu/~vs3/PDF/DDT-ICPP2011.pdf) pilot. It let the worker completing the last storage root hash its account bucket. The synthetic benchmark made every bucket eligible and reduced median finish time by 16–19%. In the Ethrex team's four paired Mainnet rounds on `109dca4`, the warm 16-thread profile lost all four rounds (+0.134 ms per block). The other profiles were flat.

Independent account buckets still run alongside storage jobs. The [differential test](../soundness/tests/merkle_plans.rs) compares shared and mixed buckets against a separately constructed trie, including stale predictions, proofs, rollback, wipes, checkpoint and reopen.

## Measuring the worker deadline

Use `ETHREXDB_M28_TELEMETRY=1` for a separate diagnostic replay. In `[EDB_DRAIN]`, `work_items` counts submitted account edits, slot edits and wipes before deduplication. The deadline runs from the start of finish. Indexing overlaps work on the shards, which can reply before the deadline. Compare `recv_us` with storage hashing, total drain and block latency on the same blocks. An earlier reply can leave useful work unfinished. See the [paired deadline trials](./rocksdb-replay.md#worker-deadlines).

## In-place branch compaction

When building an owned v6 anchor, we now compact only entries containing a nested split. Existing compact siblings stay in place. The routing decision still distinguishes a co-located leaf split from an interior branch.

We built the same `merkle_skew` example before and after this change and ran `taskset -c 2-7 target/release/examples/merkle_skew --overlay` in 24 alternating AB/BA pairs. Each arm checked roots against the independent oracle and measured 40 updates per case after five warmups. Times below are medians of per-run finish times in µs.

| Case | p50 before → after | p95 before → after | Lower p50 |
|---|---:|---:|---:|
| Four writes | 23.8 → 23.1 | 28.1 → 26.8 | 15/24 |
| Spread writes | 259.5 → 257.75 | 306.65 → 293.45 | 18/24 |
| One byte prefix | 113.1 → 113.5 | 134.8 → 133.85 | 13/24 |
| Late overwrite | 185.7 → 182.8 | 294.1 → 296.4 | 14/24 |

The changes are small, and the concentrated case was flat. Measure on Mainnet before attributing a block-level improvement to this change.
