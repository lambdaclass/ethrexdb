# Predicting storage reads

`Mithril` is an opt-in experiment for Ethrex execution workers. It observes the order of real storage accesses and asks the existing EthrexDB worker pool to warm likely successors. A prediction carries only an account hash and a slot hash. Normal snapshot reads still determine every value. The database allocates no predictor unless a caller creates one.

The [Mithril paper](https://juncheng.seas.harvard.edu/publication/socc17-Mithril.pdf) looks for pairs that recur within a short sequence of accesses, even when other requests intervene. This implementation uses an online table with a fixed number of entries. It tracks up to four successors per key and considers a successor after at least three appearances and 75% support. Repeatedly hot sources are suppressed after 32 observations. Entries age out after 4,096 observations. Hash collisions replace an entry and can lose a prediction.

## Mainnet decision

Keep this experiment off in production. On the Ethrex team's 128-block Mainnet replay, the predictor submitted 33–69 keys across about 107,000 observations. It fetched zero pages. Warm 16-thread latency increased by 0.53 ms, and cold latency was flat. High prediction precision alone cannot help when those pages are already cached. A future trial should train on actual misses, use a smaller table and compare longer histories under the same memory and fan-out limits.

## Integrating with Ethrex

Keep one model for an ordered stream, such as the main execution thread. Preserve it across blocks. Each additional model has its own memory budget. Use a fresh block handle for the parent snapshot and reset it at transaction boundaries. Feed it demand keys even when a previous prefetch helped. Feeding only misses hides successful predictions.

```rust
use ethrexdb::{AccountHash, Mithril, MithrilStats, ReadSnapshot, SlotHash};

fn replay_block(
    model: &mut Mithril,
    parent: &ReadSnapshot,
    transactions: &[Vec<(AccountHash, SlotHash)>],
    mut already_covered: impl FnMut(AccountHash, SlotHash) -> bool,
) -> ethrexdb::Result<MithrilStats> {
    let mut block = model.begin_block(parent, 32);
    for transaction in transactions {
        block.reset_transaction();
        for &(owner, slot) in transaction {
            block.observe_with(owner, slot, |a, s| !already_covered(a, s));
            let _value = parent.storage(owner, slot)?;
        }
    }
    Ok(block.stats())
}
```

On a cold path create one model with `Mithril::new(63 << 20)` to reserve 1 MiB of a 64 MiB budget for bookkeeping. Keep prediction disabled on warm paths given the [paired NVMe results](./live-reads.md#benchmark-slot-reads-and-writes). An `EthrexStateView` exposes the parent via `view.snapshot()`. In a live integration, call `observe_with` at the existing demand-read site, avoiding any additional reads. The predicate can skip keys already prepared, cached or in flight in the Ira arena. It runs inline. Skip speculative workers, prefetch callbacks and replayed hints. Drop the block handle on completion, abort or reorg. Queued hints hold weak references to the snapshot, and running reads can finish on the original snapshot.

## Limits and measurements

- `begin_block(parent, 0)` trains without submitting work. Compare with the predictor completely off to measure training cost.
- The table uses at most 127 MiB per model. A failed table reservation leaves an empty predictor. Working memory for a block, the shared page cache and worker scratch space are separate. `history_bytes()` reports the table allocation.
- Each demand can suggest at most two targets. The block budget is capped at 128 unique submitted keys. At most two jobs per model can be outstanding. The scheduler drops hints under queue contention, when other work is queued or when admission would consume the last worker with prefetch. Running I/O still competes for device bandwidth. Monitor total process RSS under the node limit and skip allocation if the host has insufficient headroom.
- At a transaction boundary, fewer than 25% of at least eight submitted keys requested so far suspends further prefetch for this block. Training continues. This threshold is experimental.
- `later_requested` counts distinct submitted keys subsequently observed. `completed_before_request` counts those whose prefetch job returned before observation. A job can include a page already in RAM, encounter an error, or finish after a demand read started. Neither counter proves a cache hit.

Run `cargo run --release --locked --example mithril` to reproduce the [synthetic probe](../examples/mithril.rs). It uses a v6 in-memory page store, 4,096 accounts, an 8 MiB page cache, a leaf directory and a 64 MiB predictor. Three training passes precede 128 two-read transactions. The probe clears the cache and deliberately waits for accepted hints to isolate page counts with sufficient lead time. Execution workers should never wait for predictions.

| Workload | Demand pages without prediction | Demand pages with prediction | Prefetch pages | Total pages with prediction |
|---|---:|---:|---:|---:|
| Repeating pairs | 164 | 81 | 83 | 164 |
| All successors changed | 163 | 159 | 8 | 167 |

The table reports medians of five local runs with six CPUs available. Repeating pairs moved work off the demand path. Wrong predictions still cost four extra pages in the changed workload. Queue timing and hash seeds can change the results. This probe measures neither NVMe latency nor end-to-end block speedup.

For Mainnet, run paired cold and warm replays with the predictor off, training only and enabled. Keep the Ira settings, database, cache budget, warmup and CPU affinity fixed. Report block and execution times, p99, page reads, evictions, RSS, CPU, skipped hints, suspension rate, and identical state roots. Reject any candidate that changes authoritative results or leaks snapshot pins.
