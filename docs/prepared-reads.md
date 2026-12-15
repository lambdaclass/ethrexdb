# Prepared reads in EthrexDB 0.4.0

Use a prepared view when several workers or speculative alternatives will read the same parent state. A regular node can use keys observed by its mempool prewarmer. No block access list (BAL) is required. A BAL can supply keys when available. The database obtains every value from the pinned snapshot.

The feature is opt-in. Existing callers keep their current behavior. The caller supplies the hints, schedules work, validates execution and decides whether to reuse a result. No changes to the database file are required for this API.

## Integration

```rust
use std::sync::{Arc, atomic::AtomicBool};
use ethrexdb::{AccountHash, EthrexStateView, Result, SlotHash};

fn prepare(
    parent: Arc<EthrexStateView>,
    accounts: &[AccountHash],
    slots: &[(AccountHash, SlotHash)],
    cancel: &AtomicBool,
) -> Result<Arc<EthrexStateView>> {
    // Example budget across both sets of distinct keys.
    match parent.prepare_reads(accounts, slots, 4096, cancel)? {
        Some(view) => Ok(Arc::new(view)),
        None => Ok(parent),
    }
}
```

1. Pin the parent with `EthrexStateStore::state_view`. For a private prefix, use `EthrexStateView::new(branch.snapshot().clone())`. Supply hashed keys. Duplicate hints count once. A slot hint alone does not request a separate prepared account result.
2. Prepare off the execution thread. A cancelled or over-budget request returns `Ok(None)`. The example keeps the original view as a fallback. Drop work on a stale parent. Read errors propagate. The adapter only returns a fully built view.
3. Share the view with workers. Account and storage point reads use the prepared values, including known absences. A key outside the plan follows the normal read path on that exact snapshot. Batch calls, code lookups and proofs retain their existing behavior. Use `prepared_read_stats()` for distinct counts and traversal costs.
4. For a speculative result, call `matches_reads` on the **actual transaction pre-state**, including earlier writes. Pass recorded account and slot values, including absences. The comparison stops at the first mismatch. A missing hint will still be read. A match on incomplete or empty inputs proves nothing about omitted dependencies. Keep all client checks for read coverage, transaction and block inputs, gas, fork rules and execution context. Re-execute when the conditions for reuse fail.
5. Release views on cancellation, reorg or completion. A view never follows the new head. Its pin can delay page reclamation. Bound concurrent views and input sizes. The key budget limits retained entries. Memory also includes hash table capacity, temporary batches and the snapshot. Cancellation is checked during planning and between mixed batches of up to 1,024 accounts and 1,024 slots. An in-flight batch can finish.

## Local measurements

```sh
cargo test --release --locked --test prepared_reads
cargo build --release --locked --example prepared_reads
taskset -c 4 target/release/examples/prepared_reads
```

On a Ryzen 9 9950X with Rust 1.99.1, one logical CPU checked 128 accounts and 1,024 slots per pass. One in eight slots was absent. The example uses a checkpointed in-memory v6 database with warm caches and already hashed keys. Each timed pair alternates order. The prepared arm includes construction, comparisons, fallback reads and drop. Each row reports medians across three runs of 40 pairs. Ratios are medians of the three within-run ratios.

| Passes | Slot hints covered | Direct (µs) | Prepared (µs) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 100% | 46.0 | 86.6 | 0.53× |
| 2 | 100% | 90.9 | 98.9 | 0.92× |
| 4 | 100% | 178.0 | 121.6 | 1.47× |
| 8 | 100% | 351.3 | 167.2 | 2.10× |
| 8 | 50% | 351.7 | 280.8 | 1.24× |

For a single warm pass, direct reads won. Preparation paid off by the fourth pass in this workload. These measurements exclude hint generation, EVM execution, root computation, NVMe and client integration.

## Overlap experiment

Can a worker prepare the next group while another consumes the current one? Run the [example](../examples/prepared_reads.rs) with two available physical cores. On Linux, substitute your own CPU numbers.

```sh
cargo build --release --locked --example prepared_reads
taskset -c 4,5 target/release/examples/prepared_reads --pipeline
```

The example uses the same warm fixture with complete hints. It groups 128 accounts into sets of 16, 32 or 64 and checks every value and absence against direct snapshot reads. Each group gets one, four or eight passes before moving on. The four schedules rotate through every position, with four warm-up rounds and 40 measured rounds per configuration.

| Schedule | Work inside the timer |
|---|---|
| `direct` | Read each key on the original view. |
| `bulk` | Prepare the entire view before checking the first group. |
| `serial_groups` | Prepare, check and drop one group at a time on the caller. |
| `pipeline` | A persistent worker hands off each prepared view through an unbuffered channel. Only one group can be in preparation ahead of the consumer. |

The timer includes dispatch, preparation, checks and view destruction. It excludes fixture construction, hint generation and worker startup. Each call to `prepare_reads` still returns a complete view. This experiment models overlap between calls. It uses no symbolic interpreter or block access list.

The table shows the median of nine run medians in microseconds for **32 accounts per group and four passes** on a Ryzen 9 9950X with Rust 1.99.0. The first column measures completion of all checks in the first group.

| Schedule | First group (µs) | All groups (µs) |
|---|---:|---:|
| Direct | 46.3 | 184.9 |
| Bulk | 91.8 | 129.8 |
| Sequential groups | 32.5 | 129.0 |
| Pipeline | 53.2 | 148.1 |

The pipeline beat bulk on total time in three of nine runs for this configuration. Sequential groups delivered the first results earlier with similar total time to bulk. Direct reads had the lowest median total for a single pass at all three sizes. Keep the pipeline experimental. Cold storage and useful EVM work between reads could change the tradeoff.

## Mainnet replay protocol

1. **Measure headroom.** Record the actual parent account and slot keys on a separate pass over a fixed block range. Replay once using normal Ethrex and once with those keys prepared on each exact parent before starting the execution timer. Keep all transaction overlays and validation active. Report preparation time separately. This diagnostic uses future knowledge and cannot count as a live speedup.
2. **Test deployable inputs.** If the diagnostic shows material savings, use hints available at payload arrival on held-out blocks. Compare the current implementation against bulk, sequential groups and a single group of lookahead. Start at `EthrexStateView` on cold payloads. Keep the existing mempool cache path unchanged. Test BAL inputs separately. Include hint generation, misses, cancellation and cleanup in total latency.
3. **Preserve execution order.** Read earlier writes through Ethrex's overlay first. Pause speculative work on unresolved dependencies, allow independent work to proceed and validate the result against the actual transaction pre-state. On mismatch, re-execute. Drop stale work on parent changes and propagate I/O errors. Track outstanding views and snapshot pins after cancellation.
4. **Compare paired runs.** Use four AB/BA rounds per candidate on identical blocks, six cores first and sixteen second. Reset cache conditions between arms and match memory, thread and durability budgets. Record worker time blocked on reads, Merkle drain, end-to-end latency, p99, CPU, peak RSS and physical reads. Check every state root, receipt, gas result and invalid-block decision. Require reproducible end-to-end gains without a p99 regression before enabling any path.

If workers still stall on state, evaluate [Weaver's symbolic execution](https://arxiv.org/pdf/2611.06462) in Ethrex. If most wasted CPU comes from rejected pre-executions, first measure [Forerunner-style reuse](https://www.microsoft.com/en-us/research/publication/forerunner-constraint-based-speculative-transaction-execution-for-ethereum/) for one common cause of invalidation. Keep the [Merkle scheduling experiment](../ROADMAP.md#2-shorten-the-merkle-critical-path) separate so each gain can be attributed.
