# Private state branches

A builder can compute the Ethereum state root of several alternatives from a shared checkpoint. This experimental API operates on flat state deltas for database formats v2–v6. The caller runs the EVM, retains candidate bytecode and tracks transaction validity, gas, receipts and order rules.

```rust
use ethrexdb::{At, BranchLimits, Database, EthrexAccountUpdate, H256,
    build_flat_block_update_from_account_updates};

fn candidate_roots(
    db: &Database,
    prefix: &[EthrexAccountUpdate],
    alternatives: &[(H256, Vec<EthrexAccountUpdate>)],
) -> Result<Vec<H256>, Box<dyn std::error::Error>> {
    let base = db.begin_branch(At::Head, BranchLimits::default())?;
    let height = base.block().number.checked_add(1).ok_or("height overflow")?;
    let shared = base.apply(&build_flat_block_update_from_account_updates(
        base.block(), height, H256::default(), prefix,
    ))?;
    let mut roots = Vec::new();
    for (candidate_id, changes) in alternatives {
        let delta = build_flat_block_update_from_account_updates(
            shared.block(), height, *candidate_id, changes,
        );
        let child = shared.fork().apply(&delta)?;
        roots.push(child.state_root());
    }
    Ok(roots)
}
```

Use `child.snapshot()` for typed reads, batches and proofs. Supply a unique candidate label in the update's hash field and the complete parent ID returned by the branch. A label does not establish header validity. The first delta must start the next height. Further deltas may continue that height or start the next one. Use a single update per meaningful prefix or finalist, since each application computes a new root.

## Sharing and isolation

- `begin_branch` pins the selected snapshot, including its disk generation and store lease. It may read missing Merkle anchors. A historical selection includes only the overlays through the selected block.
- `fork` clones one reference-counted handle. Calling `apply` directly on a shared handle also leaves it unchanged. Independent workers can extend the same prefix concurrently.
- `apply` reuses the inline Merkle calculation, shared overlay contents and available depth-two summaries. It allocates a new overlay, copies the list of overlay references and constructs a private snapshot descriptor. Work depends on the delta and prefix depth. Candidate work runs outside the canonical worker pool. Shared read caches can still warm or evict data.
- Default admission limits are 32 private layers and 64 MiB of estimated private overlay bytes per path. The byte check runs after building the overlay. Temporary allocations, shared caches, siblings and pinned disk pages are outside this estimate. Bound candidate count and lifetime in the caller. Drop stale candidates and cloned snapshots promptly to release pins.
- Applying a candidate never appends to the canonical ring or updates the canonical tip cache. A reorg leaves old handles readable. Before accepting any candidate, check the canonical parent and execution environment again. Use normal validation and fork choice for publication. There is no direct promotion API.

## Local experiment

```sh
cargo test --release --locked --test state_branch
cargo build --release --locked --example branch_replay
taskset -c 4 target/release/examples/branch_replay
```

The example starts with a checkpointed in-memory v6 database of 256 accounts with 32 slots each. A prefix edits four slots per touched account. Each of eight alternatives overwrites one slot and the nonce on the same two accounts. One arm applies eight premerged deltas independently. The other computes the prefix once inside the timer and applies eight suffixes sequentially. Both use the same branch API. The example verifies all eight roots match in every round.

These are the medians across three runs of 20 alternating paired rounds on one logical CPU of a Ryzen 9 9950X, Rust 1.99.1. Times are per batch of eight roots. Speedup is the median of the three within-run ratios.

| Accounts in prefix | Recompute each (µs) | Share prefix (µs) | Speedup |
|---:|---:|---:|---:|
| 2 | 175.1 | 151.2 | 1.16× |
| 8 | 459.0 | 199.7 | 2.30× |
| 64 | 3246.3 | 612.0 | 5.30× |
| 256 | 12225.9 | 1801.1 | 6.76× |

Fork and drop alone averaged 7.0–7.5 ns over 100,000 iterations per run. That measures a reference count increment and decrement. The first snapshot, EVM, candidate construction, payload assembly and disk I/O latency are outside this warm synthetic comparison. Recheck on real order traces, including low overlap, before deciding how often to materialize a checkpoint.

## Follow-up experiment in the execution engine

Measure whether background JIT compilation helps contracts reused across competing candidates. Keep LEVM available while compilation runs. Key compiled code by bytecode hash, fork rules and execution configuration. Compare gas, outcomes, logs and state changes against interpreted execution, including failures. Include compiler CPU time, cold starts and cache memory in the comparison. Score valid candidate value at fixed deadlines. Keep compiled code outside the database and independent of mutable branch state.
