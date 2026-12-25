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

- `begin_branch` pins the selected snapshot, including its disk generation and store lease. It may read missing Merkle anchors. It fails with `DiffError::StateRootMismatch` if the anchors do not commit to the block's state root, for example after `commit_block`, which publishes no anchors. `begin_sim_arena` makes the same check. Branches from the canonical head share one index of the depth-three summaries held in overlays, built by the first of them and dropped on rollback and checkpoint. A historical selection includes only the overlays through the selected block and builds its own index.
- `fork` clones one reference-counted handle. Calling `apply` directly on a shared handle also leaves it unchanged. Independent workers can extend the same prefix concurrently.
- `apply` reuses the inline Merkle calculation, shared overlay contents and the summaries at depths one to three. Only the ancestors of the delta's own buckets are hashed again once a parent root has been computed. It allocates a new overlay, copies the list of overlay references and constructs a private snapshot descriptor. The wide Bloom filter of the canonical head is shared, so reads check the private overlays before it. In format v6, a delta with at most 64 accounts and 256 slot writes reads Merkle anchors and leaves on demand, and a larger one fetches them in batches first. Dirty branches at the same depth are hashed together across contracts and account buckets. Work depends on the delta and prefix depth. Candidate work runs outside the canonical worker pool. Shared read caches can still warm or evict data.
- `apply_mut` advances a branch in place, for linear chains such as a multi-block simulation. It accepts the same deltas as `apply` and returns the same roots. An error leaves the branch unchanged. Forks and cloned snapshots taken before the call keep their state, and the first call after one of them copies what they share.
- Default admission limits are 32 private layers and 64 MiB of estimated private overlay bytes per path. The byte check runs after building the overlay. Temporary allocations, shared caches, siblings and pinned disk pages are outside this estimate. Bound candidate count and lifetime in the caller. Drop stale candidates and cloned snapshots promptly to release pins.
- Applying a candidate never appends to the canonical ring or updates the canonical tip cache. A reorg leaves old handles readable. Before accepting any candidate, check the canonical parent and execution environment again. Use normal validation and fork choice for publication. There is no direct promotion API.

## Simulation arenas

`Database::begin_sim_arena` starts a `SimulationMerkleArena`, for callers that simulate a chain of blocks and only need its roots. `apply_step` accepts the same deltas as a branch and computes the same state root, together with the storage root of each touched account. There are no reads, proofs or forks. Use a branch for those.

- An arena pins one snapshot and keeps no overlays. It reads each account, bucket and split branch from the snapshot once, and later steps update that copy in place. Every branch keeps the references to its children, so a step only hashes the children that changed and the branches above them. The gain over `apply_mut` comes from steps that touch the same state again.
- `apply_chain` applies several blocks and asks the caller for the hash of each one. A step with a `parent_hash_slot` stores the hash of the block before it in that slot, as EIP-2935 does, and replaces any value that the step itself wrote there. Heights and depth are checked for the whole chain before the first block.
- `max_arena_bytes` bounds an estimate of what the steps add. It excludes the pinned snapshot and, unless it shares those of the canonical head, about 22 KiB for the upper levels of its state trie.
- A step that is rejected up front leaves the arena as it was. If one fails later, on a read error or a full budget, the arena is poisoned and every later call fails. Start a new one from the same block.
- Arenas read the caches of buckets but do not fill them. Anchors that they read from disk can warm the cache of durable anchors, which never holds simulated state.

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
