# Merkle and checkpoint verification

The Rust checks live in the standalone soundness crate. Only the optional `soundness-test-hooks` feature adds the test controls to EthrexDB. Production page layout, cache policy, and the 88% default leaf fill are unchanged.

## Reproduce

Run from the repository root. The replay uses Java 21 and the same TLC v1.8.0 jar as CI. Set `JAVA_BIN` and `TLA2TOOLS_JAR` if the tools are outside the default locations. The separate proof job uses Lean 4.32.1 with no packages. Set `LEAN_BIN` to point at that binary if needed.

```sh
cargo test --release --locked --manifest-path soundness/Cargo.toml \
  --test merkle_plans --test checkpoint_power -- --nocapture
./soundness/tla_refinement/replay.sh
./soundness/proofs/check.sh
```

The first two commands are included in `./soundness/verify.sh`. The Lean job runs independently in CI so the Rust build and local simulation suite remain usable without Lean.

## Differential Merkle execution

[The test](tests/merkle_plans.rs) applies the same final writes to the same pinned parent using four plans. They keep the contract whole, limit splitting to depth two, allow the ordinary adaptive split, or reuse a speculative session with late changes. The first two controls operate on one commit. The speculative case waits on the shard's result and condition variable. A timeout fails the test. The fixture verifies split and reuse counts to catch an unexpected fallback.

Five prefixes give 32 combinations of altered values. Each prefix gets 31, 32, 33 or 64 writes, for 128 write sets and 512 commits. After each commit the test compares the state and storage roots, account and selected present and absent slots against a map using the standalone Yellow Paper trie and RLP encoder. The production proof verifier checks the proof paths. Each case rolls back and checks both the old reader and a fresh view. A separate case covers a wipe, a speculative-only deletion, a missing prediction and a branch collapsing to one leaf before checkpoint and reopen.

The [dependency-driven scheduler](../docs/merkle-skew.md#dependency-driven-state-hashing) also runs against the independent trie with the switch off, on and on with a stale prediction. The test checks exact completion counts, proofs, a shared bucket, a bucket with a split contract, and another with a resolved edit. A second update against the uncheckpointed parent covers a wipe, a slot deletion and an account tombstone before checkpoint and recovery.

The two encoders share the Keccak library. Proof verification is not independent. These cases exercise the depth-three path even if replay traffic never triggers it.

## Write preconditions and crash histories

[CheckedStore](tests/checkpoint_power.rs) wraps real synchronous v6 checkpoints on the fault-injecting memory store. It records the pages read by the allocator audit of the active root, checks the count against live tree and free-list metadata pages, and rejects writes to them. Publication must target the other slot after a successful first sync. Before forwarding the root write it checks generation, database identity, target block, file bounds and a complete partition audit using stable media alone. The second sync must precede truncation, which must respect both roots. Recovery may re-dirty identical root bytes. Negative tests exercise invalid write sequences and failures at both barriers.

The crash test enumerates two operations from grow, collapse, wipe and change, with a pending update, rollback or checkpoint between them. The 48 histories exercise 64 checkpoints. Reopen checks follow recorded length, write and sync events and post-truncation media. The test samples ordinary pending sectors deterministically. It tries every prefix length of the 208-byte root header at one publication and selected lengths at the others. It checks the exact expected block, trie root, slot contents and allocator partition. Selected recovered images also have to accept a new durable commit.

[The Lean proof](proofs/Checkpoint.lean) establishes preservation of an active root under an arbitrary finite sequence of writes outside its required pages. Given stable candidate dependencies and a protected active slot, publication can recover the old or new complete image. After successful publication, truncating beyond both roots' bounds preserves both. The checker requires the three entry theorems to report no axioms.

The proof assumes the declared dependency sets are complete, a successful sync persists the relevant bytes, and a torn header cannot decode as a different newer root. It does not verify CRC collision resistance, the Rust allocator, the OS, or actual device behavior. The runtime tests connect the contract to concrete operations on bounded examples. They do not prove Rust refinement. Concurrent compaction, arbitrary corruption and all possible sector subsets lie outside this experiment.

## Live trace validation

[The Rust test](tests/m58_refinement_trace.rs) exports its main execution after the initial leaf directory build to match M58's starting state. The post-barrier crash on a separate cloned device remains a separate Rust witness. The export assigns fork numbers to distinct full block identities at each height, preserving equality through rollback and promotion.

[The replay](tla_refinement/LiveTrace.tla) requires a path through the original M58 initial predicate and transition relation. Each step must also satisfy its named action and the next observation. The observation contains disk generation, durable identity, the overlay parent and child identities, rollback floor, in-flight prefix length, directory attachment and generations, reader count and crash state. TLC searches for unobserved bucket values and page assignments. The script requires a complete witness for all 25 observations, then checks that changing the checkpoint length, recovery action or promoted fork removes every complete witness. A TLC invocation error fails the run even for a negative case.

This is a finite trace conformance check. It does not establish general liveness or correctness for every interleaving. The existing exhaustive model runs remain separate.

## History checks

[The v6 histories](tests/support/histories.rs) add a single-writer linearizability check around four commits and four conditional rollbacks. Each history includes two concurrent readers, reads before and after the change, and an earlier pinned view. With a single change there must be an instant inside its interval after every old read began and before every new read ended. Three inconsistent histories test the checker. This covers snapshot acquisition for one transition at a time.

The progress test generates 12 seeded workloads and replays each under three configurations. Each run injects nine pre-publication failures followed by three fault-free commits. The test requires the first checkpoint retry after each repair to succeed without restarting the writer. It compares the complete sequence of observed head identities, selected slots and durable receipts across configurations, then verifies recovery and further progress. The 120-second watchdog limits the whole test. The [roadmap](ROADMAP.md#database-testing-priorities) tracks broader coverage.
