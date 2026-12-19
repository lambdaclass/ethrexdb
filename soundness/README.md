# `ethrexdb` Aerospace Soundness Verification Suite (`soundness/`)

Standalone root soundness Cargo crate (`soundness/Cargo.toml`, locked via tracked `soundness/Cargo.lock` with verified dependency parity to root `Cargo.lock`) and TLA+ / mutation verification hub for `lambdaclass/ethrexdb` — excluded from default root production builds (**zero hot-path runtime overhead**, **zero on-disk format changes**, **`0` `unsafe` outside `src/io/uring.rs`**) and locked to `src/` via our Model–Implementation Drift Guard.

## Single-Command Verification

The [Merkle and checkpoint verification guide](./verification.md) describes the differential tests, crash histories and live TLC replay in the runner below. CI also checks the abstract checkpoint contract in a separate Lean job. Run `./soundness/proofs/check.sh` with Lean 4.32.1 to reproduce that job locally.

```bash
./soundness/verify.sh
```

Executes all 8 verification gates end-to-end with enforced executed-test counts and parsed TLC state-count verification (matching `.github/workflows/formal-verify.yml`):
1. `cargo clippy --all-targets -- -D warnings` on both root crate and `--locked soundness/Cargo.toml`
2. AST-token `unsafe` boundary audit across `src/` & `soundness/` (`0` `unsafe` outside `src/io/uring.rs`)
3. Un-Bypassable Model–Implementation Drift Guard (root `15/15` + S0 `5/5`: exhaustive enum/struct locks, non-trivial `.tla`/`.cfg` parity, `FairSpec` weak-fairness lock, ALL-9 CFG-to-BFS constant lock incl. reader identities across all 3 M58 configs, `#[ignore]`/`#[cfg]` test-disabling guard, `Arc::ptr_eq` publication guard anchor, `Cargo.lock` parity) + 100% independent pure-Rust Ethereum Yellow Paper MPT known-answer tests (`keccak256(0x80)` literal + puppy vector)
4. Real Java TLA+ TLC model checking across all **`9/9`** specs / **`11/11`** `.cfg` runs with isolated per-config `-metadir` and **exact parsed TLC generated/distinct state-count assertions** (`23,329,380` generated / `4,505,350` distinct states, `40` module-qualified safety invariants + `6` TLC temporal/action properties, `0` violations)
5. Rust Exhaustive BFS (`9/9` root + `3/3` S0 M58 configs with exact generated-edge & distinct-state parity + Tarjan fair-SCC liveness on full & crash-free graphs) & Live Code-to-TLA+ Refinement Traces (`10/10` root + `3/3` S0, all `12/12` `M58BaseDeltaReorg` actions observed directly from dedicated runtime counters, stable media `RootPage` decoding, post-Barrier-2/pre-rebase `PowerCut` witnesses before & after concurrent detach, post-precompute `.lidx` detach race, and disk-backed matching/stale `.lidx` sidecar recovery)
6. S0 Exhaustive Single-Snapshot Reverse `CodeSlab` Completeness Oracle (`O(overlay_accounts)` RAM, zero per-contract hash set, incl. unflushed power-loss & stale-valid-`.cidx` recovery), Database-Side EL↔`ethrexdb` Reorg Glue Reference Contract (incl. post-publication synchronous checkpoint failure reconciliation & historical/retained duplicate-hash pre-rollback rejection), and Planted-Bug Mutation Kill Harness (`soundness/planted/run_planted_kills.sh`: `7/7` Rust suites `1A–1K, 2A–2C, 3A–3U, 4A–4C, 6A–6O, 7A–7H, 8A–8L` + clean TLC baselines + `14/14` real Java TLC mutants `5A–5N` = **100% kill rate**)
7. Phase 3 Soundness Fortress (`tests/soundness_fortress.rs`: real OS `SIGKILL`, `DataV5`/`.lidx` corruption matrices, concurrent MVCC isolation)
8. Disjoint `340`-run Async Swarm VOPR Soak (`--format all --seeds 40 --steps 80 --async-ckpt` + `--format v6 --seeds 100 --base-seed 0xE74EDB0000010001 --steps 80 --async-ckpt`)

---

## Formal TLA+ Invariant Registry (`9/9` Specs / `11/11` TLC Configs — TLC + Rust BFS + Live Refinement)

> **Scope note on Rust BFS vs TLC bounds:** All three `M58BaseDeltaReorg` configs (`1,576,341` / `1,072,325` / `1,366,229` distinct) verify exact 1-to-1 generated-edge AND distinct-state parity with Java TLC (enforced against actual TLC stdout in CI and `verify.sh`!), plus exact Tarjan fair-SCC liveness on both full and crash-free graphs. In `tests/tla_model_check.rs`, `CodeSlabCrashRecovery` verifies exact generated-edge and distinct-state parity (`24,622` / `1,667`), and `LeafDirAndHotBucketCoherence` verifies exact distinct-state parity (`376,546` distinct) plus reverse reachability to a quiescent state (with full temporal liveness checked by Java TLC), while older `specs/` Rust BFS checkers use independent/wider state bounds (e.g., `DoubleRootAndEpochAlloc` uses `MaxPages=8, MaxGen=5` in Rust vs `7, 3` in TLC) and verify reachability/recoverability alongside TLC's safety proof.

| # | Spec / Config | TLC Generated | TLC Distinct | Safety Invariants & TLC Properties | Coupled Verifiers |
|---|---|---:|---:|---|---|
| 1 | [`specs/DoubleRootAndEpochAlloc.tla`](../specs/DoubleRootAndEpochAlloc.tla) | 1,624 | 306 | `AtLeastOneValidRoot`, `CrashRecoverability`, `ReaderPinSafety`, `NoPrematurePageReuse`, `ZeroPageLeaks` | TLC + Rust BFS (wider bounds) + Live Trace |
| 2 | [`specs/AsyncCheckpointAndReorg.tla`](../specs/AsyncCheckpointAndReorg.tla) | 1,120 | 406 | `RollbackFloorSafety`, `InFlightBoundedByFloor`, `CleanShutdownNoStrandedWork` | TLC + Rust BFS + Live Trace |
| 3 | [`specs/CompactionAndTailTruncate.tla`](../specs/CompactionAndTailTruncate.tla) | 1,301 | 349 | `TruncateNeverClipsValidRoot`, `TruncateNeverClipsLiveReader`, `CompactionPreservesCardinality` | TLC + Rust BFS + Live Trace |
| 4 | [`specs/FormatV4DualTreeCommit.tla`](../specs/FormatV4DualTreeCommit.tla) | 48,641 | 8,968 | `AtLeastOneValidRoot`, `DualTreeDisjointness`, `DualTreeCrashRecoverable`, `ReaderPinSafety`, `DualTreeZeroLeaks` | TLC + Rust BFS + Live Trace |
| 5 | [`specs/StorageFilterAndWipeCoherence.tla`](../specs/StorageFilterAndWipeCoherence.tla) | 318,833 | 93,752 | `ZeroFalseNegatives`, `WipeGenerationMonotonicity`, `RowCacheSeqlockSoundness` | TLC + Rust BFS + Live Trace |
| 6 | [`specs/CodeSlabCrashRecovery.tla`](../specs/CodeSlabCrashRecovery.tla) | 24,622 | 1,667 | `SyncedCodesNeverLost`, `CidxBindingSoundness`, `RecoveryPrefixLinearizable`, `CleanSkipOnlyWhenSyncedAndClean`, `TaintedNeverPublishesCidx`, `LostPagesStayClosed`, `RefusalIsExplained`, `OpenNeverBelowWatermark` | TLC + 1-to-1 Rust BFS (+ 14 planted model bugs) + Live Trace |
| 7 | [`specs/LeafDirAndHotBucketCoherence.tla`](../specs/LeafDirAndHotBucketCoherence.tla) | 2,620,226 | 376,546 | `LiveLeafInteriorTheorem`, `NoStaleHotBucketCacheAuth`, `LidxIdentityBindingSoundness`, `CompactionDetachesLidxSafely`, `AlwaysEventuallyQuiescent` | TLC + 1-to-1 Rust BFS + Live Trace |
| 8 | [`specs/BlockJournalCrashAndReorg.tla`](../specs/BlockJournalCrashAndReorg.tla) | 32,179 | 8,461 | `PreconfirmedBlocksNeverLost`, `DurableJournalOverlapExact`, `VisibleStateMatchesAckChain`, `PruneNeverDropsUncheckpointedBlocks`, `MidFileBitRotFailsClosed`, `RingNeverOverwritesLiveEntries` | TLC + 1-to-1 Rust BFS + Live Trace |
| 9a | [`soundness/tla/M58BaseDeltaReorg.tla`](tla/M58BaseDeltaReorg.tla) (`M58BaseDeltaReorg.cfg`, `CheckpointLag=2, MaxRetired=2`) | 8,138,326 | 1,576,341 | `ParentChainLinkageAndFloorSafety`, `M58BaseDeltaLookupRefinement`, `M58DeltaDisjointAndBounded`, `ReaderPinAndCrashDurability`, `DurableHeightMonotonic`, `DurablePromotionExact`, `SealedPrefixImmutable`, `AlwaysEventuallyRecoveredAndDrained` | TLC + 1-to-1 Rust BFS & Tarjan Fair-SCC + 12-Action Live Trace |
| 9b | [`soundness/tla/M58BaseDeltaReorg.tla`](tla/M58BaseDeltaReorg.tla) (`M58BaseDeltaReorgAutoSeal.cfg`, `CheckpointLag=1, MaxRetired=2`) | 5,094,150 | 1,072,325 | Same 4 Safety Invariants + 4 Temporal/Action Properties (exercises auto-seal `newTip > CheckpointLag`!) | TLC + 1-to-1 Rust BFS & Tarjan Fair-SCC |
| 9c | [`soundness/tla/M58BaseDeltaReorg.tla`](tla/M58BaseDeltaReorg.tla) (`M58BaseDeltaReorgRetireCap.cfg`, `CheckpointLag=2, MaxRetired=1`) | 7,048,358 | 1,366,229 | Same 4 Safety Invariants + 4 Temporal/Action Properties (exercises retirement-cap `.lidx` detachment `Cardinality(nextRetired) > MaxRetired`!) | TLC + 1-to-1 Rust BFS & Tarjan Fair-SCC |
| **Total** | **9 TLA+ Specs / 11 TLC Configs** | **23,329,380** | **4,505,350** | **40 Module-Qualified Safety Invariants + 6 TLC Temporal/Action Properties** | **0 Violations** |

---

## Directory Layout

```text
soundness/
├── Cargo.toml                         # Standalone soundness verification crate (excluded from root builds)
├── Cargo.lock                         # Tracked lockfile pinned to exact root spawned-concurrency/spawned-rt versions
├── README.md                          # Scoreboard, Invariant Registry, single entry point
├── ROADMAP.md                         # Status table synced 1-to-1 with docs/research/soundness_roadmap.md
├── verify.sh                          # Single-command aerospace verification runner (all 8 gates + exact TLC/test count checks)
├── src/
│   └── lib.rs                         # Shared drift_guard_core, strict 12-action m58_trace, fail-closed RAII RendezvousGate/blocking_store, O(overlay) codeslab_oracle, independent pure-Rust yellow_paper MPT
├── tests/
│   ├── m58_bfs_liveness.rs            # Exact 1-to-1 Rust BFS for ALL 3 configs (1,576,341 + 1,072,325 + 1,366,229 distinct) + exact edge counts + Tarjan fair-SCC liveness
│   ├── m58_refinement_trace.rs        # 12/12 zero-fabrication live trace + post-Barrier-2 PowerCut + post-precompute .lidx detach race + isolated single-key M58 hit + same-gen no-.lidx equivalence
│   ├── s0_drift_guard.rs              # Complete normalized TLA+ invariant/property/FairSpec lock, ALL-9 CFG constant lock (3 configs incl. readers), #[cfg]/#[ignore] guard, Arc::ptr_eq & uncounted-read anchors, AST unsafe audit, Cargo.lock & roadmap sync
│   ├── codeslab_completeness.rs       # Exhaustive single-snapshot Reverse CodeSlab Oracle + compaction/reorg/torn-.cidx + unflushed-window & stale-valid-.cidx recovery
│   ├── el_reorg_glue_contract.rs      # DB-side EL<->ethrexdb reorg glue controller + malformed heights + failed replacement commit + post-publication sync ckpt failure reconciliation + abrupt power loss + in-flight async ckpt race
│   └── planted_bug_kills.rs           # Shared-core Drift Guard (1A–1K), forged-CRC Merkle/proof (2A–2C), Reorg/strict-trace (3A–3U), isolated CodeSlab kills (4A–4C), CodeSlab & proof-path source mutations (6A–6O)
├── tla/
│   ├── M58BaseDeltaReorg.tla          # 8th TLA+ spec: M58 Base+Delta + non-circular per-prefix logicalAfter + 2-phase async rebase + DetachLidx + reorg coherence
│   ├── M58BaseDeltaReorg.cfg          # Main TLC config (CheckpointLag=2, MaxRetired=2)
│   ├── M58BaseDeltaReorgAutoSeal.cfg  # Auto-seal TLC config (CheckpointLag=1, MaxRetired=2)
│   └── M58BaseDeltaReorgRetireCap.cfg # Retirement-cap detachment TLC config (CheckpointLag=2, MaxRetired=1)
├── tla_refinement/
│   └── README.md                      # Drift Guard + BFS + Live Refinement Trace architecture
└── planted/
    ├── README.md                      # Planted-Bug Kill Matrix (100% kill rate)
    └── run_planted_kills.sh           # Enforced-count Rust planted suite (--rust-only, 5/5) + clean TLC baselines & 14 real Java TLC mutants 5A–5N (--tlc-only)
```
