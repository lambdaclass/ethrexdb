# TLA+ Refinement & Un-Bypassable Model–Code Drift Guard

This directory documents the verification architecture linking all **8 formal TLA+ specifications / 10 TLC configurations** (`7` in [`specs/`](../../specs/) + `1` spec with `3` configs in [`soundness/tla/`](../tla/)) directly to `ethrexdb` with **zero production hot-path runtime overhead**.

## Four-Layer Zero-Drift Architecture

1. **Model–Implementation Drift Guards (Root `tests/soundness_drift_guard.rs` `14/14` + S0 `soundness/tests/s0_drift_guard.rs` `5/5`):**
   - **Compile-time surface locks:** Exhaustive `match` (zero `_ =>` wildcards) on `PageKind`, `KeyTag`, `StorageAnchorLoc`, `NodeKind`, `PageLifetime`, `RetireUpdate`, `At`; exhaustive struct field destructuring; deterministic `const fn soundness_layout_fingerprint()` locks on encapsulated structs.
   - **Bidirectional `.tla` / `.cfg` / Rust parity:** Verifies non-trivial `INVARIANT` and `PROPERTY` definitions (rejecting `== TRUE`), `FairSpec` weak-fairness clauses, exact 12-action `Next` set, ALL-9 CFG-to-BFS constant parity (including exact reader string identities!) across ALL 3 M58 configs (`M58BaseDeltaReorg.cfg`, `M58BaseDeltaReorgAutoSeal.cfg`, `M58BaseDeltaReorgRetireCap.cfg`), active test bodies rejecting `#[ignore]`, `#[cfg(...)]`, and `#[cfg_attr(...)]`, and exact `Cargo.lock` dependency parity for `spawned-concurrency` / `spawned-rt`.
   - **Shared-core protocol anchors (textual ordering):** Comment-/string-stripped, token-compacted checks inside named production functions (`run_durable_checkpoint_locked`, `commit_flat_v2_inner`, `Database::rollback`, `ReorgRing::rollback`, `ReorgRing::rebase_after_checkpoint` `Arc::ptr_eq`, `DeltaLeafOverlay::advance`, `PublishedLeafDir::advance_for_checkpoint`, `PublishedLeafDir::lookup_live_key`), exercised identically by `soundness/tests/planted_bug_kills.rs` (gates 1A–1K).
   - **AST-token `unsafe` audit:** Comment-/string-stripped token scan over every `.rs` file in `src/` (outside `src/io/uring.rs`) and `soundness/`.

2. **Exhaustive Rust BFS & Tarjan Fair-SCC Liveness (`tests/tla_model_check.rs` `7/7` + `soundness/tests/m58_bfs_liveness.rs` `3/3`):**
   - `m58_bfs_liveness.rs` mirrors `soundness/tla/M58BaseDeltaReorg.tla` 1-to-1 across ALL 3 configs (`1,576,341` distinct / `8,138,326` gen for `CheckpointLag=2`; `1,072,325` distinct / `5,094,150` gen for `AutoSeal`; `1,366,229` distinct / `7,048,358` gen for `RetireCap MaxRetired=1`), checks all 4 safety invariants + `DurableHeightMonotonic` + `DurablePromotionExact` + `SealedPrefixImmutable`, verifies **exact Tarjan SCC fair-cycle temporal liveness** on both full and crash-free graphs, and asserts non-vacuous coverage of attached-to-attached `RebuildLidx` refreshes, attached-mode delta saturation skips, attached fallback reads, depth-2 rollbacks, auto-seal transitions, retirement-cap `.lidx` detachments, sealed-backlog compactions, nonzero-floor rebases, and concurrent `DetachLidx` during in-flight checkpoints.

3. **Live Executable Code-to-TLA+ Refinement Traces (`tests/tla_refinement_trace.rs` `8/8` + `soundness/tests/m58_refinement_trace.rs` `3/3`):**
   - `m58_refinement_trace.rs` drives a real Format v6 `Database` in **automatic-checkpoint mode** (`auto_checkpoint=true`, `async_checkpoint=true`, `checkpoint_lag=2`, matching `M58BaseDeltaReorg.tla`'s full-floor `AsyncCkptStart` scope; manual `auto_checkpoint=false` partial `checkpoint_through` is verified in `tests/async_ckpt.rs`) over `BlockingInterceptStore`, projects real state directly via `Database::soundness_runtime_counters()` (dedicated `SoundnessReaderGuard` excluding internal leases) + `ReadSnapshot::ring_snapshot_info()` (including `next_id`) + `published_lidx()` (and decodes `RootPage` slots `0`/`1` directly from stable media on `PowerCut` — zero fabricated state clones!), intercepts `CheckpointActor` right AFTER Barrier-2 sync and `precomputed_lidx = Some(...)` construction and BEFORE `pub_lock` to witness BOTH a post-Barrier-2/pre-rebase `PowerCut` (`AsyncCkptComplete ; PowerCut` via `check_post_barrier2_powercut`) AND concurrent `DetachLidx` stale-directory rejection, verifies isolated single-key `+1 hit / +0 fallback` M58 delta reads, and proves 100% same-generation account/storage/deletion equivalence against an independent no-`.lidx` authoritative DB.

4. **Real Java TLA+ TLC (`tlc2.TLC`, `8/8` Specs / `10/10` Configs + `9/9` TLC Planted Kills in CI):**
   - Runs across every `specs/*.cfg` and `soundness/tla/*.cfg` (`23,274,552` generated / `4,495,528` distinct states, `0` violations) with isolated per-config `-metadir` directories AND **actual parsed TLC generated/distinct state-count assertions**, plus clean baseline + TLC planted-bug kills `5A–5I`.

## Quick Command

```bash
cargo test --release --test soundness_drift_guard --test tla_model_check --test tla_refinement_trace
cargo test --locked --manifest-path soundness/Cargo.toml --release
```
