# `ethrexdb` Institutional Soundness & Chaos Roadmap (`soundness/ROADMAP.md`)

Synced 1-to-1 with [`docs/research/soundness_roadmap.md`](../docs/research/soundness_roadmap.md).

## Milestone Status Table

| Milestone | Scope | Status | Verification Evidence |
|---|---|---|---|
| **Foundation** | `#![forbid(unsafe_code)]` (0 unsafe outside `src/io/uring.rs`), 7 `specs/*.tla`, 14/14 root Drift Guard, Swarm VOPR & `SIGKILL` Fortress | **SHIPPED** | 100% Green in CI (`.github/workflows/formal-verify.yml`) |
| **S0 — Core** | Standalone root `soundness/` crate (`--locked`, pinned `Cargo.lock` full `spawned-*` parity): `M58BaseDeltaReorg.tla` (8th TLC spec, 3 configs: `CheckpointLag=2`, `AutoSeal CheckpointLag=1`, `RetireCap MaxRetired=1`, non-circular per-prefix `logicalAfter`, serialized `RebuildLidx` incl. attached-to-attached refresh + concurrent `DetachLidx`, sealed-backlog `CompactDetachLidx`, 2-phase async rebase, attached saturation fallback & retirement-cap detachment, `DurablePromotionExact`, `SealedPrefixImmutable`), S0 Drift Guard (`5/5` + exact `Spec`/`FairSpec`/4-invariant/4-property/`M58LookupOutcome`/`SnapshotM58Safe` normalized locks across all 8/8 specs + complete `vars` tuple, `SPECIFICATION`, & bidirectional `CONSTANTS` parity locks + ALL-9 CFG constant lock incl. readers + `#[cfg]`/`#[ignore]` guard + `Arc::ptr_eq` & internal uncounted-read anchors + AST-token `unsafe` audit + duplicate-rejecting `spawned-*` `Cargo.lock` parity), 3-config exact-edge Tarjan fair-SCC BFS + 12/12 zero-fabrication live refinement trace (incl. live attached-to-attached `RebuildLidx` refresh, post-Barrier-2/pre-rebase `PowerCut` witnesses before & after detach, post-precompute `.lidx` detach race, isolated delta hit, same-gen no-`.lidx` equivalence, media-decoded `PowerCut`, disk-backed `.lidx` sidecar recovery), 100% independent pure-Rust Yellow Paper MPT oracle, Exhaustive `O(overlay_accounts)` Reverse `CodeSlab` Completeness Oracle (+ unflushed power-loss & stale-valid-`.cidx` recovery), DB-side EL↔`ethrexdb` Reorg Glue Reference Contract (+ post-publication sync checkpoint failure reconciliation & historical/retained duplicate-hash pre-rollback rejection), 100%-Kill Planted-Bug Harness (`4/4` Rust `1A–1K, 2A–2C, 3A–3U, 4A–4C` + `9/9` TLC `5A–5I`), `soundness/verify.sh` (parsed TLC state counts, parsed VOPR counts, & enforced test counts for all suites) | **SHIPPED** | TLC `9/9` specs / `11/11` configs (`23,275,950` gen / `4,496,058` distinct, `0` errors), `soundness/` crate 100% PASS, Planted `100%` kill rate (`4/4` Rust + `9/9` TLC `5A–5I`), Disjoint VOPR `340/340` PASS |
| **S0 — Follow-ups** | Verus linear-type SMT proofs (`verus/`), Kani pure-Rust bounded harnesses (`kani/`), Authenticated node-keyed CSPRNG `.sflt` hardening, full `ethrex` FCU/FullSync harness in `lambdaclass/ethrex` | **PLANNED** | Tracked for post-S0 hardening PRs |
| **S1** | Live Mainnet 48h+ Burn-In (`concrete-ci2`, Format v6 + M58 + live reorg handling + `ethrexdb-verify --uring`) | **IN PROGRESS** | Burn-in #1 verified `82,278` consecutive live blocks (`26,539,877 → 26,622,155`, `0` errors, flat `151 GiB` disk); restarting with EL↔DB reorg glue |
| **S2** | Real-Hardware Power-Cut & `SIGKILL` Mainnet Chaos Rig (`dm-flakey` / `dm-dust`, `>= 1,000` cycles) | **PLANNED** | `scripts/dm_flakey_crash_loop.sh` rig |
| **S3** | Strict cgroup RAM-Cap (`16/32/64 GiB`, Swap Off) & `ENOSPC` Disk-Full 7-Day Soak | **PLANNED** | Fail-closed `DbError::WriterTainted` verified in unit/drift tests; 7-day soak pending |
| **S4** | Automated Zero-Resync `vN ↔ vN+1` Upgrade/Rollback & Multi-CL Parity (Lighthouse, Prysm, Teku, Nimbus, Lodestar) | **PLANNED** | Format `v1..v6` differential matrix shipped; multi-CL soak pending |
| **S5** | Public Soundness Dashboard JSON Feed | **PLANNED** | Telemetry schema pending |

## Database testing priorities

The [implementation roadmap](../docs/research/soundness_roadmap.md#database-testing-priorities) gives the acceptance checks. The [v6 history tests](tests/support/histories.rs) run in the standalone verification suite.

| Priority | Approach | In CI | Next milestone |
| --- | --- | --- | --- |
| P0 | [TigerBeetle liveness testing](https://tigerbeetle.com/blog/2023-07-06-simulation-testing-for-liveness/) | Restore storage after pre-publication failures, require checkpoint progress on the same writer, drain and reopen | Run an explicit recovery phase after each asynchronous simulation seed and detect stalled requests |
| P0 | [CockroachDB and Pebble metamorphic testing](https://www.cockroachlabs.com/blog/metamorphic-testing-the-database/) | Replay 12 seeded histories across three v6 configurations and compare observations and durable receipts | Expand to generated histories with asynchronous I/O, persist failures and automatically shrink them |
| P0 | [Jepsen linearizability](https://jepsen.io/consistency/models/linearizable) | Record v6 snapshot acquisition intervals around single commits and rollbacks, check pinned reads and reject three inconsistent histories | Check longer histories with competing writers, indeterminate outcomes, power cuts and client restarts |
| P1 | [Jepsen transactional consistency](https://jepsen.io/consistency/models/strong-serializable) | Existing local bank and version tests in [jepsen_mvcc.rs](../tests/jepsen_mvcc.rs) | Run independent history analysis on the Ethrex integration with fault injection and an explicit durability contract |

Keep the execution replay and the storage test campaign separate. A matching mainnet root measures agreement on the replayed inputs. The next acceptance criteria cover concurrency, recovery, and reproduction of failures.
