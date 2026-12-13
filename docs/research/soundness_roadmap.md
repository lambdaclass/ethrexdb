# `ethrexdb` Institutional Soundness & Chaos Roadmap

Companion to the client-wide Soundness Tracker, covering `ethrexdb`-specific formal verification, hardware power-loss torture, and live Mainnet burn-in milestones required before production / institutional staker rollout.

---

## Shipped Soundness Foundation (100% Green in CI @ `51ccef2`)
- **Memory safety:** `#![deny(unsafe_code)]` at crate root, `#![forbid(unsafe_code)]` across all core modules; audited `unsafe` confined strictly to `src/io/uring.rs` (enforced in CI).
- **7 TLC-Verified TLA+ Specifications (`specs/*.tla`):** `2,993,718` generated / `480,633` distinct states, 26 safety invariants + temporal liveness (`AlwaysEventuallyQuiescent`), verified in CI by Java TLC + exact Rust BFS bijection (`tests/tla_model_check.rs`) + 7/7 live runtime refinement traces (`tests/tla_refinement_trace.rs`).
- **Un-Bypassable Model–Implementation Drift Guard (`tests/soundness_drift_guard.rs`, `14/14`):** Zero-runtime-overhead compile-time exhaustive enum/struct/fingerprint locks (`PageKind`, `KeyTag`, `RootPage`, `LeafDirIdentity`, `DeltaLeafSpan`, `DeltaLeafOverlay`, `EpochAllocator`, `StorageSlotFilter`, `CodeSlab`, etc.), bidirectional `.tla` ↔ `.cfg` ↔ BFS ↔ refinement registry lock, and comment-stripped protocol-ordering anchors (`Barrier 1/2 fsync`, `ckpt.tainted`, `filter < cache < publish`, compaction `.lidx` detach before truncate, `set_lidx_desired` → post-`pub_lock` `apply_lidx_policy`).
- **Deterministic Swarm VOPR (`ethrexdb-sim`) & `SIGKILL` Fortress (`tests/soundness_fortress.rs`):** Multi-format (`v1..v6`) randomized simulation injecting commits, sessions, aborts, multi-block reorgs, async checkpoints, online compaction, offline outages, `ENOSPC`/`EIO` faults, 512-byte sector-tear crashes, bitrot, `.sflt`/`.lidx` checks, Yellow Paper `state_root` + `eth_getProof` checks, plus 6 real OS `SIGKILL` crash cycles and adversarial corruption matrices.

---

## Next Soundness Milestones (Institutional & Aerospace Grade)

- [ ] **S0 — Root `soundness/` Aerospace Verification Suite (Mirroring `ethrex/soundness/`)**
  - Consolidate & expand all formal/simulation/chaos engines into a standalone root **`soundness/`** folder (excluded from default library/release builds so zero binary bloat) locked to `src/` via our un-bypassable Drift Guard:
    ```text
    soundness/
    ├── README.md          # Scoreboard, Invariant Registry, single entry point
    ├── ROADMAP.md         # Graduated from docs/research/soundness_roadmap.md
    ├── Makefile           # `make drift-guard`, `make tla`, `make trace-validate`, `make verus`, `make kani`, `make glue-reorg`, `make planted`, `make chaos`
    ├── drift_guard/       # Un-bypassable Model–Code Drift Guard (graduated/linked from tests/soundness_drift_guard.rs)
    ├── tla/               # 7+ TLA+ specs + Kuppe '24 real TLC trace validation (feeding recorded traces as TLC constraints)
    │                      # + M58 base+delta overlay theorem: `AcceleratedLookup(snapshot, key) == AuthoritativeTreeLookup(snapshot, key)`
    │                      #   and `AcceptedLeaf(snapshot, key, page_ref) => page_ref \in ReachableLeaves(snapshot.physical_root)`
    ├── verus/             # Verus linear-type SMT proofs on real Rust for zero-WAL alternating CoW root selection & safe epoch page reuse
    ├── kani/              # Bounded pure-Rust Kani harnesses for `page.rs`, `codec.rs`, `alloc.rs`, and `leaf_dir.rs` bounds/panic-freedom
    ├── glue_reorg/        # EL<->ethrexdb integration contract (FCU + FullSync 1-block, inside-checkpoint, cross-checkpoint & SIGKILL-mid-reorg)
    ├── planted/           # Planted 1-line mutation gates proving every verifier catches its target bug
    └── chaos/             # Real `dm-flakey` / `SIGKILL` / `ENOSPC` rigs + reverse reachable-account `CodeSlab` completeness scrub
    ```
  - **Key immediate S0 deliverables (from Codex `gpt-6.3-astra` + live Mainnet `26,622,155` burn-in):**
    1. **EL↔`ethrexdb` Live Reorg Glue Contract (`glue_reorg/`):** Drive FCU + FullSync against disk-backed `ethrexdb` without the harness calling `rollback()` (testing equal-height 1-block reorg like Mainnet `26,622,155`, inside-16-block checkpoint reorg, cross-checkpoint reorg, and `SIGKILL` mid-reorg — proving both fail-closed safety AND fork-switch liveness).
    2. **M58 Two-Source Lookup Refinement (`tla/LeafDirAndHotBucketCoherence.tla`):** Extend the TLA+ model & trace validator from base-only directory to M58's actual **base + delta overlay** with independent generation bounds, splits/merges, saturated deltas, and pinned snapshots.
    3. **Executable-State `CodeSlab` Completeness:** Extend `code_slab.rs` scrub with the reverse check: every reachable account with `code_hash != EMPTY_KECCAK` MUST have its verified bytecode present in `CodeSlab`.
    4. **Authenticated Node-Keyed `.sflt` Hardening:** Upgrade `storage_filter.rs` from 16-byte fixed mixing + CRC32C state-root tag to a node-local CSPRNG key over all 64 bytes + full authenticated sidecar binding (`state_root`, DB UUID, `PageRef`, generation).

- [ ] **S1 — Live Mainnet 48h+ Burn-In (`concrete-ci2`, IN PROGRESS)**
  - Running live Format v6 + M58 (`ethrex-v6-a44c-m58` + Lighthouse) from block `26539877` with `ETHREXDB_PIN_BASE_SNAPSHOT=0`, `ETHREXDB_IDLE_PREMERKLE=1`, `.lidx`, `.sflt`, and `CodeSlab`.
  - *Burn-in #1 result:* Verified **82,278 consecutive live Mainnet blocks** (`26,539,877 → 26,622,155`, `0` errors, flat `151 GiB` disk), then hit a real live 1-block Mainnet reorg (`0x6bc8cbfe... → 0x33ba...15fa`); `ethrexdb` failed closed with zero corruption and caught the missing EL↔DB reorg-rollback glue translation (now tracked in S0.1 before restarting the 48h burn-in).
  - **Exit criteria:** Full catch-up + live reorg handling + `>= 48h` live head following with `0` state-root mismatches, `0` writer taints, flat disk size under epoch page reclamation + online compaction, flat RSS, and `ethrexdb-verify --uring` PASS at completion.
- [ ] **S2 — Real-Hardware Power-Cut & `SIGKILL` Mainnet Chaos Rig (`dm-flakey` / `dm-dust`)**
  - Hit a dedicated live Mainnet `ethrexdb` copy every 10–30 minutes with real `SIGKILL` (`kill -9`) and Linux `dm-flakey` drop-writes during active block import, async checkpoints, online compaction, and `.lidx` refresh.
  - After every crash: restart, run full `ethrexdb-verify --uring` (CRC32C + allocator + dual-tree + `.lidx` + `.sflt` + `CodeSlab`), and assert bit-identical `state_root` + `eth_getProof` vs reference Geth/Nethermind (`>= 1,000` cycles, `0` corruptions).
- [ ] **S3 — Strict cgroup RAM-Cap (`16/32/64 GiB`, Swap Off) & `ENOSPC` Disk-Full Soak**
  - 7+ day continuous Mainnet soak under `16 GiB` (`1 GiB O_DIRECT`), `32 GiB`, and `64 GiB` cgroups (swap off) proving zero OOMs, flat RSS, and flat `~150 GiB` disk footprint.
  - Real `ENOSPC` partition-fill drill confirming `DbError::WriterTainted` fail-closed safety, intact last durable `RootPage`, and zero-loss recovery once space is freed.
- [ ] **S4 — Automated Zero-Resync Upgrade/Rollback & Multi-CL Parity**
  - Automated `vN ↔ vN+1` upgrade & rollback tests on full 150 GiB Mainnet `ethrexdb` + continuous parity verification across Lighthouse, Prysm, Teku, Nimbus, and Lodestar.
- [ ] **S5 — Public Soundness Dashboard JSON Feed**
  - Export machine-generated CI + Chaos Rig + Burn-In telemetry (`tla_states`, `drift_guard_status`, `vopr_cumulative_seeds`, `sigkill_powercut_cycles`, `verify_uring_passes`, `live_mainnet_blocks_verified`) to power the public Ethrex Soundness Dashboard.
