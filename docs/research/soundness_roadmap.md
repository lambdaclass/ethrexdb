# `ethrexdb` Institutional Soundness & Chaos Roadmap

Companion to the client-wide Soundness Tracker, covering `ethrexdb`-specific formal verification, hardware power-loss torture, and live Mainnet burn-in milestones required before production / institutional staker rollout.

---

## Shipped Soundness Foundation (100% Green in CI @ `51ccef2`)
- **Memory safety:** `#![deny(unsafe_code)]` at crate root, `#![forbid(unsafe_code)]` across all core modules; audited `unsafe` confined strictly to `src/io/uring.rs` (enforced in CI).
- **7 TLC-Verified TLA+ Specifications (`specs/*.tla`):** `2,993,718` generated / `480,633` distinct states, 26 safety invariants + temporal liveness (`AlwaysEventuallyQuiescent`), verified in CI by Java TLC + exact Rust BFS bijection (`tests/tla_model_check.rs`) + 7/7 live runtime refinement traces (`tests/tla_refinement_trace.rs`).
- **Un-Bypassable Model–Implementation Drift Guard (`tests/soundness_drift_guard.rs`, `14/14`):** Zero-runtime-overhead compile-time exhaustive enum/struct/fingerprint locks (`PageKind`, `KeyTag`, `RootPage`, `LeafDirIdentity`, `DeltaLeafSpan`, `DeltaLeafOverlay`, `EpochAllocator`, `StorageSlotFilter`, `CodeSlab`, etc.), bidirectional `.tla` ↔ `.cfg` ↔ BFS ↔ refinement registry lock, and comment-stripped protocol-ordering anchors (`Barrier 1/2 fsync`, `ckpt.tainted`, `filter < cache < publish`, compaction `.lidx` detach before truncate, `set_lidx_desired` → post-`pub_lock` `apply_lidx_policy`).
- **Deterministic Swarm VOPR (`ethrexdb-sim`) & `SIGKILL` Fortress (`tests/soundness_fortress.rs`):** Multi-format (`v1..v6`) randomized simulation injecting commits, sessions, aborts, multi-block reorgs, async checkpoints, online compaction, offline outages, `ENOSPC`/`EIO` faults, 512-byte sector-tear crashes, bitrot, `.sflt`/`.lidx` checks, Yellow Paper `state_root` + `eth_getProof` checks, plus 6 real OS `SIGKILL` crash cycles and adversarial corruption matrices.

---

## Next Soundness Milestones (Institutional Staker Grade)

- [ ] **S1 — Live Mainnet 48h+ Burn-In (`concrete-ci2`, IN PROGRESS)**
  - Running live Format v6 + M58 (`ethrex-v6-a44c-m58` + Lighthouse) from block `26539877` with `ETHREXDB_PIN_BASE_SNAPSHOT=0`, `ETHREXDB_IDLE_PREMERKLE=1`, `.lidx`, `.sflt`, and `CodeSlab`.
  - **Exit criteria:** Full `~81k`-block Mainnet catch-up + `>= 48h` live head following with `0` state-root mismatches, `0` writer taints, flat disk size under epoch page reclamation + online compaction, flat RSS, and `ethrexdb-verify --uring` PASS at completion.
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
