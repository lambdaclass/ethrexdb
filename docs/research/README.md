# `ethrexdb` Research Index

Organized index of active architecture, performance, and soundness research for `ethrexdb`.

## Documents
- [`soundness_roadmap.md`](./soundness_roadmap.md) — Institutional staker soundness & hardware chaos roadmap (live 48h+ Mainnet burn-in, `dm-flakey` / `SIGKILL` chaos rig, strict cgroup OOM & `ENOSPC` soaks, Multi-CL parity, public Soundness Dashboard feed).
- [`../state-branches.md`](../state-branches.md) — Isolated copy-on-write snapshot branches (`Database::branch()`, PR #1) for MEV candidate block roots & proofs.
- [`../logs/EXPERIMENT_LOG.md`](../logs/EXPERIMENT_LOG.md) — Complete chronological record of all 58 milestones, real 496 GiB Mainnet `AB/BA` results, and honestly recorded dead-ends (including Format v7 `DataV7`).
- [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md) — Current Format v6 / M58 architecture specification.
- [`../../ROADMAP.md`](../../ROADMAP.md) — Shipped milestones (M1–M58) and M59+ roadmap.

---

## Active Research Tracks (Post-M58 9/9 Sweep)

| Track | Target | Key Ideas | Status |
|---|---|---|---|
| **S1–S5 Soundness & Live Burn-In** | Institutional staker readiness | Live 48h+ Mainnet soak on `concrete-ci2` (`PIN_BASE_SNAPSHOT=0`), `dm-flakey` power-cut chaos rig, strict `16/32/64 GiB` cgroup swap-off soaks | **In Progress (S1 running)** |
| **M59 Warm Drain `< 2.0 ms`** | `~12.0 ms` warm steady (`-1.8 ms` vs `12 GiB` RocksDB) | Attack remaining `stor_m_us` (`1.24 ms`), `v4w_us` (`0.63 ms`), and `cvar_us` (`0.61 ms`) via incremental subtree retention, straggler splitting, and pipelined state hashing | **Next** |
| **EIP-7928 BAL Physical Execution Planner** | `3–5×` speedup on 100M+ gas blocks | Single-wave deterministic `.lidx` + `io_uring` physical page prefetch driven directly by BALs (zero speculative waste) | **Planned** |
| **AdCache (`EDBT '26`) & Zone-Aligned TRIM (`VLDB '26`)** | Dynamic RAM efficiency + `~1.0×` NVMe WA | Marginal `µs/MiB` cache auto-tuner across page/row/bucket/anchor tiers + lifetime-grouped append zones | **Planned** |
| **Modular Split (`M60`)** | Faster builds & easier audits | Split `src/db.rs` (`28.5k` LOC) & `src/tree.rs` (`13.2k` LOC) into submodules guarded by `soundness_drift_guard.rs` | **Planned** |
