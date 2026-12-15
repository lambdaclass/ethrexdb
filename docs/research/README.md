# `ethrexdb` Research Index

Organized index of active architecture, performance, and soundness research for `ethrexdb`.

## Documents
- [`soundness_roadmap.md`](./soundness_roadmap.md) — Institutional staker soundness & hardware chaos roadmap (live 48h+ Mainnet burn-in, `dm-flakey` / `SIGKILL` chaos rig, strict cgroup OOM & `ENOSPC` soaks, Multi-CL parity, public Soundness Dashboard feed).
- [`../state-branches.md`](../state-branches.md) — Isolated copy-on-write snapshot branches (`Database::begin_branch()`, PR #1) for MEV candidate block roots & proofs.
- [`../logs/EXPERIMENT_LOG.md`](../logs/EXPERIMENT_LOG.md) — Complete chronological record of all 58 milestones, real 496 GiB Mainnet `AB/BA` results, and honestly recorded dead-ends (including Format v7 `DataV7`).
- [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md) — Current Format v6 / M58 architecture specification.
- [`../../ROADMAP.md`](../../ROADMAP.md) — Milestones through M59 and the [ranked performance plan and papers](../../ROADMAP.md#performance-priorities-for-full-nodes).

---

## Active research

1. **Full nodes** can run the [prepared reads comparison](../prepared-reads.md#overlap-experiment) and measure [Mainnet read stalls](../prepared-reads.md#mainnet-replay-protocol) on six and sixteen cores. Client integration and partial EVM reuse remain open.
2. **Merkle and memory work** covers M60 storage hashing, M61 modularization and M62 cache allocation and device experiments. Test on private transactions too.
3. **BAL validation, catch-up sync and builders** have separate workloads and success criteria in the [roadmap](../../ROADMAP.md#performance-priorities-for-full-nodes).
4. **Soundness and rollout** follow [S1–S5](./soundness_roadmap.md) independently of performance experiments.
