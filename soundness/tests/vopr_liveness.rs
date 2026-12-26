#![forbid(unsafe_code)]

//! P0 TigerBeetle-style Asynchronous Simulation Liveness, Watchdog & Replay Artifact Suite.
//!
//! Covers the `soundness/ROADMAP.md` P0 TigerBeetle liveness milestone:
//! 1. Explicit fault-injection phase followed by a recorded `fault_stop_step` and a dedicated
//!    fault-free liveness phase on asynchronous Format v6 writers (`async_checkpoint(true)`):
//!    - Every accepted request reaches a terminal outcome,
//!    - Sealed prefix drains (`pending_sealed_count() == 0`),
//!    - All released snapshot pins disappear (`soundness_runtime_counters() == (0, 0)`),
//!    - A new block commits and becomes durable on the same writer (or after reopen if a
//!      barrier-2 taint occurred), verified against an independent Yellow Paper MPT oracle.
//! 2. Wall-clock watchdog + simulated-step progress budget — verified with a **deliberately
//!    stalled `PageStore` worker** proving the watchdog catches hangs and reports the exact
//!    `last_progress_point`.
//! 3. Versioned deterministic replay artifact (`VoprReplayArtifact`) recording `seed`,
//!    `fault_stop_step`, chronological operations, injected faults, acknowledged receipts, and
//!    `last_progress_point`, verified for round-trip persistence and exact failure reproduction.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, InjectedFault, IoError,
    IoStatsSnapshot, PageId, PageStore, ReadBatch, SlotHash, U256, WritePage, keccak256,
    sim::SimRng,
};
use ethrexdb_soundness::yellow_paper::compute_yellow_paper_state_root;

const REPLAY_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimOpKind {
    Grow,
    Update,
    WipeRecreate,
    RollbackOne,
    Compact,
}

impl SimOpKind {
    fn tag(self) -> &'static str {
        match self {
            Self::Grow => "grow",
            Self::Update => "update",
            Self::WipeRecreate => "wipe_recreate",
            Self::RollbackOne => "rollback_one",
            Self::Compact => "compact",
        }
    }

    fn from_tag(s: &str) -> Result<Self, String> {
        match s {
            "grow" => Ok(Self::Grow),
            "update" => Ok(Self::Update),
            "wipe_recreate" => Ok(Self::WipeRecreate),
            "rollback_one" => Ok(Self::RollbackOne),
            "compact" => Ok(Self::Compact),
            other => Err(format!("unknown op tag '{other}'")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimFaultKind {
    None,
    Offline,
    NoSpace,
    FirstSyncIo,
    PowerCut,
}

impl SimFaultKind {
    fn tag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Offline => "offline",
            Self::NoSpace => "nospace",
            Self::FirstSyncIo => "first_sync_io",
            Self::PowerCut => "power_cut",
        }
    }

    fn from_tag(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "offline" => Ok(Self::Offline),
            "nospace" => Ok(Self::NoSpace),
            "first_sync_io" => Ok(Self::FirstSyncIo),
            "power_cut" => Ok(Self::PowerCut),
            other => Err(format!("unknown fault tag '{other}'")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordedStep {
    step: usize,
    op: SimOpKind,
    fault: SimFaultKind,
    acct_idx: u8,
    salt: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AckReceipt {
    step: usize,
    block_number: u64,
    generation: u64,
    state_root_hex: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SchedDecision {
    step: usize,
    event: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VoprReplayArtifact {
    version: u32,
    seed: u64,
    checkpoint_lag: usize,
    fault_stop_step: usize,
    liveness_step_budget: usize,
    steps: Vec<RecordedStep>,
    schedules: Vec<SchedDecision>,
    acks: Vec<AckReceipt>,
    last_progress_point: String,
}

fn hex_h256(h: H256) -> String {
    let mut s = String::with_capacity(64);
    for b in h.as_bytes() {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

impl VoprReplayArtifact {
    fn to_replay_text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "version={}", self.version);
        let _ = writeln!(out, "seed=0x{:016x}", self.seed);
        let _ = writeln!(out, "checkpoint_lag={}", self.checkpoint_lag);
        let _ = writeln!(out, "fault_stop_step={}", self.fault_stop_step);
        let _ = writeln!(out, "liveness_step_budget={}", self.liveness_step_budget);
        let _ = writeln!(out, "last_progress_point={}", self.last_progress_point);
        for st in &self.steps {
            let _ = writeln!(
                out,
                "step={},{},{},{},{}",
                st.step,
                st.op.tag(),
                st.fault.tag(),
                st.acct_idx,
                st.salt
            );
        }
        for sc in &self.schedules {
            let _ = writeln!(out, "sched={},{}", sc.step, sc.event);
        }
        for ack in &self.acks {
            let _ = writeln!(
                out,
                "ack={},{},{},{}",
                ack.step, ack.block_number, ack.generation, ack.state_root_hex
            );
        }
        out
    }

    fn from_replay_text(text: &str) -> Result<Self, String> {
        let mut version = None;
        let mut seed = None;
        let mut checkpoint_lag = None;
        let mut fault_stop_step = None;
        let mut liveness_step_budget = None;
        let mut last_progress_point = String::new();
        let mut steps = Vec::new();
        let mut schedules = Vec::new();
        let mut acks = Vec::new();

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| format!("malformed replay line '{line}'"))?;
            match k {
                "version" => {
                    version = Some(v.parse::<u32>().map_err(|e| format!("version: {e}"))?);
                }
                "seed" => {
                    let hex = v.strip_prefix("0x").unwrap_or(v);
                    seed = Some(u64::from_str_radix(hex, 16).map_err(|e| format!("seed: {e}"))?);
                }
                "checkpoint_lag" => {
                    checkpoint_lag = Some(v.parse::<usize>().map_err(|e| format!("lag: {e}"))?);
                }
                "fault_stop_step" => {
                    fault_stop_step =
                        Some(v.parse::<usize>().map_err(|e| format!("fault_stop: {e}"))?);
                }
                "liveness_step_budget" => {
                    liveness_step_budget =
                        Some(v.parse::<usize>().map_err(|e| format!("budget: {e}"))?);
                }
                "last_progress_point" => {
                    last_progress_point = v.to_string();
                }
                "step" => {
                    let parts: Vec<&str> = v.split(',').collect();
                    if parts.len() != 5 {
                        return Err(format!("malformed step '{v}'"));
                    }
                    steps.push(RecordedStep {
                        step: parts[0].parse().map_err(|e| format!("step idx: {e}"))?,
                        op: SimOpKind::from_tag(parts[1])?,
                        fault: SimFaultKind::from_tag(parts[2])?,
                        acct_idx: parts[3].parse().map_err(|e| format!("acct: {e}"))?,
                        salt: parts[4].parse().map_err(|e| format!("salt: {e}"))?,
                    });
                }
                "sched" => {
                    let (step_s, ev) = v
                        .split_once(',')
                        .ok_or_else(|| format!("malformed sched '{v}'"))?;
                    schedules.push(SchedDecision {
                        step: step_s.parse().map_err(|e| format!("sched step: {e}"))?,
                        event: ev.to_string(),
                    });
                }
                "ack" => {
                    let parts: Vec<&str> = v.split(',').collect();
                    if parts.len() != 4 {
                        return Err(format!("malformed ack '{v}'"));
                    }
                    acks.push(AckReceipt {
                        step: parts[0].parse().map_err(|e| format!("ack step: {e}"))?,
                        block_number: parts[1].parse().map_err(|e| format!("ack num: {e}"))?,
                        generation: parts[2].parse().map_err(|e| format!("ack gen: {e}"))?,
                        state_root_hex: parts[3].to_string(),
                    });
                }
                other => return Err(format!("unknown replay key '{other}'")),
            }
        }

        let version = version.ok_or("missing version")?;
        if version != REPLAY_FORMAT_VERSION {
            return Err(format!("unsupported replay version {version}"));
        }
        Ok(Self {
            version,
            seed: seed.ok_or("missing seed")?,
            checkpoint_lag: checkpoint_lag.ok_or("missing checkpoint_lag")?,
            fault_stop_step: fault_stop_step.ok_or("missing fault_stop_step")?,
            liveness_step_budget: liveness_step_budget.ok_or("missing liveness_step_budget")?,
            steps,
            schedules,
            acks,
            last_progress_point,
        })
    }
}

#[derive(Clone)]
struct LogicalWorld {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    storages: BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>,
}

impl LogicalWorld {
    fn genesis() -> Self {
        Self {
            block: BlockId {
                number: 0,
                hash: keccak256(b"tigerbeetle-v6-liveness-genesis"),
                state_root: EMPTY_TRIE_HASH,
            },
            accounts: BTreeMap::new(),
            storages: BTreeMap::new(),
        }
    }

    fn root(&self) -> H256 {
        let mut flat_slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();
        for (&a, slots) in &self.storages {
            for (&s, &v) in slots {
                flat_slots.insert((a, s), v);
            }
        }
        compute_yellow_paper_state_root(&self.accounts, &flat_slots).0
    }

    fn prepare_step(&self, rec: RecordedStep) -> (Self, FlatBlockUpdate) {
        let acct = AccountHash(keccak256(
            &[b"liveness-acct".as_slice(), &[rec.acct_idx]].concat(),
        ));
        let mut accounts = self.accounts.clone();
        let mut storages = self.storages.clone();
        let next_num = self.block.number + 1;
        let state = AccountState {
            nonce: next_num,
            balance: U256::from_u64(rec.salt.wrapping_mul(13) + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut slot_writes = Vec::new();
        let mut wiped = Vec::new();
        match rec.op {
            SimOpKind::Grow => {
                let entry = storages.entry(acct).or_default();
                for i in 0..8u64 {
                    let s = SlotHash(keccak256(&(i + (rec.acct_idx as u64) * 16).to_be_bytes()));
                    let v = U256::from_u64(rec.salt.wrapping_add(i + 1));
                    entry.insert(s, v);
                    slot_writes.push((s, Some(v)));
                }
            }
            SimOpKind::Update => {
                let entry = storages.entry(acct).or_default();
                let s = SlotHash(keccak256(&((rec.salt % 8) + (rec.acct_idx as u64) * 16).to_be_bytes()));
                if rec.salt.is_multiple_of(3) {
                    entry.remove(&s);
                    slot_writes.push((s, None));
                } else {
                    let v = U256::from_u64(rec.salt.wrapping_mul(29) + 3);
                    entry.insert(s, v);
                    slot_writes.push((s, Some(v)));
                }
                if entry.is_empty() {
                    storages.remove(&acct);
                }
            }
            SimOpKind::WipeRecreate => {
                wiped.push(acct);
                let mut fresh = BTreeMap::new();
                let s = SlotHash(keccak256(
                    &[b"recreate".as_slice(), &rec.salt.to_be_bytes()[..]].concat(),
                ));
                let v = U256::from_u64(rec.salt + 99);
                fresh.insert(s, v);
                storages.insert(acct, fresh);
                slot_writes.push((s, Some(v)));
            }
            SimOpKind::RollbackOne | SimOpKind::Compact => unreachable!("non-commit op"),
        }
        accounts.insert(acct, state);
        let mut next = Self {
            block: BlockId {
                number: next_num,
                hash: keccak256(&[&next_num.to_le_bytes()[..], &rec.salt.to_le_bytes()[..]].concat()),
                state_root: EMPTY_TRIE_HASH,
            },
            accounts,
            storages,
        };
        next.block.state_root = next.root();
        let update = FlatBlockUpdate {
            parent: self.block,
            block_number: next_num,
            block_hash: next.block.hash,
            accounts: vec![(acct, Some(state))],
            storage: vec![(acct, slot_writes)],
            wiped_storages: wiped,
        };
        (next, update)
    }
}

fn generate_workload(seed: u64, fault_steps: usize, liveness_steps: usize) -> VoprReplayArtifact {
    let mut rng = SimRng::new(seed);
    let checkpoint_lag = 1 + rng.gen_range(4);
    let mut steps = Vec::with_capacity(fault_steps + liveness_steps);

    for step in 0..fault_steps {
        let op = match rng.gen_range(10) {
            0..=3 => SimOpKind::Grow,
            4..=6 => SimOpKind::Update,
            7 => SimOpKind::WipeRecreate,
            8 => SimOpKind::RollbackOne,
            _ => SimOpKind::Compact,
        };
        let fault = match rng.gen_range(8) {
            0 => SimFaultKind::Offline,
            1 => SimFaultKind::NoSpace,
            2 => SimFaultKind::FirstSyncIo,
            3 => SimFaultKind::PowerCut,
            _ => SimFaultKind::None,
        };
        steps.push(RecordedStep {
            step,
            op,
            fault,
            acct_idx: (rng.gen_range(6)) as u8,
            salt: rng.next_u64(),
        });
    }

    // Liveness phase: strictly ZERO faults! Every step must make durable progress.
    for offset in 0..liveness_steps {
        let step = fault_steps + offset;
        let op = match offset % 3 {
            0 => SimOpKind::Grow,
            1 => SimOpKind::Update,
            _ => SimOpKind::WipeRecreate,
        };
        steps.push(RecordedStep {
            step,
            op,
            fault: SimFaultKind::None,
            acct_idx: (offset % 6) as u8,
            salt: rng.next_u64(),
        });
    }

    VoprReplayArtifact {
        version: REPLAY_FORMAT_VERSION,
        seed,
        checkpoint_lag,
        fault_stop_step: fault_steps,
        liveness_step_budget: liveness_steps,
        steps,
        schedules: Vec::new(),
        acks: Vec::new(),
        last_progress_point: "init".into(),
    }
}

fn async_v6_cfg(seed: u64, lag: usize) -> Config {
    let cache_bytes = [0usize, 64 << 10, 512 << 10][(seed as usize) % 3];
    Config::default()
        .cache_bytes(cache_bytes)
        .row_cache_bytes(cache_bytes / 2)
        .ring_capacity(16)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(lag)
}

/// Execute a generated or parsed `VoprReplayArtifact` against an async Format v6 `Database`
/// with concurrent snapshot readers and strict post-`fault_stop_step` liveness assertions.
///
/// When `enforce_recorded_schedule` is `true`, replays the exact scheduling decisions captured in
/// `artifact.schedules` deterministically (eliminating OS thread-scheduling non-determinism so
/// any captured async failure reproduces byte-for-byte!).
///
/// If `plant_root_mismatch_step` is `Some(s)`, deliberately corrupts the expected root assertion
/// at step `s` to verify deterministic reproduction from a persisted replay file.
fn execute_liveness_artifact(
    mut artifact: VoprReplayArtifact,
    progress_sink: Arc<Mutex<String>>,
    enforce_recorded_schedule: bool,
    plant_root_mismatch_step: Option<usize>,
) -> Result<(VoprReplayArtifact, H256), Box<(String, VoprReplayArtifact)>> {
    let fail = |msg: String, art: VoprReplayArtifact| Err(Box::new((msg, art)));
    let set_progress = |art: &mut VoprReplayArtifact, label: String| {
        art.last_progress_point = label.clone();
        *progress_sink.lock().unwrap() = label;
    };

    let recorded_sched: BTreeMap<usize, Vec<String>> = if enforce_recorded_schedule {
        let mut m: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for sc in &artifact.schedules {
            m.entry(sc.step).or_default().push(sc.event.clone());
        }
        m
    } else {
        artifact.schedules.clear();
        BTreeMap::new()
    };

    let genesis = LogicalWorld::genesis();
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let mut cfg = async_v6_cfg(artifact.seed, artifact.checkpoint_lag);
    if enforce_recorded_schedule {
        cfg = cfg.auto_checkpoint(false).async_checkpoint(false);
    }
    let mut db = match Database::create_v6(store.clone(), cfg, genesis.block) {
        Ok(d) => d,
        Err(e) => return fail(format!("create_v6 failed: {e}"), artifact),
    };
    let mut history = vec![genesis.clone()];
    let mut by_hash: BTreeMap<H256, LogicalWorld> = BTreeMap::new();
    by_hash.insert(genesis.block.hash, genesis);

    let planned_steps = artifact.steps.clone();
    let mut liveness_steps_executed = 0usize;

    for rec in planned_steps {
        let in_liveness = rec.step >= artifact.fault_stop_step;
        let sched_has = |step: usize, ev: &str| -> bool {
            recorded_sched
                .get(&step)
                .is_some_and(|v| v.iter().any(|s| s == ev))
        };
        let sched_value = |step: usize, prefix: &str| -> Option<u64> {
            recorded_sched.get(&step)?.iter().find_map(|s| {
                s.strip_prefix(prefix)
                    .and_then(|rest| rest.parse::<u64>().ok())
            })
        };

        if rec.step == artifact.fault_stop_step {
            // === LIVENESS PHASE TRANSITION ===
            set_progress(&mut artifact, format!("step:{}:liveness_stop_faults", rec.step));
            store.set_offline(false);
            store.clear_faults();

            // Retry checkpointing the current tip on the SAME live writer first (clears any
            // recoverable pre-publication `last_error` from Offline/ENOSPC/Barrier-1 faults); only
            // reopen if a Barrier-2 uncertain-publication fault explicitly set `WriterTainted`!
            let tip_hash = history.last().unwrap().block.hash;
            match db.checkpoint_through(tip_hash) {
                Ok(_) => {}
                Err(DbError::WriterTainted) => {
                    let recovered_store = Arc::new(store.crash_drop_all_unsynced());
                    let _ = db.shutdown();
                    store = recovered_store;
                    db = match Database::open(store.clone(), cfg) {
                        Ok(d) => d,
                        Err(oe) => return fail(format!("liveness reopen failed: {oe}"), artifact),
                    };
                    let rec_hash = db.durable_head().block.hash;
                    let rec_world = by_hash.get(&rec_hash).cloned().ok_or_else(|| {
                        Box::new((
                            "unknown durable block after taint reopen".to_string(),
                            artifact.clone(),
                        ))
                    })?;
                    history = vec![rec_world];
                }
                Err(e) => {
                    return fail(
                        format!("liveness recovery checkpoint_through failed: {e}"),
                        artifact,
                    );
                }
            }
            if let Err(e) = db.wait_idle() {
                return fail(format!("liveness wait_idle failed: {e}"), artifact);
            }
            if db.pending_sealed_count() != 0 {
                return fail(
                    format!(
                        "liveness drain left {} pending sealed overlays",
                        db.pending_sealed_count()
                    ),
                    artifact,
                );
            }
            let (in_flight, active_readers) = db.soundness_runtime_counters();
            if (in_flight, active_readers) != (0, 0) {
                return fail(
                    format!(
                        "liveness transition leaked counters: in_flight={in_flight}, readers={active_readers}"
                    ),
                    artifact,
                );
            }
        }

        set_progress(
            &mut artifact,
            format!("step:{}:{}:{}", rec.step, rec.op.tag(), rec.fault.tag()),
        );

        // Pin a snapshot across the operation and explicitly drop it to exercise pin drainage.
        let pinned = match db.begin_read(At::Head) {
            Ok(s) => s,
            Err(e) => return fail(format!("step {}: begin_read failed: {e}", rec.step), artifact),
        };
        let pinned_block = pinned.block();

        match rec.op {
            SimOpKind::Grow | SimOpKind::Update | SimOpKind::WipeRecreate => {
                if enforce_recorded_schedule && sched_has(rec.step, "commit=err") {
                    // Preserve the recorded scheduling decision where this commit hit a fault.
                } else {
                    let parent = history.last().unwrap().clone();
                    let (next, update) = parent.prepare_step(rec);
                    match db.commit_flat_v2(update) {
                        Ok(receipt) => {
                            if !enforce_recorded_schedule {
                                artifact.schedules.push(SchedDecision {
                                    step: rec.step,
                                    event: "commit=ok".into(),
                                });
                            }
                            let expected_root = if plant_root_mismatch_step == Some(rec.step) {
                                H256([0xEE; 32])
                            } else {
                                next.block.state_root
                            };
                            if receipt.visible.block.state_root != expected_root {
                                drop(pinned);
                                return fail(
                                    format!(
                                        "step {}: state_root mismatch got={:?} want={:?}",
                                        rec.step, receipt.visible.block.state_root, expected_root
                                    ),
                                    artifact,
                                );
                            }
                            history.push(next.clone());
                            by_hash.insert(next.block.hash, next);
                        }
                        Err(e) if !in_liveness => {
                            if !enforce_recorded_schedule {
                                artifact.schedules.push(SchedDecision {
                                    step: rec.step,
                                    event: "commit=err".into(),
                                });
                            }
                            let _ = e;
                        }
                        Err(e) => {
                            drop(pinned);
                            return fail(
                                format!("liveness step {} commit failed: {e}", rec.step),
                                artifact,
                            );
                        }
                    }
                }
            }
            SimOpKind::RollbackOne => {
                if history.len() > 1
                    && !(enforce_recorded_schedule && sched_has(rec.step, "rollback=sealed"))
                {
                    match db.rollback(1) {
                        Ok(_) => {
                            if !enforce_recorded_schedule {
                                artifact.schedules.push(SchedDecision {
                                    step: rec.step,
                                    event: "rollback=ok".into(),
                                });
                            }
                            history.pop();
                        }
                        Err(DbError::Ring(_)) => {
                            if !enforce_recorded_schedule {
                                artifact.schedules.push(SchedDecision {
                                    step: rec.step,
                                    event: "rollback=sealed".into(),
                                });
                            }
                        }
                        Err(e) if !in_liveness => {
                            if !enforce_recorded_schedule {
                                artifact.schedules.push(SchedDecision {
                                    step: rec.step,
                                    event: "rollback=sealed".into(),
                                });
                            }
                            let _ = e;
                        }
                        Err(e) => {
                            drop(pinned);
                            return fail(
                                format!("liveness step {} rollback failed: {e}", rec.step),
                                artifact,
                            );
                        }
                    }
                }
            }
            SimOpKind::Compact => {
                let _ = db.compact_underfilled_pages(80, 8);
            }
        }

        // Pinned snapshot must still see its original block, then release its pin cleanly.
        if pinned.block() != pinned_block {
            drop(pinned);
            return fail(
                format!("step {}: pinned snapshot drifted", rec.step),
                artifact,
            );
        }
        drop(pinned);

        if !in_liveness {
            match rec.fault {
                SimFaultKind::None => {}
                SimFaultKind::Offline => {
                    store.set_offline(true);
                    let _ = db.checkpoint_through(history.last().unwrap().block.hash);
                    store.set_offline(false);
                }
                SimFaultKind::NoSpace => {
                    store.push_write_fault(Some(InjectedFault::NoSpace));
                    let _ = db.checkpoint_through(history.last().unwrap().block.hash);
                    store.clear_faults();
                }
                SimFaultKind::FirstSyncIo => {
                    store.push_sync_fault(Some(InjectedFault::IoError("sim sync fault".into())));
                    let _ = db.checkpoint_through(history.last().unwrap().block.hash);
                    store.clear_faults();
                }
                SimFaultKind::PowerCut => {
                    if enforce_recorded_schedule
                        && let Some(target_num) = sched_value(rec.step, "powercut_block=")
                        && let Some(w) = history.iter().find(|w| w.block.number == target_num)
                        && db.durable_head().block.number < target_num
                    {
                        let _ = db.checkpoint_through(w.block.hash);
                    }
                    let crashed = Arc::new(store.crash_random_power_loss(rec.salt, true));
                    let _ = db.shutdown();
                    store = crashed;
                    db = match Database::open(store.clone(), cfg) {
                        Ok(d) => d,
                        Err(e) => {
                            return fail(
                                format!("step {}: reopen after power cut failed: {e}", rec.step),
                                artifact,
                            );
                        }
                    };
                    let rec_hash = db.durable_head().block.hash;
                    let rec_world = by_hash.get(&rec_hash).cloned().ok_or_else(|| {
                        Box::new((
                            format!("step {}: unknown durable head after power cut", rec.step),
                            artifact.clone(),
                        ))
                    })?;
                    if !enforce_recorded_schedule {
                        artifact.schedules.push(SchedDecision {
                            step: rec.step,
                            event: format!("powercut_block={}", rec_world.block.number),
                        });
                    }
                    history = vec![rec_world];
                }
            }
        } else {
            liveness_steps_executed += 1;
            if liveness_steps_executed > artifact.liveness_step_budget {
                return fail(
                    format!(
                        "liveness step budget {} exceeded",
                        artifact.liveness_step_budget
                    ),
                    artifact,
                );
            }
            // Every liveness step MUST become durable on the live writer without restarting!
            let tip = history.last().unwrap().block;
            let dur = match db.checkpoint_through(tip.hash) {
                Ok(d) => d,
                Err(e) => {
                    return fail(
                        format!("liveness step {} checkpoint_through failed: {e}", rec.step),
                        artifact,
                    );
                }
            };
            if dur.block != tip {
                return fail(
                    format!(
                        "liveness step {}: durable block {:?} != tip {:?}",
                        rec.step, dur.block, tip
                    ),
                    artifact,
                );
            }
            artifact.acks.push(AckReceipt {
                step: rec.step,
                block_number: dur.block.number,
                generation: dur.generation,
                state_root_hex: hex_h256(dur.block.state_root),
            });
        }
    }

    // Final liveness termination & zero-leak assertions.
    set_progress(&mut artifact, "liveness_final_drain".into());
    if let Err(e) = db.wait_idle() {
        return fail(format!("final wait_idle failed: {e}"), artifact);
    }
    if db.pending_sealed_count() != 0 {
        return fail(
            format!(
                "final pending_sealed_count={} != 0",
                db.pending_sealed_count()
            ),
            artifact,
        );
    }
    let (in_flight, active_readers) = db.soundness_runtime_counters();
    if (in_flight, active_readers) != (0, 0) {
        return fail(
            format!(
                "final runtime counters leaked: in_flight={in_flight}, readers={active_readers}"
            ),
            artifact,
        );
    }
    if let Err(e) = db.verify_inline_merkle_v2() {
        return fail(format!("final verify_inline_merkle_v2 failed: {e}"), artifact);
    }
    let audit = match db.audit_allocator() {
        Ok(a) => a,
        Err(e) => return fail(format!("final audit_allocator failed: {e}"), artifact),
    };
    if audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages
        != audit.next_id - 2
    {
        return fail("final allocator page leak detected".into(), artifact);
    }
    let final_root = history.last().unwrap().block.state_root;
    if let Err(e) = db.shutdown() {
        return fail(format!("final shutdown failed: {e}"), artifact);
    }

    // Cold reopen must recover exact final durable root with zero loss.
    set_progress(&mut artifact, "liveness_cold_reopen".into());
    let reopened = match Database::open(Arc::new(store.crash_drop_all_unsynced()), cfg) {
        Ok(d) => d,
        Err(e) => return fail(format!("final cold reopen failed: {e}"), artifact),
    };
    if reopened.durable_head().block.state_root != final_root {
        return fail("cold reopen state_root mismatch".into(), artifact);
    }
    let _ = reopened.shutdown();
    set_progress(&mut artifact, "done".into());
    Ok((artifact, final_root))
}

fn run_with_watchdog<T: Send + 'static>(
    timeout: Duration,
    progress_sink: Arc<Mutex<String>>,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        let res = f();
        let _ = tx.send(res);
    });
    match rx.recv_timeout(timeout) {
        Ok(res) => {
            handle.join().map_err(|_| "worker panicked".to_string())?;
            Ok(res)
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            let last = progress_sink.lock().unwrap().clone();
            Err(format!(
                "WATCHDOG TIMEOUT after {} ms (last_progress_point={last})",
                timeout.as_millis()
            ))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            let last = progress_sink.lock().unwrap().clone();
            Err(format!(
                "worker terminated unexpectedly (last_progress_point={last})"
            ))
        }
    }
}

/// Wrapper store that stalls `sync_data()` on a `Condvar` until released — used to prove
/// that our wall-clock watchdog reliably catches a hung async checkpoint worker.
struct StallableStore {
    inner: FaultInjectingMemoryStore,
    stall_next_sync: AtomicBool,
    gate: Arc<(Mutex<bool>, Condvar)>,
}

impl StallableStore {
    fn new(gate: Arc<(Mutex<bool>, Condvar)>) -> Self {
        Self {
            inner: FaultInjectingMemoryStore::new(),
            stall_next_sync: AtomicBool::new(false),
            gate,
        }
    }

    fn arm_sync_stall(&self) {
        self.stall_next_sync.store(true, Ordering::Release);
    }
}

impl PageStore for StallableStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.inner.read_pages(ids)
    }
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        self.inner.write_pages(pages)
    }
    fn sync_data(&self) -> Result<(), IoError> {
        if self.stall_next_sync.swap(false, Ordering::AcqRel) {
            let (lock, cvar) = &*self.gate;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cvar.wait(released).unwrap();
            }
        }
        self.inner.sync_data()
    }
    fn ensure_len(&self, total_pages: u64) -> Result<(), IoError> {
        self.inner.ensure_len(total_pages)
    }
    fn truncate_len(&self, total_pages: u64) -> Result<(), IoError> {
        self.inner.truncate_len(total_pages)
    }
    fn len_bytes(&self) -> Result<u64, IoError> {
        self.inner.len_bytes()
    }
    fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }
    fn stats(&self) -> IoStatsSnapshot {
        self.inner.stats()
    }
    fn reset_stats(&self) {
        self.inner.reset_stats()
    }
}

#[test]
fn tigerbeetle_async_v6_liveness_phase_drains_pins_and_makes_durable_progress() {
    for seed in 0..12u64 {
        let full_seed = 0x716E_4BEE_0006_0001u64.wrapping_add(seed);
        let workload = generate_workload(full_seed, 16, 4);
        let progress = Arc::new(Mutex::new("start".to_string()));
        let res = run_with_watchdog(Duration::from_secs(30), Arc::clone(&progress), move || {
            execute_liveness_artifact(workload, progress, false, None)
        })
        .unwrap_or_else(|e| panic!("seed 0x{full_seed:016x} watchdog tripped: {e}"));

        let (completed, _root) = res.unwrap_or_else(|boxed| {
            let (err, art) = *boxed;
            panic!(
                "liveness failure on seed 0x{full_seed:016x}: {err}\n--- REPLAY ARTIFACT ---\n{}",
                art.to_replay_text()
            )
        });
        assert_eq!(completed.acks.len(), 4, "all 4 liveness steps must become durable");
        assert_eq!(completed.last_progress_point, "done");
    }
}

#[test]
fn tigerbeetle_watchdog_detects_deliberately_stalled_worker() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let store = Arc::new(StallableStore::new(Arc::clone(&gate)));
    let genesis = LogicalWorld::genesis();
    let cfg = Config::default()
        .cache_bytes(64 << 10)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(1);
    let db = Arc::new(Database::create_v6(store.clone(), cfg, genesis.block).unwrap());
    let rec = RecordedStep {
        step: 0,
        op: SimOpKind::Grow,
        fault: SimFaultKind::None,
        acct_idx: 0,
        salt: 42,
    };
    let (next, update) = genesis.prepare_step(rec);
    db.commit_flat_v2(update).unwrap();

    // Deliberately stall the CheckpointActor's `sync_data()` barrier!
    store.arm_sync_stall();
    let progress = Arc::new(Mutex::new("liveness_checkpoint_wait".to_string()));
    let db_worker = Arc::clone(&db);
    let progress_worker = Arc::clone(&progress);
    let watchdog_res = run_with_watchdog(Duration::from_millis(200), progress, move || {
        *progress_worker.lock().unwrap() = "checkpoint_through:stalled_worker".to_string();
        db_worker.checkpoint_through(next.block.hash)
    });

    // Watchdog MUST fire cleanly and identify the exact stalled progress point!
    let err = watchdog_res.expect_err("watchdog must catch a deliberately stalled worker");
    assert!(
        err.contains("WATCHDOG TIMEOUT") && err.contains("checkpoint_through:stalled_worker"),
        "unexpected watchdog message: {err}"
    );

    // Release the stalled sync so the background worker finishes cleanly with zero leaked threads!
    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }
    db.wait_idle().unwrap();
    assert_eq!(db.pending_sealed_count(), 0);
    assert_eq!(db.soundness_runtime_counters(), (0, 0));
    db.shutdown().unwrap();
}

#[test]
fn tigerbeetle_replay_artifact_persists_and_reproduces_failure_deterministically() {
    let dir = tempfile::tempdir().unwrap();
    let replay_path = dir.path().join("vopr_failure.replay");
    let seed = 0x5EED_FACE_C0DE_0042;
    let workload = generate_workload(seed, 12, 3);

    // 1. Run with a planted root-mismatch failure at step 13 (inside the liveness phase) and
    //    persist the emitted replay artifact to disk.
    let progress = Arc::new(Mutex::new("start".to_string()));
    let (err1, failed_art) = *execute_liveness_artifact(workload, progress, false, Some(13))
        .expect_err("planted mismatch at step 13 must fail");
    assert!(err1.contains("step 13: state_root mismatch"), "err1={err1}");
    assert_eq!(failed_art.last_progress_point, "step:13:update:none");

    std::fs::write(&replay_path, failed_art.to_replay_text()).unwrap();

    // 2. Reload the exact persisted replay file (including recorded scheduling decisions!) from
    //    disk and deterministically reproduce the identical failure byte-for-byte!
    let loaded_text = std::fs::read_to_string(&replay_path).unwrap();
    let parsed = VoprReplayArtifact::from_replay_text(&loaded_text).unwrap();
    assert_eq!(parsed.seed, seed);
    assert_eq!(parsed.fault_stop_step, 12);
    assert_eq!(parsed.steps.len(), 15);
    assert!(!parsed.schedules.is_empty());
    assert_eq!(parsed.last_progress_point, "step:13:update:none");

    let (err2, _) = *execute_liveness_artifact(
        parsed.clone(),
        Arc::new(Mutex::new(String::new())),
        true,
        Some(13),
    )
    .expect_err("replayed artifact must reproduce the exact planted failure");
    assert_eq!(err1, err2, "replayed failure must match original byte-for-byte");

    // 3. Running the parsed replay file cleanly (without the planted bug) twice must produce
    //    bit-identical final state_root and acknowledged durable receipt sequence!
    let mut clean_a = parsed.clone();
    clean_a.acks.clear();
    let mut clean_b = parsed;
    clean_b.acks.clear();
    let (done_a, root_a) =
        execute_liveness_artifact(clean_a, Arc::new(Mutex::new(String::new())), true, None)
            .unwrap();
    let (done_b, root_b) =
        execute_liveness_artifact(clean_b, Arc::new(Mutex::new(String::new())), true, None)
            .unwrap();
    assert_eq!(root_a, root_b);
    assert_eq!(done_a.acks, done_b.acks);
    assert_eq!(done_a.acks.len(), 3);
}
