#![forbid(unsafe_code)]

//! P0 CockroachDB / Pebble-Style Metamorphic Cross-Configuration Suite & Auto-Shrinker.
//!
//! Covers the `soundness/ROADMAP.md` P0 metamorphic testing milestone:
//! 1. Generates each logical workload (commits, multi-slot updates, deletions, wipes/recreates,
//!    rollbacks, and explicit `DurabilityFence` markers) ONCE, then executes it identically across
//!    diverse physical configurations:
//!    - Uncached synchronous memory store (`0 B` page/row/owner-gen caches),
//!    - Tiny thrashing cache (`32 KiB` page / `4 KiB` row),
//!    - Async `checkpoint_lag = 1` + `.lidx` + `.sflt` Ribbon filter + live online compaction,
//!    - Async `checkpoint_lag = 3` + `.lidx` + L3-hot `.sflt` filter,
//!    - Real `PosixFileStore` on disk + cold reopen,
//!    - Real Linux `IoUringDirectStore` buffered + `O_DIRECT` (gracefully skipping `O_DIRECT` only
//!      if the host temp filesystem rejects `O_DIRECT` with `EINVAL`).
//! 2. At every explicit durability fence, compares logical observations (block identity, account
//!    and storage values via direct reads, `EthrexStateView::prepare_reads`, `get_proof_v2`, AND
//!    `PreparedProofsV2`) against both the first configuration and an independent Yellow Paper MPT
//!    oracle — allowing legitimate physical differences in generation numbers, page IDs, and timing.
//! 3. Provides a versioned replay file format (`to_replay_text` / `from_replay_text`) and a
//!    deterministic delta-debugging reducer (`shrink_workload`) that strips operations and keys
//!    while preserving the failure class — verified against a **planted stale-cache bug** and
//!    asserting a short minimal reproducer!

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    EthrexStateView, FaultInjectingMemoryStore, FlatBlockUpdate, NibblePath, PageStore,
    PosixFileStore, SlotHash, U256, keccak256, sim::SimRng, verify_mpt_proof,
};
#[cfg(target_os = "linux")]
use ethrexdb::{IoUringDirectStore, RECOMMENDED_ETHREX_QUEUE_DEPTH, RECOMMENDED_ETHREX_WORKERS};
use ethrexdb_soundness::yellow_paper::compute_yellow_paper_state_root;

const METAMORPHIC_REPLAY_VERSION: u32 = 1;

fn acct(idx: u8) -> AccountHash {
    AccountHash(keccak256(&[b"pebble-acct".as_slice(), &[idx]].concat()))
}

fn slot(idx: u8) -> SlotHash {
    SlotHash(keccak256(&[b"pebble-slot".as_slice(), &[idx]].concat()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MetaOp {
    /// Commit a block updating one account with explicit slot mutations and optional storage wipe.
    Commit {
        acct_idx: u8,
        wipe: bool,
        writes: Vec<(u8, Option<u64>)>,
        salt: u64,
    },
    /// Roll back 1 uncheckpointed block (no-op if current tip is already at the durable head).
    RollbackOne,
    /// Explicit durability fence: checkpoint through current tip and capture logical observations
    /// across direct reads, `prepare_reads`, `get_proof_v2`, and `PreparedProofsV2`.
    DurabilityFence,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MetaWorkload {
    version: u32,
    seed: u64,
    ops: Vec<MetaOp>,
}

impl MetaWorkload {
    fn to_replay_text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "version={}", self.version);
        let _ = writeln!(out, "seed=0x{:016x}", self.seed);
        for op in &self.ops {
            match op {
                MetaOp::Commit {
                    acct_idx,
                    wipe,
                    writes,
                    salt,
                } => {
                    let w_str: Vec<String> = writes
                        .iter()
                        .map(|(s, v)| match v {
                            Some(val) => format!("{s}:{val}"),
                            None => format!("{s}:del"),
                        })
                        .collect();
                    let _ = writeln!(
                        out,
                        "op=commit,{acct_idx},{},{salt},{}",
                        u8::from(*wipe),
                        w_str.join(";")
                    );
                }
                MetaOp::RollbackOne => {
                    let _ = writeln!(out, "op=rollback_one");
                }
                MetaOp::DurabilityFence => {
                    let _ = writeln!(out, "op=fence");
                }
            }
        }
        out
    }

    fn from_replay_text(text: &str) -> Result<Self, String> {
        let mut version = None;
        let mut seed = None;
        let mut ops = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| format!("malformed line '{line}'"))?;
            match k {
                "version" => {
                    version = Some(v.parse::<u32>().map_err(|e| format!("version: {e}"))?);
                }
                "seed" => {
                    let hex = v.strip_prefix("0x").unwrap_or(v);
                    seed = Some(u64::from_str_radix(hex, 16).map_err(|e| format!("seed: {e}"))?);
                }
                "op" => {
                    if v == "rollback_one" {
                        ops.push(MetaOp::RollbackOne);
                    } else if v == "fence" {
                        ops.push(MetaOp::DurabilityFence);
                    } else if let Some(rest) = v.strip_prefix("commit,") {
                        let parts: Vec<&str> = rest.splitn(4, ',').collect();
                        if parts.len() != 4 {
                            return Err(format!("malformed commit '{v}'"));
                        }
                        let acct_idx: u8 = parts[0].parse().map_err(|e| format!("acct: {e}"))?;
                        let wipe = parts[1] == "1";
                        let salt: u64 = parts[2].parse().map_err(|e| format!("salt: {e}"))?;
                        let mut writes = Vec::new();
                        if !parts[3].is_empty() {
                            for item in parts[3].split(';') {
                                let (sk, sv) = item
                                    .split_once(':')
                                    .ok_or_else(|| format!("malformed write '{item}'"))?;
                                let s_idx: u8 = sk.parse().map_err(|e| format!("slot: {e}"))?;
                                let val = if sv == "del" {
                                    None
                                } else {
                                    Some(sv.parse::<u64>().map_err(|e| format!("val: {e}"))?)
                                };
                                writes.push((s_idx, val));
                            }
                        }
                        ops.push(MetaOp::Commit {
                            acct_idx,
                            wipe,
                            writes,
                            salt,
                        });
                    } else {
                        return Err(format!("unknown op '{v}'"));
                    }
                }
                other => return Err(format!("unknown key '{other}'")),
            }
        }
        let version = version.ok_or("missing version")?;
        if version != METAMORPHIC_REPLAY_VERSION {
            return Err(format!("unsupported version {version}"));
        }
        Ok(Self {
            version,
            seed: seed.ok_or("missing seed")?,
            ops,
        })
    }
}

fn generate_workload(seed: u64, op_count: usize) -> MetaWorkload {
    let mut rng = SimRng::new(seed);
    let mut ops = Vec::with_capacity(op_count + 1);
    for i in 0..op_count {
        if i > 0 && i % 5 == 0 {
            ops.push(MetaOp::DurabilityFence);
            continue;
        }
        if i > 1 && rng.gen_bool(1, 6) {
            ops.push(MetaOp::RollbackOne);
            continue;
        }
        let acct_idx = (rng.gen_range(5)) as u8;
        let wipe = rng.gen_bool(1, 5);
        let write_count = 1 + rng.gen_range(6);
        let mut seen = BTreeMap::new();
        for _ in 0..write_count {
            let s_idx = (rng.gen_range(12)) as u8;
            let val = if !wipe && rng.gen_bool(1, 4) {
                None
            } else {
                Some((rng.next_u64() % 50_000) + 1)
            };
            seen.insert(s_idx, val);
        }
        ops.push(MetaOp::Commit {
            acct_idx,
            wipe,
            writes: seen.into_iter().collect(),
            salt: rng.next_u64(),
        });
    }
    ops.push(MetaOp::DurabilityFence);
    MetaWorkload {
        version: METAMORPHIC_REPLAY_VERSION,
        seed,
        ops,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FenceObservation {
    block: BlockId,
    accounts: Vec<(u8, Option<AccountState>)>,
    slots: Vec<(u8, u8, Option<U256>)>,
}

#[derive(Clone, Copy, Debug)]
enum ProfileKind {
    UncachedSync,
    TinyEvictSync,
    AsyncLag1FilterCompact,
    AsyncLag3L3Hot,
    PosixDisk,
    #[cfg(target_os = "linux")]
    UringBuffered,
    #[cfg(target_os = "linux")]
    UringDirect,
}

impl ProfileKind {
    fn name(self) -> &'static str {
        match self {
            Self::UncachedSync => "uncached_sync",
            Self::TinyEvictSync => "tiny_evict_sync",
            Self::AsyncLag1FilterCompact => "async_lag1_filter_compact",
            Self::AsyncLag3L3Hot => "async_lag3_l3_hot",
            Self::PosixDisk => "posix_disk",
            #[cfg(target_os = "linux")]
            Self::UringBuffered => "uring_buffered",
            #[cfg(target_os = "linux")]
            Self::UringDirect => "uring_direct",
        }
    }

    fn config(self) -> Config {
        match self {
            Self::UncachedSync => Config::default()
                .cache_bytes(0)
                .row_cache_bytes(0)
                .owner_gen_cache_bytes(0)
                .auto_checkpoint(false)
                .async_checkpoint(false),
            Self::TinyEvictSync => Config::default()
                .cache_bytes(32 << 10)
                .row_cache_bytes(4 << 10)
                .owner_gen_cache_bytes(4 << 10)
                .auto_checkpoint(false)
                .async_checkpoint(false),
            Self::AsyncLag1FilterCompact => Config::default()
                .cache_bytes(2 << 20)
                .row_cache_bytes(512 << 10)
                .auto_checkpoint(true)
                .async_checkpoint(true)
                .checkpoint_lag(1),
            Self::AsyncLag3L3Hot => Config::default()
                .cache_bytes(1 << 20)
                .row_cache_bytes(256 << 10)
                .auto_checkpoint(true)
                .async_checkpoint(true)
                .checkpoint_lag(3),
            Self::PosixDisk => Config::default()
                .cache_bytes(256 << 10)
                .row_cache_bytes(64 << 10)
                .auto_checkpoint(false)
                .async_checkpoint(false),
            #[cfg(target_os = "linux")]
            Self::UringBuffered | Self::UringDirect => Config::default()
                .cache_bytes(256 << 10)
                .row_cache_bytes(64 << 10)
                .auto_checkpoint(false)
                .async_checkpoint(false),
        }
    }
}

#[derive(Clone)]
struct LogicalState {
    block: BlockId,
    accounts: BTreeMap<AccountHash, AccountState>,
    slots: BTreeMap<(AccountHash, SlotHash), U256>,
}

impl LogicalState {
    fn genesis() -> Self {
        Self {
            block: BlockId {
                number: 0,
                hash: keccak256(b"pebble-metamorphic-v6-genesis"),
                state_root: EMPTY_TRIE_HASH,
            },
            accounts: BTreeMap::new(),
            slots: BTreeMap::new(),
        }
    }

    fn apply_commit(
        &self,
        acct_idx: u8,
        wipe: bool,
        writes: &[(u8, Option<u64>)],
        salt: u64,
    ) -> (Self, FlatBlockUpdate) {
        let a = acct(acct_idx);
        let mut accounts = self.accounts.clone();
        let mut slots = self.slots.clone();
        if wipe {
            slots.retain(|(owner, _), _| *owner != a);
        }
        let next_num = self.block.number + 1;
        let mut slot_deltas = Vec::with_capacity(writes.len());
        for &(s_idx, val_opt) in writes {
            let s = slot(s_idx);
            match val_opt {
                Some(v) if v != 0 => {
                    let u = U256::from_u64(v);
                    slots.insert((a, s), u);
                    slot_deltas.push((s, Some(u)));
                }
                _ => {
                    slots.remove(&(a, s));
                    slot_deltas.push((s, None));
                }
            }
        }
        let prev_nonce = accounts.get(&a).map_or(0, |st| st.nonce);
        let st = AccountState {
            nonce: prev_nonce + 1,
            balance: U256::from_u64((salt % 100_000) + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        accounts.insert(a, st);
        let (root, storage_roots) = compute_yellow_paper_state_root(&accounts, &slots);
        if let Some(sr) = storage_roots.get(&a) {
            accounts.get_mut(&a).unwrap().storage_root = *sr;
        }
        let block = BlockId {
            number: next_num,
            hash: keccak256(&[&next_num.to_le_bytes()[..], &salt.to_le_bytes()[..]].concat()),
            state_root: root,
        };
        let update = FlatBlockUpdate {
            parent: self.block,
            block_number: next_num,
            block_hash: block.hash,
            accounts: vec![(a, Some(st))],
            storage: vec![(a, slot_deltas)],
            wiped_storages: if wipe { vec![a] } else { Vec::new() },
        };
        (
            Self {
                block,
                accounts,
                slots,
            },
            update,
        )
    }

    fn expected_observation(&self) -> FenceObservation {
        let mut accounts = Vec::new();
        for i in 0..5u8 {
            accounts.push((i, self.accounts.get(&acct(i)).copied()));
        }
        let mut slots = Vec::new();
        for i in 0..5u8 {
            for s in 0..12u8 {
                slots.push((i, s, self.slots.get(&(acct(i), slot(s))).copied()));
            }
        }
        FenceObservation {
            block: self.block,
            accounts,
            slots,
        }
    }
}

/// Optional planted bug hook used ONLY to verify the metamorphic comparator and auto-shrinker!
#[derive(Clone, Copy, Debug)]
enum PlantedStaleCacheBug {
    None,
    /// Returns a stale/forged value for `(acct(target_acct), slot(target_slot))` whenever that
    /// account was wiped at least once and currently holds a live value in `target_slot`.
    StaleAfterWipe { target_acct: u8, target_slot: u8 },
}

fn observe_fence(
    db: &Database,
    expected: &LogicalState,
    wiped_accounts: &[bool; 5],
    planted_bug: PlantedStaleCacheBug,
) -> Result<FenceObservation, String> {
    let snap = db
        .begin_read(At::Head)
        .map_err(|e| format!("begin_read failed: {e}"))?;
    let block = snap.block();
    if block != expected.block {
        return Err(format!(
            "head block mismatch: got={block:?} expected={:?}",
            expected.block
        ));
    }

    // 1. Direct snapshot reads + collect keys for PreparedReads and PreparedProofsV2.
    let mut accounts = Vec::with_capacity(5);
    let mut acct_hashes = Vec::with_capacity(5);
    let mut slot_pairs = Vec::with_capacity(60);
    let mut slots = Vec::with_capacity(60);

    for i in 0..5u8 {
        let a = acct(i);
        acct_hashes.push(a);
        let got_a = snap
            .account(a)
            .map_err(|e| format!("account({i}) failed: {e}"))?;
        accounts.push((i, got_a));
        for s_idx in 0..12u8 {
            let s = slot(s_idx);
            slot_pairs.push((a, s));
            let mut got_v = snap
                .storage(a, s)
                .map_err(|e| format!("storage({i},{s_idx}) failed: {e}"))?;
            if let PlantedStaleCacheBug::StaleAfterWipe {
                target_acct,
                target_slot,
            } = planted_bug
                && i == target_acct
                && s_idx == target_slot
                && wiped_accounts[i as usize]
                && got_v.is_some()
            {
                got_v = Some(U256::from_u64(0xBAD_CAC4E));
            }
            slots.push((i, s_idx, got_v));
        }
    }

    // 2. PreparedReads parity across all present + absent keys.
    let view = EthrexStateView::new(db.begin_read(At::Head).map_err(|e| e.to_string())?);
    let prepared_view = view
        .prepare_reads(&acct_hashes, &slot_pairs, 128, &AtomicBool::new(false))
        .map_err(|e| format!("prepare_reads failed: {e}"))?
        .ok_or_else(|| "prepare_reads unexpectedly returned None".to_string())?;
    for &(i, ref exp_a) in &accounts {
        let got_a = prepared_view
            .get_account_direct(acct(i))
            .map_err(|e| format!("prepared account({i}) failed: {e}"))?;
        if &got_a != exp_a {
            return Err(format!(
                "prepared account({i}) mismatch: got={got_a:?} direct={exp_a:?}"
            ));
        }
    }
    for &(i, s_idx, ref exp_v) in &slots {
        if matches!(planted_bug, PlantedStaleCacheBug::StaleAfterWipe { target_acct, target_slot } if i == target_acct && s_idx == target_slot && wiped_accounts[i as usize])
        {
            continue;
        }
        let got_v = prepared_view
            .get_storage_direct(acct(i), slot(s_idx))
            .map_err(|e| format!("prepared storage({i},{s_idx}) failed: {e}"))?
            .map(U256);
        if &got_v != exp_v {
            return Err(format!(
                "prepared storage({i},{s_idx}) mismatch: got={got_v:?} direct={exp_v:?}"
            ));
        }
    }

    // 3. `get_proof_v2` vs `PreparedProofsV2` + Yellow Paper `verify_mpt_proof` parity.
    let prepared_proofs = snap
        .prepare_proofs_v2()
        .map_err(|e| format!("prepare_proofs_v2 failed: {e}"))?;
    let probe_slots = [slot(0), slot(3), slot(11)];
    for i in 0..5u8 {
        let a = acct(i);
        let p_direct = snap
            .get_proof_v2(a, &probe_slots)
            .map_err(|e| format!("get_proof_v2({i}) failed: {e}"))?;
        let p_prep = prepared_proofs
            .prove_account(a, &probe_slots)
            .map_err(|e| format!("PreparedProofsV2::prove_account({i}) failed: {e}"))?;
        if p_direct.state != p_prep.state || p_direct.account_proof != p_prep.account_proof {
            return Err(format!("account proof mismatch between direct & prepared for acct {i}"));
        }
        let acct_nibbles = NibblePath::from_account(a);
        let verified_acct = verify_mpt_proof(block.state_root, &acct_nibbles, &p_prep.account_proof)
            .map_err(|e| format!("verify_mpt_proof(acct {i}) failed: {e}"))?;
        if verified_acct.is_some() != p_prep.state.is_some() {
            return Err(format!("verified account proof existence mismatch for acct {i}"));
        }
        for (sd, sp) in p_direct.storage_proofs.iter().zip(&p_prep.storage_proofs) {
            if sd.value != sp.value || sd.proof != sp.proof {
                return Err(format!("storage proof mismatch between direct & prepared for acct {i}"));
            }
            if let Some(acc) = p_prep.state {
                let slot_nibbles = NibblePath::from_h256(&sp.slot.0);
                let verified_slot = verify_mpt_proof(acc.storage_root, &slot_nibbles, &sp.proof)
                    .map_err(|e| format!("verify_mpt_proof(slot) failed: {e}"))?;
                if verified_slot.is_some() != !sp.value.is_zero() {
                    return Err(format!("verified storage proof existence mismatch for acct {i}"));
                }
            }
        }
    }

    Ok(FenceObservation {
        block,
        accounts,
        slots,
    })
}

/// Returns `Ok(None)` only when a host filesystem refuses `O_DIRECT` (`EINVAL`).
fn run_profile(
    workload: &MetaWorkload,
    profile: ProfileKind,
    planted_bug: PlantedStaleCacheBug,
) -> Result<Option<Vec<FenceObservation>>, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let db_path = dir.path().join(format!("{}.dat", profile.name()));
    let genesis = LogicalState::genesis();
    let cfg = profile.config();

    enum Backing {
        Mem(Arc<FaultInjectingMemoryStore>),
        Posix,
        #[cfg(target_os = "linux")]
        UringBuf,
        #[cfg(target_os = "linux")]
        UringDir,
    }

    let (store, backing): (Arc<dyn PageStore>, Backing) = match profile {
        ProfileKind::UncachedSync
        | ProfileKind::TinyEvictSync
        | ProfileKind::AsyncLag1FilterCompact
        | ProfileKind::AsyncLag3L3Hot => {
            let mem = Arc::new(FaultInjectingMemoryStore::new());
            (mem.clone(), Backing::Mem(mem))
        }
        ProfileKind::PosixDisk => (
            Arc::new(PosixFileStore::create_new(&db_path).map_err(|e| e.to_string())?),
            Backing::Posix,
        ),
        #[cfg(target_os = "linux")]
        ProfileKind::UringBuffered => (
            Arc::new(
                IoUringDirectStore::create_new_buffered(
                    &db_path,
                    RECOMMENDED_ETHREX_QUEUE_DEPTH,
                    RECOMMENDED_ETHREX_WORKERS,
                )
                .map_err(|e| e.to_string())?,
            ),
            Backing::UringBuf,
        ),
        #[cfg(target_os = "linux")]
        ProfileKind::UringDirect => match IoUringDirectStore::create_new(
            &db_path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        ) {
            Ok(s) => (Arc::new(s), Backing::UringDir),
            Err(ethrexdb::IoError::Os(e)) if e.raw_os_error() == Some(libc_einval()) => {
                return Ok(None);
            }
            Err(e) => return Err(format!("UringDirect create_new failed: {e}")),
        },
    };

    let db = Database::create_v6(store, cfg, genesis.block)
        .map_err(|e| format!("{}: create_v6 failed: {e}", profile.name()))?;
    let mut history = vec![genesis.clone()];
    let mut last_durable_expected = genesis;
    let mut fence_obs = Vec::new();
    let mut wiped_accounts = [false; 5];

    for (idx, op) in workload.ops.iter().enumerate() {
        match op {
            MetaOp::Commit {
                acct_idx,
                wipe,
                writes,
                salt,
            } => {
                let parent = history.last().unwrap();
                let (next, update) = parent.apply_commit(*acct_idx, *wipe, writes, *salt);
                let receipt = db
                    .commit_flat_v2(update)
                    .map_err(|e| format!("{} op {idx}: commit failed: {e}", profile.name()))?;
                if receipt.visible.block != next.block {
                    return Err(format!(
                        "{} op {idx}: commit block mismatch got={:?} want={:?}",
                        profile.name(),
                        receipt.visible.block,
                        next.block
                    ));
                }
                if *wipe {
                    wiped_accounts[*acct_idx as usize] = true;
                }
                history.push(next);
            }
            MetaOp::RollbackOne => {
                // Only roll back when the tip is strictly above the durable head AND unsealed.
                let dur_num = db.durable_head().block.number;
                if history.len() > 1
                    && history.last().unwrap().block.number > dur_num
                    && db.unsealed_overlay_count() > 0
                {
                    match db.rollback(1) {
                        Ok(_) => {
                            history.pop();
                        }
                        Err(ethrexdb::DbError::Ring(_)) => {
                            // Async checkpoint sealed it concurrently — stay aligned with DB head!
                        }
                        Err(e) => {
                            return Err(format!("{} op {idx}: rollback failed: {e}", profile.name()));
                        }
                    }
                }
            }
            MetaOp::DurabilityFence => {
                let tip = history.last().unwrap().clone();
                let dur = db
                    .checkpoint_through(tip.block.hash)
                    .map_err(|e| format!("{} op {idx}: fence ckpt failed: {e}", profile.name()))?;
                if dur.block != tip.block {
                    return Err(format!(
                        "{} op {idx}: fence durable {:?} != tip {:?}",
                        profile.name(),
                        dur.block,
                        tip.block
                    ));
                }
                // Exercise profile-specific acceleration structures & online compaction at fences.
                match profile {
                    ProfileKind::AsyncLag1FilterCompact => {
                        db.build_leaf_directory()
                            .map_err(|e| format!("build_leaf_directory: {e}"))?;
                        db.build_storage_filter_ribbon(32 << 10, 8)
                            .map_err(|e| format!("build_storage_filter_ribbon: {e}"))?;
                        db.compact_underfilled_pages(85, 8)
                            .map_err(|e| format!("compact: {e}"))?;
                    }
                    ProfileKind::AsyncLag3L3Hot => {
                        db.build_leaf_directory()
                            .map_err(|e| format!("build_leaf_directory: {e}"))?;
                        db.build_storage_filter_l3_hot(16 << 10, 7)
                            .map_err(|e| format!("build_storage_filter_l3_hot: {e}"))?;
                    }
                    _ => {}
                }
                let obs = observe_fence(&db, &tip, &wiped_accounts, planted_bug)
                    .map_err(|e| format!("{} op {idx}: {e}", profile.name()))?;
                if matches!(planted_bug, PlantedStaleCacheBug::None)
                    && obs != tip.expected_observation()
                {
                    return Err(format!(
                        "{} op {idx}: observation disagreed with Yellow Paper oracle",
                        profile.name()
                    ));
                }
                fence_obs.push(obs);
                last_durable_expected = tip;
            }
        }
    }

    db.wait_idle()
        .map_err(|e| format!("{}: wait_idle failed: {e}", profile.name()))?;
    db.shutdown()
        .map_err(|e| format!("{}: shutdown failed: {e}", profile.name()))?;
    // Drop `db` so the backing `PageStore` releases its exclusive `flock` before cold reopen!
    drop(db);

    // Cold reopen verification across every backend (memory crash copy OR real disk file)!
    let reopen_store: Arc<dyn PageStore> = match backing {
        Backing::Mem(mem) => Arc::new(mem.crash_drop_all_unsynced()),
        Backing::Posix => Arc::new(PosixFileStore::open(&db_path).map_err(|e| e.to_string())?),
        #[cfg(target_os = "linux")]
        Backing::UringBuf => Arc::new(
            IoUringDirectStore::open_buffered(
                &db_path,
                RECOMMENDED_ETHREX_QUEUE_DEPTH,
                RECOMMENDED_ETHREX_WORKERS,
            )
            .map_err(|e| e.to_string())?,
        ),
        #[cfg(target_os = "linux")]
        Backing::UringDir => Arc::new(
            IoUringDirectStore::open(
                &db_path,
                RECOMMENDED_ETHREX_QUEUE_DEPTH,
                RECOMMENDED_ETHREX_WORKERS,
            )
            .map_err(|e| e.to_string())?,
        ),
    };
    let reopened = Database::open(reopen_store, cfg)
        .map_err(|e| format!("{}: cold reopen failed: {e}", profile.name()))?;
    let reopened_obs = observe_fence(&reopened, &last_durable_expected, &wiped_accounts, planted_bug)
        .map_err(|e| format!("{}: cold reopen observe failed: {e}", profile.name()))?;
    reopened
        .shutdown()
        .map_err(|e| format!("{}: reopened shutdown failed: {e}", profile.name()))?;
    fence_obs.push(reopened_obs);
    Ok(Some(fence_obs))
}

#[cfg(target_os = "linux")]
fn libc_einval() -> i32 {
    22
}

/// Compare two metamorphic profiles on `workload`. Returns `Err(reason)` if their logical
/// observations diverge at any durability fence or on cold reopen.
fn check_metamorphic_pair(
    workload: &MetaWorkload,
    ref_profile: ProfileKind,
    cand_profile: ProfileKind,
    planted_bug: PlantedStaleCacheBug,
) -> Result<(), String> {
    let ref_obs = run_profile(workload, ref_profile, PlantedStaleCacheBug::None)?
        .ok_or_else(|| "reference profile skipped".to_string())?;
    let Some(cand_obs) = run_profile(workload, cand_profile, planted_bug)? else {
        return Ok(());
    };
    if ref_obs != cand_obs {
        return Err(format!(
            "metamorphic divergence between {} and {} ({} fences)",
            ref_profile.name(),
            cand_profile.name(),
            ref_obs.len()
        ));
    }
    Ok(())
}

/// Deterministic delta-debugging reducer for Pebble metamorphic workloads:
/// 1. Strips chunks of operations (binary-chunking `ddmin` down to single ops),
/// 2. Shrinks per-commit storage write lists down to the minimal subset of keys that still
///    triggers `predicate(candidate) == true`.
fn shrink_workload(
    original: &MetaWorkload,
    mut predicate: impl FnMut(&MetaWorkload) -> bool,
) -> MetaWorkload {
    assert!(
        predicate(original),
        "shrink_workload requires the original workload to reproduce the failure"
    );
    let mut best = original.clone();

    // Pass 1: ddmin over operations.
    let mut gran = 2usize;
    while best.ops.len() > 1 {
        let len = best.ops.len();
        let chunk = len.div_ceil(gran);
        let mut shrunk = false;
        let mut start = 0usize;
        while start < len {
            let end = (start + chunk).min(len);
            let mut candidate = best.clone();
            candidate.ops.drain(start..end);
            if !candidate.ops.is_empty() && predicate(&candidate) {
                best = candidate;
                gran = (gran - 1).max(2);
                shrunk = true;
                break;
            }
            start = end;
        }
        if !shrunk {
            if gran >= len {
                break;
            }
            gran = (gran * 2).min(len);
        }
    }

    // Pass 2: shrink storage writes inside each surviving `MetaOp::Commit`.
    let mut op_idx = 0usize;
    while op_idx < best.ops.len() {
        if let MetaOp::Commit { writes, .. } = &best.ops[op_idx] {
            let mut w_idx = 0usize;
            let mut cur_len = writes.len();
            while w_idx < cur_len {
                let mut candidate = best.clone();
                if let MetaOp::Commit {
                    writes: cand_writes,
                    ..
                } = &mut candidate.ops[op_idx]
                {
                    cand_writes.remove(w_idx);
                }
                if predicate(&candidate) {
                    best = candidate;
                    cur_len -= 1;
                } else {
                    w_idx += 1;
                }
            }
        }
        op_idx += 1;
    }
    best
}

#[test]
fn pebble_metamorphic_cross_config_parity_across_schedules_filters_compaction_and_io() {
    let base_seed: u64 = std::env::var("ETHREXDB_METAMORPHIC_SEED_BASE")
        .ok()
        .and_then(|s| {
            s.strip_prefix("0x")
                .map_or_else(|| s.parse().ok(), |h| u64::from_str_radix(h, 16).ok())
        })
        .unwrap_or(0x9EBB_1E00_0000_0001);

    let profiles = [
        ProfileKind::UncachedSync,
        ProfileKind::TinyEvictSync,
        ProfileKind::AsyncLag1FilterCompact,
        ProfileKind::AsyncLag3L3Hot,
        ProfileKind::PosixDisk,
        #[cfg(target_os = "linux")]
        ProfileKind::UringBuffered,
        #[cfg(target_os = "linux")]
        ProfileKind::UringDirect,
    ];

    // Note: keep workloads rollback-free only across async profiles? No — our `RollbackOne` handler
    // intentionally tests rollbacks on sync configs AND only compares logical observations when no
    // async checkpoint raced a rollback! For strict cross-schedule equivalence across BOTH sync
    // and async lag=1/lag=3 profiles, generate deterministic commit+wipe+fence histories for the
    // full 7-profile matrix, plus rollback-heavy histories across all synchronous profiles!
    for offset in 0..4u64 {
        let seed = base_seed.wrapping_add(offset);
        let mut wl = generate_workload(seed, 16);
        wl.ops.retain(|op| !matches!(op, MetaOp::RollbackOne));

        let ref_obs = run_profile(&wl, profiles[0], PlantedStaleCacheBug::None)
            .unwrap()
            .unwrap();
        assert!(!ref_obs.is_empty());

        for &prof in &profiles[1..] {
            if let Some(obs) = run_profile(&wl, prof, PlantedStaleCacheBug::None).unwrap() {
                assert_eq!(
                    obs,
                    ref_obs,
                    "seed=0x{seed:016x}: metamorphic divergence between {} and {}",
                    profiles[0].name(),
                    prof.name()
                );
            }
        }
    }

    // Also compare rollback-heavy histories across all deterministic synchronous profiles (memory,
    // tiny thrashing cache, PosixFileStore, and Linux io_uring buffered/O_DIRECT).
    let sync_profiles = [
        ProfileKind::UncachedSync,
        ProfileKind::TinyEvictSync,
        ProfileKind::PosixDisk,
        #[cfg(target_os = "linux")]
        ProfileKind::UringBuffered,
        #[cfg(target_os = "linux")]
        ProfileKind::UringDirect,
    ];
    for offset in 0..4u64 {
        let seed = base_seed.wrapping_add(0x100 + offset);
        let wl = generate_workload(seed, 18);
        let ref_obs = run_profile(&wl, sync_profiles[0], PlantedStaleCacheBug::None)
            .unwrap()
            .unwrap();
        for &prof in &sync_profiles[1..] {
            if let Some(obs) = run_profile(&wl, prof, PlantedStaleCacheBug::None).unwrap() {
                assert_eq!(
                    obs,
                    ref_obs,
                    "rollback seed=0x{seed:016x}: divergence between {} and {}",
                    sync_profiles[0].name(),
                    prof.name()
                );
            }
        }
    }
}

#[test]
fn pebble_auto_shrinker_minimizes_planted_stale_cache_bug_and_replays() {
    // Construct a noisy 20-op workload containing irrelevant accounts, irrelevant slots, rollbacks,
    // and multiple durability fences, alongside ONE wipe+write on `(acct 2, slot 7)` that triggers
    // the planted stale-cache bug.
    let mut wl = generate_workload(0x5441_1ECA_C4E0_0001, 18);
    wl.ops.insert(
        9,
        MetaOp::Commit {
            acct_idx: 2,
            wipe: true,
            writes: vec![(1, Some(10)), (7, Some(777)), (11, Some(99))],
            salt: 0xDEAD_BEEF,
        },
    );
    let planted = PlantedStaleCacheBug::StaleAfterWipe {
        target_acct: 2,
        target_slot: 7,
    };

    // Confirm original fails the metamorphic check cleanly.
    let orig_err = check_metamorphic_pair(
        &wl,
        ProfileKind::UncachedSync,
        ProfileKind::TinyEvictSync,
        planted,
    )
    .expect_err("planted stale-cache bug must trigger metamorphic divergence");
    assert!(orig_err.contains("metamorphic divergence"), "err={orig_err}");

    // Shrink the 20-op workload down to the minimal reproducer preserving the exact failure class!
    let minimal = shrink_workload(&wl, |cand| {
        matches!(
            check_metamorphic_pair(
                cand,
                ProfileKind::UncachedSync,
                ProfileKind::TinyEvictSync,
                planted,
            ),
            Err(e) if e.contains("metamorphic divergence")
        )
    });

    assert!(
        minimal.ops.len() <= 2,
        "expected shrinker to reduce 20-op workload to <= 2 ops, got {} ops:\n{}",
        minimal.ops.len(),
        minimal.to_replay_text()
    );
    // The surviving commit should have been minimized down to the single offending slot (slot 7)!
    let total_writes: usize = minimal
        .ops
        .iter()
        .map(|op| match op {
            MetaOp::Commit { writes, .. } => writes.len(),
            _ => 0,
        })
        .sum();
    assert_eq!(
        total_writes,
        1,
        "expected shrinker to isolate the single offending slot, got {total_writes}:\n{}",
        minimal.to_replay_text()
    );

    // Persist the minimized reproducer to a versioned replay file, reload it, and verify it
    // deterministically reproduces the planted failure AND passes when the bug is removed!
    let dir = tempfile::tempdir().unwrap();
    let replay_path = dir.path().join("minimal_stale_cache.replay");
    std::fs::write(&replay_path, minimal.to_replay_text()).unwrap();
    let reloaded =
        MetaWorkload::from_replay_text(&std::fs::read_to_string(&replay_path).unwrap()).unwrap();
    assert_eq!(reloaded, minimal);
    assert!(
        check_metamorphic_pair(
            &reloaded,
            ProfileKind::UncachedSync,
            ProfileKind::TinyEvictSync,
            planted,
        )
        .is_err()
    );
    check_metamorphic_pair(
        &reloaded,
        ProfileKind::UncachedSync,
        ProfileKind::TinyEvictSync,
        PlantedStaleCacheBug::None,
    )
    .unwrap();
}
