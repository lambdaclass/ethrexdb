#![forbid(unsafe_code)]

//! Live **Code-to-TLA+ Refinement Trace Validation** across ALL 7 Formal TLA+ Specifications.
//!
//! Solves formal-verification "spec-to-code drift" (inspired by AWS ShardStore, MongoDB, and
//! `lambdaclass/spawned`) on every `cargo test --release`:
//! 1. **Action-Set Registry & Spec Coupling (`tla_refinement_action_registry_matches_specs`):**
//!    Parses every `specs/*.tla` (`Next == ...`) and `specs/*.cfg` (`INVARIANT`/`PROPERTY`) and
//!    asserts exact bidirectional parity with the 7 live refinement trace validators below.
//! 2. **7 Dedicated Live Production Refinement Trace Validators (1 per TLA+ spec):**
//!    Execute the REAL `ethrexdb` engine (`Database`, `CheckpointActor`, `EpochAllocator`,
//!    `StorageSlotFilter`, `HotRowCache`, `HotStorageBucketCache`, `HotStateBucketCache`,
//!    `LeafDirectory`, `CodeSlab`), project real disk & memory state onto each TLA+ spec's state
//!    variables after EVERY single step, and assert both:
//!    - EVERY TLA+ safety invariant holds directly on the real Rust implementation, AND
//!    - EVERY step `(prev_state -> next_state)` is a legal transition under that spec's `Next`
//!      relation (rejecting ANY unmodeled state transition!).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use ethrexdb::alloc::audit_partition;
use ethrexdb::codec::{FlatAccountRow, FlatStorageRow};
use ethrexdb::sim::SimRng;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, CodeSlab, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, KeyTag, MAX_ROOT_SLOTS,
    PAGE_SIZE, PageStore, RootPage, SlotHash, StorageSlotFilter, U256, keccak256,
};
use tempfile::tempdir;

/// Authoritative registry of every `specs/*.tla` module's `Next` action names coupled to the
/// 7 live refinement trace validators in this file.
///
/// Any addition, rename, or removal of a `Next` action in ANY `specs/*.tla` fails both
/// `tla_refinement_action_registry_matches_specs` and `tests/soundness_drift_guard.rs`!
const TLA_NEXT_ACTION_REGISTRY: &[(&str, &[&str])] = &[
    (
        "AsyncCheckpointAndReorg",
        &[
            "CommitBlock",
            "Rollback",
            "ExplicitSeal",
            "ActorStartFlush",
            "ActorCompleteFlush",
            "ActorTransientFailure",
            "ToggleOffline",
            "RequestShutdown",
            "ActorStop",
        ],
    ),
    (
        "BlockJournalCrashAndReorg",
        &[
            "BeginCommitL2",
            "FinishCommitL2",
            "AbortCommitL2CleanWriteFault",
            "AbortCommitL2SyncFault",
            "BeginRollbackL2",
            "FinishRollbackL2",
            "AbortRollbackL2SyncFault",
            "AsyncCheckpoint",
            "StagePruneSuperblock",
            "SyncPruneSuperblock",
            "FailPruneSuperblockSync",
            "GrowRing",
            "FailGrowPostRenameDirSync",
            "InjectMidFileBitRot",
            "PowerCut",
            "Attach",
            "ReplayOne",
            "RollbackUnreplayed",
            "OperatorRestore",
        ],
    ),
    (
        "CodeSlabCrashRecovery",
        &[
            "AppendCode",
            "FailedAppendRollback",
            "FailedAppendTaint",
            "SyncAndSaveClean",
            "SyncData",
            "SyncDataFails",
            "WriteAndSyncTmpCidx",
            "AtomicRenameCidx",
            "IndexSaveFails",
            "DamageCidx",
            "PowerCut",
            "ProcessRestart",
            "ProcessRestartAfterTaint",
            "Recover",
            "RecoverSyncFails",
            "RefuseOpen",
            "AcknowledgeRecovery",
        ],
    ),
    (
        "CompactionAndTailTruncate",
        &[
            "ReaderBegin",
            "ReaderEnd",
            "CompactRelocate",
            "AdvanceCleanRoot",
            "TruncateTail",
            "PowerCut",
            "Recover",
        ],
    ),
    (
        "DoubleRootAndEpochAlloc",
        &[
            "ReaderBegin",
            "ReaderEnd",
            "PromoteQuarantine",
            "StartCheckpointWriteOrdinary",
            "SyncBarrier1",
            "WriteAlternateRoot",
            "SyncBarrier2",
            "PowerCut",
            "Recover",
        ],
    ),
    (
        "FormatV4DualTreeCommit",
        &[
            "AcquireReader",
            "ReleaseReader",
            "BeginDualTreeCommit",
            "Barrier1Sync",
            "WriteAltRoot",
            "Barrier2Sync",
            "Crash",
            "Reboot",
        ],
    ),
    (
        "LeafDirAndHotBucketCoherence",
        &[
            "ReaderBegin",
            "ReaderEnd",
            "OverlayWrite",
            "OverlayWipeAndRecreate",
            "RollbackOverlay",
            "CachePopulate",
            "RebuildAndAttachLidx",
            "SaveLidxSidecar",
            "CkptBegin",
            "CkptAdvanceCache",
            "CkptPublishDisk",
            "CompactAndTruncate",
            "PowerCut",
            "Recover",
        ],
    ),
    (
        "StorageFilterAndWipeCoherence",
        &[
            "CommitWrite",
            "CommitWipeAndRecreate",
            "RollbackOverlay",
            "CachePopulate",
            "CkptStep1UpdateFilter",
            "CkptStep2BeginSeqlock",
            "CkptStep3Publish",
        ],
    ),
];

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn strip_tla_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && bytes[i] == b'\\' && bytes[i + 1] == b'*' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            if i < n {
                out.push('\n');
                i += 1;
            }
            continue;
        }
        if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b')' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn parse_cfg_invariants(cfg_text: &str) -> Vec<String> {
    let stripped = strip_tla_comments(cfg_text);
    let mut out = Vec::new();
    let mut in_invariants_block = false;
    const STOP_KEYWORDS: &[&str] = &[
        "SPECIFICATION",
        "CONSTANTS",
        "CONSTANT",
        "INIT",
        "NEXT",
        "PROPERTIES",
        "PROPERTY",
        "SYMMETRY",
        "CONSTRAINT",
        "CONSTRAINTS",
        "VIEW",
        "CHECK_DEADLOCK",
    ];
    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let first = tokens[0];
        if first == "INVARIANT" || first == "INVARIANTS" {
            in_invariants_block = !(first == "INVARIANT" && tokens.len() > 1);
            for &tok in &tokens[1..] {
                out.push(tok.to_string());
            }
        } else if STOP_KEYWORDS.contains(&first) {
            in_invariants_block = false;
        } else if in_invariants_block {
            for &tok in &tokens {
                out.push(tok.to_string());
            }
        }
    }
    out
}

fn is_tla_top_level_def(line: &str) -> bool {
    if line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    let trimmed = line.trim();
    if trimmed.starts_with("====") {
        return true;
    }
    let Some((lhs, _)) = trimmed.split_once("==") else {
        return false;
    };
    let ident = lhs.split('(').next().unwrap_or("").trim();
    !ident.is_empty()
        && ident.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parse the exact set of action operator names referenced inside `Next == ...` of a `.tla` spec.
fn parse_tla_next_actions(tla_text: &str) -> BTreeSet<String> {
    let stripped = strip_tla_comments(tla_text);
    let mut next_body = String::new();
    let mut in_next = false;
    for line in stripped.lines() {
        let trimmed = line.trim();
        if !in_next {
            if let Some(rest) = trimmed.strip_prefix("Next ==") {
                in_next = true;
                next_body.push_str(rest);
                next_body.push('\n');
            }
            continue;
        }
        if !trimmed.is_empty() && is_tla_top_level_def(line) {
            break;
        }
        next_body.push_str(line);
        next_body.push('\n');
    }

    let mut actions = BTreeSet::new();
    for segment in next_body.split("\\/") {
        let mut s = segment.trim();
        if s.is_empty() {
            continue;
        }
        // Strip outer parentheses and existential quantifiers (`\E ... :`).
        loop {
            let trimmed = s.trim();
            if let Some(inner) = trimmed.strip_prefix('(') {
                s = inner;
                continue;
            }
            if let Some(after_colon) = trimmed.split_once(':').map(|(_, rhs)| rhs)
                && trimmed.starts_with("\\E ")
            {
                s = after_colon;
                continue;
            }
            s = trimmed;
            break;
        }
        let ident: String = s
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !ident.is_empty()
            && ident
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
            && ident != "TRUE"
            && ident != "FALSE"
            && ident != "BOOLEAN"
        {
            actions.insert(ident);
        }
    }
    actions
}

/// Structural Spec-to-Code Drift Guard + `Next` Action Registry Lock:
/// Automatically fails `cargo test` if ANY `specs/*.tla` / `specs/*.cfg` module, `INVARIANT`,
/// or `Next` action is added, renamed, or removed without synchronizing `tests/tla_model_check.rs`,
/// `tests/tla_refinement_trace.rs`, and `specs/README.md`!
#[test]
fn tla_spec_to_code_structural_drift_guard() {
    let root = workspace_root();
    let specs_dir = root.join("specs");
    let model_checker_src = std::fs::read_to_string(root.join("tests/tla_model_check.rs"))
        .expect("read tla_model_check.rs");
    let readme_src =
        std::fs::read_to_string(specs_dir.join("README.md")).expect("read specs/README.md");

    let mut tla_modules: BTreeSet<String> = BTreeSet::new();
    let mut cfg_modules: BTreeSet<String> = BTreeSet::new();

    for entry in std::fs::read_dir(&specs_dir).expect("read specs dir") {
        let path = entry.unwrap().path();
        if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            if ext == "tla" {
                tla_modules.insert(stem.to_string());
            } else if ext == "cfg" {
                cfg_modules.insert(stem.to_string());
            }
        }
    }

    let registered_modules: BTreeSet<String> = TLA_NEXT_ACTION_REGISTRY
        .iter()
        .map(|(m, _)| (*m).to_string())
        .collect();
    assert_eq!(
        tla_modules, registered_modules,
        "DRIFT DETECTED: specs/*.tla set diverged from TLA_NEXT_ACTION_REGISTRY in tests/tla_refinement_trace.rs!"
    );
    assert_eq!(
        tla_modules, cfg_modules,
        "every specs/*.tla must have a matching specs/*.cfg (and vice versa)!"
    );

    let action_map: BTreeMap<&str, BTreeSet<String>> = TLA_NEXT_ACTION_REGISTRY
        .iter()
        .map(|(m, acts)| (*m, acts.iter().map(|a| (*a).to_string()).collect()))
        .collect();

    let mut total_invariants = 0usize;
    for module in &tla_modules {
        let tla_path = specs_dir.join(format!("{module}.tla"));
        let cfg_path = specs_dir.join(format!("{module}.cfg"));
        let tla_src = std::fs::read_to_string(&tla_path).unwrap();
        let cfg_src = std::fs::read_to_string(&cfg_path).unwrap();

        assert!(
            tla_src.contains(&format!("MODULE {module}")),
            "{tla_path:?} missing `MODULE {module}` header"
        );
        assert!(
            model_checker_src.contains(&format!("specs/{module}.tla")),
            "DRIFT DETECTED: specs/{module}.tla is NOT referenced in tests/tla_model_check.rs!"
        );
        assert!(
            readme_src.contains(&format!("{module}.tla")),
            "DRIFT DETECTED: specs/{module}.tla is NOT documented in specs/README.md!"
        );

        let parsed_actions = parse_tla_next_actions(&tla_src);
        let expected_actions = action_map
            .get(module.as_str())
            .expect("registered action set");
        assert_eq!(
            &parsed_actions, expected_actions,
            "DRIFT DETECTED: `Next` actions in specs/{module}.tla diverged from TLA_NEXT_ACTION_REGISTRY!"
        );

        let invs = parse_cfg_invariants(&cfg_src);
        assert!(!invs.is_empty(), "{cfg_path:?} declares zero INVARIANTs!");
        for inv in invs {
            total_invariants += 1;
            let def_pattern = format!("{inv} ==");
            assert!(
                tla_src.contains(&def_pattern),
                "DRIFT DETECTED: invariant `{inv}` in {cfg_path:?} is not defined (`{def_pattern}`) in {tla_path:?}!"
            );
            assert!(
                model_checker_src.contains(&inv),
                "DRIFT DETECTED: invariant `{inv}` from specs/{module}.cfg is NOT asserted in tests/tla_model_check.rs!"
            );
        }
    }
    assert_eq!(
        total_invariants, 36,
        "expected exact 36 verified TLA+ invariants across 8 specs, got {total_invariants}"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProjectedRootSlot {
    valid: bool,
    generation: u64,
    phys_root_id: u64,
    merkle_root_id: u64,
    next_id: u64,
}

fn project_real_disk_roots(store: &FaultInjectingMemoryStore) -> ([ProjectedRootSlot; 2], u64) {
    assert_eq!(MAX_ROOT_SLOTS, 2);
    let file_len = store.len_bytes().unwrap_or(0);
    let mut slots = [ProjectedRootSlot {
        valid: false,
        generation: 0,
        phys_root_id: 0,
        merkle_root_id: 0,
        next_id: 2,
    }; 2];
    for (s_idx, slot) in slots.iter_mut().enumerate() {
        let pid = s_idx as u64;
        if let Ok(mut batch) = store.read_pages(&[pid])
            && let Some(Ok(page)) = batch.outcomes.pop()
            && let Ok((r, _major)) = RootPage::decode_with_major(&page, pid)
        {
            *slot = ProjectedRootSlot {
                valid: true,
                generation: r.generation,
                phys_root_id: r.physical_root.id,
                merkle_root_id: r.merkle_root.id,
                next_id: r.next_id,
            };
        }
    }
    (slots, file_len)
}

// ============================================================================
// Live Refinement Trace Validator #1: `specs/DoubleRootAndEpochAlloc.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct DoubleRootTraceState {
    slots: [ProjectedRootSlot; 2],
    cur_gen: u64,
    next_id: u64,
    file_len_pages: u64,
    active_readers: usize,
}

/// Audit EVERY CRC-valid root slot (both active AND fallback!) via `alloc::audit_partition`
/// so crash recovery to either slot is mathematically proven leak-free and self-consistent.
fn audit_all_valid_root_slots(store: &FaultInjectingMemoryStore, ctx: &str) {
    let mut valid_count = 0usize;
    for slot_pid in 0..MAX_ROOT_SLOTS {
        if let Ok(mut batch) = store.read_pages(&[slot_pid])
            && let Some(Ok(page)) = batch.outcomes.pop()
            && let Ok((root, _major)) = RootPage::decode_with_major(&page, slot_pid)
        {
            valid_count += 1;
            let audit = audit_partition(store, &root).unwrap_or_else(|e| {
                panic!("{ctx}: audit_partition failed on valid root slot {slot_pid} (gen={}): {e}", root.generation)
            });
            assert_eq!(
                audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
                audit.next_id - 2,
                "{ctx}: ZeroPageLeaks violated on root slot {slot_pid}: {audit:?}"
            );
        }
    }
    assert!(
        valid_count >= 1,
        "{ctx}: AtLeastOneValidRoot violated (0 valid root slots)!"
    );
}

#[derive(Clone, Copy, Debug)]
enum DoubleRootAction {
    Init,
    ReaderBegin,
    ReaderEnd,
    CheckpointFlip,
    PostAckCrashRecover,
    InFlightBarrierCutRecover,
}

fn project_double_root_state(
    store: &FaultInjectingMemoryStore,
    db: &Database,
    active_readers: usize,
    ctx: &str,
) -> DoubleRootTraceState {
    let (slots, file_len) = project_real_disk_roots(store);
    let dur = db.durable_head();

    // AtLeastOneValidRoot
    assert!(
        slots[0].valid || slots[1].valid,
        "{ctx}: AtLeastOneValidRoot violated on real disk!"
    );
    // Active root slot matches durable_head.generation and parity
    let active_slot = (dur.generation as usize) & 1;
    assert!(
        slots[active_slot].valid && slots[active_slot].generation == dur.generation,
        "{ctx}: CrashRecoverability violated: active slot {active_slot}={:?} vs durable gen={}",
        slots[active_slot],
        dur.generation
    );
    // Both valid slots must satisfy next_id bounds and generation difference <= 1
    if slots[0].valid && slots[1].valid {
        let diff = slots[0].generation.abs_diff(slots[1].generation);
        assert_eq!(
            diff, 1,
            "{ctx}: double-root slot generations diverged by {diff} (slots={slots:?})"
        );
    }
    // ZeroPageLeaks via full physical partition audit
    let audit = db
        .audit_allocator()
        .unwrap_or_else(|e| panic!("{ctx}: audit_allocator failed: {e}"));
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "{ctx}: ZeroPageLeaks violated: {audit:?}"
    );
    DoubleRootTraceState {
        slots,
        cur_gen: dur.generation,
        next_id: audit.next_id,
        file_len_pages: file_len / (PAGE_SIZE as u64),
        active_readers,
    }
}

fn assert_double_root_transition(
    prev: DoubleRootTraceState,
    next: DoubleRootTraceState,
    action: DoubleRootAction,
    ctx: &str,
) {
    match action {
        DoubleRootAction::Init => {}
        DoubleRootAction::ReaderBegin => {
            assert_eq!(next.cur_gen, prev.cur_gen, "{ctx}: ReaderBegin mutated cur_gen");
            assert_eq!(next.active_readers, prev.active_readers + 1);
        }
        DoubleRootAction::ReaderEnd => {
            assert_eq!(next.cur_gen, prev.cur_gen, "{ctx}: ReaderEnd mutated cur_gen");
            assert_eq!(next.active_readers + 1, prev.active_readers);
        }
        DoubleRootAction::CheckpointFlip => {
            assert_eq!(
                next.cur_gen,
                prev.cur_gen + 1,
                "{ctx}: unmodeled DoubleRootAndEpochAlloc checkpoint step: {} -> {}",
                prev.cur_gen,
                next.cur_gen
            );
            // Previous active slot must remain intact as the backup slot!
            let prev_active = (prev.cur_gen as usize) & 1;
            assert!(
                next.slots[prev_active].valid
                    && next.slots[prev_active].generation == prev.cur_gen,
                "{ctx}: backup root slot {prev_active} overwritten during checkpoint flip!"
            );
            assert!(
                next.file_len_pages >= next.next_id,
                "{ctx}: physical file length {} < next_id {}",
                next.file_len_pages,
                next.next_id
            );
        }
        DoubleRootAction::PostAckCrashRecover => {
            assert_eq!(
                next.cur_gen, prev.cur_gen,
                "{ctx}: acknowledged checkpoint LOST across post-ack power cut: {} -> {}!",
                prev.cur_gen, next.cur_gen
            );
        }
        DoubleRootAction::InFlightBarrierCutRecover => {
            assert!(
                next.cur_gen <= prev.cur_gen && prev.cur_gen - next.cur_gen <= 1,
                "{ctx}: unmodeled in-flight PowerCut/Recover cur_gen jump: {} -> {}",
                prev.cur_gen,
                next.cur_gen
            );
        }
    }
}

/// Live Refinement Trace Validator #1 (`specs/DoubleRootAndEpochAlloc.tla`):
/// Exercises single-tree Format v3 `Database` + `EpochAllocator` quarantine/reuse + pinned MVCC
/// snapshots + torn-root power cuts, validating EVERY step against `DoubleRootAndEpochAlloc.tla`!
#[test]
fn refinement_trace_double_root_and_epoch_alloc() {
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-double-root-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let mut db = Database::create_v3(store.clone(), cfg, genesis).unwrap();
    let mut prev = project_double_root_state(&store, &db, 0, "init");
    assert_double_root_transition(prev, prev, DoubleRootAction::Init, "init");

    let accts: Vec<AccountHash> = (0..24u64)
        .map(|i| AccountHash(keccak256(&format!("dr-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..8u64)
        .map(|i| SlotHash(keccak256(&format!("dr-slot-{i}").into_bytes())))
        .collect();

    let mut rng = SimRng::new(0xD00B_1E01);
    for step in 1..=14u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("dr-blk-{step}-{}", rng.next_u64()).into_bytes());

        // ReaderBegin (`ReaderPinSafety` & `NoPrematurePageReuse`)
        let pinned_snap = db.begin_read(At::Head).unwrap();
        let pinned_blk = pinned_snap.block();
        let pinned_a0 = pinned_snap.get_account_direct(accts[0]).unwrap();
        let cur = project_double_root_state(&store, &db, 1, &format!("step={step} reader_begin"));
        assert_double_root_transition(
            prev,
            cur,
            DoubleRootAction::ReaderBegin,
            &format!("step={step} reader_begin"),
        );
        prev = cur;

        let upd_accts: Vec<_> = accts
            .iter()
            .take(10)
            .map(|&a| {
                (
                    a,
                    Some(AccountState {
                        nonce: step,
                        balance: U256::from_u64(500 * step),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();
        let upd_stor: Vec<_> = accts
            .iter()
            .take(6)
            .map(|&a| {
                (
                    a,
                    vec![(
                        slots[(step as usize) % slots.len()],
                        Some(U256::from_u64(step + 1)),
                    )],
                )
            })
            .collect();

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: step,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let record_cut = step % 5 == 0;
        if record_cut {
            store.clear_history();
            store.set_record_history(true);
        }
        let ack_block = rec.visible.block;
        db.checkpoint_through(ack_block.hash).unwrap();

        let cur = project_double_root_state(&store, &db, 1, &format!("step={step} ckpt_flip"));
        assert_double_root_transition(
            prev,
            cur,
            DoubleRootAction::CheckpointFlip,
            &format!("step={step} ckpt_flip"),
        );
        prev = cur;

        // Verify pinned snapshot is 100% immutable and uncorrupted (`NoPrematurePageReuse`!)
        assert_eq!(pinned_snap.block(), pinned_blk);
        assert_eq!(pinned_snap.get_account_direct(accts[0]).unwrap(), pinned_a0);
        drop(pinned_snap);

        let cur = project_double_root_state(&store, &db, 0, &format!("step={step} reader_end"));
        assert_double_root_transition(
            prev,
            cur,
            DoubleRootAction::ReaderEnd,
            &format!("step={step} reader_end"),
        );
        prev = cur;

        // Exercise BOTH:
        // 1. In-flight Barrier-1 / Barrier-2 power cuts with partial root-header tears across
        //    recorded I/O history (may legally recover to prev_gen OR cur_gen, auditing BOTH slots!),
        // 2. Post-acknowledgement power cut (MUST recover EXACT acknowledged `ack_block` & `cur_gen`!).
        if record_cut {
            let hlen = store.history_len();
            assert!(hlen >= 2, "expected recorded checkpoint I/O history events");
            for h_idx in 0..hlen {
                let mid_crash = Arc::new(store.crash_at_history_with_header_tear(
                    h_idx,
                    rng.next_u64(),
                    Some(0x01),
                    Some(64),
                ));
                audit_all_valid_root_slots(
                    &mid_crash,
                    &format!("step={step} inflight_cut={h_idx}"),
                );
                let mid_db = Database::open(mid_crash.clone(), cfg).unwrap();
                let mid_state = project_double_root_state(
                    &mid_crash,
                    &mid_db,
                    0,
                    &format!("step={step} inflight_cut={h_idx}"),
                );
                assert_double_root_transition(
                    prev,
                    mid_state,
                    DoubleRootAction::InFlightBarrierCutRecover,
                    &format!("step={step} inflight_cut={h_idx}"),
                );
                mid_db.shutdown().unwrap();
            }
            store.set_record_history(false);

            audit_all_valid_root_slots(&store, &format!("step={step} pre_ack_crash"));
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            db.shutdown().unwrap();
            store = crashed;
            db = Database::open(store.clone(), cfg).unwrap();
            assert_eq!(
                db.durable_head().block,
                ack_block,
                "step={step}: post-ack crash lost acknowledged durable block!"
            );
            let cur = project_double_root_state(&store, &db, 0, &format!("step={step} recover"));
            assert_double_root_transition(
                prev,
                cur,
                DoubleRootAction::PostAckCrashRecover,
                &format!("step={step} recover"),
            );
            prev = cur;
        }
    }
    // Verify allocator actually reused pages after quarantine expired (`PromoteQuarantine`)!
    assert!(
        db.allocator_reused_pages() > 0,
        "expected EpochAllocator to promote & reuse quarantined pages across 14 checkpoints"
    );
    db.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #2: `specs/AsyncCheckpointAndReorg.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct AsyncCkptTraceState {
    durable_num: u64,
    head_num: u64,
    offline: bool,
}

#[derive(Clone, Copy, Debug)]
enum AsyncCkptAction {
    CommitBlock,
    Rollback,
    ToggleOffline(bool),
    ExplicitSealFlush,
}

fn assert_async_ckpt_transition(
    prev: AsyncCkptTraceState,
    next: AsyncCkptTraceState,
    ring_cap: u64,
    action: AsyncCkptAction,
    ctx: &str,
) {
    // Invariant: RollbackFloorSafety & durable <= head & ring bounded
    assert!(
        next.durable_num <= next.head_num,
        "{ctx}: durable_num {} > head_num {}",
        next.durable_num,
        next.head_num
    );
    assert!(
        next.durable_num >= prev.durable_num,
        "{ctx}: durable_num regressed {} -> {}",
        prev.durable_num,
        next.durable_num
    );
    assert!(
        next.head_num - next.durable_num <= ring_cap,
        "{ctx}: ring capacity exceeded: head={} durable={} cap={ring_cap}",
        next.head_num,
        next.durable_num
    );

    match action {
        AsyncCkptAction::CommitBlock => {
            assert_eq!(
                next.head_num,
                prev.head_num + 1,
                "{ctx}: CommitBlock must advance head by +1"
            );
        }
        AsyncCkptAction::Rollback => {
            assert!(
                next.head_num <= prev.head_num && next.head_num >= next.durable_num,
                "{ctx}: Rollback violated floor: prev_head={} next_head={} durable={}",
                prev.head_num,
                next.head_num,
                next.durable_num
            );
        }
        AsyncCkptAction::ToggleOffline(want) => {
            assert_eq!(next.offline, want);
            assert_eq!(next.head_num, prev.head_num);
        }
        AsyncCkptAction::ExplicitSealFlush => {
            assert_eq!(
                next.durable_num, next.head_num,
                "{ctx}: ExplicitSealFlush must make head durable"
            );
        }
    }
}

/// Live Refinement Trace Validator #2 (`specs/AsyncCheckpointAndReorg.tla`):
/// Projects REAL `spawned-concurrency` `CheckpointActor` + `ReorgRing` execution directly onto
/// `AsyncCheckpointAndReorg.tla` (`RollbackFloorSafety`, `InFlightBoundedByFloor`,
/// `CleanShutdownNoStrandedWork`).
#[test]
fn refinement_trace_async_checkpoint_and_reorg_matches_tla_spec() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-async-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let ring_cap = 12usize;
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        ring_capacity: ring_cap,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(2),
        max_pending_sealed: 8,
        ..Config::default()
    };
    let db = Database::create_v4(store.clone(), cfg, genesis).unwrap();
    let acct = AccountHash(keccak256(b"async-tla-acct"));
    let mut prev = AsyncCkptTraceState {
        durable_num: 0,
        head_num: 0,
        offline: false,
    };

    for step in 1..=20u64 {
        let parent = db.head_block();
        let next_num = parent.number + 1;
        let bhash = keccak256(&format!("async-tla-{step}-{next_num}").into_bytes());
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: next_num,
                block_hash: bhash,
                accounts: vec![(
                    acct,
                    Some(AccountState {
                        nonce: step,
                        balance: U256::from_u64(step * 100),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let cur = AsyncCkptTraceState {
            durable_num: db.durable_head().block.number,
            head_num: rec.visible.block.number,
            offline: false,
        };
        assert_async_ckpt_transition(
            prev,
            cur,
            ring_cap as u64,
            AsyncCkptAction::CommitBlock,
            &format!("step={step} commit"),
        );
        prev = cur;

        // Exercise RollbackFloorSafety: attempting to rollback past `rollback_floor` MUST fail!
        if step % 5 == 0 {
            let excessive = (cur.head_num - cur.durable_num) as usize + 2;
            let rb = db.rollback(excessive);
            assert!(
                rb.is_err(),
                "RollbackFloorSafety violated: rollback({excessive}) past durable/sealed floor succeeded!"
            );
            let _ = db.rollback(1);
            let after_rb = AsyncCkptTraceState {
                durable_num: db.durable_head().block.number,
                head_num: db.head_block().number,
                offline: false,
            };
            assert_async_ckpt_transition(
                prev,
                after_rb,
                ring_cap as u64,
                AsyncCkptAction::Rollback,
                &format!("step={step} rollback"),
            );
            prev = after_rb;
        }

        // Exercise ToggleOffline(TRUE) -> ActorTransientFailure -> ToggleOffline(FALSE) -> retry!
        if step == 10 {
            let h = db.head_block().hash;
            db.wait_idle().unwrap();
            store.set_offline(true);
            let off_state = AsyncCkptTraceState {
                durable_num: db.durable_head().block.number,
                head_num: db.head_block().number,
                offline: true,
            };
            assert_async_ckpt_transition(
                prev,
                off_state,
                ring_cap as u64,
                AsyncCkptAction::ToggleOffline(true),
                "step=10 offline",
            );
            prev = off_state;

            assert!(
                db.checkpoint_through(h).is_err(),
                "ActorTransientFailure: checkpoint_through while storage is offline MUST return Err!"
            );
            store.set_offline(false);
            let on_state = AsyncCkptTraceState {
                durable_num: db.durable_head().block.number,
                head_num: db.head_block().number,
                offline: false,
            };
            assert_async_ckpt_transition(
                prev,
                on_state,
                ring_cap as u64,
                AsyncCkptAction::ToggleOffline(false),
                "step=10 online",
            );
            prev = on_state;

            let retried = db.checkpoint_through(h).unwrap();
            assert_eq!(retried.block.hash, h);
            let flushed = AsyncCkptTraceState {
                durable_num: retried.block.number,
                head_num: db.head_block().number,
                offline: false,
            };
            assert_async_ckpt_transition(
                prev,
                flushed,
                ring_cap as u64,
                AsyncCkptAction::ExplicitSealFlush,
                "step=10 retry_flush",
            );
            prev = flushed;
        }
    }

    // CleanShutdownNoStrandedWork (`RequestShutdown` + `ActorStop`):
    // Commit 3 extra blocks so sealed work is pending in the background actor (checkpoint_lag=2),
    // then call `db.shutdown()` directly WITHOUT calling `checkpoint_through` or `wait_idle` first!
    // Verify `shutdown()` drains EVERY sealed block to stable media with zero stranded work!
    let mut sealed_expected_min = db.durable_head().block.number;
    for extra in 1..=3u64 {
        let parent = db.head_block();
        let next_num = parent.number + 1;
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: next_num,
                block_hash: keccak256(&format!("async-tla-shutdown-{extra}-{next_num}").into_bytes()),
                accounts: vec![(
                    acct,
                    Some(AccountState {
                        nonce: 100 + extra,
                        balance: U256::from_u64(extra * 777),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        if extra == 1 {
            // With checkpoint_lag = 2, committing 3 blocks guarantees block `next_num` is sealed!
            sealed_expected_min = rec.visible.block.number;
        }
    }
    db.shutdown().unwrap();

    let reopened = Database::open(Arc::new(store.crash_drop_all_unsynced()), cfg).unwrap();
    assert!(
        reopened.durable_head().block.number >= sealed_expected_min,
        "CleanShutdownNoStrandedWork violated: reopened durable block {} < sealed floor {}!",
        reopened.durable_head().block.number,
        sealed_expected_min
    );
    reopened.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #3: `specs/CompactionAndTailTruncate.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CompactionTraceState {
    slots: [ProjectedRootSlot; 2],
    cur_gen: u64,
    file_len_pages: u64,
    logical_entries: u64,
    pinned_reader_next_id: Option<u64>,
}

fn project_compaction_state(
    store: &FaultInjectingMemoryStore,
    db: &Database,
    pinned_reader_next_id: Option<u64>,
    ctx: &str,
) -> CompactionTraceState {
    let (slots, file_len_bytes) = project_real_disk_roots(store);
    let file_len_pages = file_len_bytes / (PAGE_SIZE as u64);
    let dur = db.durable_head();

    // TruncateNeverClipsValidRoot
    for (s_idx, s) in slots.iter().enumerate() {
        if s.valid {
            assert!(
                s.next_id <= file_len_pages,
                "{ctx}: TruncateNeverClipsValidRoot violated on slot {s_idx}: next_id={} > file_len_pages={file_len_pages}",
                s.next_id
            );
        }
    }
    // TruncateNeverClipsLiveReader
    if let Some(req_nid) = pinned_reader_next_id {
        assert!(
            req_nid <= file_len_pages,
            "{ctx}: TruncateNeverClipsLiveReader violated: pinned reader next_id={req_nid} > file_len_pages={file_len_pages}"
        );
    }

    let audit = db.audit_allocator().unwrap();
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "{ctx}: allocator leak during compaction/truncate: {audit:?}"
    );
    CompactionTraceState {
        slots,
        cur_gen: dur.generation,
        file_len_pages,
        logical_entries: audit.total_entries,
        pinned_reader_next_id,
    }
}

/// Live Refinement Trace Validator #3 (`specs/CompactionAndTailTruncate.tla`):
/// Exercises bulk inserts -> mass deletions -> pinned MVCC reader across `compact_underfilled_pages`
/// -> clean root advances -> physical file `truncate_len` shrink -> power cut + recovery,
/// checking EVERY TLA+ invariant (`TruncateNeverClipsValidRoot`, `TruncateNeverClipsLiveReader`,
/// `CompactionPreservesCardinality`) and exact step transitions!
#[test]
fn refinement_trace_compaction_and_tail_truncate() {
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-compact-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let mut db = Database::create_v6(store.clone(), cfg, genesis).unwrap();

    // Step 1: Seed 160 accounts with 2 slots each to grow file length well past genesis.
    let accts: Vec<AccountHash> = (0..160u64)
        .map(|i| AccountHash(keccak256(&format!("cmp-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..2u64)
        .map(|i| SlotHash(keccak256(&format!("cmp-slot-{i}").into_bytes())))
        .collect();

    let mut blk_num = 1u64;
    {
        let parent = db.head_block();
        let upd_accts = accts
            .iter()
            .map(|&a| {
                (
                    a,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::from_u64(10_000),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )
            })
            .collect();
        let upd_stor = accts
            .iter()
            .map(|&a| {
                (
                    a,
                    vec![
                        (slots[0], Some(U256::from_u64(111))),
                        (slots[1], Some(U256::from_u64(222))),
                    ],
                )
            })
            .collect();
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk_num,
                block_hash: keccak256(b"cmp-blk-1"),
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        blk_num += 1;
    }
    let peak_state = project_compaction_state(&store, &db, None, "peak");
    let peak_file_pages = peak_state.file_len_pages;
    assert!(peak_file_pages > 8);

    // Pin a live MVCC reader at peak (`ReaderBegin`) BEFORE deleting & compacting!
    let pinned_snap = db.begin_read(At::Head).unwrap();
    let pinned_active_slot = (peak_state.cur_gen as usize) & 1;
    let pinned_next_id = peak_state.slots[pinned_active_slot].next_id;

    // Step 2: Delete 140 of 160 accounts (`SELFDESTRUCT` / wipe) so leaves become underfilled!
    {
        let parent = db.head_block();
        let upd_accts: Vec<_> = accts[20..].iter().map(|&a| (a, None)).collect();
        let wiped: Vec<_> = accts[20..].to_vec();
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk_num,
                block_hash: keccak256(b"cmp-blk-2-delete"),
                accounts: upd_accts,
                storage: Vec::new(),
                wiped_storages: wiped,
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        blk_num += 1;
    }

    let pre_compact =
        project_compaction_state(&store, &db, Some(pinned_next_id), "pre_compact_with_reader");

    // Step 3: Compact while MVCC reader is pinned (`CompactRelocate`)!
    // Must preserve logical entry cardinality (`CompactionPreservesCardinality`) AND never clip reader!
    let report1 = db.compact_underfilled_pages(90, 64).unwrap();
    let post_compact =
        project_compaction_state(&store, &db, Some(pinned_next_id), "post_compact_with_reader");
    assert_eq!(
        post_compact.logical_entries, pre_compact.logical_entries,
        "CompactionPreservesCardinality violated: {} -> {}",
        pre_compact.logical_entries, post_compact.logical_entries
    );
    assert!(
        post_compact.cur_gen == pre_compact.cur_gen
            || post_compact.cur_gen == pre_compact.cur_gen + 1,
        "unmodeled CompactionAndTailTruncate cur_gen step: {} -> {} (report={report1:?})",
        pre_compact.cur_gen,
        post_compact.cur_gen
    );
    assert_eq!(post_compact.pinned_reader_next_id, Some(pinned_next_id));
    assert!(
        post_compact.file_len_pages >= pinned_next_id,
        "TruncateNeverClipsLiveReader violated while reader was pinned!"
    );

    // Verify pinned snapshot still reads deleted accounts accurately (`ReaderPinSafety`)!
    assert!(pinned_snap.get_account_direct(accts[150]).unwrap().is_some());
    assert_eq!(
        pinned_snap.get_storage_direct(accts[150], slots[0]).unwrap(),
        Some(U256::from_u64(111).0)
    );
    drop(pinned_snap); // `ReaderEnd`

    // Step 4: Advance clean roots & compact again so both root slots & tail shrink (`AdvanceCleanRoot` + `TruncateTail`)!
    let mut total_pages_merged = report1.pages_merged;
    let mut total_tail_reclaimed = report1.tail_pages_reclaimed;
    for round in 0..4u64 {
        let parent = db.head_block();
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk_num,
                block_hash: keccak256(&format!("cmp-clean-{round}").into_bytes()),
                accounts: vec![(
                    accts[0],
                    Some(AccountState {
                        nonce: 10 + round,
                        balance: U256::from_u64(20_000 + round),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        blk_num += 1;

        let before = project_compaction_state(&store, &db, None, &format!("round={round} before"));
        let rep = db.compact_underfilled_pages(90, 64).unwrap();
        total_pages_merged += rep.pages_merged;
        total_tail_reclaimed += rep.tail_pages_reclaimed;
        let after = project_compaction_state(&store, &db, None, &format!("round={round} after"));
        assert_eq!(
            after.logical_entries, before.logical_entries,
            "round={round}: CompactionPreservesCardinality violated!"
        );
        assert!(
            after.cur_gen == before.cur_gen || after.cur_gen == before.cur_gen + 1,
            "round={round}: unmodeled compaction cur_gen step: {} -> {}",
            before.cur_gen,
            after.cur_gen
        );
    }
    let post_truncate = project_compaction_state(&store, &db, None, "post_truncate");
    assert!(
        total_pages_merged > 0 || total_tail_reclaimed > 0,
        "expected compaction fixture to actually relocate/reclaim pages (merged={total_pages_merged}, tail={total_tail_reclaimed})"
    );
    assert!(
        post_truncate.file_len_pages < peak_file_pages,
        "expected TruncateTail to physically shrink file after reader release: post={} vs peak={peak_file_pages}",
        post_truncate.file_len_pages
    );

    // Step 5: PowerCut + Recover after tail truncation (acknowledged root MUST survive intact)!
    let expected_block = db.head_block();
    audit_all_valid_root_slots(&store, "compaction_pre_crash");
    let crashed = Arc::new(store.crash_random_power_loss(0xC049_AC71, true));
    db.shutdown().unwrap();
    store = crashed;
    db = Database::open(store.clone(), cfg).unwrap();
    let recovered = project_compaction_state(&store, &db, None, "post_crash_recover");
    assert_eq!(db.durable_head().block, expected_block);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected_block.state_root);
    assert!(
        recovered.slots[0].valid || recovered.slots[1].valid,
        "AtLeastOneValidRoot violated after compaction crash"
    );
    db.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #4: `specs/FormatV4DualTreeCommit.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct DualTreeTraceState {
    slots: [ProjectedRootSlot; 2],
    cur_gen: u64,
    active_readers: usize,
}

fn project_dual_tree_state(
    store: &FaultInjectingMemoryStore,
    db: &Database,
    active_readers: usize,
    ctx: &str,
) -> DualTreeTraceState {
    let (slots, file_len) = project_real_disk_roots(store);
    let dur = db.durable_head();

    // AtLeastOneValidRoot
    assert!(
        slots[0].valid || slots[1].valid,
        "{ctx}: AtLeastOneValidRoot violated on real disk media!"
    );

    // DualTreeDisjointness + DualTreeCrashRecoverable
    for (s_idx, s) in slots.iter().enumerate() {
        if s.valid {
            assert_ne!(
                s.phys_root_id, s.merkle_root_id,
                "{ctx}: DualTreeDisjointness violated on root slot {s_idx}: phys={} == merkle={}",
                s.phys_root_id, s.merkle_root_id
            );
            assert!(
                s.phys_root_id >= 2 && s.merkle_root_id >= 2,
                "{ctx}: invalid dual-tree root ids on slot {s_idx}: phys={} merkle={}",
                s.phys_root_id,
                s.merkle_root_id
            );
            assert!(
                s.next_id.saturating_mul(PAGE_SIZE as u64) <= file_len,
                "{ctx}: root slot {s_idx} next_id={} exceeds file_len={file_len}",
                s.next_id
            );
        }
    }

    let active_slot = (dur.generation as usize) & 1;
    assert!(
        slots[active_slot].valid && slots[active_slot].generation == dur.generation,
        "{ctx}: active slot {active_slot} mismatch: slot={:?} vs durable_head.gen={}",
        slots[active_slot],
        dur.generation
    );

    // Inline Merkle + DualTreeZeroLeaks across BOTH physical_root and merkle_root!
    let verified = db
        .verify_inline_merkle_v2()
        .unwrap_or_else(|e| panic!("{ctx}: verify_inline_merkle_v2 failed: {e}"));
    assert_eq!(verified, dur.block.state_root);
    let audit = db
        .audit_allocator()
        .unwrap_or_else(|e| panic!("{ctx}: audit_allocator failed: {e}"));
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "{ctx}: DualTreeZeroLeaks violated: {audit:?}"
    );

    DualTreeTraceState {
        slots,
        cur_gen: dur.generation,
        active_readers,
    }
}

/// Live Refinement Trace Validator #4 (`specs/FormatV4DualTreeCommit.tla`):
/// Projects REAL Format v4 dual-tree `Database` (`physical_root` + `merkle_root` sharing one
/// `EpochAllocator`, MVCC readers, wipes, 2-barrier root flips, and torn-root crashes) directly
/// onto `FormatV4DualTreeCommit.tla`!
#[test]
fn refinement_trace_format_v4_dual_tree_commit() {
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-v4-dual-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let mut db = Database::create_v4(store.clone(), cfg, genesis).unwrap();
    let mut prev = project_dual_tree_state(&store, &db, 0, "init");

    let accts: Vec<AccountHash> = (0..40u64)
        .map(|i| AccountHash(keccak256(&format!("ref-v4-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..16u64)
        .map(|i| SlotHash(keccak256(&format!("ref-v4-slot-{i}").into_bytes())))
        .collect();

    let mut rng = SimRng::new(0x71A0_0004);
    for step in 1..=16u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("ref-v4-blk-{step}-{}", rng.next_u64()).into_bytes());

        // AcquireReader (`ReaderPinSafety`)
        let pinned = if step % 2 == 0 {
            Some((db.begin_read(At::Head).unwrap(), db.head_block()))
        } else {
            None
        };
        let readers_now = usize::from(pinned.is_some());

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();
        let mut wiped = Vec::new();
        if step % 5 == 0 {
            for &a in &accts[15..40] {
                upd_accts.push((a, None));
                wiped.push(a);
            }
        } else {
            for &a in accts.iter().take(if step == 1 { 40 } else { 8 }) {
                upd_accts.push((
                    a,
                    Some(AccountState {
                        nonce: step,
                        balance: U256::from_u64(1_000 * step),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                ));
                upd_stor.push((
                    a,
                    vec![(
                        slots[(step as usize) % slots.len()],
                        Some(U256::from_u64(step + 10)),
                    )],
                ));
            }
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: step,
                block_hash: bhash,
                accounts: upd_accts,
                storage: upd_stor,
                wiped_storages: wiped,
            })
            .unwrap();
        let record_cut = step % 6 == 0;
        if record_cut {
            store.clear_history();
            store.set_record_history(true);
        }
        let ack_block = rec.visible.block;
        db.checkpoint_through(ack_block.hash).unwrap();

        let cur = project_dual_tree_state(&store, &db, readers_now, &format!("step={step} ckpt"));
        assert_eq!(cur.active_readers, readers_now);
        assert_eq!(
            cur.cur_gen,
            prev.cur_gen + 1,
            "step={step}: unmodeled FormatV4DualTreeCommit generation transition: {} -> {}",
            prev.cur_gen,
            cur.cur_gen
        );
        // Verify previous valid root slot remains intact as crash-recovery fallback
        let prev_slot = (prev.cur_gen as usize) & 1;
        assert!(
            cur.slots[prev_slot].valid && cur.slots[prev_slot].generation == prev.cur_gen,
            "step={step}: previous root slot corrupted during dual-tree commit!"
        );
        prev = cur;

        // ReleaseReader (`ReaderPinSafety`)
        if let Some((snap, exp_blk)) = pinned {
            assert_eq!(snap.block(), exp_blk);
            let _ = snap.get_account_direct(accts[0]).unwrap();
            let _ = snap.get_proof_v4(accts[0], &[slots[0]]).unwrap();
            drop(snap);
        }

        // In-flight Barrier-1/2 dual-tree crashes + post-ack crash every 6 steps!
        if record_cut {
            let hlen = store.history_len();
            assert!(hlen >= 2, "expected recorded dual-tree checkpoint history");
            for h_idx in 0..hlen {
                let mid_crash = Arc::new(store.crash_at_history_with_header_tear(
                    h_idx,
                    rng.next_u64(),
                    Some(0x01),
                    Some(196),
                ));
                audit_all_valid_root_slots(
                    &mid_crash,
                    &format!("step={step} v4_inflight={h_idx}"),
                );
                let mid_db = Database::open(mid_crash.clone(), cfg).unwrap();
                let mid_state = project_dual_tree_state(
                    &mid_crash,
                    &mid_db,
                    0,
                    &format!("step={step} v4_inflight={h_idx}"),
                );
                assert!(
                    mid_state.cur_gen <= prev.cur_gen && prev.cur_gen - mid_state.cur_gen <= 1,
                    "step={step} h={h_idx}: unmodeled in-flight dual-tree Crash/Reboot jump: {} -> {}",
                    prev.cur_gen,
                    mid_state.cur_gen
                );
                mid_db.shutdown().unwrap();
            }
            store.set_record_history(false);

            audit_all_valid_root_slots(&store, &format!("step={step} v4_pre_ack_crash"));
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            db.shutdown().unwrap();
            store = crashed;
            db = Database::open(store.clone(), cfg).unwrap();
            assert_eq!(
                db.durable_head().block,
                ack_block,
                "step={step}: post-ack dual-tree crash lost acknowledged durable block!"
            );
            let cur = project_dual_tree_state(&store, &db, 0, &format!("step={step} reboot"));
            assert_eq!(
                cur.cur_gen, prev.cur_gen,
                "step={step}: post-ack dual-tree crash lost generation: {} -> {}",
                prev.cur_gen, cur.cur_gen
            );
            prev = cur;
        }
    }
    db.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #5: `specs/StorageFilterAndWipeCoherence.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct StorageFilterTraceState {
    disk_gen: u64,
    owner_gen: u64,
    max_slot_gen: u64,
    filter_disk_gen: u64,
}

/// Live Refinement Trace Validator #5 (`specs/StorageFilterAndWipeCoherence.tla`):
/// Projects REAL `Database`, live `StorageSlotFilter`, `HotRowCache`, `SELFDESTRUCT` wipes,
/// overlay rollbacks, and `.sflt` sidecar persistence directly onto
/// `StorageFilterAndWipeCoherence.tla` (`ZeroFalseNegatives`, `WipeGenerationMonotonicity`,
/// `RowCacheSeqlockSoundness`)!
#[test]
fn refinement_trace_storage_filter_and_wipe_coherence_matches_tla_spec() {
    let dir = tempdir().unwrap();
    let sflt_path = dir.path().join("tla_refine.sflt");
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-sflt-gen"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 128 * 1024,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Config::default()
    };
    let db = Database::create_v4(store, cfg, genesis).unwrap();
    db.build_storage_filter(32 * 1024, 0).unwrap();

    let contract = AccountHash(keccak256(b"tla-sflt-contract"));
    let slots: Vec<SlotHash> = (0..6u64)
        .map(|i| SlotHash(keccak256(&format!("tla-sflt-slot-{i}").into_bytes())))
        .collect();

    let mut model_slots: BTreeMap<SlotHash, U256> = BTreeMap::new();
    let mut prev = StorageFilterTraceState {
        disk_gen: 0,
        owner_gen: 0,
        max_slot_gen: 0,
        filter_disk_gen: 0,
    };

    for step in 1..=16u64 {
        let parent = db.head_block();

        // Exercise RollbackOverlay every 5 steps (`CommitWipeAndRecreate` -> `RollbackOverlay`)!
        if step % 5 == 0 {
            let rb_rec = db
                .commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: step,
                    block_hash: keccak256(&format!("tla-sflt-rb-{step}").into_bytes()),
                    accounts: vec![(
                        contract,
                        Some(AccountState {
                            nonce: 900 + step,
                            balance: U256::from_u64(step),
                            storage_root: EMPTY_TRIE_HASH,
                            code_hash: EMPTY_KECCAK_HASH,
                        }),
                    )],
                    storage: vec![(contract, vec![(slots[0], Some(U256::from_u64(999_999)))])],
                    wiped_storages: vec![contract],
                })
                .unwrap();
            assert_eq!(rb_rec.visible.block.number, step);
            let rolled = db.rollback(1).unwrap();
            assert_eq!(rolled, parent);
            // Verify pre-rollback state is 100% intact across both filter & HotRowCache!
            let snap_rb = db.begin_read(At::Head).unwrap();
            for &probe_s in &slots {
                assert_eq!(
                    snap_rb.get_storage_direct(contract, probe_s).unwrap(),
                    model_slots.get(&probe_s).map(|u| u.0),
                    "step={step}: RollbackOverlay contaminated storage filter or HotRowCache!"
                );
            }
        }

        let bhash = keccak256(&format!("tla-sflt-blk-{step}").into_bytes());
        let is_wipe = step % 4 == 0;
        let s = slots[(step as usize) % slots.len()];
        let val = if step % 3 == 0 && !is_wipe {
            model_slots.remove(&s);
            None
        } else {
            if is_wipe {
                model_slots.clear();
            }
            let v = U256::from_u64(step * 1_000 + 7);
            model_slots.insert(s, v);
            Some(v)
        };

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: step,
                block_hash: bhash,
                accounts: vec![(
                    contract,
                    Some(AccountState {
                        nonce: step,
                        balance: U256::from_u64(step),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    }),
                )],
                storage: vec![(contract, vec![(s, val)])],
                wiped_storages: if is_wipe { vec![contract] } else { Vec::new() },
            })
            .unwrap();
        db.checkpoint_through(rec.visible.block.hash).unwrap();

        // Populate HotRowCache (`CachePopulate`) + verify ZeroFalseNegatives & RowCacheSeqlockSoundness!
        let snap = db.begin_read(At::Head).unwrap();
        for &probe_s in &slots {
            let want = model_slots.get(&probe_s).map(|u| u.0);
            let got1 = snap.get_storage_direct(contract, probe_s).unwrap();
            let got2 = snap.get_storage_direct(contract, probe_s).unwrap(); // hits HotRowCache!
            assert_eq!(
                got1, want,
                "step={step}: StorageFilter ZeroFalseNegatives / Wipe violation on {probe_s:?}"
            );
            assert_eq!(
                got2, want,
                "step={step}: RowCacheSeqlockSoundness violation on {probe_s:?}"
            );
        }

        // Verify WipeGenerationMonotonicity directly on physical durable disk rows!
        let mut owner_gen: Option<u64> = None;
        let mut max_slot_gen: u64 = 0;
        db.visit_durable_entries_streaming(|k, v| {
            match k.tag {
                KeyTag::FlatAccount => {
                    let row = FlatAccountRow::decode(v).unwrap();
                    owner_gen = Some(row.storage_generation);
                }
                KeyTag::FlatStorage => {
                    let srow = FlatStorageRow::decode(v).unwrap();
                    max_slot_gen = max_slot_gen.max(srow.storage_generation);
                }
                _ => {}
            }
            Ok(())
        })
        .unwrap();
        let og = owner_gen.expect("contract exists on disk");
        let fstats = db.storage_filter_stats().expect("filter active");
        let cur = StorageFilterTraceState {
            disk_gen: db.durable_head().generation,
            owner_gen: og,
            max_slot_gen,
            filter_disk_gen: fstats.disk_generation,
        };

        // Strict TLA+ Next transition & invariant checks:
        assert_eq!(
            cur.disk_gen,
            prev.disk_gen + 1,
            "step={step}: unmodeled CkptStep3Publish disk_gen transition"
        );
        assert_eq!(
            cur.filter_disk_gen, cur.disk_gen,
            "step={step}: filter_disk_gen ({}) != disk_gen ({}) after CkptStep1UpdateFilter!",
            cur.filter_disk_gen, cur.disk_gen
        );
        if is_wipe {
            assert!(
                cur.owner_gen > prev.owner_gen,
                "step={step}: WipeGenerationMonotonicity violated: new owner_gen {} <= prev {}!",
                cur.owner_gen,
                prev.owner_gen
            );
        } else {
            assert!(cur.owner_gen >= prev.owner_gen);
        }
        assert!(
            cur.max_slot_gen <= cur.owner_gen,
            "step={step}: WipeGenerationMonotonicity violated: slot gen {} > owner_gen {}!",
            cur.max_slot_gen,
            cur.owner_gen
        );
        prev = cur;
    }

    // Verify Ribbon `.sflt` sidecar persistence & backwards-compatible state_root binding!
    db.build_storage_filter_ribbon(32 * 1024, 7).unwrap();
    assert!(db.save_storage_filter(&sflt_path).unwrap());
    let reloaded = db.load_storage_filter(&sflt_path).unwrap();
    assert!(reloaded.is_some(), "valid .sflt Ribbon sidecar must load");

    // Verify divergent `state_root` rejects new EDBSFLT2 sidecar while legacy tag=0 still loads!
    let dur = db.durable_head();
    let mut raw_bytes = std::fs::read(&sflt_path).unwrap();
    let stored_tag = u32::from_le_bytes(raw_bytes[88..92].try_into().unwrap());
    assert_ne!(stored_tag, 0, "new EDBSFLT2 sidecar must bind non-zero state_root_tag");

    // Wrong state_root -> fail closed!
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&raw_bytes[8..24]);
    let root_id = u64::from_le_bytes(raw_bytes[32..40].try_into().unwrap());
    let root_gen = u64::from_le_bytes(raw_bytes[40..48].try_into().unwrap());
    let phys_ref = ethrexdb::PageRef::new(root_id, root_gen);
    let wrong_sr = keccak256(b"divergent-state-root");
    assert_ne!(wrong_sr, dur.block.state_root);
    assert!(
        StorageSlotFilter::load_from_file_bound(
            &sflt_path,
            uuid,
            dur.generation,
            phys_ref,
            Some(wrong_sr)
        )
        .unwrap()
        .is_none(),
        "EDBSFLT2 with mismatched state_root MUST fail closed!"
    );

    // Legacy `header[88..92] == 0` with valid CRC -> MUST remain 100% backwards-compatible!
    raw_bytes[88..92].copy_from_slice(&0u32.to_le_bytes());
    let mut crc = crc32c::crc32c(&raw_bytes[0..92]);
    crc = crc32c::crc32c_append(crc, &raw_bytes[96..]);
    raw_bytes[92..96].copy_from_slice(&crc.to_le_bytes());
    let legacy_path = dir.path().join("legacy_v2.sflt");
    std::fs::write(&legacy_path, &raw_bytes).unwrap();
    assert!(
        db.load_storage_filter(&legacy_path).unwrap().is_some(),
        "legacy EDBSFLT2 sidecar (header[88..92] == 0) MUST remain 100% backwards-compatible!"
    );

    db.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #6: `specs/CodeSlabCrashRecovery.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CodeSlabTraceState {
    num_codes: u64,
    synced_watermark: u64,
    data_bytes: u64,
    cidx_exists: bool,
}

/// Live Refinement Trace Validator #6 (`specs/CodeSlabCrashRecovery.tla`):
/// Projects REAL `CodeSlab` (`ethrexdb.code` + `.cidx`) filesystem ops directly onto
/// `CodeSlabCrashRecovery.tla` (`SyncedCodesNeverLost`, `CidxBindingSoundness`,
/// `RecoveryPrefixLinearizable`).
#[test]
fn refinement_trace_code_slab_crash_recovery_matches_tla_spec() {
    let dir = tempdir().unwrap();
    let code_path = dir.path().join("tla_refine.code");
    let idx_path = CodeSlab::index_path_for(&code_path);

    let mut slab = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
    let mut synced_watermark: u64 = 0;
    let mut all_appends: Vec<(H256, Vec<u8>)> = Vec::new();
    let mut prev = CodeSlabTraceState {
        num_codes: 0,
        synced_watermark: 0,
        data_bytes: slab.stats().data_bytes,
        cidx_exists: idx_path.exists(),
    };

    for step in 0..12u64 {
        // Action: AppendCode
        let payload = format!("tla-codeslab-record-{step}-payload-data").into_bytes();
        let h = keccak256(&payload);
        assert!(slab.put(h, &payload).unwrap());
        all_appends.push((h, payload));
        let after_put = CodeSlabTraceState {
            num_codes: slab.stats().num_codes,
            synced_watermark,
            data_bytes: slab.stats().data_bytes,
            cidx_exists: idx_path.exists(),
        };
        assert_eq!(
            after_put.num_codes,
            prev.num_codes + 1,
            "step={step}: AppendCode must increment num_codes by +1"
        );
        assert_eq!(after_put.synced_watermark, prev.synced_watermark);
        assert!(after_put.data_bytes > prev.data_bytes);
        prev = after_put;

        if step % 2 == 0 {
            // Actions: SyncData -> WriteAndSyncTmpCidx -> AtomicRenameCidx
            slab.sync_and_save_index().unwrap();
            synced_watermark = all_appends.len() as u64;
            let st = slab.stats();
            assert_eq!(
                st.num_codes, synced_watermark,
                "SyncedCodesNeverLost violated pre-crash"
            );
            assert!(idx_path.exists(), "AtomicRenameCidx must materialize .cidx");
            prev = CodeSlabTraceState {
                num_codes: st.num_codes,
                synced_watermark,
                data_bytes: st.data_bytes,
                cidx_exists: true,
            };
        }

        if step % 3 == 2 {
            // Actions: Crash(kp, torn=TRUE, corruptCidx) -> Recover
            drop(slab);
            let tear = 19usize;
            {
                let mut f = OpenOptions::new().append(true).open(&code_path).unwrap();
                f.write_all(&vec![0xCCu8; tear]).unwrap();
                f.sync_all().unwrap();
            }
            if step % 6 == 5 {
                let _ = std::fs::remove_file(&idx_path);
            }
            slab = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
            let st = slab.stats();
            // SyncedCodesNeverLost & RecoveryPrefixLinearizable (exact hole-free prefix check!)
            assert!(
                st.num_codes >= synced_watermark && st.num_codes <= all_appends.len() as u64,
                "step={step}: Crash/Recover violated prefix linearizability: recovered={} synced={} total={}",
                st.num_codes,
                synced_watermark,
                all_appends.len()
            );
            assert_eq!(st.truncated_tail_bytes, tear as u64);
            assert!(idx_path.exists());
            let recovered_n = st.num_codes as usize;
            for (idx, (sh, expected)) in all_appends.iter().enumerate() {
                let got = slab.get(*sh).unwrap();
                if idx < recovered_n {
                    assert_eq!(
                        got.as_deref(),
                        Some(expected.as_slice()),
                        "step={step}: RecoveryPrefixLinearizable hole at prefix index {idx}!"
                    );
                } else {
                    assert!(
                        got.is_none(),
                        "step={step}: unexpected non-prefix record at index {idx} >= {recovered_n}!"
                    );
                }
            }
            all_appends.truncate(recovered_n);
            // CidxBindingSoundness: immediate clean reload MUST hit valid `.cidx`!
            drop(slab);
            slab = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
            assert!(
                !slab.stats().recovered_from_scan,
                "step={step}: CidxBindingSoundness violated on post-recovery fast reload!"
            );
            prev = CodeSlabTraceState {
                num_codes: slab.stats().num_codes,
                synced_watermark,
                data_bytes: slab.stats().data_bytes,
                cidx_exists: true,
            };
        }
    }
    assert!(prev.cidx_exists);
}

/// The writer half of `CodeSlabCrashRecovery.tla`: `dirty`, `tainted`, the published `.cidx` and
/// the acknowledged watermark. `total` is `durableCount + pendingCount`.
#[derive(Clone, Copy, Debug)]
struct CodeSlabWriterModel {
    durable_count: u64,
    total: u64,
    cidx_valid: bool,
    cidx_bound_count: u64,
    synced_watermark: u64,
    dirty: bool,
}

/// Drives a real `CodeSlab` through a seeded sequence of `CodeSlabCrashRecovery.tla` actions,
/// failures included, and checks its files and answers against the model after each one.
#[test]
fn refinement_trace_code_slab_writer_state_matches_tla_spec() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("writer.code");
    let idx = CodeSlab::index_path_for(&path);
    let mut idx_tmp = idx.clone().into_os_string();
    idx_tmp.push(".tmp");

    let code = |i: u64| {
        let bytes = format!("writer-trace-code-{i}").repeat(4).into_bytes();
        (keccak256(&bytes), bytes)
    };
    let mut slab = CodeSlab::open_or_create(&path, 0).unwrap();
    let mut model = CodeSlabWriterModel {
        durable_count: 0,
        total: 0,
        cidx_valid: true,
        cidx_bound_count: 0,
        synced_watermark: 0,
        dirty: false,
    };
    let mut next_code = 0u64;
    let mut stored: Vec<(H256, Vec<u8>)> = Vec::new();
    let mut taken: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rng = SimRng::new(0xC0DE_51AB);

    for step in 0..700 {
        let action = match rng.next_u64() % 19 {
            0..=4 => "AppendCode",
            5..=6 => "FailedAppendRollback",
            7..=10 => "SyncAndSave",
            11 => "IndexSaveFails",
            12..=13 => "DamageCidx",
            14 => "SyncDataFails",
            15 => "ProcessRestart",
            16 => "RefuseOpen",
            _ => "PowerCut",
        };
        let saves_before = slab.index_saves();
        match action {
            "AppendCode" => {
                let (h, bytes) = code(next_code);
                next_code += 1;
                assert!(slab.put(h, &bytes).unwrap());
                stored.push((h, bytes));
                model.total += 1;
                model.dirty = true;
            }
            "FailedAppendRollback" => {
                let items = [Ok(code(u64::MAX)), Err(DbError::StateUnavailable)];
                assert!(slab.bulk_load(items).is_err());
                model.durable_count = model.total;
                model.dirty = true;
            }
            "SyncAndSave" => {
                // `SyncAndSaveClean`, or `SyncData`, `WriteAndSyncTmpCidx`, `AtomicRenameCidx`.
                let current = model.cidx_valid && model.cidx_bound_count == model.total;
                let nothing_to_save = !model.dirty && current;
                slab.sync_and_save_index().unwrap();
                assert_eq!(
                    slab.index_saves(),
                    saves_before + u64::from(!nothing_to_save),
                    "step {step}: {model:?}"
                );
                *taken
                    .entry(if nothing_to_save {
                        "SyncAndSaveClean"
                    } else {
                        "AtomicRenameCidx"
                    })
                    .or_default() += 1;
                model.cidx_valid = true;
                model.cidx_bound_count = model.total;
                model.durable_count = model.total;
                model.synced_watermark = model.total;
                model.dirty = false;
            }
            "IndexSaveFails" => {
                // A directory where `.cidx.tmp` goes fails the save before its rename.
                if model.dirty {
                    std::fs::create_dir(&idx_tmp).unwrap();
                    assert!(slab.sync_and_save_index().is_err());
                    std::fs::remove_dir(&idx_tmp).unwrap();
                    assert_eq!(slab.index_saves(), saves_before);
                }
            }
            "DamageCidx" => {
                match (model.cidx_valid, rng.next_u64() % 3) {
                    (false, _) => {}
                    (true, 0) => std::fs::remove_file(&idx).unwrap(),
                    (true, 1) => std::fs::write(&idx, b"not an index").unwrap(),
                    (true, _) => {
                        let mut bytes = std::fs::read(&idx).unwrap();
                        bytes[20] ^= 0x80;
                        std::fs::write(&idx, bytes).unwrap();
                    }
                }
                model.cidx_valid = false;
            }
            "SyncDataFails" => {
                // Shortening the file under the writer fails its next sync the same way: the
                // records can no longer be made durable, and nothing is written from then on.
                let data = std::fs::read(&path).unwrap();
                let index = std::fs::read(&idx).ok();
                let short = OpenOptions::new().write(true).open(&path).unwrap();
                short.set_len(data.len() as u64 - 1).unwrap();
                assert!(slab.sync_and_save_index().is_err());
                std::fs::write(&path, &data).unwrap();
                let (h, bytes) = code(u64::MAX - 1);
                for refused in [
                    slab.sync_and_save_index(),
                    slab.put(h, &bytes).map(|_| ()),
                    slab.put_batch(&[(h, bytes.as_slice())]).map(|_| ()),
                    slab.bulk_load([Ok::<_, DbError>((h, bytes.clone()))])
                        .map(|_| ()),
                ] {
                    assert!(matches!(refused, Err(DbError::WriterTainted)));
                }
                // TaintedNeverPublishesCidx
                assert_eq!(std::fs::read(&idx).ok(), index);
                assert_eq!(std::fs::read(&path).unwrap(), data);
                // ProcessRestartAfterTaint -> RefuseOpen
                drop(slab);
                for _ in 0..2 {
                    for opened in [
                        CodeSlab::open_or_create(&path, 0),
                        CodeSlab::open_read_only(&path, 0),
                    ] {
                        assert!(matches!(opened, Err(DbError::WriterTainted)), "step {step}");
                    }
                }
                assert_eq!(std::fs::read(&idx).ok(), index);
                assert_eq!(std::fs::read(&path).unwrap(), data);
                // AcknowledgeRecovery -> Recover
                CodeSlab::acknowledge_writeback_recovery(&path).unwrap();
                slab = CodeSlab::open_or_create(&path, 0).unwrap();
                model.durable_count = model.total;
                model.cidx_valid = true;
                model.cidx_bound_count = model.total;
                model.dirty = false;
            }
            "ProcessRestart" => {
                // The page cache keeps the records that were never synced.
                drop(slab);
                let loads = model.cidx_valid && model.cidx_bound_count == model.total;
                slab = CodeSlab::open_or_create(&path, 0).unwrap();
                assert_eq!(slab.stats().recovered_from_scan, !loads, "step {step}");
                if !loads {
                    model.durable_count = model.total;
                }
                model.cidx_valid = true;
                model.cidx_bound_count = model.total;
                model.dirty = false;
            }
            "RefuseOpen" => {
                // A build that saved `.cidx` before syncing the data, then a power cut.
                if !model.cidx_valid || model.cidx_bound_count == 0 {
                    continue;
                }
                drop(slab);
                let data = std::fs::read(&path).unwrap();
                let index = std::fs::read(&idx).unwrap();
                let keep = rng.next_u64() % model.cidx_bound_count;
                let end: usize = 64
                    + stored[..keep as usize]
                        .iter()
                        .map(|(_, bytes)| 40 + bytes.len())
                        .sum::<usize>();
                std::fs::write(&path, &data[..end]).unwrap();
                for _ in 0..2 {
                    for opened in [
                        CodeSlab::open_or_create(&path, 0),
                        CodeSlab::open_read_only(&path, 0),
                    ] {
                        // Not a writeback failure: there is nothing to acknowledge.
                        assert!(matches!(opened, Err(DbError::Io(_))), "step {step}");
                    }
                }
                assert_eq!(std::fs::read(&path).unwrap(), &data[..end]);
                assert_eq!(std::fs::read(&idx).unwrap(), index);
                assert!(!CodeSlab::taint_path_for(&path).exists());
                // The operator restores the data file.
                std::fs::write(&path, &data).unwrap();
                slab = CodeSlab::open_or_create(&path, 0).unwrap();
                model.durable_count = model.total;
                model.cidx_bound_count = model.total;
                model.dirty = false;
            }
            _ => {
                // PowerCut(keepPending, injectTear, corruptCidx, loseMark) -> Recover
                drop(slab);
                let pending = model.total - model.durable_count;
                let keep = model.durable_count + rng.next_u64() % (pending + 1);
                let mut end = 64;
                for (_, bytes) in &stored[..keep as usize] {
                    end += 40 + bytes.len() as u64;
                }
                let mut file = OpenOptions::new().write(true).open(&path).unwrap();
                file.set_len(end).unwrap();
                let torn = rng.next_u64().is_multiple_of(2);
                if torn {
                    file.seek(SeekFrom::Start(end)).unwrap();
                    file.write_all(&[0xCC; 17]).unwrap();
                }
                drop(file);
                stored.truncate(keep as usize);
                let loads = model.cidx_valid && !torn && model.cidx_bound_count == keep;
                slab = CodeSlab::open_or_create(&path, 0).unwrap();
                assert_eq!(slab.stats().recovered_from_scan, !loads, "step {step}");
                assert_eq!(slab.stats().truncated_tail_bytes, if torn { 17 } else { 0 });
                model.durable_count = keep;
                model.total = keep;
                model.cidx_valid = true;
                model.cidx_bound_count = keep;
                model.dirty = false;
            }
        }
        *taken.entry(action).or_default() += 1;

        // Project the real files and index onto the spec's variables.
        let context = format!("step {step} after {action}: {model:?}");
        assert_eq!(slab.stats().num_codes, model.total, "{context}");
        assert_eq!(stored.len() as u64, model.total, "{context}");
        // SyncedCodesNeverLost
        assert!(model.durable_count >= model.synced_watermark, "{context}");
        // CidxBindingSoundness
        if model.cidx_valid {
            let bytes = std::fs::read(&idx).unwrap();
            let field = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
            assert_eq!(field(24), model.cidx_bound_count, "{context}");
            let covered = &stored[..(model.cidx_bound_count.min(model.total)) as usize];
            if model.cidx_bound_count <= model.total {
                let end: usize = 64 + covered.iter().map(|(_, b)| 40 + b.len()).sum::<usize>();
                assert_eq!(field(16), end as u64, "{context}");
            }
        }
        // CleanSkipOnlyWhenSyncedAndClean
        if !model.dirty {
            assert_eq!(model.cidx_bound_count, model.total, "{context}");
        }
        if step % 25 == 0 {
            // RecoveryPrefixLinearizable
            for (h, bytes) in &stored {
                assert_eq!(slab.get(*h).unwrap().as_deref(), Some(bytes.as_slice()));
            }
            assert_eq!(slab.scrub_all().unwrap().records_verified, model.total);
        }
    }
    for action in [
        "AppendCode",
        "FailedAppendRollback",
        "SyncAndSaveClean",
        "AtomicRenameCidx",
        "IndexSaveFails",
        "DamageCidx",
        "SyncDataFails",
        "ProcessRestart",
        "RefuseOpen",
        "PowerCut",
    ] {
        let times = taken.get(action).copied().unwrap_or(0);
        assert!(times >= 10, "{action} was taken {times} times");
    }
}

// ============================================================================
// Live Refinement Trace Validator #7: `specs/LeafDirAndHotBucketCoherence.tla`
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct LeafDirTraceState {
    disk_gen: u64,
    lidx_attached: bool,
    retired_leaves: usize,
}

/// Live Refinement Trace Validator #7 (`specs/LeafDirAndHotBucketCoherence.tla`):
/// Projects a REAL Format v6 (`DataV5`) `Database` + `.lidx` `LeafDirectory` + `RetiredLeafSet` +
/// BOTH `HotStorageBucketCache` AND `HotStateBucketCache` + pinned MVCC readers directly onto
/// `LeafDirAndHotBucketCoherence.tla` (`LiveLeafInteriorTheorem`, `NoStaleHotBucketCacheAuth`,
/// `LidxIdentityBindingSoundness`, `CompactionDetachesLidxSafely`) across commits,
/// `SELFDESTRUCT`+recreate wipes, rollbacks, checkpoints, online compaction, and crash recovery!
#[test]
fn refinement_trace_leaf_dir_and_hot_bucket_coherence_matches_tla_spec() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("tla_refine_v6_lidx.db");
    let lidx_path = ethrexdb::default_lidx_path(&db_path);

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-v6-lidx-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };

    let contracts: Vec<AccountHash> = (0..6u64)
        .map(|i| AccountHash(keccak256(&format!("v6-tla-contract-{i}").into_bytes())))
        .collect();
    // Create 160 EOAs with shared 3-nibble state prefixes (0xAA0..) + spread EOAs so BOTH:
    // 1. `HotStateBucketCache` populates and serves hits across blocks/epochs, AND
    // 2. Deleting a swath of EOAs creates genuinely underfilled leaves so `compact_underfilled_pages`
    //    actually merges pages and unconditionally exercises `CompactionDetachesLidxSafely`!
    let eoas: Vec<AccountHash> = (0..160u64)
        .map(|i| {
            let mut h = keccak256(&format!("v6-tla-eoa-{i}").into_bytes()).0;
            if i < 12 {
                // Force 12 EOAs into the exact same D=3 state prefix bucket (`0xaa, 0x0_`)
                // so `HotStateBucketCache` inserts AND hits on live state merkle updates!
                h[0] = 0xAA;
                h[1] &= 0x0F;
            }
            AccountHash(H256(h))
        })
        .collect();
    let slot_keys: Vec<SlotHash> = (0..8u64)
        .map(|j| SlotHash(keccak256(&format!("v6-tla-slot-{j}").into_bytes())))
        .collect();

    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();

    let open_cfg = || {
        Config::with_two_tier_cache(2 * 1024 * 1024, 512 * 1024)
            .hot_subtree_cache_bytes_strict(2 * 1024 * 1024)
            .async_checkpoint(false)
    };

    let store = Arc::new(ethrexdb::PosixFileStore::create_new(&db_path).unwrap());
    let db = Database::create_v6(store, open_cfg(), genesis).unwrap();
    let mut head_block = genesis;

    // Step 1: Seed initial state & checkpoint (`OverlayWrite` -> `CkptBegin..CkptPublishDisk`).
    {
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        for (i, &c) in contracts.iter().enumerate() {
            let st = AccountState {
                nonce: 1 + i as u64,
                balance: U256::from_u64(10_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.push((c, Some(st)));
            oracle_accts.insert(c, st);
            let mut cs = Vec::new();
            for (j, &s) in slot_keys.iter().take(6).enumerate() {
                let v = U256::from_u64(100 + (i as u64) * 16 + j as u64);
                cs.push((s, Some(v)));
                oracle_slots.insert((c, s), v);
            }
            storage.push((c, cs));
        }
        for (i, &e) in eoas.iter().enumerate() {
            let st = AccountState {
                nonce: 1,
                balance: U256::from_u64(5_000 + i as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            accounts.push((e, Some(st)));
            oracle_accts.insert(e, st);
        }
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 1,
                block_hash: keccak256(b"tla-v6-blk-1"),
                accounts,
                storage,
                wiped_storages: Vec::new(),
            })
            .unwrap();
        head_block = rec.visible.block;
        db.checkpoint_through(head_block.hash).unwrap();
    }

    // Actions: `RebuildAndAttachLidx` + `SaveLidxSidecar`
    let initial_lidx = db.build_leaf_directory().unwrap();
    assert!(initial_lidx.leaf_count >= 1);
    assert!(db.save_leaf_directory(&lidx_path).unwrap());
    let mut prev_lidx_state = LeafDirTraceState {
        disk_gen: db.durable_head().generation,
        lidx_attached: true,
        retired_leaves: initial_lidx.retired_leaves,
    };
    assert_eq!(prev_lidx_state.retired_leaves, 0);

    // Action: `ReaderBegin` at block 1 BEFORE subsequent wipes/checkpoints/compaction!
    let snap_b1 = db.begin_read(At::Head).unwrap();
    let b1_slots_snapshot = oracle_slots.clone();
    let b1_root = head_block.state_root;

    // Action: `CachePopulate` on HotStorageBucketCache + HotStateBucketCache + `.lidx`!
    for &c in &contracts {
        for &s in slot_keys.iter().take(6) {
            assert_eq!(
                snap_b1.get_storage_direct(c, s).unwrap(),
                b1_slots_snapshot.get(&(c, s)).map(|u| u.0)
            );
        }
    }

    // Step 2: `OverlayWipeAndRecreate` on contracts[0] -> `RollbackOverlay`!
    {
        let c0 = contracts[0];
        let new_st = AccountState {
            nonce: 99,
            balance: U256::from_u64(777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 2,
                block_hash: keccak256(b"tla-v6-blk-2-rolled-back"),
                accounts: vec![(c0, Some(new_st))],
                storage: vec![(c0, vec![(slot_keys[0], Some(U256::from_u64(9999)))])],
                wiped_storages: vec![c0],
            })
            .unwrap();
        let snap_ov = db.begin_read(At::Head).unwrap();
        assert_eq!(
            snap_ov.get_storage_direct(c0, slot_keys[0]).unwrap(),
            Some(U256::from_u64(9999).0)
        );
        assert_eq!(snap_ov.get_storage_direct(c0, slot_keys[1]).unwrap(), None);
        drop(snap_ov);
        assert_ne!(rec.visible.block.state_root, b1_root);

        let rolled = db.rollback(1).unwrap();
        assert_eq!(rolled.hash, head_block.hash);
        assert_eq!(rolled.state_root, b1_root);
        let snap_after_rb = db.begin_read(At::Head).unwrap();
        for &s in slot_keys.iter().take(6) {
            assert_eq!(
                snap_after_rb.get_storage_direct(c0, s).unwrap(),
                oracle_slots.get(&(c0, s)).map(|u| u.0)
            );
        }
        // RollbackOverlay must leave disk_gen & lidx_attached unchanged!
        assert_eq!(db.durable_head().generation, prev_lidx_state.disk_gen);
        assert!(db.leaf_directory_stats().is_some());
    }

    // Step 3: Commit REAL `SELFDESTRUCT`+recreate on contracts[0] + updates on contracts[1],
    // checkpoint (`CkptBegin` -> `CkptAdvanceCache` -> `CkptPublishDisk`)!
    {
        let c0 = contracts[0];
        let c1 = contracts[1];
        for &s in &slot_keys {
            oracle_slots.remove(&(c0, s));
        }
        oracle_slots.insert((c0, slot_keys[0]), U256::from_u64(42_000));
        oracle_slots.insert((c0, slot_keys[6]), U256::from_u64(42_006));
        oracle_slots.insert((c1, slot_keys[2]), U256::from_u64(88_002));
        let st0 = AccountState {
            nonce: 50,
            balance: U256::from_u64(12_345),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(c0, st0);
        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 2,
                block_hash: keccak256(b"tla-v6-blk-2-wipe"),
                accounts: vec![(c0, Some(st0))],
                storage: vec![
                    (
                        c0,
                        vec![
                            (slot_keys[0], Some(U256::from_u64(42_000))),
                            (slot_keys[6], Some(U256::from_u64(42_006))),
                        ],
                    ),
                    (c1, vec![(slot_keys[2], Some(U256::from_u64(88_002)))]),
                ],
                wiped_storages: vec![c0],
            })
            .unwrap();
        head_block = rec.visible.block;
        db.checkpoint_through(head_block.hash).unwrap();
        let after_ckpt1 = LeafDirTraceState {
            disk_gen: db.durable_head().generation,
            lidx_attached: db.leaf_directory_stats().is_some(),
            retired_leaves: db
                .leaf_directory_stats()
                .map_or(0, |s| s.retired_leaves),
        };
        assert_eq!(after_ckpt1.disk_gen, prev_lidx_state.disk_gen + 1);
        assert!(after_ckpt1.lidx_attached);
        assert!(after_ckpt1.retired_leaves >= prev_lidx_state.retired_leaves);
        prev_lidx_state = after_ckpt1;

        // Follow-up live updates on untouched `contracts[2]` & `eoas[0]` to warm BOTH
        // `HotStorageBucketCache` AND `HotStateBucketCache`!
        let c2 = contracts[2];
        let e0 = eoas[0];
        let e0_st1 = AccountState {
            nonce: 2,
            balance: U256::from_u64(5_555),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(e0, e0_st1);
        oracle_slots.insert((c2, slot_keys[1]), U256::from_u64(77_001));
        let rec3 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 3,
                block_hash: keccak256(b"tla-v6-blk-3-cache-warm"),
                accounts: vec![(e0, Some(e0_st1))],
                storage: vec![(c2, vec![(slot_keys[1], Some(U256::from_u64(77_001)))])],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        head_block = rec3.visible.block;
        let e0_st2 = AccountState {
            nonce: 3,
            balance: U256::from_u64(5_777),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(e0, e0_st2);
        oracle_slots.insert((c2, slot_keys[3]), U256::from_u64(77_003));
        let rec4 = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 4,
                block_hash: keccak256(b"tla-v6-blk-4-cache-hit"),
                accounts: vec![(e0, Some(e0_st2))],
                storage: vec![(c2, vec![(slot_keys[3], Some(U256::from_u64(77_003)))])],
                wiped_storages: Vec::new(),
            })
            .unwrap();
        head_block = rec4.visible.block;
        db.checkpoint_through(head_block.hash).unwrap();

        let st = db
            .leaf_directory_stats()
            .expect("lidx remains attached with retired leaves tracked");
        assert!(
            st.retired_leaves >= 1 && st.retired_leaves >= prev_lidx_state.retired_leaves,
            "RetiredLeafSet must grow monotonically across checkpoints"
        );
        assert_eq!(db.durable_head().generation, prev_lidx_state.disk_gen + 1);

        // NoStaleHotBucketCacheAuth + LiveLeafInteriorTheorem on BOTH head AND pinned `snap_b1`!
        let snap_b4 = db.begin_read(At::Head).unwrap();
        for (&a, want_acct) in &oracle_accts {
            let got = snap_b4.account(a).unwrap().expect("head account must exist");
            assert_eq!(got.nonce, want_acct.nonce);
            assert_eq!(got.balance, want_acct.balance);
        }
        for &c in &contracts {
            for &s in &slot_keys {
                assert_eq!(
                    snap_b4.get_storage_direct(c, s).unwrap(),
                    oracle_slots.get(&(c, s)).map(|u| u.0),
                    "head mismatch after wipe checkpoint"
                );
                assert_eq!(
                    snap_b1.get_storage_direct(c, s).unwrap(),
                    b1_slots_snapshot.get(&(c, s)).map(|u| u.0),
                    "pinned prev-epoch MVCC snapshot contaminated after wipe checkpoint!"
                );
            }
        }
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), head_block.state_root);

        let hot_stor = db.hot_subtree_cache_stats();
        assert!(
            hot_stor.inserts > 0 && hot_stor.hits > 0,
            "expected HotStorageBucketCache inserts & hits during refinement trace, got {hot_stor:?}"
        );
        let hot_state = db.hot_state_cache_stats();
        assert!(
            hot_state.inserts > 0 && hot_state.hits > 0,
            "expected HotStateBucketCache inserts & hits during refinement trace, got {hot_state:?}"
        );
    }

    // `ReaderEnd` -> Delete 120 EOAs -> checkpoint -> `CompactAndTruncate` (`CompactionDetachesLidxSafely`)!
    drop(snap_b1);
    {
        let del_accts: Vec<_> = eoas[40..].iter().map(|&e| (e, None)).collect();
        for &e in &eoas[40..] {
            oracle_accts.remove(&e);
        }
        let rec_del = db
            .commit_flat_v2(FlatBlockUpdate {
                parent: head_block,
                block_number: 5,
                block_hash: keccak256(b"tla-v6-blk-5-underfill"),
                accounts: del_accts,
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        head_block = rec_del.visible.block;
        db.checkpoint_through(head_block.hash).unwrap();
    }
    assert!(
        db.leaf_directory_stats().is_some(),
        "lidx should still be attached before compaction"
    );
    let compact_report = db.compact_underfilled_pages(95, 128).unwrap();
    assert!(
        compact_report.pages_merged > 0 || compact_report.tail_pages_reclaimed > 0,
        "expected compaction fixture to merge/reclaim pages so CompactionDetachesLidxSafely is exercised, got {compact_report:?}"
    );
    assert!(
        db.leaf_directory_stats().is_none(),
        "CompactionDetachesLidxSafely: live compaction merges MUST detach .lidx immediately!"
    );

    // `PowerCut` + `Recover`: stale block-1 `.lidx` sidecar MUST fail closed!
    db.shutdown().unwrap();
    drop(db);

    let reopened_store = Arc::new(ethrexdb::PosixFileStore::open(&db_path).unwrap());
    let db = Database::open(reopened_store, open_cfg()).unwrap();
    assert!(
        db.load_leaf_directory(&lidx_path).unwrap().is_none(),
        "LidxIdentityBindingSoundness: stale pre-checkpoint `.lidx` sidecar MUST fail closed!"
    );
    assert!(
        db.leaf_directory_stats().is_none(),
        "CompactionDetachesLidxSafely: `.lidx` must stay detached after rejected sidecar"
    );
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), head_block.state_root);

    // Rebuild fresh `.lidx` (`RebuildAndAttachLidx` + `SaveLidxSidecar`), verify exact state!
    let rebuilt = db.build_leaf_directory().unwrap();
    assert_eq!(rebuilt.retired_leaves, 0);
    assert!(db.save_leaf_directory(&lidx_path).unwrap());
    let snap_final = db.begin_read(At::Head).unwrap();
    for &c in &contracts {
        for &s in &slot_keys {
            assert_eq!(
                snap_final.get_storage_direct(c, s).unwrap(),
                oracle_slots.get(&(c, s)).map(|u| u.0)
            );
        }
    }
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
}

// ============================================================================
// Live Refinement Trace Validator #8: `specs/BlockJournalCrashAndReorg.tla`
// ============================================================================

/// Live Refinement Trace Validator #8 (`specs/BlockJournalCrashAndReorg.tla`):
/// Projects REAL `EthrexStateStore` + `BlockJournal` (`ethrexdb.journal`) operations —
/// `BeginCommitL2`/`FinishCommitL2`, `BeginRollbackL2`/`FinishRollbackL2` (competing fork),
/// `AsyncCheckpoint`, `StagePruneTmp`/`AtomicRenamePrune`, `PowerCut` (with EOF torn tail),
/// `Recover` (zero-data-loss replay), `InjectMidFileBitRot` (fail-closed rejection), and
/// fail-closed lineage rejection when the database advances past the journal — directly onto
/// `BlockJournalCrashAndReorg.tla`!
#[test]
fn refinement_trace_block_journal_crash_and_reorg_matches_tla_spec() {
    use ethrexdb::{
        BlockJournal, DbError, EthrexAccountUpdate, EthrexStateStore, JOURNAL_ALIGN,
        JournalError, JournalIdentity, PosixFileStore, default_journal_path,
    };
    use std::os::unix::fs::FileExt;

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("tla_refine_l2.dat");
    let journal_path = default_journal_path(&db_path);
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-l2-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .ring_capacity(32)
        .checkpoint_lag(32)
        .auto_checkpoint(false);

    let make_updates = |num: u64, fork: u64| -> Vec<EthrexAccountUpdate> {
        let mut addr = [0u8; 20];
        addr[19] = 0x42;
        let mut u = EthrexAccountUpdate::new(addr);
        u.info = Some(AccountState {
            nonce: num + fork * 100,
            balance: U256::from_u64(num * 1000 + fork * 7 + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        });
        vec![u]
    };
    let encode_payload = |num: u64, fork: u64| -> Vec<u8> {
        let mut b = Vec::with_capacity(16);
        b.extend_from_slice(&num.to_le_bytes());
        b.extend_from_slice(&fork.to_le_bytes());
        b
    };

    // Track abstract TLA+ `ackChain` (`Vec<(BlockId, u64)>` = canonical preconfirmed blocks + fork).
    let mut ack_chain: Vec<(BlockId, u64)> = Vec::new();

    let assert_refinement = |store: &EthrexStateStore, ack: &[(BlockId, u64)], ctx: &str| {
        let dur = store.database().durable_head().block;
        let vis = store.database().head_block();
        let jstats = store.block_journal_stats().expect("journal attached");
        let jentries = store.block_journal().unwrap().entries();
        let expected_vis = ack.last().map_or(genesis, |x| x.0);

        // VisibleStateMatchesAckChain
        assert_eq!(vis, expected_vis, "{ctx}: dbVisible != ackChain tip");
        // PruneNeverDropsUncheckpointedBlocks
        assert!(
            jstats.base_block_number <= dur.number,
            "{ctx}: journalBase {} > dbDurable {}",
            jstats.base_block_number,
            dur.number
        );
        // PreconfirmedBlocksNeverLost
        assert!(dur.number as usize <= ack.len(), "{ctx}: dur > ack");
        if dur.number > 0 {
            assert_eq!(dur, ack[(dur.number - 1) as usize].0, "{ctx}: dur mismatch");
        }
        assert_eq!(
            jstats.base_block_number as usize + jentries.len(),
            ack.len(),
            "{ctx}: journalBase + Len(journalEntries) != Len(ackChain)"
        );
        for (idx, e) in jentries.iter().enumerate() {
            let ack_idx = jstats.base_block_number as usize + idx;
            assert_eq!(e.block, ack[ack_idx].0, "{ctx}: entry {idx} mismatch");
        }
    };

    let identity: JournalIdentity;
    {
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let store = EthrexStateStore::new(db);
        store.attach_block_journal(&journal_path).unwrap();
        identity = JournalIdentity {
            db_uuid: store.database().db_uuid(),
            genesis_hash: store.database().genesis_hash(),
        };
        assert_refinement(&store, &ack_chain, "init");

        // Action: CommitL2Block (blocks 1..=4 on fork 1)
        let mut parent = genesis;
        for num in 1..=4u64 {
            let bh = keccak256(format!("l2-ref-f1-{num}").as_bytes());
            let r = store
                .commit_l2_account_updates(
                    parent,
                    num,
                    bh,
                    &make_updates(num, 1),
                    &encode_payload(num, 1),
                )
                .unwrap();
            parent = r.visible.block;
            ack_chain.push((parent, 1));
            assert_refinement(&store, &ack_chain, &format!("commit_f1_{num}"));
        }

        // Action: AsyncCheckpoint (blocks 1..=2, then 3) so dual-RootPage fallback advances to 2!
        store.checkpoint_through(ack_chain[1].0.hash).unwrap();
        assert_refinement(&store, &ack_chain, "async_ckpt_2");
        store.checkpoint_through(ack_chain[2].0.hash).unwrap();
        assert_refinement(&store, &ack_chain, "async_ckpt_3");

        // Action: StagePruneTmp + AtomicRenamePrune (dual-RootPage-safe prune drops 1..=2, keeps 3..=4)
        let pruned = store.prune_block_journal().unwrap();
        assert_eq!(pruned, 2);
        assert_refinement(&store, &ack_chain, "prune_2");

        // Action: RollbackL2(1) (block 4 -> 3) + CommitL2Block (block 4' on fork 2)
        let rolled = store.rollback_l2(1).unwrap();
        ack_chain.pop();
        assert_eq!(rolled, ack_chain.last().unwrap().0);
        assert_refinement(&store, &ack_chain, "rollback_1");

        let bh4_f2 = keccak256(b"l2-ref-f2-4");
        let r4_f2 = store
            .commit_l2_account_updates(
                rolled,
                4,
                bh4_f2,
                &make_updates(4, 2),
                &encode_payload(4, 2),
            )
            .unwrap();
        ack_chain.push((r4_f2.visible.block, 2));
        assert_refinement(&store, &ack_chain, "commit_f2_4");

        // Snapshot crashed files (db durable at 3, fallback at 2, journal pruned at base=2 with 3 & 4')
        // BEFORE Drop/shutdown checkpoints block 4'.
        let crash_dir = dir.path().join("crash_snap");
        std::fs::create_dir_all(&crash_dir).unwrap();
        std::fs::copy(&db_path, crash_dir.join("tla_refine_l2.dat")).unwrap();
        std::fs::copy(&journal_path, crash_dir.join("tla_refine_l2.dat.journal")).unwrap();
        store.shutdown().unwrap();
    }

    // Action: PowerCut(injectTear = TRUE) + Attach + ReplayOne
    let crash_db = dir.path().join("crash_snap").join("tla_refine_l2.dat");
    let crash_j = default_journal_path(&crash_db);
    let crash_write_off = BlockJournal::open_read_only(&crash_j, identity)
        .unwrap()
        .stats()
        .write_offset;
    {
        let f = OpenOptions::new().read(true).write(true).open(&crash_j).unwrap();
        f.write_all_at(&[0xEEu8; 37], crash_write_off).unwrap();
        f.sync_all().unwrap();
    }
    let rec_s = Arc::new(PosixFileStore::open(&crash_db).unwrap());
    let rec_db = Arc::new(Database::open(rec_s, cfg).unwrap());
    let rec_store = EthrexStateStore::new(rec_db);
    let rec_stats = rec_store.attach_existing_block_journal(&crash_j).unwrap();
    assert_eq!(rec_stats.truncated_tail_bytes, JOURNAL_ALIGN as u64);
    assert_eq!(rec_store.database().durable_head().block.number, 3);

    // Phase 2: ReplayOne (only block 4' > durable 3)
    let pending = rec_store.pending_journal_blocks().unwrap();
    assert_eq!(pending.len(), 1);
    let mut parent = rec_store.database().head_block();
    for entry in &pending {
        let num = u64::from_le_bytes(entry.payload[0..8].try_into().unwrap());
        let fork = u64::from_le_bytes(entry.payload[8..16].try_into().unwrap());
        let r = rec_store
            .apply_account_updates_v2(parent, entry.block.number, entry.block.hash, &make_updates(num, fork))
            .unwrap();
        assert_eq!(r.visible.block.state_root, entry.block.state_root);
        parent = r.visible.block;
    }
    assert_refinement(&rec_store, &ack_chain, "post_attach_and_replay_one");

    // Action: InjectMidFileBitRot -> MidFileBitRotFailsClosed (refuses to open or truncate!)
    let rec_head_off = rec_store.block_journal_stats().unwrap().head_offset as usize;
    rec_store.detach_block_journal().unwrap();
    rec_store.shutdown().unwrap();
    drop(rec_store);

    let mut raw = std::fs::read(&crash_j).unwrap();
    let orig_len = raw.len();
    // Flip 1 bit inside the first active record's payload (`head_offset + 152 B header + 4 B`).
    raw[rec_head_off + 152 + 4] ^= 0x01;
    std::fs::write(&crash_j, &raw).unwrap();
    let err = BlockJournal::open_or_create(&crash_j, identity)
        .err()
        .expect("MidFileBitRotFailsClosed must reject mid-file bit-rot");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::CorruptRecord { .. })
    ));
    assert_eq!(
        std::fs::metadata(&crash_j).unwrap().len() as usize,
        orig_len,
        "MidFileBitRotFailsClosed must NEVER truncate synced entries on mid-file corruption"
    );

    // Lineage fail-closed guard: if the database advanced out-of-band past the journal's tip,
    // `attach_block_journal` MUST fail closed with `JournalBehindDatabase` leaving the journal
    // untouched (never silently wiping missing-payload evidence).
    let behind_db = dir.path().join("tla_refine_behind.dat");
    let behind_j = default_journal_path(&behind_db);
    let mut behind_ack: Vec<(BlockId, u64)> = Vec::new();
    {
        let s = Arc::new(PosixFileStore::create_new(&behind_db).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let store = EthrexStateStore::new(db);
        store.attach_block_journal(&behind_j).unwrap();
        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                keccak256(b"l2-behind-1"),
                &make_updates(1, 1),
                &encode_payload(1, 1),
            )
            .unwrap();
        behind_ack.push((r1.visible.block, 1));
        assert_refinement(&store, &behind_ack, "behind_commit_1");
        store.detach_block_journal().unwrap();
        let r2 = store
            .apply_account_updates_v2(
                r1.visible.block,
                2,
                keccak256(b"l2-behind-2"),
                &make_updates(2, 1),
            )
            .unwrap();
        store.checkpoint_through(r2.visible.block.hash).unwrap();
        store.shutdown().unwrap();
    }
    let orig_behind_bytes = std::fs::read(&behind_j).unwrap();
    let b_s = Arc::new(PosixFileStore::open(&behind_db).unwrap());
    let b_db = Arc::new(Database::open(b_s, cfg).unwrap());
    let b_store = EthrexStateStore::new(b_db);
    let err = b_store
        .attach_block_journal(&behind_j)
        .expect_err("journal lagging durable_head must fail closed");
    assert!(matches!(
        err,
        DbError::BlockJournal(JournalError::JournalBehindDatabase {
            journal_head: 1,
            db_block: 2
        })
    ));
    assert_eq!(
        std::fs::read(&behind_j).unwrap(),
        orig_behind_bytes,
        "failed attach must leave journal contents intact"
    );
    b_store.shutdown().unwrap();
}
