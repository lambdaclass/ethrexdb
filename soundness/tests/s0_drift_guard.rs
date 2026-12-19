#![forbid(unsafe_code)]

//! S0 Un-Bypassable Model–Implementation Drift Guard (`soundness/tests/s0_drift_guard.rs`).
//!
//! Invokes the exact shared [`ethrexdb_soundness::drift_guard_core`] checkers (also exercised by
//! `soundness/tests/planted_bug_kills.rs`!) to lock:
//! 1. `soundness/tla/M58BaseDeltaReorg.tla` parity across ALL THREE `.cfg` configs
//!    (`M58BaseDeltaReorg.cfg`, `M58BaseDeltaReorgAutoSeal.cfg`, `M58BaseDeltaReorgRetireCap.cfg`):
//!    non-trivial `INVARIANT`s, `PROPERTY` definitions, `FairSpec` weak-fairness clauses, all 12
//!    `Next` actions, ALL 9 `.cfg` constants (including actual reader string identities!), and
//!    active un-ignored un-`#[cfg]`'d `#[test]` BFS & refinement functions.
//! 2. Non-trivial `INVARIANT` definitions across ALL 9 `.tla` specs / 11 `.cfg` configs.
//! 3. Production protocol ordering anchors in `src/db.rs`, `src/ring.rs` (including the
//!    `Arc::ptr_eq` stale-`.lidx` publication guard!), and `src/leaf_dir.rs`.
//! 4. Comment- and string-stripped Rust token `unsafe` audit across every `.rs` file in `src/`
//!    (outside `src/io/uring.rs`) and `soundness/`.
//! 5. Exact lockfile dependency parity for `spawned-concurrency` and `spawned-rt` between root
//!    `Cargo.lock` and `soundness/Cargo.lock`, plus roadmap & TLC count synchronization.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ethrexdb_soundness::drift_guard_core::{
    M58_AUTO_SEAL_CFG, M58_MAIN_CFG, M58_RETIRE_CAP_CFG, check_active_unignored_test,
    check_archive_primitives_protocol_anchors, check_block_journal_protocol_anchors,
    check_checkpoint_two_barrier_and_taint, check_code_slab_durability,
    check_code_slab_store_flush, check_internal_uncounted_reads, check_m58_config_matches_cfg,
    check_m58_delta_prune_and_lookup, check_m58_trace_projector_anchors, check_proof_anchor_guards,
    check_proof_row_order, check_rebase_lidx_identity_guard,
    check_reorg_parent_linkage_and_rollback_floor, check_soundness_tla_inventory,
    check_tla_basic_spec, check_tla_exact_def, check_tla_exact_param_def, check_tla_fair_spec,
    check_tla_nontrivial_def, check_tla_spec_parity, check_tla_vars_tuple_complete,
    check_upper_proof_cache, find_unsafe_keyword_tokens, parse_cfg_all_constants,
    parse_cfg_clauses, sanitize_rust_code,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("soundness/ sits directly under repo root")
        .to_path_buf()
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn extract_all_lockfile_packages(lock_src: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut lines = lock_src.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("name = \"")
            && let Some(pkg) = rest.strip_suffix('"')
        {
            for next_line in lines.by_ref() {
                let t = next_line.trim();
                if let Some(vrest) = t.strip_prefix("version = \"") {
                    out.entry(pkg.to_string())
                        .or_default()
                        .insert(vrest.trim_end_matches('"').to_string());
                    break;
                }
                if t.starts_with("[[package]]") {
                    break;
                }
            }
        }
    }
    out
}

fn extract_all_spawned_pkg_versions(lock_src: &str, label: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut seen_names = BTreeSet::new();
    let mut lines = lock_src.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("name = \"")
            && let Some(pkg) = rest.strip_suffix('"')
            && pkg.starts_with("spawned-")
        {
            assert!(
                seen_names.insert(pkg.to_string()),
                "LOCKFILE DUPLICATE PACKAGE DRIFT in {label}: multiple entries for `{pkg}`!"
            );
            for next_line in lines.by_ref() {
                let t = next_line.trim();
                if let Some(vrest) = t.strip_prefix("version = \"") {
                    out.push((pkg.to_string(), vrest.trim_end_matches('"').to_string()));
                    break;
                }
                if t.starts_with("[[package]]") {
                    break;
                }
            }
        }
    }
    out.sort();
    out
}

#[test]
fn s0_m58_tla_spec_cfg_bfs_refinement_and_constants_parity_lock() {
    let root = repo_root();
    // Audit #17 P2-4: Lock exact inventory of `soundness/tla/` so NO shadow `.tla` module
    // (e.g., `M58BaseDeltaReorgAutoSeal.tla`) can hijack TLC away from the canonical locked spec!
    let tla_dir_entries: Vec<String> = std::fs::read_dir(root.join("soundness/tla"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    check_soundness_tla_inventory(&tla_dir_entries).unwrap();
    let tla_src = std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorg.tla")).unwrap();
    let cfg_main =
        std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorg.cfg")).unwrap();
    let cfg_autoseal =
        std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorgAutoSeal.cfg")).unwrap();
    let cfg_retire =
        std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorgRetireCap.cfg")).unwrap();
    let bfs_src =
        std::fs::read_to_string(root.join("soundness/tests/m58_bfs_liveness.rs")).unwrap();
    let trace_src =
        std::fs::read_to_string(root.join("soundness/tests/m58_refinement_trace.rs")).unwrap();
    let readme_src = std::fs::read_to_string(root.join("soundness/README.md")).unwrap();

    let expected_invs = [
        "ParentChainLinkageAndFloorSafety",
        "M58BaseDeltaLookupRefinement",
        "M58DeltaDisjointAndBounded",
        "ReaderPinAndCrashDurability",
    ];
    let expected_props = [
        "DurableHeightMonotonic",
        "DurablePromotionExact",
        "SealedPrefixImmutable",
        "AlwaysEventuallyRecoveredAndDrained",
    ];
    let expected_actions = [
        "ReaderBegin",
        "ReaderEnd",
        "CommitBlock",
        "ReorgRollback",
        "ExplicitSeal",
        "AsyncCkptStart",
        "AsyncCkptComplete",
        "RebuildLidx",
        "DetachLidx",
        "CompactDetachLidx",
        "PowerCut",
        "Recover",
    ];

    for cfg in [&cfg_main, &cfg_autoseal, &cfg_retire] {
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &tla_src,
            cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .unwrap();
        // Lock COMPLETE layout-preserving `Spec` & `FairSpec` + exact `SPECIFICATION FairSpec`!
        check_tla_fair_spec(
            &tla_src,
            cfg,
            r#"Init /\ [][Next]_vars"#,
            r#"
    Spec
    /\ \A r \in Readers : WF_vars(ReaderEnd(r))
    /\ WF_vars(Recover)
    /\ WF_vars(AsyncCkptStart)
    /\ WF_vars(AsyncCkptComplete)
"#,
        )
        .unwrap();
    }

    // Lock COMPLETE layout-preserving definitions (line breaks + exact relative column indentation!)
    // of ALL 4 safety invariants, helper operators, & both temporal/action properties!
    check_tla_exact_def(
        &tla_src,
        "ParentChainLinkageAndFloorSafety",
        r#"
    /\ ckptInFlight <= rollbackFloor
    /\ rollbackFloor <= Len(ring)
    /\ Len(ring) <= RingCap
    /\ (Len(ring) > 0 =>
          /\ ring[1].parentNum = durableNum
          /\ ring[1].parentHash = durableHash
          /\ ring[1].num = durableNum + 1)
    /\ \A i \in 1..Len(ring) :
          /\ ring[i].num = ring[i].parentNum + 1
          /\ ring[i].hash.num = ring[i].num
          /\ (i > 1 =>
                /\ ring[i].parentNum = ring[i - 1].num
                /\ ring[i].parentHash = ring[i - 1].hash)
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "M58BaseDeltaLookupRefinement",
        r#"
    /\ LET headOvPres == [b \in Buckets |-> OverlayHas(ring, b)]
           headOvVals == [b \in Buckets |-> IF OverlayHas(ring, b) THEN OverlayLookupVal(ring, b) ELSE 0]
       IN SnapshotM58Safe(
            lidxAttached, lidxSnapGen, lidxBoundGen, baseDir, retired, delta,
            diskGen, livePid, headOvPres, headOvVals, logicalDurable, HeadLogical)
    /\ \A r \in Readers :
         readerState[r].active =>
           SnapshotM58Safe(
             readerState[r].snapLidxAttached,
             readerState[r].snapLidxSnapGen,
             readerState[r].snapLidxBoundGen,
             readerState[r].snapBaseDir,
             readerState[r].snapRetired,
             readerState[r].snapDelta,
             readerState[r].snapGen,
             readerState[r].snapPid,
             readerState[r].snapOvPresent,
             readerState[r].snapOvVal,
             readerState[r].snapLogicalDurable,
             readerState[r].snapLogicalHead)
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "M58DeltaDisjointAndBounded",
        r#"
    lidxAttached =>
      /\ lidxBoundGen = diskGen
      /\ lidxSnapGen <= lidxBoundGen
      /\ Cardinality(retired) <= MaxRetired
      /\ Cardinality(DeltaActiveBuckets(delta)) <= MaxDeltaSpans
      /\ \A b \in Buckets :
           (baseDir[b].pid # livePid[b] \/ diskPage[baseDir[b].pid].birthGen # baseDir[b].birthGen) =>
             (baseDir[b].pid \in retired)
      /\ \A b \in Buckets :
           delta[b].present =>
             /\ delta[b].pid = livePid[b]
             /\ diskPage[delta[b].pid].birthGen = delta[b].birthGen
             /\ delta[b].birthGen > lidxSnapGen
             /\ delta[b].birthGen <= lidxBoundGen
             /\ (baseDir[b].pid \in retired)
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "ReaderPinAndCrashDurability",
        r#"
    /\ \A b \in Buckets : diskPage[livePid[b]].birthGen <= diskGen
    /\ \A r \in Readers :
         readerState[r].active =>
           \A b \in Buckets : diskPage[readerState[r].snapPid[b]].birthGen <= readerState[r].snapGen
    /\ (crashed => ~lidxAttached /\ Len(ring) = 0 /\ rollbackFloor = 0 /\ ckptInFlight = 0)
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "M58LookupOutcome",
        &[
            "attached",
            "bSnapGen",
            "bBoundGen",
            "bDir",
            "retSet",
            "dOv",
            "snapGen",
            "pids",
            "expDurableVal",
            "b",
        ],
        r#"
    IF ~attached \/ bBoundGen # snapGen
    THEN "Fallback"
    ELSE IF bDir[b].birthGen <= bSnapGen /\ bDir[b].pid \notin retSet
         THEN IF pids[b] = bDir[b].pid
                 /\ diskPage[bDir[b].pid].birthGen = bDir[b].birthGen
                 /\ diskPage[bDir[b].pid].val = expDurableVal[b]
              THEN "ExactBaseHit"
              ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"
         ELSE IF dOv[b].present /\ dOv[b].birthGen <= bBoundGen
              THEN IF pids[b] = dOv[b].pid
                      /\ diskPage[dOv[b].pid].birthGen = dOv[b].birthGen
                      /\ diskPage[dOv[b].pid].val = expDurableVal[b]
                   THEN "ExactDeltaHit"
                   ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"
              ELSE "Fallback"
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "SnapshotM58Safe",
        &[
            "attached",
            "bSnapGen",
            "bBoundGen",
            "bDir",
            "retSet",
            "dOv",
            "snapGen",
            "pids",
            "ovPres",
            "ovVals",
            "expDurable",
            "expHead",
        ],
        r#"
    /\ (attached => bBoundGen = snapGen /\ bSnapGen <= bBoundGen)
    /\ LET physVals == [b \in Buckets |-> diskPage[pids[b]].val]
       IN \A b \in Buckets :
            /\ diskPage[pids[b]].birthGen <= snapGen
            /\ physVals[b] = expDurable[b]
            /\ FoldedOverlayVal(physVals, ovPres, ovVals, b) = expHead[b]
            /\ M58LookupOutcome(attached, bSnapGen, bBoundGen, bDir, retSet, dOv, snapGen, pids, expDurable, b)
                 \in {"Fallback", "ExactBaseHit", "ExactDeltaHit"}
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "HeadLogical",
        "IF Len(ring) = 0 THEN logicalDurable ELSE ring[Len(ring)].logicalAfter",
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "OverlayHas",
        &["ovSeq", "b"],
        "\\E i \\in 1..Len(ovSeq) : ovSeq[i].bucket = b",
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "OverlayLookupVal",
        &["ovSeq", "b"],
        r#"
    LET lastIdx == CHOOSE i \in 1..Len(ovSeq) :
                     ovSeq[i].bucket = b /\
                     \A j \in 1..Len(ovSeq) : (ovSeq[j].bucket = b => j <= i)
    IN ovSeq[lastIdx].val
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "FoldedOverlayVal",
        &["baseVals", "ovPresent", "ovVal", "b"],
        "IF ovPresent[b] THEN ovVal[b] ELSE baseVals[b]",
    )
    .unwrap();
    check_tla_exact_param_def(
        &tla_src,
        "DeltaActiveBuckets",
        &["d"],
        "{ b \\in Buckets : d[b].present }",
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "Next",
        r#"
    \/ \E r \in Readers : ReaderBegin(r) \/ ReaderEnd(r)
    \/ \E b \in Buckets, v \in {0, 2}, f \in Forks : CommitBlock(b, v, f)
    \/ \E d \in 1..RingCap : ReorgRollback(d)
    \/ \E s \in 1..RingCap : ExplicitSeal(s)
    \/ AsyncCkptStart
    \/ AsyncCkptComplete
    \/ RebuildLidx
    \/ DetachLidx
    \/ CompactDetachLidx
    \/ PowerCut
    \/ Recover
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "DurableHeightMonotonic",
        "[][durableNum' >= durableNum]_vars",
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "DurablePromotionExact",
        r#"
    [][ /\ (durableNum' = durableNum =>
              /\ durableHash' = durableHash
              /\ logicalDurable' = logicalDurable)
        /\ (durableNum' # durableNum =>
              /\ ckptInFlight > 0
              /\ ckptInFlight <= Len(ring)
              /\ durableNum' = ring[ckptInFlight].num
              /\ durableHash' = ring[ckptInFlight].hash
              /\ logicalDurable' = ring[ckptInFlight].logicalAfter
              /\ ring' = SubSeq(ring, ckptInFlight + 1, Len(ring))
              /\ rollbackFloor' = rollbackFloor - ckptInFlight
              /\ ckptInFlight' = 0) ]_vars
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "SealedPrefixImmutable",
        r#"
    [][ (durableNum' = durableNum /\ ~crashed') =>
          /\ rollbackFloor' >= rollbackFloor
          /\ (ckptInFlight > 0 => ckptInFlight' = ckptInFlight)
          /\ Len(ring') >= rollbackFloor
          /\ \A i \in 1..(IF Len(ring) <= Len(ring') THEN Len(ring) ELSE Len(ring')) :
                ring'[i] = ring[i] ]_vars
"#,
    )
    .unwrap();
    check_tla_exact_def(
        &tla_src,
        "AlwaysEventuallyRecoveredAndDrained",
        "[]<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
    )
    .unwrap();

    // Verify active, un-ignored, un-`#[cfg]`'d BFS (ALL 3 configs!) & refinement tests exist!
    check_active_unignored_test(
        &bfs_src,
        "tla_exhaustive_bfs_m58_base_delta_reorg",
        &[
            "run_m58_bfs(&M58_MAIN_CFG,",
            "1_576_341",
            "8_138_326",
            "skipped_cap_inserts",
            "concurrent_lidx_detach_during_ckpt",
            "compact_with_sealed_backlog",
            "attached_lidx_refreshes",
        ],
        "soundness/tests/m58_bfs_liveness.rs",
    )
    .unwrap();
    check_active_unignored_test(
        &bfs_src,
        "tla_exhaustive_bfs_m58_base_delta_reorg_auto_seal",
        &[
            "run_m58_bfs(&M58_AUTO_SEAL_CFG,",
            "1_072_325",
            "5_094_150",
            "auto_seal_transitions",
        ],
        "soundness/tests/m58_bfs_liveness.rs",
    )
    .unwrap();
    check_active_unignored_test(
        &bfs_src,
        "tla_exhaustive_bfs_m58_base_delta_reorg_retire_cap",
        &[
            "run_m58_bfs(&M58_RETIRE_CAP_CFG,",
            "1_366_229",
            "7_048_358",
            "retire_cap_detachments",
        ],
        "soundness/tests/m58_bfs_liveness.rs",
    )
    .unwrap();
    check_active_unignored_test(
        &trace_src,
        "refinement_trace_m58_base_delta_reorg_matches_tla_spec",
        &[
            "check_next_step",
            "project_real_db_state",
            "project_crashed_media_state",
            "set_soundness_post_precompute_lidx_hook",
            "crash_drop_all_unsynced",
        ],
        "soundness/tests/m58_refinement_trace.rs",
    )
    .unwrap();
    check_active_unignored_test(
        &trace_src,
        "m58_disk_backed_recovery_matching_and_stale_lidx_sidecar",
        &[
            "PosixFileStore",
            "save_leaf_directory",
            "check_recover_with_optional_lidx_sidecar",
        ],
        "soundness/tests/m58_refinement_trace.rs",
    )
    .unwrap();
    check_m58_trace_projector_anchors(&trace_src).unwrap();

    // Direct COMPILED `M58Config` vs `.cfg` constant parity across ALL 3 `.cfg` files (immune
    // to comments, `#[cfg(any())]`, shadowed local structs, or inline `CONSTANT` overrides)!
    let bfs_sanitized = sanitize_rust_code(&bfs_src);
    assert!(
        !bfs_sanitized.contains("#[cfg"),
        "soundness/tests/m58_bfs_liveness.rs must not contain conditional #[cfg] attributes"
    );
    assert!(
        !bfs_sanitized.contains("struct M58Config") && !bfs_sanitized.contains("M58Config {"),
        "soundness/tests/m58_bfs_liveness.rs must use shared compiled M58_*_CFG constants directly"
    );
    check_m58_config_matches_cfg(&cfg_main, "M58BaseDeltaReorg.cfg", &M58_MAIN_CFG).unwrap();
    check_m58_config_matches_cfg(
        &cfg_autoseal,
        "M58BaseDeltaReorgAutoSeal.cfg",
        &M58_AUTO_SEAL_CFG,
    )
    .unwrap();
    check_m58_config_matches_cfg(
        &cfg_retire,
        "M58BaseDeltaReorgRetireCap.cfg",
        &M58_RETIRE_CAP_CFG,
    )
    .unwrap();

    for name in expected_invs.iter().chain(expected_props.iter()) {
        assert!(
            readme_src.contains(name),
            "soundness/README.md missing `{name}`"
        );
    }
}

#[test]
fn s0_all_specs_nontrivial_invariants_lock() {
    let root = repo_root();
    let mut cfg_count = 0usize;
    let mut total_invs = 0usize;
    for dir_rel in ["specs", "soundness/tla"] {
        let dir = root.join(dir_rel);
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("cfg") {
                cfg_count += 1;
                let stem = path.file_stem().unwrap().to_str().unwrap();
                let tla_path = if dir.join(format!("{stem}.tla")).is_file() {
                    dir.join(format!("{stem}.tla"))
                } else if stem == "M58BaseDeltaReorgAutoSeal"
                    || stem == "M58BaseDeltaReorgRetireCap"
                {
                    dir.join("M58BaseDeltaReorg.tla")
                } else {
                    panic!("no matching .tla module for {dir_rel}/{stem}.cfg");
                };
                let tla_src = std::fs::read_to_string(&tla_path).unwrap();
                check_tla_vars_tuple_complete(&tla_src).unwrap_or_else(|e| {
                    panic!("incomplete `vars` tuple in {}: {e}", tla_path.display())
                });
                let cfg_src = std::fs::read_to_string(&path).unwrap();
                parse_cfg_all_constants(&cfg_src).unwrap_or_else(|e| {
                    panic!("invalid/overridden CONSTANTS in {}: {e}", path.display())
                });
                let (invs, props) = parse_cfg_clauses(&cfg_src);
                assert!(!invs.is_empty(), "{dir_rel}/{stem}.cfg declares 0 invariants");
                for inv in &invs {
                    total_invs += 1;
                    check_tla_nontrivial_def(&tla_src, inv).unwrap();
                }
                for prop in &props {
                    check_tla_nontrivial_def(&tla_src, prop).unwrap();
                }
            }
        }
    }
    assert_eq!(
        cfg_count, 11,
        "expected exactly 11 TLC .cfg files across 9 specs"
    );
    assert_eq!(
        total_invs, 48,
        "expected exactly 48 non-trivial safety invariant entries across 11 .cfg files"
    );

    // Exact layout-preserving locks for ALL 38 invariants & temporal properties across ALL 8
    // legacy `specs/*.tla` modules (closing unused-LET / vacuous-tautology weakenings across
    // 100% of all 9/9 TLA+ specs in the entire repository!).
    let legacy_locks: &[(&str, &[(&str, &str)])] = &[
        (
            "AsyncCheckpointAndReorg",
            &[
                (
                    "RollbackFloorSafety",
                    r#"
    /\ rollbackFloor <= tip
    /\ tip <= RingCap
"#,
                ),
                ("InFlightBoundedByFloor", "inFlightCount <= rollbackFloor"),
                (
                    "CleanShutdownNoStrandedWork",
                    "stoppedClean => rollbackFloor = 0",
                ),
            ],
        ),
        (
            "BlockJournalCrashAndReorg",
            &[
                (
                    "PreconfirmedBlocksNeverLost",
                    r#"
    LET safeLen == IF pendingOp = "Rollback" THEN Len(ackChain) - pendingVal ELSE Len(ackChain)
        rec == dbDurable \o SubSeq(journalEntries, Len(dbDurable) - journalBase + 1, Len(journalEntries))
    IN /\ journalBase <= Len(dbDurable)
       /\ Len(dbDurable) <= journalBase + Len(journalEntries)
       /\ Len(rec) >= safeLen
       /\ (\A i \in 1..safeLen : rec[i] = ackChain[i])
       /\ (ambiguousCommit > 0 =>
             /\ Len(rec) = Len(ackChain) + 1
             /\ rec[Len(rec)] = ambiguousCommit)
       /\ ((~crashed /\ pendingOp = "None" /\ ambiguousCommit = 0) =>
             /\ journalBase + Len(journalEntries) = Len(ackChain)
             /\ (\A i \in 1..Len(journalEntries) : journalEntries[i] = ackChain[journalBase + i]))
"#,
                ),
                (
                    "DurableJournalOverlapExact",
                    r#"
    /\ journalBase <= Len(dbDurable)
    /\ Len(dbDurable) <= journalBase + Len(journalEntries)
    /\ (\A i \in 1..(Len(dbDurable) - journalBase) : journalEntries[i] = dbDurable[journalBase + i])
"#,
                ),
                (
                    "VisibleStateMatchesAckChain",
                    r#"
    (~crashed /\ pendingOp = "None") =>
        /\ ~tornTail
        /\ corruptIdx = 0
        /\ Len(dbVisible) <= Len(ackChain)
        /\ (\A i \in 1..Len(dbVisible) : dbVisible[i] = ackChain[i])
        /\ ((Len(dbVisible) = journalBase + Len(journalEntries)) =>
              /\ dbVisible = ackChain
              /\ ambiguousCommit = 0)
"#,
                ),
                (
                    "PruneNeverDropsUncheckpointedBlocks",
                    r#"
    /\ journalBase <= Len(dbDurable)
    /\ (pendingSbBase >= 0 => (pendingSbBase > journalBase /\ pendingSbBase <= Len(dbDurable)))
"#,
                ),
                (
                    "MidFileBitRotFailsClosed",
                    r#"
    corruptIdx > 0 =>
        /\ crashed
        /\ corruptIdx < Len(journalEntries)
        /\ journalBase + Len(journalEntries) = Len(ackChain) + (IF ambiguousCommit > 0 THEN 1 ELSE 0)
"#,
                ),
                (
                    "RingNeverOverwritesLiveEntries",
                    r#"
    /\ headSlot \in 0..(RingSlots - 1)
    /\ writeSlot \in 0..(RingSlots - 1)
    /\ (~ringWrapped => headSlot <= writeSlot)
    /\ (ringWrapped => writeSlot < headSlot)
    /\ Len(entrySlots) = Len(journalEntries)
    /\ (\A i \in 1..Len(entrySlots) :
          /\ entrySlots[i] \in 0..(RingSlots - 1)
          /\ IF ~ringWrapped
             THEN entrySlots[i] >= headSlot /\ entrySlots[i] < writeSlot
             ELSE (entrySlots[i] >= headSlot \/ entrySlots[i] < writeSlot))
    /\ (\A i, j \in 1..Len(entrySlots) :
          i < j => entrySlots[i] # entrySlots[j])
"#,
                ),
            ],
        ),
        (
            "CodeSlabCrashRecovery",
            &[
                ("SyncedCodesNeverLost", "durableCount >= syncedWatermark"),
                (
                    "CidxBindingSoundness",
                    r#"
    (cidxValid /\ ~tornTail /\ cidxBoundCount = durableCount + pendingCount) =>
        (cidxBoundCount >= syncedWatermark /\ cidxBoundCount <= MaxCodes)
"#,
                ),
                (
                    "RecoveryPrefixLinearizable",
                    "~crashed => (~tornTail /\\ durableCount >= syncedWatermark)",
                ),
                (
                    "CleanSkipOnlyWhenSyncedAndClean",
                    r#"
    (~crashed /\ ~tainted /\ ~dirty) =>
        /\ cidxBoundCount = durableCount + pendingCount
        /\ (syncedSinceOpen => pendingCount = 0)
"#,
                ),
                (
                    "TaintedNeverPublishesCidx",
                    r#"
    tainted =>
        /\ tmpCidxCount = -1
        /\ (syncedSinceOpen => cidxBoundCount <= durableCount)
"#,
                ),
                (
                    "LostPagesStayClosed",
                    r#"
    pagesLost =>
        /\ taintMarked
        /\ (~crashed => tainted)
"#,
                ),
                (
                    "RefusalIsExplained",
                    r#"
    openRefused =>
        /\ crashed
        /\ (taintMarked \/ (cidxValid /\ cidxBoundCount > durableCount))
"#,
                ),
                (
                    "OpenNeverBelowWatermark",
                    r#"
    [][(crashed /\ ~crashed') => ~(cidxValid /\ cidxBoundCount > durableCount + pendingCount)]_vars
"#,
                ),
            ],
        ),
        (
            "CompactionAndTailTruncate",
            &[
                (
                    "TruncateNeverClipsValidRoot",
                    r#"
    \A s \in 0..1 :
        durableRoot[s].valid =>
            /\ durableRoot[s].nextId <= filePages
            /\ \A p \in durableRoot[s].tree : p < filePages
"#,
                ),
                (
                    "TruncateNeverClipsLiveReader",
                    r#"
    \A r \in Readers :
        readerPin[r] >= 0 =>
            \A p \in readerPages[r] : p < filePages
"#,
                ),
                (
                    "CompactionPreservesCardinality",
                    r#"
    \A s \in 0..1 :
        durableRoot[s].valid => Cardinality(durableRoot[s].tree) = 2
"#,
                ),
            ],
        ),
        (
            "DoubleRootAndEpochAlloc",
            &[
                (
                    "AtLeastOneValidRoot",
                    "durableRoot[0].valid \\/ durableRoot[1].valid",
                ),
                (
                    "CrashRecoverability",
                    "\\A s \\in 0..1 : durableRoot[s].valid => durableRoot[s].tree \\subseteq durablePages",
                ),
                (
                    "ReaderPinSafety",
                    r#"
    \A r \in Readers :
        readerPin[r] >= 0 =>
            /\ (readerPages[r] \cap freeSet) = {}
            /\ (readerPages[r] \cap stagedNewPages) = {}
"#,
                ),
                (
                    "NoPrematurePageReuse",
                    r#"
    /\ (durableRoot[ActiveSlot].tree \cap freeSet) = {}
    /\ (durableRoot[ActiveSlot].tree \cap stagedNewPages) = {}
    /\ (phase # "Crashed" /\ durableRoot[AltSlot].valid) =>
        (durableRoot[AltSlot].tree \cap stagedNewPages) = {}
"#,
                ),
                (
                    "ZeroPageLeaks",
                    r#"
    phase = "Idle" =>
        LET tree == durableRoot[ActiveSlot].tree
            qset == QuarantinedSet
            universe == { p \in PageIds : p < nextId }
        IN /\ (tree \cup freeSet \cup qset) = universe
           /\ (tree \cap freeSet) = {}
           /\ (tree \cap qset) = {}
           /\ (freeSet \cap qset) = {}
"#,
                ),
            ],
        ),
        (
            "FormatV4DualTreeCommit",
            &[
                (
                    "AtLeastOneValidRoot",
                    "durableRoot[0].valid \\/ durableRoot[1].valid",
                ),
                (
                    "DualTreeDisjointness",
                    r#"
    \A s \in Slots :
        durableRoot[s].valid => (durableRoot[s].physTree \cap durableRoot[s].merkleTree = {})
"#,
                ),
                (
                    "DualTreeCrashRecoverable",
                    r#"
    \A s \in Slots :
        durableRoot[s].valid =>
            ((durableRoot[s].physTree \cup durableRoot[s].merkleTree) \subseteq durablePages)
"#,
                ),
                (
                    "ReaderPinSafety",
                    r#"
    \A r \in Readers :
        readerPin[r] >= 0 =>
            /\ readerPages[r] \cap freeSet = {}
            /\ readerPages[r] \cap (stagedPhys \cup stagedMerkle) = {}
"#,
                ),
                (
                    "DualTreeZeroLeaks",
                    r#"
    phase = "Idle" =>
        LET active == durableRoot[ActiveSlot(curGen)]
            live   == active.physTree \cup active.merkleTree
            q      == Quarantined
        IN /\ live \cap freeSet = {}
           /\ live \cap q = {}
           /\ freeSet \cap q = {}
           /\ (live \cup freeSet \cup q) = Universe(nextId)
"#,
                ),
            ],
        ),
        (
            "LeafDirAndHotBucketCoherence",
            &[
                (
                    "LiveLeafInteriorTheorem",
                    r#"
    /\ SnapshotLidxSafe(lidxAttached, lidxSnapGen, lidxBoundRoot, lidxDir, retired, diskGen, livePid)
    /\ \A r \in Readers :
         readerState[r].active =>
           SnapshotLidxSafe(
             readerState[r].snapLidxAttached,
             readerState[r].snapLidxSnapGen,
             readerState[r].snapLidxBoundRoot,
             readerState[r].snapLidxDir,
             readerState[r].snapRetired,
             readerState[r].snapGen,
             readerState[r].snapPid)
"#,
                ),
                (
                    "NoStaleHotBucketCacheAuth",
                    r#"
    /\ \A b \in Buckets :
         LET pg == diskPage[livePid[b]]
         IN /\ pg.rowGen <= diskOwnerGen
            /\ (ovWiped => pg.rowGen < ovOwnerGen)
    /\ \A b \in Buckets :
         CacheHitAccepted(diskGen, diskOwnerGen, b) =>
           cacheEntry[b].val = CanonicalVal(livePid[b], diskOwnerGen)
    /\ \A r \in Readers :
         readerState[r].active =>
           \A b \in Buckets :
             CacheHitAccepted(readerState[r].snapGen, readerState[r].snapOwnerGen, b) =>
               cacheEntry[b].val = CanonicalVal(readerState[r].snapPid[b], readerState[r].snapOwnerGen)
"#,
                ),
                (
                    "LidxIdentityBindingSoundness",
                    r#"
    lidxAttached =>
      /\ lidxBoundRoot = diskGen
      /\ lidxSnapGen <= diskGen
      /\ Cardinality(retired) <= MaxRetired
      /\ \A b \in Buckets :
           (lidxDir[b].pid # livePid[b] \/ diskPage[lidxDir[b].pid].birthGen # lidxDir[b].birthGen) =>
             (lidxDir[b].pid \in retired)
"#,
                ),
                (
                    "CompactionDetachesLidxSafely",
                    r#"
    /\ \A b \in Buckets : diskPage[livePid[b]].birthGen <= diskGen
    /\ (lidxAttached =>
          \A b \in Buckets :
            (diskPage[livePid[b]].birthGen > lidxSnapGen) => (lidxDir[b].pid \in retired))
    /\ (crashed => ~lidxAttached)
"#,
                ),
                (
                    "AlwaysEventuallyQuiescent",
                    "[]<>(~crashed /\\ ckptPhase = \"Idle\" /\\ cacheSeqlock = 2 * diskGen)",
                ),
            ],
        ),
        (
            "StorageFilterAndWipeCoherence",
            &[
                (
                    "ZeroFalseNegatives",
                    "\\A s \\in Slots : DiskLogicalVal(s) > 0 => s \\in filterBits",
                ),
                (
                    "WipeGenerationMonotonicity",
                    r#"
    \A s \in Slots :
        (diskSlots[s].gen > 0) => (diskSlots[s].gen <= diskOwnerGen)
"#,
                ),
                (
                    "RowCacheSeqlockSoundness",
                    r#"
    (rowSeqlock = 2 * diskGen) =>
        \A s \in Slots :
            (rowCachedGen[s] = diskOwnerGen) => (rowCachedVal[s] = DiskLogicalVal(s))
"#,
                ),
            ],
        ),
    ];

    for (module, locked_defs) in legacy_locks {
        let tla_src = std::fs::read_to_string(root.join(format!("specs/{module}.tla"))).unwrap();
        let cfg_src = std::fs::read_to_string(root.join(format!("specs/{module}.cfg"))).unwrap();
        let (invs, props) = parse_cfg_clauses(&cfg_src);
        let cfg_all: BTreeSet<String> = invs.into_iter().chain(props).collect();
        let lock_all: BTreeSet<String> = locked_defs.iter().map(|(k, _)| (*k).to_string()).collect();
        assert_eq!(
            lock_all, cfg_all,
            "legacy exact-definition lock table drift for specs/{module}.cfg"
        );
        for (op_name, expected_body) in *locked_defs {
            check_tla_exact_def(&tla_src, op_name, expected_body).unwrap();
        }
        if *module != "LeafDirAndHotBucketCoherence" {
            check_tla_basic_spec(&tla_src, &cfg_src, r#"Init /\ [][Next]_vars"#).unwrap();
        }
    }

    // Lock ALL transitive helper operators invoked by the 27 legacy invariants/properties across
    // all 7 `specs/*.tla` modules (prevents vacuous helper mutations such as `SnapshotLidxSafe == TRUE`
    // or `CacheHitAccepted == FALSE`!).
    let dr_tla = std::fs::read_to_string(root.join("specs/DoubleRootAndEpochAlloc.tla")).unwrap();
    for (op, expected) in [
        ("ActiveSlot", "curGen % 2"),
        ("AltSlot", "(curGen + 1) % 2"),
        ("QuarantinedSet", "{ p \\in PageIds : quarantine[p] > 0 }"),
        ("PageIds", "2..MaxPages"),
    ] {
        check_tla_exact_def(&dr_tla, op, expected).unwrap();
    }

    let fv4_tla = std::fs::read_to_string(root.join("specs/FormatV4DualTreeCommit.tla")).unwrap();
    for (op, expected) in [
        ("PageIds", "2..MaxPages"),
        ("Slots", "{0, 1}"),
        ("Readers", "{1, 2}"),
        ("Quarantined", "{p \\in PageIds : quarantine[p] > 0}"),
    ] {
        check_tla_exact_def(&fv4_tla, op, expected).unwrap();
    }
    check_tla_exact_param_def(&fv4_tla, "ActiveSlot", &["g"], "g % 2").unwrap();
    check_tla_exact_param_def(&fv4_tla, "Universe", &["n"], "{p \\in PageIds : p < n}").unwrap();

    let ldh_tla =
        std::fs::read_to_string(root.join("specs/LeafDirAndHotBucketCoherence.tla")).unwrap();
    let ldh_cfg =
        std::fs::read_to_string(root.join("specs/LeafDirAndHotBucketCoherence.cfg")).unwrap();
    check_tla_fair_spec(
        &ldh_tla,
        &ldh_cfg,
        r#"Init /\ [][Next]_vars"#,
        r#"
    Spec
    /\ WF_vars(CkptAdvanceCache)
    /\ WF_vars(CkptPublishDisk)
    /\ WF_vars(Recover)
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &ldh_tla,
        "SnapshotLidxSafe",
        &[
            "attached",
            "lSnapGen",
            "boundRoot",
            "dir",
            "retSet",
            "snapGen",
            "pids",
        ],
        r#"
    /\ (attached => boundRoot = snapGen)
    /\ \A b \in Buckets :
         /\ diskPage[pids[b]].birthGen <= snapGen
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, FALSE) = "Fallback"
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, TRUE) \in {"Fallback", "ExactLiveLeaf"}
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &ldh_tla,
        "LidxLookupOutcome",
        &[
            "attached",
            "lSnapGen",
            "boundRoot",
            "dir",
            "retSet",
            "snapGen",
            "pids",
            "b",
            "isInterior",
        ],
        r#"
    IF ~attached \/ boundRoot # snapGen \/ (dir[b].pid \in retSet) \/ ~isInterior
    THEN "Fallback"
    ELSE IF pids[b] = dir[b].pid
            /\ diskPage[dir[b].pid].birthGen = dir[b].birthGen
            /\ dir[b].birthGen <= lSnapGen
         THEN "ExactLiveLeaf"
         ELSE "UNSOUND_STALE_OR_RECYCLED_LEAF"
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &ldh_tla,
        "CacheHitAccepted",
        &["snapGen", "snapOwnerGen", "b"],
        r#"
    /\ (cacheSeqlock % 2 = 0)
    /\ cacheEntry[b].present
    /\ cacheEntry[b].ownerGen = snapOwnerGen
    /\ LET cacheGen == cacheSeqlock \div 2
       IN \/ (snapGen = cacheGen)
          \/ (snapGen + 1 = cacheGen
              /\ prevEpochValidFor = snapGen
              /\ ~prevEpochWiped
              /\ b \notin prevEpochDirty)
"#,
    )
    .unwrap();
    check_tla_exact_param_def(
        &ldh_tla,
        "CanonicalVal",
        &["p", "ownerGen"],
        "IF diskPage[p].rowGen = ownerGen THEN diskPage[p].val ELSE 0",
    )
    .unwrap();

    let sflt_tla =
        std::fs::read_to_string(root.join("specs/StorageFilterAndWipeCoherence.tla")).unwrap();
    check_tla_exact_param_def(
        &sflt_tla,
        "DiskLogicalVal",
        &["s"],
        "IF diskSlots[s].gen = diskOwnerGen THEN diskSlots[s].val ELSE 0",
    )
    .unwrap();
}

#[test]
fn s0_production_protocol_anchors_lock() {
    let root = repo_root();
    let db_src = std::fs::read_to_string(root.join("src/db.rs")).unwrap();
    let ring_src = std::fs::read_to_string(root.join("src/ring.rs")).unwrap();
    let leaf_src = std::fs::read_to_string(root.join("src/leaf_dir.rs")).unwrap();
    let adapter_src = std::fs::read_to_string(root.join("src/ethrex_adapter.rs")).unwrap();
    let bj_src = std::fs::read_to_string(root.join("src/block_journal.rs")).unwrap();
    let code_slab_src = std::fs::read_to_string(root.join("src/code_slab.rs")).unwrap();
    let archive_tests_src =
        std::fs::read_to_string(root.join("tests/archive_primitives.rs")).unwrap();

    check_checkpoint_two_barrier_and_taint(&db_src).unwrap();
    check_reorg_parent_linkage_and_rollback_floor(&db_src, &ring_src).unwrap();
    check_m58_delta_prune_and_lookup(&leaf_src).unwrap();
    check_rebase_lidx_identity_guard(&ring_src).unwrap();
    check_internal_uncounted_reads(&db_src, &adapter_src).unwrap();
    check_block_journal_protocol_anchors(&bj_src, &adapter_src).unwrap();
    let taint_src = std::fs::read_to_string(root.join("src/code_slab/taint.rs")).unwrap();
    check_code_slab_durability(&code_slab_src, &taint_src).unwrap();
    check_code_slab_store_flush(&adapter_src).unwrap();
    let proofs_src = std::fs::read_to_string(root.join("src/db/proofs.rs")).unwrap();
    let merkle_src = std::fs::read_to_string(root.join("src/merkle_v2.rs")).unwrap();
    check_proof_anchor_guards(&db_src, &proofs_src, &merkle_src).unwrap();
    let cache_src = std::fs::read_to_string(root.join("src/db/upper_cache.rs")).unwrap();
    check_upper_proof_cache(&db_src, &cache_src).unwrap();
    check_proof_row_order(&db_src, &merkle_src).unwrap();
    check_archive_primitives_protocol_anchors(&db_src, &code_slab_src).unwrap();

    for test_fn in [
        "v6_prefix_scans_and_anchor_extraction_match_ground_truth_across_durable_overlays_and_wipes",
        "code_slab_visit_all_streams_verified_bytecodes",
        "code_slab_visit_all_rejects_corrupt_crc_hash_duplicate_and_truncation",
        "v6_inline_storage_nested_split_routing_multi_overlay_and_non_v6_guard",
        "v6_prefix_scans_exhaustive_lengths_and_sflt_lidx_equivalence",
        "code_slab_visit_all_concurrent_append_reentrancy_and_stale_cidx",
        "v6_merkle_anchors_reopen_cold_cache_and_routed_equivalence",
    ] {
        check_active_unignored_test(
            &archive_tests_src,
            test_fn,
            &[],
            "tests/archive_primitives.rs",
        )
        .unwrap();
    }
}

#[test]
fn s0_ast_token_unsafe_boundary_audit() {
    let root = repo_root();
    let mut rs_files = Vec::new();
    collect_rs_files(&root.join("src"), &mut rs_files);
    assert!(!rs_files.is_empty());

    let allowed = root.join("src/io/uring.rs");
    for file in rs_files {
        if file == allowed {
            continue;
        }
        let src = std::fs::read_to_string(&file).unwrap();
        let hits = find_unsafe_keyword_tokens(&src);
        assert!(
            hits.is_empty(),
            "UNSAFE BOUNDARY VIOLATION: found `unsafe` keyword token(s) in {} at lines {hits:?}!",
            file.display()
        );
    }

    let mut s0_files = Vec::new();
    collect_rs_files(&root.join("soundness/src"), &mut s0_files);
    collect_rs_files(&root.join("soundness/tests"), &mut s0_files);
    for file in s0_files {
        let src = std::fs::read_to_string(&file).unwrap();
        let hits = find_unsafe_keyword_tokens(&src);
        assert!(
            hits.is_empty(),
            "UNSAFE BOUNDARY VIOLATION in soundness/: {} at lines {hits:?}!",
            file.display()
        );
    }
}

#[test]
fn s0_workspace_lockfile_and_roadmap_sync_guard() {
    let root = repo_root();
    for rel in [
        "soundness/Cargo.toml",
        "soundness/Cargo.lock",
        "soundness/README.md",
        "soundness/ROADMAP.md",
        "soundness/verify.sh",
        "soundness/tla/M58BaseDeltaReorg.tla",
        "soundness/tla/M58BaseDeltaReorg.cfg",
        "soundness/tla/M58BaseDeltaReorgAutoSeal.cfg",
        "soundness/tla/M58BaseDeltaReorgRetireCap.cfg",
        "soundness/tla_refinement/README.md",
        "soundness/planted/README.md",
        "soundness/planted/run_planted_kills.sh",
        "docs/research/soundness_roadmap.md",
    ] {
        assert!(root.join(rel).is_file(), "missing S0 deliverable: {rel}");
    }

    // Lock exact dependency parity between root `Cargo.lock` and `soundness/Cargo.lock`:
    // 1. ALL `spawned-*` actor/concurrency crates match 1-to-1 with zero duplicates.
    // 2. EVERY shared dependency version resolved in `soundness/Cargo.lock` matches a resolved
    //    version in root `Cargo.lock` (ZERO version skew across all shared crates!).
    let root_lock = std::fs::read_to_string(root.join("Cargo.lock")).unwrap();
    let s0_lock = std::fs::read_to_string(root.join("soundness/Cargo.lock")).unwrap();
    let root_spawned = extract_all_spawned_pkg_versions(&root_lock, "Cargo.lock");
    let s0_spawned = extract_all_spawned_pkg_versions(&s0_lock, "soundness/Cargo.lock");
    assert!(
        root_spawned.len() >= 4,
        "expected >= 4 spawned-* packages in root Cargo.lock, found {root_spawned:?}"
    );
    assert_eq!(
        s0_spawned, root_spawned,
        "LOCKFILE PARITY DRIFT across spawned-* crates: soundness={s0_spawned:?} vs root={root_spawned:?}!"
    );
    let root_pkgs = extract_all_lockfile_packages(&root_lock);
    let s0_pkgs = extract_all_lockfile_packages(&s0_lock);
    let mut shared_count = 0usize;
    let mut skewed = Vec::new();
    for (pkg, s0_vers) in &s0_pkgs {
        if let Some(root_vers) = root_pkgs.get(pkg) {
            shared_count += 1;
            if !s0_vers.is_subset(root_vers) {
                skewed.push((pkg.clone(), root_vers.clone(), s0_vers.clone()));
            }
        }
    }
    assert!(
        shared_count >= 50,
        "expected >= 50 shared packages between Cargo.lock and soundness/Cargo.lock, found {shared_count}"
    );
    assert!(
        skewed.is_empty(),
        "LOCKFILE SHARED DEPENDENCY SKEW between Cargo.lock and soundness/Cargo.lock: {skewed:?}"
    );

    let soundness_readme = std::fs::read_to_string(root.join("soundness/README.md")).unwrap();
    let soundness_roadmap = std::fs::read_to_string(root.join("soundness/ROADMAP.md")).unwrap();
    let docs_roadmap =
        std::fs::read_to_string(root.join("docs/research/soundness_roadmap.md")).unwrap();

    for token in [
        "DoubleRootAndEpochAlloc",
        "AsyncCheckpointAndReorg",
        "BlockJournalCrashAndReorg",
        "CompactionAndTailTruncate",
        "FormatV4DualTreeCommit",
        "StorageFilterAndWipeCoherence",
        "CodeSlabCrashRecovery",
        "LeafDirAndHotBucketCoherence",
        "M58BaseDeltaReorg",
        "M58BaseDeltaReorgAutoSeal",
        "M58BaseDeltaReorgRetireCap",
        "8,138,326",
        "1,576,341",
        "5,094,150",
        "1,072,325",
        "7,048,358",
        "1,366,229",
        "23,329,380",
        "4,505,350",
    ] {
        assert!(
            soundness_readme.contains(token),
            "soundness/README.md missing exact sync token `{token}`"
        );
    }

    for token in [
        "S0",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "23,329,380",
        "4,505,350",
    ] {
        assert!(
            soundness_roadmap.contains(token) && docs_roadmap.contains(token),
            "ROADMAP sync drift: token `{token}` missing from soundness/ROADMAP.md or docs/research/soundness_roadmap.md"
        );
    }
    assert!(soundness_roadmap.contains("**SHIPPED**"));
    assert!(soundness_roadmap.contains("**IN PROGRESS**"));
    assert!(soundness_roadmap.contains("**PLANNED**"));
    assert!(docs_roadmap.contains("- [x] **S0 (Core)"));
    assert!(docs_roadmap.contains("- [ ] **S1"));
}
