#![forbid(unsafe_code)]

//! **Planted-Bug Mutation Harness (`soundness/tests/planted_bug_kills.rs`)**
//!
//! Proves with **100% kill rate** that every REAL soundness oracle actively catches injected
//! bugs and never silently passes:
//! - **Gates 1A–1F (REAL Drift Guard Core):** Feeds real baseline repo files AND 1-line mutated
//!   copies directly into the exact shared [`ethrexdb_soundness::drift_guard_core`] functions!
//! - **Gates 2A–2C (Forged-CRC Merkle & Proof Verifier):** Mutates decoded fields with forged
//!   valid CRC32C checksums and asserts specific `DiffError` / `ProofError` variants!
//! - **Gates 3A–3F (Reorg Parent/Floor & Executable TLA+ Trace Validator):** Proves real DB
//!   guards AND `m58_trace::check_next_step` reject every illegal rollback, parent mismatch,
//!   unsealed promotion, and corrupted rebase!
//! - **Gates 4A–4C (Exhaustive Reverse `CodeSlab` Oracle):** Proves isolated clean fixtures
//!   catch missing overlay-only code (ZERO candidate hint!), missing durable code, and single-bit
//!   on-disk bytecode corruption (`CodeCompletenessViolation::ScrubError`)!
//! - **Gates 8A–8L (L2 `BlockJournal` Protocol, TLA+ Spec, & Live Runtime Oracles):** Proves real
//!   shared `BlockJournal` drift-guard anchors, TLA+ spec parity/non-triviality, mid-file bit-rot
//!   fail-closed recovery, divergent replay `state_root` rejection, L1 rollback guard, and
//!   dual-`RootPage` fallback lineage enforcement actively kill every injected regression!
//! - **Gates 6A–6O (Source mutations of `CodeSlab`, its store and the proof path):** Removes or
//!   reorders the syncs, taint latches, failure records, shard locks, recovery rules, flushes,
//!   anchor and proof checks the drift guard locks, and compiles `upper_branch_index`,
//!   `dedup_slots`, `strictly_ascending`, `comes_after` and `validate_cidx_binding` with a planted
//!   bug against checks of their behavior.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use ethrexdb::alloc::EpochAllocator;
use ethrexdb::codec::FlatAccountRow;
use ethrexdb::page::{
    AlignedPage, KvPageView, PAGE_SIZE, PageKind, PageRef, RootPage, page_crc32c,
};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BlockJournal, Config, Database, DbError, DiffError,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, EthrexAccountUpdate, EthrexStateStore,
    FaultInjectingMemoryStore, FlatBlockUpdate, JOURNAL_HEADER_LEN, JournalError, JournalIdentity,
    KeyTag, MAX_RETIRED_LEAVES, NibblePath, PageStore, PosixFileStore, ProofError, RingError,
    SlotHash, U256, WritePage, default_journal_path, keccak256, verify_mpt_proof,
};
use ethrexdb_soundness::codeslab_oracle::{
    CodeCompletenessViolation, verify_reachable_codeslab_completeness,
};
use ethrexdb_soundness::drift_guard_core::{
    CfgConstValue, CfgSetElem, M58_MAIN_CFG, check_active_unignored_test,
    check_archive_primitives_protocol_anchors, check_block_journal_protocol_anchors,
    check_checkpoint_two_barrier_and_taint, check_code_slab_durability,
    check_code_slab_store_flush, check_internal_uncounted_reads, check_m58_config_matches_cfg,
    check_m58_delta_prune_and_lookup, check_m58_trace_projector_anchors, check_proof_anchor_guards,
    check_proof_row_order, check_rebase_lidx_identity_guard,
    check_reorg_parent_linkage_and_rollback_floor, check_soundness_tla_inventory,
    check_tla_basic_spec, check_tla_exact_def, check_tla_exact_param_def, check_tla_fair_spec,
    check_tla_nontrivial_def, check_tla_spec_parity, check_tla_vars_tuple_complete,
    check_upper_proof_cache, extract_fn_body, find_anchor, find_unsafe_keyword_tokens,
    parse_cfg_all_constants, strip_rust_comments_keep_strings,
};
use ethrexdb_soundness::m58_trace::{
    PrecomputedLidxMeta, ProjectedM58State, check_invariants, check_next_step,
    check_post_barrier2_powercut, check_recover_with_optional_lidx_sidecar,
};
use ethrexdb_soundness::yellow_paper::encode_storage_slot_rlp;
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("soundness/ sits directly under repo root")
        .to_path_buf()
}

#[test]
fn planted_bug_1_real_drift_guard_catches_protocol_spec_and_unsafe_mutations() {
    let root = repo_root();
    let db_src = std::fs::read_to_string(root.join("src/db.rs")).unwrap();
    let ring_src = std::fs::read_to_string(root.join("src/ring.rs")).unwrap();
    let leaf_src = std::fs::read_to_string(root.join("src/leaf_dir.rs")).unwrap();
    let adapter_src = std::fs::read_to_string(root.join("src/ethrex_adapter.rs")).unwrap();
    let m58_tla =
        std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorg.tla")).unwrap();
    let m58_cfg =
        std::fs::read_to_string(root.join("soundness/tla/M58BaseDeltaReorg.cfg")).unwrap();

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

    // Confirm REAL baselines PASS through the exact shared Drift Guard functions!
    check_checkpoint_two_barrier_and_taint(&db_src).unwrap();
    check_reorg_parent_linkage_and_rollback_floor(&db_src, &ring_src).unwrap();
    check_m58_delta_prune_and_lookup(&leaf_src).unwrap();
    check_rebase_lidx_identity_guard(&ring_src).unwrap();
    check_internal_uncounted_reads(&db_src, &adapter_src).unwrap();
    check_tla_spec_parity(
        "M58BaseDeltaReorg",
        &m58_tla,
        &m58_cfg,
        &expected_invs,
        &expected_props,
        &expected_actions,
    )
    .unwrap();

    // Gate 1A: Remove Barrier-1 `self.store.sync_data()` inside `run_durable_checkpoint_locked`!
    let mut mut_1a = db_src.clone();
    let fn_pos = mut_1a.find("fn run_durable_checkpoint_locked(").unwrap();
    let b1_rel = mut_1a[fn_pos..].find("self.store.sync_data()").unwrap();
    mut_1a.replace_range(
        fn_pos + b1_rel..fn_pos + b1_rel + "self.store.sync_data()".len(),
        "Ok::<(), IoError>(())",
    );
    assert!(
        check_checkpoint_two_barrier_and_taint(&mut_1a).is_err(),
        "PLANTED BUG 1A SURVIVED: real Drift Guard missed Barrier-1 removal!"
    );

    // Gate 1B: Remove `ckpt.tainted = true` fail-closed guard!
    let mut_1b = db_src.replace("ckpt.tainted = true", "let _ = &mut ckpt.tainted");
    assert!(
        check_checkpoint_two_barrier_and_taint(&mut_1b).is_err(),
        "PLANTED BUG 1B SURVIVED: real Drift Guard missed ckpt.tainted removal!"
    );

    // Gate 1C: Drop an INVARIANT from M58BaseDeltaReorg.cfg OR replace its body with `TRUE`!
    let mut_1c_drop = m58_cfg.replace("M58BaseDeltaLookupRefinement", "");
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &m58_tla,
            &mut_1c_drop,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1C (drop) SURVIVED: real Drift Guard missed dropped INVARIANT!"
    );
    let inv_pos = m58_tla.find("\nReaderPinAndCrashDurability ==").unwrap();
    let next_sec = m58_tla[inv_pos + 1..].find("\nDurableHeightMonotonic ==").unwrap();
    let mut mut_1c_trivial = m58_tla.clone();
    mut_1c_trivial.replace_range(
        inv_pos..inv_pos + 1 + next_sec,
        "\nReaderPinAndCrashDurability == TRUE\n",
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_1c_trivial,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1C (trivial TRUE) SURVIVED: real Drift Guard accepted trivial INVARIANT == TRUE!"
    );
    // Also reject conjunction-list trivial `/\ TRUE`!
    let mut mut_1c_conj_true = m58_tla.clone();
    mut_1c_conj_true.replace_range(
        inv_pos..inv_pos + 1 + next_sec,
        "\nReaderPinAndCrashDurability ==\n    /\\ TRUE\n",
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_1c_conj_true,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1C (/\\ TRUE) SURVIVED: real Drift Guard accepted trivial INVARIANT == /\\ TRUE!"
    );

    // Gate 1D: Inject an unregistered `Next` action into M58BaseDeltaReorg.tla!
    let mut_1d = m58_tla.replace("\\/ Recover", "\\/ Recover\n    \\/ UnregisteredEvilAction");
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_1d,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1D SURVIVED: real Drift Guard missed unregistered Next action!"
    );

    // Gate 1E: Remove `if head != update.parent` guard in `commit_flat_v2_inner` AND remove
    //          `!retired_set.contains(&s.page_ref.id)` pruning in `DeltaLeafOverlay::advance`!
    let mut_1e_db = db_src.replace("if head != update.parent", "if false");
    assert!(
        check_reorg_parent_linkage_and_rollback_floor(&mut_1e_db, &ring_src).is_err(),
        "PLANTED BUG 1E (parent guard) SURVIVED!"
    );
    let mut_1e_leaf = leaf_src.replace("!retired_set.contains(&s.page_ref.id)", "true");
    assert!(
        check_m58_delta_prune_and_lookup(&mut_1e_leaf).is_err(),
        "PLANTED BUG 1E (delta prune) SURVIVED!"
    );

    // Gate 1F: AST-token `unsafe` scanner MUST catch compact `unsafe{}` while ignoring comments!
    assert!(find_unsafe_keyword_tokens("// unsafe { nope }\nfn ok() { let _ = \"unsafe{}\"; }").is_empty());
    assert_eq!(find_unsafe_keyword_tokens("fn bad() { unsafe{ core::hint::unreachable_unchecked() } }"), vec![1]);

    // Gate 1G: Active-test guard MUST reject `#[ignore]`, `#[cfg(...)]`, and `#[cfg_attr(...)]`!
    assert!(check_active_unignored_test("#[test] fn ok() { check_next_step(); }", "ok", &["check_next_step"], "synthetic").is_ok());
    assert!(check_active_unignored_test("#[test]\n#[ignore]\nfn bad() { check_next_step(); }", "bad", &["check_next_step"], "synthetic").is_err());
    assert!(check_active_unignored_test("#[test]\n#[cfg(any())]\nfn bad() { check_next_step(); }", "bad", &["check_next_step"], "synthetic").is_err());
    assert!(check_active_unignored_test("#[test]\n#[cfg_attr(all(), ignore)]\nfn bad() { check_next_step(); }", "bad", &["check_next_step"], "synthetic").is_err());

    // Gate 1H: Bypassing OR weakening the COMPLETE `Arc::ptr_eq` stale-`.lidx` publication guard
    // in `src/ring.rs` MUST be caught (Audit #20 P2-7)!
    let mut_1h = ring_src.replace("Arc::ptr_eq(cur_pld, exp_pld)", "true");
    assert!(
        check_rebase_lidx_identity_guard(&mut_1h).is_err(),
        "PLANTED BUG 1H (removed Arc::ptr_eq) SURVIVED!"
    );
    let mut_1h_weak = ring_src.replace(
        "if Arc::ptr_eq(cur_pld, exp_pld) => precomputed_lidx,",
        "if cur_pld.bound_disk_gen() == exp_pld.bound_disk_gen() || Arc::ptr_eq(cur_pld, exp_pld) => precomputed_lidx,",
    );
    assert_ne!(mut_1h_weak, ring_src);
    assert!(
        check_rebase_lidx_identity_guard(&mut_1h_weak).is_err(),
        "PLANTED BUG 1H (Audit #20 P2-7: weakened bound_disk_gen() || Arc::ptr_eq guard) SURVIVED!"
    );
    let mut_1h_arm = ring_src.replace("_ => None,", "_ => precomputed_lidx,");
    assert_ne!(mut_1h_arm, ring_src);
    assert!(
        check_rebase_lidx_identity_guard(&mut_1h_arm).is_err(),
        "PLANTED BUG 1H (Audit #20 P2-7: fallback arm returning precomputed_lidx) SURVIVED!"
    );

    // Gate 1I: `check_tla_fair_spec` MUST lock COMPLETE layout-preserving `Spec` & `FairSpec`,
    // rejecting extra WF clauses, ANY SF clause, circular temporal liveness assumptions (`[]<>(...)`),
    // fairness smuggled into `Spec`, AND non-FairSpec `.cfg`!
    let expected_spec = r#"Init /\ [][Next]_vars"#;
    let expected_fair = r#"
    Spec
    /\ \A r \in Readers : WF_vars(ReaderEnd(r))
    /\ WF_vars(Recover)
    /\ WF_vars(AsyncCkptStart)
    /\ WF_vars(AsyncCkptComplete)
"#;
    check_tla_fair_spec(&m58_tla, &m58_cfg, expected_spec, expected_fair).unwrap();
    let mut_1i_extra_wf = m58_tla.replace(
        "WF_vars(AsyncCkptComplete)",
        "WF_vars(AsyncCkptComplete)\n    /\\ WF_vars(DetachLidx)",
    );
    assert!(
        check_tla_fair_spec(&mut_1i_extra_wf, &m58_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (extra WF) SURVIVED!"
    );
    let mut_1i_sf = m58_tla.replace("WF_vars(Recover)", "SF_vars(Recover)");
    assert!(
        check_tla_fair_spec(&mut_1i_sf, &m58_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (SF_vars) SURVIVED!"
    );
    let mut_1i_circular = m58_tla.replace(
        "WF_vars(AsyncCkptComplete)",
        "WF_vars(AsyncCkptComplete)\n    /\\ []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
    );
    assert!(
        check_tla_fair_spec(&mut_1i_circular, &m58_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (circular []<> assumption) SURVIVED!"
    );
    let mut_1i_spec_smuggle =
        m58_tla.replace("Spec == Init /\\ [][Next]_vars", "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Recover)");
    assert!(
        check_tla_fair_spec(&mut_1i_spec_smuggle, &m58_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (fairness smuggled into Spec) SURVIVED!"
    );
    let mut_1i_cfg = m58_cfg.replace("SPECIFICATION FairSpec", "SPECIFICATION Spec");
    assert!(
        check_tla_fair_spec(&m58_tla, &mut_1i_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (non-FairSpec cfg) SURVIVED!"
    );

    // Also prove weakening `AlwaysEventuallyRecoveredAndDrained`, `DurableHeightMonotonic`,
    // OR `DurablePromotionExact` is KILLED!
    let exp_liveness = "[]<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)";
    let exp_mono = "[][durableNum' >= durableNum]_vars";
    let exp_promo = r#"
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
"#;
    let exp_sealed = r#"
    [][ (durableNum' = durableNum /\ ~crashed') =>
          /\ rollbackFloor' >= rollbackFloor
          /\ (ckptInFlight > 0 => ckptInFlight' = ckptInFlight)
          /\ Len(ring') >= rollbackFloor
          /\ \A i \in 1..(IF Len(ring) <= Len(ring') THEN Len(ring) ELSE Len(ring')) :
                ring'[i] = ring[i] ]_vars
"#;
    check_tla_exact_def(&m58_tla, "AlwaysEventuallyRecoveredAndDrained", exp_liveness).unwrap();
    check_tla_exact_def(&m58_tla, "DurableHeightMonotonic", exp_mono).unwrap();
    check_tla_exact_def(&m58_tla, "DurablePromotionExact", exp_promo).unwrap();
    check_tla_exact_def(&m58_tla, "SealedPrefixImmutable", exp_sealed).unwrap();
    let mut_weak_live = m58_tla.replace(
        "[]<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
        "[]<>(~crashed)",
    );
    assert!(
        check_tla_exact_def(&mut_weak_live, "AlwaysEventuallyRecoveredAndDrained", exp_liveness)
            .is_err(),
        "PLANTED BUG 1I (weakened liveness property) SURVIVED!"
    );
    let mut_weak_mono = m58_tla.replace("durableNum' >= durableNum", "durableNum' >= 0");
    assert!(
        check_tla_exact_def(&mut_weak_mono, "DurableHeightMonotonic", exp_mono).is_err(),
        "PLANTED BUG 1I (weakened monotonicity property) SURVIVED!"
    );
    let mut_weak_promo = m58_tla.replace(
        "durableHash' = ring[ckptInFlight].hash",
        "durableHash'.num = ring[ckptInFlight].hash.num",
    );
    assert_ne!(mut_weak_promo, m58_tla);
    assert!(
        check_tla_exact_def(&mut_weak_promo, "DurablePromotionExact", exp_promo).is_err(),
        "PLANTED BUG 1I (weakened DurablePromotionExact hash check) SURVIVED!"
    );
    let mut_weak_promo_floor = m58_tla.replace(
        "rollbackFloor' = rollbackFloor - ckptInFlight",
        "rollbackFloor' <= rollbackFloor",
    );
    assert_ne!(mut_weak_promo_floor, m58_tla);
    assert!(
        check_tla_exact_def(&mut_weak_promo_floor, "DurablePromotionExact", exp_promo).is_err(),
        "PLANTED BUG 1I (weakened DurablePromotionExact rollbackFloor check) SURVIVED!"
    );
    let mut_weak_sealed = m58_tla.replace(
        "\\A i \\in 1..(IF Len(ring) <= Len(ring') THEN Len(ring) ELSE Len(ring')) :",
        "\\A i \\in 1..rollbackFloor :",
    );
    assert_ne!(mut_weak_sealed, m58_tla);
    assert!(
        check_tla_exact_def(&mut_weak_sealed, "SealedPrefixImmutable", exp_sealed).is_err(),
        "PLANTED BUG 1I (weakened SealedPrefixImmutable prefix bound) SURVIVED!"
    );
    // Also prove dropping one conjunct OR shifting indentation / joining lines in a vertical
    // conjunction list (Audit #16 P2-3: moving `/\ (crashed => ...)` inside `readerState[r].active =>`!)
    // is KILLED by layout-preserving `check_tla_exact_def`!
    let exp_reader_inv = r#"
    /\ \A b \in Buckets : diskPage[livePid[b]].birthGen <= diskGen
    /\ \A r \in Readers :
         readerState[r].active =>
           \A b \in Buckets : diskPage[readerState[r].snapPid[b]].birthGen <= readerState[r].snapGen
    /\ (crashed => ~lidxAttached /\ Len(ring) = 0 /\ rollbackFloor = 0 /\ ckptInFlight = 0)
"#;
    check_tla_exact_def(&m58_tla, "ReaderPinAndCrashDurability", exp_reader_inv).unwrap();
    let mut_weak_inv = m58_tla.replace(
        "/\\ (crashed => ~lidxAttached /\\ Len(ring) = 0 /\\ rollbackFloor = 0 /\\ ckptInFlight = 0)",
        "/\\ (crashed => ~lidxAttached)",
    );
    assert!(
        check_tla_exact_def(&mut_weak_inv, "ReaderPinAndCrashDurability", exp_reader_inv).is_err(),
        "PLANTED BUG 1I (weakened ReaderPinAndCrashDurability) SURVIVED!"
    );
    // Exact SANY semantic mutation: joining lines 559 & 560 moves `(crashed => ...)` inside
    // `readerState[r].active =>`, making crash durability vacuous!
    let mut_join_lines = m58_tla.replace(
        "<= readerState[r].snapGen\n    /\\ (crashed =>",
        "<= readerState[r].snapGen /\\ (crashed =>",
    );
    assert_ne!(mut_join_lines, m58_tla, "mutation must match live spec");
    assert!(
        check_tla_exact_def(&mut_join_lines, "ReaderPinAndCrashDurability", exp_reader_inv)
            .is_err(),
        "PLANTED BUG 1I (Audit #16 P2-3: joined lines moving crash conjunct under active implication) SURVIVED!"
    );
    let mut_reindent = m58_tla.replace(
        "\n    /\\ (crashed =>",
        "\n           /\\ (crashed =>",
    );
    assert_ne!(mut_reindent, m58_tla, "reindent mutation must match live spec");
    assert!(
        check_tla_exact_def(&mut_reindent, "ReaderPinAndCrashDurability", exp_reader_inv).is_err(),
        "PLANTED BUG 1I (Audit #16 P2-3: reindented crash conjunct into nested scope) SURVIVED!"
    );
    // Audit #17 P2-1: Single tab `\t` replacing 4 leading spaces (SANY 8-col tab stop moves
    // `(crashed => ...)` inside `readerState[r].active =>`!) MUST be KILLED!
    let mut_tab_indent = m58_tla.replace("\n    /\\ (crashed =>", "\n\t/\\ (crashed =>");
    assert_ne!(mut_tab_indent, m58_tla, "tab mutation must match live spec");
    assert!(
        check_tla_exact_def(&mut_tab_indent, "ReaderPinAndCrashDurability", exp_reader_inv)
            .is_err(),
        "PLANTED BUG 1I (Audit #17 P2-1: single-tab SANY 8-col indentation shift) SURVIVED!"
    );
    // Audit #17 P2-2: CFG operator override `<-` silently replacing a locked invariant MUST be
    // KILLED by BOTH `parse_cfg_all_constants`, `check_tla_fair_spec`, AND `check_tla_spec_parity`!
    let mut_cfg_override = m58_cfg.replace(
        "Readers = {\"r1\"}",
        "Readers = {\"r1\"}\n    ReaderPinAndCrashDurability <- ParentChainLinkageAndFloorSafety",
    );
    assert!(
        parse_cfg_all_constants(&mut_cfg_override).is_err(),
        "PLANTED BUG 1I (Audit #17 P2-2: CFG `<-` override in parse_cfg_all_constants) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &m58_tla,
            &mut_cfg_override,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #17 P2-2: CFG `<-` override in check_tla_spec_parity) SURVIVED!"
    );
    assert!(
        check_tla_fair_spec(&m58_tla, &mut_cfg_override, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (Audit #17 P2-2: CFG `<-` override in check_tla_fair_spec) SURVIVED!"
    );
    // Audit #17 P2-3: Commented-out `// readers: ["r1"],` MUST NOT fool the reader-identity check!
    let synthetic_commented_readers = r#"
const MAIN_CFG: M58Config = M58Config {
    // readers: ["r1"],
    readers: ["r2"],
};
"#;
    let stripped_synth = strip_rust_comments_keep_strings(synthetic_commented_readers);
    let synth_body = extract_fn_body(&stripped_synth, "const MAIN_CFG: M58Config = M58Config", "synthetic").unwrap();
    assert!(
        find_anchor(&synth_body, "readers: [\"r1\"],", "synthetic").is_err(),
        "PLANTED BUG 1I (Audit #17 P2-3: commented-out readers: [\"r1\"]) SURVIVED!"
    );
    assert!(find_anchor(&synth_body, "readers: [\"r2\"],", "synthetic").is_ok());
    // Audit #17 P2-4: Shadow module `M58BaseDeltaReorgAutoSeal.tla` MUST be rejected!
    assert!(
        check_soundness_tla_inventory(&[
            "M58BaseDeltaReorg.tla".into(),
            "M58BaseDeltaReorg.cfg".into(),
            "M58BaseDeltaReorgAutoSeal.cfg".into(),
            "M58BaseDeltaReorgAutoSeal.tla".into(),
            "M58BaseDeltaReorgRetireCap.cfg".into(),
        ])
        .is_err(),
        "PLANTED BUG 1I (Audit #17 P2-4: shadow M58BaseDeltaReorgAutoSeal.tla) SURVIVED!"
    );

    // Audit #18 P2-1: Inline `CONSTANT <Prop/Inv> = TRUE` appended after `PROPERTIES` MUST be
    // KILLED by ALL THREE of `parse_cfg_all_constants`, `check_tla_spec_parity`, AND `check_tla_fair_spec`!
    for inline_override in [
        "\nCONSTANT AlwaysEventuallyRecoveredAndDrained = TRUE\n",
        "\nCONSTANT ReaderPinAndCrashDurability = TRUE\n",
        "\nCONSTANT ExtraUnknown = 1\n",
        "\nCONSTANT MaxGen = 2\n",
    ] {
        let mut_inline = format!("{m58_cfg}{inline_override}");
        assert!(
            check_m58_config_matches_cfg(&mut_inline, "mut_inline", &M58_MAIN_CFG).is_err(),
            "PLANTED BUG 1I (Audit #18 P2-1: inline `{inline_override}` in check_m58_config_matches_cfg) SURVIVED!"
        );
        assert!(
            check_tla_spec_parity(
                "M58BaseDeltaReorg",
                &m58_tla,
                &mut_inline,
                &expected_invs,
                &expected_props,
                &expected_actions,
            )
            .is_err(),
            "PLANTED BUG 1I (Audit #18 P2-1: inline `{inline_override}` in check_tla_spec_parity) SURVIVED!"
        );
        assert!(
            check_tla_fair_spec(&m58_tla, &mut_inline, expected_spec, expected_fair).is_err(),
            "PLANTED BUG 1I (Audit #18 P2-1: inline `{inline_override}` in check_tla_fair_spec) SURVIVED!"
        );
    }

    // Audit #18 P2-2: Preamble definition placed BEFORE `---- MODULE M58BaseDeltaReorg ----` while
    // replacing the real in-module liveness property with `TRUE` MUST be KILLED!
    let mut_preamble = format!(
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)\n====\n{}",
        m58_tla.replace(
            "[]<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
            "TRUE",
        )
    );
    assert!(
        check_tla_exact_def(&mut_preamble, "AlwaysEventuallyRecoveredAndDrained", exp_liveness)
            .is_err(),
        "PLANTED BUG 1I (Audit #18 P2-2: preamble decoy before MODULE header) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_preamble,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #18 P2-2: preamble decoy in check_tla_spec_parity) SURVIVED!"
    );
    // Duplicate in-module definition MUST also be KILLED!
    let mut_dup_def = m58_tla.replace(
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)\n\nAlwaysEventuallyRecoveredAndDrained == TRUE",
    );
    assert!(
        check_tla_exact_def(&mut_dup_def, "AlwaysEventuallyRecoveredAndDrained", exp_liveness)
            .is_err(),
        "PLANTED BUG 1I (Audit #18 P2-2: duplicate in-module definition) SURVIVED!"
    );

    // Audit #18 P2-3: Lowercase `\/ extraStep` added to `Next` MUST be KILLED by BOTH
    // `check_tla_spec_parity` AND exact layout lock on `Next`!
    let mut_lower_action = m58_tla.replace(
        "\\/ Recover",
        "\\/ Recover\n    \\/ extraStep",
    );
    let mut_lower_action = mut_lower_action.replace(
        "Next ==",
        "extraStep == /\\ MaxGen > 2 /\\ UNCHANGED vars\n\nNext ==",
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_lower_action,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #18 P2-3: lowercase `extraStep` action in Next) SURVIVED!"
    );
    let exp_next = r#"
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
"#;
    check_tla_exact_def(&m58_tla, "Next", exp_next).unwrap();
    assert!(
        check_tla_exact_def(&mut_lower_action, "Next", exp_next).is_err(),
        "PLANTED BUG 1I (Audit #18 P2-3: exact Next lock missed extraStep) SURVIVED!"
    );

    // Audit #18 P2-4: Compiled `M58Config` comparison MUST reject reader or numeric mismatches!
    check_m58_config_matches_cfg(&m58_cfg, "M58BaseDeltaReorg.cfg", &M58_MAIN_CFG).unwrap();
    let mut bad_cfg_readers = M58_MAIN_CFG;
    bad_cfg_readers.readers = ["r2"];
    assert!(
        check_m58_config_matches_cfg(&m58_cfg, "M58BaseDeltaReorg.cfg", &bad_cfg_readers).is_err(),
        "PLANTED BUG 1I (Audit #18 P2-4: compiled M58Config readers mismatch) SURVIVED!"
    );
    let mut bad_cfg_retire = M58_MAIN_CFG;
    bad_cfg_retire.max_retired = 9;
    assert!(
        check_m58_config_matches_cfg(&m58_cfg, "M58BaseDeltaReorg.cfg", &bad_cfg_retire).is_err(),
        "PLANTED BUG 1I (Audit #18 P2-4: compiled M58Config max_retired mismatch) SURVIVED!"
    );

    // Audit #19 P2-1: Trailing inline TLC directives (e.g. `SPECIFICATION FairSpec CHECK_DEADLOCK FALSE`,
    // `INVARIANT ... CHECK_DEADLOCK FALSE`, `MaxGen = 2 CHECK_DEADLOCK FALSE`) MUST be KILLED!
    for mut_cfg_inline_dir in [
        m58_cfg.replace("SPECIFICATION FairSpec", "SPECIFICATION FairSpec CHECK_DEADLOCK FALSE"),
        m58_cfg.replace(
            "ParentChainLinkageAndFloorSafety",
            "ParentChainLinkageAndFloorSafety CHECK_DEADLOCK FALSE",
        ),
        m58_cfg.replace("MaxGen = 2", "MaxGen = 2 CHECK_DEADLOCK FALSE"),
    ] {
        assert!(
            parse_cfg_all_constants(&mut_cfg_inline_dir).is_err(),
            "PLANTED BUG 1I (Audit #19 P2-1: inline CHECK_DEADLOCK FALSE in parse_cfg_all_constants) SURVIVED!"
        );
        assert!(
            check_tla_spec_parity(
                "M58BaseDeltaReorg",
                &m58_tla,
                &mut_cfg_inline_dir,
                &expected_invs,
                &expected_props,
                &expected_actions,
            )
            .is_err(),
            "PLANTED BUG 1I (Audit #19 P2-1: inline CHECK_DEADLOCK FALSE in check_tla_spec_parity) SURVIVED!"
        );
        assert!(
            check_tla_fair_spec(&m58_tla, &mut_cfg_inline_dir, expected_spec, expected_fair)
                .is_err(),
            "PLANTED BUG 1I (Audit #19 P2-1: inline CHECK_DEADLOCK FALSE in check_tla_fair_spec) SURVIVED!"
        );
    }

    // Audit #19 P2-2: Non-canonical `==== epilogue` terminator smuggling weakened indented
    // property inside module + canonical decoy after `==== epilogue` MUST be KILLED!
    let mut_epilogue_smuggle = m58_tla.replace(
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
        "Divider == TRUE\n  AlwaysEventuallyRecoveredAndDrained == []<>(~crashed)\n==== epilogue\n\nAlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
    );
    assert_ne!(mut_epilogue_smuggle, m58_tla);
    assert!(
        check_tla_exact_def(
            &mut_epilogue_smuggle,
            "AlwaysEventuallyRecoveredAndDrained",
            exp_liveness
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #19 P2-2: `==== epilogue` smuggling in check_tla_exact_def) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_epilogue_smuggle,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #19 P2-2: `==== epilogue` smuggling in check_tla_spec_parity) SURVIVED!"
    );

    // Audit #19 P2-3: `TRUE` followed by standalone TLA+ section separator `----` MUST be KILLED
    // by `check_tla_nontrivial_def` (guards ALL 7 root specs as well as M58)!
    let async_tla =
        std::fs::read_to_string(root.join("specs/AsyncCheckpointAndReorg.tla")).unwrap();
    check_tla_nontrivial_def(&async_tla, "InFlightBoundedByFloor").unwrap();
    let mut_true_sep = async_tla.replace(
        "InFlightBoundedByFloor ==\n    inFlightCount <= rollbackFloor",
        "InFlightBoundedByFloor ==\n    TRUE\n----",
    );
    assert_ne!(mut_true_sep, async_tla);
    assert!(
        check_tla_nontrivial_def(&mut_true_sep, "InFlightBoundedByFloor").is_err(),
        "PLANTED BUG 1I (Audit #19 P2-3: `TRUE` + `----` separator) SURVIVED!"
    );

    // Audit #20 P2-1: Bare carriage return `\r` concealing TLC directive (`\* comment\rCHECK_DEADLOCK FALSE`)
    // OR TLA+ module terminator (`\* comment\r====`) MUST be KILLED!
    let mut_cfg_cr = m58_cfg.replace(
        "SPECIFICATION FairSpec",
        "SPECIFICATION FairSpec \\* comment\rCHECK_DEADLOCK FALSE",
    );
    assert!(
        parse_cfg_all_constants(&mut_cfg_cr).is_err(),
        "PLANTED BUG 1I (Audit #20 P2-1: bare CR in .cfg) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &m58_tla,
            &mut_cfg_cr,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #20 P2-1: bare CR in .cfg parity) SURVIVED!"
    );
    assert!(
        check_tla_fair_spec(&m58_tla, &mut_cfg_cr, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (Audit #20 P2-1: bare CR in .cfg fair_spec) SURVIVED!"
    );
    let mut_tla_cr = m58_tla.replace(
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
        "AlwaysEventuallyRecoveredAndDrained == []<>(~crashed)\n\\* comment\r====\nAlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
    );
    assert!(
        check_tla_exact_def(&mut_tla_cr, "AlwaysEventuallyRecoveredAndDrained", exp_liveness)
            .is_err(),
        "PLANTED BUG 1I (Audit #20 P2-1: bare CR terminator in .tla) SURVIVED!"
    );

    // Audit #20 P2-2: Commented module header `---- (* header *)` + weakened module + `====` +
    // second canonical decoy module MUST be KILLED!
    let mut_commented_hdr = format!(
        "{}\n{}",
        m58_tla
            .replacen(
                "------------------------ MODULE M58BaseDeltaReorg ------------------------",
                "------------------------ MODULE M58BaseDeltaReorg ------------------------ (* header *)",
                1,
            )
            .replace(
                "[]<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
                "[]<>(~crashed)",
            ),
        m58_tla
    );
    assert!(
        check_tla_exact_def(
            &mut_commented_hdr,
            "AlwaysEventuallyRecoveredAndDrained",
            exp_liveness
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #20 P2-2: commented module header + epilogue decoy) SURVIVED!"
    );

    // Audit #20 P2-3: Inline `TRUE ----` separator AND indented helper definition MUST be KILLED!
    let mut_inline_sep = async_tla.replace(
        "CleanShutdownNoStrandedWork ==\n    stoppedClean => rollbackFloor = 0",
        "CleanShutdownNoStrandedWork ==\n    TRUE ----",
    );
    assert_ne!(mut_inline_sep, async_tla);
    assert!(
        check_tla_nontrivial_def(&mut_inline_sep, "CleanShutdownNoStrandedWork").is_err(),
        "PLANTED BUG 1I (Audit #20 P2-3: inline `TRUE ----` separator) SURVIVED!"
    );
    let mut_indented_helper = async_tla.replace(
        "CleanShutdownNoStrandedWork ==\n    stoppedClean => rollbackFloor = 0",
        "CleanShutdownNoStrandedWork ==\n    TRUE\n  Helper == rollbackFloor = 0",
    );
    assert_ne!(mut_indented_helper, async_tla);
    assert!(
        check_tla_nontrivial_def(&mut_indented_helper, "CleanShutdownNoStrandedWork").is_err(),
        "PLANTED BUG 1I (Audit #20 P2-3: indented helper after TRUE) SURVIVED!"
    );

    // Audit #21 P2-1: Quoted `"(*"` string literal concealing weakened property + real `====` +
    // epilogue `*)` decoy MUST be KILLED by string-aware `strip_tla_comments_checked`!
    let mut_str_comment_smuggle = m58_tla.replace(
        "AlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
        "StringMarker == \"(*\"\nAlwaysEventuallyRecoveredAndDrained == []<>(~crashed)\n====\n*)\nAlwaysEventuallyRecoveredAndDrained ==\n    []<>(~crashed /\\ ckptInFlight = 0 /\\ rollbackFloor = 0)",
    );
    assert_ne!(mut_str_comment_smuggle, m58_tla);
    assert!(
        check_tla_exact_def(
            &mut_str_comment_smuggle,
            "AlwaysEventuallyRecoveredAndDrained",
            exp_liveness
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #21 P2-1: `\"(*\"` string-comment smuggling in check_tla_exact_def) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_str_comment_smuggle,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #21 P2-1: `\"(*\"` string-comment smuggling in check_tla_spec_parity) SURVIVED!"
    );

    // Audit #21 P2-2: `ASSUME TRUE` (both next-line and inline!) MUST NOT conceal a trivial
    // `TRUE` invariant in any legacy or S0 TLA+ spec!
    let mut_assume_nextline = async_tla.replace(
        "RollbackFloorSafety ==\n    /\\ rollbackFloor <= tip\n    /\\ tip <= RingCap",
        "RollbackFloorSafety ==\n    TRUE\nASSUME TRUE",
    );
    assert_ne!(mut_assume_nextline, async_tla);
    assert!(
        check_tla_nontrivial_def(&mut_assume_nextline, "RollbackFloorSafety").is_err(),
        "PLANTED BUG 1I (Audit #21 P2-2: `TRUE` + `ASSUME TRUE` next-line) SURVIVED!"
    );
    let mut_assume_inline = async_tla.replace(
        "RollbackFloorSafety ==\n    /\\ rollbackFloor <= tip\n    /\\ tip <= RingCap",
        "RollbackFloorSafety == TRUE ASSUME TRUE",
    );
    assert_ne!(mut_assume_inline, async_tla);
    assert!(
        check_tla_nontrivial_def(&mut_assume_inline, "RollbackFloorSafety").is_err(),
        "PLANTED BUG 1I (Audit #21 P2-2: inline `TRUE ASSUME TRUE`) SURVIVED!"
    );

    // Audit #22 P2-1 & P2-2: Parenthesized module declarations (`ASSUME(TRUE)`, `THEOREM(TRUE)`)
    // AND compact whitespace-free logical tautologies (`/\TRUE`, `TRUE/\TRUE`, `TRUE\/TRUE`, `~FALSE`)
    // MUST ALL be KILLED by `check_tla_nontrivial_def` on legacy specs!
    let double_root_tla =
        std::fs::read_to_string(root.join("specs/DoubleRootAndEpochAlloc.tla")).unwrap();
    check_tla_nontrivial_def(&double_root_tla, "AtLeastOneValidRoot").unwrap();
    for (label, replacement) in [
        ("ASSUME(TRUE)", "AtLeastOneValidRoot ==\n    TRUE\nASSUME(TRUE)"),
        ("THEOREM(TRUE)", "AtLeastOneValidRoot ==\n    TRUE\nTHEOREM(TRUE)"),
        ("/\\TRUE", "AtLeastOneValidRoot ==\n    /\\TRUE"),
        ("TRUE/\\TRUE", "AtLeastOneValidRoot ==\n    TRUE/\\TRUE"),
        ("TRUE\\/TRUE", "AtLeastOneValidRoot ==\n    TRUE\\/TRUE"),
        ("~FALSE", "AtLeastOneValidRoot ==\n    ~FALSE"),
        ("TRUE\\/FALSE", "AtLeastOneValidRoot ==\n    TRUE\\/FALSE"),
        ("~~TRUE", "AtLeastOneValidRoot ==\n    ~~TRUE"),
        ("~(FALSE\\/FALSE)", "AtLeastOneValidRoot ==\n    ~(FALSE\\/FALSE)"),
        ("1 = 1", "AtLeastOneValidRoot ==\n    1 = 1"),
        (
            "IF TRUE THEN TRUE ELSE FALSE",
            "AtLeastOneValidRoot ==\n    IF TRUE THEN TRUE ELSE FALSE",
        ),
        (
            "TRUE \\in BOOLEAN",
            "AtLeastOneValidRoot ==\n    TRUE \\in BOOLEAN",
        ),
        ("1 \\leq 1", "AtLeastOneValidRoot ==\n    1 \\leq 1"),
        (
            "MaxPages = MaxPages",
            "AtLeastOneValidRoot ==\n    MaxPages = MaxPages",
        ),
        (
            "col-0 Cardinality({1}) = 1",
            "AtLeastOneValidRoot ==\nCardinality({1}) = 1",
        ),
        (
            "multiline Cardinality + Other(x) ==",
            "AtLeastOneValidRoot ==\nCardinality(\n    {1}) = 1\n\nOther(x) == x",
        ),
        (
            "record label/selector [phase |-> TRUE].phase",
            "AtLeastOneValidRoot ==\n    [phase |-> TRUE].phase",
        ),
        (
            "constant-only helper PageIds = PageIds",
            "AtLeastOneValidRoot ==\n    PageIds = PageIds",
        ),
    ] {
        let mutated = double_root_tla.replace(
            "AtLeastOneValidRoot ==\n    durableRoot[0].valid \\/ durableRoot[1].valid",
            replacement,
        );
        assert_ne!(mutated, double_root_tla, "mutant `{label}` must match spec");
        assert!(
            check_tla_nontrivial_def(&mutated, "AtLeastOneValidRoot").is_err(),
            "PLANTED BUG 1I (Audit #22: `{label}`) SURVIVED!"
        );
    }
    // Audit #28 P2-2: Positive regression tests proving range `..nextId` and function constructor
    // `[i \in freeSet |-> TRUE]` are NOT misclassified as record selectors/labels!
    for (label, replacement) in [
        ("range 0..nextId", "AtLeastOneValidRoot ==\n    3 \\in 0..nextId"),
        (
            "fn constructor [i \\in freeSet |-> TRUE]",
            "AtLeastOneValidRoot ==\n    DOMAIN [i \\in freeSet |-> TRUE] \\subseteq 2..MaxPages",
        ),
        (
            "compact conjunction TRUE/\\nextId >= 3",
            "AtLeastOneValidRoot ==\n    TRUE/\\nextId >= 3",
        ),
    ] {
        let valid_mut = double_root_tla.replace(
            "AtLeastOneValidRoot ==\n    durableRoot[0].valid \\/ durableRoot[1].valid",
            replacement,
        );
        assert_ne!(valid_mut, double_root_tla);
        assert!(
            check_tla_nontrivial_def(&valid_mut, "AtLeastOneValidRoot").is_ok(),
            "FALSE POSITIVE (Audit #28 P2-2: `{label}`) rejected a genuine variable-referencing invariant!"
        );
    }
    // Audit #30 P2-2: Unused-LET vacuous tautology (`LET unused == durableRoot[0].valid IN TRUE`)
    // on a legacy spec invariant MUST be KILLED by the exact-definition lock!
    let exp_crash_rec =
        "\\A s \\in 0..1 : durableRoot[s].valid => durableRoot[s].tree \\subseteq durablePages";
    check_tla_exact_def(&double_root_tla, "CrashRecoverability", exp_crash_rec).unwrap();
    let mut_unused_let = double_root_tla.replace(
        "CrashRecoverability ==\n    \\A s \\in 0..1 : durableRoot[s].valid => durableRoot[s].tree \\subseteq durablePages",
        "CrashRecoverability ==\n    LET unused == durableRoot[0].valid\n    IN TRUE",
    );
    assert_ne!(mut_unused_let, double_root_tla);
    assert!(
        check_tla_exact_def(&mut_unused_let, "CrashRecoverability", exp_crash_rec).is_err(),
        "PLANTED BUG 1I (Audit #30 P2-2: unused LET vacuous legacy invariant) SURVIVED!"
    );

    // Audit #31 P2-3: Vacuous mutations to legacy safety-critical helper operators
    // (`SnapshotLidxSafe == TRUE` and `CacheHitAccepted == FALSE` in `LeafDirAndHotBucketCoherence.tla`)
    // MUST be KILLED by `check_tla_exact_param_def`!
    let ldh_tla =
        std::fs::read_to_string(root.join("specs/LeafDirAndHotBucketCoherence.tla")).unwrap();
    let exp_snap_lidx_safe = r#"
    /\ (attached => boundRoot = snapGen)
    /\ \A b \in Buckets :
         /\ diskPage[pids[b]].birthGen <= snapGen
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, FALSE) = "Fallback"
         /\ LidxLookupOutcome(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids, b, TRUE) \in {"Fallback", "ExactLiveLeaf"}
"#;
    let exp_cache_hit = r#"
    /\ (cacheSeqlock % 2 = 0)
    /\ cacheEntry[b].present
    /\ cacheEntry[b].ownerGen = snapOwnerGen
    /\ LET cacheGen == cacheSeqlock \div 2
       IN \/ (snapGen = cacheGen)
          \/ (snapGen + 1 = cacheGen
              /\ prevEpochValidFor = snapGen
              /\ ~prevEpochWiped
              /\ b \notin prevEpochDirty)
"#;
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
        exp_snap_lidx_safe,
    )
    .unwrap();
    check_tla_exact_param_def(
        &ldh_tla,
        "CacheHitAccepted",
        &["snapGen", "snapOwnerGen", "b"],
        exp_cache_hit,
    )
    .unwrap();
    // Replace the ENTIRE operator bodies with literal `TRUE` / `FALSE` (Audit #32 P2-2):
    let snap_pos = ldh_tla.find("\nSnapshotLidxSafe(").unwrap();
    let snap_end = ldh_tla[snap_pos + 1..].find("\nLiveLeafInteriorTheorem ==").unwrap();
    let mut mut_vacuous_snap = ldh_tla.clone();
    mut_vacuous_snap.replace_range(
        snap_pos..snap_pos + 1 + snap_end,
        "\nSnapshotLidxSafe(attached, lSnapGen, boundRoot, dir, retSet, snapGen, pids) == TRUE\n",
    );
    assert!(
        check_tla_exact_param_def(
            &mut_vacuous_snap,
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
            exp_snap_lidx_safe,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #32 P2-2: full-body `SnapshotLidxSafe == TRUE`) SURVIVED!"
    );
    let cache_pos = ldh_tla.find("\nCacheHitAccepted(").unwrap();
    let cache_end = ldh_tla[cache_pos + 1..].find("\nNoStaleHotBucketCacheAuth ==").unwrap();
    let mut mut_vacuous_cache = ldh_tla.clone();
    mut_vacuous_cache.replace_range(
        cache_pos..cache_pos + 1 + cache_end,
        "\nCacheHitAccepted(snapGen, snapOwnerGen, b) == FALSE\n",
    );
    assert!(
        check_tla_exact_param_def(
            &mut_vacuous_cache,
            "CacheHitAccepted",
            &["snapGen", "snapOwnerGen", "b"],
            exp_cache_hit,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #32 P2-2: full-body `CacheHitAccepted == FALSE`) SURVIVED!"
    );

    // Audit #32 P2-1: Mutating `Readers == {1, 2}` -> `Readers == {}` in `FormatV4DualTreeCommit.tla`
    // MUST be KILLED!
    let fv4_tla = std::fs::read_to_string(root.join("specs/FormatV4DualTreeCommit.tla")).unwrap();
    check_tla_exact_def(&fv4_tla, "Readers", "{1, 2}").unwrap();
    let mut_fv4_readers = fv4_tla.replace("Readers == {1, 2}", "Readers == {}");
    assert_ne!(mut_fv4_readers, fv4_tla);
    assert!(
        check_tla_exact_def(&mut_fv4_readers, "Readers", "{1, 2}").is_err(),
        "PLANTED BUG 1I (Audit #32 P2-1: vacuous FormatV4DualTreeCommit Readers == {{}}) SURVIVED!"
    );

    // Audit #32 P2-3: Weakening `DeltaActiveBuckets(d)` to return a singleton whenever any bucket
    // is present MUST be KILLED by `check_tla_exact_param_def`!
    let exp_delta_active = "{ b \\in Buckets : d[b].present }";
    check_tla_exact_param_def(&m58_tla, "DeltaActiveBuckets", &["d"], exp_delta_active).unwrap();
    let mut_singleton_delta = m58_tla.replace(
        "DeltaActiveBuckets(d) == { b \\in Buckets : d[b].present }",
        "DeltaActiveBuckets(d) == IF \\E b \\in Buckets : d[b].present THEN {1} ELSE {}",
    );
    assert_ne!(mut_singleton_delta, m58_tla);
    assert!(
        check_tla_exact_param_def(
            &mut_singleton_delta,
            "DeltaActiveBuckets",
            &["d"],
            exp_delta_active
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #32 P2-3: singleton DeltaActiveBuckets weakening) SURVIVED!"
    );

    // Audit #32 P2-4: Circular liveness assumption smuggled into `LeafDirAndHotBucketCoherence.tla`'s
    // `FairSpec` MUST be KILLED by `check_tla_fair_spec`!
    let ldh_cfg =
        std::fs::read_to_string(root.join("specs/LeafDirAndHotBucketCoherence.cfg")).unwrap();
    let exp_ldh_fair = r#"
    Spec
    /\ WF_vars(CkptAdvanceCache)
    /\ WF_vars(CkptPublishDisk)
    /\ WF_vars(Recover)
"#;
    check_tla_fair_spec(&ldh_tla, &ldh_cfg, expected_spec, exp_ldh_fair).unwrap();
    let mut_ldh_circular = ldh_tla.replace(
        "WF_vars(Recover)",
        "WF_vars(Recover)\n    /\\ []<>(~crashed /\\ ckptPhase = \"Idle\" /\\ cacheSeqlock = 2 * diskGen)",
    );
    assert_ne!(mut_ldh_circular, ldh_tla);
    assert!(
        check_tla_fair_spec(&mut_ldh_circular, &ldh_cfg, expected_spec, exp_ldh_fair).is_err(),
        "PLANTED BUG 1I (Audit #32 P2-4: circular FairSpec assumption in LeafDirAndHotBucketCoherence) SURVIVED!"
    );

    // Audit #33 P2-1: Dropping `durableNum` from the `vars` tuple in `M58BaseDeltaReorg.tla`
    // (isolated to ONLY the `vars` definition via `.replacen(..., 1)`!)
    // MUST be KILLED by `check_tla_vars_tuple_complete`, `check_tla_fair_spec`, AND `check_tla_spec_parity`!
    check_tla_vars_tuple_complete(&m58_tla).unwrap();
    let mut_drop_var = m58_tla.replacen("<<diskGen, durableNum,", "<<diskGen,", 1);
    assert_ne!(mut_drop_var, m58_tla);
    assert!(
        check_tla_vars_tuple_complete(&mut_drop_var).is_err(),
        "PLANTED BUG 1I (Audit #33 P2-1: dropped durableNum from vars tuple) SURVIVED!"
    );
    assert!(
        check_tla_fair_spec(&mut_drop_var, &m58_cfg, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (Audit #33 P2-1: dropped durableNum in check_tla_fair_spec) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &mut_drop_var,
            &m58_cfg,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #33 P2-1: dropped durableNum in check_tla_spec_parity) SURVIVED!"
    );

    // Audit #34 P2-1: Weakening `Spec == Init /\ [][Next]_vars` subscript to `_<<tip>>` OR
    // swapping `SPECIFICATION Spec` in any of the 6 non-fairness legacy specs MUST be KILLED!
    let acr_tla =
        std::fs::read_to_string(root.join("specs/AsyncCheckpointAndReorg.tla")).unwrap();
    let acr_cfg =
        std::fs::read_to_string(root.join("specs/AsyncCheckpointAndReorg.cfg")).unwrap();
    check_tla_basic_spec(&acr_tla, &acr_cfg, expected_spec).unwrap();
    let mut_acr_sub = acr_tla.replacen(
        "Spec == Init /\\ [][Next]_vars",
        "Spec == Init /\\ [][Next]_<<tip>>",
        1,
    );
    assert_ne!(mut_acr_sub, acr_tla);
    assert!(
        check_tla_basic_spec(&mut_acr_sub, &acr_cfg, expected_spec).is_err(),
        "PLANTED BUG 1I (Audit #34 P2-1: weakened legacy Spec subscript `_<<tip>>`) SURVIVED!"
    );
    let mut_acr_cfg = acr_cfg.replacen("SPECIFICATION Spec", "SPECIFICATION Init", 1);
    assert_ne!(mut_acr_cfg, acr_cfg);
    assert!(
        check_tla_basic_spec(&acr_tla, &mut_acr_cfg, expected_spec).is_err(),
        "PLANTED BUG 1I (Audit #34 P2-1: swapped legacy SPECIFICATION target) SURVIVED!"
    );

    // Audit #35 P2-3: Declared-vs-configured CONSTANTS parity MUST be bidirectional (reject BOTH
    // missing assignments AND extra undeclared assignments/declarations!).
    let mut_acr_drop_const = acr_cfg.replacen("    CheckpointLag = 1\n", "", 1);
    assert_ne!(mut_acr_drop_const, acr_cfg);
    assert!(
        check_tla_basic_spec(&acr_tla, &mut_acr_drop_const, expected_spec).is_err(),
        "PLANTED BUG 1I (Audit #35 P2-3: missing CheckpointLag in legacy .cfg) SURVIVED!"
    );
    let mut_acr_extra_cfg = acr_cfg.replacen(
        "    CheckpointLag = 1",
        "    CheckpointLag = 1\n    PhantomConst = 99",
        1,
    );
    assert_ne!(mut_acr_extra_cfg, acr_cfg);
    assert!(
        check_tla_basic_spec(&acr_tla, &mut_acr_extra_cfg, expected_spec).is_err(),
        "PLANTED BUG 1I (Audit #35 P2-3: undeclared PhantomConst in legacy .cfg) SURVIVED!"
    );
    let mut_acr_extra_decl = acr_tla.replacen(
        "CheckpointLag",
        "CheckpointLag, ExtraUndeclaredConst",
        1,
    );
    assert_ne!(mut_acr_extra_decl, acr_tla);
    assert!(
        check_tla_basic_spec(&mut_acr_extra_decl, &acr_cfg, expected_spec).is_err(),
        "PLANTED BUG 1I (Audit #35 P2-3: extra unassigned CONSTANT in legacy .tla) SURVIVED!"
    );
    let mut_m58_drop_forks = m58_cfg.replacen("    Forks = {1, 2}\n", "", 1);
    assert_ne!(mut_m58_drop_forks, m58_cfg);
    assert!(
        check_tla_fair_spec(&m58_tla, &mut_m58_drop_forks, expected_spec, expected_fair).is_err(),
        "PLANTED BUG 1I (Audit #35 P2-3: missing Forks in M58 .cfg via check_tla_fair_spec) SURVIVED!"
    );
    assert!(
        check_tla_spec_parity(
            "M58BaseDeltaReorg",
            &m58_tla,
            &mut_m58_drop_forks,
            &expected_invs,
            &expected_props,
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 1I (Audit #35 P2-3: missing Forks in M58 .cfg via check_tla_spec_parity) SURVIVED!"
    );

    // Audit #16 P2-4: Typed CFG constant parser MUST distinguish `"r1"` (Str) vs `r1` (ModelValue)
    // AND `1` (Int) vs `"1"` (Str)!
    let parsed_clean = parse_cfg_all_constants(&m58_cfg).unwrap();
    assert_eq!(
        parsed_clean.get("Readers"),
        Some(&CfgConstValue::Set(vec![CfgSetElem::Str("r1".into())]))
    );
    assert_eq!(
        parsed_clean.get("Buckets"),
        Some(&CfgConstValue::Set(vec![CfgSetElem::Int(1), CfgSetElem::Int(2)]))
    );
    let mut_cfg_model_val = m58_cfg.replace("Readers = {\"r1\"}", "Readers = {r1}");
    let parsed_mv = parse_cfg_all_constants(&mut_cfg_model_val).unwrap();
    assert_eq!(
        parsed_mv.get("Readers"),
        Some(&CfgConstValue::Set(vec![CfgSetElem::ModelValue("r1".into())]))
    );
    assert_ne!(parsed_mv.get("Readers"), parsed_clean.get("Readers"));
    let mut_cfg_str_int = m58_cfg.replace("Buckets = {1, 2}", "Buckets = {\"1\", \"2\"}");
    let parsed_si = parse_cfg_all_constants(&mut_cfg_str_int).unwrap();
    assert_eq!(
        parsed_si.get("Buckets"),
        Some(&CfgConstValue::Set(vec![
            CfgSetElem::Str("1".into()),
            CfgSetElem::Str("2".into()),
        ]))
    );
    assert_ne!(parsed_si.get("Buckets"), parsed_clean.get("Buckets"));

    // Also prove weakening `SnapshotM58Safe` to accept `"UNSOUND_STALE_OR_RECYCLED_LEAF"` AND
    // swapping formal parameters (`bSnapGen, bBoundGen` -> `bBoundGen, bSnapGen`) in
    // `M58LookupOutcome` are BOTH KILLED by `check_tla_exact_param_def`!
    let exp_snap_params = [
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
    ];
    let exp_snap_safe = r#"
    /\ (attached => bBoundGen = snapGen /\ bSnapGen <= bBoundGen)
    /\ LET physVals == [b \in Buckets |-> diskPage[pids[b]].val]
       IN \A b \in Buckets :
            /\ diskPage[pids[b]].birthGen <= snapGen
            /\ physVals[b] = expDurable[b]
            /\ FoldedOverlayVal(physVals, ovPres, ovVals, b) = expHead[b]
            /\ M58LookupOutcome(attached, bSnapGen, bBoundGen, bDir, retSet, dOv, snapGen, pids, expDurable, b)
                 \in {"Fallback", "ExactBaseHit", "ExactDeltaHit"}
"#;
    check_tla_exact_param_def(&m58_tla, "SnapshotM58Safe", &exp_snap_params, exp_snap_safe)
        .unwrap();
    let mut_accept_stale = m58_tla.replace(
        "\\in {\"Fallback\", \"ExactBaseHit\", \"ExactDeltaHit\"}",
        "\\in {\"Fallback\", \"ExactBaseHit\", \"ExactDeltaHit\", \"UNSOUND_STALE_OR_RECYCLED_LEAF\"}",
    );
    assert!(
        check_tla_exact_param_def(
            &mut_accept_stale,
            "SnapshotM58Safe",
            &exp_snap_params,
            exp_snap_safe
        )
        .is_err(),
        "PLANTED BUG 1I (SnapshotM58Safe accepting UNSOUND_STALE_OR_RECYCLED_LEAF) SURVIVED!"
    );
    let exp_lookup_params = [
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
    ];
    let exp_lookup_body = r#"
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
"#;
    check_tla_exact_param_def(
        &m58_tla,
        "M58LookupOutcome",
        &exp_lookup_params,
        exp_lookup_body,
    )
    .unwrap();
    let mut_swap_params = m58_tla.replace(
        "M58LookupOutcome(attached, bSnapGen, bBoundGen,",
        "M58LookupOutcome(attached, bBoundGen, bSnapGen,",
    );
    assert!(
        check_tla_exact_param_def(
            &mut_swap_params,
            "M58LookupOutcome",
            &exp_lookup_params,
            exp_lookup_body
        )
        .is_err(),
        "PLANTED BUG 1I (M58LookupOutcome swapped formal params bSnapGen/bBoundGen) SURVIVED!"
    );

    // Gate 1J: Reverting internal uncounted snapshot calls back to externally counted `begin_read` MUST be caught!
    let mut_1j_adapter = adapter_src.replace(
        "begin_read_inner(At::BlockHash(parent.hash), false)",
        "begin_read(At::BlockHash(parent.hash))",
    );
    assert!(
        check_internal_uncounted_reads(&db_src, &mut_1j_adapter).is_err(),
        "PLANTED BUG 1J (adapter begin_read regression) SURVIVED!"
    );
    let mut_1j_sess = db_src.replace(
        "db.begin_read_inner(At::BlockHash(parent.hash), false)",
        "db.begin_read(At::BlockHash(parent.hash))",
    );
    assert!(
        check_internal_uncounted_reads(&mut_1j_sess, &adapter_src).is_err(),
        "PLANTED BUG 1J (session begin_read regression) SURVIVED!"
    );

    // Gate 1K (Audit #14 P2-7): Removing `soundness_runtime_counters()`, `ring_snapshot_info()`,
    // or `published_lidx()` inside `project_real_db_state` (while comments and unrelated tests
    // still contain those strings!) MUST be caught by `check_m58_trace_projector_anchors`!
    let trace_src =
        std::fs::read_to_string(root.join("soundness/tests/m58_refinement_trace.rs")).unwrap();
    check_m58_trace_projector_anchors(&trace_src).unwrap();
    let mut_1k_counters = trace_src.replacen("db.soundness_runtime_counters()", "(0, 0)", 1);
    assert!(
        check_m58_trace_projector_anchors(&mut_1k_counters).is_err(),
        "PLANTED BUG 1K (removed soundness_runtime_counters in project_real_db_state) SURVIVED!"
    );
    let mut_1k_ring = trace_src.replacen(
        "snap.ring_snapshot_info()",
        "(0, BlockId::default(), PageRef::NULL, PageRef::NULL, 4, Vec::new(), 0)",
        1,
    );
    assert!(
        check_m58_trace_projector_anchors(&mut_1k_ring).is_err(),
        "PLANTED BUG 1K (removed ring_snapshot_info in project_real_db_state) SURVIVED!"
    );
    let mut_1k_lidx = trace_src.replacen("snap.published_lidx()", "None", 1);
    assert!(
        check_m58_trace_projector_anchors(&mut_1k_lidx).is_err(),
        "PLANTED BUG 1K (removed published_lidx in project_real_db_state) SURVIVED!"
    );
}

#[test]
fn planted_bug_2_merkle_and_proof_verifiers_catch_forged_crc_and_value_tampering() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"planted-merkle-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .cache_bytes(2 * 1024 * 1024);
    let db = Database::create_v6(store.clone(), cfg, genesis).unwrap();

    let acct = AccountHash(keccak256(b"planted-merkle-acct"));
    let slot = SlotHash(keccak256(b"planted-merkle-slot"));
    let orig_balance = U256::from_u64(0x1122_3344_5566_7788);
    let orig_slot_val = U256::from_u64(0xCAFE_BABE);
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"planted-merkle-blk-1"),
            accounts: vec![(
                acct,
                Some(AccountState {
                    nonce: 7,
                    balance: orig_balance,
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )],
            storage: vec![(acct, vec![(slot, Some(orig_slot_val))])],
            wiped_storages: Vec::new(),
        })
        .unwrap();
    db.checkpoint_through(rec.visible.block.hash).unwrap();
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap(),
        rec.visible.block.state_root
    );

    // Gate 2A: Forged-CRC RootPage `state_root` tamper -> MUST fail specifically with StateRootMismatch!
    {
        let cloned = Arc::new(store.crash_drop_all_unsynced());
        let active_slot = db.durable_head().generation & 1;
        let raw = cloned
            .read_pages(&[active_slot])
            .unwrap()
            .outcomes
            .pop()
            .unwrap()
            .unwrap();
        let (mut root, major) = RootPage::decode_with_major(&raw, active_slot).unwrap();
        root.state_root.0[0] ^= 0xFF;
        let forged = root.encode_with_major(major).unwrap();
        cloned
            .write_pages(&[WritePage {
                id: active_slot,
                data: &forged,
            }])
            .unwrap();
        cloned.sync_data().unwrap();

        let tampered_db = Database::open(cloned, cfg).unwrap();
        let err = tampered_db.verify_inline_merkle_v2().unwrap_err();
        assert!(
            matches!(err, DbError::Diff(DiffError::StateRootMismatch { .. })),
            "PLANTED BUG 2A: expected DiffError::StateRootMismatch, got {err:?}"
        );
    }

    // Gate 2B: Forged-CRC `DataV5` leaf balance tamper (verify decoded balance ACTUALLY changed
    //          while page still decodes cleanly with valid CRC32C!) -> Merkle verifier MUST catch!
    {
        let cloned = Arc::new(store.crash_drop_all_unsynced());
        let total_pages = cloned.len_bytes().unwrap() / PAGE_SIZE as u64;
        let target_bytes = 0x1122_3344_5566_7788u64.to_be_bytes();
        let mut mutated_pid = None;
        for pid in 2..total_pages {
            let raw = cloned
                .read_pages(&[pid])
                .unwrap()
                .outcomes
                .pop()
                .unwrap()
                .unwrap();
            if raw[4] == PageKind::DataV5 as u8
                && let Some(pos) = raw.0.windows(8).position(|w| w == target_bytes)
            {
                let mut page = AlignedPage::zeroed();
                page.0.copy_from_slice(&raw.0);
                page.0[pos + 7] ^= 0x01; // 0x1122_3344_5566_7788 -> 0x1122_3344_5566_7789!
                let forged_crc = page_crc32c(&page.0, 8);
                page.0[8..12].copy_from_slice(&forged_crc.to_le_bytes());

                // Prove the mutated page is structurally valid & decodes to the NEW balance!
                let view = KvPageView::decode(
                    &page,
                    Some(PageRef::new(pid, 1)),
                    Some(PageKind::DataV5),
                    None,
                )
                .unwrap();
                let mut saw_tampered_bal = false;
                for i in 0..view.len() {
                    let k = view.key_at(i);
                    if k.tag == KeyTag::FlatAccount {
                        view.with_value_at(i, |v| {
                            let (row, _) = FlatAccountRow::decode_for_format(v, true).unwrap();
                            if row.account.balance == U256::from_u64(0x1122_3344_5566_7789) {
                                saw_tampered_bal = true;
                            }
                        });
                    }
                }
                assert!(
                    saw_tampered_bal,
                    "expected valid decoded DataV5 page with mutated balance 0x1122_3344_5566_7789"
                );

                cloned
                    .write_pages(&[WritePage {
                        id: pid,
                        data: &page,
                    }])
                    .unwrap();
                cloned.sync_data().unwrap();
                mutated_pid = Some(pid);
                break;
            }
        }
        assert!(mutated_pid.is_some(), "expected DataV5 leaf containing balance bytes");
        let tampered_db = Database::open(cloned, cfg).unwrap();
        let err = tampered_db.verify_inline_merkle_v2().unwrap_err();
        assert!(
            matches!(err, DbError::Diff(DiffError::StateRootMismatch { .. })),
            "PLANTED BUG 2B: expected DiffError::StateRootMismatch after forged-CRC balance tamper, got {err:?}"
        );
    }

    // Gate 2C: Verify baseline `verify_mpt_proof` returns EXACT RLP(0xCAFE_BABE), then tamper 1
    //          bit -> MUST fail specifically with `ProofError::HashMismatch` or `InvalidRlp`!
    {
        let snap = db.begin_read(At::Head).unwrap();
        let mut proof = snap.get_proof_v6(acct, &[slot]).unwrap();
        let storage_root = proof.state.expect("account present").storage_root;
        let verified_rlp = verify_mpt_proof(
            storage_root,
            &NibblePath::from_h256(&slot.0),
            &proof.storage_proofs[0].proof,
        )
        .unwrap()
        .expect("inclusion proof");
        assert_eq!(verified_rlp, encode_storage_slot_rlp(orig_slot_val));

        let last_node = proof.storage_proofs[0].proof.last_mut().unwrap();
        *last_node.last_mut().unwrap() ^= 0x01;
        let err = verify_mpt_proof(
            storage_root,
            &NibblePath::from_h256(&slot.0),
            &proof.storage_proofs[0].proof,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ProofError::HashMismatch { .. } | ProofError::MalformedRlp { .. }
            ),
            "PLANTED BUG 2C: expected ProofError::HashMismatch/MalformedRlp, got {err:?}"
        );
    }

    db.shutdown().unwrap();
}

#[test]
fn planted_bug_3_reorg_db_and_executable_tla_trace_catch_all_violations() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"planted-reorg-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .ring_capacity(8)
        .auto_checkpoint(false)
        .async_checkpoint(false);
    let db = Database::create_v6(store, cfg, genesis).unwrap();

    let r1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"planted-reorg-blk-1-A"),
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        })
        .unwrap();

    // Gate 3A: Equal-height competing fork WITHOUT rollback -> `DbError::ParentMismatch`
    assert!(matches!(
        db.commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: keccak256(b"planted-reorg-blk-1-B"),
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        }),
        Err(DbError::ParentMismatch { .. })
    ));

    // Gate 3B: Rollback past durable floor -> `RingError::BeyondRollbackFloor`
    db.checkpoint_through(r1.visible.block.hash).unwrap();
    assert!(matches!(
        db.rollback(1),
        Err(DbError::Ring(RingError::BeyondRollbackFloor { .. }))
    ));

    // Gate 3C: Forged parent_hash at matching height -> `DbError::ParentMismatch`
    let mut bad_parent = r1.visible.block;
    bad_parent.hash.0[0] ^= 0x01;
    assert!(matches!(
        db.commit_flat_v2(FlatBlockUpdate {
            parent: bad_parent,
            block_number: 2,
            block_hash: keccak256(b"planted-reorg-blk-2-bad"),
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        }),
        Err(DbError::ParentMismatch { .. })
    ));
    db.shutdown().unwrap();

    // Gates 3D–3K: Executable `m58_trace::check_next_step` MUST REJECT illegal TLA+ transitions
    // AND every UNCHANGED-field violation!
    let b1 = r1.visible.block;
    let b2 = BlockId {
        number: 2,
        hash: keccak256(b"b2"),
        state_root: keccak256(b"b2-changed-state-root"),
    };
    let b2_noop = BlockId {
        number: 2,
        hash: keccak256(b"b2-noop"),
        state_root: b1.state_root,
    };
    let b3 = BlockId {
        number: 3,
        hash: keccak256(b"b3"),
        state_root: keccak256(b"b3-changed-state-root"),
    };
    let base_st = ProjectedM58State {
        disk_gen: 1,
        durable: b1,
        physical_root: PageRef::new(2, 1),
        merkle_root: PageRef::new(3, 1),
        next_id: 16,
        ring_chain: vec![(b1, b2)],
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: true,
        lidx_snap_gen: 1,
        lidx_bound_gen: 1,
        lidx_bound_root: PageRef::new(2, 1),
        lidx_max_pid: 15,
        retired_leaves: 0,
        delta_spans: 0,
        active_readers: 0,
        crashed: false,
    };

    // Gate 3D: Illegal `AsyncCkptStart` with `rollback_floor == 0` -> REJECTED!
    let mut illegal_start = base_st.clone();
    illegal_start.ckpt_in_flight = 1;
    assert!(check_next_step(&base_st, &illegal_start, "AsyncCkptStart", 8, 2).is_err());

    // Gate 3E (auto-checkpoint mode): Illegal `AsyncCkptStart` with partial capture
    // (`ckpt_in_flight=1` when `rollback_floor=2`) -> REJECTED! (Manual `auto_checkpoint=false`
    // partial `checkpoint_through(target)` is outside this auto-checkpoint model's scope.)
    let mut floor2_st = base_st.clone();
    floor2_st.ring_chain = vec![(b1, b2), (b2, b3)];
    floor2_st.rollback_floor = 2;
    let mut partial_start = floor2_st.clone();
    partial_start.ckpt_in_flight = 1;
    assert!(check_next_step(&floor2_st, &partial_start, "AsyncCkptStart", 8, 2).is_err());

    // Gate 3F: Illegal `AsyncCkptComplete` without `AsyncCkptStart` (`ckpt_in_flight == 0`) -> REJECTED!
    let mut illegal_complete = base_st.clone();
    illegal_complete.disk_gen = 2;
    illegal_complete.durable = b2;
    illegal_complete.ring_chain.clear();
    illegal_complete.lidx_bound_gen = 2;
    assert!(check_next_step(&base_st, &illegal_complete, "AsyncCkptComplete", 8, 2).is_err());

    // Gate 3G: Illegal `ReorgRollback` past `rollback_floor = 1` -> REJECTED!
    let mut sealed_st = base_st.clone();
    sealed_st.rollback_floor = 1;
    let mut illegal_rb = sealed_st.clone();
    illegal_rb.ring_chain.clear();
    assert!(check_next_step(&sealed_st, &illegal_rb, "ReorgRollback", 8, 2).is_err());

    // Gate 3H: `ReaderEnd` illegally detaching `.lidx` -> REJECTED!
    let mut reader_st = base_st.clone();
    reader_st.active_readers = 1;
    let mut bad_reader_end = reader_st.clone();
    bad_reader_end.active_readers = 0;
    bad_reader_end.lidx_attached = false;
    bad_reader_end.lidx_snap_gen = 0;
    bad_reader_end.lidx_bound_gen = 0;
    bad_reader_end.lidx_bound_root = PageRef::NULL;
    bad_reader_end.lidx_max_pid = 0;
    assert!(check_next_step(&reader_st, &bad_reader_end, "ReaderEnd", 8, 2).is_err());

    // Gate 3I: `CommitBlock` illegally mutating `active_readers` -> REJECTED!
    let mut bad_commit = base_st.clone();
    bad_commit.ring_chain.push((b2, b3));
    bad_commit.active_readers = 1;
    assert!(check_next_step(&base_st, &bad_commit, "CommitBlock", 8, 2).is_err());

    // Gate 3J: `RebuildLidx` illegally mutating ONLY `durable` (both prev & next pass standalone
    //          `check_invariants`!) -> REJECTED strictly by RebuildLidx UNCHANGED check!
    let mut detached_empty = base_st.clone();
    detached_empty.ring_chain.clear();
    detached_empty.lidx_attached = false;
    detached_empty.lidx_snap_gen = 0;
    detached_empty.lidx_bound_gen = 0;
    detached_empty.lidx_bound_root = PageRef::NULL;
    detached_empty.lidx_max_pid = 0;
    let mut bad_rebuild = detached_empty.clone();
    bad_rebuild.durable = b2;
    bad_rebuild.lidx_attached = true;
    bad_rebuild.lidx_snap_gen = detached_empty.disk_gen;
    bad_rebuild.lidx_bound_gen = detached_empty.disk_gen;
    bad_rebuild.lidx_bound_root = detached_empty.physical_root;
    bad_rebuild.lidx_max_pid = detached_empty.next_id - 1;
    assert!(check_invariants(&detached_empty, 8).is_ok());
    assert!(check_invariants(&bad_rebuild, 8).is_ok());
    assert!(check_next_step(&detached_empty, &bad_rebuild, "RebuildLidx", 8, 2).is_err());

    // Positive Gate 3J-refresh: Attached-to-attached `RebuildLidx` refresh (`snap_gen=0 < disk_gen=1`) PASSES!
    let mut stale_attached = base_st.clone();
    stale_attached.ring_chain.clear();
    stale_attached.lidx_snap_gen = 0;
    stale_attached.lidx_max_pid = 10;
    stale_attached.retired_leaves = 1;
    stale_attached.delta_spans = 1;
    let mut refreshed_attached = stale_attached.clone();
    refreshed_attached.lidx_snap_gen = 1;
    refreshed_attached.lidx_max_pid = stale_attached.next_id - 1;
    refreshed_attached.retired_leaves = 0;
    refreshed_attached.delta_spans = 0;
    assert!(check_next_step(&stale_attached, &refreshed_attached, "RebuildLidx", 8, 2).is_ok());

    // Gate 3K: `Recover` illegally mutating ONLY `physical_root` to an individually valid
    //          PageRef(4, 1) (both prev & next pass standalone `check_invariants`!) -> REJECTED!
    let crashed_st = ProjectedM58State {
        ring_chain: Vec::new(),
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: false,
        lidx_snap_gen: 0,
        lidx_bound_gen: 0,
        lidx_bound_root: PageRef::NULL,
        lidx_max_pid: 0,
        retired_leaves: 0,
        delta_spans: 0,
        active_readers: 0,
        crashed: true,
        ..base_st.clone()
    };
    let mut bad_recover = crashed_st.clone();
    bad_recover.crashed = false;
    bad_recover.physical_root = PageRef::new(4, 1); // individually valid (4 < next_id=16, gen=1 <= 1)!
    assert!(check_invariants(&crashed_st, 8).is_ok());
    assert!(check_invariants(&bad_recover, 8).is_ok());
    assert!(check_next_step(&crashed_st, &bad_recover, "Recover", 8, 2).is_err());

    // Gates 3L–3T: Invalid physical/merkle roots, unexplained `.lidx` detachment, lost physical
    // update on changed state_root, non-canonical detached metadata, and Merkle-only compaction!
    let mut inflight_st = base_st.clone();
    inflight_st.rollback_floor = 1;
    inflight_st.ckpt_in_flight = 1;
    let valid_ckpt_next = ProjectedM58State {
        disk_gen: 2,
        durable: b2,
        physical_root: PageRef::new(4, 2),
        merkle_root: PageRef::new(5, 2),
        next_id: 16,
        ring_chain: Vec::new(),
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: true,
        lidx_snap_gen: 1,
        lidx_bound_gen: 2,
        lidx_bound_root: PageRef::new(4, 2),
        lidx_max_pid: 15,
        retired_leaves: 1,
        delta_spans: 1,
        active_readers: 0,
        crashed: false,
    };
    assert!(check_next_step(&inflight_st, &valid_ckpt_next, "AsyncCkptComplete", 8, 2).is_ok());

    // Gate 3L: `AsyncCkptComplete` with NULL physical_root -> REJECTED!
    let mut bad_null_root = valid_ckpt_next.clone();
    bad_null_root.physical_root = PageRef::NULL;
    bad_null_root.lidx_bound_root = PageRef::NULL;
    assert!(check_next_step(&inflight_st, &bad_null_root, "AsyncCkptComplete", 8, 2).is_err());

    // Gate 3M: `AsyncCkptComplete` with reserved root-slot page ID (0 or 1) -> REJECTED!
    for reserved_pid in [0u64, 1u64] {
        let mut bad_res = valid_ckpt_next.clone();
        bad_res.physical_root = PageRef::new(reserved_pid, 2);
        bad_res.lidx_bound_root = bad_res.physical_root;
        assert!(check_next_step(&inflight_st, &bad_res, "AsyncCkptComplete", 8, 2).is_err());
    }

    // Gate 3N: `AsyncCkptComplete` with future birth_generation (99 > disk_gen 2) -> REJECTED!
    let mut bad_future_gen = valid_ckpt_next.clone();
    bad_future_gen.physical_root = PageRef::new(4, 99);
    bad_future_gen.lidx_bound_root = bad_future_gen.physical_root;
    assert!(check_next_step(&inflight_st, &bad_future_gen, "AsyncCkptComplete", 8, 2).is_err());

    // Gate 3O: Detached `.lidx` retaining non-canonical metadata (`delta_spans = 1`) -> REJECTED!
    let mut detached_inflight = inflight_st.clone();
    detached_inflight.lidx_attached = false;
    detached_inflight.lidx_snap_gen = 0;
    detached_inflight.lidx_bound_gen = 0;
    detached_inflight.lidx_bound_root = PageRef::NULL;
    detached_inflight.lidx_max_pid = 0;
    let mut bad_detached = valid_ckpt_next.clone();
    bad_detached.lidx_attached = false;
    bad_detached.lidx_snap_gen = 0;
    bad_detached.lidx_bound_gen = 0;
    bad_detached.lidx_bound_root = PageRef::NULL;
    bad_detached.lidx_max_pid = 0;
    bad_detached.retired_leaves = 0;
    bad_detached.delta_spans = 1; // non-canonical!
    assert!(check_next_step(&detached_inflight, &bad_detached, "AsyncCkptComplete", 8, 2).is_err());

    // Gate 3O-bis (P1-B): Unexplained `.lidx` detachment on ordinary `AsyncCkptComplete` when
    //                     retirement-cap overflow was unreachable (`0 + 14 <= 2_000_000`) -> REJECTED!
    let mut unexplained_detach = valid_ckpt_next.clone();
    unexplained_detach.lidx_attached = false;
    unexplained_detach.lidx_snap_gen = 0;
    unexplained_detach.lidx_bound_gen = 0;
    unexplained_detach.lidx_bound_root = PageRef::NULL;
    unexplained_detach.lidx_max_pid = 0;
    unexplained_detach.retired_leaves = 0;
    unexplained_detach.delta_spans = 0;
    assert!(check_invariants(&unexplained_detach, 8).is_ok());
    assert!(
        check_next_step(&inflight_st, &unexplained_detach, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3O-bis (unexplained .lidx detachment on AsyncCkptComplete) SURVIVED!"
    );

    // Gate 3P: Compaction:
    //   - Legitimate Merkle-only compaction (`physical_root` unchanged, `merkle_root` fresh at gen+1) PASSES!
    //   - Legitimate compaction WITH sealed backlog (`rollback_floor > 0`, `ckpt_in_flight == 0`) PASSES!
    //   - Neither tree changed -> REJECTED!
    //   - Stale-gen physical OR merkle root -> REJECTED!
    let mut compact_prev = base_st.clone();
    compact_prev.ring_chain.clear();
    let mut valid_merkle_only_compact = compact_prev.clone();
    valid_merkle_only_compact.disk_gen = 2;
    valid_merkle_only_compact.merkle_root = PageRef::new(9, 2); // distinct ID at disk_gen+1!
    valid_merkle_only_compact.lidx_attached = false;
    valid_merkle_only_compact.lidx_snap_gen = 0;
    valid_merkle_only_compact.lidx_bound_gen = 0;
    valid_merkle_only_compact.lidx_bound_root = PageRef::NULL;
    valid_merkle_only_compact.lidx_max_pid = 0;
    assert!(
        check_next_step(&compact_prev, &valid_merkle_only_compact, "CompactDetachLidx", 8, 2)
            .is_ok()
    );
    // Compaction with sealed backlog (`rollback_floor == 1`, `ckpt_in_flight == 0`) preserves floor!
    let mut compact_sealed_prev = base_st.clone();
    compact_sealed_prev.rollback_floor = 1;
    let mut compact_sealed_next = compact_sealed_prev.clone();
    compact_sealed_next.disk_gen = 2;
    compact_sealed_next.physical_root = PageRef::new(9, 2);
    compact_sealed_next.lidx_attached = false;
    compact_sealed_next.lidx_snap_gen = 0;
    compact_sealed_next.lidx_bound_gen = 0;
    compact_sealed_next.lidx_bound_root = PageRef::NULL;
    compact_sealed_next.lidx_max_pid = 0;
    assert!(
        check_next_step(&compact_sealed_prev, &compact_sealed_next, "CompactDetachLidx", 8, 2)
            .is_ok()
    );
    let mut bad_compact_neither_root = valid_merkle_only_compact.clone();
    bad_compact_neither_root.merkle_root = compact_prev.merkle_root;
    assert!(
        check_next_step(&compact_prev, &bad_compact_neither_root, "CompactDetachLidx", 8, 2)
            .is_err()
    );
    let mut bad_compact_stale_phys = bad_compact_neither_root.clone();
    bad_compact_stale_phys.physical_root = PageRef::new(9, 1); // stale gen 1 != 2!
    assert!(
        check_next_step(&compact_prev, &bad_compact_stale_phys, "CompactDetachLidx", 8, 2).is_err()
    );
    let mut bad_compact_stale_merkle = bad_compact_neither_root.clone();
    bad_compact_stale_merkle.merkle_root = PageRef::new(9, 1); // stale gen 1 != 2!
    assert!(
        check_next_step(&compact_prev, &bad_compact_stale_merkle, "CompactDetachLidx", 8, 2)
            .is_err()
    );

    // Gate 3Q: Out-of-bounds `physical_root.id >= next_id` on checkpoint & compaction -> REJECTED!
    let mut bad_oob_ckpt = valid_ckpt_next.clone();
    bad_oob_ckpt.physical_root = PageRef::new(16, 2);
    bad_oob_ckpt.lidx_bound_root = bad_oob_ckpt.physical_root;
    assert!(check_next_step(&inflight_st, &bad_oob_ckpt, "AsyncCkptComplete", 8, 2).is_err());
    let mut bad_oob_compact = bad_compact_neither_root.clone();
    bad_oob_compact.physical_root = PageRef::new(16, 2);
    assert!(check_next_step(&compact_prev, &bad_oob_compact, "CompactDetachLidx", 8, 2).is_err());

    // Gate 3R: Same-ID AND Cross-Tree CoW violations + dropped v6 Merkle root on checkpoint,
    //          compaction, AND post-Barrier-2 PowerCut -> ALL REJECTED!
    //          (Prev roots are physical=(2,1), merkle=(3,1).)
    for (bad_phys, bad_merkle, tag) in [
        (PageRef::new(2, 2), PageRef::new(5, 2), "same-id physical"),
        (PageRef::new(4, 2), PageRef::new(3, 2), "same-id merkle"),
        (PageRef::new(4, 2), PageRef::new(4, 2), "duplicate page ownership"),
        (PageRef::new(4, 2), PageRef::new(2, 2), "merkle overwrites prev physical"),
        (PageRef::new(3, 2), PageRef::new(2, 2), "cross-tree CoW swap"),
        (PageRef::new(4, 2), PageRef::NULL, "dropped mandatory v6 merkle_root"),
    ] {
        let mut bad_ckpt = valid_ckpt_next.clone();
        bad_ckpt.physical_root = bad_phys;
        bad_ckpt.merkle_root = bad_merkle;
        bad_ckpt.lidx_bound_root = bad_phys;
        assert!(
            check_next_step(&inflight_st, &bad_ckpt, "AsyncCkptComplete", 8, 2).is_err(),
            "PLANTED BUG 3R (AsyncCkptComplete: {tag}) SURVIVED!"
        );

        let mut bad_comp = bad_compact_neither_root.clone();
        bad_comp.physical_root = bad_phys;
        bad_comp.merkle_root = bad_merkle;
        assert!(
            check_next_step(&compact_prev, &bad_comp, "CompactDetachLidx", 8, 2).is_err(),
            "PLANTED BUG 3R (CompactDetachLidx: {tag}) SURVIVED!"
        );

        let bad_b2_crashed = ProjectedM58State {
            disk_gen: 2,
            durable: b2,
            physical_root: bad_phys,
            merkle_root: bad_merkle,
            next_id: 16,
            ring_chain: Vec::new(),
            rollback_floor: 0,
            ckpt_in_flight: 0,
            lidx_attached: false,
            lidx_snap_gen: 0,
            lidx_bound_gen: 0,
            lidx_bound_root: PageRef::NULL,
            lidx_max_pid: 0,
            retired_leaves: 0,
            delta_spans: 0,
            active_readers: 0,
            crashed: true,
        };
        let bad_b2_precomp = PrecomputedLidxMeta {
            snap_gen: 1,
            bound_gen: 2,
            bound_root: bad_phys,
            max_pid: 15,
            retired_leaves: 1,
            delta_spans: 1,
        };
        assert!(
            check_post_barrier2_powercut(
                &inflight_st,
                &bad_b2_crashed,
                Some(bad_b2_precomp),
                8,
                2
            )
            .is_err(),
            "PLANTED BUG 3R (check_post_barrier2_powercut: {tag}) SURVIVED!"
        );
    }

    // Gate 3S: `check_post_barrier2_powercut` + Quarantine & Page-Space bounds:
    //   - Positive: normal attached `(true, Some(valid_precomp))`, concurrent detach `(false, Some(valid_precomp))`,
    //     and physically REACHABLE retirement-cap overflow `(true, None)` (`snap_gen=0, disk_gen=1,
    //     next_id=2_000_100, lidx_max_pid=2_000_050, retired_leaves=MAX_RETIRED_LEAVES`)!
    //   - Negative: unexplained `(true, None)`, mismatched `bound_root`, lost physical update,
    //     lost merkle_root update, allocator `next_id` clipping quarantined previous roots,
    //     unchanged-physical-root `.lidx` detachment even at huge `next_id`, and impossible
    //     `retired_leaves = 1_000` / `delta_spans = 1_000` at `next_id = 16`!
    let post_b2_crashed = ProjectedM58State {
        disk_gen: 2,
        durable: b2,
        physical_root: PageRef::new(4, 2),
        merkle_root: PageRef::new(5, 2),
        next_id: 16,
        ring_chain: Vec::new(),
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: false,
        lidx_snap_gen: 0,
        lidx_bound_gen: 0,
        lidx_bound_root: PageRef::NULL,
        lidx_max_pid: 0,
        retired_leaves: 0,
        delta_spans: 0,
        active_readers: 0,
        crashed: true,
    };
    let valid_precomp = PrecomputedLidxMeta {
        snap_gen: 1,
        bound_gen: 2,
        bound_root: PageRef::new(4, 2),
        max_pid: 15,
        retired_leaves: 1,
        delta_spans: 1,
    };
    assert!(
        check_post_barrier2_powercut(&inflight_st, &post_b2_crashed, Some(valid_precomp), 8, 2)
            .is_ok()
    );
    assert!(
        check_post_barrier2_powercut(
            &detached_inflight,
            &post_b2_crashed,
            Some(valid_precomp),
            8,
            2
        )
        .is_ok()
    );
    // Physically reachable retirement-cap overflow constructed DIRECTLY via real `EpochAllocator`:
    //   - Gen 0 bulk load allocated `2..=2_000_050` (`lidx_snap_gen=0`, `lidx_max_pid=2_000_050`),
    //   - Gen 1 CoW allocates new physical/merkle roots from `EpochAllocator`, retires
    //     `MAX_RETIRED_LEAVES` (`2_000_000`) distinct base physical pages (`2` + `4..=2_000_002`)
    //     plus old Merkle root `3`, and finalizes via `EpochAllocator::finalize_checkpoint`
    //     (exact `gen1_next_id = 2_000_054`!),
    //   - Gen 2 CoW allocates new roots from the same `EpochAllocator`, retires `gen1` roots plus
    //     base page `2_000_003` (`<= lidx_max_pid`), overflowing `MAX_RETIRED_LEAVES` -> detach!
    let mut cap_alloc = EpochAllocator::new(2_000_051);
    let gen1_phys_pid = cap_alloc.alloc_one(0);
    let gen1_merkle_pid = cap_alloc.alloc_one(0);
    let mut gen1_retired: Vec<u64> = Vec::with_capacity(MAX_RETIRED_LEAVES + 1);
    gen1_retired.push(2); // old physical FanOut root
    gen1_retired.push(3); // old Merkle FanOut root
    gen1_retired.extend(4u64..=(MAX_RETIRED_LEAVES as u64 + 2)); // 1_999_999 base physical pages
    cap_alloc
        .finalize_checkpoint(&gen1_retired, 1, 0)
        .expect("gen-1 EpochAllocator finalize must succeed");
    let gen1_next_id = cap_alloc.next_id();
    assert_eq!(gen1_next_id, 2_000_054);

    let gen2_phys_pid = cap_alloc.alloc_one(0);
    let gen2_merkle_pid = cap_alloc.alloc_one(0);
    cap_alloc
        .finalize_checkpoint(&[gen1_phys_pid, gen1_merkle_pid, 2_000_003], 2, 0)
        .expect("gen-2 EpochAllocator finalize must succeed");
    let gen2_next_id = cap_alloc.next_id();

    let mut cap_full_inflight = inflight_st.clone();
    cap_full_inflight.physical_root = PageRef::new(gen1_phys_pid, 1);
    cap_full_inflight.merkle_root = PageRef::new(gen1_merkle_pid, 1);
    cap_full_inflight.next_id = gen1_next_id;
    cap_full_inflight.lidx_snap_gen = 0;
    cap_full_inflight.lidx_bound_root = PageRef::new(gen1_phys_pid, 1);
    cap_full_inflight.lidx_max_pid = 2_000_050;
    cap_full_inflight.retired_leaves = MAX_RETIRED_LEAVES;
    let mut cap_full_crashed = post_b2_crashed.clone();
    cap_full_crashed.physical_root = PageRef::new(gen2_phys_pid, 2);
    cap_full_crashed.merkle_root = PageRef::new(gen2_merkle_pid, 2);
    cap_full_crashed.next_id = gen2_next_id;
    assert!(check_invariants(&cap_full_inflight, 8).is_ok());
    assert!(
        check_post_barrier2_powercut(&cap_full_inflight, &cap_full_crashed, None, 8, 2).is_ok()
    );
    // Boundary checks (incl. Audit #17 P2-5 continuously-live base Merkle root exclusion):
    // - `lidx_max_pid = MAX_RETIRED_LEAVES + 1`: only `MAX_RETIRED_LEAVES` ordinary pages total,
    // - `lidx_max_pid = MAX_RETIRED_LEAVES + 2` (fresh dual-tree base): `MAX_RETIRED_LEAVES + 1`
    //   ordinary pages minus 1 continuously-live Merkle root = `MAX_RETIRED_LEAVES` eligible pages!
    // Both MUST REJECT unexplained `.lidx` detachment in PowerCut AND AsyncCkptComplete!
    for boundary_max_pid in [
        (MAX_RETIRED_LEAVES as u64) + 1,
        (MAX_RETIRED_LEAVES as u64) + 2,
    ] {
        let mut cap_boundary_inflight = cap_full_inflight.clone();
        cap_boundary_inflight.physical_root = PageRef::new(2, 1);
        cap_boundary_inflight.merkle_root = PageRef::new(3, 1);
        cap_boundary_inflight.next_id = boundary_max_pid + 1;
        cap_boundary_inflight.lidx_snap_gen = 1;
        cap_boundary_inflight.lidx_bound_root = PageRef::new(2, 1);
        cap_boundary_inflight.lidx_max_pid = boundary_max_pid;
        cap_boundary_inflight.retired_leaves = 0;
        let mut cap_boundary_crashed = post_b2_crashed.clone();
        cap_boundary_crashed.next_id = boundary_max_pid + 1;
        assert!(check_invariants(&cap_boundary_inflight, 8).is_ok());
        assert!(check_invariants(&cap_boundary_crashed, 8).is_ok());
        assert!(
            check_post_barrier2_powercut(&cap_boundary_inflight, &cap_boundary_crashed, None, 8, 2)
                .is_err(),
            "PLANTED BUG 3S (boundary lidx_max_pid={boundary_max_pid} detachment in PowerCut) SURVIVED!"
        );
        let mut cap_boundary_detach_ckpt = valid_ckpt_next.clone();
        cap_boundary_detach_ckpt.next_id = boundary_max_pid + 1;
        cap_boundary_detach_ckpt.lidx_attached = false;
        cap_boundary_detach_ckpt.lidx_snap_gen = 0;
        cap_boundary_detach_ckpt.lidx_bound_gen = 0;
        cap_boundary_detach_ckpt.lidx_bound_root = PageRef::NULL;
        cap_boundary_detach_ckpt.lidx_max_pid = 0;
        cap_boundary_detach_ckpt.retired_leaves = 0;
        cap_boundary_detach_ckpt.delta_spans = 0;
        assert!(check_invariants(&cap_boundary_detach_ckpt, 8).is_ok());
        assert!(
            check_next_step(
                &cap_boundary_inflight,
                &cap_boundary_detach_ckpt,
                "AsyncCkptComplete",
                8,
                2
            )
            .is_err(),
            "PLANTED BUG 3S (boundary lidx_max_pid={boundary_max_pid} detachment in AsyncCkptComplete) SURVIVED!"
        );
    }
    // Audit #20 P2-5: Detachment with huge `lidx_max_pid = MAX_RETIRED_LEAVES + 5` but tiny
    // post-checkpoint page range (`next.next_id = 16`, fresh base `prev.retired_leaves = 0`)
    // CANNOT generate 2M newly quarantined retirements -> REJECTED in BOTH AsyncCkptComplete AND PowerCut!
    let mut tiny_next_id_inflight = inflight_st.clone();
    tiny_next_id_inflight.lidx_max_pid = (MAX_RETIRED_LEAVES as u64) + 5;
    tiny_next_id_inflight.next_id = (MAX_RETIRED_LEAVES as u64) + 6;
    let mut tiny_next_id_detach = valid_ckpt_next.clone();
    tiny_next_id_detach.next_id = 16;
    tiny_next_id_detach.lidx_attached = false;
    tiny_next_id_detach.lidx_snap_gen = 0;
    tiny_next_id_detach.lidx_bound_gen = 0;
    tiny_next_id_detach.lidx_bound_root = PageRef::NULL;
    tiny_next_id_detach.lidx_max_pid = 0;
    tiny_next_id_detach.retired_leaves = 0;
    tiny_next_id_detach.delta_spans = 0;
    let mut tiny_next_id_crashed = post_b2_crashed.clone();
    tiny_next_id_crashed.next_id = 16;
    assert!(check_invariants(&tiny_next_id_inflight, 8).is_ok());
    assert!(check_invariants(&tiny_next_id_detach, 8).is_ok());
    assert!(check_invariants(&tiny_next_id_crashed, 8).is_ok());
    assert!(
        check_next_step(
            &tiny_next_id_inflight,
            &tiny_next_id_detach,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3S (Audit #20 P2-5: fresh detachment with next_id=16 in AsyncCkptComplete) SURVIVED!"
    );
    assert!(
        check_post_barrier2_powercut(&tiny_next_id_inflight, &tiny_next_id_crashed, None, 8, 2)
            .is_err(),
        "PLANTED BUG 3S (Audit #20 P2-5: fresh detachment with next_id=16 in PowerCut) SURVIVED!"
    );
    // Audit #21 P2-3: Small previous allocator (`prev.next_id = 16`) growing massively to
    // `next.next_id = 2_000_006` CANNOT retire pages outside `2..prev.next_id`!
    // Must be REJECTED for attached `retired_leaves: 1 -> 15` AND for detached cap-overflow
    // in BOTH `AsyncCkptComplete` AND `check_post_barrier2_powercut`!
    let mut grow_prev = inflight_st.clone();
    grow_prev.disk_gen = 4;
    grow_prev.physical_root = PageRef::new(2, 4);
    grow_prev.merkle_root = PageRef::new(3, 4);
    grow_prev.next_id = 16;
    grow_prev.lidx_snap_gen = 1;
    grow_prev.lidx_bound_gen = 4;
    grow_prev.lidx_bound_root = PageRef::new(2, 4);
    grow_prev.lidx_max_pid = (MAX_RETIRED_LEAVES as u64) + 5;
    grow_prev.retired_leaves = 1;
    grow_prev.delta_spans = 0;
    let mut grow_next_attached = valid_ckpt_next.clone();
    grow_next_attached.disk_gen = 5;
    grow_next_attached.physical_root = PageRef::new(4, 5);
    grow_next_attached.merkle_root = PageRef::new(5, 5);
    grow_next_attached.next_id = (MAX_RETIRED_LEAVES as u64) + 6;
    grow_next_attached.lidx_snap_gen = 1;
    grow_next_attached.lidx_bound_gen = 5;
    grow_next_attached.lidx_bound_root = PageRef::new(4, 5);
    grow_next_attached.lidx_max_pid = (MAX_RETIRED_LEAVES as u64) + 5;
    grow_next_attached.retired_leaves = 15; // newly_retired = 14 > max_new_retirements(11)!
    grow_next_attached.delta_spans = 0;
    assert!(check_invariants(&grow_prev, 8).is_ok());
    assert!(check_invariants(&grow_next_attached, 8).is_ok());
    assert!(
        check_next_step(&grow_prev, &grow_next_attached, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3S (Audit #21 P2-3: attached newly_retired exceeding prev.next_id range) SURVIVED!"
    );
    let mut grow_next_detach = grow_next_attached.clone();
    grow_next_detach.lidx_attached = false;
    grow_next_detach.lidx_snap_gen = 0;
    grow_next_detach.lidx_bound_gen = 0;
    grow_next_detach.lidx_bound_root = PageRef::NULL;
    grow_next_detach.lidx_max_pid = 0;
    grow_next_detach.retired_leaves = 0;
    grow_next_detach.delta_spans = 0;
    let mut grow_next_crashed = post_b2_crashed.clone();
    grow_next_crashed.disk_gen = 5;
    grow_next_crashed.physical_root = PageRef::new(4, 5);
    grow_next_crashed.merkle_root = PageRef::new(5, 5);
    grow_next_crashed.next_id = (MAX_RETIRED_LEAVES as u64) + 6;
    assert!(check_invariants(&grow_next_detach, 8).is_ok());
    assert!(check_invariants(&grow_next_crashed, 8).is_ok());
    assert!(
        check_next_step(&grow_prev, &grow_next_detach, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3S (Audit #21 P2-3: detached cap-overflow exceeding prev.next_id range) SURVIVED!"
    );
    assert!(
        check_post_barrier2_powercut(&grow_prev, &grow_next_crashed, None, 8, 2).is_err(),
        "PLANTED BUG 3S (Audit #21 P2-3: PowerCut detached cap-overflow exceeding prev.next_id range) SURVIVED!"
    );
    // Omitted mandatory physical-root retirement in post-Barrier-2 PowerCut (`retired_leaves=0`
    // after physical_root rewrite with fresh base `prev.retired_leaves == 0`) -> REJECTED!
    let mut bad_zero_ret_precomp = valid_precomp;
    bad_zero_ret_precomp.retired_leaves = 0;
    assert!(
        check_post_barrier2_powercut(
            &inflight_st,
            &post_b2_crashed,
            Some(bad_zero_ret_precomp),
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3S (omitted mandatory physical_root retirement in PowerCut) SURVIVED!"
    );
    // Unchanged-physical-root `.lidx` detachment MUST STILL BE REJECTED even at huge `next_id = 2_000_100`!
    let mut cap_full_noop_inflight = cap_full_inflight.clone();
    cap_full_noop_inflight.ring_chain = vec![(b1, b2_noop)];
    let mut cap_full_noop_crashed = cap_full_crashed.clone();
    cap_full_noop_crashed.durable = b2_noop;
    cap_full_noop_crashed.physical_root = cap_full_noop_inflight.physical_root;
    cap_full_noop_crashed.merkle_root = cap_full_noop_inflight.merkle_root;
    assert!(
        check_post_barrier2_powercut(&cap_full_noop_inflight, &cap_full_noop_crashed, None, 8, 2)
            .is_err(),
        "PLANTED BUG 3S (no-op .lidx detach on huge DB in post-Barrier-2 PowerCut) SURVIVED!"
    );
    let mut cap_full_noop_detach_ckpt = valid_ckpt_next.clone();
    cap_full_noop_detach_ckpt.durable = b2_noop;
    cap_full_noop_detach_ckpt.physical_root = cap_full_noop_inflight.physical_root;
    cap_full_noop_detach_ckpt.merkle_root = cap_full_noop_inflight.merkle_root;
    cap_full_noop_detach_ckpt.next_id = cap_full_noop_inflight.next_id;
    cap_full_noop_detach_ckpt.lidx_attached = false;
    cap_full_noop_detach_ckpt.lidx_snap_gen = 0;
    cap_full_noop_detach_ckpt.lidx_bound_gen = 0;
    cap_full_noop_detach_ckpt.lidx_bound_root = PageRef::NULL;
    cap_full_noop_detach_ckpt.lidx_max_pid = 0;
    cap_full_noop_detach_ckpt.retired_leaves = 0;
    cap_full_noop_detach_ckpt.delta_spans = 0;
    assert!(
        check_next_step(
            &cap_full_noop_inflight,
            &cap_full_noop_detach_ckpt,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3S (no-op .lidx detach on huge DB in AsyncCkptComplete) SURVIVED!"
    );
    // Unexplained `(true, None)` when cap unreachable -> REJECTED!
    assert!(
        check_post_barrier2_powercut(&inflight_st, &post_b2_crashed, None, 8, 2).is_err(),
        "PLANTED BUG 3S (unexplained .lidx detach in post-Barrier-2 PowerCut) SURVIVED!"
    );
    let mut bad_precomp_root = valid_precomp;
    bad_precomp_root.bound_root = PageRef::new(5, 2);
    assert!(
        check_post_barrier2_powercut(&inflight_st, &post_b2_crashed, Some(bad_precomp_root), 8, 2)
            .is_err(),
        "PLANTED BUG 3S (mismatched precomputed bound_root) SURVIVED!"
    );
    // Lost physical_root update in post-Barrier-2 PowerCut -> REJECTED!
    let mut lost_update_crashed = post_b2_crashed.clone();
    lost_update_crashed.physical_root = inflight_st.physical_root;
    let mut lost_update_precomp = valid_precomp;
    lost_update_precomp.bound_root = inflight_st.physical_root;
    assert!(
        check_post_barrier2_powercut(
            &inflight_st,
            &lost_update_crashed,
            Some(lost_update_precomp),
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3S (lost physical update in post-Barrier-2 PowerCut) SURVIVED!"
    );
    // Lost merkle_root update in post-Barrier-2 PowerCut -> REJECTED!
    let mut lost_merkle_crashed = post_b2_crashed.clone();
    lost_merkle_crashed.merkle_root = inflight_st.merkle_root;
    assert!(
        check_post_barrier2_powercut(
            &inflight_st,
            &lost_merkle_crashed,
            Some(valid_precomp),
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3S (lost merkle_root update in post-Barrier-2 PowerCut) SURVIVED!"
    );

    // Gate 3T: Stale-gen physical_root, lost physical_root, lost merkle_root, allocator quarantine
    //          clip, impossible page-space retired/delta counts, AND no-op `.lidx` mutation -> ALL REJECTED!
    let mut bad_stale_root = valid_ckpt_next.clone();
    bad_stale_root.physical_root = PageRef::new(4, 1);
    bad_stale_root.lidx_bound_root = bad_stale_root.physical_root;
    bad_stale_root.retired_leaves = 0;
    bad_stale_root.delta_spans = 0;
    assert!(check_invariants(&bad_stale_root, 8).is_ok());
    assert!(
        check_next_step(&inflight_st, &bad_stale_root, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (stale-gen physical_root substitution) SURVIVED!"
    );
    let mut bad_lost_update = valid_ckpt_next.clone();
    bad_lost_update.physical_root = inflight_st.physical_root;
    bad_lost_update.lidx_bound_root = inflight_st.physical_root;
    bad_lost_update.retired_leaves = inflight_st.retired_leaves;
    bad_lost_update.delta_spans = inflight_st.delta_spans;
    assert!(check_invariants(&bad_lost_update, 8).is_ok());
    assert!(
        check_next_step(&inflight_st, &bad_lost_update, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (lost physical update on changed state_root) SURVIVED!"
    );
    let mut bad_lost_merkle = valid_ckpt_next.clone();
    bad_lost_merkle.merkle_root = inflight_st.merkle_root;
    assert!(check_invariants(&bad_lost_merkle, 8).is_ok());
    assert!(
        check_next_step(&inflight_st, &bad_lost_merkle, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (lost merkle_root update on changed state_root) SURVIVED!"
    );
    // Quarantine clip: prev roots (14, 1)/(15, 1) clipped when `next.next_id` shrinks to 8!
    let mut high_root_prev = inflight_st.clone();
    high_root_prev.physical_root = PageRef::new(14, 1);
    high_root_prev.merkle_root = PageRef::new(15, 1);
    high_root_prev.lidx_bound_root = PageRef::new(14, 1);
    let mut clipped_ckpt = valid_ckpt_next.clone();
    clipped_ckpt.next_id = 8;
    assert!(check_invariants(&high_root_prev, 8).is_ok());
    assert!(check_invariants(&clipped_ckpt, 8).is_ok());
    assert!(
        check_next_step(&high_root_prev, &clipped_ckpt, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (allocator next_id clipping quarantined roots on checkpoint) SURVIVED!"
    );
    let mut clipped_crashed = post_b2_crashed.clone();
    clipped_crashed.next_id = 8;
    assert!(
        check_post_barrier2_powercut(&high_root_prev, &clipped_crashed, Some(valid_precomp), 8, 2)
            .is_err(),
        "PLANTED BUG 3T (allocator next_id clipping quarantined roots on PowerCut) SURVIVED!"
    );
    let mut high_compact_prev = high_root_prev.clone();
    high_compact_prev.ring_chain.clear();
    high_compact_prev.rollback_floor = 0;
    high_compact_prev.ckpt_in_flight = 0;
    let mut clipped_compact = bad_compact_neither_root.clone();
    clipped_compact.physical_root = PageRef::new(4, 2);
    clipped_compact.merkle_root = PageRef::new(5, 2);
    clipped_compact.next_id = 8;
    assert!(
        check_next_step(&high_compact_prev, &clipped_compact, "CompactDetachLidx", 8, 2).is_err(),
        "PLANTED BUG 3T (allocator next_id clipping quarantined roots on compaction) SURVIVED!"
    );
    // Structural M58 `.lidx` capacity & lifecycle invariants:
    // - `retired_leaves <= min(MAX_RETIRED_LEAVES, min(lidx_max_pid, u32::MAX) - 1)` (`15` -> REJECTED at `lidx_max_pid=15`),
    // - `delta_spans <= min(MAX_DELTA_LEAF_SPANS, next_id - 2)` (`15` -> REJECTED at `next_id=16`),
    // - Post-snapshot `physical_root` (`birth_gen > lidx_snap_gen`) with `lidx_max_pid <= u32::MAX`
    //   MUST have `retired_leaves >= 1` (`0` -> REJECTED),
    // - Continuously-live base `physical_root` (`birth_gen <= lidx_snap_gen`) MUST have
    //   `retired_leaves == 0 && delta_spans == 0` (Audit #15 P2-7 -> non-zero REJECTED!),
    // - High-page-ID (`> u32::MAX`) positive witness: `RetiredLeafSet::advance` ignores PIDs
    //   `> u32::MAX`, so rewriting a FanOut root above `u32::MAX` legitimately leaves `retired_leaves = 0`!
    let mut bad_zero_ret = valid_ckpt_next.clone();
    bad_zero_ret.retired_leaves = 0;
    assert!(check_invariants(&bad_zero_ret, 8).is_err());
    assert!(
        check_next_step(&inflight_st, &bad_zero_ret, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (omitted mandatory physical_root retirement on changed physical_root) SURVIVED!"
    );
    // Audit #18 P2-5, #19 P2-4, & #39 P2-2: Transition-specific + fresh-base joint attached
    // `AsyncCkptComplete` capacity bounds!
    // (a) When `prev` roots were born at gen 0 (`phys=2@0, merkle=3@0`, NO gen-1 rewrites):
    //     `2..16` (14) minus `{next_phys=4, next_merkle=5, prev_merkle=3}` (3) = **11**!
    //     - `delta_spans = 0`: `retired_leaves = 11` PASSES, `12` REJECTED!
    //     - `delta_spans = 1`: `retired_leaves = 10` PASSES, `11..` REJECTED!
    //     - `retired_leaves = 1`: `delta_spans = 10` PASSES, `11..` REJECTED!
    // (b) In `inflight_st` (`disk_gen=1, phys=2@1, merkle=3@1`): BOTH roots were rewritten at
    //     gen 1, so BOTH gen-0 predecessors remain quarantined at `disk_gen=2` (`+2` excluded
    //     pages -> `14 - 5 = 9` slots)!
    //     - `delta_spans = 0`: `retired_leaves = 9` PASSES, `10` REJECTED!
    //     - `delta_spans = 1`: `retired_leaves = 8` PASSES, `9..` REJECTED!
    //     - `retired_leaves = 1`: `delta_spans = 8` PASSES, `9..` REJECTED!
    let mut inflight_gen0_roots = inflight_st.clone();
    inflight_gen0_roots.physical_root = PageRef::new(2, 0);
    inflight_gen0_roots.merkle_root = PageRef::new(3, 0);
    inflight_gen0_roots.lidx_bound_root = inflight_gen0_roots.physical_root;
    let mut exact_max_ret_zero_delta = valid_ckpt_next.clone();
    exact_max_ret_zero_delta.retired_leaves = 11;
    exact_max_ret_zero_delta.delta_spans = 0;
    assert!(
        check_next_step(
            &inflight_gen0_roots,
            &exact_max_ret_zero_delta,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_ok()
    );
    let mut over_max_ret_zero_delta = exact_max_ret_zero_delta.clone();
    over_max_ret_zero_delta.retired_leaves = 12;
    assert!(
        check_next_step(
            &inflight_gen0_roots,
            &over_max_ret_zero_delta,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3T (fresh-base retired_leaves=12 with delta=0 exceeds 11) SURVIVED!"
    );
    let mut exact_max_ret_with_delta = valid_ckpt_next.clone();
    exact_max_ret_with_delta.retired_leaves = 10;
    exact_max_ret_with_delta.delta_spans = 1;
    assert!(
        check_next_step(
            &inflight_gen0_roots,
            &exact_max_ret_with_delta,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_ok()
    );
    for bad_ret in [11usize, 12, 13, 14, 15, 1_000] {
        let mut bad_r = valid_ckpt_next.clone();
        bad_r.retired_leaves = bad_ret;
        assert!(
            check_next_step(&inflight_gen0_roots, &bad_r, "AsyncCkptComplete", 8, 2).is_err(),
            "PLANTED BUG 3T (fresh-base retired_leaves={bad_ret} with delta=1 exceeds joint bound 10) SURVIVED!"
        );
    }
    let mut exact_max_delta = valid_ckpt_next.clone();
    exact_max_delta.delta_spans = 10;
    assert!(
        check_next_step(&inflight_gen0_roots, &exact_max_delta, "AsyncCkptComplete", 8, 2).is_ok()
    );
    for bad_delta in [11usize, 12, 13, 14, 15, 1_000] {
        let mut bad_d = valid_ckpt_next.clone();
        bad_d.delta_spans = bad_delta;
        assert!(
            check_next_step(&inflight_gen0_roots, &bad_d, "AsyncCkptComplete", 8, 2).is_err(),
            "PLANTED BUG 3T (delta_spans={bad_delta} exceeds transition non-root/non-quarantined page range 10) SURVIVED!"
        );
    }
    // Tight boundary for `inflight_st` (`phys=2@1, merkle=3@1` -> 2 gen-0 predecessors quarantined -> max 9):
    let mut gen1_ok_zero_delta = valid_ckpt_next.clone();
    gen1_ok_zero_delta.retired_leaves = 9;
    gen1_ok_zero_delta.delta_spans = 0;
    assert!(
        check_next_step(&inflight_st, &gen1_ok_zero_delta, "AsyncCkptComplete", 8, 2).is_ok()
    );
    let mut gen1_bad_zero_delta = gen1_ok_zero_delta.clone();
    gen1_bad_zero_delta.retired_leaves = 10;
    assert!(
        check_next_step(&inflight_st, &gen1_bad_zero_delta, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (gen-1 rewritten roots leave max 9 slots at gen 2, retired=10 must fail) SURVIVED!"
    );
    let mut gen1_ok_with_delta = valid_ckpt_next.clone();
    gen1_ok_with_delta.retired_leaves = 8;
    gen1_ok_with_delta.delta_spans = 1;
    assert!(
        check_next_step(&inflight_st, &gen1_ok_with_delta, "AsyncCkptComplete", 8, 2).is_ok()
    );
    let mut gen1_bad_with_delta = gen1_ok_with_delta.clone();
    gen1_bad_with_delta.retired_leaves = 9;
    assert!(
        check_next_step(&inflight_st, &gen1_bad_with_delta, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (gen-1 rewritten roots leave max 9 joint slots at gen 2, 9+1=10 must fail) SURVIVED!"
    );
    // Audit #20 P2-4 & Audit #21 P2-4:
    // (A) Abstract transition-arithmetic boundary witness for later checkpoints (`prev.retired_leaves > 0`):
    //     Uses `prev.physical_root = 6@3` (born at gen 3, so its predecessor was retired at gen 3
    //     and reclaimed by gen 5!) to isolate `newly_retired + delta_spans <= max_joint`:
    //     `prev=(phys=6@3, merkle=3@1, next_id=16, retired=4)` -> `next=(phys=4@5, merkle=5@5, next_id=16, retired=13)`:
    //     `newly_retired = 9`, `joint_excl = {4, 5, 3}` (3), `max_joint = 14 - 3 = 11` ->
    //     `delta_spans = 2` (`9 + 2 = 11`) PASSES, `delta_spans = 3` (`9 + 3 = 12`) REJECTED,
    //     and `retired_leaves = 14` REJECTED!
    let mut abs_later_prev = inflight_st.clone();
    abs_later_prev.disk_gen = 4;
    abs_later_prev.physical_root = PageRef::new(6, 3);
    abs_later_prev.merkle_root = PageRef::new(3, 1);
    abs_later_prev.next_id = 16;
    abs_later_prev.lidx_bound_gen = 4;
    abs_later_prev.lidx_bound_root = PageRef::new(6, 3);
    abs_later_prev.retired_leaves = 4;
    abs_later_prev.delta_spans = 1;
    let mut abs_later_next = valid_ckpt_next.clone();
    abs_later_next.disk_gen = 5;
    abs_later_next.physical_root = PageRef::new(4, 5);
    abs_later_next.merkle_root = PageRef::new(5, 5);
    abs_later_next.next_id = 16;
    abs_later_next.lidx_bound_gen = 5;
    abs_later_next.lidx_bound_root = PageRef::new(4, 5);
    abs_later_next.retired_leaves = 13;
    abs_later_next.delta_spans = 2;
    assert!(
        check_next_step(&abs_later_prev, &abs_later_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "abstract later-checkpoint boundary at newly_retired(9)+delta(2)=11 must pass"
    );
    let mut abs_later_over_delta = abs_later_next.clone();
    abs_later_over_delta.delta_spans = 3;
    assert!(
        check_next_step(&abs_later_prev, &abs_later_over_delta, "AsyncCkptComplete", 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #20 P2-4: later checkpoint newly_retired(9)+delta(3)=12 > 11) SURVIVED!"
    );
    let mut abs_later_over_ret = abs_later_next.clone();
    abs_later_over_ret.retired_leaves = 14;
    abs_later_over_ret.delta_spans = 1;
    assert!(
        check_next_step(&abs_later_prev, &abs_later_over_ret, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (later checkpoint retired_leaves=14 includes continuously-Merkle PID 3) SURVIVED!"
    );

    // Audit #22 P2-3: `prev.delta_spans` dual-tree persistence/quarantine bound under allocator
    // shrinkage (`next.next_id = 7`, shared ordinary PIDs `{2..6}` = 5 minus 4 distinct roots
    // `{6, 3, 4, 5}` = max 1 previously live delta leaf!):
    // - Attached `AsyncCkptComplete`: `prev.delta_spans = 1` PASSES, `prev.delta_spans = 2` REJECTED!
    // - Detached `AsyncCkptComplete` & `check_post_barrier2_powercut`: `prev.delta_spans = 2` REJECTED!
    // - `CompactDetachLidx`: `prev.delta_spans = 1` PASSES, `prev.delta_spans = 2` REJECTED!
    let mut shrink_prev_ok = abs_later_prev.clone();
    shrink_prev_ok.delta_spans = 1;
    let mut shrink_next_att = abs_later_next.clone();
    shrink_next_att.next_id = 7;
    shrink_next_att.retired_leaves = 5;
    shrink_next_att.delta_spans = 1;
    assert!(check_next_step(&shrink_prev_ok, &shrink_next_att, "AsyncCkptComplete", 8, 2).is_ok());
    let mut shrink_prev_bad = shrink_prev_ok.clone();
    shrink_prev_bad.delta_spans = 2;
    assert!(
        check_next_step(&shrink_prev_bad, &shrink_next_att, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #22 P2-3: attached AsyncCkptComplete losing prev.delta_spans=2 at next_id=7) SURVIVED!"
    );
    // Detached cap-overflow shrinkage witness (`prev.retired_leaves = MAX_RETIRED_LEAVES`,
    // `lidx_max_pid = MAX_RETIRED_LEAVES + 5`, `next.next_id = 7` -> `prev.delta_spans = 1` passes, `2` rejected!):
    let mut shrink_det_prev_ok = shrink_prev_ok.clone();
    shrink_det_prev_ok.lidx_max_pid = (MAX_RETIRED_LEAVES as u64) + 5;
    shrink_det_prev_ok.next_id = (MAX_RETIRED_LEAVES as u64) + 6;
    shrink_det_prev_ok.retired_leaves = MAX_RETIRED_LEAVES;
    let mut shrink_det_next = shrink_next_att.clone();
    shrink_det_next.lidx_attached = false;
    shrink_det_next.lidx_snap_gen = 0;
    shrink_det_next.lidx_bound_gen = 0;
    shrink_det_next.lidx_bound_root = PageRef::NULL;
    shrink_det_next.lidx_max_pid = 0;
    shrink_det_next.retired_leaves = 0;
    shrink_det_next.delta_spans = 0;
    let mut shrink_det_crashed = post_b2_crashed.clone();
    shrink_det_crashed.disk_gen = 5;
    shrink_det_crashed.physical_root = PageRef::new(4, 5);
    shrink_det_crashed.merkle_root = PageRef::new(5, 5);
    shrink_det_crashed.next_id = 7;
    assert!(
        check_next_step(&shrink_det_prev_ok, &shrink_det_next, "AsyncCkptComplete", 8, 2).is_ok()
    );
    assert!(
        check_post_barrier2_powercut(&shrink_det_prev_ok, &shrink_det_crashed, None, 8, 2).is_ok()
    );
    let mut shrink_det_prev_bad = shrink_det_prev_ok.clone();
    shrink_det_prev_bad.delta_spans = 2;
    assert!(
        check_next_step(&shrink_det_prev_bad, &shrink_det_next, "AsyncCkptComplete", 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #22 P2-3: detached AsyncCkptComplete losing prev.delta_spans=2 at next_id=7) SURVIVED!"
    );
    assert!(
        check_post_barrier2_powercut(&shrink_det_prev_bad, &shrink_det_crashed, None, 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #22 P2-3: PowerCut losing prev.delta_spans=2 at next_id=7) SURVIVED!"
    );
    // Audit #29 P2-1: Pre-recycling detachment (`lidx_snap_gen = 3, next.disk_gen = 5 <= 3 + 2`)
    // CANNOT shrink `next.next_id` to `7` while carrying `2_000_000` still-quarantined retirements ->
    // MUST BE REJECTED in BOTH `AsyncCkptComplete` AND `check_post_barrier2_powercut`!
    let mut shrink_det_prerecycle_prev = shrink_det_prev_ok.clone();
    shrink_det_prerecycle_prev.lidx_snap_gen = 3;
    shrink_det_prerecycle_prev.merkle_root = PageRef::new(3, 3);
    assert!(
        check_next_step(
            &shrink_det_prerecycle_prev,
            &shrink_det_next,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3T (Audit #29 P2-1: pre-recycling detachment shrinking next_id=7) SURVIVED!"
    );
    assert!(
        check_post_barrier2_powercut(
            &shrink_det_prerecycle_prev,
            &shrink_det_crashed,
            None,
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3T (Audit #29 P2-1: pre-recycling PowerCut detachment shrinking next_id=7) SURVIVED!"
    );
    // `CompactDetachLidx` shrinkage witness (`prev.delta_spans = 1` passes, `2` rejected at `next_id = 7`!):
    let mut shrink_comp_prev_ok = shrink_prev_ok.clone();
    shrink_comp_prev_ok.ring_chain.clear();
    shrink_comp_prev_ok.rollback_floor = 0;
    shrink_comp_prev_ok.ckpt_in_flight = 0;
    let mut shrink_comp_next = shrink_comp_prev_ok.clone();
    shrink_comp_next.disk_gen = 5;
    shrink_comp_next.physical_root = PageRef::new(4, 5);
    shrink_comp_next.merkle_root = PageRef::new(5, 5);
    shrink_comp_next.next_id = 7;
    shrink_comp_next.lidx_attached = false;
    shrink_comp_next.lidx_snap_gen = 0;
    shrink_comp_next.lidx_bound_gen = 0;
    shrink_comp_next.lidx_bound_root = PageRef::NULL;
    shrink_comp_next.lidx_max_pid = 0;
    shrink_comp_next.retired_leaves = 0;
    shrink_comp_next.delta_spans = 0;
    assert!(
        check_next_step(&shrink_comp_prev_ok, &shrink_comp_next, "CompactDetachLidx", 8, 2).is_ok()
    );
    let mut shrink_comp_prev_bad = shrink_comp_prev_ok.clone();
    shrink_comp_prev_bad.delta_spans = 2;
    assert!(
        check_next_step(&shrink_comp_prev_bad, &shrink_comp_next, "CompactDetachLidx", 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #22 P2-3: CompactDetachLidx losing prev.delta_spans=2 at next_id=7) SURVIVED!"
    );
    // Audit #30 P2-1 & Audit #31 P2-2: Strictly isolated pre-recycling combined SUM bound
    // (`prev.retired_leaves + prev.delta_spans <= max_prev_slots`, where `max(retired, delta) <= max_prev_slots`
    // so ONLY the SUM triggers rejection — asserting the exact `"prev occupied pages"` diagnostic!):
    // (a) `CompactDetachLidx` at `lidx_snap_gen = 3, disk_gen = 4 -> 5 <= 3 + 2, next_id = 7`:
    //     1 available slot `{2}` after 4 roots `{3, 4, 5, 6}` -> `(retired=1, delta=0)` passes,
    //     `(retired=1, delta=1)` has `max(1, 1) = 1 <= 1` but SUM `2 > 1` -> REJECTED!
    let mut shrink_comp_prerecycle_ok = shrink_comp_prev_ok.clone();
    shrink_comp_prerecycle_ok.lidx_snap_gen = 3;
    shrink_comp_prerecycle_ok.physical_root = PageRef::new(6, 4);
    shrink_comp_prerecycle_ok.lidx_bound_root = PageRef::new(6, 4);
    shrink_comp_prerecycle_ok.merkle_root = PageRef::new(3, 3);
    shrink_comp_prerecycle_ok.retired_leaves = 1;
    shrink_comp_prerecycle_ok.delta_spans = 0;
    assert!(
        check_next_step(
            &shrink_comp_prerecycle_ok,
            &shrink_comp_next,
            "CompactDetachLidx",
            8,
            2
        )
        .is_ok()
    );
    let mut shrink_comp_prerecycle_sum = shrink_comp_prerecycle_ok.clone();
    shrink_comp_prerecycle_sum.delta_spans = 1; // retired=1, delta=1 -> max=1 <= 1, SUM=2 > 1!
    let err_comp_sum = check_next_step(
        &shrink_comp_prerecycle_sum,
        &shrink_comp_next,
        "CompactDetachLidx",
        8,
        2,
    )
    .expect_err(
        "PLANTED BUG 3T (Audit #31 P2-2: CompactDetachLidx isolated sum retired(1)+delta(1) > 1) SURVIVED!",
    );
    assert!(
        err_comp_sum.contains("prev occupied pages"),
        "expected isolated combined-sum error, got: {err_comp_sum}"
    );
    // (b) Attached `AsyncCkptComplete` with allocator growth (`prev.next_id = 10 -> next.next_id = 20`,
    //     `lidx_snap_gen = 3, disk_gen = 4 -> 5`): `shared_next_id = 10` (8 ordinary PIDs) minus
    //     4 distinct roots `{3, 4, 5, 6}` = max 4 combined `prev.retired + prev.delta`.
    //     Retaining `next.delta_spans = 2` (0 disappeared deltas) & `next.retired_leaves = 4`
    //     (1 newly retired root) isolates ONLY the sum `prev.retired(3) + prev.delta(2) = 5 > 4`
    //     while `max(3, 2) = 3 <= 4`!
    let mut grow_comb_prev_ok = abs_later_prev.clone();
    grow_comb_prev_ok.lidx_snap_gen = 3;
    grow_comb_prev_ok.physical_root = PageRef::new(6, 4);
    grow_comb_prev_ok.lidx_bound_root = PageRef::new(6, 4);
    grow_comb_prev_ok.merkle_root = PageRef::new(3, 3);
    grow_comb_prev_ok.next_id = 10;
    grow_comb_prev_ok.lidx_max_pid = 9;
    grow_comb_prev_ok.retired_leaves = 3;
    grow_comb_prev_ok.delta_spans = 1;
    let mut grow_comb_next_ok = abs_later_next.clone();
    grow_comb_next_ok.lidx_snap_gen = 3;
    grow_comb_next_ok.next_id = 20;
    grow_comb_next_ok.lidx_max_pid = 9;
    grow_comb_next_ok.retired_leaves = 4;
    grow_comb_next_ok.delta_spans = 1;
    assert!(
        check_next_step(&grow_comb_prev_ok, &grow_comb_next_ok, "AsyncCkptComplete", 8, 2).is_ok()
    );
    let mut grow_comb_prev_bad = grow_comb_prev_ok.clone();
    grow_comb_prev_bad.delta_spans = 2; // retired=3, delta=2 -> max=3 <= 4, SUM=5 > 4!
    let mut grow_comb_next_iso = grow_comb_next_ok.clone();
    grow_comb_next_iso.delta_spans = 2; // keeps disappeared_deltas == 0 so lower bound passes!
    let err_grow_sum = check_next_step(
        &grow_comb_prev_bad,
        &grow_comb_next_iso,
        "AsyncCkptComplete",
        8,
        2,
    )
    .expect_err(
        "PLANTED BUG 3T (Audit #31 P2-2: attached growth isolated sum prev.retired(3)+prev.delta(2) > 4) SURVIVED!",
    );
    assert!(
        err_grow_sum.contains("prev occupied pages"),
        "expected isolated combined-sum error, got: {err_grow_sum}"
    );
    // (c) `check_post_barrier2_powercut` reusing the exact isolated attached-growth witness:
    let mut grow_b2_crashed = shrink_det_crashed.clone();
    grow_b2_crashed.next_id = 20;
    let grow_b2_precomp = PrecomputedLidxMeta {
        snap_gen: 3,
        bound_gen: 5,
        bound_root: PageRef::new(4, 5),
        max_pid: 9,
        retired_leaves: 4,
        delta_spans: 2,
    };
    let err_b2_sum = check_post_barrier2_powercut(
        &grow_comb_prev_bad,
        &grow_b2_crashed,
        Some(grow_b2_precomp),
        8,
        2,
    )
    .expect_err(
        "PLANTED BUG 3T (Audit #31 P2-2: post-Barrier-2 isolated sum prev.retired(3)+prev.delta(2) > 4) SURVIVED!",
    );
    assert!(
        err_b2_sum.contains("prev occupied pages"),
        "expected isolated combined-sum error on PowerCut, got: {err_b2_sum}"
    );

    // Audit #31 P2-1: Pre-recycling compaction narrower bitmap-range bound!
    // `disk_gen: 1 -> 2, snap_gen: 0, lidx_max_pid: 3, next_id: 10, prev=(6@1, 8@1), retired=1, delta=2`:
    // Combined range passes (`3 <= 4`), but bitmap range `{2, 3}` is 100% occupied by new roots
    // `(2@2, 3@2)` -> REJECTED! Moving new roots to `(4@2, 5@2)` frees `{2, 3}` -> ACCEPTED!
    let mut comp_bm_prev = shrink_comp_prev_ok.clone();
    comp_bm_prev.disk_gen = 1;
    comp_bm_prev.physical_root = PageRef::new(6, 1);
    comp_bm_prev.merkle_root = PageRef::new(8, 1);
    comp_bm_prev.next_id = 10;
    comp_bm_prev.lidx_snap_gen = 0;
    comp_bm_prev.lidx_bound_gen = 1;
    comp_bm_prev.lidx_bound_root = PageRef::new(6, 1);
    comp_bm_prev.lidx_max_pid = 3;
    comp_bm_prev.retired_leaves = 1;
    comp_bm_prev.delta_spans = 2;
    let mut comp_bm_next_bad = shrink_comp_next.clone();
    comp_bm_next_bad.disk_gen = 2;
    comp_bm_next_bad.physical_root = PageRef::new(2, 2);
    comp_bm_next_bad.merkle_root = PageRef::new(3, 2);
    comp_bm_next_bad.next_id = 10;
    let err_bm = check_next_step(&comp_bm_prev, &comp_bm_next_bad, "CompactDetachLidx", 8, 2)
        .expect_err(
            "PLANTED BUG 3T (Audit #31 P2-1: pre-recycling compaction bitmap occupancy overflow) SURVIVED!",
        );
    assert!(
        err_bm.contains("shared bitmap range"),
        "expected shared bitmap range error, got: {err_bm}"
    );
    let mut comp_bm_next_ok = comp_bm_next_bad.clone();
    comp_bm_next_ok.physical_root = PageRef::new(4, 2);
    comp_bm_next_ok.merkle_root = PageRef::new(5, 2);
    assert!(check_next_step(&comp_bm_prev, &comp_bm_next_ok, "CompactDetachLidx", 8, 2).is_ok());

    // Audit #23 P2-2 & Audit #41 P2-1: Lower bound on cumulative `next.retired_leaves` from
    // disappearing bitmap-eligible delta spans + rewritten `prev.physical_root` + gen-4
    // quarantined predecessor `P_prev_prev` (`src/leaf_dir.rs:610-626`)!
    // At `prev.next_id=16, lidx_max_pid=15, prev.physical_root=6@4, prev.delta_spans=4 -> next.delta_spans=0`:
    // 4 disappearing delta leaves + rewritten physical root 6 + quarantined gen-4 predecessor
    // `P_prev_prev` are 6 distinct bitmap-eligible PIDs -> BOTH `next.retired_leaves = 4` AND `5`
    // MUST BE REJECTED while `next.retired_leaves = 6` MUST PASS!
    let mut dis_prev = abs_later_prev.clone();
    dis_prev.physical_root = PageRef::new(6, 4); // born at gen 4 > lidx_snap_gen+2=3 (post-recycling deltas!)
    dis_prev.lidx_bound_root = PageRef::new(6, 4);
    dis_prev.retired_leaves = 4;
    dis_prev.delta_spans = 4;
    let mut dis_next_bad = abs_later_next.clone();
    dis_next_bad.retired_leaves = 4;
    dis_next_bad.delta_spans = 0;
    assert!(
        check_next_step(&dis_prev, &dis_next_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #23 P2-2: 4 disappearing bitmap deltas + rewritten root 6 + pred with retired_leaves=4) SURVIVED!"
    );
    let mut dis_next_bad5 = dis_next_bad.clone();
    dis_next_bad5.retired_leaves = 5;
    assert!(
        check_next_step(&dis_prev, &dis_next_bad5, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #41 P2-1: cumulative lower bound omitted bitmap-visible gen-4 physical predecessor, allowing 5 < 6) SURVIVED!"
    );
    let mut dis_next_ok = dis_next_bad.clone();
    dis_next_ok.retired_leaves = 6;
    assert!(
        check_next_step(&dis_prev, &dis_next_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "Audit #41 P2-1 positive witness: retired_leaves=6 covers 4 disappearing deltas + rewritten root 6 + gen-4 predecessor"
    );
    // Positive above-bitmap spillover witness (`prev.next_id = 18, next.next_id = 18`,
    // `next_roots = (4, 5)`, `lidx_max_pid = 15`): up to 2 of the 4 disappearing delta spans may
    // live at PIDs {16, 17} > 15, so only 2 + 1 = 3 bitmap entries are forced and `retired = 4` passes!
    let mut dis_spill_prev = dis_prev.clone();
    dis_spill_prev.next_id = 18;
    let mut dis_spill_next = dis_next_bad.clone();
    dis_spill_next.next_id = 18;
    assert!(
        check_next_step(&dis_spill_prev, &dis_spill_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "Audit #23 P2-2 positive spillover witness: deltas above lidx_max_pid do not force bitmap entries"
    );
    // Audit #24 P2-2 & Audit #41 P2-1 negative spillover witnesses:
    // (a) Allocator shrinks `prev.next_id = 18 -> next.next_id = 16`: neither 16 nor 17 can hold a
    //     previously live delta leaf or gen-4 predecessor, so all 4 disappearing deltas + root 6 +
    //     gen-4 predecessor require `retired >= 6`!
    let mut dis_spill_shrink_bad = dis_spill_next.clone();
    dis_spill_shrink_bad.next_id = 16;
    assert!(
        check_next_step(&dis_spill_prev, &dis_spill_shrink_bad, "AsyncCkptComplete", 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #24 P2-2: spillover invalidated by next.next_id=16 shrinkage) SURVIVED!"
    );
    let mut dis_spill_shrink_ok = dis_spill_shrink_bad.clone();
    dis_spill_shrink_ok.retired_leaves = 6;
    assert!(
        check_next_step(&dis_spill_prev, &dis_spill_shrink_ok, "AsyncCkptComplete", 8, 2).is_ok()
    );
    // (b) `next` allocates its own dual roots at PIDs `{16, 17}` above `lidx_max_pid = 15`:
    //     neither 16 nor 17 can hold a previously live delta leaf or gen-4 predecessor, so
    //     `retired = 4` is REJECTED and `6` passes!
    let mut dis_spill_roots_bad = dis_spill_next.clone();
    dis_spill_roots_bad.physical_root = PageRef::new(16, 5);
    dis_spill_roots_bad.merkle_root = PageRef::new(17, 5);
    dis_spill_roots_bad.lidx_bound_root = PageRef::new(16, 5);
    assert!(
        check_next_step(&dis_spill_prev, &dis_spill_roots_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #24 P2-2: spillover invalidated by next roots occupying PIDs 16, 17) SURVIVED!"
    );
    let mut dis_spill_roots_ok = dis_spill_roots_bad.clone();
    dis_spill_roots_ok.retired_leaves = 6;
    assert!(
        check_next_step(&dis_spill_prev, &dis_spill_roots_ok, "AsyncCkptComplete", 8, 2).is_ok()
    );

    // Audit #25 P2-2 & Audit #26 P2-2: Pre-recycling window (`prev.disk_gen <= lidx_snap_gen + 2`)
    // under double-root quarantine (`src/db.rs:652-665`, `src/alloc.rs:429-467`):
    // For BOTH `lidx_snap_gen = 3` (`S + 1`) AND `lidx_snap_gen = 2` (`S + 2`) on `disk_gen = 4 -> 5`,
    // NO entry in `prev.retired_leaves` (4) can simultaneously be live in gen 4! Thus disappearing
    // 4 bitmap-visible deltas + rewriting `prev.physical_root = 6` requires 5 ADDITIONAL entries ->
    // cumulative `>= 9` (`5` and `8` REJECTED, `9` ACCEPTED), while older `snap_gen = 1` (`S + 3`)
    // still permits recycling (`5` ACCEPTED)!
    for pre_recycle_snap_gen in [3u64, 2u64] {
        let mut gen_after_prev = dis_prev.clone();
        gen_after_prev.lidx_snap_gen = pre_recycle_snap_gen;
        gen_after_prev.merkle_root = PageRef::new(3, pre_recycle_snap_gen);
        let mut gen_after_next_5 = dis_next_ok.clone();
        gen_after_next_5.lidx_snap_gen = pre_recycle_snap_gen;
        assert!(
            check_next_step(&gen_after_prev, &gen_after_next_5, "AsyncCkptComplete", 8, 2)
                .is_err(),
            "PLANTED BUG 3T (snap_gen={pre_recycle_snap_gen} -> disk_gen=4->5 with retired=5 < 9) SURVIVED!"
        );
        let mut gen_after_next_8 = gen_after_next_5.clone();
        gen_after_next_8.retired_leaves = 8;
        assert!(
            check_next_step(&gen_after_prev, &gen_after_next_8, "AsyncCkptComplete", 8, 2)
                .is_err(),
            "PLANTED BUG 3T (snap_gen={pre_recycle_snap_gen} -> disk_gen=4->5 with retired=8 < 9) SURVIVED!"
        );
        let mut gen_after_next_9 = gen_after_next_5.clone();
        gen_after_next_9.retired_leaves = 9;
        assert!(
            check_next_step(&gen_after_prev, &gen_after_next_9, "AsyncCkptComplete", 8, 2).is_ok(),
            "positive witness: snap_gen={pre_recycle_snap_gen} -> disk_gen=4->5 with retired=9 must pass"
        );
        // Audit #28 P2-1: At `snap_gen=3 -> disk_gen=4->5` (`next.disk_gen = S + 2`, pre-recycling!),
        // roots `{3, 4, 5}` cannot belong to the cumulative bitmap -> max cumulative `retired = 11`
        // (`11` ok, `12` rejected at `delta = 0`; `10` ok, `11` rejected at `delta = 1`)!
        if pre_recycle_snap_gen == 3 {
            let mut gen_after_next_11 = gen_after_next_5.clone();
            gen_after_next_11.retired_leaves = 11;
            gen_after_next_11.delta_spans = 0;
            assert!(
                check_next_step(&gen_after_prev, &gen_after_next_11, "AsyncCkptComplete", 8, 2)
                    .is_ok(),
                "Audit #28 P2-1 positive witness: snap_gen=3 -> disk_gen=4->5 with retired=11, delta=0 must pass"
            );
            let mut gen_after_next_12 = gen_after_next_11.clone();
            gen_after_next_12.retired_leaves = 12;
            assert!(
                check_next_step(&gen_after_prev, &gen_after_next_12, "AsyncCkptComplete", 8, 2)
                    .is_err(),
                "PLANTED BUG 3T (Audit #28 P2-1: snap_gen=3 -> disk_gen=4->5 cumulative retired=12 > 11) SURVIVED!"
            );
            let mut gen_after_joint_10 = gen_after_next_5.clone();
            gen_after_joint_10.retired_leaves = 10;
            gen_after_joint_10.delta_spans = 1;
            assert!(
                check_next_step(&gen_after_prev, &gen_after_joint_10, "AsyncCkptComplete", 8, 2)
                    .is_ok()
            );
            let mut gen_after_joint_11 = gen_after_joint_10.clone();
            gen_after_joint_11.retired_leaves = 11;
            assert!(
                check_next_step(&gen_after_prev, &gen_after_joint_11, "AsyncCkptComplete", 8, 2)
                    .is_err(),
                "PLANTED BUG 3T (Audit #28 P2-1: snap_gen=3 -> disk_gen=4->5 cumulative retired=11 + delta=1 > 11) SURVIVED!"
            );
        }
    }
    // Audit #27 P2-1: Intervening no-op checkpoint (`lidx_snap_gen = 1, prev.disk_gen = 4 -> 5`,
    // but `prev.physical_root = 6@3` born at gen `3 <= snap_gen + 2`!): PID 6 was allocated before
    // any gen-2 retirement could be recycled, so rewriting PID 6 MUST add a new bitmap entry
    // (`retired_leaves: 4 -> 4` REJECTED, `4 -> 5` ACCEPTED)!
    let mut noop_intervene_prev = abs_later_prev.clone();
    noop_intervene_prev.physical_root = PageRef::new(6, 3);
    noop_intervene_prev.lidx_bound_root = PageRef::new(6, 3);
    noop_intervene_prev.retired_leaves = 4;
    noop_intervene_prev.delta_spans = 1;
    let mut noop_intervene_next_bad = abs_later_next.clone();
    noop_intervene_next_bad.retired_leaves = 4;
    noop_intervene_next_bad.delta_spans = 1;
    assert!(
        check_next_step(
            &noop_intervene_prev,
            &noop_intervene_next_bad,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3T (Audit #27 P2-1: intervening no-op prev_root=6@3 retired 4->4) SURVIVED!"
    );
    let mut noop_intervene_next_ok = noop_intervene_next_bad.clone();
    noop_intervene_next_ok.retired_leaves = 5;
    assert!(
        check_next_step(
            &noop_intervene_prev,
            &noop_intervene_next_ok,
            "AsyncCkptComplete",
            8,
            2
        )
        .is_ok(),
        "Audit #27 P2-1 positive witness: intervening no-op prev_root=6@3 retired 4->5 must pass"
    );

    // Audit #26 P2-3: `check_recover_with_optional_lidx_sidecar` MUST accept matching persisted
    // `.lidx` recovery (`Recover` + `RebuildLidx`) AND detached recovery, while REJECTING any
    // stale or mismatched attached `.lidx` sidecar (`snap_gen < disk_gen`, wrong `bound_root`, or
    // non-zero `retired_leaves`)!
    let crashed_sidecar = ProjectedM58State {
        disk_gen: 2,
        durable: b2,
        physical_root: PageRef::new(4, 2),
        merkle_root: PageRef::new(5, 2),
        next_id: 16,
        ring_chain: vec![],
        rollback_floor: 0,
        ckpt_in_flight: 0,
        lidx_attached: false,
        lidx_snap_gen: 0,
        lidx_bound_gen: 0,
        lidx_bound_root: PageRef::NULL,
        lidx_max_pid: 0,
        retired_leaves: 0,
        delta_spans: 0,
        active_readers: 0,
        crashed: true,
    };
    let mut rec_detached = crashed_sidecar.clone();
    rec_detached.crashed = false;
    assert!(check_recover_with_optional_lidx_sidecar(&crashed_sidecar, &rec_detached, 8, 2).is_ok());

    let mut rec_matching_lidx = rec_detached.clone();
    rec_matching_lidx.lidx_attached = true;
    rec_matching_lidx.lidx_snap_gen = 2;
    rec_matching_lidx.lidx_bound_gen = 2;
    rec_matching_lidx.lidx_bound_root = PageRef::new(4, 2);
    rec_matching_lidx.lidx_max_pid = 15;
    assert!(
        check_recover_with_optional_lidx_sidecar(&crashed_sidecar, &rec_matching_lidx, 8, 2)
            .is_ok()
    );

    let mut rec_stale_lidx = rec_matching_lidx.clone();
    rec_stale_lidx.lidx_snap_gen = 1;
    assert!(
        check_recover_with_optional_lidx_sidecar(&crashed_sidecar, &rec_stale_lidx, 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #26 P2-3: stale persisted .lidx snap_gen=1 < disk_gen=2) SURVIVED!"
    );
    let mut rec_nonzero_ret = rec_matching_lidx.clone();
    rec_nonzero_ret.retired_leaves = 1;
    assert!(
        check_recover_with_optional_lidx_sidecar(&crashed_sidecar, &rec_nonzero_ret, 8, 2)
            .is_err(),
        "PLANTED BUG 3T (Audit #26 P2-3: persisted .lidx with non-zero retired_leaves) SURVIVED!"
    );

    // Audit #33 P2-2: Duplicate block hashes across durable + active ring overlays MUST be
    // rejected by `check_invariants` AND `check_next_step("CommitBlock")`!
    let mut dup_durable_hash = base_st.clone();
    let b2_reuses_b1 = BlockId {
        number: 2,
        hash: b1.hash,
        state_root: b2.state_root,
    };
    dup_durable_hash.ring_chain = vec![(b1, b2_reuses_b1)];
    assert!(
        check_invariants(&dup_durable_hash, 8).is_err(),
        "PLANTED BUG 3T (Audit #33 P2-2: child block reusing durable.hash) SURVIVED!"
    );
    let mut dup_parent_prev = base_st.clone();
    dup_parent_prev.ring_chain = vec![(b1, b2)];
    let mut dup_parent_next = dup_parent_prev.clone();
    let b3_reuses_b2 = BlockId {
        number: 3,
        hash: b2.hash,
        state_root: b3.state_root,
    };
    dup_parent_next.ring_chain.push((b2, b3_reuses_b2));
    assert!(
        check_next_step(&dup_parent_prev, &dup_parent_next, "CommitBlock", 8, 2).is_err(),
        "PLANTED BUG 3T (Audit #33 P2-2: CommitBlock reusing parent overlay hash) SURVIVED!"
    );

    // (B) 100% physically-derived `EpochAllocator` recycling witness (Audit #21 P2-4):
    //     Every root PID, allocated delta leaf PID, exact `BTreeSet<u64>` flat retirement bitmap
    //     membership, and post-finalization `next_id` is derived verbatim from `EpochAllocator`:
    //     - Base gen 1 (`lidx_snap_gen=1`, `lidx_max_pid=15`, `next_id=16`, `phys=2@1`, `merkle=3@1`).
    //     - Gen 2 (`safe_floor=0`): allocates `gen2_phys`, `gen2_leaf`; retires flat base `{2, 4, 5, 6}` -> bitmap len = 4.
    //     - Gen 3 (`safe_floor=1`): allocates `gen3_phys`, `gen3_leaf`; retires `{gen2_phys, gen2_leaf}` (above 15 -> bitmap len still 4).
    //     - Gen 4 (`safe_floor=2 >= death_gen 2`): `EpochAllocator` genuinely reclaims `{2, 4, 5, 6}`
    //       and allocates `gen4_phys`, `gen4_merkle`, `gen4_leaf` directly from those recycled base PIDs!
    //       Retires `{gen3_phys, gen3_leaf, 3 (merkle), 7 (base flat)}` -> flat bitmap gains ONLY `7` (len 4 -> 5),
    //       post-finalization `gen4_next_id = rec_alloc.next_id()`, live delta spans = 1 (`gen4_leaf`)!
    let mut rec_alloc = EpochAllocator::new(16);
    let mut flat_retired_bitmap = std::collections::BTreeSet::new();
    let gen2_phys = rec_alloc.alloc_one(0);
    let gen2_leaf = rec_alloc.alloc_one(0);
    for pid in [2u64, 4, 5, 6] {
        flat_retired_bitmap.insert(pid);
    }
    rec_alloc
        .finalize_checkpoint(&[2, 4, 5, 6], 2, 0)
        .expect("gen-2 finalize");
    let gen3_phys = rec_alloc.alloc_one(1);
    let gen3_leaf = rec_alloc.alloc_one(1);
    rec_alloc
        .finalize_checkpoint(&[gen2_phys, gen2_leaf], 3, 1)
        .expect("gen-3 finalize");
    let gen3_next_id = rec_alloc.next_id();
    let gen3_retired_count = flat_retired_bitmap.len();
    assert_eq!(gen3_retired_count, 4);

    let gen4_phys = rec_alloc.alloc_one(2);
    let gen4_merkle = rec_alloc.alloc_one(2);
    let gen4_leaf = rec_alloc.alloc_one(2);
    assert!(
        [2, 4, 5, 6].contains(&gen4_phys)
            && [2, 4, 5, 6].contains(&gen4_merkle)
            && [2, 4, 5, 6].contains(&gen4_leaf),
        "real EpochAllocator must reclaim gen-2 retired base PIDs at safe_floor=2, got ({gen4_phys}, {gen4_merkle}, {gen4_leaf})"
    );
    flat_retired_bitmap.insert(7); // base flat leaf 7 retired; Merkle root 3 goes to Merkle retire queue!
    rec_alloc
        .finalize_checkpoint(&[gen3_phys, gen3_leaf, 3, 7], 4, 2)
        .expect("gen-4 finalize");
    let gen4_next_id = rec_alloc.next_id();
    let gen4_retired_count = flat_retired_bitmap.len();
    assert_eq!(gen4_retired_count, 5);

    let mut phys_rec_prev = inflight_st.clone();
    phys_rec_prev.disk_gen = 3;
    phys_rec_prev.physical_root = PageRef::new(gen3_phys, 3);
    phys_rec_prev.merkle_root = PageRef::new(3, 1);
    phys_rec_prev.next_id = gen3_next_id;
    phys_rec_prev.lidx_bound_gen = 3;
    phys_rec_prev.lidx_bound_root = PageRef::new(gen3_phys, 3);
    phys_rec_prev.retired_leaves = gen3_retired_count;
    phys_rec_prev.delta_spans = 1; // `gen3_leaf`

    let mut phys_rec_next = valid_ckpt_next.clone();
    phys_rec_next.disk_gen = 4;
    phys_rec_next.physical_root = PageRef::new(gen4_phys, 4);
    phys_rec_next.merkle_root = PageRef::new(gen4_merkle, 4);
    phys_rec_next.next_id = gen4_next_id;
    phys_rec_next.lidx_bound_gen = 4;
    phys_rec_next.lidx_bound_root = PageRef::new(gen4_phys, 4);
    phys_rec_next.retired_leaves = gen4_retired_count;
    phys_rec_next.delta_spans = 1; // `gen4_leaf`
    assert!(
        check_next_step(&phys_rec_prev, &phys_rec_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "physically-derived gen-3->gen-4 EpochAllocator recycling transition must pass"
    );

    // Audit #20 P2-7: Live runtime `(Some(cur_pld), Some(exp_pld))` SAME-generation, DISTINCT-`Arc`
    // regression on a real `Database`! Swapping `cur.lidx` to a cloned distinct `Arc` with identical
    // `(bound_disk_gen, bound_physical_root, snap_gen)` during `set_soundness_post_precompute_lidx_hook`
    // MUST cause `ReorgRing::rebase_after_checkpoint`'s `Arc::ptr_eq` guard to reject `precomputed_lidx`!
    {
        let raw_swap = Arc::new(FaultInjectingMemoryStore::new());
        let swap_cfg = Config::default()
            .auto_checkpoint(false)
            .async_checkpoint(false)
            .checkpoint_lag(4);
        let swap_db = Arc::new(
            Database::create_v6(Arc::clone(&raw_swap) as Arc<dyn PageStore>, swap_cfg, genesis)
                .unwrap(),
        );
        let a_swap = AccountHash(keccak256(b"arc-ptr-eq-swap-acct"));
        let mut s_acct = AccountState {
            nonce: 1,
            ..Default::default()
        };
        let b_s1 = swap_db
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"swap-b1"),
                accounts: vec![(a_swap, Some(s_acct))],
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap()
            .visible
            .block;
        swap_db.checkpoint_through(b_s1.hash).unwrap();
        swap_db.build_leaf_directory().unwrap();
        assert!(swap_db.leaf_directory_stats().is_some());

        let db_hook = Arc::clone(&swap_db);
        let swapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let swapped_c = Arc::clone(&swapped);
        swap_db.set_soundness_post_precompute_lidx_hook(Some(Arc::new(move |_| {
            let ok = db_hook.soundness_republish_cloned_lidx();
            swapped_c.store(ok, std::sync::atomic::Ordering::SeqCst);
        })));
        s_acct.nonce = 2;
        let b_s2 = swap_db
            .commit_flat_v2(FlatBlockUpdate {
                parent: b_s1,
                block_number: 2,
                block_hash: keccak256(b"swap-b2"),
                accounts: vec![(a_swap, Some(s_acct))],
                storage: vec![],
                wiped_storages: vec![],
            })
            .unwrap()
            .visible
            .block;
        swap_db.checkpoint_through(b_s2.hash).unwrap();
        swap_db.set_soundness_post_precompute_lidx_hook(None);
        assert!(
            swapped.load(std::sync::atomic::Ordering::SeqCst),
            "hook must have republished distinct cloned Arc<PublishedLeafDir>"
        );
        assert!(
            swap_db.leaf_directory_stats().is_none(),
            "REGRESSION (Audit #20 P2-7): ReorgRing::rebase_after_checkpoint MUST detach .lidx when (Some(cur_pld), Some(exp_pld)) have same generation/root but distinct Arc pointer!"
        );
        let snap = swap_db.begin_read(At::Head).unwrap();
        assert_eq!(snap.account(a_swap).unwrap().unwrap().nonce, 2);
    }
    // Continuously-live base physical root (`birth_gen=2 <= lidx_snap_gen=2` at `disk_gen=3`)
    // MUST reject fabricated non-zero `retired_leaves` or `delta_spans` (Audit #15 P2-7)!
    let mut cont_phys_root = valid_ckpt_next.clone();
    cont_phys_root.disk_gen = 3;
    cont_phys_root.lidx_snap_gen = 2;
    cont_phys_root.lidx_bound_gen = 3;
    cont_phys_root.physical_root = PageRef::new(5, 2);
    cont_phys_root.lidx_bound_root = PageRef::new(5, 2);
    cont_phys_root.merkle_root = PageRef::new(7, 3);
    cont_phys_root.retired_leaves = 1;
    cont_phys_root.delta_spans = 1;
    assert!(
        check_invariants(&cont_phys_root, 8).is_err(),
        "PLANTED BUG 3T (continuously-live physical_root with non-zero retired/delta) SURVIVED!"
    );
    let mut cont_phys_root_ok = cont_phys_root.clone();
    cont_phys_root_ok.retired_leaves = 0;
    cont_phys_root_ok.delta_spans = 0;
    assert!(check_invariants(&cont_phys_root_ok, 8).is_ok());
    // Audit #16 P2-2: Continuously-live roots MUST satisfy `id <= lidx_max_pid`, AND `lidx_max_pid < u64::MAX`!
    let mut cont_phys_gt_max = cont_phys_root_ok.clone();
    cont_phys_gt_max.lidx_max_pid = 4; // physical_root.id = 5 > lidx_max_pid = 4!
    assert!(
        check_invariants(&cont_phys_gt_max, 8).is_err(),
        "PLANTED BUG 3T (continuously-live physical_root id > lidx_max_pid) SURVIVED!"
    );
    let mut cont_merkle_gt_max = cont_phys_root_ok.clone();
    cont_merkle_gt_max.physical_root = PageRef::new(4, 2);
    cont_merkle_gt_max.lidx_bound_root = PageRef::new(4, 2);
    cont_merkle_gt_max.merkle_root = PageRef::new(5, 2); // birth_gen 2 <= snap_gen 2, id 5 > max_pid 4!
    cont_merkle_gt_max.lidx_max_pid = 4;
    assert!(
        check_invariants(&cont_merkle_gt_max, 8).is_err(),
        "PLANTED BUG 3T (continuously-live merkle_root id > lidx_max_pid) SURVIVED!"
    );
    let mut max_pid_u64_max = cont_phys_root_ok.clone();
    max_pid_u64_max.lidx_max_pid = u64::MAX;
    assert!(
        check_invariants(&max_pid_u64_max, 8).is_err(),
        "PLANTED BUG 3T (unrepresentable lidx_max_pid == u64::MAX) SURVIVED!"
    );

    // Positive high-page-ID (`> u32::MAX`) fixture mirroring `src/leaf_dir.rs:240` (`u32::MAX` cap):
    let hi_base = (u32::MAX as u64) + 10;
    let mut hi_prev = inflight_st.clone();
    hi_prev.physical_root = PageRef::new(hi_base, 1);
    hi_prev.merkle_root = PageRef::new(hi_base + 1, 1);
    hi_prev.lidx_bound_root = PageRef::new(hi_base, 1);
    hi_prev.lidx_max_pid = hi_base + 10;
    hi_prev.next_id = hi_base + 11;
    let mut hi_next = valid_ckpt_next.clone();
    hi_next.physical_root = PageRef::new(hi_base + 11, 2);
    hi_next.merkle_root = PageRef::new(hi_base + 12, 2);
    hi_next.lidx_bound_root = PageRef::new(hi_base + 11, 2);
    hi_next.lidx_max_pid = hi_base + 10;
    hi_next.next_id = hi_base + 14;
    hi_next.retired_leaves = 0; // legitimate: prev.physical_root.id > u32::MAX!
    hi_next.delta_spans = 1;
    assert!(
        check_next_step(&hi_prev, &hi_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "high-page-ID (> u32::MAX) FanOut root rewrite with retired_leaves=0 must be accepted"
    );

    // Gate 3U (P2-F / P2-5): Release-mode checked-arithmetic overflow mutants — EVERY mutant
    // isolates ONLY the overflow condition (all standalone invariants pass where applicable, and
    // we assert the exact overflow diagnostic)!
    // (1) `CommitBlock` wrapping `durable.number = u64::MAX` -> `block.number = 0`:
    let max_blk = BlockId {
        number: u64::MAX,
        hash: keccak256(b"max-height"),
        state_root: b1.state_root,
    };
    let wrapped_blk = BlockId {
        number: 0,
        hash: keccak256(b"wrapped-height-0"),
        state_root: b2.state_root,
    };
    let mut max_h_prev = base_st.clone();
    max_h_prev.durable = max_blk;
    max_h_prev.ring_chain.clear();
    assert!(check_invariants(&max_h_prev, 8).is_ok());
    let mut max_h_next = max_h_prev.clone();
    max_h_next.ring_chain = vec![(max_blk, wrapped_blk)];
    let err_h = check_next_step(&max_h_prev, &max_h_next, "CommitBlock", 8, 2)
        .expect_err("PLANTED BUG 3U (CommitBlock u64::MAX -> 0 height wrap) SURVIVED!");
    assert!(
        err_h.contains("durable.number+1"),
        "expected checked height overflow error, got: {err_h}"
    );
    // (2) `AsyncCkptComplete` wrapping `disk_gen = u64::MAX` -> `0` (detached, gen-0-compatible roots):
    let mut max_gen_inflight = detached_inflight.clone();
    max_gen_inflight.disk_gen = u64::MAX;
    max_gen_inflight.physical_root = PageRef::new(2, 0);
    max_gen_inflight.merkle_root = PageRef::new(3, 0);
    let mut wrapped_gen_ckpt = valid_ckpt_next.clone();
    wrapped_gen_ckpt.disk_gen = 0;
    wrapped_gen_ckpt.physical_root = PageRef::new(4, 0);
    wrapped_gen_ckpt.merkle_root = PageRef::new(5, 0);
    wrapped_gen_ckpt.lidx_attached = false;
    wrapped_gen_ckpt.lidx_snap_gen = 0;
    wrapped_gen_ckpt.lidx_bound_gen = 0;
    wrapped_gen_ckpt.lidx_bound_root = PageRef::NULL;
    wrapped_gen_ckpt.lidx_max_pid = 0;
    wrapped_gen_ckpt.retired_leaves = 0;
    wrapped_gen_ckpt.delta_spans = 0;
    assert!(check_invariants(&max_gen_inflight, 8).is_ok());
    assert!(check_invariants(&wrapped_gen_ckpt, 8).is_ok());
    let err_ckpt_gen =
        check_next_step(&max_gen_inflight, &wrapped_gen_ckpt, "AsyncCkptComplete", 8, 2)
            .expect_err("PLANTED BUG 3U (AsyncCkptComplete disk_gen u64::MAX -> 0 wrap) SURVIVED!");
    assert!(
        err_ckpt_gen.contains("disk_gen overflow"),
        "expected AsyncCkptComplete disk_gen overflow error, got: {err_ckpt_gen}"
    );
    // (3) `CompactDetachLidx` wrapping `disk_gen = u64::MAX` -> `0` (detached, gen-0-compatible roots):
    let mut max_gen_compact_prev = compact_prev.clone();
    max_gen_compact_prev.disk_gen = u64::MAX;
    max_gen_compact_prev.physical_root = PageRef::new(2, 0);
    max_gen_compact_prev.merkle_root = PageRef::new(3, 0);
    max_gen_compact_prev.lidx_attached = false;
    max_gen_compact_prev.lidx_snap_gen = 0;
    max_gen_compact_prev.lidx_bound_gen = 0;
    max_gen_compact_prev.lidx_bound_root = PageRef::NULL;
    max_gen_compact_prev.lidx_max_pid = 0;
    let mut wrapped_gen_compact_next = valid_merkle_only_compact.clone();
    wrapped_gen_compact_next.disk_gen = 0;
    wrapped_gen_compact_next.physical_root = PageRef::new(2, 0);
    wrapped_gen_compact_next.merkle_root = PageRef::new(9, 0);
    assert!(check_invariants(&max_gen_compact_prev, 8).is_ok());
    assert!(check_invariants(&wrapped_gen_compact_next, 8).is_ok());
    let err_comp_gen = check_next_step(
        &max_gen_compact_prev,
        &wrapped_gen_compact_next,
        "CompactDetachLidx",
        8,
        2,
    )
    .expect_err("PLANTED BUG 3U (CompactDetachLidx disk_gen u64::MAX -> 0 wrap) SURVIVED!");
    assert!(
        err_comp_gen.contains("disk_gen overflow"),
        "expected CompactDetachLidx disk_gen overflow error, got: {err_comp_gen}"
    );
    // (4) `ReaderBegin` wrapping `active_readers = usize::MAX` -> `0`:
    let mut max_readers_prev = base_st.clone();
    max_readers_prev.active_readers = usize::MAX;
    let mut wrapped_readers_next = max_readers_prev.clone();
    wrapped_readers_next.active_readers = 0;
    assert!(check_invariants(&max_readers_prev, 8).is_ok());
    assert!(check_invariants(&wrapped_readers_next, 8).is_ok());
    let err_rdr = check_next_step(&max_readers_prev, &wrapped_readers_next, "ReaderBegin", 8, 2)
        .expect_err("PLANTED BUG 3U (ReaderBegin active_readers usize::MAX -> 0 wrap) SURVIVED!");
    assert!(
        err_rdr.contains("active_readers overflow"),
        "expected ReaderBegin active_readers overflow error, got: {err_rdr}"
    );
    // (5) Audit #16 P2-1: Generation-budget preconditions (`CommitBlock`, `ExplicitSeal`,
    //     `AsyncCkptStart`, `CompactDetachLidx`) at `u64::MAX` / `u64::MAX - 1` — EVERY mutant
    //     passes standalone `check_invariants` on BOTH `prev` and `next`!
    let mut budget_prev_max = detached_inflight.clone();
    budget_prev_max.disk_gen = u64::MAX;
    budget_prev_max.physical_root = PageRef::new(2, 0);
    budget_prev_max.merkle_root = PageRef::new(3, 0);
    budget_prev_max.ring_chain = vec![(b1, b2)];
    budget_prev_max.rollback_floor = 0;
    budget_prev_max.ckpt_in_flight = 0;
    let mut commit_at_max_next = budget_prev_max.clone();
    commit_at_max_next.ring_chain.push((b2, b3));
    assert!(check_invariants(&budget_prev_max, 8).is_ok());
    assert!(check_invariants(&commit_at_max_next, 8).is_ok());
    assert!(
        check_next_step(&budget_prev_max, &commit_at_max_next, "CommitBlock", 8, 2).is_err(),
        "PLANTED BUG 3U (CommitBlock at disk_gen == u64::MAX) SURVIVED!"
    );
    // `CommitBlock` auto-sealing (`checkpoint_lag = 1`) while `ckpt_in_flight > 0` at `u64::MAX - 1`:
    let mut autoseal_inflight_prev = budget_prev_max.clone();
    autoseal_inflight_prev.disk_gen = u64::MAX - 1;
    autoseal_inflight_prev.ring_chain = vec![(b1, b2), (b2, b3)];
    autoseal_inflight_prev.rollback_floor = 1;
    autoseal_inflight_prev.ckpt_in_flight = 1;
    let b4 = BlockId {
        number: 4,
        hash: keccak256(b"b4"),
        state_root: keccak256(b"b4-sr"),
    };
    let mut autoseal_inflight_next = autoseal_inflight_prev.clone();
    autoseal_inflight_next.ring_chain.push((b3, b4));
    autoseal_inflight_next.rollback_floor = 2;
    assert!(check_invariants(&autoseal_inflight_prev, 8).is_ok());
    assert!(check_invariants(&autoseal_inflight_next, 8).is_ok());
    assert!(
        check_next_step(
            &autoseal_inflight_prev,
            &autoseal_inflight_next,
            "CommitBlock",
            8,
            1
        )
        .is_err(),
        "PLANTED BUG 3U (CommitBlock auto-seal at u64::MAX - 1 with ckpt_in_flight > 0) SURVIVED!"
    );
    // `ExplicitSeal` at `disk_gen == u64::MAX` AND with `ckpt_in_flight > 0` at `u64::MAX - 1`:
    let mut seal_at_max_next = budget_prev_max.clone();
    seal_at_max_next.rollback_floor = 1;
    assert!(check_invariants(&seal_at_max_next, 8).is_ok());
    assert!(
        check_next_step(&budget_prev_max, &seal_at_max_next, "ExplicitSeal", 8, 2).is_err(),
        "PLANTED BUG 3U (ExplicitSeal at disk_gen == u64::MAX) SURVIVED!"
    );
    let mut seal_inflight_next = autoseal_inflight_prev.clone();
    seal_inflight_next.rollback_floor = 2;
    assert!(check_invariants(&seal_inflight_next, 8).is_ok());
    assert!(
        check_next_step(
            &autoseal_inflight_prev,
            &seal_inflight_next,
            "ExplicitSeal",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3U (ExplicitSeal at u64::MAX - 1 with ckpt_in_flight > 0) SURVIVED!"
    );
    // `AsyncCkptStart` at `disk_gen == u64::MAX`:
    let mut start_at_max_prev = seal_at_max_next.clone();
    start_at_max_prev.ckpt_in_flight = 0;
    let mut start_at_max_next = start_at_max_prev.clone();
    start_at_max_next.ckpt_in_flight = 1;
    assert!(check_invariants(&start_at_max_prev, 8).is_ok());
    assert!(check_invariants(&start_at_max_next, 8).is_ok());
    assert!(
        check_next_step(&start_at_max_prev, &start_at_max_next, "AsyncCkptStart", 8, 2).is_err(),
        "PLANTED BUG 3U (AsyncCkptStart at disk_gen == u64::MAX) SURVIVED!"
    );
    // `CompactDetachLidx` consuming last generation (`u64::MAX - 1 -> u64::MAX`) while `rollback_floor > 0`:
    let mut compact_sealed_max_prev = start_at_max_prev.clone();
    compact_sealed_max_prev.disk_gen = u64::MAX - 1;
    let mut compact_sealed_max_next = compact_sealed_max_prev.clone();
    compact_sealed_max_next.disk_gen = u64::MAX;
    compact_sealed_max_next.merkle_root = PageRef::new(9, u64::MAX);
    assert!(check_invariants(&compact_sealed_max_prev, 8).is_ok());
    assert!(check_invariants(&compact_sealed_max_next, 8).is_ok());
    assert!(
        check_next_step(
            &compact_sealed_max_prev,
            &compact_sealed_max_next,
            "CompactDetachLidx",
            8,
            2
        )
        .is_err(),
        "PLANTED BUG 3U (CompactDetachLidx at u64::MAX - 1 with rollback_floor > 0) SURVIVED!"
    );
    // Genuine no-op checkpoint (with non-fresh base `lidx_snap_gen=0 < physical_root.birth_gen=1`)
    // preserves `retired_leaves` and `delta_spans` -> PASSES!
    let mut inflight_noop = inflight_st.clone();
    inflight_noop.ring_chain = vec![(b1, b2_noop)];
    inflight_noop.lidx_snap_gen = 0;
    inflight_noop.retired_leaves = 1;
    inflight_noop.delta_spans = 1;
    let mut valid_noop_ckpt = valid_ckpt_next.clone();
    valid_noop_ckpt.durable = b2_noop;
    valid_noop_ckpt.lidx_snap_gen = 0;
    valid_noop_ckpt.physical_root = inflight_noop.physical_root;
    valid_noop_ckpt.merkle_root = inflight_noop.merkle_root;
    valid_noop_ckpt.lidx_bound_root = inflight_noop.physical_root;
    valid_noop_ckpt.retired_leaves = inflight_noop.retired_leaves;
    valid_noop_ckpt.delta_spans = inflight_noop.delta_spans;
    assert!(check_next_step(&inflight_noop, &valid_noop_ckpt, "AsyncCkptComplete", 8, 2).is_ok());
    // No-op checkpoint fabricating `retired_leaves += 1` or `delta_spans += 1` -> REJECTED!
    let mut bad_noop_ret = valid_noop_ckpt.clone();
    bad_noop_ret.retired_leaves = inflight_noop.retired_leaves + 1;
    assert!(check_invariants(&bad_noop_ret, 8).is_ok());
    assert!(
        check_next_step(&inflight_noop, &bad_noop_ret, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (no-op checkpoint mutating retired_leaves) SURVIVED!"
    );
    let mut bad_noop_delta = valid_noop_ckpt.clone();
    bad_noop_delta.delta_spans = inflight_noop.delta_spans + 1;
    assert!(check_invariants(&bad_noop_delta, 8).is_ok());
    assert!(
        check_next_step(&inflight_noop, &bad_noop_delta, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3T (no-op checkpoint mutating delta_spans) SURVIVED!"
    );

    // Audit #36 P2-3: Standalone `check_invariants` MUST reject impossible pre-recycling
    // (`disk_gen <= lidx_snap_gen + 2`) joint occupancy AND bitmap-range overflows (even on
    // non-checkpoint transitions like `ReaderBegin`/`DetachLidx`/`PowerCut`!):
    // 1. Codex counterexample: `lidx_snap_gen=1, disk_gen=2, next_id=16, lidx_max_pid=15,
    //    phys=4@2, merkle=5@2, retired=7, delta=6` -> individually `7<=14` & `6<=12`, but jointly
    //    `7+6=13 > 16-(2+2)=12` before recycling is possible!
    let mut bad_joint = valid_noop_ckpt.clone();
    bad_joint.disk_gen = 2;
    bad_joint.lidx_snap_gen = 1;
    bad_joint.lidx_bound_gen = 2;
    bad_joint.next_id = 16;
    bad_joint.lidx_max_pid = 15;
    bad_joint.physical_root = PageRef { id: 4, birth_generation: 2 };
    bad_joint.merkle_root = PageRef { id: 5, birth_generation: 2 };
    bad_joint.lidx_bound_root = bad_joint.physical_root;
    bad_joint.retired_leaves = 7;
    bad_joint.delta_spans = 6;
    assert!(
        check_invariants(&bad_joint, 8).is_err(),
        "PLANTED BUG 3T (Audit #36 P2-3: impossible pre-recycling joint occupancy retired=7 + delta=6 > 12) SURVIVED!"
    );
    // Audit #37 P2-1: `merkle_root=5@2` (`birth_gen=2 > lidx_snap_gen=1`) implies the base Merkle
    // root `M_snap` from `lidx_snap_gen=1` is STILL QUARANTINED at `disk_gen=2 <= 3` in a distinct
    // non-flat page! Thus `16 - (2 + 3) = 11` slots remain, so BOTH `7 + 6 = 13` AND `7 + 5 = 12`
    // MUST be rejected, while `7 + 4 = 11` is the exact tight valid boundary!
    let mut bad_joint_12 = bad_joint.clone();
    bad_joint_12.delta_spans = 5;
    assert!(
        check_invariants(&bad_joint_12, 8).is_err(),
        "PLANTED BUG 3U (Audit #37 P2-1: pre-recycling joint occupancy 7 + 5 = 12 > 11 omitting quarantined base Merkle root) SURVIVED!"
    );
    let mut ok_joint = bad_joint.clone();
    ok_joint.delta_spans = 4;
    assert!(
        check_invariants(&ok_joint, 8).is_ok(),
        "valid tight pre-recycling joint occupancy (7 + 4 == 11) must pass!"
    );
    // 2. Pre-recycling retired bitmap-range overflow: `lidx_max_pid=8 <= u32::MAX`, `phys=4@2`,
    //    `merkle=5@2` (`birth_gen=2 > 1`) + quarantined `M_snap` (in `2..=8`) leave ONLY
    //    `8 - 1 - 3 = 4` non-root IDs in `2..=8`, so BOTH `retired=6` AND `retired=5` MUST be
    //    rejected, while `retired=4` is the exact tight valid boundary!
    let mut bad_bitmap = bad_joint.clone();
    bad_bitmap.lidx_max_pid = 8;
    bad_bitmap.retired_leaves = 6;
    bad_bitmap.delta_spans = 0;
    assert!(
        check_invariants(&bad_bitmap, 8).is_err(),
        "PLANTED BUG 3U (Audit #36 P2-3: pre-recycling retired=6 exceeds 2..=8 minus 3 roots) SURVIVED!"
    );
    let mut bad_bitmap_5 = bad_bitmap.clone();
    bad_bitmap_5.retired_leaves = 5;
    assert!(
        check_invariants(&bad_bitmap_5, 8).is_err(),
        "PLANTED BUG 3U (Audit #37 P2-1: pre-recycling retired=5 exceeds 2..=8 minus 2 live + 1 quarantined base Merkle root) SURVIVED!"
    );
    let mut ok_bitmap = bad_bitmap.clone();
    ok_bitmap.retired_leaves = 4;
    assert!(
        check_invariants(&ok_bitmap, 8).is_ok(),
        "valid tight pre-recycling bitmap occupancy (4 == 8 - 1 - 3) must pass!"
    );

    // 3. Audit #38 P2-2 & Audit #39 P2-1: Post-recycling (`disk_gen=4 > lidx_snap_gen+2=3`) with
    //    `phys=4@2, merkle=5@2` (last flat rewrite was at gen 2 <= lidx_snap_gen+2=3!):
    //    `4@2`, `5@2`, AND the base Merkle root `M_snap` (distinct from both, never retired into
    //    the flat bitmap at gen 2!) leave ONLY `8 - 1 - 3 = 4` eligible PIDs in `2..=8`!
    //    So BOTH `retired=6` AND `retired=5` MUST be rejected, while `retired=4` passes — AND
    //    if `next_id=9` forces a live early-born delta leaf into `2..=8`, `retired=4, delta=1`
    //    (`4 + 1 + 3 = 8 > 7`) MUST ALSO be rejected!
    let mut bad_post_early = bad_bitmap.clone();
    bad_post_early.disk_gen = 4;
    bad_post_early.lidx_bound_gen = 4;
    bad_post_early.retired_leaves = 6;
    assert!(
        check_invariants(&bad_post_early, 8).is_err(),
        "PLANTED BUG 3U (Audit #38 P2-2: post-recycling early-birth roots allow retired=6 > 4 in 2..=8) SURVIVED!"
    );
    let mut bad_post_early_5 = bad_post_early.clone();
    bad_post_early_5.retired_leaves = 5;
    assert!(
        check_invariants(&bad_post_early_5, 8).is_err(),
        "PLANTED BUG 3U (Audit #39 P2-1: post-recycling no-op checkpoints dropped M_snap exclusion, allowing retired=5 > 4) SURVIVED!"
    );
    let mut ok_post_early = bad_post_early.clone();
    ok_post_early.retired_leaves = 4;
    assert!(
        check_invariants(&ok_post_early, 8).is_ok(),
        "valid post-recycling early-birth tight bitmap occupancy (4 == 8 - 1 - 3) must pass!"
    );
    let mut bad_post_forced_delta = ok_post_early.clone();
    bad_post_forced_delta.next_id = 9;
    bad_post_forced_delta.delta_spans = 1;
    assert!(
        check_invariants(&bad_post_forced_delta, 8).is_err(),
        "PLANTED BUG 3U (Audit #39 P2-1: forced early-born delta leaf + 4 retired + 3 roots = 8 > 7 in 2..=8) SURVIVED!"
    );
    bad_post_forced_delta.next_id = 10; // pid 9 above bitmap holds the delta leaf cleanly!
    assert!(
        check_invariants(&bad_post_forced_delta, 8).is_ok(),
        "valid delta leaf placed above lidx_max_pid at pid 9 must pass!"
    );

    // 4. Audit #38 P2-3: Non-saturating root-only occupancy check MUST reject impossible
    //    `lidx_snap_gen=1, disk_gen=2, lidx_max_pid=3, next_id=4, phys=2@0, merkle=3@2, ret=0, delta=0`
    //    (only 2 ordinary PIDs {2,3}, yet 2 live roots + quarantined M_snap require 3 distinct PIDs)!
    let mut bad_root_only = bad_joint.clone();
    bad_root_only.lidx_snap_gen = 1;
    bad_root_only.disk_gen = 2;
    bad_root_only.lidx_bound_gen = 2;
    bad_root_only.lidx_max_pid = 3;
    bad_root_only.next_id = 4;
    bad_root_only.physical_root = PageRef { id: 2, birth_generation: 0 };
    bad_root_only.merkle_root = PageRef { id: 3, birth_generation: 2 };
    bad_root_only.lidx_bound_root = bad_root_only.physical_root;
    bad_root_only.retired_leaves = 0;
    bad_root_only.delta_spans = 0;
    assert!(
        check_invariants(&bad_root_only, 8).is_err(),
        "PLANTED BUG 3U (Audit #38 P2-3: saturating subtraction masked impossible 3-root occupancy in 2..4) SURVIVED!"
    );
    let mut ok_root_only = bad_root_only.clone();
    ok_root_only.lidx_max_pid = 4;
    ok_root_only.next_id = 5;
    assert!(
        check_invariants(&ok_root_only, 8).is_ok(),
        "valid 3-root pre-recycling state in 2..5 (phys=2@0, M_snap@1, merkle=3@2) must pass!"
    );

    // 5. Audit #38 P2-1: Transition capacity check (`check_prev_delta_spans_fit` / `AsyncCkptComplete`)
    //    MUST reserve quarantined `M_snap` when `next.disk_gen <= lidx_snap_gen + 2` AND
    //    `prev.merkle_root.birth_generation > lidx_snap_gen`!
    //    Exact Codex counterexample: `prev(gen=4, snap=3, phys=6@4, merkle=3@4, next_id=10, ret=3, delta=1)`
    //    -> `next(gen=5, snap=3, phys=4@5, merkle=5@5, next_id=20, ret=4, delta=1)`:
    //    shared `2..10` has 8 PIDs minus 4 observed roots `{3,4,5,6}` minus 1 quarantined `M_snap` = 3,
    //    so `prev.retired(3) + prev.delta(1) = 4 > 3` MUST be rejected!
    let mut tr_prev = inflight_st.clone();
    tr_prev.disk_gen = 4;
    tr_prev.lidx_snap_gen = 3;
    tr_prev.lidx_bound_gen = 4;
    tr_prev.lidx_max_pid = 9;
    tr_prev.next_id = 10;
    tr_prev.physical_root = PageRef { id: 6, birth_generation: 4 };
    tr_prev.merkle_root = PageRef { id: 3, birth_generation: 4 };
    tr_prev.lidx_bound_root = tr_prev.physical_root;
    tr_prev.retired_leaves = 3;
    tr_prev.delta_spans = 1;
    assert!(check_invariants(&tr_prev, 8).is_ok());

    let mut tr_next = valid_ckpt_next.clone();
    tr_next.disk_gen = 5;
    tr_next.lidx_snap_gen = 3;
    tr_next.lidx_bound_gen = 5;
    tr_next.lidx_max_pid = 9;
    tr_next.next_id = 20;
    tr_next.physical_root = PageRef { id: 4, birth_generation: 5 };
    tr_next.merkle_root = PageRef { id: 5, birth_generation: 5 };
    tr_next.lidx_bound_root = tr_next.physical_root;
    tr_next.retired_leaves = 4;
    tr_next.delta_spans = 1;
    assert!(check_invariants(&tr_next, 8).is_ok());
    assert!(
        check_next_step(&tr_prev, &tr_next, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #38 P2-1: transition omitted quarantined M_snap in shared 2..10) SURVIVED!"
    );
    // Raising `tr_prev.next_id` from 10 to 11 gives 9 shared PIDs (`4 + 4 + 1 = 9 <= 9`) -> VALID!
    tr_prev.next_id = 11;
    assert!(
        check_next_step(&tr_prev, &tr_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid transition with 9 shared PIDs (4 occupied + 4 roots + 1 M_snap == 9) must pass!"
    );

    // 6. Audit #39 P2-2: Immediately preceding generation's quarantined root rewrite (independent
    //    of `lidx_snap_gen`!): `prev(gen=4, snap=1, phys=6@4, merkle=3@1, next_id=16, ret=4, delta=1)`
    //    -> `next(gen=5, phys=4@5, merkle=5@5, next_id=7, ret=5, delta=1)`:
    //    `phys=6@4` retired its predecessor `P_prev_prev` at gen 4, still quarantined at gen 5!
    //    Shared `2..7` has 5 PIDs, but 4 observed roots + 1 `prev.delta` + 1 `P_prev_prev` = 6 > 5 -> REJECTED!
    let mut gen4_prev = shrink_prev_ok.clone();
    gen4_prev.physical_root = PageRef::new(6, 4);
    gen4_prev.lidx_bound_root = PageRef::new(6, 4);
    assert!(
        check_next_step(&gen4_prev, &shrink_next_att, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #39 P2-2: omitted gen-4 physical predecessor quarantine at next_id=7) SURVIVED!"
    );
    let mut gen4_next_ok = shrink_next_att.clone();
    gen4_next_ok.next_id = 8; // 6 shared PIDs (`4 + 1 + 1 == 6`) -> VALID!
    assert!(
        check_next_step(&gen4_prev, &gen4_next_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid gen-4 rewrite transition with next_id=8 (6 == 6) must pass!"
    );

    // 7. Audit #39 P2-3: Independent base-snapshot root feasibility!
    //    (a) Dual-tree `lidx_max_pid=2` is impossible (2 distinct base roots cannot fit in `2..=2`)!
    let mut bad_base_max2 = ok_post_early.clone();
    bad_base_max2.disk_gen = 5;
    bad_base_max2.lidx_bound_gen = 5;
    bad_base_max2.lidx_max_pid = 2;
    bad_base_max2.physical_root = PageRef::new(4, 5);
    bad_base_max2.merkle_root = PageRef::new(5, 5);
    bad_base_max2.lidx_bound_root = bad_base_max2.physical_root;
    bad_base_max2.retired_leaves = 1;
    bad_base_max2.delta_spans = 0;
    assert!(
        check_invariants(&bad_base_max2, 8).is_err(),
        "PLANTED BUG 3U (Audit #39 P2-3: dual-tree lidx_max_pid=2 accepted!) SURVIVED!"
    );
    //    (b) High-PID boundary: `lidx_max_pid = u32::MAX + 1` where continuously-live base Merkle
    //        root occupies that sole above-bitmap PID -> original base physical root MUST have
    //        been bitmap-visible (`<= u32::MAX`), so `retired_leaves = 0` MUST be rejected!
    let hi_pid = (u32::MAX as u64) + 1;
    let mut bad_hi_pid = ok_post_early.clone();
    bad_hi_pid.disk_gen = 5;
    bad_hi_pid.lidx_snap_gen = 1;
    bad_hi_pid.lidx_bound_gen = 5;
    bad_hi_pid.lidx_max_pid = hi_pid;
    bad_hi_pid.next_id = hi_pid + 10;
    bad_hi_pid.physical_root = PageRef::new(hi_pid + 2, 5);
    bad_hi_pid.merkle_root = PageRef::new(hi_pid, 1);
    bad_hi_pid.lidx_bound_root = bad_hi_pid.physical_root;
    bad_hi_pid.retired_leaves = 0;
    bad_hi_pid.delta_spans = 0;
    assert!(
        check_invariants(&bad_hi_pid, 8).is_err(),
        "PLANTED BUG 3U (Audit #39 P2-3: sole above-bitmap PID taken by base Merkle root yet retired_leaves=0) SURVIVED!"
    );
    let mut ok_hi_pid = bad_hi_pid.clone();
    ok_hi_pid.lidx_max_pid = hi_pid + 1; // 2 above-bitmap base slots: base phys could live at hi_pid + 1!
    assert!(
        check_invariants(&ok_hi_pid, 8).is_ok(),
        "valid high-PID state with 2 above-bitmap base slots must pass!"
    );

    // 8. Audit #40 P2-1: Growing `next.next_id` from 16 to 17 MUST NOT bypass predecessor
    //    quarantine in `AsyncCkptComplete` effective retirement capacity (`gen1_bad_zero_delta`
    //    with `next_id = 17, retired = 10` MUST STILL be rejected; `retired = 9` passes)!
    let mut grow_gen1_bad = gen1_bad_zero_delta.clone();
    grow_gen1_bad.next_id = 17;
    assert!(
        check_next_step(&inflight_st, &grow_gen1_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-1: allocator growth next_id=17 bypassed gen-1 predecessor quarantine) SURVIVED!"
    );
    let mut grow_gen1_ok = grow_gen1_bad.clone();
    grow_gen1_ok.retired_leaves = 9;
    assert!(
        check_next_step(&inflight_st, &grow_gen1_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid gen-1 rewrite with allocator growth next_id=17 and retired=9 must pass!"
    );

    // 9. Audit #40 P2-2: Recycled `prev.physical_root` retired again with `newly_retired = 0`
    //    MUST STILL be reserved in `AsyncCkptComplete` joint occupancy!
    //    `gen4_prev -> gen4_next_ok` with `retired_leaves = 4 (newly=0), delta_spans = 2, next_id = 8`:
    //    requires 4 roots `{4,5,3,6}` + 1 gen-4 predecessor + 2 deltas = 7 > 6 -> REJECTED!
    let mut rec_phys_bad = gen4_next_ok.clone();
    rec_phys_bad.retired_leaves = 4; // newly_retired == 0 (recycled PID already in prev.retired_leaves!)
    rec_phys_bad.delta_spans = 2;
    assert!(
        check_next_step(&gen4_prev, &rec_phys_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-2: recycled prev.physical_root omitted from joint occupancy when newly_retired=0) SURVIVED!"
    );
    let mut rec_phys_ok = rec_phys_bad.clone();
    rec_phys_ok.delta_spans = 1; // 4 roots + 1 predecessor + 1 delta == 6 -> VALID!
    assert!(
        check_next_step(&gen4_prev, &rec_phys_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid recycled prev.physical_root transition with delta_spans=1 must pass!"
    );

    // 10. Audit #40 P2-3: High-PID above-bitmap feasibility accounts for early-born replacement
    //     roots (`phys = H@2` occupies sole above-bitmap base PID `H = u32::MAX + 1`, so original
    //     base physical root was necessarily bitmap-visible -> `retired_leaves = 0` MUST fail)!
    let mut bad_hi_repl = bad_hi_pid.clone();
    bad_hi_repl.disk_gen = 2;
    bad_hi_repl.lidx_snap_gen = 1;
    bad_hi_repl.lidx_bound_gen = 2;
    bad_hi_repl.lidx_max_pid = hi_pid;
    bad_hi_repl.next_id = hi_pid + 10;
    bad_hi_repl.physical_root = PageRef::new(hi_pid, 2);
    bad_hi_repl.merkle_root = PageRef::new(3, 1);
    bad_hi_repl.lidx_bound_root = bad_hi_repl.physical_root;
    bad_hi_repl.retired_leaves = 0;
    bad_hi_repl.delta_spans = 0;
    assert!(
        check_invariants(&bad_hi_repl, 8).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-3: early-born phys=H@2 takes sole above-bitmap PID yet retired=0) SURVIVED!"
    );
    let mut ok_hi_repl = bad_hi_repl.clone();
    ok_hi_repl.physical_root = PageRef::new(hi_pid + 1, 2); // above lidx_max_pid=H -> base phys could live at H!
    ok_hi_repl.lidx_bound_root = ok_hi_repl.physical_root;
    assert!(
        check_invariants(&ok_hi_repl, 8).is_ok(),
        "valid early-born replacement root above lidx_max_pid=H with retired=0 must pass!"
    );

    // 11. Audit #40 P2-4: Original Merkle root `M_snap` earliest subsequent flat RETIREMENT is
    //     `lidx_snap_gen + 4` (not `+ 3`), so at `snap=1, disk_gen=4, lidx_max_pid=8, phys=9@4,
    //     merkle=5@2`, BOTH `5@2` AND `M_snap` remain excluded from `2..=8` -> max retired = 5!
    let mut bad_merkle_gen4 = ok_post_early.clone();
    bad_merkle_gen4.disk_gen = 4;
    bad_merkle_gen4.lidx_snap_gen = 1;
    bad_merkle_gen4.lidx_bound_gen = 4;
    bad_merkle_gen4.lidx_max_pid = 8;
    bad_merkle_gen4.next_id = 16;
    bad_merkle_gen4.physical_root = PageRef::new(9, 4);
    bad_merkle_gen4.merkle_root = PageRef::new(5, 2);
    bad_merkle_gen4.lidx_bound_root = bad_merkle_gen4.physical_root;
    bad_merkle_gen4.retired_leaves = 6;
    bad_merkle_gen4.delta_spans = 0;
    assert!(
        check_invariants(&bad_merkle_gen4, 8).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-4: M_snap exclusion expired 1 gen too early at phys=9@4) SURVIVED!"
    );
    let mut ok_merkle_gen4 = bad_merkle_gen4.clone();
    ok_merkle_gen4.retired_leaves = 5;
    assert!(
        check_invariants(&ok_merkle_gen4, 8).is_ok(),
        "valid gen-4 state excluding M_snap + merkle 5@2 (retired=5 == 7 - 2) must pass!"
    );

    // 12. Audit #40 P2-5: Standalone `check_invariants` MUST enforce current-generation predecessor
    //     quarantine (`snap=1, disk_gen=5, lidx_max_pid=15, next_id=8, phys=4@5, merkle=5@5,
    //     retired=4, delta=3` -> 2 live roots + 2 gen-5 predecessors + 3 deltas = 7 > 6 -> REJECTED)!
    let mut bad_cur_pred = ok_post_early.clone();
    bad_cur_pred.disk_gen = 5;
    bad_cur_pred.lidx_snap_gen = 1;
    bad_cur_pred.lidx_bound_gen = 5;
    bad_cur_pred.lidx_max_pid = 15;
    bad_cur_pred.next_id = 8;
    bad_cur_pred.physical_root = PageRef::new(4, 5);
    bad_cur_pred.merkle_root = PageRef::new(5, 5);
    bad_cur_pred.lidx_bound_root = bad_cur_pred.physical_root;
    bad_cur_pred.retired_leaves = 4;
    bad_cur_pred.delta_spans = 3;
    assert!(
        check_invariants(&bad_cur_pred, 8).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-5: standalone check_invariants omitted gen-5 predecessor quarantine) SURVIVED!"
    );
    let mut ok_cur_pred = bad_cur_pred.clone();
    ok_cur_pred.delta_spans = 2; // 2 live + 2 predecessors + 2 deltas == 6 -> VALID!
    assert!(
        check_invariants(&ok_cur_pred, 8).is_ok(),
        "valid gen-5 state with delta_spans=2 (2+2+2 == 6) must pass!"
    );

    // 13. Audit #40 P2-6: `CompactDetachLidx` at `prev.disk_gen == u64::MAX` MUST return clean `Err`
    //     (ZERO arithmetic overflow panic even in debug builds!)!
    let mut comp_u64_max_prev = shrink_comp_prev_ok.clone();
    comp_u64_max_prev.disk_gen = u64::MAX;
    comp_u64_max_prev.lidx_snap_gen = u64::MAX - 5;
    comp_u64_max_prev.lidx_bound_gen = u64::MAX;
    comp_u64_max_prev.physical_root = PageRef::new(6, u64::MAX);
    comp_u64_max_prev.merkle_root = PageRef::new(3, u64::MAX);
    comp_u64_max_prev.lidx_bound_root = comp_u64_max_prev.physical_root;
    let mut comp_u64_max_next = shrink_comp_next.clone();
    comp_u64_max_next.disk_gen = u64::MAX;
    comp_u64_max_next.physical_root = PageRef::new(4, u64::MAX);
    comp_u64_max_next.merkle_root = PageRef::new(5, u64::MAX);
    assert!(
        check_next_step(&comp_u64_max_prev, &comp_u64_max_next, "CompactDetachLidx", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #40 P2-6: CompactDetachLidx at u64::MAX must fail cleanly without overflow!) SURVIVED!"
    );

    // 14. Audit #41 P2-2: Occupied above-bitmap shared slot (`next.merkle_root = 16@5` fills sole
    //     above-bitmap slot `16` in `2..17`) forces gen-4 predecessor into `2..=15` -> max 11
    //     new retirements (`prev.retired=1 -> next.retired=13` REJECTED; `next.retired=12` PASSES)!
    let mut occ_prev = abs_later_prev.clone();
    occ_prev.disk_gen = 4;
    occ_prev.lidx_snap_gen = 1;
    occ_prev.lidx_bound_gen = 4;
    occ_prev.lidx_max_pid = 15;
    occ_prev.next_id = 17;
    occ_prev.physical_root = PageRef::new(6, 4);
    occ_prev.merkle_root = PageRef::new(3, 1);
    occ_prev.lidx_bound_root = occ_prev.physical_root;
    occ_prev.retired_leaves = 1;
    occ_prev.delta_spans = 0;
    let mut occ_next_bad = abs_later_next.clone();
    occ_next_bad.disk_gen = 5;
    occ_next_bad.lidx_snap_gen = 1;
    occ_next_bad.lidx_bound_gen = 5;
    occ_next_bad.lidx_max_pid = 15;
    occ_next_bad.next_id = 18;
    occ_next_bad.physical_root = PageRef::new(4, 5);
    occ_next_bad.merkle_root = PageRef::new(16, 5);
    occ_next_bad.lidx_bound_root = occ_next_bad.physical_root;
    occ_next_bad.retired_leaves = 13;
    occ_next_bad.delta_spans = 0;
    assert!(
        check_next_step(&occ_prev, &occ_next_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #41 P2-2: occupied above-bitmap slot 16 forced predecessor into bitmap, 12 new retirements > 11) SURVIVED!"
    );
    let mut occ_next_ok = occ_next_bad.clone();
    occ_next_ok.retired_leaves = 12;
    assert!(
        check_next_step(&occ_prev, &occ_next_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid 11 new retirements with occupied above-bitmap slot 16 must pass!"
    );

    // 15. Audit #41 P2-3: Original Merkle root `M_snap` bitmap exclusion through `S + 3` in
    //     transition checks too! `prev(gen=3, snap=1, phys=6@2, merkle=5@2, lidx_max_pid=8, ret=1)`
    //     -> `next(gen=4, phys=9@4, merkle=10@4, ret=6)`: BOTH `5@2` AND `M_snap` excluded in `2..=8`
    //     -> max 5 (`ret=6` REJECTED; `ret=5` PASSES)!
    let mut m3_prev = abs_later_prev.clone();
    m3_prev.disk_gen = 3;
    m3_prev.lidx_snap_gen = 1;
    m3_prev.lidx_bound_gen = 3;
    m3_prev.lidx_max_pid = 8;
    m3_prev.next_id = 16;
    m3_prev.physical_root = PageRef::new(6, 2);
    m3_prev.merkle_root = PageRef::new(5, 2);
    m3_prev.lidx_bound_root = m3_prev.physical_root;
    m3_prev.retired_leaves = 1;
    m3_prev.delta_spans = 0;
    let mut m3_next_bad = abs_later_next.clone();
    m3_next_bad.disk_gen = 4;
    m3_next_bad.lidx_snap_gen = 1;
    m3_next_bad.lidx_bound_gen = 4;
    m3_next_bad.lidx_max_pid = 8;
    m3_next_bad.next_id = 16;
    m3_next_bad.physical_root = PageRef::new(9, 4);
    m3_next_bad.merkle_root = PageRef::new(10, 4);
    m3_next_bad.lidx_bound_root = m3_next_bad.physical_root;
    m3_next_bad.retired_leaves = 6;
    m3_next_bad.delta_spans = 0;
    assert!(
        check_next_step(&m3_prev, &m3_next_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #41 P2-3: transition omitted M_snap S+3 bitmap exclusion alongside prev.merkle=5@2) SURVIVED!"
    );
    let mut m3_next_ok = m3_next_bad.clone();
    m3_next_ok.retired_leaves = 5;
    assert!(
        check_next_step(&m3_prev, &m3_next_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid S+3 transition with retired=5 (excluding 5@2 and M_snap) must pass!"
    );

    // 16. Audit #41 P2-4: Standalone predecessor quarantine persists for 1 additional generation
    //     (`disk_gen = 6`, roots `4@5, 5@5`, `next_id = 8`, `delta = 3` -> 2+2+3 = 7 > 6 -> REJECTED)!
    let mut bad_prev_gen_pred = bad_cur_pred.clone();
    bad_prev_gen_pred.disk_gen = 6;
    bad_prev_gen_pred.lidx_bound_gen = 6;
    assert!(
        check_invariants(&bad_prev_gen_pred, 8).is_err(),
        "PLANTED BUG 3U (Audit #41 P2-4: standalone check_invariants missed gen-5 predecessors still quarantined at gen 6) SURVIVED!"
    );
    let mut ok_prev_gen_pred = bad_prev_gen_pred.clone();
    ok_prev_gen_pred.delta_spans = 2;
    assert!(
        check_invariants(&ok_prev_gen_pred, 8).is_ok(),
        "valid gen-6 state with gen-5 predecessors and delta=2 must pass!"
    );

    // 17. Audit #41 P2-5: High-PID base feasibility during pre-recycling constrains `lidx_max_pid`
    //     by `next_id - 1` (`snap=1, disk_gen=2, lidx_max_pid=u32::MAX+1, next_id=16, retired=0` -> REJECTED)!
    let mut bad_hi_shrink = bad_hi_repl.clone();
    bad_hi_shrink.next_id = 16;
    bad_hi_shrink.physical_root = PageRef::new(4, 2);
    bad_hi_shrink.merkle_root = PageRef::new(3, 1);
    bad_hi_shrink.lidx_bound_root = bad_hi_shrink.physical_root;
    bad_hi_shrink.retired_leaves = 0;
    assert!(
        check_invariants(&bad_hi_shrink, 8).is_err(),
        "PLANTED BUG 3U (Audit #41 P2-5: pre-recycling high-PID base feasibility ignored allocator shrinkage next_id=16) SURVIVED!"
    );

    // 18. Audit #41 P2-6: Single-tree (`merkle_root = NULL`) pre-recycling compaction MUST enforce
    //     retirement persistence (`snap=1, disk_gen=2->3, prev.retired=8, next_id=6` -> REJECTED)!
    let mut single_prev = shrink_comp_prerecycle_ok.clone();
    single_prev.disk_gen = 2;
    single_prev.lidx_snap_gen = 1;
    single_prev.lidx_bound_gen = 2;
    single_prev.lidx_max_pid = 15;
    single_prev.next_id = 16;
    single_prev.physical_root = PageRef::new(4, 2);
    single_prev.merkle_root = PageRef::NULL;
    single_prev.lidx_bound_root = single_prev.physical_root;
    single_prev.retired_leaves = 8;
    single_prev.delta_spans = 0;
    let mut single_next_bad = shrink_comp_next.clone();
    single_next_bad.disk_gen = 3;
    single_next_bad.physical_root = PageRef::new(5, 3);
    single_next_bad.merkle_root = PageRef::NULL;
    single_next_bad.next_id = 6;
    assert!(
        check_next_step(&single_prev, &single_next_bad, "CompactDetachLidx", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #41 P2-6: single-tree compaction bypassed pre-recycling retirement persistence) SURVIVED!"
    );
    let mut single_next_ok = single_next_bad.clone();
    single_next_ok.next_id = 12; // 10 ordinary PIDs >= 8 retired + 2 roots -> VALID!
    assert!(
        check_next_step(&single_prev, &single_next_ok, "CompactDetachLidx", 8, 2).is_ok(),
        "valid single-tree pre-recycling compaction with next_id=12 must pass!"
    );

    // 19. Audit #42 P2-1..P2-5 regressions (incl. legitimate v1/v2 `collapse_root` positive test!):
    // (a) P2-1: Intervening no-op at gen 5 preserves gen-4 predecessor in cumulative lower bound (6):
    let mut noop_dis_prev = dis_prev.clone();
    noop_dis_prev.disk_gen = 5;
    noop_dis_prev.lidx_bound_gen = 5;
    let mut noop_dis_next5 = dis_next_bad5.clone();
    noop_dis_next5.disk_gen = 6;
    noop_dis_next5.lidx_bound_gen = 6;
    noop_dis_next5.physical_root = PageRef::new(4, 6);
    noop_dis_next5.merkle_root = PageRef::new(5, 6);
    noop_dis_next5.lidx_bound_root = noop_dis_next5.physical_root;
    assert!(
        check_next_step(&noop_dis_prev, &noop_dis_next5, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #42 P2-1: intervening no-op lost gen-4 predecessor in cumulative bound) SURVIVED!"
    );
    let mut noop_dis_next6 = noop_dis_next5.clone();
    noop_dis_next6.retired_leaves = 6;
    assert!(
        check_next_step(&noop_dis_prev, &noop_dis_next6, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid intervening no-op with retired=6 must pass!"
    );
    // (b) P2-2: `M_snap` S+3 exclusion holds even when `prev.retired_leaves == 0` if new roots > max_pid:
    let mut m3_zero_prev = m3_prev.clone();
    m3_zero_prev.physical_root = PageRef::new(6, 1);
    m3_zero_prev.lidx_bound_root = m3_zero_prev.physical_root;
    m3_zero_prev.retired_leaves = 0;
    assert!(
        check_next_step(&m3_zero_prev, &m3_next_bad, "AsyncCkptComplete", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #42 P2-2: M_snap exclusion dropped at prev.retired_leaves=0) SURVIVED!"
    );
    assert!(
        check_next_step(&m3_zero_prev, &m3_next_ok, "AsyncCkptComplete", 8, 2).is_ok(),
        "valid S+3 transition from prev.retired_leaves=0 with retired=5 must pass!"
    );
    // (c) P2-3: Standalone high-PID with recent quarantined physical predecessor `< next_id=16`:
    let mut bad_hi_recent = bad_hi_shrink.clone();
    bad_hi_recent.disk_gen = 4;
    bad_hi_recent.lidx_bound_gen = 4;
    bad_hi_recent.physical_root = PageRef::new(4, 4);
    bad_hi_recent.lidx_bound_root = bad_hi_recent.physical_root;
    assert!(
        check_invariants(&bad_hi_recent, 8).is_err(),
        "PLANTED BUG 3U (Audit #42 P2-3: high-PID recent predecessor < next_id=16 yet retired=0) SURVIVED!"
    );
    // (d) P2-4: Single-tree pre-recycling compaction joint occupancy with fresh root (`8+2+1=11 > 10`):
    let mut single_prev_d2 = single_prev.clone();
    single_prev_d2.delta_spans = 2;
    assert!(
        check_next_step(&single_prev_d2, &single_next_ok, "CompactDetachLidx", 8, 2).is_err(),
        "PLANTED BUG 3U (Audit #42 P2-4: single-tree retired(8)+delta(2)+fresh_root(1)=11 > 10) SURVIVED!"
    );
    // (e) P2-5: Legitimate single-tree v1/v2 `collapse_root` promoting pre-snapshot child MUST PASS!
    let mut collapse_prev = inflight_st.clone();
    collapse_prev.merkle_root = PageRef::NULL;
    collapse_prev.disk_gen = 2;
    collapse_prev.lidx_snap_gen = 1;
    collapse_prev.lidx_bound_gen = 2;
    collapse_prev.physical_root = PageRef::new(6, 2);
    collapse_prev.lidx_bound_root = collapse_prev.physical_root;
    collapse_prev.retired_leaves = 1;
    collapse_prev.delta_spans = 0;
    let mut collapse_next = valid_ckpt_next.clone();
    collapse_next.merkle_root = PageRef::NULL;
    collapse_next.disk_gen = 3;
    collapse_next.lidx_snap_gen = 1;
    collapse_next.lidx_bound_gen = 3;
    collapse_next.physical_root = PageRef::new(2, 1); // promoted pre-snapshot committed child!
    collapse_next.lidx_bound_root = collapse_next.physical_root;
    collapse_next.retired_leaves = 2;
    collapse_next.delta_spans = 0;
    assert!(
        check_next_step(&collapse_prev, &collapse_next, "AsyncCkptComplete", 8, 2).is_ok(),
        "Audit #42 P2-5: legitimate single-tree v1/v2 collapse_root promoting older child must pass!"
    );
}

#[test]
fn planted_bug_4_codeslab_reachability_oracle_catches_missing_and_bitrot() {
    let dir = tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"planted-cs-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .auto_checkpoint(false)
        .async_checkpoint(false);

    let code_good = vec![0x60, 0x00, 0x60, 0x00, 0xf3, 0xAA, 0xBB, 0xCC, 0xDD];
    let h_good = keccak256(&code_good);
    let h_missing = keccak256(b"never-written-bytecode-payload");
    let acct_good = AccountHash(keccak256(b"planted-cs-good"));
    let acct_missing = AccountHash(keccak256(b"planted-cs-missing-omitted-candidate"));

    // Fixture A (Gates 4A & 4B): Missing overlay-only code (ZERO candidate list!) & missing durable code!
    {
        let db_path = dir.path().join("planted_cs_missing.db");
        let code_path = dir.path().join("planted_cs_missing.code");
        let db = Arc::new(
            Database::create_v6(Arc::new(PosixFileStore::create_new(&db_path).unwrap()), cfg, genesis)
                .unwrap(),
        );
        let store = EthrexStateStore::new(db);
        store.attach_code_slab(&code_path, 0).unwrap();
        let slab = store.code_slab().unwrap();

        store.put_code(h_good, &code_good).unwrap();
        store.flush_code_slab().unwrap();
        let r1 = store
            .database()
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"pcs-blk-1"),
                accounts: vec![(
                    acct_good,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::ZERO,
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: h_good,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        store.checkpoint_through(r1.visible.block.hash).unwrap();
        verify_reachable_codeslab_completeness(&store.state_view(At::Head).unwrap(), &slab, true)
            .unwrap();

        // Gate 4A: Commit overlay-only contract with missing bytecode — oracle discovers it with ZERO hints!
        let r2 = store
            .database()
            .commit_flat_v2(FlatBlockUpdate {
                parent: r1.visible.block,
                block_number: 2,
                block_hash: keccak256(b"pcs-blk-2-missing"),
                accounts: vec![(
                    acct_missing,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::ZERO,
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: h_missing,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        let err_4a = verify_reachable_codeslab_completeness(
            &store.state_view(At::Head).unwrap(),
            &slab,
            true,
        )
        .unwrap_err();
        assert_eq!(
            err_4a,
            CodeCompletenessViolation::MissingCode {
                account: acct_missing,
                code_hash: h_missing,
            },
            "PLANTED BUG 4A SURVIVED: exhaustive live oracle missed overlay-only contract with missing code!"
        );

        // Gate 4B: Checkpoint missing-code contract to disk -> durable check catches it too!
        store.checkpoint_through(r2.visible.block.hash).unwrap();
        let err_4b = verify_reachable_codeslab_completeness(
            &store.state_view(At::Head).unwrap(),
            &slab,
            true,
        )
        .unwrap_err();
        assert_eq!(
            err_4b,
            CodeCompletenessViolation::MissingCode {
                account: acct_missing,
                code_hash: h_missing,
            }
        );
        drop(slab);
        store.shutdown().unwrap();
    }

    // Fixture B (Gate 4C — completely isolated clean fixture!): 1-bit disk corruption in `.code`!
    {
        let db_path = dir.path().join("planted_cs_bitrot.db");
        let code_path = dir.path().join("planted_cs_bitrot.code");
        let db = Arc::new(
            Database::create_v6(Arc::new(PosixFileStore::create_new(&db_path).unwrap()), cfg, genesis)
                .unwrap(),
        );
        let store = EthrexStateStore::new(db);
        store.attach_code_slab(&code_path, 0).unwrap();
        let slab = store.code_slab().unwrap();

        store.put_code(h_good, &code_good).unwrap();
        store.flush_code_slab().unwrap();
        let r1 = store
            .database()
            .commit_flat_v2(FlatBlockUpdate {
                parent: genesis,
                block_number: 1,
                block_hash: keccak256(b"pcs-bitrot-blk-1"),
                accounts: vec![(
                    acct_good,
                    Some(AccountState {
                        nonce: 1,
                        balance: U256::ZERO,
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: h_good,
                    }),
                )],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
        store.checkpoint_through(r1.visible.block.hash).unwrap();
        // Clean baseline PASSES!
        verify_reachable_codeslab_completeness(&store.state_view(At::Head).unwrap(), &slab, true)
            .unwrap();

        // Flip 1 bit in the last byte of bytecode on disk!
        {
            let mut f = OpenOptions::new().read(true).write(true).open(&code_path).unwrap();
            let len = f.metadata().unwrap().len();
            f.seek(SeekFrom::Start(len - 1)).unwrap();
            let mut b = [0u8; 1];
            f.read_exact(&mut b).unwrap();
            b[0] ^= 0x01;
            f.seek(SeekFrom::Start(len - 1)).unwrap();
            f.write_all(&b).unwrap();
            f.sync_all().unwrap();
        }
        let err_4c = verify_reachable_codeslab_completeness(
            &store.state_view(At::Head).unwrap(),
            &slab,
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err_4c, CodeCompletenessViolation::ScrubError(ref msg) if msg.contains("CRC32C")),
            "PLANTED BUG 4C: expected CodeCompletenessViolation::ScrubError(CRC32C), got {err_4c:?}"
        );
        drop(slab);
        store.shutdown().unwrap();
    }
}

#[test]
fn planted_bug_5_block_journal_protocol_spec_and_runtime_kills() {
    let root = repo_root();
    let bj_src = std::fs::read_to_string(root.join("src/block_journal.rs")).unwrap();
    let adapter_src = std::fs::read_to_string(root.join("src/ethrex_adapter.rs")).unwrap();
    let bj_tla =
        std::fs::read_to_string(root.join("specs/BlockJournalCrashAndReorg.tla")).unwrap();
    let bj_cfg =
        std::fs::read_to_string(root.join("specs/BlockJournalCrashAndReorg.cfg")).unwrap();

    let expected_invs = [
        "PreconfirmedBlocksNeverLost",
        "DurableJournalOverlapExact",
        "VisibleStateMatchesAckChain",
        "PruneNeverDropsUncheckpointedBlocks",
        "MidFileBitRotFailsClosed",
        "RingNeverOverwritesLiveEntries",
    ];
    let expected_actions = [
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
    ];

    // Confirm REAL baselines PASS through the shared Drift Guard core!
    check_block_journal_protocol_anchors(&bj_src, &adapter_src).unwrap();
    check_tla_spec_parity(
        "BlockJournalCrashAndReorg",
        &bj_tla,
        &bj_cfg,
        &expected_invs,
        &[],
        &expected_actions,
    )
    .unwrap();

    // Gate 8A: Delete `journal.verify_lineage(parent)` in `commit_l2_block_inner` (M1 regression).
    let mut mut_6a = adapter_src.clone();
    let pos_6a = mut_6a.find("fn commit_l2_block_inner(").unwrap();
    let rel_6a = mut_6a[pos_6a..].find("journal.verify_lineage(parent)").unwrap();
    mut_6a.replace_range(
        pos_6a + rel_6a..pos_6a + rel_6a + "journal.verify_lineage(parent)".len(),
        "Ok(())",
    );
    assert!(
        check_block_journal_protocol_anchors(&bj_src, &mut_6a).is_err(),
        "PLANTED BUG 8A SURVIVED: deleted verify_lineage(parent) in commit_l2_block_inner!"
    );

    // Gate 8B: Delete `UnsafeCheckpointLag` guard in `attach_block_journal` (H4 regression).
    let mut mut_6b = adapter_src.clone();
    let pos_6b = mut_6b.find("pub fn attach_block_journal(").unwrap();
    let rel_6b = mut_6b[pos_6b..].find("UnsafeCheckpointLag").unwrap();
    mut_6b.replace_range(
        pos_6b + rel_6b..pos_6b + rel_6b + "UnsafeCheckpointLag".len(),
        "RemovedLagGuard",
    );
    assert!(
        check_block_journal_protocol_anchors(&bj_src, &mut_6b).is_err(),
        "PLANTED BUG 8B SURVIVED: deleted UnsafeCheckpointLag guard in attach_block_journal!"
    );

    // Gate 8C: Remove `check_lineage(base_number, base_hash, &entries, block)` before `redirty_circular_arc(`.
    let mut mut_6c = bj_src.clone();
    let pos_6c = mut_6c.find("fn open_writable_inner(").unwrap();
    let target_6c = "check_lineage(base_number, base_hash, &entries, block)";
    let rel_6c = mut_6c[pos_6c..].find(target_6c).unwrap();
    mut_6c.replace_range(pos_6c + rel_6c..pos_6c + rel_6c + target_6c.len(), "Ok(())");
    assert!(
        check_block_journal_protocol_anchors(&mut_6c, &adapter_src).is_err(),
        "PLANTED BUG 8C SURVIVED: bypassed check_lineage before reopen durability sync!"
    );

    // Gate 8D: Delete `tmp_file.sync_all()` before `rename` in `write_fresh_ring_file`.
    let mut mut_6d = bj_src.clone();
    let pos_6d = mut_6d.find("fn write_fresh_ring_file(").unwrap();
    let rel_6d = mut_6d[pos_6d..].find("tmp_file.sync_all()").unwrap();
    mut_6d.replace_range(
        pos_6d + rel_6d..pos_6d + rel_6d + "tmp_file.sync_all()".len(),
        "Ok(())",
    );
    assert!(
        check_block_journal_protocol_anchors(&mut_6d, &adapter_src).is_err(),
        "PLANTED BUG 8D SURVIVED: deleted tmp_file.sync_all() before rename!"
    );

    // Gate 6D2: Remove `self.ensure_ring_space(&mut st, rec_len)?` before `write_aligned_record_at` in `append_block_inner`.
    let mut mut_6d2 = bj_src.clone();
    let pos_6d2 = mut_6d2.find("fn append_block_inner(").unwrap();
    let target_6d2 = "self.ensure_ring_space(&mut st, rec_len)?;";
    let rel_6d2 = mut_6d2[pos_6d2..].find(target_6d2).unwrap();
    mut_6d2.replace_range(pos_6d2 + rel_6d2..pos_6d2 + rel_6d2 + target_6d2.len(), "// space guard removed");
    assert!(
        check_block_journal_protocol_anchors(&mut_6d2, &adapter_src).is_err(),
        "PLANTED BUG 6D2 SURVIVED: deleted ensure_ring_space guard before record write!"
    );

    // Gate 8E: Delete post-`sync_data()` tainting inside `append_block_inner`.
    let mut mut_6e = bj_src.clone();
    let pos_6e = mut_6e.find("fn append_block_inner(").unwrap();
    let sync_rel = mut_6e[pos_6e..].find("st.file.sync_data()").unwrap();
    let taint_rel = mut_6e[pos_6e + sync_rel..]
        .find("self.tainted.store(true, Ordering::Release)")
        .unwrap();
    let start_6e = pos_6e + sync_rel + taint_rel;
    mut_6e.replace_range(
        start_6e..start_6e + "self.tainted.store(true, Ordering::Release)".len(),
        "// taint removed",
    );
    assert!(
        check_block_journal_protocol_anchors(&mut_6e, &adapter_src).is_err(),
        "PLANTED BUG 8E SURVIVED: deleted fail-closed taint on sync_data() failure!"
    );

    // Gate 8F: Remove `l2_op_lock.lock()` before `self.db.shutdown()?` in `EthrexStateStore::shutdown`.
    let mut mut_6f = adapter_src.clone();
    let pos_6f = mut_6f.find("pub fn shutdown(").unwrap();
    let rel_6f = mut_6f[pos_6f..].find("self.l2_op_lock.lock()").unwrap();
    mut_6f.replace_range(
        pos_6f + rel_6f..pos_6f + rel_6f + "self.l2_op_lock.lock()".len(),
        "Ok::<_, ()>(())",
    );
    assert!(
        check_block_journal_protocol_anchors(&bj_src, &mut_6f).is_err(),
        "PLANTED BUG 8F SURVIVED: deleted l2_op_lock fence before db.shutdown()!"
    );

    // Gate 8G: Weaken `PreconfirmedBlocksNeverLost` in `BlockJournalCrashAndReorg.tla` to `TRUE`.
    let mut mut_6g = bj_tla.clone();
    let inv_pos = mut_6g.find("PreconfirmedBlocksNeverLost ==").unwrap();
    let next_inv = mut_6g[inv_pos..].find("DurableJournalOverlapExact ==").unwrap();
    mut_6g.replace_range(
        inv_pos..inv_pos + next_inv,
        "PreconfirmedBlocksNeverLost == TRUE\n\n",
    );
    assert!(
        check_tla_nontrivial_def(&mut_6g, "PreconfirmedBlocksNeverLost").is_err(),
        "PLANTED BUG 8G SURVIVED: vacuous PreconfirmedBlocksNeverLost == TRUE!"
    );

    // Gate 8H: Drop `DurableJournalOverlapExact` from `BlockJournalCrashAndReorg.cfg`.
    let mut_6h = bj_cfg.replace("INVARIANT DurableJournalOverlapExact\n", "");
    assert!(
        check_tla_spec_parity(
            "BlockJournalCrashAndReorg",
            &bj_tla,
            &mut_6h,
            &expected_invs,
            &[],
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 8H SURVIVED: dropped DurableJournalOverlapExact from .cfg!"
    );

    // Gate 8I: Drop `AbortRollbackL2SyncFault` from `Next` in `BlockJournalCrashAndReorg.tla`.
    let mut_6i = bj_tla.replace("    \\/ AbortRollbackL2SyncFault\n", "");
    assert!(
        check_tla_spec_parity(
            "BlockJournalCrashAndReorg",
            &mut_6i,
            &bj_cfg,
            &expected_invs,
            &[],
            &expected_actions,
        )
        .is_err(),
        "PLANTED BUG 8I SURVIVED: dropped AbortRollbackL2SyncFault from TLA+ Next!"
    );

    // Gates 8J–8L: Live runtime mutation kills on real `EthrexStateStore` + `BlockJournal`.
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("planted_bj.dat");
    let jpath = default_journal_path(&db_path);
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"planted-bj-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::recommended_l2(4 * 1024 * 1024)
        .checkpoint_lag(16)
        .auto_checkpoint(false);

    let make_updates = |nonce: u64| -> Vec<EthrexAccountUpdate> {
        let mut addr = [0u8; 20];
        addr[19] = 0x77;
        let mut u = EthrexAccountUpdate::new(addr);
        u.info = Some(AccountState {
            nonce,
            balance: U256::from_u64(nonce * 10 + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        });
        vec![u]
    };

    let (identity, b1, b2) = {
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let id = JournalIdentity {
            db_uuid: db.db_uuid(),
            genesis_hash: db.genesis_hash(),
        };
        let store = EthrexStateStore::new(db);
        store.attach_block_journal(&jpath).unwrap();

        let r1 = store
            .commit_l2_account_updates(
                genesis,
                1,
                keccak256(b"pbj-b1"),
                &make_updates(1),
                b"blk-1",
            )
            .unwrap();
        let r2 = store
            .commit_l2_account_updates(
                r1.visible.block,
                2,
                keccak256(b"pbj-b2"),
                &make_updates(2),
                b"blk-2",
            )
            .unwrap();

        // Gate 8L (part 1): L1 rollback while writable journal is attached MUST be killed!
        assert!(
            matches!(
                store.rollback(1).unwrap_err(),
                DbError::BlockJournal(JournalError::RollbackBypassesJournal)
            ),
            "PLANTED BUG 8L SURVIVED: L1 rollback bypassed attached BlockJournal!"
        );

        // Save crash copy at durable=0 with journal [b1, b2].
        std::fs::copy(&db_path, dir.path().join("crash.dat")).unwrap();
        std::fs::copy(&jpath, dir.path().join("crash.dat.journal")).unwrap();
        store.shutdown().unwrap();
        (id, r1.visible.block, r2.visible.block)
    };

    // Gate 8J: Single-bit mid-file bit-rot in record #1 (with synced record #2 behind it) MUST fail closed!
    let rot_j = dir.path().join("rot.journal");
    std::fs::copy(dir.path().join("crash.dat.journal"), &rot_j).unwrap();
    let orig_len = std::fs::metadata(&rot_j).unwrap().len();
    {
        let mut raw = std::fs::read(&rot_j).unwrap();
        raw[JOURNAL_HEADER_LEN + 128 + 1] ^= 0x01;
        std::fs::write(&rot_j, &raw).unwrap();
    }
    let err_6j = BlockJournal::open_existing(&rot_j, identity)
        .err()
        .expect("PLANTED BUG 8J SURVIVED: mid-file bit-rot opened without failing closed!");
    assert!(matches!(
        err_6j,
        DbError::BlockJournal(JournalError::CorruptRecord { .. })
    ));
    assert_eq!(std::fs::metadata(&rot_j).unwrap().len(), orig_len);

    // Gate 8K: Divergent replay `state_root` MUST be killed on the very next `commit_l2_*`!
    {
        let crash_db = dir.path().join("crash.dat");
        let crash_j = dir.path().join("crash.dat.journal");
        let s = Arc::new(PosixFileStore::open(&crash_db).unwrap());
        let db = Arc::new(Database::open(s, cfg).unwrap());
        let store = EthrexStateStore::new(db);
        store.attach_existing_block_journal(&crash_j).unwrap();
        // Replay b1 correctly, then replay b2 with WRONG state (nonce 999 instead of 2)!
        let rep1 = store
            .apply_account_updates_v2(genesis, 1, b1.hash, &make_updates(1))
            .unwrap();
        assert_eq!(rep1.visible.block, b1);
        let rep2_bad = store
            .apply_account_updates_v2(b1, 2, b2.hash, &make_updates(999))
            .unwrap();
        assert_ne!(rep2_bad.visible.block.state_root, b2.state_root);

        let err_6k = store
            .commit_l2_account_updates(
                rep2_bad.visible.block,
                3,
                keccak256(b"pbj-b3"),
                &make_updates(3),
                b"blk-3",
            )
            .expect_err("PLANTED BUG 8K SURVIVED: commit succeeded on diverged replay state_root!");
        assert!(matches!(
            err_6k,
            DbError::BlockJournal(JournalError::ForkMismatch { block_number: 2, .. })
        ));
        assert_eq!(store.database().head_block(), rep2_bad.visible.block);
        store.shutdown().unwrap();
    }

    // Gate 8L (part 2): Journal whose base exceeds durable head MUST fail closed with `BaseAheadOfDurable`!
    {
        let ahead_j = dir.path().join("ahead.journal");
        drop(BlockJournal::open_or_create_at_base(&ahead_j, identity, b2).unwrap());
        let crash_db = dir.path().join("crash.dat");
        let s = Arc::new(PosixFileStore::open(&crash_db).unwrap());
        let db = Arc::new(Database::open(s, cfg).unwrap());
        let store = EthrexStateStore::new(db);
        let err_6l = store
            .attach_existing_block_journal(&ahead_j)
            .expect_err("PLANTED BUG 8L SURVIVED: attached journal with base ahead of durable!");
        assert!(matches!(
            err_6l,
            DbError::BlockJournal(JournalError::BaseAheadOfDurable {
                base: 2,
                durable: 0
            })
        ));
        store.shutdown().unwrap();
    }
}

/// `src` with the `nth` occurrence of `old` inside the function starting at `marker` replaced.
fn mutate_in_fn(src: &str, marker: &str, old: &str, nth: usize, new: &str) -> String {
    let start = src.find(marker).unwrap_or_else(|| panic!("no `{marker}`"));
    let len = fn_source(src, marker).len();
    let (at, _) = src[start..start + len]
        .match_indices(old)
        .nth(nth)
        .unwrap_or_else(|| panic!("occurrence {nth} of `{old}` not found in `{marker}`"));
    let at = start + at;
    format!("{}{new}{}", &src[..at], &src[at + old.len()..])
}

/// Source text of the function starting at `marker`, up to its closing brace.
fn fn_source<'a>(src: &'a str, marker: &str) -> &'a str {
    let start = src.find(marker).unwrap_or_else(|| panic!("no `{marker}`"));
    let mut depth = 0usize;
    for (i, c) in src[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &src[start..=start + i];
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced braces after `{marker}`");
}

/// Compile `program` on its own and run it. `Ok` holds whether its assertions passed.
fn run_program(program: &str) -> Result<bool, String> {
    let dir = tempdir().unwrap();
    let source = dir.path().join("main.rs");
    let binary = dir.path().join("main");
    std::fs::write(&source, program).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let build = std::process::Command::new(rustc)
        .args(["--edition", "2024", "-O", "-A", "warnings", "-o"])
        .arg(&binary)
        .arg(&source)
        .output()
        .map_err(|e| format!("cannot run rustc: {e}"))?;
    if !build.status.success() {
        return Err(String::from_utf8_lossy(&build.stderr).into_owned());
    }
    let run = std::process::Command::new(&binary)
        .arg(dir.path())
        .output()
        .unwrap();
    Ok(run.status.success())
}

#[test]
fn planted_bug_6_code_slab_and_proof_source_mutations() {
    let root = repo_root();
    let read = |path: &str| std::fs::read_to_string(root.join(path)).unwrap();
    let code_src = read("src/code_slab.rs");
    let db_src = read("src/db.rs");
    let proofs_src = read("src/db/proofs.rs");
    let merkle_src = read("src/merkle_v2.rs");
    let taint_src = read("src/code_slab/taint.rs");
    check_code_slab_durability(&code_src, &taint_src).unwrap();
    check_proof_anchor_guards(&db_src, &proofs_src, &merkle_src).unwrap();
    let cache_src = read("src/db/upper_cache.rs");
    check_upper_proof_cache(&db_src, &cache_src).unwrap();
    check_proof_row_order(&db_src, &merkle_src).unwrap();

    let sync = "pub fn sync_and_save_index(";
    let load = "pub fn bulk_load<";
    let trim = "fn trim_to_write_offset(";
    let open = "pub fn open_or_create(";
    let ok = "Ok::<(), std::io::Error>(())";
    let clear = "ws.dirty_since_index_save = false;";
    let save =
        "let saved = save_index_file_sharded(&self.index_path, ws.write_offset, &shard_refs)?;";
    let cleared_first = format!("{clear}\n        {save}");
    let sync_step =
        "self.run_step(&mut ws, WriteState::sync_data)\n            .map_err(os_error)?;";
    let clean_sync_step =
        "self.run_step(&mut ws, WriteState::sync_data)\n                    .map_err(os_error)?;";
    let guards = "let mut guards = self.index_write_guards(touched_mask);";
    let one_by_one =
        "for (shard, new) in self.index.iter().zip(staged) { shard.write().unwrap().extend(new); }";
    // (gate, function, text, occurrence, replacement)
    let slab_mutations: &[(&str, &str, &str, usize, &str)] = &[
        // 6A: each data sync in `sync_and_save_index`, the clean path's and the dirty path's.
        ("6A clean-path sync", sync, clean_sync_step, 0, ""),
        ("6A dirty-path sync", sync, sync_step, 0, ""),
        (
            "6A sync does nothing",
            "fn sync_data(",
            "self.file.sync_all()",
            0,
            ok,
        ),
        // 6B: the writer counts as clean before its index is saved, or is never marked dirty.
        ("6B cleared before the save", sync, save, 0, &cleared_first),
        (
            "6B not marked dirty",
            sync,
            "ws.dirty_since_index_save = true;",
            0,
            "",
        ),
        (
            "6B append not marked dirty",
            "fn append(&mut self",
            "self.dirty_since_index_save = true;",
            0,
            "",
        ),
        (
            "6B clean path trusts any index",
            sync,
            "&& self.index_is_current(&ws)?",
            0,
            "&& self.index_path.exists()",
        ),
        // 6C: a failed sync or rollback no longer stops later writes.
        (
            "6C sync failure",
            "fn sync_data(",
            "self.data_tainted = true;",
            0,
            "",
        ),
        (
            "6C step failure not passed on",
            "fn run_step<",
            "self.mark_tainted(ws);",
            0,
            "",
        ),
        (
            "6C lock-free flag not set",
            "fn mark_tainted(",
            "self.data_tainted.swap(true, Ordering::Release)",
            0,
            "ws.data_tainted",
        ),
        (
            "6C duplicate put of a tainted slab",
            "pub fn put(",
            "self.refuse_if_tainted()?;",
            0,
            "",
        ),
        (
            "6C scrub of a short file",
            "pub fn scrub_all(",
            "self.mark_tainted(&mut ws);",
            0,
            "",
        ),
        (
            "6C sync ignores the taint",
            sync,
            "ws.ensure_untainted()?;",
            0,
            "",
        ),
        (
            "6C put ignores the taint",
            "pub fn put(",
            "ws.ensure_untainted()?;",
            0,
            "",
        ),
        (
            "6C put_batch ignores the taint",
            "pub fn put_batch(",
            "ws.ensure_untainted()?;",
            0,
            "",
        ),
        (
            "6C bulk_load ignores the taint",
            load,
            "ws.ensure_untainted()?;",
            0,
            "",
        ),
        (
            "6C rollback outside a step",
            "fn drop(&mut self) {\n        if self.armed",
            "self.slab.run_step(self.ws, WriteState::roll_back_append)",
            0,
            "self.ws.roll_back_append()",
        ),
        ("6C short file", trim, "self.data_tainted = true;", 0, ""),
        ("6C failed cut", trim, "self.data_tainted = true;", 1, ""),
        (
            "6C failed rollback",
            "fn roll_back_append(",
            "self.data_tainted = true;",
            0,
            "",
        ),
        // 6D: bytes or records become visible before they are durable.
        ("6D unsynced cut", trim, "self.file.sync_all()", 0, ok),
        (
            "6D unsynced bulk load",
            load,
            "self.run_step(rollback.ws, WriteState::sync_data)",
            0,
            ok,
        ),
        (
            "6D rollback disarmed early",
            load,
            "bw.flush()",
            0,
            "rollback.armed = false; bw.flush()",
        ),
        (
            "6D append without a trim",
            "fn append(&mut self",
            "self.trim_to_write_offset()?;",
            0,
            "",
        ),
        // 6H: a load becomes visible one shard at a time.
        ("6H shard by shard", load, guards, 0, one_by_one),
        (
            "6H one shard locked",
            "fn index_write_guards(",
            "touched & (1u16 << s) != 0",
            0,
            "touched.trailing_zeros() as usize == s",
        ),
        // 6I: the clean path keeps a `.cidx` it did not write.
        (
            "6I identity not compared",
            "fn validate_cidx_binding(",
            "&& CidxIdentity::new(u32::from_le_bytes(trailer), &meta) == *expected",
            0,
            "",
        ),
        (
            "6I inode not recorded",
            "fn new(crc32c: u32",
            "(meta.dev(), meta.ino())",
            0,
            "(0, 0)",
        ),
        (
            "6I old identity kept",
            sync,
            "ws.expected_cidx = Some(saved);",
            0,
            "",
        ),
        (
            "6I old identity kept by bulk_load",
            load,
            "ws.expected_cidx = Some(saved);",
            0,
            "",
        ),
        // 6J: a failure is forgotten once its slab is closed, or an open does not look for it.
        (
            "6J not recorded",
            "fn mark_tainted(",
            "taint::mark(&self.data_path);",
            0,
            "",
        ),
        (
            "6J open ignores the record",
            open,
            "taint::ensure_unmarked(&data_path)?;",
            0,
            "",
        ),
        (
            "6J read-only open ignores the record",
            "pub fn open_read_only(",
            "taint::ensure_unmarked(&data_path)?;",
            0,
            "",
        ),
        (
            "6J recovery sync failure not recorded",
            open,
            "sync_opened_data(&file, &data_path)?;",
            1,
            "file.sync_all().map_err(os_error)?;",
        ),
        (
            "6J acknowledged under an open slab",
            "pub fn acknowledge_writeback_recovery(",
            "lock_exclusive(file).map_err(DbError::Io)?;",
            0,
            "",
        ),
        (
            "6J open depends on fadvise",
            "fn scan_and_recover_data_file_sharded(",
            "let _ = rustix::fs::fadvise(&*file, 0, None, rustix::fs::Advice::DontNeed);",
            0,
            "rustix::fs::fadvise(&*file, 0, None, rustix::fs::Advice::DontNeed).unwrap();",
        ),
        // 6L: a crash tail past the watermark blocks recovery, corruption without one is cut off,
        // a second name of the file misses the watermark, or a scrub reads another file.
        (
            "6L tail past the watermark searched",
            "fn scan_and_recover_data_file_sharded(",
            "&& !past_watermark",
            0,
            "",
        ),
        (
            "6L tail without a watermark not searched",
            "fn scan_and_recover_data_file_sharded(",
            "min_committed_end.is_some_and(",
            0,
            "min_committed_end.is_none_or(",
        ),
        (
            "6L intact record after the corrupt one ignored",
            "fn scan_and_recover_data_file_sharded(",
            "ResyncOutcome::NoSubsequentRecord => {}\n            ResyncOutcome::FoundIntactRecord => {",
            0,
            "ResyncOutcome::NoSubsequentRecord | ResyncOutcome::FoundIntactRecord => {}\n            _ if false => {",
        ),
        (
            "6L index next to the link",
            open,
            "Self::index_path_for(&data_path)",
            0,
            "Self::index_path_for(path)",
        ),
        (
            "6L read-only index next to the link",
            "pub fn open_read_only(",
            "Self::index_path_for(&data_path)",
            0,
            "Self::index_path_for(path)",
        ),
        (
            "6L directory of the link synced",
            open,
            "sync_parent_dir(&data_path)",
            0,
            "sync_parent_dir(path)",
        ),
        (
            "6L length of the file at the path",
            "pub fn scrub_all(",
            "self\n            .read_file\n            .metadata()",
            0,
            "std::fs::metadata(&self.path)",
        ),
        (
            "6L scrub of the file at the path",
            "pub fn scrub_all(",
            "file: &self.read_file,",
            0,
            "file: Box::leak(Box::new(File::open(&self.path).unwrap())),",
        ),
    ];
    for &(gate, function, old, nth, new) in slab_mutations {
        // 6D disarms twice, which only the count of anchors in order can miss, so drop the original.
        let mut mutated = mutate_in_fn(&code_src, function, old, nth, new);
        if gate == "6D rollback disarmed early" {
            mutated = mutate_in_fn(&mutated, load, "rollback.armed = false;", 1, "");
        }
        assert!(
            check_code_slab_durability(&mutated, &taint_src).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }
    for (gate, function, old, new) in [
        (
            "6J marker ignored",
            "fn ensure_unmarked(",
            "Ok(_) => Err(DbError::WriterTainted)",
            "Ok(_) => Ok(())",
        ),
        (
            "6J memory ignored",
            "fn ensure_unmarked(",
            "return Err(DbError::WriterTainted);",
            "",
        ),
        (
            "6J marker that cannot be checked",
            "fn ensure_unmarked(",
            "Err(e) => Err(os_error(e))",
            "Err(_) => Ok(())",
        ),
        (
            "6J marker not synced",
            "fn mark(",
            "sync_parent_dir(&marker)",
            "Ok::<(), std::io::Error>(())",
        ),
        (
            "6J lost marker not reported",
            "fn mark(",
            "report_marker_error(&marker, &e);",
            "",
        ),
        (
            "6J lost marker not counted",
            "fn report_marker_error(",
            "TAINT_MARKER_WRITE_ERRORS.fetch_add(1, Ordering::Relaxed);",
            "",
        ),
    ] {
        let mutated = mutate_in_fn(&taint_src, function, old, 0, new);
        assert!(
            check_code_slab_durability(&code_src, &mutated).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }
    let saved_twice = mutate_in_fn(&code_src, sync, save, 0, &cleared_first);
    let cleared_once = mutate_in_fn(&saved_twice, sync, clear, 1, "");
    assert!(
        check_code_slab_durability(&cleared_once, &taint_src).is_err(),
        "PLANTED BUG 6B (dirty flag cleared only before the save) SURVIVED!"
    );

    // 6M: a checkpoint through the store runs before the slab is flushed or after that failed, or
    // a shutdown hides the failure or leaves the database running.
    let adapter_src = read("src/ethrex_adapter.rs");
    check_code_slab_store_flush(&adapter_src).unwrap();
    let (checkpoint, shutdown) = ("pub fn checkpoint_through(", "pub fn shutdown(");
    for (gate, function, old, new) in [
        (
            "6M checkpoint without a flush",
            checkpoint,
            "self.flush_code_slab()?;",
            "",
        ),
        (
            "6M checkpoint after a failed flush",
            checkpoint,
            "self.flush_code_slab()?;",
            "let _ = self.flush_code_slab();",
        ),
        (
            "6M checkpoint before the flush",
            checkpoint,
            "self.flush_code_slab()?;\n        self.db.checkpoint_through(block_hash)",
            "let durable = self.db.checkpoint_through(block_hash)?;\n        self.flush_code_slab()?;\n        Ok(durable)",
        ),
        (
            "6M failed flush hidden by shutdown",
            shutdown,
            "db_res.and(code_res)",
            "db_res",
        ),
        (
            "6M database left running",
            shutdown,
            "self.flush_code_slab();",
            "self.flush_code_slab()?;",
        ),
    ] {
        let mutated = mutate_in_fn(&adapter_src, function, old, 0, new);
        assert!(
            check_code_slab_store_flush(&mutated).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }

    // 6E: a proof over a format without anchors, over anchors of another state, or over an
    // anchor that was never validated.
    let upper = "fn upper_state_trie_v2(";
    for (gate, function, old, new) in [
        (
            "6E format",
            upper,
            "self.format_major < FORMAT_MAJOR_V2",
            "false",
        ),
        (
            "6E state root",
            upper,
            "upper.root_hash() != self.state_root()",
            "false",
        ),
        (
            "6E get_proof_v2",
            "pub fn get_proof_v2(",
            "self.upper_state_trie_v2()?",
            "Arc::new(UpperStateTrie::new(self.state_level3_anchors_v2()?)?)",
        ),
        (
            "6E state anchor",
            "fn decode_state_anchor(",
            "anchor.validate_for_anchor(&key.path)?;",
            "",
        ),
        (
            "6E storage anchor",
            "fn decode_storage_anchor(",
            "anchor.validate_for_anchor(&key.path.slice(64, key.path.len()))?;",
            "",
        ),
        (
            "6E raw decode",
            "fn lookup_state_anchor_v2_routed(",
            "decode_state_anchor(&key, bytes)",
            "SubtreeSummary::decode(bytes).map_err(DbError::from)",
        ),
    ] {
        let mutated = mutate_in_fn(&db_src, function, old, 0, new);
        assert!(
            check_proof_anchor_guards(&mutated, &proofs_src, &merkle_src).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }
    let unchecked = proofs_src.replacen(
        "snapshot.upper_state_trie_v2()?",
        "Arc::new(UpperStateTrie::new(snapshot.state_level3_anchors_v2()?)?)",
        1,
    );
    assert!(
        check_proof_anchor_guards(&db_src, &unchecked, &merkle_src).is_err(),
        "PLANTED BUG 6E (PreparedProofsV2::new) SURVIVED!"
    );

    // 6K: a proof is returned without checking it, or after a check that lets something through.
    let prove = "fn prove_v2(";
    let checked = "fn checked_storage_proof(";
    let stored = "acct_row.map(|r| r.account.encode_rlp_stack(&mut rlp))";
    for (gate, function, old, new) in [
        (
            "6K account row not compared",
            prove,
            stored,
            "account_proof.value()",
        ),
        (
            "6K account checked against another root",
            prove,
            "self.state_root(),",
            "upper.root_hash(),",
        ),
        (
            "6K slot value not compared",
            checked,
            "(!value.is_zero()).then(|| rlp_encode_u256_stack(&value, &mut rlp))",
            "proof.value()",
        ),
        (
            "6K storage proof built unchecked",
            "fn storage_proofs_v2(",
            "checked_storage_proof(account, &row, slot, slot_value(&live_slots, &sp), proof)",
            "Ok(StorageProofV2 { slot, value: slot_value(&live_slots, &sp), proof })",
        ),
    ] {
        let mutated = mutate_in_fn(&db_src, function, old, 0, new);
        assert!(
            check_proof_anchor_guards(&mutated, &proofs_src, &merkle_src).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }
    for (gate, function, old, new) in [
        (
            "6K value ignored",
            "pub(crate) fn check(",
            "walk.value != expected",
            "false",
        ),
        (
            "6K trailing nodes ignored",
            "pub(crate) fn check(",
            "walk.nodes_used != nodes.len()",
            "false",
        ),
        (
            "6K hash links ignored",
            "fn walk_mpt_proof<",
            "actual != expected_hash",
            "false",
        ),
        (
            "6K hash of other bytes",
            "impl EncodedNode {",
            "MptChildRef::from_node_rlp(&rlp)",
            "MptChildRef::Empty",
        ),
        (
            "6K batch skips a node that has a hash",
            "fn batch(",
            ".filter(|rlp| rlp.len() >= 32)",
            ".filter(|rlp| rlp.len() > 32)",
        ),
        (
            "6K batch hands out hashes of other nodes",
            "fn batch(",
            "(rlp.len() >= 32).then(|| hashes.next()).flatten()",
            "hashes.next()",
        ),
        (
            "6K unchecked nodes let out",
            "impl UncheckedProof {",
            "fn into_rlps(",
            "pub(crate) fn into_rlps(",
        ),
    ] {
        let mutated = mutate_in_fn(&merkle_src, function, old, 0, new);
        assert!(
            check_proof_anchor_guards(&db_src, &proofs_src, &mutated).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }

    // 6N: a cached upper state trie is served for another state, shared between private branches,
    // kept without bound, or left behind after its keys died.
    for (gate, in_cache, function, old, new) in [
        (
            "6N private branches share a key",
            true,
            "fn upper_trie_key(",
            "self.overlay_end > 0 && incarnation == 0",
            "false",
        ),
        (
            "6N incarnation ignored",
            true,
            "fn upper_trie_key(",
            "            incarnation,",
            "            incarnation: 1,",
        ),
        (
            "6N overlay count ignored",
            true,
            "fn upper_trie_key(",
            "overlay_end: self.overlay_end",
            "overlay_end: 0",
        ),
        (
            "6N any tip served",
            true,
            "fn get(",
            "&& tip.key == *key",
            "",
        ),
        (
            "6N recent looked up by root",
            true,
            "fn get_recent(",
            "entry.key == *key",
            "entry.key.state_root == key.state_root",
        ),
        (
            "6N unbounded",
            true,
            "fn insert(",
            "recent.len() > Self::RECENT",
            "false",
        ),
        (
            "6N levels of another root",
            false,
            upper,
            "&& tip.upper.root == self.state_root()",
            "",
        ),
        (
            "6N levels off the tip",
            false,
            upper,
            "&& at_tip\n",
            "\n",
        ),
        (
            "6N kept after rollback",
            false,
            "pub fn rollback(",
            "self.inner.upper_proofs.clear_tip();",
            "",
        ),
        (
            "6N kept after rollback_to_block",
            false,
            "pub fn rollback_to_block(",
            "self.inner.upper_proofs.clear_tip();",
            "",
        ),
        (
            "6N kept after rollback_if_head",
            false,
            "pub fn rollback_if_head(",
            "self.inner.upper_proofs.clear_tip();",
            "",
        ),
        (
            "6N kept after a commit without anchors",
            false,
            "fn commit_block_inner(",
            "self.inner.upper_proofs.clear_tip();",
            "",
        ),
        (
            "6N kept after a checkpoint",
            false,
            "fn run_durable_checkpoint_locked(",
            "self.upper_proofs.clear();",
            "",
        ),
        (
            "6N kept after a durable run",
            false,
            "fn run_delta_run_checkpoint_locked(",
            "self.upper_proofs.clear();",
            "",
        ),
    ] {
        let source = if in_cache { &cache_src } else { &db_src };
        let mutated = mutate_in_fn(source, function, old, 0, new);
        let (db, cache) = if in_cache {
            (&db_src, &mutated)
        } else {
            (&mutated, &cache_src)
        };
        assert!(
            check_upper_proof_cache(db, cache).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }

    // 6O: rows reach the proof builder without a check of their order, or after one that misses a
    // repeated key or the step from one page to the next.
    let new_leaves = "impl<'a, V: AsRef<[u8]>> ProofLeaves<'a, V> {";
    let storage_scan = "fn scan_durable_storage_prefix(";
    let state_scan = "fn scan_state_bucket_sorted_v2(";
    let out_of_order = "decode_err = Some(ROWS_OUT_OF_ORDER.into());";
    for (gate, in_merkle, function, old, new) in [
        (
            "6O leaves in any order",
            true,
            new_leaves,
            "!strictly_ascending(entries)",
            "false",
        ),
        (
            "6O leaves hashed before the check",
            true,
            new_leaves,
            "if !strictly_ascending(entries) {",
            "let _ = precompute_flat_leaf_refs_simd(entries);\n        if !strictly_ascending(entries) {",
        ),
        (
            "6O repeated leaves",
            true,
            "fn strictly_ascending<",
            "pair[0].0 < pair[1].0",
            "pair[0].0 <= pair[1].0",
        ),
        (
            "6O storage rows in any order",
            false,
            storage_scan,
            "!comes_after(&mut last_key, key)",
            "false",
        ),
        (
            "6O storage rows out of order skipped",
            false,
            storage_scan,
            out_of_order,
            "",
        ),
        (
            "6O accounts in any order",
            false,
            state_scan,
            "!comes_after(&mut last_key, key)",
            "false",
        ),
        (
            "6O accounts out of order skipped",
            false,
            state_scan,
            out_of_order,
            "",
        ),
        (
            "6O repeated rows",
            false,
            "fn comes_after<",
            "*last < key",
            "*last <= key",
        ),
    ] {
        let source = if in_merkle { &merkle_src } else { &db_src };
        let mutated = mutate_in_fn(source, function, old, 0, new);
        let (db, merkle) = if in_merkle {
            (&db_src, &mutated)
        } else {
            (&mutated, &merkle_src)
        };
        assert!(
            check_proof_row_order(db, merkle).is_err(),
            "PLANTED BUG {gate} SURVIVED!"
        );
    }

    // 6F, 6G, the second half of 6I and that of 6O compile the production function on its own, as it
    // is and with a bug planted, and run it against every input in a small domain.
    let survives = |gate: &str, program: String| {
        run_program(&program).unwrap_or_else(|e| panic!("{gate} does not compile: {e}"))
    };
    let index_fn = fn_source(&merkle_src, "fn upper_branch_index(");
    let index_program = |function: &str| {
        format!(
            r#"{function}
fn main() {{
    let mut used = [false; 273];
    for depth in 0..3usize {{
        for idx in 0..16usize.pow(depth as u32) {{
            let slot = upper_branch_index(depth, idx);
            assert!(!std::mem::replace(&mut used[slot], true), "slot {{slot}} is shared");
        }}
    }}
    assert!(used.iter().all(|&u| u));
}}"#
        )
    };
    assert!(survives("6F baseline", index_program(index_fn)));
    for (old, new) in [
        ("1 + idx", "idx"),
        ("17 + idx", "16 + idx"),
        ("17 + idx", "18 + idx"),
        ("17 + idx", "17 + idx / 2"),
        ("0 => 0", "0 => 1"),
    ] {
        assert!(index_fn.contains(old));
        let program = index_program(&index_fn.replacen(old, new, 1));
        assert!(
            !survives("6F", program),
            "PLANTED BUG 6F (`{old}` -> `{new}`) SURVIVED!"
        );
    }

    // Four keys out of three cover every way to ascend, repeat and go back.
    let order_program = |leaves: &str, scan: &str| {
        format!(
            r#"{leaves}
{scan}
fn main() {{
    for len in 0..=4u32 {{
        for code in 0..3u32.pow(len) {{
            let keys: Vec<u32> = (0..len).map(|i| code / 3u32.pow(i) % 3).collect();
            let expected = (1..keys.len()).all(|i| keys[..i].iter().all(|k| *k < keys[i]));
            let rows: Vec<(u32, ())> = keys.iter().map(|&k| (k, ())).collect();
            assert_eq!(strictly_ascending(&rows), expected, "{{keys:?}}");
            let mut last = None;
            let refused = keys.iter().any(|&k| !comes_after(&mut last, k));
            assert_eq!(refused, !expected, "{{keys:?}}");
        }}
    }}
}}"#
        )
    };
    let leaves_fn = fn_source(&merkle_src, "fn strictly_ascending<");
    let scan_fn = fn_source(&db_src, "fn comes_after<");
    assert!(survives("6O baseline", order_program(leaves_fn, scan_fn)));
    for (function, old, new) in [
        (leaves_fn, "pair[0].0 < pair[1].0", "pair[0].0 <= pair[1].0"),
        (leaves_fn, "pair[0].0 < pair[1].0", "pair[0].0 != pair[1].0"),
        (leaves_fn, ".all(", ".any("),
        (leaves_fn, "windows(2)", "chunks_exact(2)"),
        (scan_fn, "*last < key", "*last <= key"),
        (scan_fn, "*last < key", "*last != key"),
        (scan_fn, "*last = Some(key);", "last.get_or_insert(key);"),
        (scan_fn, "is_none_or", "is_some_and"),
    ] {
        assert!(function.contains(old), "`{old}` not found");
        let mutated = function.replacen(old, new, 1);
        let program = if function == leaves_fn {
            order_program(&mutated, scan_fn)
        } else {
            order_program(leaves_fn, &mutated)
        };
        assert!(
            !survives("6O", program),
            "PLANTED BUG 6O (`{old}` -> `{new}`) SURVIVED!"
        );
    }

    let dedup_fns = format!(
        "{}\n{}",
        fn_source(&db_src, "fn distinct_positions<"),
        fn_source(&db_src, "fn dedup_slots(")
    );
    let limit = db_src
        .lines()
        .find(|line| line.starts_with("const DEDUP_BY_SCAN_MAX: usize"))
        .expect("DEDUP_BY_SCAN_MAX");
    let dedup_program = |function: &str| {
        format!(
            r#"use std::borrow::Cow;
use std::collections::{{HashMap, HashSet}};
use std::hash::{{BuildHasher, DefaultHasher}};
type SlotHash = u8;
#[derive(Clone, Copy)]
struct FastBuildHasher;
impl BuildHasher for FastBuildHasher {{
    type Hasher = DefaultHasher;
    fn build_hasher(&self) -> DefaultHasher {{ DefaultHasher::new() }}
}}
{limit}
{function}
fn check(slots: &[u8]) {{
    let mut first_seen: Vec<u8> = Vec::new();
    for s in slots {{
        if !first_seen.contains(s) {{ first_seen.push(*s); }}
    }}
    let (unique, positions) = dedup_slots(slots);
    assert_eq!(&*unique, &first_seen[..]);
    match positions {{
        None => assert_eq!(first_seen.len(), slots.len()),
        Some(positions) => {{
            assert!(first_seen.len() < slots.len());
            assert_eq!(positions.len(), slots.len());
            for (p, s) in positions.iter().zip(slots) {{ assert_eq!(unique[*p], *s); }}
        }}
    }}
}}
fn main() {{
    // Every list of up to six slots over four values.
    for len in 0..=6u32 {{
        for code in 0..4usize.pow(len) {{
            let slots: Vec<u8> = (0..len).map(|i| (code >> (2 * i) & 3) as u8).collect();
            check(&slots);
        }}
    }}
    // Lists on both sides of the pairwise-comparison limit, with repeats at every distance.
    for len in 14..=40usize {{
        for values in 1..=len {{
            for step in 1..5 {{
                check(&(0..len).map(|i| (i * step % values) as u8).collect::<Vec<u8>>());
            }}
        }}
        // One repeat, with new slots after it.
        for repeat in 1..len {{
            let slot = |i| if i == repeat {{ i / 2 }} else {{ i }};
            check(&(0..len).map(|i| slot(i) as u8).collect::<Vec<u8>>());
        }}
    }}
}}"#
        )
    };
    assert!(survives("6G baseline", dedup_program(&dedup_fns)));
    for (old, nth, new) in [
        // Pairwise path.
        (
            "Some(earlier) => positions[earlier]",
            0,
            "Some(earlier) => earlier",
        ),
        (
            "slots[..i].iter()",
            0,
            "slots[..i.saturating_sub(1)].iter()",
        ),
        ("distinct - 1", 0, "i"),
        (
            "if distinct == slots.len()",
            0,
            "if distinct + 1 >= slots.len()",
        ),
        (
            "if position == unique.len()",
            0,
            "if position <= unique.len()",
        ),
        // Hash map path.
        ("unique.len() - 1", 0, "unique.len()"),
        (
            "(0..first_repeat).collect()",
            0,
            "(0..first_repeat).rev().collect()",
        ),
        (
            "in &slots[first_repeat..]",
            0,
            "in &slots[first_repeat + 1..]",
        ),
        (
            "*index.entry(slot).or_insert(i) != i",
            0,
            "*index.entry(slot).or_insert(i) == i",
        ),
    ] {
        let (at, _) = dedup_fns
            .match_indices(old)
            .nth(nth)
            .unwrap_or_else(|| panic!("6G: occurrence {nth} of `{old}` not found"));
        let mutated = format!("{}{new}{}", &dedup_fns[..at], &dedup_fns[at + old.len()..]);
        assert!(
            !survives("6G", dedup_program(&mutated)),
            "PLANTED BUG 6G (`{old}` #{nth} -> `{new}`) SURVIVED!"
        );
    }

    // 6I against real files: `.cidx` as saved, and everything that can take its place.
    let consts: String = code_src
        .lines()
        .filter(|line| {
            [
                "DATA_HEADER_LEN",
                "IDX_MAGIC",
                "IDX_VERSION",
                "IDX_HEADER_LEN",
                "IDX_ENTRY_LEN",
            ]
            .iter()
            .any(|name| line.starts_with(&format!("const {name}:")))
        })
        .map(|line| format!("{line}\n"))
        .collect();
    let binding_fns = [
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\nstruct CidxIdentity {",
        "impl CidxIdentity {",
        "fn validate_index_header_bytes(",
        "fn validate_cidx_binding(",
    ]
    .map(|marker| fn_source(&code_src, marker))
    .join("\n");
    let binding_program = |functions: &str| {
        format!(
            r#"use std::fs::File;
use std::io::{{Read, Seek, SeekFrom}};
use std::path::Path;
{consts}
{functions}
/// A well-formed index over `entries` records of 164 data bytes, told apart by `fill`.
fn index(fill: u8, entries: u64) -> Vec<u8> {{
    let mut bytes = vec![0u8; 32];
    bytes[..8].copy_from_slice(IDX_MAGIC);
    bytes[8..12].copy_from_slice(&IDX_VERSION.to_le_bytes());
    bytes[16..24].copy_from_slice(&164u64.to_le_bytes());
    bytes[24..32].copy_from_slice(&entries.to_le_bytes());
    bytes.resize(32 + 44 * entries as usize + 4, fill);
    bytes
}}
fn main() {{
    let dir = Path::new(&std::env::args().nth(1).unwrap()).to_path_buf();
    let path = dir.join("ethrexdb.code.cidx");
    let own = index(1, 3);
    let restore = || {{
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&path);
        std::fs::write(&path, &own).unwrap();
        CidxIdentity::new(0x01010101, &std::fs::metadata(&path).unwrap())
    }};
    let expected = restore();
    let valid = |expected: &CidxIdentity| validate_cidx_binding(&path, 164, 3, expected);
    assert!(valid(&expected), "its own index");
    assert!(!validate_cidx_binding(&path, 165, 3, &expected), "another data length");
    assert!(!validate_cidx_binding(&path, 164, 2, &expected), "another record count");

    // Same length and header, other records: written in place, then renamed into place.
    std::fs::write(&path, index(2, 3)).unwrap();
    assert!(!valid(&expected), "foreign index, same inode");
    let expected = restore();
    std::fs::write(dir.join("foreign"), &own).unwrap();
    std::fs::rename(dir.join("foreign"), &path).unwrap();
    assert!(!valid(&expected), "copy with another inode");

    let expected = restore();
    std::fs::rename(&path, dir.join("moved")).unwrap();
    std::os::unix::fs::symlink(dir.join("moved"), &path).unwrap();
    assert!(!valid(&expected), "symlink to its own index");

    let expected = restore();
    std::fs::write(&path, &own[..own.len() - 1]).unwrap();
    assert!(!valid(&expected), "truncated");
    let expected = restore();
    std::fs::remove_file(&path).unwrap();
    assert!(!valid(&expected), "missing");
    std::fs::create_dir(&path).unwrap();
    assert!(!valid(&expected), "directory");
}}"#
        )
    };
    assert!(survives("6I baseline", binding_program(&binding_fns)));
    for (old, new) in [
        (
            "&& CidxIdentity::new(u32::from_le_bytes(trailer), &meta) == *expected",
            "",
        ),
        ("(meta.dev(), meta.ino())", "(meta.dev(), 0)"),
        ("            crc32c,\n", "            crc32c: crc32c & 0,\n"),
        (".is_ok_and(|m| m.is_file())", ".is_ok()"),
        (
            ".is_some_and(|count| count as u64 == entries)",
            ".is_some()",
        ),
        ("|| data_len != expected_data_len", ""),
    ] {
        assert_eq!(binding_fns.matches(old).count(), 1, "6I: `{old}`");
        let program = binding_program(&binding_fns.replacen(old, new, 1));
        assert!(
            !survives("6I", program),
            "PLANTED BUG 6I (`{old}` -> `{new}`) SURVIVED!"
        );
    }
}

#[test]
fn planted_bug_7_archive_primitives_drift_guard_kills_protocol_mutations() {
    let root = repo_root();
    let db_src = std::fs::read_to_string(root.join("src/db.rs")).unwrap();
    let cs_src = std::fs::read_to_string(root.join("src/code_slab.rs")).unwrap();

    // Unmodified baseline MUST pass.
    check_archive_primitives_protocol_anchors(&db_src, &cs_src).unwrap();

    // 7A: Drop prefix length bound in visit_accounts_prefix
    let mut m_7a = db_src.clone();
    let p = m_7a.find("pub fn visit_accounts_prefix<").unwrap();
    let rel = m_7a[p..].find("prefix.len() > 64").unwrap();
    m_7a.replace_range(p + rel..p + rel + "prefix.len() > 64".len(), "false");
    assert!(
        check_archive_primitives_protocol_anchors(&m_7a, &cs_src).is_err(),
        "PLANTED BUG 7A survived: dropped visit_accounts_prefix length guard"
    );

    // 7B: Drop EMPTY_TRIE_HASH short-circuit in visit_storage_prefix
    let mut m_7b = db_src.clone();
    let p = m_7b.find("pub fn visit_storage_prefix<").unwrap();
    let rel = m_7b[p..]
        .find("row.account.storage_root == EMPTY_TRIE_HASH")
        .unwrap();
    m_7b.replace_range(
        p + rel..p + rel + "row.account.storage_root == EMPTY_TRIE_HASH".len(),
        "false",
    );
    assert!(
        check_archive_primitives_protocol_anchors(&m_7b, &cs_src).is_err(),
        "PLANTED BUG 7B survived: dropped EMPTY_TRIE_HASH guard in visit_storage_prefix"
    );

    // 7C: Drop wiped_owners clear in visit_storage_prefix
    let mut m_7c = db_src.clone();
    let p = m_7c.find("pub fn visit_storage_prefix<").unwrap();
    let rel = m_7c[p..]
        .find("layer.wiped_owners.contains_key(&account)")
        .unwrap();
    m_7c.replace_range(
        p + rel..p + rel + "layer.wiped_owners.contains_key(&account)".len(),
        "false",
    );
    assert!(
        check_archive_primitives_protocol_anchors(&m_7c, &cs_src).is_err(),
        "PLANTED BUG 7C survived: dropped wiped_owners clear in visit_storage_prefix"
    );

    // 7D: Drop Format v6 guard in state_level3_anchors_v6
    let mut m_7d = db_src.clone();
    let p = m_7d.find("pub fn state_level3_anchors_v6(").unwrap();
    let rel = m_7d[p..].find("self.require_format_v6(").unwrap();
    m_7d.replace_range(
        p + rel..p + rel + "self.require_format_v6(".len(),
        "let _ = (",
    );
    assert!(
        check_archive_primitives_protocol_anchors(&m_7d, &cs_src).is_err(),
        "PLANTED BUG 7D survived: dropped require_format_v6 in state_level3_anchors_v6"
    );

    // 7E: Drop HashedSingleLeaf materialization in state_anchor_at_prefix_routed_v6
    let mut m_7e = db_src.clone();
    let p = m_7e
        .find("pub fn state_anchor_at_prefix_routed_v6(")
        .unwrap();
    let rel = m_7e[p..].find("self.materialize_state_summary(").unwrap();
    m_7e.replace_range(
        p + rel..p + rel + "self.materialize_state_summary(".len(),
        "Ok(",
    );
    assert!(
        check_archive_primitives_protocol_anchors(&m_7e, &cs_src).is_err(),
        "PLANTED BUG 7E survived: dropped materialize_state_summary"
    );

    // 7F: Drop snapshot_len capture in CodeSlab::visit_all
    let mut m_7f = cs_src.clone();
    let p = m_7f.find("pub fn visit_all<").unwrap();
    let rel = m_7f[p..].find("ws.write_offset").unwrap();
    m_7f.replace_range(p + rel..p + rel + "ws.write_offset".len(), "u64::MAX");
    assert!(
        check_archive_primitives_protocol_anchors(&db_src, &m_7f).is_err(),
        "PLANTED BUG 7F survived: dropped snapshot_len bound in CodeSlab::visit_all"
    );

    // 7G: Drop CRC32C check in CodeSlab::visit_all
    let mut m_7g = cs_src.clone();
    let p = m_7g.find("pub fn visit_all<").unwrap();
    let rel = m_7g[p..].find("compute_record_crc(").unwrap();
    m_7g.replace_range(p + rel..p + rel + "compute_record_crc(".len(), "skip_crc(");
    assert!(
        check_archive_primitives_protocol_anchors(&db_src, &m_7g).is_err(),
        "PLANTED BUG 7G survived: dropped CRC32C verification in CodeSlab::visit_all"
    );

    // 7H: Drop Keccak check in CodeSlab::visit_all
    let mut m_7h = cs_src.clone();
    let p = m_7h.find("pub fn visit_all<").unwrap();
    let rel = m_7h[p..].find("keccak256(&payload)").unwrap();
    m_7h.replace_range(p + rel..p + rel + "keccak256(&payload)".len(), "code_hash");
    assert!(
        check_archive_primitives_protocol_anchors(&db_src, &m_7h).is_err(),
        "PLANTED BUG 7H survived: dropped Keccak verification in CodeSlab::visit_all"
    );
}
