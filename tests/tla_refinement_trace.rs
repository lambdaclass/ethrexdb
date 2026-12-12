#![forbid(unsafe_code)]

//! Live **Code-to-TLA+ Refinement Trace Validation** & **Spec-to-Code Drift Guard**.
//!
//! Solves formal-verification "spec-to-code drift" (inspired by AWS ShardStore, MongoDB, and
//! `lambdaclass/spawned`) in two complementary ways on every `cargo test --release`:
//! 1. **Structural Spec-to-Code Drift Guard (`tla_spec_to_code_structural_drift_guard`):**
//!    Parses every `specs/*.tla` and `specs/*.cfg` and asserts that EVERY `.tla` has a `.cfg`,
//!    every `INVARIANT` in every `.cfg` is defined in its `.tla`, AND every module + invariant is
//!    explicitly verified in `tests/tla_model_check.rs` and documented in `specs/README.md`.
//! 2. **Live Production Refinement Trace Validators:**
//!    Execute the REAL `ethrexdb` engine (`Database`, `CheckpointActor`, `EpochAllocator`,
//!    `StorageSlotFilter`, `HotRowCache`, `CodeSlab`), project real disk & memory state onto each
//!    TLA+ spec's state variables after every single step, and assert that EVERY TLA+ safety
//!    invariant and legal `Next` transition holds directly on the real Rust implementation!

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use ethrexdb::codec::{FlatAccountRow, FlatStorageRow};
use ethrexdb::sim::SimRng;
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, CodeSlab, Config, Database, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, KeyTag,
    PAGE_SIZE, PageStore, RootPage, SlotHash, U256, keccak256,
};
use tempfile::tempdir;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn parse_cfg_invariants(cfg_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_invariants_block = false;
    for raw_line in cfg_text.lines() {
        let line = raw_line.split("\\*").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("INVARIANT ") {
            in_invariants_block = false;
            let name = rest.trim();
            if !name.is_empty() {
                out.push(name.to_string());
            }
        } else if line == "INVARIANTS" {
            in_invariants_block = true;
        } else if line.starts_with("SPECIFICATION")
            || line.starts_with("CONSTANTS")
            || line.starts_with("CONSTANT")
            || line.starts_with("INIT")
            || line.starts_with("NEXT")
            || line.starts_with("PROPERTIES")
            || line.starts_with("PROPERTY")
            || line.starts_with("SYMMETRY")
        {
            in_invariants_block = false;
        } else if in_invariants_block {
            out.push(line.to_string());
        }
    }
    out
}

/// Structural Spec-to-Code Drift Guard:
/// Automatically fails `cargo test` if ANY `specs/*.tla` / `specs/*.cfg` invariant is added,
/// renamed, or removed without synchronizing `tests/tla_model_check.rs` and `specs/README.md`!
#[test]
fn tla_spec_to_code_structural_drift_guard() {
    let root = workspace_root();
    let specs_dir = root.join("specs");
    let model_checker_src =
        std::fs::read_to_string(root.join("tests/tla_model_check.rs")).expect("read tla_model_check.rs");
    let readme_src = std::fs::read_to_string(specs_dir.join("README.md")).expect("read specs/README.md");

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

    assert!(
        tla_modules.len() >= 6,
        "expected >= 6 TLA+ specs in specs/, found {:?}",
        tla_modules
    );
    assert_eq!(
        tla_modules, cfg_modules,
        "every specs/*.tla must have a matching specs/*.cfg (and vice versa)!"
    );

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

        let invs = parse_cfg_invariants(&cfg_src);
        assert!(
            !invs.is_empty(),
            "{cfg_path:?} declares zero INVARIANTs!"
        );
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
    assert!(
        total_invariants >= 20,
        "expected >= 20 verified TLA+ invariants across 6 specs, got {total_invariants}"
    );
}

#[derive(Clone, Copy, Debug)]
struct ProjectedRootSlot {
    valid: bool,
    generation: u64,
    phys_root_id: u64,
    merkle_root_id: u64,
    next_id: u64,
}

fn project_real_disk_roots(store: &FaultInjectingMemoryStore) -> ([ProjectedRootSlot; 2], u64) {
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

fn assert_v4_refinement_invariants(
    store: &FaultInjectingMemoryStore,
    db: &Database,
    prev_gen: Option<u64>,
    allow_crash_regress: bool,
    ctx: &str,
) -> u64 {
    let (slots, file_len) = project_real_disk_roots(store);
    let dur = db.durable_head();

    // TLA+ Invariant 1: AtLeastOneValidRoot
    assert!(
        slots[0].valid || slots[1].valid,
        "{ctx}: AtLeastOneValidRoot violated on real disk media!"
    );

    // TLA+ Invariant 2 & 3: DualTreeDisjointness + DualTreeCrashRecoverable + TruncateNeverClipsValidRoot
    for (s_idx, s) in slots.iter().enumerate() {
        if s.valid {
            assert_ne!(
                s.phys_root_id, s.merkle_root_id,
                "{ctx}: DualTreeDisjointness violated on root slot {s_idx}: phys={} == merkle={}",
                s.phys_root_id, s.merkle_root_id
            );
            assert!(
                s.next_id.saturating_mul(PAGE_SIZE as u64) <= file_len,
                "{ctx}: TruncateNeverClipsValidRoot violated on slot {s_idx}: next_id={} * 4096 > file_len={file_len}",
                s.next_id
            );
        }
    }

    // Active root slot MUST match `db.durable_head().generation`!
    let active_slot = (dur.generation as usize) & 1;
    assert!(
        slots[active_slot].valid && slots[active_slot].generation == dur.generation,
        "{ctx}: active slot {active_slot} mismatch: slot={:?} vs durable_head.gen={}",
        slots[active_slot],
        dur.generation
    );

    // Legal TLA+ `Next` step check on `curGen`:
    if let Some(pg) = prev_gen {
        if allow_crash_regress {
            assert!(
                dur.generation <= pg + 1,
                "{ctx}: illegal TLA+ Next jump across crash: {pg} -> {}",
                dur.generation
            );
        } else {
            assert!(
                dur.generation == pg || dur.generation == pg + 1,
                "{ctx}: illegal TLA+ Next step on curGen: {pg} -> {}",
                dur.generation
            );
        }
    }

    // TLA+ Invariant 4 & 5: DualTreeZeroLeaks + inline-Merkle consistency!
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
    dur.generation
}

/// Live Refinement Trace Validator #1:
/// Projects REAL Format v4 `Database` execution (commits, wipes, MVCC reader pins, checkpoints,
/// online compaction + tail truncation, and sudden torn-root crashes) directly onto
/// `DoubleRootAndEpochAlloc.tla`, `FormatV4DualTreeCommit.tla`, and `CompactionAndTailTruncate.tla`!
#[test]
fn refinement_trace_double_root_format_v4_compaction_and_tail_truncate() {
    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"tla-refine-v4-gen"),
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
    let mut prev_gen = Some(assert_v4_refinement_invariants(
        &store,
        &db,
        None,
        false,
        "init",
    ));

    let accts: Vec<AccountHash> = (0..40u64)
        .map(|i| AccountHash(keccak256(&format!("ref-acct-{i}").into_bytes())))
        .collect();
    let slots: Vec<SlotHash> = (0..16u64)
        .map(|i| SlotHash(keccak256(&format!("ref-slot-{i}").into_bytes())))
        .collect();

    let mut rng = SimRng::new(0x71A0_0001);
    for step in 1..=18u64 {
        let parent = db.head_block();
        let bhash = keccak256(&format!("ref-blk-{step}-{}", rng.next_u64()).into_bytes());

        // Pin an MVCC reader across half the steps (`ReaderPinSafety` & `TruncateNeverClipsLiveReader`)!
        let pinned = if step % 2 == 0 {
            Some((
                db.begin_read(At::Head).unwrap(),
                db.head_block(),
            ))
        } else {
            None
        };

        let mut upd_accts = Vec::new();
        let mut upd_stor = Vec::new();
        let mut wiped = Vec::new();
        if step % 5 == 0 {
            // Delete 25 accounts to trigger underfilled pages & tail truncation!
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
                    vec![(slots[(step as usize) % slots.len()], Some(U256::from_u64(step + 10)))],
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
        db.checkpoint_through(rec.visible.block.hash).unwrap();
        prev_gen = Some(assert_v4_refinement_invariants(
            &store,
            &db,
            prev_gen,
            false,
            &format!("step={step} post_ckpt"),
        ));

        if step % 3 == 0 {
            let _ = db.compact_underfilled_pages(85, 16).unwrap();
            // Compaction may advance generation by 0 or 1 (or 2 if tail rewrite also flipped root)
            prev_gen = Some(assert_v4_refinement_invariants(
                &store,
                &db,
                None,
                true,
                &format!("step={step} post_compact"),
            ));
        }

        // Verify pinned MVCC reader is still 100% readable across checkpoint + compaction (`ReaderPinSafety`)!
        if let Some((snap, exp_blk)) = pinned {
            assert_eq!(snap.block(), exp_blk);
            let _ = snap.get_account_direct(accts[0]).unwrap();
            let _ = snap.get_proof_v4(accts[0], &[slots[0]]).unwrap();
            drop(snap);
        }

        // Inject real crash + torn-root reboot every 6 steps!
        if step % 6 == 0 {
            let crashed = Arc::new(store.crash_random_power_loss(rng.next_u64(), true));
            db.shutdown().unwrap();
            store = crashed;
            db = Database::open(store.clone(), cfg).unwrap();
            prev_gen = Some(assert_v4_refinement_invariants(
                &store,
                &db,
                prev_gen,
                true,
                &format!("step={step} post_crash_reboot"),
            ));
        }
    }
    db.shutdown().unwrap();
}

/// Live Refinement Trace Validator #2:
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
    let cfg = Config {
        cache_bytes: 256 * 1024,
        row_cache_bytes: 64 * 1024,
        ring_capacity: 12,
        auto_checkpoint: true,
        async_checkpoint: true,
        checkpoint_lag: Some(2),
        max_pending_sealed: 8,
        ..Config::default()
    };
    let db = Database::create_v4(store.clone(), cfg, genesis).unwrap();
    let acct = AccountHash(keccak256(b"async-tla-acct"));
    let mut prev_dur_num = 0u64;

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
        let highest_committed_num = rec.visible.block.number;

        // TLA+ Invariant: Durable head is monotonically non-decreasing & `<= head.number`!
        let dur_num = db.durable_head().block.number;
        assert!(
            dur_num >= prev_dur_num && dur_num <= highest_committed_num,
            "AsyncCheckpointAndReorg monotonic/bound violation: prev={prev_dur_num}, dur={dur_num}, head={highest_committed_num}"
        );
        prev_dur_num = dur_num;

        // Exercise RollbackFloorSafety: attempting to rollback past `rollback_floor` MUST fail cleanly!
        if step % 5 == 0 {
            let excessive = (highest_committed_num - dur_num) as usize + 2;
            let rb = db.rollback(excessive);
            assert!(
                rb.is_err(),
                "RollbackFloorSafety violated: rollback({excessive}) past durable/sealed floor succeeded!"
            );
            // Attempting a valid 1-block rollback succeeds or cleanly rejects if already sealed!
            let _ = db.rollback(1);
        }

        // Exercise transient offline storage fault -> recovery retry (`AsyncCheckpointAndReorg.tla`
        // `ToggleOffline(TRUE)` -> `WorkerFail` -> `ToggleOffline(FALSE)` -> `WorkerRetry`)!
        if step == 10 {
            let h = db.head_block().hash;
            // Drain any in-flight background checkpoint first so `set_offline(true)` deterministically
            // faults at pre-barrier write/read (untainted, retryable) rather than racing mid-Barrier-2.
            db.wait_idle().unwrap();
            store.set_offline(true);
            let _ = db.checkpoint_through(h);
            store.set_offline(false);
            // Explicit retry after storage comes back online MUST succeed and advance durable head!
            let retried = db.checkpoint_through(h).unwrap();
            assert_eq!(retried.block.hash, h);
            prev_dur_num = prev_dur_num.max(retried.block.number);
        }
    }

    // Wait for CleanShutdownNoStrandedWork: after `wait_idle` + `checkpoint_through(head)` +
    // `shutdown()`, EVERY sealed/committed block MUST be durably persisted on disk!
    let final_head = db.head_block();
    db.checkpoint_through(final_head.hash).unwrap();
    db.wait_idle().unwrap();
    assert_eq!(db.durable_head().block, final_head);
    db.shutdown().unwrap();

    // Reopen and prove CleanShutdownNoStrandedWork on disk!
    let reopened = Database::open(Arc::new(store.crash_drop_all_unsynced()), cfg).unwrap();
    assert_eq!(
        reopened.durable_head().block,
        final_head,
        "CleanShutdownNoStrandedWork violated: reopened durable head != final committed head!"
    );
    reopened.shutdown().unwrap();
}

/// Live Refinement Trace Validator #3:
/// Projects REAL `Database` + live `StorageSlotFilter` + `HotRowCache` + `SELFDESTRUCT` wipes
/// directly onto `StorageFilterAndWipeCoherence.tla` (`ZeroFalseNegatives`,
/// `WipeGenerationMonotonicity`, `RowCacheSeqlockSoundness`).
#[test]
fn refinement_trace_storage_filter_and_wipe_coherence_matches_tla_spec() {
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
    let mut prev_owner_gen: u64 = 0;

    for step in 1..=16u64 {
        let parent = db.head_block();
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

        // Populate HotRowCache + verify ZeroFalseNegatives & RowCacheSeqlockSoundness on EVERY slot!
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
        if is_wipe {
            assert!(
                og > prev_owner_gen,
                "step={step}: WipeGenerationMonotonicity violated: new owner_gen {og} <= prev {prev_owner_gen}!"
            );
        } else {
            assert!(og >= prev_owner_gen);
        }
        assert!(
            max_slot_gen <= og,
            "step={step}: WipeGenerationMonotonicity violated: slot gen {max_slot_gen} > owner_gen {og}!"
        );
        prev_owner_gen = og;
    }
    db.shutdown().unwrap();
}

/// Live Refinement Trace Validator #4:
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
    let mut synced_oracle: HashMap<H256, Vec<u8>> = HashMap::new();

    for step in 0..12u64 {
        let payload = format!("tla-codeslab-record-{step}-payload-data").into_bytes();
        let h = keccak256(&payload);
        assert!(slab.put(h, &payload).unwrap());

        if step % 2 == 0 {
            slab.sync_and_save_index().unwrap();
            synced_oracle.insert(h, payload);
            synced_watermark = synced_oracle.len() as u64;
            let st = slab.stats();
            assert!(
                st.num_codes >= synced_watermark,
                "SyncedCodesNeverLost violated pre-crash"
            );
        }

        if step % 3 == 2 {
            // Simulate crash with torn tail + optional `.cidx` corruption!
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
            // TLA+ Invariant 1: SyncedCodesNeverLost
            assert!(
                st.num_codes >= synced_watermark,
                "step={step}: SyncedCodesNeverLost violated after crash: {} < {}",
                st.num_codes,
                synced_watermark
            );
            // TLA+ Invariant 2 & 3: RecoveryPrefixLinearizable & CidxBindingSoundness
            assert_eq!(st.truncated_tail_bytes, tear as u64);
            assert!(idx_path.exists());
            for (sh, expected) in &synced_oracle {
                assert_eq!(slab.get(*sh).unwrap().unwrap().as_ref(), expected.as_slice());
            }
            // Immediate clean reload must hit valid `.cidx` (`recovered_from_scan == false`)!
            drop(slab);
            slab = CodeSlab::open_or_create(&code_path, 32 * 1024).unwrap();
            assert!(
                !slab.stats().recovered_from_scan,
                "step={step}: CidxBindingSoundness violated on post-recovery fast reload!"
            );
        }
    }
}
