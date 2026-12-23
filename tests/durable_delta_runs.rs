use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use ethrexdb::PosixFileStore;
use ethrexdb::codec::AccountState;
use ethrexdb::db::{At, Config, Database, DbError, FlatBlockUpdate};
use ethrexdb::key::{AccountHash, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash, U256};
use ethrexdb::merkle_v2::verify_mpt_proof;
use ethrexdb::ring::{BlockId, RingError};
use ethrexdb::{EthrexAccountUpdate, EthrexStateStore, default_journal_path};

fn make_account(seed: u8, nonce: u64, balance: u64) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from(balance),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: H256([seed; 32]),
    }
}

fn acct_hash(id: u8) -> AccountHash {
    let mut b = [0u8; 32];
    b[0] = id;
    b[31] = id.wrapping_mul(37).wrapping_add(1);
    AccountHash(H256(b))
}

fn slot_hash(id: u8) -> SlotHash {
    let mut b = [0u8; 32];
    b[0] = id.wrapping_mul(13);
    b[31] = id.wrapping_add(7);
    SlotHash(H256(b))
}

fn block_hash(n: u64) -> H256 {
    let mut b = [0u8; 32];
    b[..8].copy_from_slice(&n.to_be_bytes());
    b[31] = 0xEE;
    H256(b)
}

type StorageUpdates = Vec<(AccountHash, Vec<(SlotHash, Option<U256>)>)>;

fn apply_block(
    db: &Database,
    parent: BlockId,
    num: u64,
    accounts: Vec<(AccountHash, Option<AccountState>)>,
    storage: StorageUpdates,
    wiped: Vec<AccountHash>,
) -> BlockId {
    let upd = FlatBlockUpdate {
        parent,
        block_number: num,
        block_hash: block_hash(num),
        accounts,
        storage,
        wiped_storages: wiped,
    };
    let vis = db.commit_flat_v2(upd).expect("commit_flat_v2");
    vis.visible.block
}

#[test]
fn durable_delta_runs_parity_crash_recovery_materialization_and_tamper() {
    let dir = tempfile::tempdir().unwrap();
    let delta_path = dir.path().join("delta.dat");
    let ref_path = dir.path().join("ref.dat");

    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };

    let delta_cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(3);
    let ref_cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false);

    let db_delta = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&delta_path).unwrap()),
        delta_cfg,
        genesis,
    )
    .unwrap();
    let db_ref = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&ref_path).unwrap()),
        ref_cfg,
        genesis,
    )
    .unwrap();

    let mut parent_d = genesis;
    let mut parent_r = genesis;

    let mut expected_accounts: BTreeMap<AccountHash, Option<u64>> = BTreeMap::new();
    let mut expected_slots: BTreeMap<(AccountHash, SlotHash), Option<u64>> = BTreeMap::new();

    // Commit 3 batches of 4 blocks each -> should produce 3 durable delta runs with disk gen == 0!
    for batch in 0u64..3 {
        for step in 1u64..=4 {
            let n = batch * 4 + step;
            let a1 = acct_hash((n as u8) % 8 + 1);
            let a2 = acct_hash(((n as u8) + 3) % 8 + 1);
            let s1 = slot_hash((n as u8) % 6 + 1);
            let s2 = slot_hash(((n as u8) + 2) % 6 + 1);

            let wiped = if n == 7 { vec![a1] } else { vec![] };
            if n == 7 {
                for ((oa, _), val) in expected_slots.iter_mut() {
                    if *oa == a1 {
                        *val = None;
                    }
                }
            }
            let accts = vec![
                (a1, Some(make_account(n as u8, n, n * 100))),
                (a2, Some(make_account((n + 1) as u8, n + 1, n * 200))),
            ];
            let stors = vec![
                (
                    a1,
                    vec![
                        (s1, Some(U256::from(n * 10 + 1))),
                        (s2, Some(U256::from(n * 10 + 2))),
                    ],
                ),
                (
                    a2,
                    vec![(
                        s1,
                        if n % 3 == 0 {
                            None
                        } else {
                            Some(U256::from(n * 10 + 3))
                        },
                    )],
                ),
            ];
            expected_accounts.insert(a1, Some(n));
            expected_accounts.insert(a2, Some(n + 1));
            expected_slots.insert((a1, s1), Some(n * 10 + 1));
            expected_slots.insert((a1, s2), Some(n * 10 + 2));
            expected_slots.insert((a2, s1), if n % 3 == 0 { None } else { Some(n * 10 + 3) });

            parent_d = apply_block(
                &db_delta,
                parent_d,
                n,
                accts.clone(),
                stors.clone(),
                wiped.clone(),
            );
            parent_r = apply_block(&db_ref, parent_r, n, accts, stors, wiped);
            assert_eq!(parent_d, parent_r, "state root parity failed at block {n}");
        }

        // Checkpoint through end of batch.
        let dur_d = db_delta.checkpoint_through(parent_d.hash).unwrap();
        let dur_r = db_ref.checkpoint_through(parent_r.hash).unwrap();
        assert_eq!(dur_d.block, dur_r.block);
        assert_eq!(
            db_delta.durable_delta_run_count(),
            (batch + 1) as usize,
            "expected delta run count after batch {batch}"
        );
        assert_eq!(
            dur_d.generation, 1,
            "0->1 activation bumps generation once to 1 with ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE and stays at 1 across subsequent runs"
        );
        assert_eq!(db_delta.total_checkpoints(), batch + 1);
        assert_eq!(db_delta.pending_sealed_count(), 0);
    }

    // Verify speculative rollback above durable_head works identically with durable runs active.
    let spec_block = apply_block(
        &db_delta,
        parent_d,
        13,
        vec![(acct_hash(9), Some(make_account(9, 99, 999)))],
        vec![],
        vec![],
    );
    assert_eq!(db_delta.head_block().number, 13);
    assert_eq!(db_delta.rollback(1).unwrap(), parent_d);
    assert_ne!(db_delta.head_block().hash, spec_block.hash);

    // Verify reads & MPT proofs match reference bit-for-bit across all 3 delta runs.
    {
        let sd = db_delta.begin_read(At::Head).unwrap();
        let sr = db_ref.begin_read(At::Head).unwrap();
        assert_eq!(sd.block(), sr.block());
        for &a in expected_accounts.keys() {
            assert_eq!(
                sd.get_account_direct(a).unwrap(),
                sr.get_account_direct(a).unwrap()
            );
            let slots: Vec<SlotHash> = expected_slots
                .keys()
                .filter(|(oa, _)| *oa == a)
                .map(|(_, s)| *s)
                .collect();
            for &s in &slots {
                assert_eq!(
                    sd.get_storage_direct(a, s).unwrap(),
                    sr.get_storage_direct(a, s).unwrap()
                );
            }
            let proof = sd.get_proof_v2(a, &slots).unwrap();
            let verified_val = verify_mpt_proof(
                sd.block().state_root,
                &NibblePath::from_account(a),
                &proof.account_proof,
            )
            .expect("valid account proof over durable delta runs");
            assert_eq!(verified_val.is_some(), proof.state.is_some());
        }
    }

    // Simulate crash (drop without flushing physical CoW) -> reopen RW & RO must recover all 3 runs!
    drop(db_delta);
    {
        let db_ro = Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&delta_path).unwrap()),
            delta_cfg,
        )
        .unwrap();
        assert_eq!(db_ro.durable_head().block, parent_d);
        assert_eq!(db_ro.durable_delta_run_count(), 3);
        let s_ro = db_ro.begin_read(At::Head).unwrap();
        let sr = db_ref.begin_read(At::Head).unwrap();
        for &a in expected_accounts.keys() {
            assert_eq!(
                s_ro.get_account_direct(a).unwrap(),
                sr.get_account_direct(a).unwrap()
            );
        }
    }

    let db_reopened = Database::open(
        Arc::new(PosixFileStore::open(&delta_path).unwrap()),
        delta_cfg,
    )
    .unwrap();
    assert_eq!(db_reopened.durable_head().block, parent_d);
    assert_eq!(db_reopened.durable_delta_run_count(), 3);

    // Next checkpoint exceeds `max_durable_delta_runs(3)` -> MUST materialize physically into gen 1
    // and clean up all `.drun.*` files!
    let a_new = acct_hash(12);
    let s_new = slot_hash(4);
    parent_d = apply_block(
        &db_reopened,
        parent_d,
        13,
        vec![(a_new, Some(make_account(12, 13, 1300)))],
        vec![(a_new, vec![(s_new, Some(U256::from(777u64)))])],
        vec![],
    );
    parent_r = apply_block(
        &db_ref,
        parent_r,
        13,
        vec![(a_new, Some(make_account(12, 13, 1300)))],
        vec![(a_new, vec![(s_new, Some(U256::from(777u64)))])],
        vec![],
    );
    assert_eq!(parent_d, parent_r);

    let dur_mat = db_reopened.checkpoint_through(parent_d.hash).unwrap();
    assert_eq!(
        dur_mat.generation, 2,
        "expected physical materialization to bump gen to 2"
    );
    assert_eq!(db_reopened.durable_delta_run_count(), 0);
    assert!(
        !dir.path().join("delta.dat.drun.manifest").exists(),
        "manifest must be removed after physical materialization"
    );
    assert_eq!(
        db_reopened.verify_inline_merkle_v2().unwrap(),
        parent_r.state_root
    );

    // One more delta run + corrupt 1 bit in segment -> open MUST fail closed!
    parent_d = apply_block(
        &db_reopened,
        parent_d,
        14,
        vec![(acct_hash(14), Some(make_account(14, 1, 50)))],
        vec![],
        vec![],
    );
    let dur14 = db_reopened.checkpoint_through(parent_d.hash).unwrap();
    assert_eq!(dur14.generation, 3);
    assert_eq!(db_reopened.durable_delta_run_count(), 1);
    drop(db_reopened);

    let seg_path = dir.path().join("delta.dat.drun.00000003.seg");
    assert!(seg_path.exists());
    let mut raw = fs::read(&seg_path).unwrap();
    raw[24] ^= 0xFF;
    fs::write(&seg_path, &raw).unwrap();
    assert!(
        Database::open(
            Arc::new(PosixFileStore::open(&delta_path).unwrap()),
            delta_cfg,
        )
        .is_err(),
        "corrupted delta run segment must fail closed on open"
    );
}

#[test]
fn durable_delta_runs_async_checkpoint_and_explicit_flush() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("async_delta.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(true)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    let mut parent = genesis;
    let mut intermediate_hash = H256::ZERO;
    for batch in 0u64..2 {
        for step in 1u64..=3 {
            let n = batch * 3 + step;
            let a = acct_hash((n as u8) % 5 + 1);
            let s = slot_hash((n as u8) % 4 + 1);
            parent = apply_block(
                &db,
                parent,
                n,
                vec![(a, Some(make_account(n as u8, n, n * 50)))],
                vec![(a, vec![(s, Some(U256::from(n * 7)))])],
                vec![],
            );
            if n == 2 {
                intermediate_hash = parent.hash;
            }
        }
        let dur = db.checkpoint_through(parent.hash).unwrap();
        assert_eq!(dur.block, parent);
        assert_eq!(dur.generation, 1);
        assert_eq!(db.durable_delta_run_count(), (batch + 1) as usize);
        if batch == 0 {
            // Historical receipt for an intermediate block inside a folded run must return the
            // run's actual covering durable block, never an unrecoverable intermediate state.
            let covered = db.checkpoint_through(intermediate_hash).unwrap();
            assert_eq!(covered.block, parent);
        }
    }

    // Ring diagnostics must report logical durable block and empty speculative suffix.
    {
        let snap = db.begin_read(At::Head).unwrap();
        let (_gen, dur_blk, _, _, _, chain, floor) = snap.ring_snapshot_info();
        assert_eq!(dur_blk, parent);
        assert!(chain.is_empty());
        assert_eq!(floor, 0);
    }

    // Sidecar rebind must fail closed while delta runs are active.
    assert!(
        db.set_sidecar_base_path(dir.path().join("relocated.dat"))
            .is_err(),
        "set_sidecar_base_path must reject active delta runs"
    );

    let flushed = db.flush_durable_delta_runs().unwrap();
    assert_eq!(flushed.generation, 2);
    assert_eq!(flushed.block, parent);
    assert_eq!(db.durable_delta_run_count(), 0);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), parent.state_root);

    // After materialization, set_sidecar_base_path succeeds.
    db.set_sidecar_base_path(dir.path().join("relocated.dat"))
        .unwrap();
}

#[test]
fn durable_delta_runs_colocated_split_singleton_and_security_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("colocated_delta.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Populate 64 distinct accounts sharing the exact same 3-nibble bucket prefix (0xAA, 0xB*)
    // across distinct 4th nibbles to force a real co-located state `SplitBranch16` containing
    // `HashedSingleLeaf` children!
    let mut accts = Vec::new();
    for i in 0u8..64 {
        let mut h = [0u8; 32];
        h[0] = 0xAA;
        h[1] = 0xB0 | (i & 0x0F);
        h[2] = i >> 4;
        h[31] = i.wrapping_mul(17).wrapping_add(3);
        accts.push((
            AccountHash(H256(h)),
            Some(make_account(i, u64::from(i) + 1, u64::from(i) * 1000)),
        ));
    }
    let b1 = apply_block(&db, genesis, 1, accts.clone(), vec![], vec![]);
    let dur1 = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur1.generation, 1);
    assert_eq!(db.durable_delta_run_count(), 1);

    // Preserve unrelated user files sharing the `.drun.` prefix namespace.
    let backup_file = dir.path().join("colocated_delta.dat.drun.backup");
    fs::write(&backup_file, b"operator-backup").unwrap();

    // Save hot page hints must reject targeting the active delta manifest.
    let manifest_path = dir.path().join("colocated_delta.dat.drun.manifest");
    assert!(db.save_hot_page_hints(&manifest_path, 16).is_err());

    // Compaction with active runs must materialize under one lock and preserve block 1.
    let b2 = apply_block(
        &db,
        b1,
        2,
        vec![(accts[0].0, Some(make_account(99, 999, 999_999)))],
        vec![],
        vec![],
    );
    let dur2 = db.checkpoint_through(b2.hash).unwrap();
    assert_eq!(dur2.generation, 1);
    assert_eq!(db.durable_delta_run_count(), 2);

    // Drop and reopen BOTH RO and RW to verify SplitBranch16/HashedSingleLeaf round-trip!
    drop(db);
    {
        let db_ro = Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
            cfg,
        )
        .unwrap();
        assert_eq!(db_ro.durable_head().block, b2);
        assert_eq!(db_ro.pending_sealed_count(), 0);
        let snap = db_ro.begin_read(At::Head).unwrap();
        let proof = snap.get_proof_v2(accts[0].0, &[]).unwrap();
        let verified = verify_mpt_proof(
            b2.state_root,
            &NibblePath::from_account(accts[0].0),
            &proof.account_proof,
        )
        .expect("valid proof over recovered SplitBranch16 HashedSingleLeaf");
        assert!(verified.is_some());

        // RO handle must refuse physical-only operations & hint writes while delta runs exist.
        assert!(db_ro.verify_inline_merkle_v2().is_err());
        assert!(
            db_ro
                .snapshot_to_file(dir.path().join("ro_snap.dat"))
                .is_err()
        );
        assert!(
            db_ro
                .save_hot_page_hints(&dir.path().join("ro.hotpages"), 16)
                .is_err()
        );
    }

    // Removing the required manifest while ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE is set MUST fail
    // closed on both RW and RO open!
    let saved_manifest = fs::read(&manifest_path).unwrap();
    fs::remove_file(&manifest_path).unwrap();
    assert!(
        Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
            cfg,
        )
        .is_err(),
        "RO open must fail closed when required manifest is missing"
    );
    assert!(
        Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).is_err(),
        "RW open must fail closed when required manifest is missing"
    );
    fs::write(&manifest_path, &saved_manifest).unwrap();

    // Reopen RW, run compaction (must materialize cleanly), verify state root & backup preserved!
    let db_rw = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(db_rw.durable_head().block, b2);
    let _ = db_rw.compact_underfilled_pages(80, 16).unwrap();
    assert_eq!(db_rw.durable_delta_run_count(), 0);
    assert_eq!(db_rw.verify_inline_merkle_v2().unwrap(), b2.state_root);
    assert!(
        backup_file.exists(),
        "cleanup must never delete unrelated files matching prefix"
    );
    drop(db_rw);

    let db_after_compact =
        Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(db_after_compact.durable_head().block, b2);
    assert_eq!(
        db_after_compact.verify_inline_merkle_v2().unwrap(),
        b2.state_root
    );
}

#[test]
fn durable_delta_runs_byte_cap_forces_physical_on_first_run() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("cap_delta.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4)
        .max_durable_delta_bytes(1); // Tiny cap -> even first run must fall back to physical!

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let b1 = apply_block(
        &db,
        genesis,
        1,
        vec![(acct_hash(1), Some(make_account(1, 1, 10)))],
        vec![],
        vec![],
    );
    let dur = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur.generation, 1);
    assert_eq!(
        db.durable_delta_run_count(),
        0,
        "projected size exceeding max_durable_delta_bytes must materialize physically"
    );
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), b1.state_root);
}

#[test]
fn durable_delta_runs_non_advancing_height_corrupt_activation_and_aux_writer_guards() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("edge_delta.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // 1. Non-advancing block height (0 -> 0) MUST fall back to physical materialization so
    //    every acknowledged checkpoint reopens cleanly on both RW and RO!
    let mut b0_alt_hash = [0u8; 32];
    b0_alt_hash[31] = 0x99;
    let b0_alt = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 0,
            block_hash: H256(b0_alt_hash),
            accounts: vec![(acct_hash(2), Some(make_account(2, 1, 20)))],
            storage: vec![],
            wiped_storages: vec![],
        })
        .unwrap()
        .visible
        .block;
    let dur0 = db.checkpoint_through(b0_alt.hash).unwrap();
    assert_eq!(dur0.generation, 1);
    assert_eq!(db.durable_delta_run_count(), 0);

    // 2. Next advancing block activates delta run at gen 2; verify ALL 3 auxiliary writers
    //    (hot pages, leaf directory, storage filter) reject the manifest & uppercase variant!
    let b1 = apply_block(
        &db,
        b0_alt,
        1,
        vec![(acct_hash(3), Some(make_account(3, 1, 30)))],
        vec![],
        vec![],
    );
    let dur1 = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur1.generation, 2);
    assert_eq!(db.durable_delta_run_count(), 1);

    let manifest_path = dir.path().join("edge_delta.dat.drun.manifest");
    let upper_manifest = dir.path().join("EDGE_DELTA.DAT.DRUN.MANIFEST");
    assert!(db.save_hot_page_hints(&manifest_path, 16).is_err());
    assert!(db.save_hot_page_hints(&upper_manifest, 16).is_err());
    assert!(db.save_leaf_directory(&manifest_path).is_err());
    assert!(db.save_leaf_directory(&upper_manifest).is_err());
    assert!(db.save_storage_filter(&manifest_path).is_err());
    assert!(db.save_storage_filter(&upper_manifest).is_err());
    drop(db);

    // 3. Corrupt the activation RootPage slot (slot 2 & 1 == 0) so open falls back to gen 1:
    //    RW and RO open MUST fail closed and MUST preserve the manifest and segment on disk!
    let mut dat = fs::read(&db_path).unwrap();
    dat[16] ^= 0xFF; // corrupt slot 0 (gen 2 activation root)
    fs::write(&db_path, &dat).unwrap();
    assert!(
        Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
            cfg,
        )
        .is_err(),
        "RO open must fail closed when activation root slot is corrupt"
    );
    assert!(
        Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).is_err(),
        "RW open must fail closed when activation root slot is corrupt"
    );
    assert!(
        manifest_path.exists(),
        "RW open must NEVER delete the manifest when activation root slot is corrupt"
    );
    assert!(
        dir.path().join("edge_delta.dat.drun.00000000.seg").exists(),
        "RW open must NEVER delete the segment when activation root slot is corrupt"
    );
}

#[test]
fn durable_delta_runs_decreasing_height_over_active_run_reopens_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("dec_height.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();

    // Activate delta run at block #10.
    let b10 = apply_block(
        &db,
        genesis,
        10,
        vec![(acct_hash(1), Some(make_account(1, 1, 100)))],
        vec![],
        vec![],
    );
    let dur10 = db.checkpoint_through(b10.hash).unwrap();
    assert_eq!(dur10.generation, 1);
    assert_eq!(db.durable_delta_run_count(), 1);

    // Commit a decreasing-height block #9 over the active run #10 -> must fall back to physical
    // CoW AND retire the old manifest BEFORE acknowledging, so both RW & RO reopen cleanly!
    let b9 = apply_block(
        &db,
        b10,
        9,
        vec![(acct_hash(2), Some(make_account(2, 2, 200)))],
        vec![],
        vec![],
    );
    let dur9 = db.checkpoint_through(b9.hash).unwrap();
    assert_eq!(dur9.generation, 2);
    assert_eq!(dur9.block, b9);
    assert_eq!(db.durable_delta_run_count(), 0);
    assert!(!dir.path().join("dec_height.dat.drun.manifest").exists());
    drop(db);

    let ro = Database::open_read_only(
        Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
        cfg,
    )
    .unwrap();
    assert_eq!(ro.durable_head().block, b9);
    drop(ro);

    let rw = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(rw.durable_head().block, b9);
    assert_eq!(rw.verify_inline_merkle_v2().unwrap(), b9.state_root);
}

/// A process killed while writing a segment leaves its temporary file, and in a container the next
/// process has the same id. The next run must still be written, on every restart.
#[test]
fn durable_delta_runs_continue_after_a_crash_left_temp_files() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("temp_files.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);
    let block = |db: &Database, parent, number: u64| {
        let account = u8::try_from(number).unwrap();
        apply_block(
            db,
            parent,
            number,
            vec![(acct_hash(account), Some(make_account(account, number, 100)))],
            vec![],
            vec![],
        )
    };

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let b1 = block(&db, genesis, 1);
    db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(db.durable_delta_run_count(), 1);
    drop(db);

    // The names a counter starting over in each process would pick again.
    let pid = std::process::id();
    let mut left = Vec::new();
    for nonce in 0..64 {
        for target in ["00000001.seg", "manifest"] {
            let name = format!("temp_files.dat.drun.{target}.tmp.{pid}.{nonce}");
            fs::write(dir.path().join(&name), b"partial").unwrap();
            left.push(name);
        }
    }

    let ro = Database::open_read_only(
        Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
        cfg,
    )
    .unwrap();
    assert_eq!(ro.durable_head().block, b1);
    drop(ro);
    assert!(
        left.iter().all(|name| dir.path().join(name).exists()),
        "a read-only open deleted files"
    );

    let db = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert!(
        left.iter().all(|name| !dir.path().join(name).exists()),
        "a writable open left stale temporary files"
    );
    let b2 = block(&db, b1, 2);
    db.checkpoint_through(b2.hash).unwrap();
    assert_eq!(db.durable_delta_run_count(), 2);
    drop(db);

    let db = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(db.durable_head().block, b2);
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), b2.state_root);
}

#[test]
fn durable_delta_runs_zeroed_activation_slot_fails_closed_after_ack() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("zero_slot1.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let b1 = apply_block(
        &db,
        genesis,
        1,
        vec![(acct_hash(1), Some(make_account(1, 1, 100)))],
        vec![],
        vec![],
    );
    let dur = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur.generation, 1);
    assert_eq!(db.durable_delta_run_count(), 1);
    drop(db);

    // Zero out slot 1 (gen 1 activation root) completely so slot 0 (gen 0) becomes the sole valid
    // root while promoted `.drun.manifest` is still present on disk. Both RO and RW MUST fail
    // closed and MUST NOT delete the manifest or segment!
    let mut raw = fs::read(&db_path).unwrap();
    raw[4096..8192].fill(0);
    fs::write(&db_path, &raw).unwrap();

    assert!(
        Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
            cfg,
        )
        .is_err(),
        "RO open must fail closed when acknowledged activation slot 1 is zeroed"
    );
    assert!(
        Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).is_err(),
        "RW open must fail closed when acknowledged activation slot 1 is zeroed"
    );
    assert!(
        dir.path().join("zero_slot1.dat.drun.manifest").exists(),
        "promoted manifest must be preserved on fail-closed open"
    );
    assert!(
        dir.path().join("zero_slot1.dat.drun.00000000.seg").exists(),
        "segment must be preserved on fail-closed open"
    );
}

#[test]
fn durable_delta_runs_pending_manifest_crash_windows_and_snapshot_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("pending_win.dat");
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    // Part A: Crash between step 3 (RootPage ACTIVE written) and step 4 (.pending -> .manifest).
    let db = Database::create_v6(
        Arc::new(PosixFileStore::create_new(&db_path).unwrap()),
        cfg,
        genesis,
    )
    .unwrap();
    let b1 = apply_block(
        &db,
        genesis,
        1,
        vec![(acct_hash(7), Some(make_account(7, 1, 700)))],
        vec![],
        vec![],
    );
    let dur1 = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(dur1.generation, 1);
    drop(db);

    let mpath = dir.path().join("pending_win.dat.drun.manifest");
    let ppath = dir.path().join("pending_win.dat.drun.manifest.pending");
    fs::rename(&mpath, &ppath).unwrap();

    // RO recovers cleanly from `.pending` without mutating the directory.
    {
        let ro = Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&db_path).unwrap()),
            cfg,
        )
        .unwrap();
        assert_eq!(ro.durable_head().block, b1);
        assert_eq!(ro.durable_delta_run_count(), 1);
        assert!(ppath.exists() && !mpath.exists());
    }
    // RW recovers cleanly from `.pending` AND promotes `.pending -> .manifest`.
    let rw = Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg).unwrap();
    assert_eq!(rw.durable_head().block, b1);
    assert_eq!(rw.durable_delta_run_count(), 1);
    assert!(mpath.exists() && !ppath.exists());

    // Part B: Restored snapshot at gen 1 (slot 0 all-zeroes, slot 1 valid gen 1) with an
    // interrupted `0 -> 1` activation BEFORE step 3 (`.drun.manifest.pending` + `.seg` only).
    let snap_path = dir.path().join("snap_gen1.dat");
    // Materialize to physical gen 2 first, then take a clean snapshot (which writes only slot
    // `gen & 1` and leaves the alternate slot all-zeroes!).
    let flushed = rw.flush_durable_delta_runs().unwrap();
    assert_eq!(flushed.generation, 2);
    let b2 = apply_block(
        &rw,
        b1,
        2,
        vec![(acct_hash(8), Some(make_account(8, 2, 800)))],
        vec![],
        vec![],
    );
    let _ = rw.checkpoint_through(b2.hash).unwrap(); // gen 3 activation
    let _ = rw.flush_durable_delta_runs().unwrap(); // gen 4 physical (even); snapshot at odd gen 5 below
    let mut cfg_phys = cfg;
    cfg_phys.max_durable_delta_runs = 0;
    drop(rw);
    let rw_phys =
        Database::open(Arc::new(PosixFileStore::open(&db_path).unwrap()), cfg_phys).unwrap();
    let b3 = apply_block(
        &rw_phys,
        b2,
        3,
        vec![(acct_hash(9), Some(make_account(9, 3, 900)))],
        vec![],
        vec![],
    );
    let dur3 = rw_phys.checkpoint_through(b3.hash).unwrap();
    assert_eq!(
        dur3.generation % 2,
        1,
        "snapshot should sit in odd slot 1 with slot 0 zeroed"
    );
    rw_phys.snapshot_to_file(&snap_path).unwrap();
    drop(rw_phys);

    // Clone the snapshot's bytes before activating a delta run on a scratch copy to synthesize
    // a genuine `.drun.manifest.pending` + `.drun.00000000.seg` targeting `snap_gen1.dat` at
    // `base_generation = dur3.generation + 1` while `snap_gen1.dat` itself has NOT flipped RootPage!
    let snap_bytes = fs::read(&snap_path).unwrap();
    assert!(
        snap_bytes[0..4096].iter().all(|&b| b == 0),
        "snapshot_to_file at odd generation leaves slot 0 all-zeroes"
    );
    let scratch_db =
        Database::open(Arc::new(PosixFileStore::open(&snap_path).unwrap()), cfg).unwrap();
    let b4 = apply_block(
        &scratch_db,
        b3,
        4,
        vec![(acct_hash(10), Some(make_account(10, 4, 1000)))],
        vec![],
        vec![],
    );
    let _ = scratch_db.checkpoint_through(b4.hash).unwrap();
    drop(scratch_db);
    // Restore original `snap_gen1.dat` bytes (pre-step-3 RootPage) and rename manifest -> pending.
    fs::write(&snap_path, &snap_bytes).unwrap();
    fs::rename(
        dir.path().join("snap_gen1.dat.drun.manifest"),
        dir.path().join("snap_gen1.dat.drun.manifest.pending"),
    )
    .unwrap();

    // RO must open cleanly at `b3` ignoring the uncommitted `.pending` activation.
    {
        let ro = Database::open_read_only(
            Arc::new(PosixFileStore::open_read_only(&snap_path).unwrap()),
            cfg,
        )
        .unwrap();
        assert_eq!(ro.durable_head().block, b3);
        assert_eq!(ro.durable_delta_run_count(), 0);
    }
    // RW must open cleanly at `b3` and clean up `.pending` + `.seg`.
    let rw_snap = Database::open(Arc::new(PosixFileStore::open(&snap_path).unwrap()), cfg).unwrap();
    assert_eq!(rw_snap.durable_head().block, b3);
    assert_eq!(rw_snap.durable_delta_run_count(), 0);
    assert!(
        !dir.path()
            .join("snap_gen1.dat.drun.manifest.pending")
            .exists()
    );
    assert!(!dir.path().join("snap_gen1.dat.drun.00000000.seg").exists());
}

#[test]
fn durable_delta_runs_relocate_backing_file_atomic_no_replace() {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("src.dat");
    let existing_path = dir.path().join("existing.dat");
    let dst_path = dir.path().join("dst.dat");
    fs::write(&existing_path, b"do-not-clobber").unwrap();

    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .cache_bytes(16 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);

    let store: Arc<dyn ethrexdb::io::PageStore> =
        Arc::new(PosixFileStore::create_new(&src_path).unwrap());
    let db = Database::create_v6(Arc::clone(&store), cfg, genesis).unwrap();
    let b1 = apply_block(
        &db,
        genesis,
        1,
        vec![(acct_hash(5), Some(make_account(5, 1, 500)))],
        vec![],
        vec![],
    );
    let _ = db.checkpoint_through(b1.hash).unwrap();
    assert_eq!(db.durable_delta_run_count(), 1);

    // Must refuse colliding with an existing file (atomic hard_link no-replace) and leave it intact.
    assert!(db.relocate_backing_file(existing_path.clone()).is_err());
    assert_eq!(fs::read(&existing_path).unwrap(), b"do-not-clobber");
    assert!(src_path.exists());

    // Must refuse targeting an owned delta-run sidecar name.
    assert!(
        db.relocate_backing_file(dir.path().join("src.dat.drun.manifest"))
            .is_err()
    );

    // Relocating to a fresh path succeeds, removes src, and updates the underlying PageStore path
    // so even reusing the exact same `Arc<PosixFileStore>` after drop writes future sidecars next
    // to `dst_path` (never under `src_path`).
    db.relocate_backing_file(dst_path.clone()).unwrap();
    assert!(!src_path.exists());
    assert!(dst_path.exists());
    drop(db);

    let db_reused = Database::open(Arc::clone(&store), cfg).unwrap();
    let b2 = apply_block(
        &db_reused,
        b1,
        2,
        vec![(acct_hash(6), Some(make_account(6, 2, 600)))],
        vec![],
        vec![],
    );
    let _ = db_reused.checkpoint_through(b2.hash).unwrap();
    assert!(dir.path().join("dst.dat.drun.manifest").exists());
    assert!(!dir.path().join("src.dat.drun.manifest").exists());

    // snapshot_to_file must refuse a destination with a lingering foreign manifest, a dangling
    // manifest symlink, or a terminal `.` directory-normalized path.
    let snap_dst = dir.path().join("snap_blocked.dat");
    fs::write(dir.path().join("snap_blocked.dat.drun.manifest"), b"stale").unwrap();
    assert!(db_reused.snapshot_to_file(&snap_dst).is_err());
    assert!(!snap_dst.exists());

    let snap_dot_path = dir.path().join("snap_dot.dat/.");
    assert!(db_reused.snapshot_to_file(&snap_dot_path).is_err());
    assert!(!dir.path().join("snap_dot.dat").exists());

    #[cfg(unix)]
    {
        let snap_sym = dir.path().join("snap_dangling.dat");
        std::os::unix::fs::symlink(
            &snap_sym,
            dir.path().join("snap_dangling.dat.drun.manifest"),
        )
        .unwrap();
        assert!(db_reused.snapshot_to_file(&snap_sym).is_err());
        assert!(!snap_sym.exists());

        // Public staged bulk-load entry point must also fail closed with AlreadyExists BEFORE
        // creating any staging file when a dangling `.drun.manifest` symlink sits at the target.
        let bulk_sym = dir.path().join("bulk_dangling.dat");
        std::os::unix::fs::symlink(
            &bulk_sym,
            dir.path().join("bulk_dangling.dat.drun.manifest"),
        )
        .unwrap();
        let bulk_err = ethrexdb::EthrexStateStore::bulk_load_v6_streaming_bounded_path(
            &bulk_sym,
            cfg,
            0,
            block_hash(0),
            None,
            ethrexdb::bulk::BulkConfig::default(),
            std::iter::empty::<std::result::Result<_, ethrexdb::bulk::BulkError>>(),
            |_| Ok(std::iter::empty()),
        )
        .err()
        .expect("staged bulk load must reject dangling manifest symlink");
        match bulk_err {
            ethrexdb::db::DbError::Io(ethrexdb::io::IoError::Os(e)) => {
                assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists);
            }
            other => panic!("expected AlreadyExists from staged bulk load, got {other:?}"),
        }
        assert!(!bulk_sym.exists());
        let any_staging = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().contains(".staging."));
        assert!(
            !any_staging,
            "staged bulk load must not create a staging file after preflight AlreadyExists"
        );
    }
    drop(db_reused);
    drop(store);

    let reopened = Database::open(Arc::new(PosixFileStore::open(&dst_path).unwrap()), cfg).unwrap();
    assert_eq!(reopened.durable_head().block, b2);
    assert_eq!(reopened.durable_delta_run_count(), 1);
}

/// A durable run stays in the ring and holds no block to drain, so a commit over the byte budget
/// with nothing else sealed is refused: waiting for a checkpoint would never end.
#[test]
fn a_commit_over_budget_does_not_wait_for_a_durable_run() {
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let block = |parent: BlockId, n: u64| FlatBlockUpdate {
        parent,
        block_number: n,
        block_hash: block_hash(n),
        accounts: vec![(acct_hash(1), Some(make_account(n as u8, n, n)))],
        storage: vec![(
            acct_hash(1),
            (0..50)
                .map(|i| (slot_hash(i), Some(U256::from(n + 1))))
                .collect(),
        )],
        wiped_storages: vec![],
    };
    let per_block = {
        let dir = tempfile::tempdir().unwrap();
        let store = PosixFileStore::create_new(dir.path().join("probe.dat")).unwrap();
        let db = Database::create_v6(Arc::new(store), Config::default(), genesis).unwrap();
        db.commit_flat_v2(block(genesis, 1)).unwrap();
        db.overlay_bytes_used()
    };
    // With a lag of 3 the budget runs out just as the window after the run is full.
    let cases = [
        (true, None),
        (false, None),
        (true, Some(3)),
        (false, Some(3)),
    ];
    for (async_checkpoint, lag) in cases {
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let store = PosixFileStore::create_new(dir.path().join("budget.dat")).unwrap();
            let mut cfg = Config::default()
                .async_checkpoint(async_checkpoint)
                .max_durable_delta_runs(4)
                .overlay_budget_bytes(per_block * 7 / 2);
            cfg.checkpoint_lag = lag;
            let db = Database::create_v6(Arc::new(store), cfg, genesis).unwrap();
            let mut parent = db.commit_flat_v2(block(genesis, 1)).unwrap().visible.block;
            db.checkpoint_through(parent.hash).unwrap();
            assert_eq!(db.durable_delta_run_count(), 1);
            let error = (2..10).find_map(|n| match db.commit_flat_v2(block(parent, n)) {
                Ok(receipt) => {
                    parent = receipt.visible.block;
                    None
                }
                Err(err) => Some((n, err)),
            });
            // Every block after the run can still be rolled back.
            assert_eq!(db.rollback(parent.number as usize - 1).unwrap().number, 1);
            done.send(error).unwrap();
        });
        let error = result
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the commit waits for a checkpoint that has nothing to do");
        assert!(
            matches!(
                error,
                Some((
                    n,
                    DbError::Ring(RingError::OverlayBudgetExceeded { .. })
                )) if n == 5
            ),
            "async {async_checkpoint}, lag {lag:?}: {error:?}"
        );
    }
}

/// With checkpoint pacing, the blocks after a durable run fill the batch, not the run itself.
#[test]
fn checkpoint_pacing_counts_only_the_blocks_after_a_durable_run() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .async_checkpoint(false)
        .checkpoint_lag(2)
        .checkpoint_batch_blocks(3)
        .max_durable_delta_runs(8);
    let store = PosixFileStore::create_new(dir.path().join("paced.dat")).unwrap();
    let db = Database::create_v6(Arc::new(store), cfg, genesis).unwrap();
    let mut parent = genesis;
    // Two blocks stay in the window, and a run is written for every three blocks before them.
    for (n, durable) in [0, 0, 0, 0, 3, 3, 3, 6, 6, 6, 9].into_iter().enumerate() {
        let n = n as u64 + 1;
        let account = (acct_hash(1), Some(make_account(n as u8, n, n)));
        parent = apply_block(&db, parent, n, vec![account], vec![], vec![]);
        assert_eq!(db.durable_head().block.number, durable, "after block {n}");
        assert_eq!(db.durable_delta_run_count() as u64, durable / 3);
        assert_eq!(db.overlay_pressure().active_layers as u64, n - durable);
    }
    // The sealed blocks are durable, and every block after them can be rolled back.
    assert_eq!(db.rollback(2).unwrap().number, 9);
    assert!(db.rollback(1).is_err());
}

/// The journal of an L2 node is pruned up to the older of the two root slots, so the slot that the
/// first run writes has to count as the block it holds.
#[test]
fn the_fallback_block_follows_the_root_slots_through_durable_runs() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let path = dir.path().join("fallback.dat");
    let open_cfg = |runs| {
        Config::default()
            .async_checkpoint(false)
            .auto_checkpoint(false)
            .max_durable_delta_runs(runs)
    };
    let store = PosixFileStore::create_new(&path).unwrap();
    let db = Database::create_v6(Arc::new(store), open_cfg(8), genesis).unwrap();
    let commit = |db: &Database, parent, n: u64| {
        let account = (acct_hash(1), Some(make_account(n as u8, n, n)));
        let block = apply_block(db, parent, n, vec![account], vec![], vec![]);
        db.checkpoint_through(block.hash).unwrap();
        block
    };
    let fallback = |db: &Database| db.durable_fallback_head().number;

    // Slots: genesis, then the run over genesis.
    let b1 = commit(&db, genesis, 1);
    let b2 = commit(&db, b1, 2);
    assert_eq!((db.durable_head().block, fallback(&db)), (b2, 0));
    // Slots: the run over genesis, then block 2.
    db.flush_durable_delta_runs().unwrap();
    assert_eq!((db.durable_head().block, fallback(&db)), (b2, 0));
    // Slots: block 2, then the run over block 2.
    let b3 = commit(&db, b2, 3);
    assert_eq!((db.durable_head().block, fallback(&db)), (b3, 2));
    // Slots: the run over block 2, then block 3.
    db.flush_durable_delta_runs().unwrap();
    assert_eq!((db.durable_head().block, fallback(&db)), (b3, 2));
    let b4 = commit(&db, b3, 4);
    assert_eq!((db.durable_head().block, fallback(&db)), (b4, 3));
    drop(db);

    // The pages say the same as the writer did.
    let store = PosixFileStore::open(&path).unwrap();
    let db = Database::open(Arc::new(store), open_cfg(8)).unwrap();
    assert_eq!((db.durable_head().block, fallback(&db)), (b4, 3));
}

/// The journal of an L2 node over a database that checkpoints into durable runs: pruning keeps what
/// the root slots do not hold, a rollback stops at the run, and a crash replays the rest.
#[test]
fn an_l2_journal_recovers_the_blocks_after_a_durable_run() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: block_hash(0),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::recommended_l2(8 * 1024 * 1024)
        .async_checkpoint(false)
        .auto_checkpoint(false)
        .max_durable_delta_runs(4);
    let updates = |n: u64| {
        let mut update = EthrexAccountUpdate::new([1; 20]);
        update.info = Some(make_account(0, n, n));
        update.added_storage.push((H256([2; 32]), U256::from(n)));
        [update]
    };
    let commit = |store: &EthrexStateStore, parent, n: u64| {
        let payload = n.to_le_bytes();
        let receipt =
            store.commit_l2_account_updates(parent, n, block_hash(n), &updates(n), &payload);
        receipt.unwrap().visible.block
    };

    let live = dir.path().join("live");
    fs::create_dir(&live).unwrap();
    let path = live.join("l2.dat");
    let file = PosixFileStore::create_new(&path).unwrap();
    let db = Database::create_v6(Arc::new(file), cfg, genesis).unwrap();
    let store = EthrexStateStore::new(Arc::new(db));
    store
        .attach_block_journal(&default_journal_path(&path))
        .unwrap();
    let b1 = commit(&store, genesis, 1);
    let b2 = commit(&store, b1, 2);
    store.checkpoint_through(b2.hash).unwrap();
    assert_eq!(store.database().durable_delta_run_count(), 1);
    let b3 = commit(&store, b2, 3);
    commit(&store, b3, 4);

    // Both root slots still hold genesis, so no block may leave the journal yet.
    assert_eq!(store.prune_block_journal().unwrap(), 0);
    // Block 2 is in the run: only the two blocks after it can be taken back.
    assert!(store.rollback_l2(3).is_err());
    assert_eq!(store.rollback_l2(1).unwrap(), b3);
    let b4 = commit(&store, b3, 4);

    // A crash here leaves the files as they are.
    let crashed = dir.path().join("crashed");
    fs::create_dir(&crashed).unwrap();
    for entry in fs::read_dir(&live).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), crashed.join(entry.file_name())).unwrap();
    }
    drop(store);

    let path = crashed.join("l2.dat");
    let file = PosixFileStore::open(&path).unwrap();
    let store = EthrexStateStore::new(Arc::new(Database::open(Arc::new(file), cfg).unwrap()));
    assert_eq!(store.database().head_block(), b2);
    store
        .attach_existing_block_journal(&default_journal_path(&path))
        .unwrap();
    let pending = store.pending_journal_blocks().unwrap();
    let blocks: Vec<_> = pending.iter().map(|entry| entry.block).collect();
    assert_eq!(blocks, [b3, b4]);
    let mut parent = b2;
    for block in blocks {
        let n = block.number;
        let receipt = store.apply_account_updates_v2(parent, n, block.hash, &updates(n));
        parent = receipt.unwrap().visible.block;
        assert_eq!(parent, block);
    }

    // The run becomes pages, and one more checkpoint takes genesis out of both root slots.
    store.database().flush_durable_delta_runs().unwrap();
    store.checkpoint_through(b4.hash).unwrap();
    assert_eq!(store.database().durable_fallback_head(), b2);
    assert_eq!(store.prune_block_journal().unwrap(), 2);
    assert!(store.pending_journal_blocks().unwrap().is_empty());
}
