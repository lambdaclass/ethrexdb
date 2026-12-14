#![forbid(unsafe_code)]

//! **Database-Side EL <-> `ethrexdb` Live Reorg Glue Reference Contract**
//! (`soundness/tests/el_reorg_glue_contract.rs`).
//!
//! Explicitly scoped as the **database-side reference controller contract** (full FCU / FullSync
//! orchestration lives in `lambdaclass/ethrex`, while this contract verifies `ethrexdb`'s exact
//! live reorg guarantees under every Mainnet block `26,622,155` failure mode):
//! 1. Strict child-height validation (`update.parent.number + 1 == update.block_number`) BEFORE
//!    rollback — malformed skipped (`+2`), repeated (`+0`), or regressing (`-1`) heights fail
//!    closed WITHOUT rolling back head!
//! 2. Full `BlockId` (`number`, `hash`, AND `state_root`) ancestor matching before rollback.
//! 3. Equal-height 1-block reorg (`26,622,155` class) verified against the 100% independent
//!    pure-Rust Yellow Paper MPT oracle + **exact RLP proof binding**.
//! 4. Multi-block reorg **CONCURRENTLY WITH AN IN-FLIGHT ASYNC CHECKPOINT** using the shared
//!    bounded-deadline RAII [`BlockingInterceptStore`].
//! 5. Cross-checkpoint stale-fork rejection **DURING an active in-flight checkpoint**.
//! 6. **Actual failed replacement commit** (`RingError::OverlayBudgetExceeded`) after rollback +
//!    clean retry + **REAL abrupt mid-reorg power-loss** via `crash_drop_all_unsynced()` (NO
//!    `shutdown()`!) right after `rollback(1)` before replacement commit!

use std::collections::BTreeMap;
use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, DbError, EMPTY_KECCAK_HASH,
    EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, InjectedFault, NibblePath,
    RingError, SlotHash, U256, keccak256, verify_mpt_proof,
};
use ethrexdb_soundness::blocking_store::BlockingInterceptStore;
use ethrexdb_soundness::yellow_paper::{
    compute_yellow_paper_state_root, encode_account_rlp, encode_storage_slot_rlp,
};

/// Database-side EL <-> `ethrexdb` reorg glue reference controller:
/// - Validates `update.parent.number + 1 == update.block_number` BEFORE any rollback,
/// - Matches FULL `BlockId` (`number`, `hash`, AND `state_root`) before `O(1)` rollback,
/// - Keeps `canonical_chain` consistent even if the replacement `commit_flat_v2` fails!
struct DbSideReorgGlueController {
    canonical_chain: Vec<BlockId>,
    /// Historical and current durable blocks recorded in `WorkerCoord::durable_blocks`, tracked
    /// across promotions so a candidate child can NEVER alias a previously checkpointed ancestor's
    /// hash (which would make `begin_read(At::BlockHash)` and `checkpoint_through(hash)` disagree).
    seen_durable_blocks: BTreeMap<H256, BlockId>,
}

impl DbSideReorgGlueController {
    fn new(db: &Database) -> Self {
        let mut s = Self {
            canonical_chain: Vec::new(),
            seen_durable_blocks: BTreeMap::new(),
        };
        s.reconcile_from_db(db);
        s
    }

    /// Reconcile `canonical_chain` authoritatively from ONE pinned `ReadSnapshot::ring_snapshot_info()`
    /// so even post-publication commit errors (where an overlay became visible in the ring before a
    /// synchronous auto-checkpoint returned `Err`) NEVER cause controller/DB divergence!
    fn reconcile_from_db(&mut self, db: &Database) {
        self.reconcile_from_db_after_commit(db, None);
    }

    /// Reconcile after an attempted `commit_flat_v2`, optionally supplying `(parent, child_number,
    /// child_hash)` so that when synchronous `checkpoint_lag(0)` batch-promotes both previously
    /// uncheckpointed overlays AND the newly published child itself into `durable` in a single
    /// step, EVERY intermediate promoted block in `self.canonical_chain[..=p_idx]` is recorded in
    /// `self.seen_durable_blocks` before `self.canonical_chain` is replaced!
    fn reconcile_from_db_after_commit(
        &mut self,
        db: &Database,
        pending_child: Option<(BlockId, u64, H256)>,
    ) {
        for (hash, blk) in db.soundness_durable_history() {
            self.seen_durable_blocks.entry(hash).or_insert(blk);
        }
        let snap = db.begin_read(At::Head).unwrap();
        let (_, durable, _, _, _, ring_chain, _) = snap.ring_snapshot_info();
        if let Some(d_idx) = self.canonical_chain.iter().position(|b| *b == durable) {
            for &b in &self.canonical_chain[..=d_idx] {
                self.seen_durable_blocks.entry(b.hash).or_insert(b);
            }
        } else if let Some((parent, child_num, child_hash)) = pending_child
            && durable.number == child_num
            && durable.hash == child_hash
            && let Some(p_idx) = self.canonical_chain.iter().position(|b| *b == parent)
        {
            for &b in &self.canonical_chain[..=p_idx] {
                self.seen_durable_blocks.entry(b.hash).or_insert(b);
            }
        }
        self.seen_durable_blocks
            .entry(durable.hash)
            .or_insert(durable);
        self.canonical_chain.clear();
        self.canonical_chain.push(durable);
        for (_, blk) in ring_chain {
            self.canonical_chain.push(blk);
        }
    }

    fn apply_block(
        &mut self,
        db: &Database,
        update: FlatBlockUpdate,
    ) -> ethrexdb::Result<(usize, BlockId)> {
        self.reconcile_from_db(db);
        let head = *self.canonical_chain.last().unwrap();

        // Fail closed BEFORE any rollback if child height is not strictly `parent.number + 1`!
        if update.parent.number.checked_add(1) != Some(update.block_number) {
            return Err(DbError::ParentMismatch {
                expected: Box::new(head),
                got: Box::new(update.parent),
            });
        }

        // Fail closed BEFORE any `rollback()` or `commit_flat_v2()` if the candidate child
        // reuses ANY historical durable block hash OR any hash in the retained canonical prefix
        // (durable + retained overlays up through `update.parent`)! Prevents hash-resolution
        // aliasing between `begin_read(At::BlockHash)` and `checkpoint_through(hash)`.
        if let Some(&dup) = self.seen_durable_blocks.get(&update.block_hash) {
            return Err(DbError::ParentMismatch {
                expected: Box::new(head),
                got: Box::new(dup),
            });
        }
        let anc_pos = self.canonical_chain.iter().position(|b| *b == update.parent);
        if let Some(pos) = anc_pos
            && let Some(&dup) = self.canonical_chain[..=pos]
                .iter()
                .find(|b| b.hash == update.block_hash)
        {
            return Err(DbError::ParentMismatch {
                expected: Box::new(head),
                got: Box::new(dup),
            });
        }

        let rolled_back = if head == update.parent {
            0
        } else if let Some(anc_pos) = anc_pos {
            let depth = self.canonical_chain.len() - 1 - anc_pos;
            let new_head = db.rollback(depth)?;
            assert_eq!(new_head, update.parent);
            self.canonical_chain.truncate(anc_pos + 1);
            depth
        } else {
            let res = db.commit_flat_v2(update).map(|r| (0, r.visible.block));
            self.reconcile_from_db(db);
            return res;
        };

        let pending_child = (update.parent, update.block_number, update.block_hash);
        let res = db.commit_flat_v2(update);
        self.reconcile_from_db_after_commit(db, Some(pending_child));
        let receipt = res?;
        Ok((rolled_back, receipt.visible.block))
    }
}

#[test]
fn el_reorg_glue_equal_height_bound_proofs_malformed_heights_and_abrupt_crash() {
    let raw_store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 26_622_153,
        hash: keccak256(b"mainnet-26622153"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .ring_capacity(16)
        .overlay_budget_bytes(32 * 1024) // Enough for normal blocks; fails oversized replacement!
        .auto_checkpoint(false)
        .async_checkpoint(false)
        .cache_bytes(4 * 1024 * 1024);

    let db = Database::create_v6(raw_store.clone(), cfg, genesis).unwrap();
    let mut glue = DbSideReorgGlueController::new(&db);

    let acct_a = AccountHash(keccak256(b"glue-acct-a"));
    let slot_0 = SlotHash(keccak256(b"glue-slot-0"));
    let mut oracle_accts: BTreeMap<AccountHash, AccountState> = BTreeMap::new();
    let mut oracle_slots: BTreeMap<(AccountHash, SlotHash), U256> = BTreeMap::new();

    // Durable Block 26,622,154 + `.lidx` attached
    let st_a1 = AccountState {
        nonce: 1,
        balance: U256::from_u64(10_000),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    oracle_accts.insert(acct_a, st_a1);
    oracle_slots.insert((acct_a, slot_0), U256::from_u64(42));
    let (_, b_154) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: genesis,
                block_number: 26_622_154,
                block_hash: keccak256(b"mainnet-26622154"),
                accounts: vec![(acct_a, Some(st_a1))],
                storage: vec![(acct_a, vec![(slot_0, Some(U256::from_u64(42)))])],
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    db.checkpoint_through(b_154.hash).unwrap();
    db.build_leaf_directory().unwrap();

    // Commit Fork A (#26,622,155_A)
    let mut st_a_fork_a = st_a1;
    st_a_fork_a.balance = U256::from_u64(11_111);
    let (_, b_155_a) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b_154,
                block_number: 26_622_155,
                block_hash: keccak256(b"0x6bc8cbfe-fork-A"),
                accounts: vec![(acct_a, Some(st_a_fork_a))],
                storage: vec![(acct_a, vec![(slot_0, Some(U256::from_u64(111)))])],
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    let pinned_fork_a = db.begin_read(At::BlockHash(b_155_a.hash)).unwrap();

    // 1. Malformed parent & child-height rejections (MUST fail closed WITHOUT rolling back head!):
    //    Test skipped (+2), repeated (+0), and regressing (-1) child heights against BOTH current
    //    head (`b_155_a`) AND retained ancestor (`b_154`), plus forged `parent.state_root` / `parent.hash`!
    {
        for (parent, bad_child_num, tag) in [
            (b_155_a, b_155_a.number + 2, "head-skipped-+2"),
            (b_155_a, b_155_a.number, "head-repeated-+0"),
            (b_155_a, b_155_a.number - 1, "head-regressing--1"),
            (b_154, b_154.number + 2, "ancestor-skipped-+2"),
            (b_154, b_154.number, "ancestor-repeated-+0"),
            (b_154, b_154.number - 1, "ancestor-regressing--1"),
        ] {
            let err = glue
                .apply_block(
                    &db,
                    FlatBlockUpdate {
                        parent,
                        block_number: bad_child_num,
                        block_hash: keccak256(tag.as_bytes()),
                        accounts: Vec::new(),
                        storage: Vec::new(),
                        wiped_storages: Vec::new(),
                    },
                )
                .unwrap_err();
            assert!(
                matches!(err, DbError::ParentMismatch { .. }),
                "expected ParentMismatch for malformed child height ({tag}), got {err:?}"
            );
            assert_eq!(
                db.head_block(),
                b_155_a,
                "malformed child height ({tag}) MUST NOT roll back head!"
            );
        }

        let mut wrong_sr = b_154;
        wrong_sr.state_root.0[0] ^= 0xFF;
        assert!(matches!(
            glue.apply_block(
                &db,
                FlatBlockUpdate {
                    parent: wrong_sr,
                    block_number: 26_622_155,
                    block_hash: keccak256(b"bad-sr-fork"),
                    accounts: Vec::new(),
                    storage: Vec::new(),
                    wiped_storages: Vec::new(),
                }
            ),
            Err(DbError::ParentMismatch { .. })
        ));
        assert_eq!(db.head_block(), b_155_a);

        let mut wrong_hash = b_154;
        wrong_hash.hash.0[0] ^= 0x01;
        assert!(matches!(
            glue.apply_block(
                &db,
                FlatBlockUpdate {
                    parent: wrong_hash,
                    block_number: 26_622_155,
                    block_hash: keccak256(b"bad-hash-fork"),
                    accounts: Vec::new(),
                    storage: Vec::new(),
                    wiped_storages: Vec::new(),
                }
            ),
            Err(DbError::ParentMismatch { .. })
        ));
        assert_eq!(db.head_block(), b_155_a);
    }

    // 2. Equal-height 1-block reorg to Fork B (#26,622,155_B)!
    let mut st_a_fork_b = st_a1;
    st_a_fork_b.balance = U256::from_u64(22_222);
    oracle_accts.insert(acct_a, st_a_fork_b);
    oracle_slots.insert((acct_a, slot_0), U256::from_u64(222));
    let (rb_depth, b_155_b) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b_154,
                block_number: 26_622_155,
                block_hash: keccak256(b"0x33ba15fa-fork-B"),
                accounts: vec![(acct_a, Some(st_a_fork_b))],
                storage: vec![(acct_a, vec![(slot_0, Some(U256::from_u64(222)))])],
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(rb_depth, 1);

    // Independent pure-Rust Yellow Paper state_root + BOUND RLP account & storage proofs!
    let (exp_sr, exp_sroots) = compute_yellow_paper_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(b_155_b.state_root, exp_sr);
    let mut exp_acct_b = st_a_fork_b;
    exp_acct_b.storage_root = exp_sroots[&acct_a];

    let head_snap = db.begin_read(At::Head).unwrap();
    let proof = head_snap.get_proof_v6(acct_a, &[slot_0]).unwrap();
    let auth_acct_rlp = verify_mpt_proof(
        b_155_b.state_root,
        &NibblePath::from_account(acct_a),
        &proof.account_proof,
    )
    .unwrap()
    .expect("authenticated account inclusion");
    assert_eq!(
        auth_acct_rlp,
        encode_account_rlp(&exp_acct_b),
        "authenticated account RLP must match independent Yellow Paper account encoding!"
    );
    let auth_slot_rlp = verify_mpt_proof(
        exp_acct_b.storage_root,
        &NibblePath::from_h256(&slot_0.0),
        &proof.storage_proofs[0].proof,
    )
    .unwrap()
    .expect("authenticated storage inclusion");
    assert_eq!(
        auth_slot_rlp,
        encode_storage_slot_rlp(U256::from_u64(222)),
        "authenticated storage slot RLP must equal exact RLP(222)!"
    );

    assert_eq!(
        pinned_fork_a.account(acct_a).unwrap().unwrap().balance,
        U256::from_u64(11_111)
    );
    drop(pinned_fork_a);
    drop(head_snap);

    // 2b. Duplicate block-hash rejection BEFORE rollback/commit (durable-hash & retained-overlay-hash
    //     reuse on both direct extension AND reorg replacement must fail closed and preserve head!).
    let (rb_156, b_156_b) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b_155_b,
                block_number: 26_622_156,
                block_hash: keccak256(b"0x33ba15fa-fork-B-156"),
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(rb_156, 0);
    assert_eq!(db.head_block(), b_156_b);

    for (label, parent, number, dup_hash) in [
        ("direct-ext-reuses-historical-durable-hash", b_156_b, 26_622_157, genesis.hash),
        ("direct-ext-reuses-durable-hash", b_156_b, 26_622_157, b_154.hash),
        ("direct-ext-reuses-overlay-hash", b_156_b, 26_622_157, b_155_b.hash),
        ("reorg-reuses-historical-durable-hash", b_154, 26_622_155, genesis.hash),
        ("reorg-reuses-durable-hash", b_154, 26_622_155, b_154.hash),
        ("reorg-reuses-retained-overlay-hash", b_155_b, 26_622_156, b_155_b.hash),
    ] {
        let dup_err = glue
            .apply_block(
                &db,
                FlatBlockUpdate {
                    parent,
                    block_number: number,
                    block_hash: dup_hash,
                    accounts: Vec::new(),
                    storage: Vec::new(),
                    wiped_storages: Vec::new(),
                },
            )
            .unwrap_err();
        assert!(
            matches!(dup_err, DbError::ParentMismatch { .. }),
            "{label}: expected ParentMismatch on duplicate hash, got {dup_err:?}"
        );
        assert_eq!(
            db.head_block(),
            b_156_b,
            "{label}: rejecting duplicate hash MUST NOT roll back or mutate original head!"
        );
    }

    // 3. ACTUAL failed replacement commit after rollback (`RingError::OverlayBudgetExceeded`),
    //    followed by clean recovery retry!
    let oversized_accts: Vec<(AccountHash, Option<AccountState>)> = (0u64..800)
        .map(|i| {
            (
                AccountHash(keccak256(&format!("oversized-repl-{i}").into_bytes())),
                Some(AccountState {
                    nonce: i,
                    balance: U256::from_u64(i + 1),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                }),
            )
        })
        .collect();
    let repl_err = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b_154,
                block_number: 26_622_155,
                block_hash: keccak256(b"fork-C-oversized-fails"),
                accounts: oversized_accts,
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap_err();
    assert!(
        matches!(repl_err, DbError::Ring(RingError::OverlayBudgetExceeded { .. })),
        "expected RingError::OverlayBudgetExceeded on oversized replacement commit, got {repl_err:?}"
    );
    // DB & controller cleanly sit at rolled-back ancestor `b_154`!
    assert_eq!(db.head_block(), b_154);

    // Retry valid replacement Fork C (#26,622,155_C) cleanly from `b_154`!
    let mut st_a_fork_c = st_a1;
    st_a_fork_c.balance = U256::from_u64(33_333);
    let (retry_rb, b_155_c) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b_154,
                block_number: 26_622_155,
                block_hash: keccak256(b"fork-C-retry-ok"),
                accounts: vec![(acct_a, Some(st_a_fork_c))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(retry_rb, 0);
    assert_eq!(db.head_block(), b_155_c);

    // 4. REAL abrupt power-loss interruption right after `rollback(1)` (NO `shutdown()`!)
    //    before replacement commit!
    assert_eq!(db.rollback(1).unwrap(), b_154);
    let crashed_store = Arc::new(raw_store.crash_drop_all_unsynced());
    let reopened = Database::open(crashed_store, cfg).unwrap();
    assert_eq!(reopened.head_block(), b_154);
    assert_eq!(reopened.verify_inline_merkle_v2().unwrap(), b_154.state_root);
    reopened.audit_allocator().unwrap();
    reopened.shutdown().unwrap();
    db.shutdown().unwrap();
}

#[test]
fn el_reorg_glue_concurrent_in_flight_async_checkpoint_and_cross_floor_rejection() {
    let raw_store = Arc::new(FaultInjectingMemoryStore::new());
    let blocking_store = Arc::new(BlockingInterceptStore::new(raw_store));

    let genesis = BlockId {
        number: 100,
        hash: keccak256(b"inflight-reorg-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .ring_capacity(16)
        .auto_checkpoint(true)
        .async_checkpoint(true)
        .checkpoint_lag(2) // Committing block #3 auto-seals block #1 and wakes CheckpointActor!
        .cache_bytes(2 * 1024 * 1024);

    let db = Database::create_v6(blocking_store.clone(), cfg, genesis).unwrap();
    let mut glue = DbSideReorgGlueController::new(&db);

    let acct = AccountHash(keccak256(b"inflight-acct"));
    let make_acct = |nonce: u64, bal: u64| AccountState {
        nonce,
        balance: U256::from_u64(bal),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    let (_, b101) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: genesis,
                block_number: 101,
                block_hash: keccak256(b"blk-101"),
                accounts: vec![(acct, Some(make_acct(1, 101)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    let (_, b102_a) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b101,
                block_number: 102,
                block_hash: keccak256(b"blk-102-A"),
                accounts: vec![(acct, Some(make_acct(2, 102)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();

    // Arm bounded-deadline RAII pause on CheckpointActor's non-root `write_pages`!
    let ep = blocking_store.arm_next_write_pause();
    let (_, _b103_a) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b102_a,
                block_number: 103,
                block_hash: keccak256(b"blk-103-A"),
                accounts: vec![(acct, Some(make_acct(3, 103)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();

    // RAII `pause_guard` guarantees CheckpointActor is ALWAYS released even on assertion panic!
    let pause_guard = blocking_store.wait_until_ckpt_paused(ep);

    // WHILE CheckpointActor is IN-FLIGHT:
    //   (a) Rollback depth 3 (past sealed #101) -> MUST fail closed (`BeyondRollbackFloor`)!
    assert!(matches!(
        db.rollback(3),
        Err(DbError::Ring(RingError::BeyondRollbackFloor { .. }))
    ));
    //   (b) Cross-checkpoint stale-fork anchored at `genesis` -> MUST fail closed!
    assert!(matches!(
        glue.apply_block(
            &db,
            FlatBlockUpdate {
                parent: genesis,
                block_number: 101,
                block_hash: keccak256(b"blk-101-stale-fork"),
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            }
        ),
        Err(DbError::Ring(RingError::BeyondRollbackFloor { .. }))
    ));

    //   (c) Multi-block depth-2 rollback of unsealed (#102_A, #103_A) back to sealed #101,
    //       and commit competing Fork C (#102_C) WHILE CheckpointActor is STILL IN-FLIGHT!
    let (rb_depth, b102_c) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b101,
                block_number: 102,
                block_hash: keccak256(b"blk-102-C"),
                accounts: vec![(acct, Some(make_acct(2, 999_102)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(rb_depth, 2, "expected depth-2 rollback during in-flight checkpoint!");

    // Release CheckpointActor -> completes flush of #101 & atomically rebases #102_C!
    pause_guard.release();
    db.wait_idle().unwrap();

    assert_eq!(db.durable_head().block, b101);
    assert_eq!(
        db.head_block(),
        b102_c,
        "Async CheckpointActor rebase MUST preserve Fork C (#102_C) and NEVER resurrect rolled-back Fork A!"
    );
    let snap = db.begin_read(At::Head).unwrap();
    assert_eq!(snap.account(acct).unwrap().unwrap().balance, U256::from_u64(999_102));
    drop(snap);

    db.checkpoint_through(b102_c.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), b102_c.state_root);
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();
    blocking_store.assert_no_timeout();
}

#[test]
fn el_reorg_glue_reconciles_after_post_publication_sync_checkpoint_failure() {
    // Exercises an AMBIGUOUS POST-PUBLICATION COMMIT ERROR:
    //   `auto_checkpoint(true)` + `async_checkpoint(false)` + `checkpoint_lag(1)`:
    //   1. Commit #1 (ring=[#1], floor=0).
    //   2. Arm a transient Barrier-1 write failure on `FaultInjectingMemoryStore` and commit #2_A:
    //      - `commit_flat_v2` PUBLISHES #2_A into the ring (auto-sealing #1) and THEN fails
    //        synchronously during Barrier-1 of `#1`'s checkpoint, returning `Err(DbError::Io)`!
    //      - `DbSideReorgGlueController` reconciles directly from `ring_snapshot_info()`, so it
    //        knows `#2_A` is live on top of sealed `#1`!
    //   3. Apply competing Fork B (`#2_B`, parent `#1`): controller rolls back unsealed `#2_A`
    //      (depth 1!), commits `#2_B`, and retries/completes `#1`'s durable checkpoint cleanly!
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let genesis = BlockId {
        number: 500,
        hash: keccak256(b"post-pub-err-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg = Config::default()
        .ring_capacity(8)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(1)
        .cache_bytes(1024 * 1024);
    let db = Database::create_v6(store.clone(), cfg, genesis).unwrap();
    let mut glue = DbSideReorgGlueController::new(&db);

    let acct = AccountHash(keccak256(b"post-pub-acct"));
    let make_acct = |nonce: u64, bal: u64| AccountState {
        nonce,
        balance: U256::from_u64(bal),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };

    let (rb1, b501) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: genesis,
                block_number: 501,
                block_hash: keccak256(b"post-pub-501"),
                accounts: vec![(acct, Some(make_acct(1, 501)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(rb1, 0);

    // Inject transient Barrier-1 write fault BEFORE committing #502_A (which publishes #502_A,
    // auto-seals #501, and then fails during #501's synchronous Barrier-1 write!).
    store.push_write_fault(Some(InjectedFault::IoError(
        "transient-barrier-1-write-fail".into(),
    )));
    let b502_a_hash = keccak256(b"post-pub-502-A");
    let err = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b501,
                block_number: 502,
                block_hash: b502_a_hash,
                accounts: vec![(acct, Some(make_acct(2, 502_111)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap_err();
    assert!(
        matches!(err, DbError::Io(_)),
        "expected transient DbError::Io from Barrier-1 sync checkpoint failure, got {err:?}"
    );
    // Overlay #502_A WAS published into the ring before the synchronous checkpoint failed!
    assert_eq!(db.head_block().hash, b502_a_hash);
    assert_eq!(glue.canonical_chain.last().unwrap().hash, b502_a_hash);

    // Now apply competing Fork B (#502_B anchored at sealed #501):
    // Reconciled controller rolls back unsealed #502_A (depth=1), commits #502_B, and finishes #501!
    let (rb_b, b502_b) = glue
        .apply_block(
            &db,
            FlatBlockUpdate {
                parent: b501,
                block_number: 502,
                block_hash: keccak256(b"post-pub-502-B"),
                accounts: vec![(acct, Some(make_acct(2, 502_999)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(
        rb_b, 1,
        "reconciled controller MUST roll back published-before-error #502_A!"
    );
    assert_eq!(db.head_block(), b502_b);
    assert_eq!(db.durable_head().block, b501);
    assert_eq!(
        db.begin_read(At::Head)
            .unwrap()
            .account(acct)
            .unwrap()
            .unwrap()
            .balance,
        U256::from_u64(502_999)
    );

    db.checkpoint_through(b502_b.hash).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), b502_b.state_root);
    db.audit_allocator().unwrap();
    db.shutdown().unwrap();

    // Audit #36 P2-1 regression: `checkpoint_lag(0)` + transient Barrier-1 sync checkpoint failure
    // on block A (leaves A published in ring) + child B batch-promoting BOTH A and B to durable!
    // Controller MUST retain intermediate promoted `A.hash` in `seen_durable_blocks` and reject
    // any subsequent child reusing `A.hash` BEFORE rollback or commit!
    let store0 = Arc::new(FaultInjectingMemoryStore::new());
    let genesis0 = BlockId {
        number: 600,
        hash: keccak256(b"lag0-batch-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let cfg0 = Config::default()
        .ring_capacity(8)
        .auto_checkpoint(true)
        .async_checkpoint(false)
        .checkpoint_lag(0)
        .cache_bytes(1024 * 1024);
    let db0 = Database::create_v6(store0.clone(), cfg0, genesis0).unwrap();
    let mut glue0 = DbSideReorgGlueController::new(&db0);

    // 1. Transient Barrier-1 failure on block A leaves A published in ring (`[genesis0, A]`).
    store0.push_write_fault(Some(InjectedFault::IoError(
        "lag0-transient-barrier1-on-A".into(),
    )));
    let hash_a = keccak256(b"lag0-batch-blk-A");
    let err_a = glue0
        .apply_block(
            &db0,
            FlatBlockUpdate {
                parent: genesis0,
                block_number: 601,
                block_hash: hash_a,
                accounts: vec![(acct, Some(make_acct(1, 601)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap_err();
    assert!(matches!(err_a, DbError::Io(_)));
    let blk_a = db0.head_block();
    assert_eq!(blk_a.hash, hash_a);
    assert_eq!(db0.durable_head().block, genesis0);

    // 2. Commit child B -> synchronously batch-checkpoints BOTH A and B (`durable == B, ring == []`)!
    let (rb_b0, blk_b) = glue0
        .apply_block(
            &db0,
            FlatBlockUpdate {
                parent: blk_a,
                block_number: 602,
                block_hash: keccak256(b"lag0-batch-blk-B"),
                accounts: vec![(acct, Some(make_acct(2, 602)))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(rb_b0, 0);
    assert_eq!(db0.durable_head().block, blk_b);
    assert_eq!(db0.head_block(), blk_b);

    // 3. Reusing intermediate batch-promoted `A.hash` MUST be rejected BEFORE any mutation!
    let dup_a_err = glue0
        .apply_block(
            &db0,
            FlatBlockUpdate {
                parent: blk_b,
                block_number: 603,
                block_hash: hash_a,
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            },
        )
        .unwrap_err();
    assert!(
        matches!(dup_a_err, DbError::ParentMismatch { .. }),
        "expected ParentMismatch when reusing intermediate batch-promoted block A hash, got {dup_a_err:?}"
    );
    assert_eq!(db0.head_block(), blk_b);

    // 4. Audit #37 P2-2 regression: Recreate a brand-new controller on the SAME live `db0`
    //    instance WITHOUT reopening the database! Must still seed authoritative durable history
    //    from `WorkerCoord::durable_blocks` and reject reusing historical durable `A.hash` OR
    //    `genesis0.hash`!
    let mut recreated_glue = DbSideReorgGlueController::new(&db0);
    for (label, dup_hash) in [
        ("recreated-controller-reuses-historical-A", hash_a),
        ("recreated-controller-reuses-historical-genesis", genesis0.hash),
    ] {
        let err = recreated_glue
            .apply_block(
                &db0,
                FlatBlockUpdate {
                    parent: blk_b,
                    block_number: 603,
                    block_hash: dup_hash,
                    accounts: Vec::new(),
                    storage: Vec::new(),
                    wiped_storages: Vec::new(),
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, DbError::ParentMismatch { .. }),
            "{label}: recreated controller MUST reject historical durable hash, got {err:?}"
        );
        assert_eq!(db0.head_block(), blk_b);
    }
    db0.shutdown().unwrap();
}
