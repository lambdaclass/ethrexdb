#![forbid(unsafe_code)]

//! P0 Jepsen-Style Multi-Writer, Competing-Fork & Crash-Restart Linearizability Suite for Format v6.
//!
//! Covers the `soundness/ROADMAP.md` P0 Jepsen linearizability milestone:
//! 1. Records rich concurrent multi-client histories (`op_id`, `client_id`, `incarnation`,
//!    `invoke_ts`, `return_ts`, full `parent` & result `BlockId`, observed storage values,
//!    durable checkpoint receipts, and definite `Ok` / `Fail` vs `Indeterminate` outcomes).
//! 2. Validates histories with a general Wing-Gong-Liu (WGL) backtracking linearizability checker
//!    with state memoization respecting strict real-time partial order (`a.return_ts < b.invoke_ts`),
//!    competing writers, pinned snapshot readers, reorgs, indeterminate fault completions, and
//!    crash-restart incarnation transitions (permitting lost volatile overlays while requiring
//!    every acknowledged durable prefix to survive).
//! 3. Proves the checker rejects all 4 mandatory negative control histories:
//!    - N1: Lost acknowledged durable commit across crash/restart,
//!    - N2: Commit accepted on the wrong parent,
//!    - N3: Stale storage slot observed after wipe + recreate,
//!    - N4: Reader observing overlapping forks or real-time inversion.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, InjectedFault, ReadSnapshot, SlotHash, U256,
    keccak256,
};
use ethrexdb_soundness::yellow_paper::compute_yellow_paper_state_root;

fn contract() -> AccountHash {
    AccountHash(keccak256(b"jepsen-v6-contract"))
}

fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&[b"jepsen-v6-slot".as_slice(), &i.to_be_bytes()].concat()))
}

const PROBE_SLOTS: [u64; 3] = [0, 1, 2];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObservedView {
    block: BlockId,
    slots: [Option<U256>; 3],
}

impl ObservedView {
    fn from_snapshot(snap: &ReadSnapshot) -> Self {
        let a = contract();
        Self {
            block: snap.block(),
            slots: PROBE_SLOTS.map(|i| snap.storage(a, slot(i)).unwrap()),
        }
    }

    fn from_logical(b: &LogicalBlock) -> Self {
        Self {
            block: b.block,
            slots: b.slots,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LogicalBlock {
    block: BlockId,
    slots: [Option<U256>; 3],
}

impl LogicalBlock {
    fn genesis() -> Self {
        Self {
            block: BlockId {
                number: 0,
                hash: keccak256(b"jepsen-v6-genesis"),
                state_root: EMPTY_TRIE_HASH,
            },
            slots: [None, None, None],
        }
    }

    fn next_commit(
        &self,
        tag: &str,
        wipe: bool,
        writes: &[(usize, Option<u64>)],
    ) -> (Self, FlatBlockUpdate) {
        let a = contract();
        let mut slots = if wipe { [None, None, None] } else { self.slots };
        let mut slot_deltas = Vec::with_capacity(writes.len());
        for &(idx, val_opt) in writes {
            match val_opt {
                Some(v) if v != 0 => {
                    let u = U256::from_u64(v);
                    slots[idx] = Some(u);
                    slot_deltas.push((slot(PROBE_SLOTS[idx]), Some(u)));
                }
                _ => {
                    slots[idx] = None;
                    slot_deltas.push((slot(PROBE_SLOTS[idx]), None));
                }
            }
        }
        let next_num = self.block.number + 1;
        let state = AccountState {
            nonce: next_num,
            balance: U256::from_u64(next_num * 100 + 1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let mut accts = BTreeMap::new();
        accts.insert(a, state);
        let mut flat_slots = BTreeMap::new();
        for (i, val) in slots.iter().enumerate() {
            if let Some(v) = *val {
                flat_slots.insert((a, slot(PROBE_SLOTS[i])), v);
            }
        }
        let (root, _) = compute_yellow_paper_state_root(&accts, &flat_slots);
        let hash = keccak256(
            &[
                tag.as_bytes(),
                &next_num.to_le_bytes(),
                self.block.hash.as_bytes(),
            ]
            .concat(),
        );
        let block = BlockId {
            number: next_num,
            hash,
            state_root: root,
        };
        let update = FlatBlockUpdate {
            parent: self.block,
            block_number: next_num,
            block_hash: hash,
            accounts: vec![(a, Some(state))],
            storage: vec![(a, slot_deltas)],
            wiped_storages: if wipe { vec![a] } else { Vec::new() },
        };
        (Self { block, slots }, update)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum OpAction {
    Commit {
        parent: BlockId,
        result: LogicalBlock,
    },
    RollbackIfHead {
        target_head: BlockId,
    },
    Checkpoint {
        target_hash: H256,
    },
    ReadHead,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum OpOutcome {
    CommitOk(BlockId),
    CommitRejected,
    RollbackDone(bool),
    CheckpointOk(BlockId),
    CheckpointRejected,
    ReadOk(ObservedView),
    /// Operation experienced an I/O fault or timeout: it MAY or MAY NOT have taken effect.
    Indeterminate,
}

#[derive(Clone, Debug)]
struct HistoryEvent {
    #[allow(dead_code)]
    op_id: usize,
    #[allow(dead_code)]
    client_id: usize,
    #[allow(dead_code)]
    incarnation: usize,
    invoke_ts: usize,
    return_ts: usize,
    action: OpAction,
    outcome: OpOutcome,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SpecState {
    chain: Vec<LogicalBlock>,
    durable_idx: usize,
}

impl SpecState {
    fn from_durable(b: LogicalBlock) -> Self {
        Self {
            chain: vec![b],
            durable_idx: 0,
        }
    }

    fn head(&self) -> &LogicalBlock {
        self.chain.last().unwrap()
    }

    /// Return all legal next states if `ev` linearizes right now from `self`.
    fn step(&self, ev: &HistoryEvent) -> Vec<SpecState> {
        let mut out = Vec::new();
        match (&ev.action, &ev.outcome) {
            (OpAction::Commit { parent, result }, OpOutcome::CommitOk(got_block)) => {
                if self.head().block == *parent && result.block == *got_block {
                    let mut next = self.clone();
                    next.chain.push(result.clone());
                    out.push(next);
                }
            }
            (OpAction::Commit { parent, .. }, OpOutcome::CommitRejected) => {
                if self.head().block != *parent {
                    out.push(self.clone());
                }
            }
            (OpAction::Commit { parent, result }, OpOutcome::Indeterminate) => {
                // Branch A: never took effect.
                out.push(self.clone());
                // Branch B: took effect if parent matched.
                if self.head().block == *parent {
                    let mut next = self.clone();
                    next.chain.push(result.clone());
                    out.push(next);
                }
            }
            (OpAction::RollbackIfHead { target_head }, OpOutcome::RollbackDone(did_rb)) => {
                if *did_rb {
                    if self.chain.len() > self.durable_idx + 1 && self.head().block == *target_head
                    {
                        let mut next = self.clone();
                        next.chain.pop();
                        out.push(next);
                    }
                } else if self.head().block != *target_head
                    || self.chain.len() <= self.durable_idx + 1
                {
                    out.push(self.clone());
                }
            }
            (OpAction::RollbackIfHead { target_head }, OpOutcome::Indeterminate) => {
                out.push(self.clone());
                if self.chain.len() > self.durable_idx + 1 && self.head().block == *target_head {
                    let mut next = self.clone();
                    next.chain.pop();
                    out.push(next);
                }
            }
            (OpAction::Checkpoint { target_hash }, OpOutcome::CheckpointOk(dur_block)) => {
                if let Some(pos) = self.chain.iter().position(|b| b.block.hash == *target_hash)
                    && self.chain[pos].block == *dur_block
                {
                    let mut next = self.clone();
                    next.durable_idx = next.durable_idx.max(pos);
                    out.push(next);
                }
            }
            (OpAction::Checkpoint { .. }, OpOutcome::CheckpointRejected) => {
                // Pre-publication rejection leaves durable head unchanged.
                out.push(self.clone());
            }
            (OpAction::Checkpoint { target_hash }, OpOutcome::Indeterminate) => {
                // Branch A: failed before root publication.
                out.push(self.clone());
                // Branch B: root publication landed on disk before fault/timeout!
                if let Some(pos) = self.chain.iter().position(|b| b.block.hash == *target_hash) {
                    let mut next = self.clone();
                    next.durable_idx = next.durable_idx.max(pos);
                    out.push(next);
                }
            }
            (OpAction::ReadHead, OpOutcome::ReadOk(view))
                if ObservedView::from_logical(self.head()) == *view =>
            {
                out.push(self.clone());
            }
            _ => {}
        }
        out
    }
}

/// General Wing-Gong-Liu (WGL) backtracking linearizability checker for one process incarnation
/// (up to 64 concurrent operations per incarnation).
///
/// Returns every reachable end-of-incarnation `SpecState` that explains the complete concurrent
/// history while strictly respecting real-time precedence (`a.return_ts < b.invoke_ts`).
fn verify_incarnation_linearizable(
    initial: SpecState,
    events: &[HistoryEvent],
) -> Result<Vec<SpecState>, String> {
    assert!(
        events.len() <= 64,
        "segment histories to <= 64 ops per incarnation"
    );
    let n = events.len();
    let full_mask: u64 = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };

    // Precompute real-time prerequisite bitmask: `prereq[j]` has bit `i` set iff
    // `events[i].return_ts < events[j].invoke_ts` (so `i` MUST linearize before `j`).
    let mut prereq = vec![0u64; n];
    for j in 0..n {
        let mut mask = 0u64;
        for i in 0..n {
            if i != j && events[i].return_ts < events[j].invoke_ts {
                mask |= 1u64 << i;
            }
        }
        prereq[j] = mask;
    }

    struct WglCtx<'a> {
        full_mask: u64,
        events: &'a [HistoryEvent],
        prereq: &'a [u64],
        visited: HashSet<(u64, SpecState)>,
        final_states: Vec<SpecState>,
        seen_finals: HashSet<SpecState>,
    }

    impl WglCtx<'_> {
        fn dfs(&mut self, mask: u64, state: SpecState) {
            if mask == self.full_mask {
                if self.seen_finals.insert(state.clone()) {
                    self.final_states.push(state);
                }
                return;
            }
            if !self.visited.insert((mask, state.clone())) {
                return;
            }
            for i in 0..self.events.len() {
                let bit = 1u64 << i;
                if (mask & bit) != 0 {
                    continue;
                }
                // Real-time partial order: every op that completed before `i` was invoked MUST
                // have already linearized.
                if (self.prereq[i] & !mask) != 0 {
                    continue;
                }
                for next_state in state.step(&self.events[i]) {
                    self.dfs(mask | bit, next_state);
                }
            }
        }
    }

    let mut ctx = WglCtx {
        full_mask,
        events,
        prereq: &prereq,
        visited: HashSet::new(),
        final_states: Vec::new(),
        seen_finals: HashSet::new(),
    };
    ctx.dfs(0, initial);

    if ctx.final_states.is_empty() {
        Err(format!(
            "NON-LINEARIZABLE HISTORY ({n} ops, {} states explored)",
            ctx.visited.len()
        ))
    } else {
        Ok(ctx.final_states)
    }
}

/// Validate a multi-incarnation history separated by crash-restarts!
///
/// Between incarnation `k` and `k + 1`, the recovered durable root MUST equal the durable head
/// (or a valid synced prefix >= the highest acknowledged durable block) of at least one valid
/// end-of-incarnation linearization of incarnation `k`.
fn verify_multi_incarnation_history(
    genesis: LogicalBlock,
    incarnations: &[(Vec<HistoryEvent>, Option<LogicalBlock>)],
) -> Result<(), String> {
    let mut possible_starts = vec![SpecState::from_durable(genesis)];

    for (inc_idx, (events, recovered_next)) in incarnations.iter().enumerate() {
        let mut all_ends = Vec::new();
        let mut seen_ends = HashSet::new();
        for start in &possible_starts {
            if let Ok(ends) = verify_incarnation_linearizable(start.clone(), events) {
                for e in ends {
                    if seen_ends.insert(e.clone()) {
                        all_ends.push(e);
                    }
                }
            }
        }
        if all_ends.is_empty() {
            return Err(format!(
                "incarnation {inc_idx} failed linearizability ({} ops)",
                events.len()
            ));
        }

        if let Some(rec_block) = recovered_next {
            // Crash-restart durability contract:
            // - Volatile overlays beyond `durable_idx` MAY be lost.
            // - Every acknowledged durable block (`durable_idx`) MUST survive!
            // - Any un-acknowledged volatile prefix up to `chain.len()` that synced before crash
            //   may legally survive; a block older than `durable_idx` is a LOST DURABLE COMMIT!
            let valid_crash = all_ends.iter().any(|end| {
                end.chain[end.durable_idx..]
                    .iter()
                    .any(|b| b == rec_block)
            });
            if !valid_crash {
                return Err(format!(
                    "incarnation {inc_idx} -> {} crash recovery violated durability: recovered {:?} is not in any valid durable suffix",
                    inc_idx + 1,
                    rec_block.block
                ));
            }
            possible_starts = vec![SpecState::from_durable(rec_block.clone())];
        } else {
            possible_starts = all_ends;
        }
    }
    Ok(())
}

#[test]
fn jepsen_v6_multi_writer_competing_forks_indeterminate_faults_and_crash_restart() {
    let genesis = LogicalBlock::genesis();
    let cfg = Config::default()
        .cache_bytes(256 << 10)
        .row_cache_bytes(64 << 10)
        .auto_checkpoint(false)
        .async_checkpoint(false);

    let mut store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Arc::new(Database::create_v6(store.clone(), cfg, genesis.block).unwrap());
    let mut incarnations: Vec<(Vec<HistoryEvent>, Option<LogicalBlock>)> = Vec::new();
    let mut known_blocks: BTreeMap<H256, LogicalBlock> = BTreeMap::new();
    known_blocks.insert(genesis.block.hash, genesis.clone());

    // =========================================================================
    // Incarnation 0: 2 competing writers race on genesis + 2 concurrent readers
    // (one pins a snapshot across a wipe + reorg) + indeterminate checkpoint fault
    // + crash between barriers!
    // =========================================================================
    let (fork_a1, upd_a1) = genesis.next_commit("forkA-1", false, &[(0, Some(111)), (1, Some(222))]);
    let (fork_b1, upd_b1) = genesis.next_commit("forkB-1", false, &[(0, Some(999)), (2, Some(888))]);
    known_blocks.insert(fork_a1.block.hash, fork_a1.clone());
    known_blocks.insert(fork_b1.block.hash, fork_b1.clone());

    let clock = Arc::new(AtomicUsize::new(1));
    let op_seq = Arc::new(AtomicUsize::new(0));
    let log0: Arc<Mutex<Vec<HistoryEvent>>> = Arc::new(Mutex::new(Vec::new()));

    // Keep an early pinned snapshot at genesis across the entire incarnation!
    let pinned_genesis = db.begin_read(At::Head).unwrap();
    let bar = Arc::new(Barrier::new(4));

    std::thread::scope(|s| {
        // Writer 1 attempts fork_a1
        let (db1, c1, o1, l1, b1) = (
            Arc::clone(&db),
            Arc::clone(&clock),
            Arc::clone(&op_seq),
            Arc::clone(&log0),
            Arc::clone(&bar),
        );
        let fa = fork_a1.clone();
        s.spawn(move || {
            b1.wait();
            let invoke_ts = c1.fetch_add(1, Ordering::SeqCst);
            let res = db1.commit_flat_v2(upd_a1);
            let return_ts = c1.fetch_add(1, Ordering::SeqCst);
            let outcome = match res {
                Ok(r) => OpOutcome::CommitOk(r.visible.block),
                Err(_) => OpOutcome::CommitRejected,
            };
            l1.lock().unwrap().push(HistoryEvent {
                op_id: o1.fetch_add(1, Ordering::SeqCst),
                client_id: 1,
                incarnation: 0,
                invoke_ts,
                return_ts,
                action: OpAction::Commit {
                    parent: genesis.block,
                    result: fa,
                },
                outcome,
            });
        });

        // Writer 2 races with competing fork_b1 on the SAME genesis parent!
        let (db2, c2, o2, l2, b2) = (
            Arc::clone(&db),
            Arc::clone(&clock),
            Arc::clone(&op_seq),
            Arc::clone(&log0),
            Arc::clone(&bar),
        );
        let fb = fork_b1.clone();
        s.spawn(move || {
            b2.wait();
            let invoke_ts = c2.fetch_add(1, Ordering::SeqCst);
            let res = db2.commit_flat_v2(upd_b1);
            let return_ts = c2.fetch_add(1, Ordering::SeqCst);
            let outcome = match res {
                Ok(r) => OpOutcome::CommitOk(r.visible.block),
                Err(_) => OpOutcome::CommitRejected,
            };
            l2.lock().unwrap().push(HistoryEvent {
                op_id: o2.fetch_add(1, Ordering::SeqCst),
                client_id: 2,
                incarnation: 0,
                invoke_ts,
                return_ts,
                action: OpAction::Commit {
                    parent: genesis.block,
                    result: fb,
                },
                outcome,
            });
        });

        // Readers 3 & 4 sample concurrent snapshots during the fork race!
        for cid in [3usize, 4usize] {
            let (dbr, cr, or, lr, br) = (
                Arc::clone(&db),
                Arc::clone(&clock),
                Arc::clone(&op_seq),
                Arc::clone(&log0),
                Arc::clone(&bar),
            );
            s.spawn(move || {
                br.wait();
                for _ in 0..3 {
                    let invoke_ts = cr.fetch_add(1, Ordering::SeqCst);
                    let snap = dbr.begin_read(At::Head).unwrap();
                    let return_ts = cr.fetch_add(1, Ordering::SeqCst);
                    let view = ObservedView::from_snapshot(&snap);
                    lr.lock().unwrap().push(HistoryEvent {
                        op_id: or.fetch_add(1, Ordering::SeqCst),
                        client_id: cid,
                        incarnation: 0,
                        invoke_ts,
                        return_ts,
                        action: OpAction::ReadHead,
                        outcome: OpOutcome::ReadOk(view),
                    });
                }
            });
        }
    });

    // Determine winning fork, checkpoint it durably, then commit a wipe+recreate child and
    // trigger an INDETERMINATE faulted checkpoint (Barrier-2 sync fault)!
    let winner = known_blocks[&db.head_block().hash].clone();
    {
        let inv = clock.fetch_add(1, Ordering::SeqCst);
        let dur = db.checkpoint_through(winner.block.hash).unwrap();
        let ret = clock.fetch_add(1, Ordering::SeqCst);
        log0.lock().unwrap().push(HistoryEvent {
            op_id: op_seq.fetch_add(1, Ordering::SeqCst),
            client_id: 1,
            incarnation: 0,
            invoke_ts: inv,
            return_ts: ret,
            action: OpAction::Checkpoint {
                target_hash: winner.block.hash,
            },
            outcome: OpOutcome::CheckpointOk(dur.block),
        });
    }

    // Commit wipe + recreate child on top of durable `winner`, then inject a sync fault on the
    // second barrier (uncertain/indeterminate publication!) before crashing!
    let (wiped_b2, upd_b2) = winner.next_commit("wipe-2", true, &[(2, Some(777))]);
    known_blocks.insert(wiped_b2.block.hash, wiped_b2.clone());
    {
        let inv = clock.fetch_add(1, Ordering::SeqCst);
        let r = db.commit_flat_v2(upd_b2).unwrap();
        let ret = clock.fetch_add(1, Ordering::SeqCst);
        log0.lock().unwrap().push(HistoryEvent {
            op_id: op_seq.fetch_add(1, Ordering::SeqCst),
            client_id: 1,
            incarnation: 0,
            invoke_ts: inv,
            return_ts: ret,
            action: OpAction::Commit {
                parent: winner.block,
                result: wiped_b2.clone(),
            },
            outcome: OpOutcome::CommitOk(r.visible.block),
        });
    }
    {
        // First exercise definite pre-publication checkpoint rejection (`NoSpace`) -> must preserve
        // durable head without tainting!
        store.push_write_fault(Some(InjectedFault::NoSpace));
        let inv = clock.fetch_add(1, Ordering::SeqCst);
        let rejected = db.checkpoint_through(wiped_b2.block.hash);
        let ret = clock.fetch_add(1, Ordering::SeqCst);
        store.clear_faults();
        assert!(rejected.is_err());
        log0.lock().unwrap().push(HistoryEvent {
            op_id: op_seq.fetch_add(1, Ordering::SeqCst),
            client_id: 1,
            incarnation: 0,
            invoke_ts: inv,
            return_ts: ret,
            action: OpAction::Checkpoint {
                target_hash: wiped_b2.block.hash,
            },
            outcome: OpOutcome::CheckpointRejected,
        });

        // Next: Barrier-1 succeeds, Barrier-2 faults -> indeterminate whether root landed on disk!
        store.push_sync_fault(None);
        store.push_sync_fault(Some(InjectedFault::IoError("barrier2 indeterminate".into())));
        let inv = clock.fetch_add(1, Ordering::SeqCst);
        let _ = db.checkpoint_through(wiped_b2.block.hash);
        let ret = clock.fetch_add(1, Ordering::SeqCst);
        store.clear_faults();
        log0.lock().unwrap().push(HistoryEvent {
            op_id: op_seq.fetch_add(1, Ordering::SeqCst),
            client_id: 1,
            incarnation: 0,
            invoke_ts: inv,
            return_ts: ret,
            action: OpAction::Checkpoint {
                target_hash: wiped_b2.block.hash,
            },
            outcome: OpOutcome::Indeterminate,
        });
    }

    // Pinned genesis snapshot must STILL see exact genesis state after commits, wipes, and faults!
    assert_eq!(
        ObservedView::from_snapshot(&pinned_genesis),
        ObservedView::from_logical(&genesis)
    );
    drop(pinned_genesis);

    // Crash & Restart into Incarnation 1!
    let crashed = Arc::new(store.crash_random_power_loss(0x4E95_E001, true));
    let _ = db.shutdown();
    drop(db);
    store = crashed;

    let db1 = Arc::new(Database::open(store.clone(), cfg).unwrap());
    let recovered_inc1 = known_blocks[&db1.durable_head().block.hash].clone();
    incarnations.push((
        std::mem::take(&mut *log0.lock().unwrap()),
        Some(recovered_inc1.clone()),
    ));

    // =========================================================================
    // Incarnation 1: Concurrent commit + rollback_if_head + readers after restart!
    // =========================================================================
    let (inc1_c1, upd_inc1_c1) =
        recovered_inc1.next_commit("inc1-c1", false, &[(0, Some(333)), (1, Some(444))]);
    known_blocks.insert(inc1_c1.block.hash, inc1_c1.clone());
    let log1: Arc<Mutex<Vec<HistoryEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let clock1 = Arc::new(AtomicUsize::new(1));

    // Step 1: Commit inc1_c1, then race rollback_if_head(inc1_c1) against two concurrent readers!
    {
        let inv = clock1.fetch_add(1, Ordering::SeqCst);
        let r = db1.commit_flat_v2(upd_inc1_c1).unwrap();
        let ret = clock1.fetch_add(1, Ordering::SeqCst);
        log1.lock().unwrap().push(HistoryEvent {
            op_id: op_seq.fetch_add(1, Ordering::SeqCst),
            client_id: 1,
            incarnation: 1,
            invoke_ts: inv,
            return_ts: ret,
            action: OpAction::Commit {
                parent: recovered_inc1.block,
                result: inc1_c1.clone(),
            },
            outcome: OpOutcome::CommitOk(r.visible.block),
        });
    }

    let bar1 = Arc::new(Barrier::new(3));
    std::thread::scope(|s| {
        let (d, c, o, l, b) = (
            Arc::clone(&db1),
            Arc::clone(&clock1),
            Arc::clone(&op_seq),
            Arc::clone(&log1),
            Arc::clone(&bar1),
        );
        let target = inc1_c1.block;
        s.spawn(move || {
            b.wait();
            let inv = c.fetch_add(1, Ordering::SeqCst);
            let did = d.rollback_if_head(target).unwrap();
            let ret = c.fetch_add(1, Ordering::SeqCst);
            l.lock().unwrap().push(HistoryEvent {
                op_id: o.fetch_add(1, Ordering::SeqCst),
                client_id: 2,
                incarnation: 1,
                invoke_ts: inv,
                return_ts: ret,
                action: OpAction::RollbackIfHead {
                    target_head: target,
                },
                outcome: OpOutcome::RollbackDone(did),
            });
        });

        for cid in [3usize, 4usize] {
            let (d, c, o, l, b) = (
                Arc::clone(&db1),
                Arc::clone(&clock1),
                Arc::clone(&op_seq),
                Arc::clone(&log1),
                Arc::clone(&bar1),
            );
            s.spawn(move || {
                b.wait();
                for _ in 0..3 {
                    let inv = c.fetch_add(1, Ordering::SeqCst);
                    let snap = d.begin_read(At::Head).unwrap();
                    let ret = c.fetch_add(1, Ordering::SeqCst);
                    let view = ObservedView::from_snapshot(&snap);
                    l.lock().unwrap().push(HistoryEvent {
                        op_id: o.fetch_add(1, Ordering::SeqCst),
                        client_id: cid,
                        incarnation: 1,
                        invoke_ts: inv,
                        return_ts: ret,
                        action: OpAction::ReadHead,
                        outcome: OpOutcome::ReadOk(view),
                    });
                }
            });
        }
    });

    incarnations.push((std::mem::take(&mut *log1.lock().unwrap()), None));
    db1.shutdown().unwrap();

    // Validate the ENTIRE 2-incarnation concurrent multi-writer + crash-restart history!
    verify_multi_incarnation_history(genesis, &incarnations)
        .unwrap_or_else(|e| panic!("real v6 history failed linearizability: {e}"));
}

#[test]
fn jepsen_v6_linearizability_checker_rejects_all_four_negative_anomalies() {
    let genesis = LogicalBlock::genesis();
    let (b1, _) = genesis.next_commit("neg-b1", false, &[(0, Some(11))]);
    let (b1_fork, _) = genesis.next_commit("neg-b1-fork", false, &[(1, Some(22))]);
    let (b2_wipe, _) = b1.next_commit("neg-b2-wipe", true, &[(2, Some(33))]);

    // N1: Lost acknowledged durable commit across crash/restart!
    let n1_inc0 = vec![
        HistoryEvent {
            op_id: 0,
            client_id: 1,
            incarnation: 0,
            invoke_ts: 1,
            return_ts: 2,
            action: OpAction::Commit {
                parent: genesis.block,
                result: b1.clone(),
            },
            outcome: OpOutcome::CommitOk(b1.block),
        },
        HistoryEvent {
            op_id: 1,
            client_id: 1,
            incarnation: 0,
            invoke_ts: 3,
            return_ts: 4,
            action: OpAction::Checkpoint {
                target_hash: b1.block.hash,
            },
            outcome: OpOutcome::CheckpointOk(b1.block),
        },
    ];
    let n1_err = verify_multi_incarnation_history(
        genesis.clone(),
        &[(n1_inc0, Some(genesis.clone())), (vec![], None)],
    )
    .expect_err("N1: lost acknowledged durable commit MUST be rejected");
    assert!(n1_err.contains("violated durability"), "n1_err={n1_err}");

    // N2: Commit accepted on the wrong parent!
    let n2 = vec![HistoryEvent {
        op_id: 0,
        client_id: 1,
        incarnation: 0,
        invoke_ts: 1,
        return_ts: 2,
        action: OpAction::Commit {
            parent: b1_fork.block, // head is genesis, NOT b1_fork!
            result: b2_wipe.clone(),
        },
        outcome: OpOutcome::CommitOk(b2_wipe.block),
    }];
    assert!(
        verify_incarnation_linearizable(SpecState::from_durable(genesis.clone()), &n2).is_err(),
        "N2: commit accepted on wrong parent MUST be rejected"
    );

    // N3: Stale storage slot observed after wipe + recreate!
    let mut stale_view = ObservedView::from_logical(&b2_wipe);
    stale_view.slots[0] = Some(U256::from_u64(11)); // slot 0 survived a wipe!
    let n3 = vec![
        HistoryEvent {
            op_id: 0,
            client_id: 1,
            incarnation: 0,
            invoke_ts: 1,
            return_ts: 2,
            action: OpAction::Commit {
                parent: genesis.block,
                result: b1.clone(),
            },
            outcome: OpOutcome::CommitOk(b1.block),
        },
        HistoryEvent {
            op_id: 1,
            client_id: 1,
            incarnation: 0,
            invoke_ts: 3,
            return_ts: 4,
            action: OpAction::Commit {
                parent: b1.block,
                result: b2_wipe.clone(),
            },
            outcome: OpOutcome::CommitOk(b2_wipe.block),
        },
        HistoryEvent {
            op_id: 2,
            client_id: 2,
            incarnation: 0,
            invoke_ts: 5,
            return_ts: 6,
            action: OpAction::ReadHead,
            outcome: OpOutcome::ReadOk(stale_view),
        },
    ];
    assert!(
        verify_incarnation_linearizable(SpecState::from_durable(genesis.clone()), &n3).is_err(),
        "N3: stale slot after wipe+recreate MUST be rejected"
    );

    // N4: Reader observing overlapping forks / real-time inversion (reads b1_fork after b1
    // already committed without any rollback!).
    let n4 = vec![
        HistoryEvent {
            op_id: 0,
            client_id: 1,
            incarnation: 0,
            invoke_ts: 1,
            return_ts: 2,
            action: OpAction::Commit {
                parent: genesis.block,
                result: b1.clone(),
            },
            outcome: OpOutcome::CommitOk(b1.block),
        },
        HistoryEvent {
            op_id: 1,
            client_id: 2,
            incarnation: 0,
            invoke_ts: 3,
            return_ts: 4,
            action: OpAction::ReadHead,
            outcome: OpOutcome::ReadOk(ObservedView::from_logical(&b1)),
        },
        HistoryEvent {
            op_id: 2,
            client_id: 3,
            incarnation: 0,
            invoke_ts: 5,
            return_ts: 6,
            action: OpAction::ReadHead,
            outcome: OpOutcome::ReadOk(ObservedView::from_logical(&b1_fork)),
        },
    ];
    assert!(
        verify_incarnation_linearizable(SpecState::from_durable(genesis), &n4).is_err(),
        "N4: overlapping forks / real-time inversion MUST be rejected"
    );
}
