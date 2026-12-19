//! `SimulationMerkleArena` against private branches, canonical commits of the same deltas, and a
//! plain in-memory state hashed from scratch.
#![forbid(unsafe_code)]

use ethrexdb::merkle_v2::{compute_root_from_sorted_accounts, compute_root_from_sorted_slots};
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BranchError, BranchLimits, Config, Database, DbError,
    DiffError, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256, InjectedFault,
    NibblePath, PathUpdate, PosixFileStore, SimArenaLimits, SimChainError, SimChainStep,
    SimStepRoots, SimulationMerkleArena, SlotHash, StateBranch, StateDiff, U256, keccak256,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const LIMITS: SimArenaLimits = SimArenaLimits {
    max_depth: 256,
    max_arena_bytes: 64 << 20,
};
const BRANCH_LIMITS: BranchLimits = BranchLimits {
    max_depth: 256,
    max_overlay_bytes: 256 << 20,
};

/// Half of the keys share four or more nibbles, so tries split at several depths. A quarter share
/// two, so buckets that change in different steps have a common parent.
///
/// The lower three nibbles of an index from `0x1000` on are those that its key starts with.
fn key(tag: u8, i: u16) -> H256 {
    let mut hash = keccak256(&[tag, (i >> 8) as u8, i as u8]).0;
    if i >= 0x1000 {
        (hash[0], hash[1]) = ((i >> 4) as u8, (i << 4) as u8 | (hash[1] & 0x0f));
        return H256(hash);
    }
    match i % 4 {
        0 => (hash[0], hash[1], hash[2]) = (0x12, 0x34, 0x50 | (hash[2] & 1)),
        1 => (hash[0], hash[1]) = (0x12, 0x34),
        2 => hash[0] = 0x12,
        _ => {}
    }
    H256(hash)
}

fn acct(i: u16) -> AccountHash {
    AccountHash(key(b'a', i))
}

fn slot(i: u16) -> SlotHash {
    SlotHash(key(b's', i))
}

#[derive(Clone, Debug)]
enum Op {
    /// Balance, nonce and code of an account, which is created if needed.
    Set(u16, u64, bool),
    /// Slot writes without any account update. Zero deletes.
    Store(u16, Vec<(u16, u64)>),
    Delete(u16),
    /// Wipe the storage, then write these slots.
    Wipe(u16, Vec<(u16, u64)>),
}

#[derive(Clone, Default)]
struct World(BTreeMap<u16, (AccountState, BTreeMap<u16, U256>)>);

impl World {
    /// Apply `ops` in order as separate entries of one delta, at most one [`Op`] per account.
    fn step(&mut self, parent: BlockId, label: u64, ops: &[Op]) -> FlatBlockUpdate {
        let mut update = FlatBlockUpdate {
            parent,
            block_number: parent.number + 1,
            block_hash: keccak256(&[parent.hash.0, H256(U256::from_u64(label).0).0].concat()),
            accounts: vec![],
            storage: vec![],
            wiped_storages: vec![],
        };
        let mut seen = BTreeSet::new();
        for op in ops {
            let (&Op::Set(a, ..) | &Op::Store(a, _) | &Op::Delete(a) | &Op::Wipe(a, _)) = op;
            if !seen.insert(a) {
                continue;
            }
            match op {
                &Op::Set(_, balance, code) => {
                    let account = self.0.entry(a).or_default();
                    account.0 = AccountState {
                        nonce: account.0.nonce + 1,
                        balance: U256::from_u64(balance),
                        code_hash: if code {
                            keccak256(b"code")
                        } else {
                            account.0.code_hash
                        },
                        ..account.0
                    };
                    // The caller's storage root is ignored.
                    let stale = AccountState {
                        storage_root: keccak256(b"stale"),
                        ..account.0
                    };
                    update.accounts.push((acct(a), Some(stale)));
                }
                Op::Delete(_) => {
                    self.0.remove(&a);
                    update.accounts.push((acct(a), None));
                }
                Op::Store(_, writes) | Op::Wipe(_, writes) => {
                    if matches!(op, Op::Wipe(..)) {
                        update.wiped_storages.push(acct(a));
                        if let Some(account) = self.0.get_mut(&a) {
                            account.1.clear();
                        }
                    }
                    if writes.is_empty() {
                        continue;
                    }
                    let slots = &mut self.0.entry(a).or_default().1;
                    for &(s, v) in writes {
                        match v {
                            0 => slots.remove(&s),
                            v => slots.insert(s, U256::from_u64(v)),
                        };
                    }
                    let writes = writes
                        .iter()
                        .map(|&(s, v)| (slot(s), Some(U256::from_u64(v))));
                    update.storage.push((acct(a), writes.collect()));
                }
            }
        }
        update
    }

    fn storage_root(&self, i: u16) -> Option<H256> {
        let (_, slots) = self.0.get(&i)?;
        let path = |&s| NibblePath::from_h256(&slot(s).0);
        let mut rows: Vec<_> = slots.iter().map(|(s, &v)| (path(s), v)).collect();
        rows.sort_unstable();
        Some(compute_root_from_sorted_slots(&rows))
    }

    fn root(&self) -> H256 {
        let row = |(&i, (account, _)): (&u16, &(AccountState, _))| {
            let storage_root = self.storage_root(i).unwrap();
            let account = AccountState {
                storage_root,
                ..*account
            };
            (NibblePath::from_account(acct(i)), account)
        };
        let mut rows: Vec<_> = self.0.iter().map(row).collect();
        rows.sort_unstable_by_key(|r| r.0);
        compute_root_from_sorted_accounts(&rows)
    }
}

type Create = fn(Arc<dyn ethrexdb::PageStore>, Config, BlockId) -> ethrexdb::Result<Database>;

fn config() -> Config {
    Config::default()
        .cache_bytes(8 << 20)
        .hot_subtree_cache_bytes_strict(1 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

fn genesis() -> BlockId {
    BlockId {
        state_root: EMPTY_TRIE_HASH,
        ..Default::default()
    }
}

fn database(create: Create) -> Database {
    create(
        Arc::new(FaultInjectingMemoryStore::new()),
        config(),
        genesis(),
    )
    .unwrap()
}

fn commit(db: &Database, world: &mut World, ops: &[Op]) -> BlockId {
    let update = world.step(db.head_block(), 0, ops);
    let block = db.commit_flat_v2(update).unwrap().visible.block;
    assert_eq!(block.state_root, world.root());
    block
}

/// 40 accounts, three of them with 120, 40 and 10 slots.
fn seed() -> Vec<Op> {
    let slots = |n: u16| (0..n).map(|s| (s, u64::from(s) + 1)).collect();
    let mut ops: Vec<_> = (3..40).map(|i| Op::Set(i, 1, false)).collect();
    ops.extend([
        Op::Store(0, slots(120)),
        Op::Store(1, slots(40)),
        Op::Store(2, slots(10)),
    ]);
    ops
}

fn filler(block: u16) -> Vec<Op> {
    vec![
        Op::Set(3 + block % 37, u64::from(block), false),
        Op::Store(block % 3, vec![(block % 120, 1_000), (block * 7 % 120, 0)]),
    ]
}

fn begin(db: &Database, at: At) -> (SimulationMerkleArena, StateBranch) {
    let arena = db.begin_sim_arena(at, LIMITS).unwrap();
    let branch = db.begin_branch(at, BRANCH_LIMITS).unwrap();
    assert_eq!((arena.block(), arena.depth()), (branch.block(), 0));
    assert_eq!(arena.estimated_bytes(), 0);
    (arena, branch)
}

fn check_roots(roots: &SimStepRoots, branch: &StateBranch, update: &FlatBlockUpdate) {
    assert_eq!(roots.0, branch.state_root());
    let mut touched: Vec<_> = update.accounts.iter().map(|a| a.0).collect();
    touched.extend(update.storage.iter().map(|s| s.0));
    touched.extend(&update.wiped_storages);
    touched.sort_unstable();
    touched.dedup();
    assert!(roots.1.iter().map(|r| r.0).eq(touched));
    for &(acct, root) in &roots.1 {
        let account = branch.snapshot().account(acct).unwrap();
        assert_eq!(root, account.map(|a| a.storage_root));
    }
}

/// Run `chain` on an arena and a branch from `at`, one step at a time.
fn run(db: &Database, at: At, world: &World, chain: &[Vec<Op>]) -> Vec<FlatBlockUpdate> {
    let mut world = world.clone();
    let (mut arena, mut branch) = begin(db, at);
    assert_eq!(arena.state_root(), world.root());
    let mut updates = vec![];
    for (i, ops) in chain.iter().enumerate() {
        let update = world.step(arena.block(), 1, ops);
        let roots = arena.apply_step(&update).unwrap();
        branch.apply_mut(&update).unwrap();
        check_roots(&roots, &branch, &update);
        assert_eq!((arena.block(), arena.depth()), (branch.block(), i + 1));
        assert_eq!(arena.state_root(), world.root(), "step {i}");
        for a in 0..48 {
            let expected = world.storage_root(a);
            assert_eq!(
                arena.account_storage_root(acct(a)).unwrap(),
                expected,
                "account {a}"
            );
        }
        updates.push(update);
    }
    updates
}

/// The first eight steps cover every account and storage transition on the same few accounts.
fn transitions(len: usize) -> Vec<Vec<Op>> {
    let range = |from: u16, to: u16, v: u64| (from..to).map(|s| (s, v)).collect::<Vec<_>>();
    let steps = [
        // Update, create, insert, overwrite and delete.
        vec![
            Op::Set(3, 9, true),
            Op::Set(41, 5, false),
            Op::Store(0, vec![(0, 7), (1, 0), (130, 3)]),
            Op::Store(1, vec![(2, 7)]),
            Op::Store(2, vec![(3, 7)]),
        ],
        // Split an unsplit trie and drain two others, one of them completely.
        vec![
            Op::Store(2, range(0, 90, 2)),
            Op::Store(1, range(0, 39, 0)),
            Op::Store(42, vec![(5, 0)]),
            Op::Delete(3),
        ],
        // Recreate in a later block, and wipe an account that does not exist.
        vec![
            Op::Set(3, 1, false),
            Op::Store(1, range(39, 40, 0)),
            Op::Wipe(47, vec![]),
            Op::Store(2, range(1, 90, 0)),
        ],
        vec![
            Op::Wipe(0, vec![(0, 1), (3, 3)]),
            Op::Delete(41),
            Op::Store(1, range(0, 60, 4)),
        ],
        // Collapse the clustered state bucket to one account and grow it back.
        (4..40)
            .step_by(4)
            .chain((5..40).step_by(4))
            .map(Op::Delete)
            .collect(),
        (4..40).map(|i| Op::Set(i, 3, false)).collect(),
        vec![
            Op::Store(0, range(0, 100, 8)),
            Op::Wipe(1, vec![]),
            Op::Wipe(2, range(0, 3, 1)),
        ],
        vec![
            Op::Delete(0),
            Op::Store(1, vec![(9, 9)]),
            Op::Set(45, 1, true),
        ],
    ];
    let hot = |i: usize| {
        vec![
            Op::Set(3, i as u64, false),
            Op::Store(0, vec![(i as u16, 5), (7, i as u64)]),
            Op::Store(1, vec![(9, i as u64), (10, 1 - i as u64 % 2)]),
        ]
    };
    (0..len)
        .map(|i| steps.get(i).cloned().unwrap_or_else(|| hot(i)))
        .collect()
}

#[test]
fn chains_match_branches_and_commits() {
    for create in [Database::create_v4, Database::create_v6] {
        for len in [1, 3, 8, 16] {
            let db = database(create);
            let mut world = World::default();
            commit(&db, &mut world, &seed());
            for update in run(&db, At::Head, &world, &transitions(len)) {
                db.commit_flat_v2(update).unwrap();
            }
            // Committing them reached the same block, which checks every root of the chain.
            for ops in transitions(len) {
                world.step(BlockId::default(), 1, &ops);
            }
            assert_eq!(db.head_block().state_root, world.root());
        }
    }
}

/// Two keys on each side of every branch above `D = 3`, and one next to them in the same bucket.
const SPARSE: [u16; 8] = [
    0x1000, 0x2000, 0x1001, 0x2001, 0x1010, 0x1110, 0x1100, 0x1f00,
];

/// Accounts that come and go one at a time leave zero, one or two children at every upper level.
/// What changes while there is only one has to be there when the branch comes back.
#[test]
fn sparse_upper_levels_collapse_and_grow() {
    let set = |i: u16, v: u64| Op::Set(i, v, false);
    let mut chain: Vec<Vec<Op>> = vec![vec![set(0x1000, 1)]];
    // One sibling in the same bucket, then one at each level above, then a pair of them.
    for siblings in [
        &[0x2000][..],
        &[0x1001],
        &[0x1010],
        &[0x1100],
        &[0x1001, 0x1100],
    ] {
        let all = |v| siblings.iter().map(move |&i| set(i, v));
        let gone = || siblings.iter().map(|&i| Op::Delete(i));
        chain.extend([
            all(2).collect(),
            // Two children to one, which changes in the same step, then on its own.
            gone().chain([set(0x1000, 3)]).collect(),
            vec![set(0x1000, 4)],
            // Back to two, first with the same sibling and then with another one.
            all(5).collect::<Vec<_>>(),
            gone().chain([set(0x1000, 6)]).collect(),
            vec![set(0x1f00, 7)],
            // One to none, and back to two at once.
            vec![Op::Delete(0x1000)],
            vec![Op::Delete(0x1f00)],
            all(8).chain([set(0x1000, 9)]).collect(),
            gone().collect(),
        ]);
    }
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |bound: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % bound
    };
    for _ in 0..120 {
        let ops = (0..=next(3)).map(|_| {
            let i = SPARSE[next(8) as usize];
            if next(5) < 3 {
                Op::Delete(i)
            } else {
                set(i, next(100))
            }
        });
        chain.push(ops.collect());
    }

    let dense: Vec<_> = (0..600u16)
        .map(|i| set(0x1000 + i * 27 % 0x1000, 1))
        .collect();
    let bases = [
        vec![],
        vec![set(0x1000, 1)],
        vec![set(0x1000, 1), set(0x1100, 1)],
        seed(),
        dense,
    ];
    std::thread::scope(|scope| {
        for create in [Database::create_v4 as Create, Database::create_v6] {
            for (kind, base) in bases.iter().enumerate() {
                let chain = &chain;
                scope.spawn(move || {
                    let db = database(create);
                    let mut world = World::default();
                    let block = commit(&db, &mut world, base);
                    let old = world.clone();
                    // The dense base takes longer to hash from scratch after every step.
                    let chain = if kind == 4 { &chain[..80] } else { &chain[..] };
                    run(&db, At::Head, &world, chain);
                    db.checkpoint_through(block.hash).unwrap();
                    commit(&db, &mut world, &[set(0x1000, 9), set(0x1011, 9)]);
                    commit(&db, &mut world, &[Op::Delete(0x1000)]);
                    for update in run(&db, At::Head, &world, &chain[..60]) {
                        db.commit_flat_v2(update).unwrap();
                    }
                    // The upper levels of an older block are not cached.
                    run(&db, At::BlockHash(block.hash), &old, &chain[..60]);
                });
            }
        }
    });
}

/// The same for the branches of a contract, split or not.
#[test]
fn storage_branches_that_collapse_keep_later_changes() {
    let slots = |per_nibble: u16| {
        let row = move |n: u16| (1..=per_nibble).map(move |t| (t << 12 | n << 8, 1));
        (0..16).flat_map(row).collect::<Vec<_>>()
    };
    let (a, b, c) = (0x1000, 0x1100, 0x1200);
    for create in [Database::create_v4, Database::create_v6] {
        // 48 slots split at the root, and 16 do not.
        for per_nibble in [1, 3] {
            let all = slots(per_nibble);
            let others = all.iter().filter(|(s, _)| ![a, b].contains(s));
            let writes: [Vec<(u16, u64)>; 10] = [
                others.map(|&(s, _)| (s, 0)).collect(),
                vec![(b, 0), (a, 2)],
                vec![(a, 3)],
                vec![(c, 4)],
                vec![(b, 5)],
                vec![(b, 0), (c, 0), (a, 6)],
                vec![(b, 7)],
                vec![(a, 0), (b, 0)],
                vec![(a, 8), (c, 8)],
                all.clone(),
            ];
            let chain: Vec<_> = writes.map(|w| vec![Op::Store(0, w)]).into();
            for durable in [false, true] {
                let db = database(create);
                let mut world = World::default();
                let block = commit(&db, &mut world, &[Op::Store(0, all.clone())]);
                if durable {
                    db.checkpoint_through(block.hash).unwrap();
                }
                for update in run(&db, At::Head, &world, &chain) {
                    db.commit_flat_v2(update).unwrap();
                }
            }
        }
    }
}

/// Caches from 2 GiB on also keep co-located anchors. Pages are only allocated when used.
#[test]
fn cached_colocated_anchors_do_not_outlive_their_checkpoint() {
    let config = config().cache_bytes(2 << 30).preallocate_page_frames(false);
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create_v6(store, config, genesis()).unwrap();
    let uniform = |n: u16, v: u64| (0..n).map(|s| (0x1000 + s * 0x55, v)).collect::<Vec<_>>();
    let mut world = World::default();
    let mut ops = seed();
    ops.extend([Op::Store(50, uniform(40, 1)), Op::Store(51, uniform(44, 1))]);
    commit(&db, &mut world, &ops);
    db.checkpoint_through(db.head_block().hash).unwrap();
    let mut chain = vec![
        vec![
            Op::Store(50, vec![(0x1000, 5)]),
            Op::Store(51, uniform(3, 0)),
        ],
        vec![Op::Wipe(50, vec![(0x1055, 6)]), Op::Delete(4)],
    ];
    chain.extend(transitions(5));
    let canonical = [
        vec![Op::Store(50, uniform(9, 2)), Op::Set(4, 9, false)],
        vec![Op::Wipe(50, vec![]), Op::Delete(8)],
        vec![Op::Store(50, uniform(42, 3)), Op::Set(8, 9, false)],
        vec![Op::Delete(50), Op::Wipe(51, uniform(33, 4))],
        vec![Op::Store(50, uniform(30, 5))],
    ];
    for (i, ops) in canonical.iter().enumerate() {
        // The first run fills the cache and the second one reads it.
        run(&db, At::Head, &world, &chain);
        run(&db, At::Head, &world, &chain);
        let (pinned, before) = (db.begin_sim_arena(At::Head, LIMITS).unwrap(), world.clone());
        commit(&db, &mut world, ops);
        run(&db, At::Head, &world, &chain);
        if i % 2 == 0 {
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
        let (mut arena, mut simulated) = (pinned, before);
        for ops in &chain {
            let update = simulated.step(arena.block(), 2, ops);
            assert_eq!(arena.apply_step(&update).unwrap().0, simulated.root());
        }
    }
}

#[test]
fn every_kind_of_base_snapshot_matches() {
    for overlays in [0u16, 1, 16, 64, 128] {
        for create in [Database::create_v4, Database::create_v6] {
            let db = database(create);
            let mut world = World::default();
            let durable = commit(&db, &mut world, &seed());
            db.checkpoint_through(durable.hash).unwrap();
            let mut history = vec![(durable, world.clone())];
            for block in 1..=overlays {
                let mut ops = filler(block);
                if block % 13 == 0 {
                    ops[1] = Op::Wipe(block % 3, vec![(1, 1), (block % 90, 2)]);
                }
                let id = commit(&db, &mut world, &ops);
                history.push((id, world.clone()));
            }
            assert_eq!(db.active_overlay_count(), usize::from(overlays));
            let chain = transitions(4);
            run(&db, At::Head, &world, &chain);

            // Historical blocks do not see the overlays above them.
            let middle = &history[usize::from(overlays / 2)];
            run(&db, At::BlockHash(middle.0.hash), &middle.1, &chain);

            if overlays >= 16 {
                let kept = &history[history.len() - 5];
                assert_eq!(db.rollback(4).unwrap(), kept.0);
                run(&db, At::Head, &kept.1, &chain);
                let mut world = kept.1.clone();
                commit(&db, &mut world, &[Op::Delete(0), Op::Set(50, 1, false)]);
                run(&db, At::Head, &world, &chain);
                db.checkpoint_through(middle.0.hash).unwrap();
                run(&db, At::Head, &world, &chain);
            }
        }
    }
}

/// Checkpoints folded into a durable run and overlays folded into read chunks stand in for the raw
/// ones below every base, with wipes on both sides of the run.
#[test]
fn folded_runs_and_read_chunks_match() {
    let dir = tempfile::tempdir().unwrap();
    let store = PosixFileStore::create_new(dir.path().join("state.dat")).unwrap();
    let config = config().max_durable_delta_runs(2);
    let db = Database::create_v6(Arc::new(store), config, genesis()).unwrap();
    let mut world = World::default();
    let mut history = vec![(commit(&db, &mut world, &seed()), world.clone())];
    for block in 1..=96 {
        let mut ops = filler(block);
        if block % 13 == 0 {
            ops[1] = Op::Wipe(block % 3, vec![(1, 1), (block % 90, 2)]);
        }
        history.push((commit(&db, &mut world, &ops), world.clone()));
    }
    let chain = transitions(4);
    for sealed in [20usize, 40] {
        // Block 20 leaves with the first run and block 40 joins it, so both folds are used.
        db.checkpoint_through(history[sealed].0.hash).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let pressure = loop {
            let pressure = db.overlay_pressure();
            if pressure.chunks_ready > 0 {
                break pressure;
            }
            assert!(std::time::Instant::now() < deadline, "no chunk was folded");
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(pressure.durable_block_number, history[sealed].0.number);
        assert_eq!(db.begin_read(At::Head).unwrap().disk_generation(), 1);
        run(&db, At::Head, &world, &chain);
        for at in [sealed, sealed + 1, 70, 90] {
            let (block, world) = &history[at];
            run(&db, At::BlockHash(block.hash), world, &chain);
        }
    }
    assert_eq!(db.rollback(10).unwrap(), history[86].0);
    run(&db, At::Head, &history[86].1, &chain);
}

#[test]
fn the_base_stays_pinned_and_nothing_is_written() {
    let db = database(Database::create_v6);
    let mut world = World::default();
    commit(&db, &mut world, &seed());
    let base = world.clone();
    let (mut arena, mut branch) = begin(&db, At::Head);
    let before = (
        db.head_block(),
        db.active_overlay_count(),
        db.io_stats().write_calls,
    );
    let mut simulated = base.clone();
    let mut advance = |ops: &[Op]| {
        let update = simulated.step(arena.block(), 1, ops);
        arena.apply_step(&update).unwrap();
        branch.apply_mut(&update).unwrap();
        assert_eq!(
            (arena.state_root(), arena.block()),
            (simulated.root(), branch.block())
        );
    };
    let steps = transitions(8);
    steps[..3].iter().for_each(|ops| advance(ops));
    let after = (
        db.head_block(),
        db.active_overlay_count(),
        db.io_stats().write_calls,
    );
    assert_eq!(after, before);

    // Replace the canonical chain and most of the disk under the arena.
    for block in 0..12 {
        commit(&db, &mut world, &filler(block));
        if block % 3 == 2 {
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
    }
    commit(
        &db,
        &mut world,
        &[Op::Delete(0), Op::Delete(1), Op::Wipe(2, vec![])],
    );
    db.checkpoint_through(db.head_block().hash).unwrap();
    db.clear_cache();
    steps[3..].iter().for_each(|ops| advance(ops));
}

/// Steps with their deltas, and the same chain on branches with the parent hash written as a slot.
struct Chain {
    steps: Vec<SimChainStep>,
    branch: StateBranch,
    updates: Vec<FlatBlockUpdate>,
}

fn sealed(index: usize, root: H256) -> H256 {
    keccak256(&[root.0.as_slice(), &index.to_be_bytes()].concat())
}

/// `history` holds the parent hashes. It may be missing, deleted or wiped by a step.
fn history_chain(branch: StateBranch, world: &World, chain: &[Vec<Op>], first: H256) -> Chain {
    let history = (acct(900), slot(901));
    let (mut world, mut branch) = (world.clone(), branch);
    let mut parent_hash = first;
    let (mut steps, mut updates) = (vec![], vec![]);
    for (i, ops) in chain.iter().enumerate() {
        let mut update = world.step(branch.block(), 1, ops);
        if i % 3 == 0 {
            // A value simulated before the real hash was known. The injected one replaces it.
            update
                .storage
                .push((history.0, vec![(history.1, Some(U256::from_u64(77)))]));
        }
        steps.push(SimChainStep {
            block_number: update.block_number,
            block_hash: update.block_hash,
            accounts: update.accounts.clone(),
            storage: update.storage.clone(),
            wiped_storages: update.wiped_storages.clone(),
            parent_hash_slot: (i != 4).then_some(history),
        });
        if i != 4 {
            let value = U256::from_be_bytes(parent_hash.0);
            update
                .storage
                .push((history.0, vec![(history.1, Some(value))]));
        }
        branch.apply_mut(&update).unwrap();
        parent_hash = sealed(i, branch.state_root());
        updates.push(update);
    }
    Chain {
        steps,
        branch,
        updates,
    }
}

#[test]
fn chains_store_each_parent_hash_in_the_next_block() {
    for (create, first) in [
        (Database::create_v4 as Create, keccak256(b"parent")),
        (Database::create_v6, keccak256(b"parent")),
        // A zero hash is a deletion, like any other zero value.
        (Database::create_v6, H256::ZERO),
    ] {
        let db = database(create);
        let mut world = World::default();
        commit(&db, &mut world, &seed());
        let mut ops = transitions(16);
        ops[6].push(Op::Wipe(900, vec![(3, 3)]));
        ops[9].push(Op::Delete(900));
        let (mut arena, branch) = begin(&db, At::Head);
        let expected = history_chain(branch, &world, &ops, first);
        let mut asked = vec![];
        let roots = arena
            .apply_chain(first, expected.steps, |index, root| {
                asked.push((index, root));
                Ok::<_, ()>(sealed(index, root))
            })
            .unwrap();
        assert_eq!(arena.block(), expected.branch.block());
        assert_eq!(roots.len(), 16);
        assert!(asked.iter().map(|a| a.0).eq(0..16));
        for (update, (roots, asked)) in expected.updates.into_iter().zip(roots.iter().zip(&asked)) {
            let block = db.commit_flat_v2(update).unwrap().visible.block;
            assert_eq!((roots.0, asked.1), (block.state_root, block.state_root));
        }
        assert_eq!(db.head_block(), arena.block());
    }
}

#[test]
fn chains_reject_bad_heights_first_and_stop_at_a_failed_callback() {
    let db = database(Database::create_v6);
    let mut world = World::default();
    commit(&db, &mut world, &seed());
    let first = keccak256(b"parent");
    let ops = transitions(5);
    let (_, branch) = begin(&db, At::Head);
    let Chain { steps, updates, .. } = history_chain(branch, &world, &ops, first);

    let limits = SimArenaLimits {
        max_depth: 5,
        ..LIMITS
    };
    let mut arena = db.begin_sim_arena(At::Head, limits).unwrap();
    let base = arena.block();
    let mut gap = steps.clone();
    gap[3].block_number += 1;
    let mut long = steps.clone();
    long.push(SimChainStep {
        block_number: long[4].block_number + 1,
        ..long[4].clone()
    });
    for chain in [gap, long] {
        let result = arena.apply_chain(first, chain, |_, _| -> Result<H256, ()> { panic!() });
        assert!(matches!(
            result,
            Err(SimChainError::Branch(
                BranchError::InvalidHeight { .. } | BranchError::DepthLimit { limit: 5 }
            ))
        ));
        assert_eq!(
            (arena.block(), arena.depth(), arena.estimated_bytes()),
            (base, 0, 0)
        );
    }

    let result = arena.apply_chain(first, steps.clone(), |index, root| {
        if index == 2 {
            Err("sealing failed")
        } else {
            Ok(sealed(index, root))
        }
    });
    assert!(matches!(
        result,
        Err(SimChainError::Callback("sealing failed"))
    ));
    // The third block was applied, so the caller can seal it and go on from there.
    assert_eq!(
        (arena.depth(), arena.block().hash),
        (3, steps[2].block_hash)
    );
    let resume = sealed(2, arena.state_root());
    let seal = |index, root| Ok::<_, ()>(sealed(index + 3, root));
    arena
        .apply_chain(resume, steps[3..].to_vec(), seal)
        .unwrap();
    for update in updates {
        db.commit_flat_v2(update).unwrap();
    }
    assert_eq!(db.head_block(), arena.block());
}

#[test]
fn rejected_steps_leave_the_arena_unchanged() {
    let db = database(Database::create_v6);
    let mut world = World::default();
    commit(&db, &mut world, &seed());
    let limits = SimArenaLimits {
        max_depth: 3,
        max_arena_bytes: 300_000,
    };
    let mut arena = db.begin_sim_arena(At::Head, limits).unwrap();
    let ops = transitions(4);
    arena
        .apply_step(&world.step(arena.block(), 1, &ops[0]))
        .unwrap();
    let state = |arena: &SimulationMerkleArena| {
        (
            arena.block(),
            arena.depth(),
            arena.estimated_bytes(),
            arena.state_root(),
        )
    };
    let before = state(&arena);
    let valid = world.clone().step(arena.block(), 1, &ops[1]);
    let mut orphan = valid.clone();
    orphan.parent.hash = H256::ZERO;
    let mut gap = valid.clone();
    gap.block_number += 1;
    let accounts = (1_000..3_000)
        .map(|i| Op::Set(i, 1, false))
        .collect::<Vec<_>>();
    let huge = world.clone().step(arena.block(), 1, &accounts);
    let mut kinds = vec![];
    for update in [&orphan, &gap, &huge] {
        kinds.push(match arena.apply_step(update).unwrap_err() {
            BranchError::Database(DbError::ParentMismatch { .. }) => 0,
            BranchError::InvalidHeight { .. } => 1,
            BranchError::OverlayLimit { limit: 300_000 } => 2,
            other => panic!("{other}"),
        });
        assert_eq!(state(&arena), before);
    }
    assert_eq!(kinds, [0, 1, 2]);

    // A second delta may continue the same height, as on a branch, but not the first one.
    let mut again = world.step(arena.block(), 2, &ops[1]);
    again.block_number -= 1;
    arena.apply_step(&again).unwrap();
    arena
        .apply_step(&world.step(arena.block(), 1, &ops[2]))
        .unwrap();
    assert_eq!(arena.state_root(), world.root());
    let last = world.clone().step(arena.block(), 1, &ops[3]);
    let before = state(&arena);
    let result = arena.apply_step(&last);
    assert!(matches!(result, Err(BranchError::DepthLimit { limit: 3 })));
    assert_eq!(state(&arena), before);
    let mut fresh = db.begin_sim_arena(At::Head, limits).unwrap();
    let mut same_height = World::default().step(fresh.block(), 1, &[]);
    same_height.block_number -= 1;
    let result = fresh.apply_step(&same_height);
    assert!(matches!(result, Err(BranchError::InvalidHeight { .. })));
}

/// Fail every page in turn. A step then either changed nothing, and works once the page is back, or
/// poisoned the arena for good. It never returns a wrong root.
#[test]
fn read_faults_never_leave_a_usable_half_applied_state() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create_v6(store.clone(), config(), genesis()).unwrap();
    let mut world = World::default();
    let base = commit(&db, &mut world, &seed());
    db.checkpoint_through(base.hash).unwrap();
    let steps = transitions(2);
    let (mut unchanged, mut poisoned) = (0, 0);
    for page in 2..store.stable_page_count() {
        db.clear_cache();
        let mut world = world.clone();
        let mut arena = db.begin_sim_arena(At::Head, LIMITS).unwrap();
        db.clear_cache();
        store.set_read_fault(page, Some(InjectedFault::IoError("page".into())));
        for ops in &steps {
            let update = world.step(arena.block(), 1, ops);
            let before = (arena.block(), arena.estimated_bytes());
            let failed = arena.apply_step(&update).is_err();
            store.set_read_fault(page, None);
            if !failed {
                assert_eq!(arena.state_root(), world.root());
            } else if arena.account_storage_root(acct(0)).is_ok() {
                unchanged += 1;
                assert_eq!((arena.block(), arena.estimated_bytes()), before);
                assert_eq!(arena.apply_step(&update).unwrap().0, world.root());
            } else {
                poisoned += 1;
                assert_eq!(arena.block(), before.0);
                let error = arena.apply_step(&update).unwrap_err();
                assert!(matches!(
                    error,
                    BranchError::Database(DbError::StateUnavailable)
                ));
                break;
            }
        }
        store.clear_faults();
    }
    assert!(unchanged > 0 && poisoned > 0, "{unchanged} {poisoned}");
}

#[test]
fn arenas_can_move_between_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<SimulationMerkleArena>();
}

#[test]
fn legacy_databases_are_rejected() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create(store, config(), genesis(), None).unwrap();
    assert!(db.begin_sim_arena(At::Head, LIMITS).is_err());
}

/// `commit_block` publishes no anchors, so a root computed on top of it would miss its changes
/// unless the next step touched the same buckets.
#[test]
fn blocks_committed_without_anchors_are_refused() {
    // Format v6 rejects `commit_block` itself.
    let formats: [(&str, Create); 4] = [
        ("v2", Database::create_v2),
        ("v3", Database::create_v3),
        ("v4", Database::create_v4),
        ("v5", Database::create_v5),
    ];
    for (format, create) in formats {
        let db = database(create);
        assert_eq!(begin(&db, At::Head).0.state_root(), EMPTY_TRIE_HASH);

        let mut world = World::default();
        commit(&db, &mut world, &SPARSE.map(|a| Op::Set(a, 1, false)));
        let anchored_head = commit(&db, &mut world, &[Op::Set(SPARSE[6], 2, false)]);
        let (mut arena, mut branch) = begin(&db, At::Head);
        let anchored = world.clone();

        let changed = SPARSE[0];
        let update = world.step(anchored_head, 0, &[Op::Set(changed, 3, false)]);
        let head = BlockId {
            number: update.block_number,
            hash: update.block_hash,
            state_root: world.root(),
        };
        let state = AccountState {
            storage_root: world.storage_root(changed).unwrap(),
            ..world.0[&changed].0
        };
        db.commit_block(StateDiff {
            parent: anchored_head,
            block: head,
            state_updates: vec![PathUpdate::FlatAccount {
                account: acct(changed),
                state: Some(state),
            }],
            storage_updates: vec![],
            wiped_storages: vec![],
        })
        .unwrap();
        assert_eq!(db.head_block(), head);
        assert_ne!(head.state_root, anchored_head.state_root);

        let refused = |stage: &str| {
            for result in [
                db.begin_sim_arena(At::Head, LIMITS).map(|_| "arena"),
                db.begin_branch(At::Head, BRANCH_LIMITS).map(|_| "branch"),
            ] {
                let Err(DbError::Diff(DiffError::StateRootMismatch { expected, actual })) = result
                else {
                    panic!("{format} {stage}: {result:?}");
                };
                assert_eq!(expected, head.state_root, "{format} {stage}");
                // The anchors still describe the last block that wrote them.
                assert_eq!(actual, anchored_head.state_root, "{format} {stage}");
            }
        };
        refused("in the ring");

        // The block below still has its anchors. The first step changes another bucket than the
        // legacy block did, and the second one the same.
        let chain = [
            vec![Op::Set(SPARSE[7], 4, false)],
            vec![Op::Set(changed, 5, true), Op::Delete(SPARSE[2])],
        ];
        run(&db, At::BlockHash(anchored_head.hash), &anchored, &chain);

        db.checkpoint_through(head.hash).unwrap();
        assert_eq!(db.active_overlay_count(), 0);
        refused("checkpointed");

        // Handles pinned before the legacy block do not see it.
        let mut world = anchored;
        for ops in &chain {
            let update = world.step(arena.block(), 1, ops);
            let roots = arena.apply_step(&update).unwrap();
            branch.apply_mut(&update).unwrap();
            check_roots(&roots, &branch, &update);
            assert_eq!(roots.0, world.root(), "{format}");
        }
    }
}

fn op() -> impl Strategy<Value = Op> {
    let account = || prop_oneof![3 => 0..6u16, 2 => 6..48u16];
    let writes = |max| prop::collection::vec((0..140u16, 0..4u64), 0..max);
    prop_oneof![
        3 => (account(), 0..5u64, any::<bool>()).prop_map(|(a, b, c)| Op::Set(a, b, c)),
        6 => (account(), writes(40)).prop_map(|(a, w)| Op::Store(a, w)),
        2 => account().prop_map(Op::Delete),
        2 => (account(), writes(30)).prop_map(|(a, w)| Op::Wipe(a, w)),
    ]
}

fn blocks(len: std::ops::RangeInclusive<usize>) -> impl Strategy<Value = Vec<Vec<Op>>> {
    prop::collection::vec(prop::collection::vec(op(), 0..10), len)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, ..Default::default() })]

    #[test]
    fn random_chains_match_branches(
        canonical in blocks(0..=12),
        chain in blocks(1..=12),
        durable in 0usize..14,
        history in 0usize..4,
        old_format in any::<bool>(),
    ) {
        let db = database(if old_format { Database::create_v4 } else { Database::create_v6 });
        let mut world = World::default();
        let mut states = vec![(commit(&db, &mut world, &seed()), world.clone())];
        for ops in &canonical {
            states.push((commit(&db, &mut world, ops), world.clone()));
        }
        let durable = durable.min(states.len());
        if durable > 0 {
            db.checkpoint_through(states[durable - 1].0.hash).unwrap();
        }
        let start = (states.len() - 1).saturating_sub(history).max(durable.max(1) - 1);
        let (base, world) = &states[start];
        let at = if start + 1 == states.len() { At::Head } else { At::BlockHash(base.hash) };
        run(&db, at, world, &chain);

        let first = keccak256(b"parent");
        let (mut arena, branch) = begin(&db, at);
        let expected = history_chain(branch, world, &chain, first);
        let seal = |index, root| Ok::<_, ()>(sealed(index, root));
        let roots = arena.apply_chain(first, expected.steps, seal).unwrap();
        prop_assert_eq!(arena.block(), expected.branch.block());

        db.rollback_to_block(*base).unwrap();
        for (update, roots) in expected.updates.into_iter().zip(roots) {
            let receipt = db.commit_flat_v2(update).unwrap();
            prop_assert_eq!(receipt.state_root, roots.0);
        }
    }
}
