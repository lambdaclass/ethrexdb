//! Tests that need the internals: what is read from the base, how prefixes split, and the byte
//! accounting. `tests/sim_arena.rs` covers the public behavior on more kinds of snapshots.
use super::super::fixture::*;
use super::super::{BranchLimits, Config, PreIndexedBlockUpdate, StateBranch};
use super::*;
use crate::keccak256;
use crate::merkle_v2::{COLOC_DEEP_CACHE_MIN_BYTES, MptChildRef, V2DeepAnchorCache};
use proptest::prelude::*;
use std::cell::Cell;

thread_local! {
    /// Reads of the base snapshot on this thread.
    pub(super) static BASE_READS: Cell<usize> = const { Cell::new(0) };
}

const UNLIMITED: SimArenaLimits = SimArenaLimits {
    max_depth: usize::MAX,
    max_arena_bytes: usize::MAX,
};

impl<V: Copy + PartialEq> Trie<V> {
    fn row_counts(&self) -> impl Iterator<Item = usize> {
        self.nodes.values().filter_map(|node| match &node.body {
            Body::Rows(rows) => Some(rows.len()),
            Body::Split { .. } => None,
        })
    }

    /// Recompute the byte count, and check that no node was left in the middle of an update.
    fn recount<S: Source<Value = V>>(&self) -> usize {
        for (cp, node) in &self.nodes {
            assert_eq!(node.dirty, 0);
            let Children { summaries, refs } = node.children.as_ref().unwrap();
            check_refs(cp.len(), refs, |nib| summaries.get_summary(nib));
        }
        let rows: usize = self.row_counts().sum();
        let bytes = rows * Self::ROW_BYTES + self.nodes.len() * Self::node_bytes::<S>();
        assert_eq!(self.bytes, bytes);
        bytes
    }
}

/// Every reference that a node at `depth` would use again has to be that of its current child, and
/// a branch has to have all of them.
fn check_refs(depth: usize, refs: &BranchRefs, child: impl Fn(usize) -> SubtreeSummary) {
    let children: [SubtreeSummary; 16] = std::array::from_fn(child);
    let live = children.iter().filter(|c| **c != SubtreeSummary::Empty);
    let branch = live.count() >= 2;
    for (nib, child) in children.iter().enumerate() {
        match refs.fresh(nib) {
            Some(child_ref) => assert_eq!(child_ref, child.to_child_ref(depth + 1)),
            None => assert!(!branch, "a hashed branch has a stale child"),
        }
    }
}

impl SimulationMerkleArena {
    /// Compare the sparse upper levels with ones rebuilt from all `D = 3` summaries.
    fn check_upper(&self) {
        let base = &self.base_upper;
        let mut l3: HashMap<usize, SubtreeSummary> = self
            .base_l3
            .iter()
            .map(|(index, summary)| (index, summary.clone()))
            .collect();
        l3.extend(self.working_l3.iter().map(|(&i, s)| (i, s.clone())));
        let anchors = &self.anchors;
        let full = anchors.compute_upper_levels(
            || l3.iter().map(|(&index, summary)| (index, summary)),
            |index| l3.get(&index),
            &[],
            None,
        );
        assert_eq!(self.state_root(), full.root);
        let upper = |depth: usize, index: usize| {
            let cp = CompactAnchorPrefix::from_bucket_index(index, depth);
            match self.working_upper.get(&cp) {
                Some(node) => &node.summary,
                None if depth == 2 => &base.level2[index],
                None => &base.level1[index],
            }
        };
        // The same branch can be marked as split or not, so compare what a parent sees.
        for (index, summary) in full.level2.iter().enumerate() {
            assert_eq!(upper(2, index).to_child_ref(2), summary.to_child_ref(2));
        }
        for (index, summary) in full.level1.iter().enumerate() {
            assert_eq!(upper(1, index).to_child_ref(1), summary.to_child_ref(1));
        }
        for (cp, node) in &self.working_upper {
            check_refs(cp.len(), &node.refs, |nib| {
                let index = cp.bucket_index() * 16 + nib;
                match cp.len() {
                    2 => l3.get(&index).unwrap_or(&anchors.level3[index]).clone(),
                    depth => upper(depth + 1, index).clone(),
                }
            });
        }
    }

    fn recount(&self) -> usize {
        self.check_upper();
        let accounts = self.accounts.values().flatten();
        let storage: usize = accounts
            .map(|a| a.storage.recount::<StorageSource<'_>>())
            .sum();
        storage
            + self.state.recount::<StateSource<'_>>()
            + self.accounts.len() * ACCOUNT_BYTES
            + self.working_l3.len() * L3_BYTES
            + self.working_upper.len() * UPPER_BYTES
    }
}

/// Apply `update` to both and compare every root with each other and with the model.
fn step(
    arena: &mut SimulationMerkleArena,
    branch: &mut StateBranch,
    model: &Model,
    update: &FlatBlockUpdate,
) -> SimStepRoots {
    let roots = arena.apply_step(update).unwrap();
    branch.apply_mut(update).unwrap();
    assert_eq!(arena.block(), branch.block());
    assert_eq!((roots.0, arena.state_root()), (model.root(), model.root()));
    assert_eq!(arena.depth(), branch.depth());
    assert_eq!(arena.estimated_bytes(), arena.recount());

    let mut touched: Vec<_> = update.accounts.iter().map(|a| a.0).collect();
    touched.extend(update.storage.iter().map(|s| s.0));
    touched.extend(&update.wiped_storages);
    touched.sort_unstable();
    touched.dedup();
    assert!(roots.1.iter().map(|r| r.0).eq(touched));
    for acct in &update.wiped_storages {
        let account = arena.accounts[acct].as_ref();
        assert!(
            account.is_none_or(|a| a.base.is_none()),
            "a wiped account kept its base"
        );
    }
    for i in 0..=u8::MAX {
        let expected = model.account(i).map(|a| a.storage_root);
        assert_eq!(
            arena.account_storage_root(acct(i)).unwrap(),
            expected,
            "account {i}"
        );
        if let Ok(at) = roots.1.binary_search_by_key(&acct(i), |r| r.0) {
            assert_eq!(roots.1[at].1, expected, "account {i}");
        }
    }
    roots
}

fn begin(db: &Database) -> (SimulationMerkleArena, StateBranch) {
    let limits = BranchLimits {
        max_depth: usize::MAX,
        max_overlay_bytes: usize::MAX,
    };
    (
        db.begin_sim_arena(At::Head, UNLIMITED).unwrap(),
        db.begin_branch(At::Head, limits).unwrap(),
    )
}

const FORMATS: [Create; 5] = [
    Database::create_v2,
    Database::create_v3,
    Database::create_v4,
    Database::create_v5,
    Database::create_v6,
];

/// Every layout change, over a base with 27 overlays and over a fully checkpointed one.
#[test]
fn arena_matches_branches_and_commits_in_every_format() {
    std::thread::scope(|scope| {
        for (create, checkpoint_all) in FORMATS.iter().flat_map(|&c| [(c, false), (c, true)]) {
            scope.spawn(move || {
                let (db, blocks) = layered_in(create, config());
                if checkpoint_all {
                    db.checkpoint_through(db.head_block().hash).unwrap();
                }
                let mut model = blocks.last().unwrap().1.clone();
                let (mut arena, mut branch) = begin(&db);
                let mut updates = vec![];
                for ops in layout_blocks().into_iter().chain(private_blocks()) {
                    let update = model.step(arena.block(), 0, &ops);
                    step(&mut arena, &mut branch, &model, &update);
                    updates.push(update);
                }
                for update in updates {
                    db.commit_flat_v2(update).unwrap();
                }
                assert_eq!(db.head_block(), arena.block());
            });
        }
    });
}

/// Where prefixes split must not matter, so extreme policies have to give the same roots.
#[test]
fn roots_do_not_depend_on_the_split_policy() {
    let (db, blocks) = layered(config());
    for threshold in [0, 1, 4, 64, usize::MAX] {
        let mut model = blocks.last().unwrap().1.clone();
        let (mut arena, mut branch) = begin(&db);
        arena.state_policy.threshold = threshold;
        arena.storage_policy.threshold = threshold;
        for ops in layout_blocks().into_iter().chain(private_blocks()) {
            let update = model.step(arena.block(), 0, &ops);
            step(&mut arena, &mut branch, &model, &update);
        }
        let accounts = arena.accounts.values().flatten();
        let slots = accounts.flat_map(|a| a.storage.row_counts()).max();
        let rows = slots.unwrap();
        // The base stays split where it was, but wiped contracts grow back as the policy says.
        assert!(
            threshold != usize::MAX || rows > super::super::V6_STORAGE_SPLIT_THRESHOLD,
            "{rows}"
        );
        assert!(threshold > 4 || rows <= 4, "{threshold} {rows}");
    }
}

#[test]
fn later_steps_do_not_read_the_base_again() {
    for checkpoint_all in [false, true] {
        let (db, blocks) = layered(config());
        if checkpoint_all {
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
        let mut model = blocks.last().unwrap().1.clone();
        let (mut arena, mut branch) = begin(&db);
        for block in 0..16u8 {
            let value = |s: u8| (s, 1 + (block * 7).wrapping_add(s) % 200);
            let slots = || (0..SLOTS).step_by(4).map(value).collect::<Vec<_>>();
            let mut ops = vec![
                Op::Write(0, slots()),
                Op::Write(5, slots()),
                Op::Write(6, (UNIFORM..UNIFORM + 40).step_by(3).map(value).collect()),
                Op::Write(61, slots()),
            ];
            ops.extend((9..ACCOUNTS).step_by(3).chain(SECOND).map(Op::Touch));
            // Deleting and recreating what is already loaded needs nothing from the base either.
            match block % 4 {
                1 => ops.push(Op::Delete(SECOND.start)),
                2 => ops.push(Op::Wipe(5, slots())),
                3 => ops.push(Op::Write(
                    0,
                    (0..SLOTS).step_by(4).map(|s| (s, 0)).collect(),
                )),
                _ => {}
            }
            let update = model.step(arena.block(), 0, &ops);
            BASE_READS.set(0);
            let before = db.cache_stats();
            let roots = arena.apply_step(&update).unwrap();
            let reads = BASE_READS.get();
            assert_eq!(reads > 0, block == 0, "block {block}: {reads}");
            if block > 0 {
                let after = db.cache_stats();
                assert_eq!((after.hits, after.misses), (before.hits, before.misses));
            }
            branch.apply_mut(&update).unwrap();
            assert_eq!((roots.0, roots.0), (branch.state_root(), model.root()));
        }
    }
}

/// Overlays store some leaves only as a hash. Such a leaf has to come back with its value when it is
/// the last one below a branch, whether or not a step rewrote it before.
#[test]
fn hashed_leaves_survive_the_loss_of_their_siblings() {
    let cluster = || (0..ACCOUNTS).step_by(3);
    let mut materialized = 0;
    for survivor in cluster() {
        for (edit_first, durable) in [(false, false), (true, false), (false, true)] {
            let db = database(Database::create_v6, config());
            let mut model = Model::default();
            let ops: Vec<_> = (0..ACCOUNTS).chain(SECOND).map(Op::Touch).collect();
            let block = commit(&db, &mut model, 0, &ops);
            if durable {
                db.checkpoint_through(block.hash).unwrap();
            }
            let (mut arena, mut branch) = begin(&db);
            if edit_first {
                let update = model.step(arena.block(), 0, &[Op::Touch(survivor)]);
                step(&mut arena, &mut branch, &model, &update);
            }
            let others: Vec<_> = cluster()
                .filter(|&i| i != survivor)
                .map(Op::Delete)
                .collect();
            let update = model.step(arena.block(), 0, &others);
            HASHED_LEAVES.set(0);
            step(&mut arena, &mut branch, &model, &update);
            assert!(!edit_first && !durable || HASHED_LEAVES.get() == 0);
            materialized += HASHED_LEAVES.get();
            // The branch grows again around the survivor.
            let update = model.step(arena.block(), 0, &[Op::Touch(survivor), Op::Touch(0)]);
            step(&mut arena, &mut branch, &model, &update);
        }
    }
    assert!(materialized > 0);
}

thread_local! {
    pub(super) static HASHED_LEAVES: Cell<usize> = const { Cell::new(0) };
}

/// Slots from before a wipe or deletion must stay gone, including those the arena never loaded.
#[test]
fn wiped_slots_never_come_back_from_the_base() {
    let (db, blocks) = layered(config());
    for owner in [0, 1, 2, 5, 6] {
        for delete in [false, true] {
            for loaded_first in [false, true] {
                let mut model = blocks.last().unwrap().1.clone();
                let (mut arena, mut branch) = begin(&db);
                let mut run = |arena: &mut _, ops: &[Op]| {
                    let update = model.step(SimulationMerkleArena::block(arena), 0, ops);
                    step(arena, &mut branch, &model, &update);
                };
                if loaded_first {
                    run(&mut arena, &[Op::Write(owner, vec![(0, 9), (30, 9)])]);
                }
                let gone = if delete {
                    Op::Delete(owner)
                } else {
                    Op::Wipe(owner, vec![])
                };
                run(&mut arena, &[gone]);
                BASE_READS.set(0);
                // One write per former bucket. Only the account and state bucket may be read.
                for s in (0..SLOTS).step_by(7) {
                    run(&mut arena, &[Op::Write(owner, vec![(s, 3)])]);
                }
                assert_eq!(BASE_READS.get(), 0);
                run(
                    &mut arena,
                    &[Op::Wipe(owner, vec![(1, 1), (2, 2)]), Op::Touch(7)],
                );
            }
        }
    }
}

/// Splitting a prefix drops the summary of a child that lost its last row in the same step.
#[test]
fn a_split_forgets_children_that_the_same_step_emptied() {
    let nibble = |s: u8| slot(s).0.0[0] >> 4;
    let (gone, others) = (UNIFORM, UNIFORM + 1..=u8::MAX);
    let others: Vec<u8> = others.filter(|&s| nibble(s) != nibble(gone)).collect();
    for durable in [false, true] {
        let db = database(Database::create_v6, config());
        let mut model = Model::default();
        let first = others[..8].iter().map(|&s| (s, 1)).chain([(gone, 1)]);
        let block = commit(&db, &mut model, 0, &[Op::Write(0, first.collect())]);
        if durable {
            db.checkpoint_through(block.hash).unwrap();
        }
        let (mut arena, mut branch) = begin(&db);
        let storage = |arena: &SimulationMerkleArena| {
            let account = arena.accounts[&acct(0)].as_ref().unwrap();
            let root = &account.storage.nodes[&CompactAnchorPrefix::EMPTY];
            let refs = &root.children.as_ref().unwrap().refs;
            let split = matches!(root.body, Body::Split { .. });
            (split, refs.fresh(usize::from(nibble(gone))))
        };
        // Hash the branch while it still has the child.
        let update = model.step(arena.block(), 0, &[Op::Write(0, vec![(others[0], 2)])]);
        step(&mut arena, &mut branch, &model, &update);
        assert!(matches!(storage(&arena), (false, Some(r)) if !r.is_empty()));
        let grow = others[8..48].iter().map(|&s| (s, 3)).chain([(gone, 0)]);
        let update = model.step(arena.block(), 0, &[Op::Write(0, grow.collect())]);
        step(&mut arena, &mut branch, &model, &update);
        assert!(matches!(storage(&arena), (true, Some(r)) if r.is_empty()));
    }
}

/// Steps keep their own upper nodes, and only those above a changed bucket.
#[test]
fn upper_levels_of_the_base_are_shared_and_not_changed() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    // Head commits cache their upper levels. A historical block computes its own.
    for (at, state) in [(At::Head, 0), (At::BlockHash(blocks[20].0.hash), 1)] {
        if state == 1 {
            model = blocks[20].1.clone();
        }
        let mut arena = db.begin_sim_arena(at, UNLIMITED).unwrap();
        let mut levels = None;
        for i in 0..4 {
            let update = model.step(arena.block(), 0, &[Op::Touch(SECOND.start), Op::Touch(i)]);
            arena.apply_step(&update).unwrap();
            assert_eq!(arena.state_root(), model.root());
            arena.check_upper();
            let base = &arena.base_upper;
            let (level2, level1) = levels.get_or_insert_with(|| {
                let tip = db.inner.tip_l2_cache.load_full().unwrap();
                let shared = Arc::ptr_eq(&tip.upper.level2, &base.level2);
                assert_eq!(shared, state == 0);
                (Arc::clone(&base.level2), Arc::clone(&base.level1))
            });
            assert!(Arc::ptr_eq(level2, &base.level2) && Arc::ptr_eq(level1, &base.level1));
        }
        let buckets: std::collections::BTreeSet<_> = arena.working_l3.keys().copied().collect();
        let above = |bits: usize| {
            let nodes: std::collections::BTreeSet<_> = buckets.iter().map(|b| b >> bits).collect();
            nodes.len()
        };
        assert_eq!(arena.working_upper.len(), above(4) + above(8) + above(12));
    }
}

/// What an anchor means, whether its leaves are stored with their value or only as a hash.
fn meaning(
    anchor: Option<SubtreeSummary>,
    depth: usize,
) -> Option<(H256, Vec<(bool, MptChildRef)>)> {
    let anchor = anchor?;
    let children = anchor.inline_children().map(|children| {
        (0..16)
            .map(|nib| {
                let child = children.get_summary(nib);
                (child.is_split(), child.to_child_ref(depth + 1))
            })
            .collect()
    });
    Some((
        anchor.to_child_ref(depth).to_root_hash(),
        children.unwrap_or_default(),
    ))
}

/// Big enough for the cache of co-located anchors. Pages are only allocated when they are used.
fn big_cache() -> Config {
    let config = config()
        .cache_bytes(COLOC_DEEP_CACHE_MIN_BYTES)
        .preallocate_page_frames(false);
    assert_eq!(config.hot_subtree_cache_bytes, 1 << 20);
    config
}

/// `snap` with another deep cache.
fn with_deep(snap: &ReadSnapshot, deep: Option<V2DeepAnchorCache>) -> ReadSnapshot {
    let anchors = snap.v2_anchors.as_ref().unwrap();
    let mut snap = snap.clone();
    snap.v2_anchors = Some(Arc::new(V2StateAnchorCache {
        physical_root: anchors.physical_root,
        level3: anchors.level3.clone(),
        level2: anchors.level2.clone(),
        level1: anchors.level1.clone(),
        root: anchors.root.clone(),
        deep: deep.map(Arc::new),
    }));
    snap
}

/// Compare every routed anchor lookup of `snap` with one that has no deep cache. Returns how many
/// co-located storage and state anchors exist.
fn check_lookups(snap: &ReadSnapshot) -> [usize; 2] {
    let cold = with_deep(snap, None);
    let mut found = [0; 2];
    let prefixes = |hash: &H256| {
        let path = NibblePath::from_h256(hash);
        (0..=CompactAnchorPrefix::MAX_LEN).map(move |depth| path.slice(0, depth))
    };
    for owner in 0..12 {
        let row = snap.account_row(acct(owner)).unwrap();
        // The generations of recreated storage are not known here, so also try others.
        let current = row.map_or(1, |row| row.storage_generation);
        for generation in [current, current + 1, current.saturating_sub(1)] {
            for prefix in (0..SLOTS)
                .step_by(7)
                .chain([UNIFORM, UNIFORM + 1])
                .flat_map(|s| prefixes(&slot(s).0).take(4).collect::<Vec<_>>())
            {
                for colocated in [true, false] {
                    let lookup = |snap| {
                        let anchor = lookup_storage_anchor_v2_routed(
                            snap,
                            acct(owner),
                            generation,
                            prefix,
                            colocated,
                            None,
                        );
                        meaning(anchor.unwrap(), prefix.len())
                    };
                    let expected = lookup(&cold);
                    // The first lookup may fill the cache, and the second one uses it.
                    assert_eq!(lookup(snap), expected, "account {owner} {prefix:?}");
                    assert_eq!(lookup(snap), expected, "account {owner} {prefix:?}");
                    found[0] += usize::from(colocated && expected.is_some());
                }
            }
        }
    }
    for i in [0, 1, 2, 3, 5, 9, SECOND.start, SECOND.start + 1] {
        for prefix in prefixes(&acct(i).0).skip(DEFAULT_STATE_ANCHOR_DEPTH) {
            for colocated in [true, false] {
                let lookup = |snap| {
                    let anchor = lookup_state_anchor_v2_routed(snap, prefix, colocated, None);
                    meaning(anchor.unwrap(), prefix.len())
                };
                let expected = lookup(&cold);
                assert_eq!(lookup(snap), expected, "{prefix:?}");
                assert_eq!(lookup(snap), expected, "{prefix:?}");
                found[1] += usize::from(colocated && expected.is_some());
            }
        }
    }
    found
}

fn deep(snap: &ReadSnapshot) -> &V2DeepAnchorCache {
    let deep = super::super::snap_deep_cache(snap).unwrap();
    assert!(deep.coloc_enabled());
    deep
}

/// The durable co-located anchors of a snapshot come from the deep cache once they were read, and
/// overlays, wipes, checkpoints and old snapshots never see one that is not theirs.
#[test]
fn colocated_anchors_are_cached_until_a_checkpoint_replaces_them() {
    let db = database(Database::create_v6, big_cache());
    let mut model = Model::default();
    let uniform = |n: u8, value: u8| (UNIFORM..UNIFORM + n).map(|s| (s, value)).collect();
    let mut ops: Vec<_> = (0..ACCOUNTS).chain(SECOND).map(Op::Touch).collect();
    ops.extend([6, 7, 8].map(|a| Op::Write(a, uniform(44, 1))));
    ops.push(Op::Write(0, (0..SLOTS).map(|s| (s, 1)).collect()));
    let block = commit(&db, &mut model, 0, &ops);
    db.checkpoint_through(block.hash).unwrap();

    let (owner, root, cp) = (6, NibblePath::empty(), CompactAnchorPrefix::EMPTY);
    let pinned = || db.begin_sim_arena(At::Head, UNLIMITED).unwrap().snap;
    let generation = |snap: &ReadSnapshot| {
        let row = snap.account_row(acct(owner)).unwrap().unwrap();
        row.storage_generation
    };
    let storage = |snap: &ReadSnapshot, generation| {
        lookup_storage_anchor_v2_routed(snap, acct(owner), generation, root, true, None).unwrap()
    };
    // Twenty accounts share six nibbles, so the split bucket at that depth is a leaf one.
    let state_prefix = NibblePath::from_account(acct(0)).slice(0, 6);
    let state_cp = compact(&state_prefix).unwrap();
    let state = |snap: &ReadSnapshot| {
        lookup_state_anchor_v2_routed(snap, state_prefix, true, None).unwrap()
    };

    // A lookup fills an empty cache, but only with split anchors that exist.
    let durable = pinned();
    let first = generation(&durable);
    let empty = V2DeepAnchorCache::new_for_cache_bytes(COLOC_DEEP_CACHE_MIN_BYTES);
    let fresh = with_deep(&durable, empty);
    assert!(deep(&fresh).get_coloc_storage(acct(owner), cp).is_none());
    assert!(deep(&fresh).get_coloc_state(state_cp).is_none());
    let old_storage = storage(&fresh, first).unwrap();
    let old_state = state(&fresh).unwrap();
    let cached = deep(&fresh).get_coloc_storage(acct(owner), cp);
    assert_eq!(cached, Some((first, old_storage.clone())));
    let cached = deep(&fresh).get_coloc_state(state_cp);
    assert_eq!(cached, Some(old_state.clone()));

    // The next one is served from it.
    let marked = |anchor: &SubtreeSummary| match anchor.clone() {
        SubtreeSummary::SplitBranch16 {
            branch_path,
            children,
            child_heap_bytes,
            ..
        } => SubtreeSummary::SplitBranch16 {
            branch_path,
            branch_ref: MptChildRef::Hash(keccak256(b"marked")),
            children,
            child_heap_bytes,
        },
        other => panic!("{other:?}"),
    };
    let (marked_storage, marked_state) = (marked(&old_storage), marked(&old_state));
    let mark = |snap: &ReadSnapshot, storage: &SubtreeSummary, state: &SubtreeSummary| {
        deep(snap).insert_coloc_storage(acct(owner), cp, first, storage.clone());
        deep(snap).insert_coloc_state(state_cp, state.clone());
    };
    mark(&durable, &marked_storage, &marked_state);
    assert_eq!(storage(&durable, first), Some(marked_storage.clone()));
    assert_eq!(storage(&durable, first + 1), None);
    assert_eq!(state(&durable), Some(marked_state.clone()));

    // Overlays hide the marked anchors: first changed ones, then a wipe, then recreated slots.
    let steps = [
        vec![Op::Write(owner, uniform(3, 9)), Op::Touch(0)],
        vec![Op::Wipe(owner, vec![]), Op::Delete(3)],
        vec![Op::Write(owner, uniform(40, 5)), Op::Touch(3)],
    ];
    let mut snaps = vec![durable];
    for (i, ops) in steps.iter().enumerate() {
        commit(&db, &mut model, 0, ops);
        let snap = pinned();
        let generation = generation(&snap);
        let got = storage(&snap, generation);
        let storage_root = model.account(owner).unwrap().storage_root;
        assert_eq!(
            got.map(|a| a.to_root_hash()),
            (i != 1).then_some(storage_root)
        );
        assert_eq!(storage(&snap, first).is_some(), generation == first);
        assert_eq!(generation == first, i == 0);
        let got = meaning(state(&snap), 6);
        assert_eq!(got, meaning(state(&with_deep(&snap, None)), 6), "step {i}");
        assert!(got.is_some() && got != meaning(Some(old_state.clone()), 6));
        snaps.push(snap);
    }
    mark(&snaps[0], &old_storage, &old_state);

    // Every snapshot keeps its own anchors while checkpoints move the cache ahead of it.
    let mut found = [0; 2];
    for block in 0..=3u8 {
        for snap in &snaps {
            let anchors = check_lookups(snap);
            found = [found[0] + anchors[0], found[1] + anchors[1]];
        }
        let (mut arena, mut branch) = begin(&db);
        let mut simulated = model.clone();
        for ops in layout_blocks().iter().take(4) {
            let update = simulated.step(arena.block(), 0, ops);
            step(&mut arena, &mut branch, &simulated, &update);
        }
        if block == 3 {
            break;
        }
        db.checkpoint_through(db.head_block().hash).unwrap();
        snaps.push(pinned());
        let ops = match block {
            0 => vec![Op::Wipe(owner, uniform(44, 7)), Op::Delete(9)],
            1 => vec![
                Op::Delete(owner),
                Op::Write(7, uniform(30, 0)),
                Op::Touch(9),
            ],
            _ => vec![Op::Write(owner, uniform(30, 2)), Op::Wipe(8, vec![])],
        };
        commit(&db, &mut model, 0, &ops);
        snaps.push(pinned());
    }
    assert!(found.iter().all(|&n| n > 50), "{found:?}");
}

#[test]
fn storage_without_a_base_cannot_read_the_snapshot() {
    let source = StorageSource {
        acct: acct(0),
        base: None,
    };
    let (root, cp) = (NibblePath::empty(), CompactAnchorPrefix::EMPTY);
    let mut out = std::array::from_fn(|_| SubtreeSummary::Empty);
    assert!(matches!(
        source.anchor(root, false),
        Err(DbError::StateUnavailable)
    ));
    assert!(matches!(
        source.bucket(root, cp),
        Err(DbError::StateUnavailable)
    ));
    assert!(matches!(
        source.child_anchors(&[], &mut out),
        Err(DbError::StateUnavailable)
    ));
}

/// Serves the base the way older anchors store it: a split prefix has only its own reference, and
/// its 16 children are separate rows.
struct SeparateChildren<'a>(StorageSource<'a>);

fn without_children(summary: SubtreeSummary) -> SubtreeSummary {
    match summary {
        SubtreeSummary::SplitBranch16 {
            branch_path,
            branch_ref,
            ..
        } => SubtreeSummary::SplitBranchAt {
            branch_path,
            branch_ref,
        },
        other => other,
    }
}

impl Source for SeparateChildren<'_> {
    type Value = U256;
    const CHILD_HEAP_BYTES: usize = 0;

    fn summary(rows: &[Row<U256>]) -> SubtreeSummary {
        StorageSource::summary(rows)
    }

    fn decode(value_rlp: &[u8]) -> Option<U256> {
        StorageSource::decode(value_rlp)
    }

    fn anchor(&self, prefix: NibblePath, colocated: bool) -> DbResult<Option<SubtreeSummary>> {
        // The old marker does not say where the anchor lives, so look in both trees.
        let anchor = match self.0.anchor(prefix, colocated)? {
            None => self.0.anchor(prefix, !colocated)?,
            anchor => anchor,
        };
        Ok(anchor.map(without_children))
    }

    fn child_anchors(
        &self,
        children: &[(usize, NibblePath)],
        out: &mut [SubtreeSummary; 16],
    ) -> DbResult<()> {
        for &(nib, prefix) in children {
            let rows = self.0.bucket(prefix, compact(&prefix)?)?;
            let mut rows: std::collections::BTreeMap<_, _> = rows
                .rows
                .into_iter()
                .map(|(p, v)| (p, Some(v)))
                .chain(rows.newer)
                .collect();
            rows.retain(|_, v| v.is_some());
            let rows: Vec<_> = rows
                .into_iter()
                .filter_map(|(p, v)| Some((p, v?)))
                .collect();
            out[nib] = match self.anchor(prefix, false)? {
                Some(split) => split,
                None => StorageSource::summary(&rows),
            };
        }
        Ok(())
    }

    fn bucket(&self, prefix: NibblePath, cp: CompactAnchorPrefix) -> DbResult<Bucket<U256>> {
        self.0.bucket(prefix, cp)
    }
}

#[test]
fn split_anchors_with_separate_children_are_loaded() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let (arena, _) = begin(&db);
    let owner = 0;
    let row = arena.snap.account_row(acct(owner)).unwrap().unwrap();
    let source = || StorageSource {
        acct: acct(owner),
        base: Some((&arena.snap, row.storage_generation)),
    };
    let known = SeparateChildren(source())
        .anchor(NibblePath::empty(), false)
        .unwrap();
    assert!(
        known
            .as_ref()
            .is_some_and(|k| k.is_split() && k.inline_children().is_none())
    );
    let mut job = [Job {
        source: SeparateChildren(source()),
        trie: Trie::default(),
        roots: vec![],
    }];
    let mut budget = Budget {
        used: 0,
        limit: usize::MAX,
    };
    // Write next to single rows, over them, and into every kind of child.
    let steps = [
        vec![(3, 9), (100, 1)],
        vec![(95, 0), (0, 5), (6, 0)],
        vec![(12, 1), (77, 0)],
    ]
    .map(|writes| {
        let update = model.step(arena.block(), 0, &[Op::Write(owner, writes)]);
        let slots = normalize(&update).remove(0).slots;
        (slots, model.account(owner).unwrap().storage_root)
    });
    for (slots, expected) in &steps {
        job[0].roots = vec![Root {
            prefix: NibblePath::empty(),
            known: known.clone(),
            exact: true,
            writes: slots,
            summary: SubtreeSummary::Empty,
        }];
        update_tries(&mut job, arena.storage_policy, &mut budget).unwrap();
        assert_eq!(job[0].roots[0].summary.to_root_hash(), *expected);
    }
    let splits = job[0].trie.nodes.values();
    let inexact = splits
        .filter(|n| matches!(n.body, Body::Split { exact: false }))
        .count();
    assert!(inexact >= 3, "{inexact}");
}

#[test]
fn storage_roots_resolve_without_an_anchor_location() {
    let (db, _) = layered(config());
    let (arena, _) = begin(&db);
    let mut kinds = [0; 4];
    for owner in 0..=7 {
        let Some((row, loc)) = arena.snap.account_row_with_loc(acct(owner)).unwrap() else {
            continue;
        };
        kinds[loc as usize] += 1;
        let source = StorageSource {
            acct: acct(owner),
            base: Some((&arena.snap, row.storage_generation)),
        };
        let root = |anchor_loc| {
            let account = WorkingAccount {
                state: row.account,
                generation: row.storage_generation,
                base: Some(AccountBase {
                    generation: row.storage_generation,
                    anchor_loc,
                }),
                storage: Trie::default(),
            };
            source.root(&account).unwrap()
        };
        assert_eq!(
            root(StorageAnchorLoc::Unknown),
            root(loc),
            "account {owner}"
        );
    }
    assert!(kinds[1..].iter().all(|&n| n > 0), "{kinds:?}");
}

/// A step that runs out of budget at any point poisons the arena, and one rejected before changes
/// nothing. Walk the limit across the whole cost of a step to hit every charge.
#[test]
fn every_budget_shortfall_fails_closed() {
    let (db, blocks) = layered(config());
    let base = &blocks.last().unwrap().1;
    // The second step grows loaded contracts and touches accounts that are new to the arena.
    let first = &layout_blocks()[0];
    let second = &[layout_blocks()[2].clone(), layout_blocks()[6].clone()].concat();
    let costs = {
        let mut model = base.clone();
        let (mut arena, _) = begin(&db);
        let mut cost = |ops: &[Op]| {
            let update = model.step(arena.block(), 0, ops);
            arena.apply_step(&update).unwrap();
            arena.estimated_bytes()
        };
        [cost(first), cost(second)]
    };
    assert!(costs[0] < costs[1]);
    let (mut rejected, mut poisoned, mut accepted) = (0, 0, 0);
    let span = costs[1] - costs[0];
    for limit in (0..=48).map(|i| costs[0] + span * i / 40) {
        let mut model = base.clone();
        let limits = SimArenaLimits {
            max_arena_bytes: limit,
            ..UNLIMITED
        };
        let mut arena = db.begin_sim_arena(At::Head, limits).unwrap();
        let update = model.step(arena.block(), 0, first);
        arena.apply_step(&update).unwrap();
        let before = (arena.block(), arena.depth(), arena.estimated_bytes());
        let update = model.step(arena.block(), 0, second);
        match arena.apply_step(&update) {
            Ok(_) => {
                accepted += 1;
                assert_eq!(arena.state_root(), model.root());
                assert!(arena.estimated_bytes() <= limit);
            }
            Err(BranchError::OverlayLimit { limit: reported }) => {
                assert_eq!(reported, limit);
                if arena.poisoned {
                    poisoned += 1;
                    assert_eq!((arena.block(), arena.depth()), (before.0, before.1));
                    assert_poisoned(&mut arena);
                } else {
                    rejected += 1;
                    let after = (arena.block(), arena.depth(), arena.estimated_bytes());
                    assert_eq!(after, before);
                    assert_eq!(arena.estimated_bytes(), arena.recount());
                    let small = model.clone().step(arena.block(), 1, &[]);
                    arena.apply_step(&small).unwrap();
                }
            }
            Err(other) => panic!("{other}"),
        }
    }
    assert!(
        rejected > 0 && poisoned > 10 && accepted > 0,
        "{rejected} {poisoned} {accepted}"
    );
}

fn assert_poisoned(arena: &mut SimulationMerkleArena) {
    let valid = FlatBlockUpdate {
        parent: arena.block(),
        block_number: arena.block().number + 1,
        block_hash: H256::ZERO,
        accounts: vec![],
        storage: vec![],
        wiped_storages: vec![],
    };
    let unavailable =
        |e: &BranchError| matches!(e, BranchError::Database(DbError::StateUnavailable));
    assert!(arena.apply_step(&valid).is_err_and(|e| unavailable(&e)));
    let chain = arena.apply_chain(H256::ZERO, vec![], |_, root| Ok::<_, ()>(root));
    assert!(matches!(chain, Err(SimChainError::Branch(e)) if unavailable(&e)));
    let root = arena.account_storage_root(acct(0));
    assert!(matches!(root, Err(DbError::StateUnavailable)));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, ..Default::default() })]

    /// The two normalizers must agree, or a delta could mean different things to them.
    #[test]
    fn normalization_matches_the_canonical_index(
        accounts in prop::collection::vec((0..6u8, prop::option::of(0..4u64)), 0..12),
        storage in prop::collection::vec(
            (0..6u8, prop::collection::vec((0..12u8, prop::option::of(0..3u64)), 0..8)), 0..8),
        wiped in prop::collection::vec(0..6u8, 0..4),
    ) {
        let update = FlatBlockUpdate {
            parent: BlockId::default(),
            block_number: 1,
            block_hash: H256::ZERO,
            accounts: accounts.into_iter().map(|(a, nonce)| {
                (acct(a), nonce.map(|nonce| AccountState { nonce, ..Default::default() }))
            }).collect(),
            storage: storage.into_iter().map(|(a, slots)| {
                let slots = slots.into_iter().map(|(s, v)| (slot(s), v.map(U256::from_u64)));
                (acct(a), slots.collect())
            }).collect(),
            wiped_storages: wiped.into_iter().map(acct).collect(),
        };
        let index = PreIndexedBlockUpdate::build(&update);
        let mut expected = index.all_touched_vec.clone();
        expected.sort_unstable();
        let touched = normalize(&update);
        prop_assert!(touched.iter().map(|t| t.acct).eq(expected));
        for t in touched {
            prop_assert_eq!(t.account, index.acct_updates.get(&t.acct).copied());
            prop_assert_eq!(t.wiped, index.wiped_set.contains(&t.acct));
            let slots = index.sorted_storage.get(&t.acct).map(|s| s.0.clone());
            prop_assert_eq!(t.slots, slots.unwrap_or_default());
        }
    }
}

#[test]
fn generation_overflow_matches_the_branch() {
    let parent = |number| BlockId {
        number,
        ..Default::default()
    };
    for (number, wiped) in [
        (u64::MAX, false),
        (u64::MAX - 1, true),
        (u64::MAX - 1, false),
    ] {
        let genesis = BlockId {
            state_root: EMPTY_TRIE_HASH,
            ..parent(number - 1)
        };
        let store = Arc::new(crate::FaultInjectingMemoryStore::new());
        let db = Database::create_v6(store, Config::default(), genesis).unwrap();
        let (mut arena, branch) = begin(&db);
        let update = FlatBlockUpdate {
            parent: genesis,
            block_number: number,
            block_hash: keccak256(b"top"),
            accounts: vec![(acct(0), Some(AccountState::default()))],
            storage: vec![],
            wiped_storages: if wiped { vec![acct(0)] } else { vec![] },
        };
        let expected = branch
            .apply(&update)
            .map(|b| b.state_root())
            .map_err(|e| e.to_string());
        let got = arena
            .apply_step(&update)
            .map(|r| r.0)
            .map_err(|e| e.to_string());
        assert_eq!(got, expected, "{number} {wiped}");
        assert_eq!(got.is_err(), number == u64::MAX);
    }
}
