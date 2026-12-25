//! When cached upper state tries are shared, rebuilt and dropped.
use super::super::fixture::*;
use super::super::*;
use super::{CachedUpperStateTrie, UpperProofCache};
use crate::merkle_v2::verify_mpt_proof;
use std::sync::atomic::AtomicBool;

fn head(db: &Database) -> ReadSnapshot {
    db.begin_read(At::Head).unwrap()
}

fn at(db: &Database, block: BlockId) -> ReadSnapshot {
    db.begin_read(At::BlockHash(block.hash)).unwrap()
}

fn upper(snap: &ReadSnapshot) -> Arc<UpperStateTrie> {
    snap.upper_state_trie_v2().unwrap()
}

fn cache(db: &Database) -> &UpperProofCache {
    &db.inner.upper_proofs
}

fn tip_entry(db: &Database) -> Option<Arc<CachedUpperStateTrie>> {
    cache(db).tip.load_full()
}

fn recent_len(db: &Database) -> usize {
    cache(db).recent.lock().unwrap().len()
}

/// Proofs through the cached trie equal those of a trie built from this snapshot alone, and lead
/// to what the model holds.
fn check_proofs(snap: &ReadSnapshot, model: &Model) {
    let alone = UpperStateTrie::new(snap.state_level3_anchors_v2().unwrap()).unwrap();
    assert_eq!(snap.state_root(), model.root());
    let slots: Vec<_> = [0, 5, 20, 30, 61, SLOTS, UNIFORM].map(slot).into();
    for i in (0..=ACCOUNTS).step_by(5).chain([1, 2, 3, 4, SECOND.start]) {
        let proof = snap.get_proof_v2(acct(i), &slots).unwrap();
        assert_eq!(proof, snap.prove_v2(&alone, acct(i), &slots).unwrap());
        let prepared = snap.prepare_proofs_v2().unwrap();
        assert_eq!(proof, prepared.prove_account(acct(i), &slots).unwrap());
        assert_eq!(proof.state, model.account(i));
        let path = NibblePath::from_account(acct(i));
        assert_eq!(
            verify_mpt_proof(model.root(), &path, &proof.account_proof).unwrap(),
            proof.state.map(|state| state.encode_rlp())
        );
    }
}

/// Put `stale` back everywhere, like a reader that finishes late, and return what `snap` gets.
fn upper_with_stale(
    db: &Database,
    stale: &Arc<CachedUpperStateTrie>,
    snap: &ReadSnapshot,
) -> Arc<UpperStateTrie> {
    let cache = cache(db);
    cache.clear();
    cache.tip.store(Some(Arc::clone(stale)));
    cache.recent.lock().unwrap().push_front(Arc::clone(stale));
    assert_ne!(snap.upper_trie_key(), Some(stale.key));
    let got = upper(snap);
    assert!(!Arc::ptr_eq(&got, &stale.trie), "served a stale trie");
    got
}

#[test]
fn snapshots_of_one_state_share_a_trie() {
    let (db, blocks) = layered(config());
    let first = upper(&head(&db));
    assert!(Arc::ptr_eq(&first, &upper(&head(&db))));
    assert!(Arc::ptr_eq(&first, &tip_entry(&db).unwrap().trie));
    assert_eq!(recent_len(&db), 0);
    check_proofs(&head(&db), &blocks.last().unwrap().1);

    // A historical snapshot goes to the recent ones and leaves the tip alone.
    let (old, model) = &blocks[20];
    let historical = upper(&at(&db, *old));
    assert!(Arc::ptr_eq(&historical, &upper(&at(&db, *old))));
    assert_eq!(recent_len(&db), 1);
    check_proofs(&at(&db, *old), model);
    assert!(Arc::ptr_eq(&first, &tip_entry(&db).unwrap().trie));

    // The tip stays available as a recent block once another one replaces it, also for a reader
    // that pinned it as the tip.
    let pinned = head(&db);
    let mut model = blocks.last().unwrap().1.clone();
    commit(&db, &mut model, 0, &filler(90));
    let next = upper(&head(&db));
    assert!(!Arc::ptr_eq(&first, &next));
    assert!(Arc::ptr_eq(
        &first,
        &upper(&at(&db, blocks.last().unwrap().0))
    ));
    assert!(Arc::ptr_eq(&first, &upper(&pinned)));
    assert_eq!(recent_len(&db), 2);
    assert!(Arc::ptr_eq(&next, &tip_entry(&db).unwrap().trie));

    // That reader does not displace the newer tip when it has to build its trie again.
    cache(&db).recent.lock().unwrap().clear();
    let rebuilt = upper(&pinned);
    assert!(!Arc::ptr_eq(&first, &rebuilt));
    assert!(Arc::ptr_eq(&next, &tip_entry(&db).unwrap().trie));

    // A rollback empties the tip slot, and the block it returns to moves into it.
    db.rollback(1).unwrap();
    assert!(tip_entry(&db).is_none());
    assert!(Arc::ptr_eq(&rebuilt, &upper(&head(&db))));
    assert!(Arc::ptr_eq(&rebuilt, &tip_entry(&db).unwrap().trie));
    check_proofs(&head(&db), &blocks.last().unwrap().1);

    db.clear_cache();
    assert!(tip_entry(&db).is_none());
    assert_eq!(recent_len(&db), 0);
}

#[test]
fn pre_checkpoint_reader_does_not_displace_post_checkpoint_tip() {
    let (db, blocks) = layered(config());
    let pre_ckpt = head(&db);
    assert!(pre_ckpt.incarnation() > 0);

    // Checkpointing through head preserves `disk_incarnation` while advancing `disk_generation`
    // and emptying the overlay slice.
    db.checkpoint_through(db.head_block().hash).unwrap();
    let post_ckpt = head(&db);
    assert_eq!(post_ckpt.overlay_end, 0);
    assert_eq!(post_ckpt.incarnation(), pre_ckpt.incarnation());
    assert!(post_ckpt.published.disk.generation > pre_ckpt.published.disk.generation);

    // Case 1: post-checkpoint tip inserts first, then lagging pre-checkpoint reader inserts.
    let live_tip = upper(&post_ckpt);
    assert!(Arc::ptr_eq(&live_tip, &tip_entry(&db).unwrap().trie));
    let _old_trie = upper(&pre_ckpt);
    assert!(
        Arc::ptr_eq(&live_tip, &tip_entry(&db).unwrap().trie),
        "pre-checkpoint reader displaced the post-checkpoint live tip"
    );

    // Case 2: lagging pre-checkpoint reader inserts first, then post-checkpoint tip replaces it.
    db.clear_cache();
    let old_trie = upper(&pre_ckpt);
    assert!(Arc::ptr_eq(&old_trie, &tip_entry(&db).unwrap().trie));
    let live_tip_2 = upper(&post_ckpt);
    assert!(
        Arc::ptr_eq(&live_tip_2, &tip_entry(&db).unwrap().trie),
        "post-checkpoint live tip failed to replace pre-checkpoint tip"
    );
    check_proofs(&post_ckpt, &blocks.last().unwrap().1);
}

#[test]
fn a_stale_trie_is_never_served() {
    let (db, blocks) = layered(config());
    let last = blocks.last().unwrap();
    let mut model = last.1.clone();
    let replayed = commit(&db, &mut model, 0, &filler(90));
    upper(&head(&db));

    // Replaying a rolled back block repeats its ID, not its incarnation.
    let stale = tip_entry(&db).unwrap();
    db.rollback(1).unwrap();
    assert!(tip_entry(&db).is_none());
    upper_with_stale(&db, &stale, &head(&db));
    let mut model = last.1.clone();
    assert_eq!(commit(&db, &mut model, 0, &filler(90)), replayed);
    let snap = head(&db);
    upper_with_stale(&db, &stale, &snap);
    let key = snap.upper_trie_key().unwrap();
    assert_eq!(
        (key.state_root, key.physical_root, key.overlay_end),
        (
            stale.key.state_root,
            stale.key.physical_root,
            stale.key.overlay_end
        )
    );
    check_proofs(&snap, &model);

    // Another block at the same height, through each way to roll back.
    for (fork, rollback) in [
        (
            5,
            (|db, _| db.rollback(1).map(|_| ())) as fn(&Database, BlockId) -> Result<()>,
        ),
        (6, |db, parent| db.rollback_to_block(parent).map(|_| ())),
        (7, |db, _| db.rollback_if_head(db.head_block()).map(|_| ())),
    ] {
        upper(&head(&db));
        let stale = tip_entry(&db).unwrap();
        rollback(&db, last.0).unwrap();
        assert!(tip_entry(&db).is_none());
        let mut forked = last.1.clone();
        commit(&db, &mut forked, fork, &[Op::Delete(0), Op::Touch(20)]);
        let snap = head(&db);
        assert_eq!(
            upper_with_stale(&db, &stale, &snap).root_hash(),
            forked.root()
        );
        check_proofs(&snap, &forked);
        model = forked;
    }

    // A checkpoint keeps the head block and its incarnation but drops older overlays.
    let stale = tip_entry(&db).unwrap();
    db.checkpoint_through(blocks[27].0.hash).unwrap();
    assert!(tip_entry(&db).is_none());
    assert_eq!(recent_len(&db), 0);
    let snap = head(&db);
    upper_with_stale(&db, &stale, &snap);
    let key = snap.upper_trie_key().unwrap();
    assert_eq!(key.incarnation, stale.key.incarnation);
    assert_ne!(key.overlay_end, stale.key.overlay_end);
    check_proofs(&snap, &model);

    // Checkpointing an empty block moves the overlays but keeps the tree, so only the length of
    // the slice tells the entries apart.
    db.checkpoint_through(db.head_block().hash).unwrap();
    let empty = commit(&db, &mut model, 0, &[]);
    commit(&db, &mut model, 0, &filler(92));
    upper(&head(&db));
    let stale = tip_entry(&db).unwrap();
    db.checkpoint_through(empty.hash).unwrap();
    let snap = head(&db);
    upper_with_stale(&db, &stale, &snap);
    let key = snap.upper_trie_key().unwrap();
    assert_eq!(
        (key.incarnation, key.physical_root),
        (stale.key.incarnation, stale.key.physical_root)
    );
    assert_eq!((stale.key.overlay_end, key.overlay_end), (2, 1));
    check_proofs(&snap, &model);
}

#[test]
fn compaction_drops_the_tries_of_the_old_tree() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let deletes = (0..ACCOUNTS).step_by(2).map(Op::Delete).collect::<Vec<_>>();
    commit(&db, &mut model, 0, &deletes);
    db.checkpoint_through(db.head_block().hash).unwrap();
    commit(&db, &mut model, 0, &filler(93));
    let before = head(&db);
    upper(&before);
    let stale = tip_entry(&db).unwrap();
    let report = db.compact_underfilled_pages(90, 1_000).unwrap();
    assert!(report.pages_merged > 0);
    assert!(tip_entry(&db).is_none());
    let snap = head(&db);
    let old_root = stale.key.physical_root;
    if snap.published.disk.physical_root != old_root {
        upper_with_stale(&db, &stale, &snap);
    }
    check_proofs(&snap, &model);
    check_proofs(&before, &model);
}

#[test]
fn recent_tries_are_bounded_and_the_least_recently_used_goes_first() {
    let (db, blocks) = layered(config());
    let historical: Vec<_> = blocks[4..blocks.len() - 1].iter().collect();
    assert!(historical.len() > 2 * UpperProofCache::RECENT);
    upper(&head(&db));
    let keep = &historical[0].0;
    let kept = upper(&at(&db, *keep));
    for (i, (block, model)) in historical.iter().enumerate() {
        let snap = at(&db, *block);
        assert_eq!(upper(&snap).root_hash(), model.root());
        // Using a trie keeps it.
        assert!(Arc::ptr_eq(&kept, &upper(&at(&db, *keep))));
        assert_eq!(recent_len(&db), (i + 1).min(UpperProofCache::RECENT));
    }
    let held = |block: &BlockId| {
        let key = at(&db, *block).upper_trie_key().unwrap();
        cache(&db)
            .recent
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.key == key)
    };
    let newest = historical.len() - (UpperProofCache::RECENT - 1);
    for (i, (block, _)) in historical.iter().enumerate() {
        assert_eq!(held(block), i == 0 || i >= newest, "block {i}");
    }
    // An evicted one is built again.
    let (block, model) = historical[1];
    check_proofs(&at(&db, *block), model);
    assert_eq!(recent_len(&db), UpperProofCache::RECENT);
    assert!(tip_entry(&db).is_some());
}

/// Swap the levels that commits left for the tip.
fn with_tip_levels(db: &Database, change: impl FnOnce(&mut CachedTipL2)) {
    let tip = db.inner.tip_l2_cache.load_full().unwrap();
    let mut changed = CachedTipL2 {
        block: tip.block,
        physical_root: tip.physical_root,
        upper: tip.upper.clone(),
    };
    change(&mut changed);
    db.inner.tip_l2_cache.store(Some(Arc::new(changed)));
    cache(db).clear();
}

#[test]
fn the_tip_takes_over_the_levels_its_commit_combined() {
    let (db, blocks) = layered(config());
    let (_, model) = blocks.last().unwrap();
    let intact = db.inner.tip_l2_cache.load_full().unwrap();
    assert_eq!(intact.block, db.head_block());
    let other = {
        let snap = at(&db, blocks[10].0);
        base_levels(&snap)
    };
    let prove = |i: u8| head(&db).get_proof_v2(acct(i), &[slot(0)]);

    // Levels of another state that claim this root reach the proofs, which shows that nothing
    // combined them again, and the proofs are then refused instead of returned.
    with_tip_levels(&db, |tip| {
        tip.upper.level1 = Arc::clone(&other.level1);
        tip.upper.level2 = Arc::clone(&other.level2);
    });
    let refused = (0..ACCOUNTS).filter(|&i| prove(i).is_err()).count();
    assert_eq!(refused, usize::from(ACCOUNTS));

    // Levels for another block, tree or root are not used at all.
    for change in [
        (|tip, _| tip.block.hash = H256([1; 32])) as fn(&mut CachedTipL2, &UpperLevels),
        |tip, _| tip.physical_root = PageRef::new(7, 7),
        |tip, other| tip.upper.root = other.root,
    ] {
        db.inner.tip_l2_cache.store(Some(Arc::clone(&intact)));
        with_tip_levels(&db, |tip| {
            tip.upper.level1 = Arc::clone(&other.level1);
            tip.upper.level2 = Arc::clone(&other.level2);
            change(tip, &other);
        });
        check_proofs(&head(&db), model);
    }

    // Neither does a snapshot of another block, nor a private branch that repeats the tip.
    db.inner.tip_l2_cache.store(Some(Arc::clone(&intact)));
    cache(&db).clear();
    check_proofs(&at(&db, blocks[12].0), &blocks[12].1);
    check_proofs(&head(&db), model);
}

fn base_levels(snap: &ReadSnapshot) -> UpperLevels {
    let anchors = snap.v2_anchors.as_ref().unwrap();
    let l3 = collect_l3_overrides(snap);
    anchors.compute_upper_levels(|| l3.iter(), |bucket| l3.get(&bucket), &[], None)
}

#[test]
fn private_branches_leave_the_shared_tries_alone() {
    let (db, blocks) = layered(config());
    let shared = upper(&head(&db));
    let mut model = blocks.last().unwrap().1.clone();
    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    // Until its first delta a branch is a canonical snapshot.
    assert!(Arc::ptr_eq(&shared, &upper(base.snapshot())));
    let update = model.step(base.block(), 0, &filler(90));
    let siblings = [(); 2].map(|()| base.apply(&update).unwrap());
    for branch in &siblings {
        let snap = branch.snapshot();
        assert_eq!(snap.incarnation(), 0);
        assert_eq!(snap.upper_trie_key(), None);
        check_proofs(snap, &model);
    }
    // Both have the same block, root, tree and number of overlays, and still nothing in common.
    let [a, b] = siblings.each_ref().map(|branch| upper(branch.snapshot()));
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(recent_len(&db), 0);
    assert!(Arc::ptr_eq(&shared, &tip_entry(&db).unwrap().trie));

    // Committing the same block does not pick up anything from them either.
    db.commit_flat_v2(update).unwrap();
    let canonical = upper(&head(&db));
    assert!(!Arc::ptr_eq(&canonical, &a) && !Arc::ptr_eq(&canonical, &b));
    check_proofs(&head(&db), &model);
}

/// Stops the readers of a test, also when the thread they wait for panics.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn concurrent_proofs_follow_their_snapshots() {
    let (db, blocks) = layered(config());
    let base = blocks.last().unwrap().clone();
    // Every state that is ever published, by its root.
    let states: Mutex<HashMap<H256, Model>> = Mutex::new(
        blocks
            .iter()
            .map(|(b, m)| (b.state_root, m.clone()))
            .collect(),
    );
    let done = AtomicBool::new(false);
    let checked = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let _stop = StopOnDrop(&done);
        for reader in 0..4usize {
            let (db, states, done, checked, blocks) = (&db, &states, &done, &checked, &blocks);
            scope.spawn(move || {
                let mut round = reader;
                while !done.load(Ordering::Acquire) {
                    round += 1;
                    let old = blocks[8 + round % 20].0;
                    let snap = match round % 3 {
                        0 => db.begin_read(At::BlockHash(old.hash)),
                        _ => db.begin_read(At::Head),
                    };
                    // Old blocks leave the window at a checkpoint.
                    let Ok(snap) = snap else { continue };
                    let root = snap.state_root();
                    let i = (round * 7 % usize::from(ACCOUNTS)) as u8;
                    let slots = [slot((round % 90) as u8), slot(1)];
                    let proof = if round % 2 == 0 {
                        snap.get_proof_v2(acct(i), &slots).unwrap()
                    } else {
                        let prepared = snap.prepare_proofs_v2().unwrap();
                        prepared.prove_account(acct(i), &slots).unwrap()
                    };
                    let expected = states.lock().unwrap()[&root].account(i);
                    assert_eq!(proof.state, expected);
                    let path = NibblePath::from_account(acct(i));
                    let proven = verify_mpt_proof(root, &path, &proof.account_proof).unwrap();
                    assert_eq!(proven, expected.map(|state| state.encode_rlp()));
                    checked.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        let mut committed = base.clone();
        for round in 0..60u8 {
            let mut model = committed.1.clone();
            let ops = filler(100 + round);
            let parent = db.head_block();
            // The state has to be known before a reader can see it.
            let update = model.step(parent, 0, &ops);
            states.lock().unwrap().insert(model.root(), model.clone());
            let block = db.commit_flat_v2(update.clone()).unwrap().visible.block;
            std::thread::sleep(std::time::Duration::from_millis(2));
            match round % 4 {
                // Replay the same block under a new incarnation.
                0 => {
                    db.rollback(1).unwrap();
                    assert_eq!(db.commit_flat_v2(update).unwrap().visible.block, block);
                    committed = (block, model);
                }
                // Leave it out.
                1 => {
                    db.rollback_to_block(parent).unwrap();
                }
                2 => committed = (block, model),
                _ => {
                    db.checkpoint_through(parent.hash).unwrap();
                    committed = (block, model);
                }
            }
            assert!(recent_len(&db) <= UpperProofCache::RECENT);
        }
    });
    let checked = checked.load(Ordering::Relaxed);
    assert!(checked > 100, "{checked}");
}
