//! Differential tests for private branches. The oracles are a plain in-memory state hashed from
//! scratch, canonical commits of the same deltas, and newest-to-oldest or oldest-to-newest walks
//! over every overlay without any index.
use super::super::fixture::*;
use super::super::*;
use super::{BranchError, BranchLimits, BranchState, StateBranch, base_upper_levels};
use crate::keccak256;
use crate::merkle_v2::verify_mpt_proof;
use crate::ring::{WideFlatOverlayBloom, sum_overlay_bytes};
use proptest::prelude::*;
use std::collections::BTreeMap;

/// Every overlay-derived structure of `branch` must match an index-free walk.
fn check_indexes(branch: &StateBranch) {
    let snap = branch.snapshot();
    let overlays = snap.overlays();
    for i in (0..=ACCOUNTS).chain(SECOND) {
        let a = acct(i);
        assert_eq!(
            snap.lookup_account_fast(a),
            linear_account(overlays, a),
            "account {i}"
        );
        for s in (0..=SLOTS).filter(|_| i < 6 || i == ACCOUNTS) {
            let expected = linear_slot(overlays, a, slot(s));
            assert_eq!(
                snap.lookup_storage_slot_fast(a, slot(s)),
                expected,
                "account {i} slot {s}"
            );
        }
    }
    let full = collect_l3_overrides(snap);
    let base = branch.0.l3_base.as_ref().unwrap();
    let layered = L3Overrides::for_branch(base, &branch.0.l3_delta);
    for bucket in 0..=L3Overrides::BUCKETS {
        assert_eq!(layered.get(&bucket), full.get(&bucket), "bucket {bucket}");
    }
    assert!(layered.iter().eq(full.iter()));
    let anchors = snap.v2_anchors.as_ref().unwrap();
    let rebuilt = anchors.compute_upper_levels(|| full.iter(), |b| full.get(&b), &[], None);
    assert_eq!(rebuilt.root, branch.state_root());
    let upper = &branch.0.upper;
    assert_eq!(upper.root, rebuilt.root);
    assert_eq!(upper.level2, rebuilt.level2);
    assert_eq!(upper.level1, rebuilt.level1);
}

fn linear_account(overlays: &[Arc<CommitOverlay>], a: AccountHash) -> OverlayHit<FlatAccountRow> {
    let hit = overlays
        .iter()
        .rev()
        .find_map(|layer| layer.accounts.get(&a));
    hit.map_or(OverlayHit::Fallthrough, |&row| OverlayHit::Resolved(row))
}

fn wipes(layer: &CommitOverlay, a: AccountHash) -> bool {
    layer.wiped_owners.contains_key(&a) || matches!(layer.accounts.get(&a), Some(None))
}

fn linear_slot(
    overlays: &[Arc<CommitOverlay>],
    a: AccountHash,
    s: SlotHash,
) -> OverlayHit<FlatStorageRow> {
    for layer in overlays.iter().rev() {
        if let Some(&row) = layer.storage_slots.get(&(a, s)) {
            return OverlayHit::Resolved(row);
        }
        if wipes(layer, a) {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// Rows, root and proofs of `snap` must match the model.
fn check_state(snap: &ReadSnapshot, model: &Model) {
    assert_eq!(snap.state_root(), model.root());
    for i in (0..=ACCOUNTS).chain(SECOND) {
        let account = model.account(i);
        assert_eq!(snap.account(acct(i)).unwrap(), account, "account {i}");
        if i >= 9 && i % 13 != 0 {
            continue;
        }
        let mut probes: Vec<u8> = (0..=SLOTS).step_by(if i < 9 { 5 } else { 40 }).collect();
        if i < 9 {
            probes.extend((UNIFORM..UNIFORM + 48).step_by(5));
        }
        let slots: Vec<_> = probes.iter().map(|&s| slot(s)).collect();
        let proof = snap.get_proof_v2(acct(i), &slots).unwrap();
        let path = NibblePath::from_account(acct(i));
        assert_eq!(
            verify_mpt_proof(model.root(), &path, &proof.account_proof).unwrap(),
            account.map(|a| a.encode_rlp())
        );
        for (s, storage) in probes.into_iter().zip(proof.storage_proofs) {
            let value = model
                .0
                .get(&i)
                .and_then(|(_, slots)| slots.get(&s))
                .copied();
            let expected = value.map(|v| U256::from_u64(v.into()));
            assert_eq!(
                snap.storage(acct(i), slot(s)).unwrap(),
                expected,
                "account {i} slot {s}"
            );
            assert_eq!(storage.value, expected.unwrap_or(U256::ZERO));
            if let Some(account) = account {
                let path = NibblePath::from_h256(&slot(s).0);
                let proven = verify_mpt_proof(account.storage_root, &path, &storage.proof).unwrap();
                assert_eq!(proven.is_some(), expected.is_some());
            }
        }
    }
}

#[test]
fn private_layers_resolve_before_the_shared_wide_bloom() {
    private_layers_resolve_in(Database::create_v6);
}

#[test]
fn private_layers_resolve_in_older_formats() {
    std::thread::scope(|scope| {
        for create in [
            Database::create_v2,
            Database::create_v4,
            Database::create_v5,
        ] {
            scope.spawn(move || private_layers_resolve_in(create));
        }
    });
}

fn private_layers_resolve_in(create: Create) {
    let (db, blocks) = layered_in(create, config());
    let mut model = blocks.last().unwrap().1.clone();
    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let bloom: Arc<WideFlatOverlayBloom> =
        base.snapshot().published.wide_flat_bloom.clone().unwrap();
    // The shared Bloom rejects these private keys, so only the suffix walk can find them.
    assert!(!bloom.might_contain_slot(acct(7), slot(3)));
    let fresh = (ACCOUNTS + 1..=u8::MAX)
        .find(|&i| !bloom.might_contain_account(acct(i)))
        .unwrap();
    let mut branch = base.fork();
    let mut chain = vec![];
    for (depth, mut ops) in private_blocks().into_iter().enumerate() {
        if depth == 0 {
            ops.push(Op::Write(fresh, vec![(1, 1)]));
        }
        let update = model.step(branch.block(), 0, &ops);
        branch = branch.apply(&update).unwrap();
        let published = &branch.snapshot().published;
        assert!(Arc::ptr_eq(
            published.wide_flat_bloom.as_ref().unwrap(),
            &bloom
        ));
        assert_eq!(published.wide_flat_bloom_len, INDEXED + TAIL);
        assert_eq!(branch.snapshot().overlay_end, INDEXED + TAIL + depth + 1);
        assert!(branch.snapshot().tip_index_parts().is_some());
        assert_eq!(
            branch.snapshot().account(acct(fresh)).unwrap(),
            model.account(fresh)
        );
        check_indexes(&branch);
        check_state(branch.snapshot(), &model);
        chain.push((branch.clone(), update, model.clone()));
    }
    assert_eq!(branch.depth(), 8);
    check_indexes(&base);

    // A sibling forked halfway sees only its own prefix.
    let (parent, _, mut sibling_model) = chain[2].clone();
    let ops = [Op::Write(0, vec![(2, 77)]), Op::Delete(5)];
    let sibling = parent
        .apply(&sibling_model.step(parent.block(), 1, &ops))
        .unwrap();
    check_indexes(&sibling);
    check_state(sibling.snapshot(), &sibling_model);

    // Canonical commits of the same deltas produce the same blocks, rows and proofs.
    let slots: Vec<_> = (0..=SLOTS).map(slot).collect();
    for (branch, update, _) in chain {
        assert_eq!(
            db.commit_flat_v2(update).unwrap().visible.block,
            branch.block()
        );
        let canonical = db.begin_read(At::Head).unwrap();
        for i in (0..8).chain([fresh, ACCOUNTS]) {
            assert_eq!(
                branch.snapshot().get_proof_v2(acct(i), &slots).unwrap(),
                canonical.get_proof_v2(acct(i), &slots).unwrap()
            );
        }
    }
}

#[test]
fn historical_branches_use_neither_the_wide_bloom_nor_the_tip_cache() {
    let (db, blocks) = layered(config());
    let (at, mut model) = blocks[24].clone();
    let mut branch = db
        .begin_branch(At::BlockHash(at.hash), BranchLimits::default())
        .unwrap();
    assert!(branch.snapshot().overlay_end < branch.snapshot().published.tip);
    let tip = db.inner.tip_l2_cache.load_full().unwrap();
    assert!(!Arc::ptr_eq(&tip.upper.level2, &branch.0.upper.level2));
    check_indexes(&branch);
    let mut updates = vec![];
    for ops in private_blocks() {
        updates.push(model.step(branch.block(), 0, &ops));
        branch = branch.apply(updates.last().unwrap()).unwrap();
        assert!(branch.snapshot().published.wide_flat_bloom.is_none());
        assert_eq!(branch.snapshot().published.wide_flat_bloom_len, 0);
        check_indexes(&branch);
        check_state(branch.snapshot(), &model);
    }
    assert!(db.inner.tip_l3_cache.load().is_none());
    db.rollback_to_block(at).unwrap();
    for update in updates {
        db.commit_flat_v2(update).unwrap();
    }
    assert_eq!(db.head_block(), branch.block());
}

#[test]
fn tip_l3_cache_never_outlives_its_overlay_slice() {
    let (db, blocks) = layered(config());
    let cached = || db.inner.tip_l3_cache.load_full();
    let branch = |at| {
        let branch = db.begin_branch(at, BranchLimits::default()).unwrap();
        check_indexes(&branch);
        branch
    };
    let index = |branch: &StateBranch| Arc::clone(branch.0.l3_base.as_ref().unwrap());

    // Tip branches share one index. Their deltas and historical branches leave it alone.
    let first = branch(At::Head);
    let entry = cached().unwrap();
    assert!(Arc::ptr_eq(&index(&first), &entry.index));
    let mut model = blocks.last().unwrap().1.clone();
    let child = first
        .apply(&model.clone().step(first.block(), 9, &filler(77)))
        .unwrap();
    check_indexes(&child);
    let _ = branch(At::BlockHash(blocks[20].0.hash));
    assert!(Arc::ptr_eq(&index(&branch(At::Head)), &entry.index));

    // A commit changes the key.
    commit(&db, &mut model, 0, &filler(90));
    assert!(!Arc::ptr_eq(&index(&branch(At::Head)), &entry.index));

    // Replaying a rolled back block repeats its ID, not its incarnation. Even an entry stored late
    // by a racing reader must miss.
    let stale = cached().unwrap();
    let replayed = db.head_block();
    db.rollback(1).unwrap();
    assert!(cached().is_none());
    let mut model = blocks.last().unwrap().1.clone();
    assert_eq!(commit(&db, &mut model, 0, &filler(90)), replayed);
    db.inner.tip_l3_cache.store(Some(Arc::clone(&stale)));
    let fresh = branch(At::Head);
    let entry = cached().unwrap();
    assert_eq!(
        (entry.block, entry.overlay_end),
        (stale.block, stale.overlay_end)
    );
    assert_eq!(entry.physical_root, stale.physical_root);
    assert_ne!(entry.incarnation, stale.incarnation);
    assert!(!Arc::ptr_eq(&index(&fresh), &stale.index));

    // Rolling back and committing a different block at the same height.
    db.rollback_to_block(blocks.last().unwrap().0).unwrap();
    assert!(cached().is_none());
    let mut model = blocks.last().unwrap().1.clone();
    commit(&db, &mut model, 5, &[Op::Delete(0), Op::Touch(20)]);
    check_state(branch(At::Head).snapshot(), &model);

    // A checkpoint keeps the head block and its incarnation but drops older overlays.
    let stale = cached().unwrap();
    db.checkpoint_through(blocks[27].0.hash).unwrap();
    assert!(cached().is_none());
    db.inner.tip_l3_cache.store(Some(Arc::clone(&stale)));
    let rebased = branch(At::Head);
    let entry = cached().unwrap();
    assert_eq!(
        (entry.block, entry.incarnation),
        (stale.block, stale.incarnation)
    );
    assert_ne!(entry.overlay_end, stale.overlay_end);
    assert!(!Arc::ptr_eq(&index(&rebased), &stale.index));
    let update = model.step(rebased.block(), 0, &filler(91));
    let child = rebased.apply(&update).unwrap();
    check_indexes(&child);
    check_state(child.snapshot(), &model);

    db.clear_cache();
    assert!(cached().is_none());

    // Without overlays the index holds nothing.
    db.checkpoint_through(db.head_block().hash).unwrap();
    let empty = branch(At::Head);
    assert_eq!(index(&empty).positions.len(), 0);
    assert_eq!(empty.apply(&update).unwrap().block(), child.block());

    // Checkpointing an empty block moves the overlays but keeps the tree, so only the slice length
    // tells the entries apart.
    db.commit_flat_v2(update).unwrap();
    db.checkpoint_through(db.head_block().hash).unwrap();
    let empty_block = commit(&db, &mut model, 0, &[]);
    commit(&db, &mut model, 0, &filler(92));
    let _ = branch(At::Head);
    let stale = cached().unwrap();
    db.checkpoint_through(empty_block.hash).unwrap();
    db.inner.tip_l3_cache.store(Some(Arc::clone(&stale)));
    let rebased = branch(At::Head);
    let entry = cached().unwrap();
    assert_eq!(
        (entry.block, entry.incarnation),
        (stale.block, stale.incarnation)
    );
    assert_eq!(entry.physical_root, stale.physical_root);
    assert_eq!((stale.overlay_end, entry.overlay_end), (2, 1));
    assert!(!Arc::ptr_eq(&index(&rebased), &stale.index));
}

/// Replace `snap`'s overlays, keeping everything else.
fn with_overlays(snap: &ReadSnapshot, overlays: Vec<Arc<CommitOverlay>>) -> ReadSnapshot {
    let mut published = Published::clone(&snap.published);
    let mut snap = snap.clone();
    published.tip = overlays.len();
    published.overlay_incarnations = vec![0; overlays.len()].into();
    published.active_bytes = sum_overlay_bytes(overlays.iter().map(|o| o.approx_bytes));
    published.overlays = overlays.into();
    published.l3_positions = None;
    published.chunks = Arc::default();
    snap.overlay_end = published.tip;
    snap.published = Arc::new(published);
    snap
}

#[test]
fn l3_base_index_reads_legacy_layers_and_rejects_unpackable_positions() {
    let (db, blocks) = layered(config());
    let snap = db.begin_read(At::Head).unwrap();
    let full = collect_l3_overrides(&snap);
    // Legacy overlays keep their summaries in the general map, with `None` for an empty bucket.
    // Half of the layers become legacy ones, and the first also empties an unused bucket.
    let unused = (0..L3Overrides::BUCKETS)
        .find(|b| full.get(b).is_none())
        .unwrap();
    let legacy = |(i, layer): (usize, &Arc<CommitOverlay>)| {
        let mut layer = CommitOverlay::clone(layer);
        if i % 2 == 0 {
            for (bucket, summary) in std::mem::take(&mut layer.state_anchors_l3) {
                let prefix = CompactAnchorPrefix::from_bucket_index(bucket, 3);
                layer.state_anchors.insert(prefix, Some(summary));
            }
            layer
                .state_anchors
                .insert(CompactAnchorPrefix::from_bucket_index(unused, 3), None);
        }
        Arc::new(layer)
    };
    let mixed = with_overlays(
        &snap,
        snap.overlays().iter().enumerate().map(legacy).collect(),
    );
    let index = L3BaseIndex::build(&mixed).unwrap();
    for bucket in 0..=L3Overrides::BUCKETS {
        let empty = (bucket == unused).then_some(&SubtreeSummary::Empty);
        assert_eq!(
            index.get(bucket),
            empty.or(full.get(&bucket)),
            "bucket {bucket}"
        );
    }

    // The last position that fits in 32 bits belongs to layer 2^20 - 2.
    let layer = &snap.overlays()[0];
    assert!(!layer.state_anchors_l3.is_empty());
    let bucket = layer.state_anchors_l3[0].0;
    let fits = with_overlays(&snap, vec![Arc::clone(layer); (1 << 20) - 1]);
    let index = L3BaseIndex::build(&fits).unwrap();
    assert_eq!(index.get(bucket), Some(&layer.state_anchors_l3[0].1));
    let too_long = with_overlays(&snap, vec![Arc::clone(layer); 1 << 20]);
    assert!(L3BaseIndex::build(&too_long).is_none());

    let oversized = [(1 << 16, SubtreeSummary::Empty)];
    let mut delta = Arc::new(vec![(7, SubtreeSummary::Empty)]);
    assert!(!merge_l3_delta(&mut delta, &oversized));
    assert_eq!(*delta, [(7, SubtreeSummary::Empty)]);

    // Without a packed index every delta scans the overlays and reaches the same state.
    let indexed = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let upper = base_upper_levels(indexed.snapshot(), None).unwrap();
    assert_eq!(upper.root, indexed.state_root());
    let mut scanning = StateBranch(Arc::new(BranchState {
        snapshot: indexed.snapshot().clone(),
        upper,
        l3_base: None,
        l3_delta: L3Delta::default(),
        limits: BranchLimits::default(),
        depth: 0,
        overlay_bytes: 0,
    }));
    let mut indexed = indexed;
    let mut model = blocks.last().unwrap().1.clone();
    for ops in private_blocks() {
        let update = model.step(indexed.block(), 0, &ops);
        indexed = indexed.apply(&update).unwrap();
        scanning = scanning.apply(&update).unwrap();
        assert_eq!(scanning.block(), indexed.block());
    }
    check_state(scanning.snapshot(), &model);
}

type SlotRows = Vec<(NibblePath, U256)>;
type AccountRows = Vec<(NibblePath, AccountState)>;

/// Base rows, overridden by overlay rows, overridden by the caller's own mutations.
fn merged<V: Copy>(
    base: &[(NibblePath, V)],
    overlay: &HashMap<NibblePath, Option<V>, FastBuildHasher>,
    muts: &[(NibblePath, Option<V>)],
) -> Vec<(NibblePath, V)> {
    let mut rows: BTreeMap<NibblePath, Option<V>> = base
        .iter()
        .map(|&(path, value)| (path, Some(value)))
        .collect();
    rows.extend(overlay.iter().map(|(&path, &value)| (path, value)));
    rows.extend(muts.iter().copied());
    rows.into_iter()
        .filter_map(|(path, value)| Some((path, value?)))
        .collect()
}

/// The walk over every overlay that the shared collector replaces.
fn linear_storage_rows(
    snap: &ReadSnapshot,
    acct: AccountHash,
    expected_gen: u64,
    prefix: &NibblePath,
    base: &mut SlotRows,
) -> HashMap<NibblePath, Option<U256>, FastBuildHasher> {
    let mut ov_map = HashMap::with_hasher(FastBuildHasher);
    for layer in snap.overlays() {
        if wipes(layer, acct) {
            base.clear();
            ov_map.clear();
        }
        for &(sp, row_opt) in layer.storage_in_prefix(acct, prefix) {
            match row_opt {
                Some(r) if r.storage_generation == expected_gen => {
                    ov_map.insert(sp, Some(r.value));
                }
                _ => {
                    ov_map.insert(sp, None);
                }
            }
        }
    }
    ov_map
}

fn check_storage_scans(snap: &ReadSnapshot, disk: &ReadSnapshot, owner: u8, prefix: NibblePath) {
    let a = acct(owner);
    let live = snap
        .account_row(a)
        .unwrap()
        .map_or(1, |row| row.storage_generation);
    let durable = disk
        .account_row(a)
        .unwrap()
        .map_or(1, |row| row.storage_generation);
    for generation in [live, durable] {
        let base = scan_account_storage_prefix_sorted_v2(disk, a, generation, prefix).unwrap();
        let mut kept = base.clone();
        let rows = linear_storage_rows(snap, a, generation, &prefix, &mut kept);
        let label = format!("owner {owner} prefix {prefix:?}");
        let mut got = base.clone();
        let mut got_rows = HashMap::with_hasher(FastBuildHasher);
        collect_storage_overlay_rows(snap, a, generation, &prefix, &mut got, &mut got_rows);
        assert_eq!((&got, &got_rows), (&kept, &rows), "{label}");

        let scanned = scan_account_storage_prefix_sorted_v2(snap, a, generation, prefix).unwrap();
        assert_eq!(scanned, merged(&kept, &rows, &[]), "{label}");
        let mut muts: Vec<_> = [0, 1, 2, 4, 21, 33]
            .into_iter()
            .map(|s| {
                (
                    NibblePath::from_h256(&slot(s).0),
                    (s % 2 == 0).then_some(U256::MAX),
                )
            })
            .filter(|(path, _)| path.slice(0, prefix.len()) == prefix)
            .collect();
        muts.sort_unstable_by_key(|m| m.0);
        for muts in [&[][..], &muts] {
            let expected = merged(&kept, &rows, muts);
            let got = merge_preloaded_storage_prefix_with_scratch(
                snap,
                a,
                generation,
                prefix,
                &base,
                muts,
                |rows| rows.to_vec(),
            );
            assert_eq!(got, expected, "{label}");
            // A threshold above every bucket keeps the summary a pure function of the rows.
            let summary = compute_summary_from_sorted_slots(&expected);
            let mut anchors = Vec::new();
            let got = merge_preloaded_storage_prefix_with_auth(
                snap,
                a,
                generation,
                prefix,
                &base,
                muts,
                1_000,
                7,
                &mut anchors,
            );
            assert_eq!(got, summary, "{label}");
            let cp = CompactAnchorPrefix::from_nibble_path(&prefix).unwrap();
            let got = update_unsplit_storage_bucket_adaptive(
                snap,
                a,
                generation,
                prefix,
                cp,
                None,
                false,
                muts,
                1_000,
                7,
                &mut anchors,
            );
            assert_eq!(got.unwrap(), summary, "{label}");
            assert!(anchors.is_empty());
        }
    }
}

fn check_state_scans(snap: &ReadSnapshot, disk: &ReadSnapshot, prefix: NibblePath) {
    let base: AccountRows = scan_state_bucket_sorted_v2(disk, prefix).unwrap();
    let mut rows = HashMap::with_hasher(FastBuildHasher);
    for layer in snap.overlays() {
        for &(path, state) in layer.accounts_in_prefix(&prefix) {
            rows.insert(path, state);
        }
    }
    let mut got = HashMap::with_hasher(FastBuildHasher);
    collect_state_overlay_rows(snap, &prefix, &mut got);
    assert_eq!(got, rows, "prefix {prefix:?}");
    let scanned = scan_state_bucket_sorted_v2(snap, prefix).unwrap();
    assert_eq!(scanned, merged(&base, &rows, &[]), "prefix {prefix:?}");
    let mut muts: Vec<_> = [0, 1, 2, 6, 9]
        .into_iter()
        .map(|i| {
            (
                NibblePath::from_account(acct(i)),
                (i % 2 == 0).then(AccountState::default),
            )
        })
        .filter(|(path, _)| path.slice(0, prefix.len()) == prefix)
        .collect();
    muts.sort_unstable_by_key(|m| m.0);
    for muts in [&[][..], &muts] {
        let got = merge_preloaded_state_prefix_with_scratch(snap, prefix, &base, muts, |rows| {
            rows.to_vec()
        });
        assert_eq!(got, merged(&base, &rows, muts), "prefix {prefix:?}");
        let mut scratch = V2WorkerScratch::default();
        assert_eq!(
            collect_eff_acct_muts(snap, &prefix, muts, &mut scratch),
            !rows.is_empty()
        );
        if !rows.is_empty() {
            let mut expected: BTreeMap<_, _> = rows.iter().map(|(&p, &v)| (p, v)).collect();
            expected.extend(muts.iter().copied());
            assert!(scratch.eff_acct_muts.iter().copied().eq(expected));
        }
    }
}

/// Compare every overlay scan at depths 0 to 6 with the linear walk.
fn check_scans(snap: &ReadSnapshot) {
    let mut disk = snap.clone();
    disk.overlay_end = 0;
    for depth in 0..=6 {
        for i in [0, 1, 2, 3, 4, 7, ACCOUNTS] {
            check_state_scans(
                snap,
                &disk,
                NibblePath::from_account(acct(i)).slice(0, depth),
            );
        }
        for owner in 0..=7 {
            for s in [0, 1, 2, 5, SLOTS] {
                let prefix = NibblePath::from_h256(&slot(s).0).slice(0, depth);
                check_storage_scans(snap, &disk, owner, prefix);
            }
        }
    }
}

#[test]
fn indexed_overlay_scans_match_linear_walks() {
    // Without the bucket cache every update takes the scan instead of the cached fast path.
    for cache_bytes in [0, 1 << 20] {
        let (db, blocks) = layered(config().hot_subtree_cache_bytes_strict(cache_bytes));
        let tip = db.begin_read(At::Head).unwrap();
        check_scans(&tip);
        let mut unindexed = tip.clone();
        let mut published = Published::clone(&tip.published);
        published.tip_index = None;
        unindexed.published = Arc::new(published);
        assert!(unindexed.tip_index_parts().is_none());
        check_scans(&unindexed);
        check_scans(&db.begin_read(At::BlockHash(blocks[24].0.hash)).unwrap());

        let mut model = blocks.last().unwrap().1.clone();
        let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
        for ops in private_blocks() {
            branch = branch.apply(&model.step(branch.block(), 0, &ops)).unwrap();
        }
        let (_, base_len, _) = branch.snapshot().tip_index_parts().unwrap();
        assert_eq!(
            (base_len, branch.snapshot().overlay_end),
            (INDEXED, INDEXED + TAIL + 8)
        );
        check_scans(branch.snapshot());
    }
}

#[test]
fn state_masks_name_exactly_the_overlays_that_touch_a_bucket() {
    let (db, _) = layered(config());
    let snap = db.begin_read(At::Head).unwrap();
    let (index, base_len, _) = snap.tip_index_parts().unwrap();
    let mut narrower = 0;
    for i in 0..=ACCOUNTS {
        let path = NibblePath::from_account(acct(i));
        let overlays = |depth: usize| -> Vec<usize> {
            let touches = |layer: &CommitOverlay| {
                let mut paths = layer.accounts.keys().map(|&a| NibblePath::from_account(a));
                paths.any(|p| p.slice(0, depth) == path.slice(0, depth))
            };
            (0..base_len)
                .filter(|&i| touches(&snap.overlays()[i]))
                .collect()
        };
        let b3: Vec<_> =
            mask_overlays(index.state_b3_mask(bucket_index_from_path(&path, 3))).collect();
        let b4: Vec<_> =
            mask_overlays(index.state_b4_mask(bucket_index_from_path(&path, 4))).collect();
        assert_eq!(b3, overlays(3));
        assert_eq!(b4, overlays(4));
        narrower += usize::from(b4.len() < b3.len());
    }
    assert!(narrower > 0);
    assert_eq!(
        mask_overlays([u64::MAX; 4]).collect::<Vec<_>>(),
        (0..256).collect::<Vec<_>>()
    );
}

fn build(branch: &StateBranch, update: &FlatBlockUpdate, demand: bool) -> V2OverlayBuild {
    let state = &branch.0;
    let l3 = L3Overrides::for_branch(state.l3_base.as_ref().unwrap(), &state.l3_delta);
    let anchors = state.snapshot.v2_anchors.as_ref().unwrap();
    build_v2_inline_merkle_overlay(
        update,
        &state.snapshot,
        anchors,
        Some(&l3),
        Some(&state.upper),
        None,
        None,
        None,
        None,
        (0, 0),
        demand,
    )
    .unwrap()
}

/// Run `f` and return what the overlay builder did meanwhile.
fn probed<T>(serial: bool, f: impl FnOnce() -> T) -> (T, BuildProbe) {
    BUILD_PROBE.set(BuildProbe {
        serial,
        ..Default::default()
    });
    let out = f();
    (out, BUILD_PROBE.take())
}

/// Every field that a commit, a later block or a proof can read.
fn assert_same_build(got: &V2OverlayBuild, want: &V2OverlayBuild) {
    let sorted = |build: &V2OverlayBuild| {
        let mut roots = build.1.clone();
        roots.sort_unstable();
        roots
    };
    assert_eq!(sorted(got), sorted(want));
    assert_eq!(got.4.root, want.4.root);
    assert_eq!(got.4.level2, want.4.level2);
    assert_eq!(got.4.level1, want.4.level1);
    let (got, want) = (&got.0, &want.0);
    assert_eq!(got.block, want.block);
    assert_eq!(got.accounts, want.accounts);
    assert_eq!(got.accounts_sorted, want.accounts_sorted);
    assert_eq!(got.wiped_owners, want.wiped_owners);
    assert_eq!(got.storage_slots, want.storage_slots);
    assert_eq!(got.account_anchor_locs, want.account_anchor_locs);
    assert_eq!(got.state_anchors, want.state_anchors);
    assert_eq!(got.state_anchors_colocated, want.state_anchors_colocated);
    assert_eq!(got.storage_anchors, want.storage_anchors);
    assert_eq!(
        got.storage_anchors_colocated,
        want.storage_anchors_colocated
    );
    assert_eq!(got.state_anchors_l3, want.state_anchors_l3);
    assert_eq!(got.approx_bytes, want.approx_bytes);
}

#[test]
fn demand_only_deltas_match_batched_ones() {
    for checkpoint_all in [false, true] {
        let (db, blocks) = layered(config());
        if checkpoint_all {
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
        let model = &blocks.last().unwrap().1;
        let mut cases: Vec<_> = private_blocks()
            .into_iter()
            .map(|ops| (ops, true))
            .collect();
        // The limits are 64 accounts and 256 slots, whichever accounts the slots belong to.
        for (accounts, slots, demand) in [
            (64, 40, true),
            (65, 40, false),
            (2, 256, true),
            (2, 257, false),
        ] {
            let mut ops: Vec<_> = (0..accounts - 2).map(|i| Op::Touch(100 + i)).collect();
            let writes = |from: usize, to: usize| (from..to).map(|s| (s as u8, 5)).collect();
            ops.push(Op::Write(0, writes(0, slots - 1)));
            ops.push(Op::Write(1, writes(0, 1)));
            cases.push((ops, demand));
        }
        let mut skipped = (0, 0);
        for (ops, takes_demand_path) in cases {
            for cold in [true, false] {
                let mut next = model.clone();
                let update = next.step(db.head_block(), 0, &ops);
                let [(batched, eager), (demand, lazy)] = [false, true].map(|demand| {
                    if cold {
                        db.clear_cache();
                    }
                    let branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
                    probed(false, || build(&branch, &update, demand))
                });
                assert_eq!(batched.0.block.state_root, next.root());
                assert_same_build(&demand, &batched);
                if takes_demand_path {
                    assert_eq!((demand.3.v4_wave_keys, demand.3.coloc_keys), (0, 0));
                    assert_eq!(lazy.leaf_prefetches, 0);
                    skipped.0 += batched.3.v4_wave_keys;
                    skipped.1 += eager.leaf_prefetches;
                } else {
                    assert_eq!(lazy, eager);
                    assert!(eager.leaf_prefetches > 0);
                }

                let probes: Vec<_> = (0..=SLOTS).step_by(3).map(slot).collect();
                let [batched, demand] = [false, true].map(|demand| {
                    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
                    base.apply_with(&update, demand).unwrap()
                });
                assert_eq!(batched.block(), demand.block());
                for i in (0..9).chain([100, ACCOUNTS]) {
                    assert_eq!(
                        batched.snapshot().get_proof_v2(acct(i), &probes).unwrap(),
                        demand.snapshot().get_proof_v2(acct(i), &probes).unwrap()
                    );
                }
            }
        }
        // The demand path did skip work that the batched one performs.
        assert!(skipped.1 > 0);
        assert!(!checkpoint_all || skipped.0 > 0);
    }
}

#[test]
fn batched_prefix_updates_match_serial_ones_across_layout_changes() {
    for checkpoint_all in [false, true] {
        let (db, blocks) = layered(config());
        if checkpoint_all {
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
        let mut model = blocks.last().unwrap().1.clone();
        let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
        let (mut batched, mut serial) = (base.fork(), base);
        let mut locs = HashSet::new();
        let mut split_buckets = 0;
        for (i, ops) in layout_blocks()
            .into_iter()
            .chain(private_blocks())
            .enumerate()
        {
            let update = model.step(batched.block(), 0, &ops);
            for cold in [true, false] {
                let builds = [true, false].map(|run_serial| {
                    if cold {
                        db.clear_cache();
                    }
                    probed(run_serial, || build(&batched, &update, true))
                });
                let [(want, reference), (got, probe)] = &builds;
                assert_same_build(got, want);
                assert_eq!((reference.storage_batches, reference.state_batches), (0, 0));
                // Wiped and new contracts are built from scratch instead of updated.
                let updated = |a: &&AccountHash| {
                    !got.0.wiped_owners.contains_key(a)
                        && batched.snapshot().account(**a).unwrap().is_some()
                };
                let contracts = got.0.storage_by_account.keys().filter(updated).count();
                assert!(probe.storage_batches > 0 || contracts < 2, "block {i}");
                assert!(
                    probe.state_batches > 0 || got.0.state_anchors_l3.len() < 2,
                    "block {i}"
                );
                locs.extend(got.0.account_anchor_locs.values().map(|loc| *loc as u8));
            }
            // Dirty buckets that are split already meet in one wave at depth three.
            let l3 = collect_l3_overrides(batched.snapshot());
            let level3 = &batched.snapshot().v2_anchors.as_ref().unwrap().level3;
            let dirty = build(&batched, &update, true).0.state_anchors_l3;
            let split = |b: usize| l3.get(&b).unwrap_or(&level3[b]).is_split();
            split_buckets = split_buckets.max(dirty.iter().filter(|(b, _)| split(*b)).count());

            // A wrong anchor changes no root until a later block reads it, so both chains go on.
            batched = batched.apply(&update).unwrap();
            serial = probed(true, || serial.apply(&update).unwrap()).0;
            assert_eq!(batched.block(), serial.block());
            check_indexes(&batched);
            check_state(batched.snapshot(), &model);
        }
        let probes: Vec<_> = (0..=SLOTS).chain(UNIFORM..UNIFORM + 48).map(slot).collect();
        for i in 0..=ACCOUNTS {
            assert_eq!(
                batched.snapshot().get_proof_v2(acct(i), &probes).unwrap(),
                serial.snapshot().get_proof_v2(acct(i), &probes).unwrap()
            );
        }
        assert!(split_buckets >= 2);
        for loc in [
            StorageAnchorLoc::Inline,
            StorageAnchorLoc::CoLocated,
            StorageAnchorLoc::MerkleTree,
        ] {
            assert!(locs.contains(&(loc as u8)), "{loc:?}");
        }
    }
}

struct OwnedRequest {
    owner: u8,
    generation: u64,
    prefix: NibblePath,
    known: Option<Option<SubtreeSummary>>,
    colocated: bool,
    muts: Vec<(NibblePath, Option<U256>)>,
}

/// The update of `muts` under `prefix`, and the updates of every dirty branch below it.
#[allow(clippy::too_many_arguments)]
fn collect_requests(
    snap: &ReadSnapshot,
    owner: u8,
    generation: u64,
    prefix: NibblePath,
    existing: Option<SubtreeSummary>,
    colocated: bool,
    muts: &[(NibblePath, Option<U256>)],
    out: &mut Vec<OwnedRequest>,
) {
    let mut push = |known| {
        out.push(OwnedRequest {
            owner,
            generation,
            prefix,
            known,
            colocated,
            muts: muts.to_vec(),
        });
    };
    // A split anchor may also be left for the update to look up.
    let split = existing.as_ref().is_some_and(SubtreeSummary::is_split);
    if split {
        push(None);
    }
    push(Some(existing.clone()));
    let Some(children) = existing.as_ref().and_then(SubtreeSummary::inline_children) else {
        return;
    };
    for group in muts.chunk_by(|a, b| a.0.get(prefix.len()) == b.0.get(prefix.len())) {
        let nib = group[0].0.get(prefix.len());
        let child = &children[usize::from(nib)];
        let path = push_nibble(prefix, nib);
        let colocated = child.is_colocated_split();
        let known = if child.is_split() {
            lookup_storage_anchor_v2_routed(snap, acct(owner), generation, path, colocated, None)
                .unwrap()
        } else {
            Some(children.get_summary(usize::from(nib)))
        };
        collect_requests(snap, owner, generation, path, known, colocated, group, out);
    }
}

type SortedDeltas = Vec<(
    CompactAnchorPrefix,
    bool,
    Option<SubtreeSummary>,
    Option<u16>,
)>;

fn sorted_deltas(anchors: AnchorDeltaVec) -> SortedDeltas {
    let heap = |s: &SubtreeSummary| s.inline_children_with_heap().map(|(_, bytes)| bytes);
    let mut deltas: SortedDeltas = anchors
        .into_iter()
        .map(|d| {
            let bytes = d.summary.as_ref().and_then(heap);
            (d.prefix, d.colocated, d.summary, bytes)
        })
        .collect();
    deltas.sort_by_key(|d| (d.0.raw_u32(), d.1));
    // The overlay keeps one delta per key, so the order within a request cannot matter.
    assert!(
        deltas
            .windows(2)
            .all(|w| (w[0].0, w[0].1) != (w[1].0, w[1].1) || w[0].2 == w[1].2)
    );
    deltas
}

/// Compare one batch over all `requests` with one scalar update per request.
fn check_storage_batch(snap: &ReadSnapshot, requests: &[OwnedRequest], batch_first: bool) {
    let scalar = || -> Vec<_> {
        let update = |r: &OwnedRequest| {
            let mut anchors = Vec::new();
            let summary = update_storage_prefix_adaptive_scalar(
                snap,
                acct(r.owner),
                r.generation,
                r.prefix,
                r.known.as_ref().map(Option::as_ref),
                r.colocated,
                &r.muts,
                None,
                None,
                true,
                &mut anchors,
            );
            (summary.unwrap(), sorted_deltas(anchors))
        };
        requests.iter().map(update).collect()
    };
    let batched = || -> Vec<_> {
        let reqs: Vec<_> = requests
            .iter()
            .map(|r| StoragePrefixBatchReq {
                acct: acct(r.owner),
                expected_gen: r.generation,
                prefix: r.prefix,
                known_existing: r.known.as_ref().map(Option::as_ref),
                was_colocated: r.colocated,
                sorted_muts: &r.muts,
            })
            .collect();
        let mut anchors = vec![Vec::new(); reqs.len()];
        let summaries =
            update_storage_prefixes_batched(snap, &reqs, None, None, true, &mut anchors).unwrap();
        summaries
            .into_iter()
            .zip(anchors.into_iter().map(sorted_deltas))
            .collect()
    };
    let (got, want) = if batch_first {
        let got = batched();
        (got, scalar())
    } else {
        let want = scalar();
        (batched(), want)
    };
    assert_eq!(got.len(), requests.len());
    for ((r, got), want) in requests.iter().zip(got).zip(want) {
        assert_eq!(got, want, "owner {} prefix {:?}", r.owner, r.prefix);
        let heap = |s: &SubtreeSummary| s.inline_children_with_heap().map(|(_, bytes)| bytes);
        assert_eq!(
            heap(&got.0),
            heap(&want.0),
            "owner {} prefix {:?}",
            r.owner,
            r.prefix
        );
    }
}

#[test]
fn storage_batches_match_scalar_updates_at_every_depth() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = |bound: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % bound
    };
    let mut splits_per_depth = [0usize; 8];
    let mut locs = HashSet::new();
    for ops in layout_blocks() {
        let snap = branch.snapshot();
        let mut requests = Vec::new();
        for owner in 0..9u8 {
            let Some((row, loc)) = snap.account_row_with_loc(acct(owner)).unwrap() else {
                continue;
            };
            locs.insert(loc as u8);
            let colocated = loc == StorageAnchorLoc::CoLocated;
            let root = NibblePath::empty();
            let generation = row.storage_generation;
            let existing = lookup_storage_anchor_v2_routed(
                snap,
                acct(owner),
                generation,
                root,
                colocated,
                None,
            )
            .unwrap();
            // One write, a few writes, a dense mix, and deleting everything but one slot.
            for round in 0..4 {
                let mut writes = BTreeMap::new();
                match round {
                    3 => {
                        let live = model.0.get(&owner).map(|(_, slots)| slots.keys().skip(1));
                        writes.extend(live.into_iter().flatten().map(|&s| (s, None)));
                    }
                    _ => {
                        for _ in 0..[1, 6, 60][round] {
                            let value = next(3).checked_sub(1).map(|v| U256::from_u64(v + 7));
                            writes.insert(next(176) as u8, value);
                        }
                    }
                }
                let mut muts: Vec<_> = writes
                    .into_iter()
                    .map(|(s, value)| (NibblePath::from_h256(&slot(s).0), value))
                    .collect();
                muts.sort_unstable_by_key(|m| m.0);
                if !muts.is_empty() {
                    let existing = existing.clone();
                    collect_requests(
                        snap,
                        owner,
                        generation,
                        root,
                        existing,
                        colocated,
                        &muts,
                        &mut requests,
                    );
                }
            }
        }
        for r in &requests {
            let split = matches!(&r.known, Some(Some(known)) if known.is_split());
            splits_per_depth[r.prefix.len().min(7)] += usize::from(split);
        }
        // Mix owners and depths within a batch, and run both orders from cold and warm caches.
        for i in (1..requests.len()).rev() {
            requests.swap(i, next(i as u64 + 1) as usize);
        }
        for batch_first in [false, true] {
            db.clear_cache();
            for size in [requests.len(), 8, 3] {
                requests
                    .chunks(size)
                    .for_each(|r| check_storage_batch(snap, r, batch_first));
            }
        }
        branch = branch.apply(&model.step(branch.block(), 0, &ops)).unwrap();
    }
    assert!(
        splits_per_depth[..7].iter().all(|&n| n >= 2),
        "{splits_per_depth:?}"
    );
    assert!([1u8, 2, 3].iter().all(|loc| locs.contains(loc)), "{locs:?}");
}

/// Everything that identifies the state a branch handle stands for.
fn identity(branch: &StateBranch) -> (BlockId, usize, usize, usize, *const Published) {
    (
        branch.block(),
        branch.depth(),
        branch.estimated_overlay_bytes(),
        branch.snapshot().overlay_end,
        Arc::as_ptr(&branch.snapshot().published),
    )
}

#[test]
fn apply_mut_matches_apply_and_reuses_its_descriptor() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut copied = base.fork();
    let mut linear = base;
    let mut private = None;
    for ops in private_blocks() {
        let update = model.step(copied.block(), 0, &ops);
        copied = copied.apply(&update).unwrap();
        let shared: Vec<_> = blocks_of(&linear).iter().map(Arc::strong_count).collect();
        linear.apply_mut(&update).unwrap();
        assert_eq!(linear.block(), copied.block());
        assert_eq!(linear.depth(), copied.depth());
        assert_eq!(
            linear.estimated_overlay_bytes(),
            copied.estimated_overlay_bytes()
        );
        check_indexes(&linear);
        check_state(linear.snapshot(), &model);
        // The first block written in place, and the last one.
        if [2, 8].contains(&linear.depth()) {
            check_scans(linear.snapshot());
        }
        // From the second block on, the descriptor and its filters stay where they are and no
        // canonical overlay gains or loses a reference.
        let published = &linear.snapshot().published;
        let place = (
            Arc::as_ptr(published),
            Arc::as_ptr(published.bloom.as_ref().unwrap()),
            Arc::as_ptr(published.tip_tail_bloom.as_ref().unwrap()),
        );
        if let Some(previous) = private.replace(place) {
            assert_eq!(place, previous);
            let after: Vec<_> = blocks_of(&linear).iter().map(Arc::strong_count).collect();
            assert_eq!(after[..INDEXED + TAIL], shared[..INDEXED + TAIL]);
        }
    }
    assert_eq!(linear.depth(), 8);
    let slots: Vec<_> = (0..=SLOTS).map(slot).collect();
    for i in 0..=ACCOUNTS {
        assert_eq!(
            linear.snapshot().get_proof_v2(acct(i), &slots).unwrap(),
            copied.snapshot().get_proof_v2(acct(i), &slots).unwrap()
        );
    }
}

fn blocks_of(branch: &StateBranch) -> &[Arc<CommitOverlay>] {
    branch.snapshot().overlays()
}

#[test]
fn apply_mut_leaves_forks_and_snapshots_alone() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut frozen = vec![];
    for (i, ops) in private_blocks().into_iter().enumerate() {
        // Alternate between a fork, a bare snapshot and neither.
        let before = (identity(&branch), model.clone());
        match i % 3 {
            0 => frozen.push((branch.snapshot().clone(), Some(branch.fork()), before)),
            1 => frozen.push((branch.snapshot().clone(), None, before)),
            _ => {}
        }
        branch
            .apply_mut(&model.step(branch.block(), 0, &ops))
            .unwrap();
        check_indexes(&branch);
        check_state(branch.snapshot(), &model);
        for (snapshot, fork, (id, model)) in &frozen {
            assert_eq!((snapshot.block(), snapshot.overlay_end), (id.0, id.3));
            assert_ne!(snapshot.block(), branch.block());
            check_state(snapshot, model);
            if let Some(fork) = fork {
                assert_eq!(identity(fork), *id);
                check_indexes(fork);
            }
        }
    }
    // A fork can still go its own way.
    let (_, fork, (_, mut model)) = frozen.swap_remove(0);
    let mut fork = fork.unwrap();
    fork.apply_mut(&model.step(fork.block(), 3, &[Op::Delete(0), Op::Touch(9)]))
        .unwrap();
    check_indexes(&fork);
    check_state(fork.snapshot(), &model);
}

#[test]
fn apply_mut_starts_from_a_historical_descriptor_the_ring_dropped() {
    let (db, blocks) = layered(config());
    let (at, mut model) = blocks[24].clone();
    let mut linear = db
        .begin_branch(At::BlockHash(at.hash), BranchLimits::default())
        .unwrap();
    // The branch becomes the only owner of a descriptor whose filters cover later blocks.
    db.checkpoint_through(db.head_block().hash).unwrap();
    assert_eq!(Arc::strong_count(&linear.snapshot().published), 1);
    assert!(linear.snapshot().published.tip > linear.snapshot().overlay_end);
    let mut copied = linear.apply(&model.clone().step(at, 0, &[])).unwrap();
    linear.apply_mut(&model.step(at, 0, &[])).unwrap();
    for ops in private_blocks() {
        let update = model.step(linear.block(), 0, &ops);
        copied = copied.apply(&update).unwrap();
        linear.apply_mut(&update).unwrap();
        assert_eq!(linear.block(), copied.block());
        assert!(linear.snapshot().published.wide_flat_bloom.is_none());
        check_indexes(&linear);
        check_state(linear.snapshot(), &model);
        // The first block written in place, and the last one.
        if [2, 8].contains(&linear.depth()) {
            check_scans(linear.snapshot());
        }
    }
}

#[test]
fn failed_apply_mut_changes_nothing() {
    let (db, blocks) = layered(config());
    let model = blocks.last().unwrap().1.clone();
    let first = private_blocks().remove(0);
    let bytes = {
        let base = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
        let child = base
            .apply(&model.clone().step(base.block(), 0, &first))
            .unwrap();
        child.estimated_overlay_bytes()
    };
    for max_depth in [1, 32] {
        let limits = BranchLimits {
            max_depth,
            max_overlay_bytes: bytes,
        };
        let mut model = model.clone();
        let mut branch = db.begin_branch(At::Head, limits).unwrap();
        branch
            .apply_mut(&model.step(branch.block(), 0, &first))
            .unwrap();
        let (before, state) = (identity(&branch), Arc::as_ptr(&branch.0));
        let valid = model.clone().step(branch.block(), 0, &filler(3));
        let mut orphan = valid.clone();
        orphan.parent.state_root = keccak256(b"other");
        let mut gap = valid.clone();
        gap.block_number += 1;
        let mut failures = 0;
        for update in [orphan, gap, valid] {
            let error = branch.apply_mut(&update).unwrap_err();
            failures += match error {
                BranchError::Database(DbError::ParentMismatch { .. }) => 1,
                BranchError::InvalidHeight { .. } => 10,
                BranchError::DepthLimit { limit: 1 } if max_depth == 1 => 100,
                BranchError::OverlayLimit { limit } if limit == bytes => 100,
                other => panic!("{other}"),
            };
            assert_eq!((identity(&branch), Arc::as_ptr(&branch.0)), (before, state));
            check_indexes(&branch);
            check_state(branch.snapshot(), &model);
        }
        assert_eq!(failures, 111);
    }
    // The branch still accepts a valid delta afterwards.
    let mut model = model;
    let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let mut orphan = model.clone().step(branch.block(), 0, &first);
    orphan.parent.number += 1;
    branch.apply_mut(&orphan).unwrap_err();
    branch
        .apply_mut(&model.step(branch.block(), 0, &first))
        .unwrap();
    check_state(branch.snapshot(), &model);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, failure_persistence: None, ..Default::default() })]

    #[test]
    fn random_branches_match_canonical_commits(
        canonical in blocks(4..=16),
        private in blocks(1..=8),
        fork in blocks(1..=2),
        durable in 0usize..16,
        rolled_back in 0usize..4,
        history in 0usize..3,
        fork_at in 0usize..8,
    ) {
        // Both account clusters start out split.
        let seed = (0..ACCOUNTS).step_by(3).chain(SECOND).map(Op::Touch).collect();
        let canonical: Vec<Vec<Op>> = std::iter::once(seed).chain(canonical).collect();
        let db = database(Database::create_v6, config());
        let mut models = vec![Model::default()];
        let mut ids = vec![db.head_block()];
        for (i, ops) in canonical.iter().enumerate() {
            let mut model = models[i].clone();
            ids.push(commit(&db, &mut model, 0, ops));
            models.push(model);
        }
        let durable = durable.min(canonical.len());
        if durable > 0 {
            db.checkpoint_through(ids[durable].hash).unwrap();
        }
        db.rollback(rolled_back.min(canonical.len() - durable)).unwrap();
        let head = db.head_block().number as usize;
        let start = head - history.min(head - durable);
        let at = if start == head { At::Head } else { At::BlockHash(ids[start].hash) };
        let base = db.begin_branch(at, BranchLimits::default()).unwrap();
        prop_assert_eq!(base.block(), ids[start]);
        check_indexes(&base);

        let mut chain = vec![(base, models[start].clone())];
        let mut updates = vec![];
        let mut linear = chain[0].0.fork();
        for ops in &private {
            let (parent, mut model) = chain.last().unwrap().clone();
            let update = model.step(parent.block(), 1, ops);
            let batched = build(&parent, &update, true);
            assert_same_build(&batched, &probed(true, || build(&parent, &update, true)).0);
            let child = parent.apply(&update).unwrap();
            check_indexes(&child);
            linear.apply_mut(&update).unwrap();
            prop_assert_eq!(linear.block(), child.block());
            prop_assert_eq!(linear.estimated_overlay_bytes(), child.estimated_overlay_bytes());
            check_indexes(&linear);
            chain.push((child, model));
            updates.push(update);
        }
        let (mut sibling, mut model) = chain[fork_at.min(private.len())].clone();
        for ops in &fork {
            sibling = sibling.apply(&model.step(sibling.block(), 2, ops)).unwrap();
            check_indexes(&sibling);
        }
        check_state(sibling.snapshot(), &model);
        let (tip, model) = chain.last().unwrap();
        check_state(tip.snapshot(), model);

        db.rollback_to_block(ids[start]).unwrap();
        for (update, (branch, _)) in updates.into_iter().zip(&chain[1..]) {
            prop_assert_eq!(db.commit_flat_v2(update).unwrap().visible.block, branch.block());
        }
    }
}
