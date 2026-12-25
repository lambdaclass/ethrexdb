//! Reads through selected overlays against walks over every overlay without any filter or index,
//! single reads, and a plain in-memory state.
use super::super::fixture::*;
use super::super::*;
use super::{AccountStorage, read_in_key_order};
use std::collections::{BTreeMap, BTreeSet};

fn wipes(layer: &CommitOverlay, a: AccountHash) -> bool {
    layer.wiped_owners.contains_key(&a) || matches!(layer.accounts.get(&a), Some(None))
}

/// Newest entry of every overlay in turn, each asked before its own wipe counts.
fn walk<T>(
    snap: &ReadSnapshot,
    a: AccountHash,
    entry: impl Fn(&CommitOverlay) -> Option<Option<T>>,
) -> OverlayHit<T> {
    for layer in snap.overlays().iter().rev() {
        if let Some(found) = entry(layer) {
            return OverlayHit::Resolved(found);
        }
        if wipes(layer, a) {
            return OverlayHit::Resolved(None);
        }
    }
    OverlayHit::Fallthrough
}

/// What the compared reads ran into, so that a test can tell it reached them.
#[derive(Default, Debug)]
struct Seen {
    by_index: usize,
    by_layers: usize,
    skipped_layers: usize,
    anchors: usize,
    colocated_anchors: usize,
    anchor_tombstones: usize,
    wiped: usize,
    slot_tombstones: usize,
    durable_slots: usize,
}

/// Compare every read of `snap` with its counterpart, asking the index and the layers in turn.
fn check(snap: &ReadSnapshot, model: &Model, seen: &mut Seen) {
    for owner in (0..=8).chain([ACCOUNTS]) {
        let a = acct(owner);
        let Some(live) = snap.owner_storage_gen(a).unwrap() else {
            assert!(!model.0.contains_key(&owner));
            continue;
        };
        // A wipe starts a new generation, which alone would hide the durable rows. Only a read of
        // their own generation shows that the wipe hides them too.
        let mut disk = snap.clone();
        disk.overlay_end = 0;
        let durable = disk.owner_storage_gen(a).unwrap();
        let generations = BTreeSet::from([live, live + 1, durable.unwrap_or(live)]);
        for generation in generations {
            let chosen = AccountStorage::new(snap, a, generation);
            let mut other = AccountStorage::new(snap, a, generation);
            other.by_index = !chosen.by_index && snap.tip_index_parts().is_some();
            other.rows = other
                .layers
                .iter()
                .filter_map(|layer| layer.storage_by_account.get(&a))
                .collect();
            for storage in [&chosen, &other] {
                seen.by_index += usize::from(storage.by_index);
                seen.by_layers += usize::from(!storage.by_index);
                seen.skipped_layers += snap.overlays().len() - storage.layers.len();
                check_account(
                    snap,
                    storage,
                    (generation == live).then_some((owner, model)),
                    seen,
                );
            }
        }
    }
}

fn check_account(
    snap: &ReadSnapshot,
    storage: &AccountStorage<'_>,
    live: Option<(u8, &Model)>,
    seen: &mut Seen,
) {
    let (a, generation) = (storage.account, storage.generation);
    let slots = || (0..=SLOTS).chain(UNIFORM..UNIFORM + 48);
    let mut prefixes = BTreeSet::from([NibblePath::empty()]);
    for layer in snap.overlays() {
        for anchors in [&layer.storage_anchors, &layer.storage_anchors_colocated] {
            let of_account = anchors.keys().filter(|(owner, _)| *owner == a);
            let before = prefixes.len();
            prefixes.extend(of_account.map(|(_, prefix)| prefix.to_nibble_path()));
            // Selecting overlays by their rows and wipes relies on this.
            if prefixes.len() > before {
                assert!(layer.storage_by_account.contains_key(&a) || wipes(layer, a));
            }
        }
    }
    for s in [0, 1, 2, 5, SLOTS, UNIFORM] {
        for depth in 1..=6 {
            prefixes.insert(NibblePath::from_h256(&slot(s).0).slice(0, depth));
        }
    }
    for prefix in prefixes {
        let compact = CompactAnchorPrefix::from_nibble_path(&prefix).unwrap();
        for colocated in [false, true] {
            let expected = walk(snap, a, |layer| {
                let anchors = if colocated {
                    &layer.storage_anchors_colocated
                } else {
                    &layer.storage_anchors
                };
                anchors.get(&(a, compact)).cloned()
            });
            match &expected {
                OverlayHit::Resolved(Some(_)) if colocated => seen.colocated_anchors += 1,
                OverlayHit::Resolved(Some(_)) => seen.anchors += 1,
                OverlayHit::Resolved(None) if !storage.wiped => seen.anchor_tombstones += 1,
                _ => {}
            }
            assert_eq!(storage.overlay_anchor(compact, colocated), expected);
            assert_eq!(
                storage.anchor(prefix, colocated).unwrap(),
                lookup_storage_anchor_v2_routed(snap, a, generation, prefix, colocated, None)
                    .unwrap(),
                "{prefix:?}"
            );
        }
        let scanned = storage.scan(prefix).unwrap();
        assert_eq!(
            scanned,
            scan_account_storage_prefix_sorted_v2(snap, a, generation, prefix).unwrap(),
            "{prefix:?}"
        );
        if let Some((owner, model)) = live {
            let rows = model.0[&owner].1.iter();
            let expected: BTreeMap<_, _> = rows
                .map(|(&s, &v)| (NibblePath::from_h256(&slot(s).0), U256::from_u64(v.into())))
                .filter(|(path, _)| path.slice(0, prefix.len()) == prefix)
                .collect();
            assert!(scanned.into_iter().eq(expected), "{prefix:?}");
        }
    }
    seen.wiped += usize::from(storage.wiped);
    for s in slots() {
        let expected = walk(snap, a, |layer| {
            layer.storage_slots.get(&(a, slot(s))).copied()
        });
        match expected {
            OverlayHit::Resolved(None) if !storage.wiped => seen.slot_tombstones += 1,
            OverlayHit::Fallthrough => seen.durable_slots += 1,
            _ => {}
        }
        assert_eq!(storage.overlay_slot(slot(s)), expected, "slot {s}");
        let visible = match expected {
            OverlayHit::Resolved(row) => row
                .filter(|row| row.storage_generation == generation)
                .map(|row| row.value),
            OverlayHit::Fallthrough => snap.durable_storage(a, generation, slot(s)).unwrap(),
        };
        assert_eq!(storage.slot(slot(s)).unwrap(), visible, "slot {s}");
        let Some((owner, model)) = live else { continue };
        let value = model.0[&owner].1.get(&s).map(|&v| U256::from_u64(v.into()));
        assert_eq!(visible, value, "slot {s}");
        assert_eq!(snap.storage(a, slot(s)).unwrap(), value, "slot {s}");
    }
}

/// Batches with repeats in no particular order against single reads and the model.
fn check_batches(snap: &ReadSnapshot, model: &Model) {
    assert_eq!(snap.get_accounts_batch(&[]).unwrap(), []);
    assert_eq!(snap.get_storage_batch(&[]).unwrap(), []);
    assert_eq!(
        snap.get_storage_for_account_batch(acct(0), &[]).unwrap(),
        []
    );

    // Stepping by a number coprime to the count visits all of it out of order.
    let owners: Vec<u8> = (0..200u32).map(|i| (i * 67 % 170) as u8).collect();
    let accounts: Vec<_> = owners.iter().map(|&i| acct(i)).collect();
    let expected: Vec<_> = owners.iter().map(|&i| model.account(i)).collect();
    assert_eq!(snap.get_accounts_batch(&accounts).unwrap(), expected);
    for (&a, expected) in accounts.iter().zip(&expected) {
        assert_eq!(snap.account(a).unwrap(), *expected);
        assert_eq!(snap.get_accounts_batch(&[a]).unwrap(), [*expected]);
        assert_eq!(snap.get_accounts_batch(&[a, a]).unwrap(), [*expected; 2]);
    }

    let value = |owner: u8, s: u8| {
        let (_, slots) = model.0.get(&owner)?;
        slots.get(&s).map(|&v| U256::from_u64(v.into()))
    };
    let keys: Vec<(u8, u8)> = (0..1_200u32)
        .map(|i| ((i * 7 % 10) as u8, (i * 89 % 180) as u8))
        .chain([(ACCOUNTS, 0), (0, 0), (0, 0), (3, 10), (1, 30)])
        .collect();
    let hashed: Vec<_> = keys.iter().map(|&(o, s)| (acct(o), slot(s))).collect();
    let expected: Vec<_> = keys.iter().map(|&(o, s)| value(o, s)).collect();
    assert_eq!(snap.get_storage_batch(&hashed).unwrap(), expected);
    for len in [1, 2, 3, 17] {
        for from in (0..hashed.len() - len).step_by(97) {
            let range = from..from + len;
            assert_eq!(
                snap.get_storage_batch(&hashed[range.clone()]).unwrap(),
                expected[range]
            );
        }
    }
    for owner in (0..=8).chain([ACCOUNTS]) {
        let slots: Vec<u8> = (0..250u32).map(|i| (i * 53 % 180) as u8).collect();
        for slots in [&slots[..], &slots[..1], &slots[3..5], &[7, 7, 7]] {
            let hashed: Vec<_> = slots.iter().map(|&s| slot(s)).collect();
            let expected: Vec<_> = slots.iter().map(|&s| value(owner, s)).collect();
            assert_eq!(
                snap.get_storage_for_account_batch(acct(owner), &hashed)
                    .unwrap(),
                expected
            );
            let single = hashed
                .iter()
                .map(|&s| snap.storage(acct(owner), s).unwrap());
            assert!(single.eq(expected));
        }
    }
}

fn check_format(create: Create, with_filter: bool) -> Seen {
    let mut seen = Seen::default();
    let (db, blocks) = layered_in(create, config());
    if with_filter {
        db.build_storage_filter(1 << 20, 0).unwrap();
    }
    let tip = db.begin_read(At::Head).unwrap();
    assert_eq!(tip.storage_filter.is_some(), with_filter);
    let model = &blocks.last().unwrap().1;
    check(&tip, model, &mut seen);
    check_batches(&tip, model);

    // Without its index the tip is read like a historical snapshot.
    let mut unindexed = tip.clone();
    let mut published = Published::clone(&tip.published);
    published.tip_index = None;
    unindexed.published = Arc::new(published);
    check(&unindexed, model, &mut seen);

    for (block, model) in blocks[3..].iter().step_by(3) {
        let snap = db.begin_read(At::BlockHash(block.hash)).unwrap();
        check(&snap, model, &mut seen);
        check_batches(&snap, model);
    }

    let mut model = model.clone();
    let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    for ops in private_blocks() {
        branch = branch.apply(&model.step(branch.block(), 0, &ops)).unwrap();
        check(branch.snapshot(), &model, &mut seen);
        check_batches(branch.snapshot(), &model);
    }
    seen
}

#[test]
fn selected_overlays_answer_like_all_of_them() {
    let seen = check_format(Database::create_v6, false);
    let Seen {
        by_index,
        by_layers,
        skipped_layers,
        anchors,
        colocated_anchors,
        anchor_tombstones,
        wiped,
        slot_tombstones,
        durable_slots,
    } = seen;
    for (what, count) in [
        ("reads through the index", by_index),
        ("reads through layers", by_layers),
        ("layers left out", skipped_layers),
        ("anchors", anchors),
        ("co-located anchors", colocated_anchors),
        ("anchor tombstones", anchor_tombstones),
        ("wiped storages", wiped),
        ("slot tombstones", slot_tombstones),
        ("durable slots", durable_slots),
    ] {
        assert!(count > 0, "no {what}");
    }
}

#[test]
fn selected_overlays_answer_like_all_of_them_with_a_storage_filter() {
    check_format(Database::create_v6, true);
}

#[test]
fn selected_overlays_answer_like_all_of_them_in_older_formats() {
    std::thread::scope(|scope| {
        for create in [Database::create_v2, Database::create_v5] {
            scope.spawn(move || check_format(create, false));
        }
    });
}

#[test]
fn batches_read_each_key_once_in_key_order() {
    let mut read = Vec::new();
    let values = read_in_key_order(&[5, 1, 5, 3, 1, 9], |key: i32| {
        read.push(key);
        Ok((key != 3).then_some(key * 10))
    });
    let expected = [Some(50), Some(10), Some(50), None, Some(10), Some(90)];
    assert_eq!(values.unwrap(), expected);
    assert_eq!(read, [1, 3, 5, 9]);

    // One failed read fails the batch instead of passing for an absent key.
    let failed = read_in_key_order(&[2, 4, 6], |key: i32| match key {
        4 => Err(DbError::StateUnavailable),
        _ => Ok(Some(key)),
    });
    assert!(matches!(failed, Err(DbError::StateUnavailable)));
}
