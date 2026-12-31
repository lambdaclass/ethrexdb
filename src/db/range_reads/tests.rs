//! Ordered range reads against single reads and a plain in-memory state.
use super::super::fixture::*;
use super::super::*;
use super::{FIRST_WINDOW_BITS, MANY_ROWS, Windows, window_end};
use crate::{FaultInjectingMemoryStore, keccak256};

const FIRST: H256 = H256::ZERO;
const LAST: H256 = H256([0xff; 32]);

fn before(H256(mut key): H256) -> H256 {
    for byte in key.iter_mut().rev() {
        let (next, overflowed) = byte.overflowing_sub(1);
        *byte = next;
        if !overflowed {
            break;
        }
    }
    H256(key)
}

fn accounts(snap: &ReadSnapshot, first: H256, last: H256) -> Vec<(AccountHash, AccountState)> {
    let mut rows = Vec::new();
    snap.visit_accounts_in_range(AccountHash(first), AccountHash(last), |account, state| {
        rows.push((account, state));
        true
    })
    .unwrap();
    rows
}

fn slots(snap: &ReadSnapshot, a: AccountHash, first: H256, last: H256) -> Vec<(SlotHash, U256)> {
    let mut rows = Vec::new();
    snap.visit_storage_in_range(a, SlotHash(first), SlotHash(last), |slot, value| {
        rows.push((slot, value));
        true
    })
    .unwrap();
    rows
}

/// Bounds at, just before and between the given keys, and around everything.
fn bounds(keys: impl Iterator<Item = H256>) -> Vec<(H256, H256)> {
    let mut edges = vec![FIRST, LAST];
    for key in keys.step_by(7).take(5) {
        edges.extend([key, before(key)]);
    }
    let pairs = edges
        .iter()
        .flat_map(|&a| edges.iter().map(move |&b| (a, b)));
    pairs.collect()
}

fn check(snap: &ReadSnapshot, model: &Model) {
    let mut expected: Vec<_> = (model.0.keys())
        .map(|&i| (acct(i), model.account(i).unwrap()))
        .collect();
    expected.sort_unstable_by_key(|&(account, _)| account);
    for (first, last) in bounds(expected.iter().map(|(account, _)| account.0)) {
        let inside =
            |(account, _): &&(AccountHash, AccountState)| (first..=last).contains(&account.0);
        let expected: Vec<_> = expected.iter().filter(inside).copied().collect();
        assert_eq!(accounts(snap, first, last), expected, "{first:?} {last:?}");
    }
    for stop in [1, 2, 9] {
        let mut seen = Vec::new();
        snap.visit_accounts_in_range(AccountHash(FIRST), AccountHash(LAST), |account, state| {
            seen.push((account, state));
            seen.len() < stop
        })
        .unwrap();
        assert_eq!(seen, expected[..stop.min(expected.len())]);
    }

    for owner in (0..=8).chain([ACCOUNTS]) {
        let a = acct(owner);
        let Some((_, rows)) = model.0.get(&owner) else {
            let found = snap.visit_storage_in_range(a, SlotHash(FIRST), SlotHash(LAST), |_, _| {
                panic!("a slot of an account that does not exist")
            });
            assert!(!found.unwrap());
            continue;
        };
        let mut expected: Vec<_> = (rows.iter())
            .map(|(&s, &value)| (slot(s), U256::from_u64(value.into())))
            .collect();
        expected.sort_unstable();
        for (first, last) in bounds(expected.iter().map(|(slot, _)| slot.0)) {
            let inside = |(slot, _): &&(SlotHash, U256)| (first..=last).contains(&slot.0);
            let expected: Vec<_> = expected.iter().filter(inside).copied().collect();
            assert_eq!(slots(snap, a, first, last), expected, "{owner}");
        }
    }
}

fn check_format(create: Create) {
    let (db, blocks) = layered_in(create, config());
    for (block, model) in &blocks[3..] {
        check(&db.begin_read(At::BlockHash(block.hash)).unwrap(), model);
    }
    // The same rows from pages alone, and from an older snapshot kept meanwhile.
    let (tip, model) = blocks.last().unwrap();
    let pinned = db.begin_read(At::Head).unwrap();
    db.checkpoint_through(tip.hash).unwrap();
    let sealed = db.begin_read(At::Head).unwrap();
    assert!(sealed.overlays().is_empty() && !pinned.overlays().is_empty());
    check(&sealed, model);
    check(&pinned, model);
}

#[test]
fn ranges_hold_what_single_reads_return() {
    check_format(Database::create_v6);
}

#[test]
fn ranges_hold_what_single_reads_return_in_older_formats() {
    std::thread::scope(|scope| {
        for create in [Database::create_v2, Database::create_v5] {
            scope.spawn(move || check_format(create));
        }
    });
}

#[test]
fn an_empty_state_has_empty_ranges() {
    let db = database(Database::create_v6, config());
    let snap = db.begin_read(At::Head).unwrap();
    assert!(accounts(&snap, FIRST, LAST).is_empty());
}

#[test]
fn a_failed_page_read_is_an_error() {
    let (db, blocks) = layered(config());
    db.checkpoint_through(blocks.last().unwrap().0.hash)
        .unwrap();
    let mut snap = db.begin_read(At::Head).unwrap();
    // The pages of this snapshot are in no such store.
    snap.store = Arc::new(FaultInjectingMemoryStore::new());
    snap.cache = Arc::new(S3FifoPageCache::new(0));
    let visited = snap.visit_accounts_in_range(AccountHash(FIRST), AccountHash(LAST), |_, _| true);
    assert!(visited.is_err());
}

/// The windows of a range, each reported to have held `rows` rows.
fn windows(first: H256, last: H256, rows: usize, most: usize) -> Vec<([u8; 32], [u8; 32])> {
    let mut windows = Windows::new(first, last);
    let mut taken = Vec::new();
    while let Some(window) = windows.take() {
        taken.push(window);
        if taken.len() == most {
            break;
        }
        windows.adapt(rows);
    }
    taken
}

#[test]
fn windows_cover_a_range_without_gaps_or_overlaps() {
    let some = keccak256(b"some");
    for (first, last) in [
        (FIRST, LAST),
        (some, LAST),
        (FIRST, some),
        (some, some),
        (LAST, LAST),
    ] {
        let taken = windows(first, last, 0, usize::MAX);
        assert!(
            taken.len() < 16,
            "{} windows for an empty range",
            taken.len()
        );
        assert_eq!((taken[0].0, taken.last().unwrap().1), (first.0, last.0));
        for pair in taken.windows(2) {
            assert_eq!(H256(pair[0].1), before(H256(pair[1].0)));
        }
    }
    assert!(windows(LAST, FIRST, 0, usize::MAX).is_empty());
}

#[test]
fn windows_shrink_while_they_hold_many_rows() {
    let mut windows = Windows::new(FIRST, LAST);
    windows.adapt(MANY_ROWS + 1);
    assert_eq!(windows.bits, FIRST_WINDOW_BITS - 1);
    windows.adapt(MANY_ROWS * 64);
    assert_eq!(windows.bits, FIRST_WINDOW_BITS - 7);
    windows.bits = 0;
    windows.adapt(usize::MAX);
    // One key is the narrowest window, and it still advances.
    assert_eq!(windows.take(), Some(([0; 32], [0; 32])));
    assert_ne!(windows.take().unwrap().0, [0; 32]);
    assert_eq!(window_end([0xff; 32], 9), [0xff; 32]);
}
