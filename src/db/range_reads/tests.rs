//! Ordered range reads against single reads and a plain in-memory state.
use super::super::fixture::*;
use super::super::*;
use super::hash_of;
use crate::page::{
    FanOutPage, encode_branch_page, encode_branch_v3_page, encode_data_page_for_format,
};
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
fn ranges_hold_what_single_reads_return_with_sparse_anchors() {
    check_format(|store, config, genesis| {
        Database::create_v6_with_anchor_density(store, config, genesis, AnchorDensity::Sparse)
    });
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

/// Overlays of format v1 have no sorted rows, so a walk would miss what they changed.
#[test]
fn a_format_without_sorted_overlays_is_refused() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create(store, config(), BlockId::default(), None).unwrap();
    let snap = db.begin_read(At::Head).unwrap();
    let (first, last) = (AccountHash(FIRST), AccountHash(LAST));
    let accounts = snap.visit_accounts_in_range(first, last, |_, _| true);
    let (from, to) = (SlotHash(FIRST), SlotHash(LAST));
    let slots = snap.visit_storage_in_range(first, from, to, |_, _| true);
    for result in [accounts, slots.map(|_| ())] {
        assert!(matches!(
            result,
            Err(DbError::Page(PageError::UnsupportedVersion { .. }))
        ));
    }
}

/// 60,000 slots under one prefix of 24 bits, in the overlay and then in pages, are read as far as
/// the visitor wants them and no further.
#[test]
fn a_walk_that_stops_early_reads_little_of_a_crowded_storage() {
    let db = database(Database::create_v6, config());
    let owner = acct(0);
    let slot = |i: u32| {
        let mut hash = keccak256(&i.to_be_bytes()).0;
        hash[..3].copy_from_slice(&[0x12, 0x34, 0x56]);
        (SlotHash(H256(hash)), U256(keccak256(&hash).0))
    };
    let mut rows: Vec<_> = (0..60_000).map(slot).collect();
    rows.sort_unstable();
    let update = FlatBlockUpdate {
        parent: db.head_block(),
        block_number: 1,
        block_hash: keccak256(b"crowded"),
        accounts: vec![(owner, Some(AccountState::default()))],
        storage: vec![(owner, rows.iter().map(|&(s, v)| (s, Some(v))).collect())],
        wiped_storages: vec![],
    };
    let head = db.commit_flat_v2(update).unwrap().visible.block;
    for sealed in [false, true] {
        if sealed {
            db.checkpoint_through(head.hash).unwrap();
        }
        let snap = db.begin_read(At::Head).unwrap();
        assert_eq!(slots(&snap, owner, FIRST, LAST), rows);
        db.clear_cache();
        db.reset_io_stats();
        let mut seen = 0;
        snap.visit_storage_in_range(owner, SlotHash(FIRST), SlotHash(LAST), |_, _| {
            seen += 1;
            seen < 3
        })
        .unwrap();
        assert_eq!(seen, 3);
        let pages = db.io_stats().read_pages_requested;
        assert!(pages <= 8, "{pages} pages read for three slots");
        // The account walk steps over the storage instead of through it.
        db.clear_cache();
        db.reset_io_stats();
        assert_eq!(accounts(&snap, FIRST, LAST).len(), 1);
        let pages = db.io_stats().read_pages_requested;
        assert!(pages <= 16, "{pages} pages read for one account");
    }
}

#[test]
fn a_private_branch_is_read_like_a_block() {
    let (db, blocks) = layered(config());
    let mut model = blocks.last().unwrap().1.clone();
    let mut branch = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    for ops in private_blocks() {
        branch = branch.apply(&model.step(branch.block(), 0, &ops)).unwrap();
        check(branch.snapshot(), &model);
    }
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

/// A snapshot finds the account of a storage in the tree, whatever an earlier point read of it
/// came to.
#[test]
fn a_storage_is_found_without_the_answers_of_point_reads() {
    let (db, blocks) = layered(config());
    db.checkpoint_through(blocks.last().unwrap().0.hash)
        .unwrap();
    let snap = db.begin_read(At::Head).unwrap();
    let disk_gen = snap.published.disk.generation;
    let mut checked = 0;
    for a in accounts(&snap, FIRST, LAST).into_iter().map(|(a, _)| a) {
        let expected = slots(&snap, a, FIRST, LAST);
        for wrong in [None, Some(u64::MAX)] {
            snap.row_cache.insert_owner_gen(disk_gen, a, wrong);
            assert_eq!(slots(&snap, a, FIRST, LAST), expected);
        }
        checked += usize::from(!expected.is_empty());
    }
    assert!(checked > 0);
}

/// A tree with two levels of branches under one bucket of the root, and the page that `damage`
/// gives in place of the left branch, all with valid checksums.
fn two_branches(damage: impl Fn(Nested) -> AlignedPage) -> (FaultInjectingMemoryStore, PageRef) {
    let key = |byte: u8| nested_key(byte);
    let page_ref = |id| PageRef::new(id, 1);
    let store = FaultInjectingMemoryStore::new();
    let row = FlatAccountRow {
        account: AccountState::default(),
        storage_generation: 1,
    };
    let row = row.encode();
    let leaf = |id, byte| encode_data_page_for_format(false, page_ref(id), &[(key(byte), &row)]);
    let branch = |level, id, left, sep, right| {
        encode_branch_v3_page(
            level,
            page_ref(id),
            page_ref(left),
            &[(key(sep), page_ref(right))],
        )
    };
    let mut root = FanOutPage::empty(page_ref(2));
    root.children[0x11] = page_ref(3);
    root.child_levels[0x11] = 2;
    let pages = [
        (2, root.encode()),
        (3, branch(2, 3, 4, 0x80, 5)),
        (5, branch(1, 5, 8, 0xe0, 9)),
        (6, leaf(6, 0x10)),
        (7, leaf(7, 0x50)),
        (8, leaf(8, 0x90)),
        (9, leaf(9, 0xf0)),
    ];
    let left = damage(&|sep| branch(1, 4, 6, sep, 7).unwrap());
    for (id, page) in pages
        .into_iter()
        .map(|(id, page)| (id, page.unwrap()))
        .chain([(4, left)])
    {
        store.write_pages(&[WritePage { id, data: &page }]).unwrap();
    }
    (store, page_ref(2))
}

/// Builds the left branch with the separator it is given.
type Nested<'a> = &'a dyn Fn(u8) -> AlignedPage;
type Damage<'a> = &'a dyn Fn(Nested) -> AlignedPage;

fn nested_key(byte: u8) -> DbKey {
    let mut hash = [0; 32];
    hash[..2].copy_from_slice(&[0x11, byte]);
    DbKey::flat_account(AccountHash(H256(hash)))
}

/// Second bytes of the keys that a walk over the whole tree finds.
fn walk(
    store: &FaultInjectingMemoryStore,
    root: PageRef,
    cache: &S3FifoPageCache,
) -> Result<Vec<u8>> {
    let (mut from, mut found) = (nested_key(0), Vec::new());
    loop {
        let (_, end) = tree::visit_leaf_at(root, 100, &from, store, cache, |leaf| {
            for i in leaf.lower_bound(&from)..leaf.len() {
                found.push(hash_of(&leaf.key_at(i).path).0[1]);
            }
        })?;
        match end {
            Some(end) if end <= nested_key(0xff) => from = end,
            _ => return Ok(found),
        }
    }
}

/// A separator outside the branch's own part of the tree, or a second fan-out page, would send the
/// walk past pages that a point read still finds.
#[test]
fn a_branch_that_points_past_its_neighbour_is_refused() {
    let all = vec![0x10, 0x50, 0x90, 0xf0];
    let own = PageRef::new(4, 1);
    let cases: [(&str, bool, Damage); 5] = [
        ("intact", true, &|left| left(0x30)),
        ("above", false, &|left| left(0xc0)),
        ("at the upper bound", false, &|left| left(0x80)),
        ("empty fan-out", false, &|_| {
            FanOutPage::empty(own).encode().unwrap()
        }),
        ("full fan-out", false, &|_| {
            let mut page = FanOutPage::empty(own);
            page.children[0x11] = PageRef::new(6, 1);
            page.encode().unwrap()
        }),
    ];
    for (what, intact, damage) in cases {
        let (store, root) = two_branches(damage);
        for cache in [S3FifoPageCache::new(0), S3FifoPageCache::new(1 << 20)] {
            // The second walk finds the pages in the cache, the first one some of them.
            let point = |byte| {
                let key = nested_key(byte);
                tree::point_get_with(root, 100, &key, &store, &cache, |row| row.is_some())
            };
            assert!(point(0x90).unwrap() && point(0xf0).unwrap(), "{what}");
            let _ = point(0x10);
            for _ in 0..2 {
                let found = walk(&store, root, &cache);
                assert!(
                    if intact {
                        found.unwrap() == all
                    } else {
                        found.is_err()
                    },
                    "{what}"
                );
            }
        }
    }
}

/// The same branch twice in a parent: the second time, its separator is below its bounds.
#[test]
fn a_branch_in_the_place_of_its_neighbour_is_refused() {
    let (store, root) = two_branches(|left| left(0x30));
    let (left, page_ref) = (PageRef::new(4, 1), |id| PageRef::new(id, 1));
    let twice = encode_branch_v3_page(2, page_ref(3), left, &[(nested_key(0x80), left)]).unwrap();
    store
        .write_pages(&[WritePage {
            id: 3,
            data: &twice,
        }])
        .unwrap();
    for cache in [S3FifoPageCache::new(0), S3FifoPageCache::new(1 << 20)] {
        for _ in 0..2 {
            assert!(walk(&store, root, &cache).is_err());
        }
    }
}

/// A leaf that is a child of one branch twice, on both sides of another: the prefix index gives a
/// point read the leaf for every key, while the separators route all accounts to the other one.
#[test]
fn a_leaf_twice_in_a_branch_is_refused() {
    let page_ref = |id| PageRef::new(id, 1);
    let account = |byte| DbKey::flat_account(AccountHash(H256([byte; 32])));
    let row = FlatAccountRow {
        account: AccountState::default(),
        storage_generation: 1,
    };
    let row = row.encode();
    let last_storage = DbKey::flat_storage(AccountHash(LAST), SlotHash(FIRST));
    let branch = |children: [u64; 3]| {
        let [left, middle, right] = children.map(page_ref);
        let separators = [(account(0), middle), (last_storage, right)];
        encode_branch_page(1, page_ref(2), left, &separators).unwrap()
    };
    let leaf = |id, byte| {
        encode_data_page_for_format(false, page_ref(id), &[(account(byte), &row)]).unwrap()
    };
    let store = FaultInjectingMemoryStore::new();
    for (id, page) in [
        (2, branch([3, 4, 3])),
        (3, leaf(3, 0x50)),
        (4, leaf(4, 0x90)),
    ] {
        store.write_pages(&[WritePage { id, data: &page }]).unwrap();
    }

    for cache in [S3FifoPageCache::new(0), S3FifoPageCache::new(1 << 20)] {
        let index = tree::build_prefix_jump_table(page_ref(2), 100, &store, &cache);
        let point = |byte| {
            let (key, index) = (account(byte), index.as_ref());
            tree::point_get_with_jump(page_ref(2), 100, &key, &store, &cache, index, |row| {
                row.is_some()
            })
        };
        assert_eq!(index.is_some(), cache.capacity_frames() > 0);
        if index.is_some() {
            assert!(point(0x50).unwrap(), "the index leads to the leaf");
        }
        // The second time, the cache has the branch.
        for _ in 0..2 {
            let read = tree::visit_leaf_at(page_ref(2), 100, &account(0), &store, &cache, |_| {});
            assert!(read.is_err());
        }
    }
}
