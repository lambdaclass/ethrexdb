#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, BranchLimits, Config, Database, EMPTY_TRIE_HASH,
    EthrexStateView, FaultInjectingMemoryStore, FlatBlockUpdate, H256, SlotHash, U256,
    hash_address, hash_slot, keccak256,
};

fn slot(i: u64) -> SlotHash {
    hash_slot(&U256::from_u64(i).0)
}

fn owner() -> AccountHash {
    hash_address(&[7; 20])
}

fn update(parent: BlockId, nonce: u64, wipe: bool) -> FlatBlockUpdate {
    FlatBlockUpdate {
        parent,
        block_number: parent.number + 1,
        block_hash: keccak256(&nonce.to_le_bytes()),
        accounts: vec![(
            owner(),
            Some(AccountState {
                nonce,
                ..Default::default()
            }),
        )],
        storage: vec![(owner(), vec![(slot(nonce), Some(U256::from_u64(nonce)))])],
        wiped_storages: if wipe { vec![owner()] } else { vec![] },
    }
}

fn setup() -> (Database, Arc<FaultInjectingMemoryStore>) {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create_v6(
        store.clone(),
        Config::default()
            .cache_bytes(0)
            .row_cache_bytes(0)
            .owner_gen_cache_bytes(0)
            .auto_checkpoint(false)
            .async_checkpoint(false),
        BlockId {
            state_root: EMPTY_TRIE_HASH,
            ..Default::default()
        },
    )
    .unwrap();
    let first = db
        .commit_flat_v2(update(db.head_block(), 1, false))
        .unwrap();
    db.checkpoint_through(first.visible.block.hash).unwrap();
    (db, store)
}

fn head(db: &Database) -> EthrexStateView {
    EthrexStateView::new(db.begin_read(At::Head).unwrap())
}

#[test]
fn prepared_hits_and_absences_survive_offline_but_misses_propagate_errors() {
    let (db, store) = setup();
    let view = head(&db);
    let a = owner();
    let absent = hash_address(&[8; 20]);
    let keys = [(a, slot(1)), (a, slot(2)), (a, slot(1))];
    let ready = view
        .prepare_reads(&[a, absent, a], &keys, 4, &AtomicBool::new(false))
        .unwrap()
        .unwrap();
    assert_eq!(view.prepared_read_stats(), None);
    let stats = ready.prepared_read_stats().unwrap();
    assert_eq!((stats.accounts, stats.slots), (2, 2));
    assert!(stats.traversal.pages_fetched > 0);
    let account = view.get_account_direct(a).unwrap();
    let value = U256::from_u64(1);
    store.set_offline(true);
    assert_eq!(ready.account_state(&[7; 20]).unwrap(), account);
    assert_eq!(ready.get_account_by_bytes(a.0.as_bytes()).unwrap(), account);
    assert_eq!(ready.get_account_direct(absent).unwrap(), None);
    assert_eq!(
        ready.get_account_and_code_hashed(a).unwrap().unwrap().0,
        account.unwrap()
    );
    assert_eq!(
        ready.storage_at(&[7; 20], &H256(value.0)).unwrap(),
        Some(value)
    );
    assert_eq!(
        ready
            .get_storage_by_bytes(a.0.as_bytes(), slot(1).0.as_bytes())
            .unwrap(),
        Some(value.0)
    );
    assert_eq!(ready.get_storage_direct(a, slot(2)).unwrap(), None);
    assert!(
        ready
            .matches_reads(
                &[(a, account), (absent, None)],
                &[(a, slot(1), Some(value)), (a, slot(2), None)]
            )
            .unwrap()
    );
    assert!(ready.storage_at_hashed(a, slot(3)).is_err());
    assert!(ready.matches_reads(&[], &[(a, slot(3), None)]).is_err());
    assert!(
        view.prepare_reads(&[a], &keys, 4, &AtomicBool::new(false))
            .is_err()
    );
    store.set_offline(false);
}

#[test]
fn batches_answer_like_single_reads_and_fail_instead_of_reporting_absence() {
    let (db, store) = setup();
    let absent = hash_address(&[8; 20]);
    let accounts = [absent, owner(), absent, owner()];
    let slots = [slot(2), slot(1), slot(3), slot(1)];
    let keys: Vec<_> = accounts.into_iter().zip(slots).collect();
    let check = |view: &EthrexStateView| {
        let single = accounts.map(|a| view.get_account_direct(a).unwrap());
        assert_eq!(view.get_accounts_batch(&accounts).unwrap(), single);
        assert_eq!(single.map(|a| a.is_some()), [false, true, false, true]);
        for keys in [&keys[..], &keys[1..2], &[]] {
            let single = keys.iter().map(|&(a, s)| view.storage_at_hashed(a, s).unwrap());
            assert!(view.get_storage_batch(keys).unwrap().into_iter().eq(single));
        }
        for account in [absent, owner()] {
            let single = slots.map(|s| view.storage_at_hashed(account, s).unwrap());
            assert_eq!(
                view.get_storage_for_account_batch(account, &slots).unwrap(),
                single
            );
        }
    };
    let durable = head(&db);
    check(&durable);
    // The second block only holds one of the slots, and the third wipes both.
    db.commit_flat_v2(update(db.head_block(), 2, false)).unwrap();
    check(&head(&db));
    db.commit_flat_v2(update(db.head_block(), 3, true)).unwrap();
    let wiped = head(&db);
    check(&wiped);

    store.set_offline(true);
    assert!(durable.get_accounts_batch(&accounts).is_err());
    assert!(durable.get_storage_batch(&keys).is_err());
    assert!(durable.get_storage_for_account_batch(owner(), &slots).is_err());
    // After the wipe the overlays answer every slot, and no durable row could change that.
    let expected = [None, None, Some(U256::from_u64(3)), None];
    assert_eq!(
        wiped.get_storage_for_account_batch(owner(), &slots).unwrap(),
        expected
    );
}

#[test]
fn cancellation_and_over_budget_decline_before_io() {
    let (db, store) = setup();
    let view = head(&db);
    store.set_offline(true);
    let a = owner();
    let cancel = AtomicBool::new(true);
    assert!(view.prepare_reads(&[a], &[], 1, &cancel).unwrap().is_none());
    assert!(view.prepare_reads(&[], &[], 0, &cancel).unwrap().is_none());
    let run = AtomicBool::new(false);
    assert!(
        view.prepare_reads(&[a], &[(a, slot(1))], 1, &run)
            .unwrap()
            .is_none()
    );
    assert!(view.prepare_reads(&[a], &[], 0, &run).unwrap().is_none());
    assert!(view.prepare_reads(&[], &[], 0, &run).unwrap().is_some());
    store.set_offline(false);
}

#[test]
fn hits_and_fallback_follow_the_same_snapshot_across_wipe_rollback_and_checkpoint() {
    let (db, _) = setup();
    let a = owner();
    let run = AtomicBool::new(false);
    let before = head(&db)
        .prepare_reads(&[a], &[(a, slot(1))], 2, &run)
        .unwrap()
        .unwrap();
    let prior = before.get_account_direct(a).unwrap();
    let wiped = db.commit_flat_v2(update(db.head_block(), 2, true)).unwrap();
    let during = head(&db)
        .prepare_reads(&[a], &[(a, slot(1))], 2, &run)
        .unwrap()
        .unwrap();
    assert!(!during.matches_reads(&[(a, prior)], &[]).unwrap());
    assert!(
        !during
            .matches_reads(&[], &[(a, slot(1), Some(U256::from_u64(1)))])
            .unwrap()
    );
    assert_eq!(db.rollback(1).unwrap(), before.block());
    let replacement = db
        .commit_flat_v2(update(db.head_block(), 3, false))
        .unwrap();
    db.checkpoint_through(replacement.visible.block.hash)
        .unwrap();
    assert_eq!(during.block(), wiped.visible.block);
    assert!(
        during
            .matches_reads(
                &[],
                &[
                    (a, slot(1), None),
                    (a, slot(2), Some(U256::from_u64(2))),
                    (a, slot(3), None)
                ]
            )
            .unwrap()
    );
    assert!(
        before
            .matches_reads(
                &[(a, prior)],
                &[(a, slot(1), Some(U256::from_u64(1))), (a, slot(3), None)]
            )
            .unwrap()
    );
    assert!(
        head(&db)
            .matches_reads(
                &[],
                &[
                    (a, slot(1), Some(U256::from_u64(1))),
                    (a, slot(2), None),
                    (a, slot(3), Some(U256::from_u64(3)))
                ]
            )
            .unwrap()
    );
}

#[test]
fn private_branch_and_concurrent_readers_across_unequal_batches() {
    let (db, _) = setup();
    let parent = db.begin_branch(At::Head, BranchLimits::default()).unwrap();
    let branch = parent.apply(&update(parent.block(), 2, false)).unwrap();
    let view = EthrexStateView::new(branch.snapshot().clone());
    let a = owner();
    let mut keys: Vec<_> = (3..2053).map(|i| (a, slot(i))).collect();
    keys.insert(1024, (a, slot(1)));
    keys.push((a, slot(2)));
    keys.push((a, slot(1)));
    let ready = view
        .prepare_reads(&[a], &keys, keys.len(), &AtomicBool::new(false))
        .unwrap()
        .unwrap();
    assert_eq!(ready.prepared_read_stats().unwrap().slots, 2052);
    std::thread::scope(|scope| {
        for chunk in keys.chunks(512) {
            let (ready, view) = (&ready, &view);
            scope.spawn(move || {
                for &(owner, s) in chunk {
                    assert_eq!(
                        ready.storage_at_hashed(owner, s).unwrap(),
                        view.storage_at_hashed(owner, s).unwrap()
                    );
                }
            });
        }
    });
    assert_eq!(head(&db).storage_at_hashed(a, slot(2)).unwrap(), None);
}
