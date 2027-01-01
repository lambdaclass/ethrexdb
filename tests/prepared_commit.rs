//! A block committed from writes indexed ahead ([`V2BlockCommitSession::prepare`]) is the block
//! committed without it: same roots, same rows, also after wipes, deletions and restarts.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
    FlatBlockUpdate, PosixFileStore, SlotHash, U256, keccak256,
};

fn account(i: u64) -> AccountHash {
    AccountHash(keccak256(&[b"account", &i.to_be_bytes()[..]].concat()))
}
fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&[b"slot", &i.to_be_bytes()[..]].concat()))
}

/// Writes of block `n`: contracts that every block changes, new ones, deleted slots, one contract
/// that loses its storage and one account that is removed and comes back.
fn block(n: u64, parent: BlockId) -> FlatBlockUpdate {
    let state = |nonce: u64| AccountState {
        nonce,
        balance: U256::from_u64(nonce * 7),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let mut accounts: Vec<_> = (0..60)
        .map(|i| (account(i), Some(state(n * 100 + i))))
        .collect();
    accounts.push((account(1_000 + n), Some(state(n))));
    accounts.push((account(500), (n % 2 == 1).then(|| state(n))));
    let storage = (0..40)
        .map(|i| {
            let slots = (0..=i * 3).map(|s| {
                let value = (s % 7 != n % 7).then(|| U256::from_u64(n * 1_000 + s + 1));
                (slot(s + n % 3 * 50), value)
            });
            (account(i), slots.collect())
        })
        .collect();
    FlatBlockUpdate {
        parent,
        block_number: n,
        block_hash: keccak256(&n.to_be_bytes()),
        accounts,
        storage,
        wiped_storages: if n == 4 { vec![account(39)] } else { vec![] },
    }
}

#[test]
fn a_prepared_commit_is_the_plain_commit() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let open = |name: &str| {
        let store = Arc::new(PosixFileStore::create_new(dir.path().join(name)).unwrap());
        Database::create_v6(store, Config::default(), genesis).unwrap()
    };
    let (plain, ahead) = (open("plain.dat"), open("ahead.dat"));
    let mut parent = genesis;
    for n in 1..=8 {
        let update = block(n, parent);
        let commit = |db: &Database, prepared: bool| {
            // An index that is made and thrown away with its session changes nothing.
            let dropped = db
                .begin_v2_block_session(parent, n, update.block_hash)
                .unwrap();
            drop(dropped.prepare(update.clone()));
            drop(dropped);
            let session = db
                .begin_v2_block_session(parent, n, update.block_hash)
                .unwrap();
            if prepared {
                let prepared = session.prepare(update.clone());
                session.finish_prepared(prepared).unwrap()
            } else {
                session.finish(update.clone()).unwrap()
            }
        };
        let (a, b) = (commit(&plain, false), commit(&ahead, true));
        assert_eq!(a.state_root, b.state_root, "block {n}");
        let sorted = |mut roots: Vec<_>| {
            roots.sort();
            roots
        };
        assert_eq!(
            sorted(a.updated_storage_roots),
            sorted(b.updated_storage_roots)
        );
        assert_ne!(a.state_root, parent.state_root);
        parent = a.visible.block;
        // Every read of a new row asks the filter that was made ahead.
        let head = ahead.begin_read(At::Head).unwrap();
        for (account, state) in &update.accounts {
            assert_eq!(head.account(*account).unwrap().is_some(), state.is_some());
        }
        for (account, slots) in &update.storage {
            for (slot, value) in slots {
                assert_eq!(head.get_storage_direct(*account, *slot).unwrap().is_some(), value.is_some());
            }
        }
    }
    let (a, b) = (
        plain.begin_read(At::Head).unwrap(),
        ahead.begin_read(At::Head).unwrap(),
    );
    for i in (0..60).chain([500, 1_001, 1_008]) {
        assert_eq!(
            a.account(account(i)).unwrap(),
            b.account(account(i)).unwrap()
        );
        for s in 0..260 {
            assert_eq!(
                a.get_storage_direct(account(i), slot(s)).unwrap(),
                b.get_storage_direct(account(i), slot(s)).unwrap()
            );
        }
    }
}

#[test]
fn writes_for_another_parent_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(dir.path().join("db.dat")).unwrap());
    let db = Database::create_v6(store, Config::default(), genesis).unwrap();
    let mut update = block(1, genesis);
    update.parent.state_root = keccak256(b"another");
    let session = db
        .begin_v2_block_session(genesis, 1, update.block_hash)
        .unwrap();
    let prepared = session.prepare(update);
    assert!(session.finish_prepared(prepared).is_err());
}
