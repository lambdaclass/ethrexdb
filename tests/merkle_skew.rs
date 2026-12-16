#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, FaultInjectingMemoryStore,
    FlatBlockUpdate, NibblePath, SlotHash, U256, codec::rlp_encode_u256, keccak256,
    sim::oracle_state_root, verify_mpt_proof,
};

type Writes = Vec<(SlotHash, Option<U256>)>;

fn slot(byte: u8, third: u8, i: u64) -> SlotHash {
    let mut h = keccak256(&i.to_be_bytes());
    h.0[0] = byte;
    h.0[1] = (third << 4) | (h.0[1] & 15);
    SlotHash(h)
}

fn state() -> AccountState {
    AccountState {
        nonce: 1,
        ..Default::default()
    }
}

fn block(parent: BlockId, owner: AccountHash, writes: Writes) -> FlatBlockUpdate {
    FlatBlockUpdate {
        parent,
        block_number: parent.number + 1,
        block_hash: keccak256(&parent.number.to_le_bytes()),
        accounts: vec![(owner, Some(state()))],
        storage: vec![(owner, writes)],
        wiped_storages: vec![],
    }
}

struct Fixture {
    db: Database,
    owner: AccountHash,
    base: BTreeMap<SlotHash, U256>,
}

impl Fixture {
    fn new() -> Self {
        let db = Database::create_v6(
            Arc::new(FaultInjectingMemoryStore::new()),
            Config::default()
                .cache_bytes(16 << 20)
                .row_cache_bytes(1 << 20)
                .auto_checkpoint(false)
                .async_checkpoint(false),
            BlockId::default(),
        )
        .unwrap();
        let owner = AccountHash(keccak256(b"owner"));
        // Multiple upper branches, each with interior D=2 anchors. D=3
        // contains both single leaves and co-located splits.
        let mut base = BTreeMap::new();
        for b in [0x20, 0x21, 0x22, 0x23, 0x86, 0x87, 0x88] {
            for n in 0..8 {
                for i in 0..if n == 0 { 1 } else { 32 } {
                    base.insert(slot(b, n, i), U256::from_u64(i + 1));
                }
            }
        }
        let init = base.iter().map(|(&s, &v)| (s, Some(v))).collect();
        db.commit_flat_v2(block(db.head_block(), owner, init))
            .unwrap();
        db.checkpoint_through(db.head_block().hash).unwrap();
        Self { db, owner, base }
    }

    fn check(&self, writes: &[(SlotHash, Option<U256>)], wiped: bool) {
        let mut slots = if wiped {
            BTreeMap::new()
        } else {
            self.base.clone()
        };
        for &(k, v) in writes {
            if let Some(value) = v {
                slots.insert(k, value);
            } else {
                slots.remove(&k);
            }
        }
        let root = oracle_state_root(
            &BTreeMap::from([(self.owner, state())]),
            &BTreeMap::from([(self.owner, slots.clone())]),
        );
        assert_eq!(self.db.state_root(), root);
        let view = self.db.begin_read(At::Head).unwrap();
        let probes = [
            slot(0x20, 1, 5),
            slot(0x21, 0, 0),
            slot(0x22, 1, 0),
            slot(0x23, 0, 0),
            slot(0x86, 3, 8),
            slot(0x21, 12, 1),
        ];
        let proof = view.get_proof_v6(self.owner, &probes).unwrap();
        let account = proof.state.unwrap();
        assert_eq!(
            verify_mpt_proof(
                root,
                &NibblePath::from_account(self.owner),
                &proof.account_proof
            )
            .unwrap(),
            Some(account.encode_rlp())
        );
        assert_eq!(proof.storage_proofs.len(), probes.len());
        for p in proof.storage_proofs {
            let expected = slots.get(&p.slot).copied();
            assert_eq!(view.storage(self.owner, p.slot).unwrap(), expected);
            let encoded = expected.map(|v| {
                let mut out = vec![];
                rlp_encode_u256(&v, &mut out);
                out
            });
            assert_eq!(
                verify_mpt_proof(
                    account.storage_root,
                    &NibblePath::from_h256(&p.slot.0),
                    &p.proof
                )
                .unwrap(),
                encoded
            );
        }
    }
}

#[test]
fn late_write_reuses_only_exact_children_including_deletes_and_anchor_transitions() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    // Collapse 0x20 to one leaf, overwrite 0x21, and add a new D=3 split under 0x22.
    let mut writes: Writes = f
        .base
        .keys()
        .filter(|k| k.as_bytes()[0] == 0x20 && **k != slot(0x20, 0, 0))
        .map(|&k| (k, None))
        .collect();
    writes.push((slot(0x21, 0, 0), Some(U256::MAX)));
    for i in 0..32 {
        writes.push((slot(0x22, 12, i), Some(U256::from_u64(i + 1))));
    }
    let mut predicted = writes.clone();
    // Same key with a different value, plus a speculative-only deletion that must disappear.
    predicted.push((slot(0x21, 0, 0), Some(U256::from_u64(12))));
    predicted.push((slot(0x23, 0, 0), None));
    let update = block(parent, f.owner, writes.clone());
    let mut session =
        f.db.begin_v2_block_session(parent, 2, update.block_hash)
            .unwrap();
    session.submit_contract_update_owned(f.owner, Some(state()), predicted, false);
    std::thread::sleep(Duration::from_millis(60));
    let receipt = session.finish(update).unwrap();
    assert_eq!(receipt.session_telemetry.stor_d2_hits, 2);
    assert_eq!(receipt.session_telemetry.stor_nibble_hits, 0);
    f.check(&writes, false);
    f.db.checkpoint_through(receipt.visible.block.hash).unwrap();
    f.check(&writes, false);
    assert_eq!(f.db.verify_inline_merkle_v2().unwrap(), receipt.state_root);
    f.db.audit_allocator().unwrap();
}

#[test]
fn split_heavy_branches_recombine_and_rollback_without_touching_old_readers() {
    let f = Fixture::new();
    let before = f.db.begin_read(At::Head).unwrap();
    let parent = before.block();
    for groups in [&[0x20][..], &[0x20, 0x21, 0x22, 0x86, 0x87, 0x88]] {
        let mut writes = vec![];
        for &b in groups {
            for i in 0..64 {
                writes.push((
                    slot(b, (i % 8) as u8, i / 8),
                    if i % 3 == 0 { None } else { Some(U256::MAX) },
                ));
            }
        }
        let update = block(parent, f.owner, writes.clone());
        let receipt = f.db.commit_flat_v2(update).unwrap();
        assert_eq!(receipt.session_telemetry.stor_d3_splits, groups.len());
        f.check(&writes, false);
        assert_eq!(
            before.storage(f.owner, slot(0x20, 1, 5)).unwrap(),
            Some(U256::from_u64(6))
        );
        assert_eq!(f.db.rollback(1).unwrap(), parent);
        f.check(&[], false);
    }
}

#[test]
fn deep_branch_collapse_keeps_each_owners_anchors_separate() {
    let f = Fixture::new();
    let second = AccountHash(keccak256(b"another owner"));
    let init = f.base.iter().map(|(&s, &v)| (s, Some(v))).collect();
    f.db.commit_flat_v2(block(f.db.head_block(), second, init))
        .unwrap();
    f.db.checkpoint_through(f.db.head_block().hash).unwrap();

    let mut update = block(f.db.head_block(), f.owner, vec![]);
    update.accounts.push((second, Some(state())));
    update.storage.push((second, vec![]));
    let mut expected = BTreeMap::new();
    for ((owner, writes), byte) in update.storage.iter_mut().zip([0x20, 0x86]) {
        let mut slots = f.base.clone();
        let survivor = slot(byte, 0, 0);
        for &key in f.base.keys() {
            if key.as_bytes()[0] == byte && key != survivor {
                writes.push((key, None));
                slots.remove(&key);
            }
        }
        expected.insert(*owner, slots);
    }
    let root = oracle_state_root(
        &BTreeMap::from([(f.owner, state()), (second, state())]),
        &expected,
    );
    let receipt = f.db.commit_flat_v2(update).unwrap();
    assert_eq!(receipt.session_telemetry.stor_d3_splits, 2);
    assert_eq!(receipt.state_root, root);
    f.db.checkpoint_through(receipt.visible.block.hash).unwrap();
    assert_eq!(f.db.verify_inline_merkle_v2().unwrap(), root);
    f.db.audit_allocator().unwrap();
}

#[test]
fn no_deep_fanout_for_one_child_or_a_wiped_owner() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    let writes: Writes = (0..64)
        .map(|i| (slot(0x20, 1, i), Some(U256::MAX)))
        .collect();
    let receipt =
        f.db.commit_flat_v2(block(parent, f.owner, writes.clone()))
            .unwrap();
    assert_eq!(receipt.session_telemetry.stor_d3_splits, 0);
    f.check(&writes, false);
    f.db.rollback(1).unwrap();
    let writes: Writes = (0..64)
        .map(|i| (slot(0x20 + (i % 4) as u8, 1, i), Some(U256::MAX)))
        .collect();
    let mut update = block(parent, f.owner, writes.clone());
    let mut session =
        f.db.begin_v2_block_session(parent, 2, update.block_hash)
            .unwrap();
    session.submit_contract_update_owned(f.owner, Some(state()), writes.clone(), false);
    std::thread::sleep(Duration::from_millis(30));
    update.wiped_storages.push(f.owner);
    let receipt = session.finish(update).unwrap();
    assert_eq!(receipt.session_telemetry.stor_d2_hits, 0);
    assert_eq!(receipt.session_telemetry.stor_d3_splits, 0);
    f.check(&writes, true);
}

#[test]
fn prepared_finish_is_private_abortable_and_validates_late_edits() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    let key = slot(0x20, 1, 5);
    let writes = vec![(key, Some(U256::MAX)), (slot(0x21, 0, 0), None)];
    let prepare = || {
        let update = block(parent, f.owner, writes.clone());
        let mut session =
            f.db.begin_v2_block_session(parent, 2, update.block_hash)
                .unwrap();
        session.submit_contract_update(f.owner, Some(state()), &[(key, None)], false);
        session.prepare_finish(update).unwrap()
    };
    let aborted = prepare();
    assert_eq!(f.db.head_block(), parent);
    drop(aborted);
    f.check(&[], false);
    let sealed = prepare();
    // Simulate post-execution validation outlasting the shared worker deadline.
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(f.db.head_block(), parent);
    sealed.finish().unwrap();
    f.check(&writes, false);
}

#[test]
fn prepared_finish_rejects_changed_head_and_invalid_block() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    let make = || block(parent, f.owner, vec![(slot(0x21, 0, 0), None)]);
    let session = || {
        f.db.begin_v2_block_session(parent, 2, make().block_hash)
            .unwrap()
    };
    let mut wrong = make();
    wrong.block_hash = keccak256(b"wrong");
    assert!(session().prepare_finish(wrong).is_err());
    let prepared = session().prepare_finish(make()).unwrap();
    let writes = vec![(slot(0x20, 1, 5), Some(U256::MAX))];
    let mut sibling = block(parent, f.owner, writes.clone());
    sibling.block_hash = keccak256(b"sibling");
    f.db.commit_flat_v2(sibling).unwrap();
    assert!(prepared.finish().is_err());
    f.check(&writes, false);
}

#[test]
fn prepared_storage_rechecks_parent_after_checkpoint_and_wipe() {
    let f = Fixture::new();
    let a = slot(0x20, 1, 5);
    let b = slot(0x21, 0, 0);
    let first = block(f.db.head_block(), f.owner, vec![(a, None)]);
    let parent = f.db.commit_flat_v2(first).unwrap().visible.block;
    let mut update = block(parent, f.owner, vec![(a, None), (b, Some(U256::MAX))]);
    update
        .storage
        .push((f.owner, vec![(a, Some(U256::MAX)), (b, Some(U256::ZERO))]));
    let sealed =
        f.db.begin_v2_block_session(parent, 3, update.block_hash)
            .unwrap()
            .prepare_finish(update)
            .unwrap();
    f.db.checkpoint_through(parent.hash).unwrap();
    let third = sealed.finish().unwrap().visible.block;
    f.check(&[(a, Some(U256::MAX)), (b, None)], false);

    let writes = vec![(b, Some(U256::from_u64(999)))];
    let mut update = block(third, f.owner, writes.clone());
    update.wiped_storages.push(f.owner);
    f.db.begin_v2_block_session(third, 4, update.block_hash)
        .unwrap()
        .prepare_finish(update)
        .unwrap()
        .finish()
        .unwrap();
    f.check(&writes, true);
}
