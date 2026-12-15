#![forbid(unsafe_code)]

//! Differential plans for a fixed parent. Reference trie construction and RLP
//! encoding come from the standalone Yellow Paper implementation.
use ethrexdb::{
    AccountHash, AccountState, At, BlockId, Config, Database, FaultInjectingMemoryStore,
    FlatBlockUpdate, H256, NibblePath, ReadSnapshot, SlotHash, U256, keccak256, verify_mpt_proof,
};
use ethrexdb_soundness::yellow_paper::{
    compute_yellow_paper_state_root, encode_account_rlp, encode_storage_slot_rlp,
};
use std::{collections::BTreeMap, sync::Arc};

type Storage = BTreeMap<(AccountHash, SlotHash), U256>;
type Writes = Vec<(SlotHash, Option<U256>)>;
const PREFIXES: [u8; 5] = [0x20, 0x21, 0x22, 0x23, 0x86];

fn slot(byte: u8, i: u64) -> SlotHash {
    let mut h = keccak256(&i.to_be_bytes());
    h.0[0] = byte;
    h.0[1] = ((i % 8) as u8) << 4 | (h.0[1] & 15);
    SlotHash(h)
}

fn account() -> AccountState {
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
        accounts: vec![(owner, Some(account()))],
        storage: vec![(owner, writes)],
        wiped_storages: vec![],
    }
}

fn config() -> Config {
    Config::default()
        .cache_bytes(16 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

struct Fixture {
    owner: AccountHash,
    store: Arc<FaultInjectingMemoryStore>,
    db: Database,
    base: Storage,
}

impl Fixture {
    fn new() -> Self {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let db = Database::create_v6(store.clone(), config(), BlockId::default()).unwrap();
        let owner = AccountHash(keccak256(b"owner"));
        let mut base = Storage::new();
        // Two distinct D=1 parents with interior D=2 anchors.
        for byte in [0x20, 0x21, 0x22, 0x23, 0x86, 0x87] {
            for i in 0..256 {
                base.insert((owner, slot(byte, i)), U256::from_u64(i + 1));
            }
        }
        let init = base.iter().map(|(&(_, k), &v)| (k, Some(v))).collect();
        db.commit_flat_v2(block(db.head_block(), owner, init))
            .unwrap();
        db.checkpoint_through(db.head_block().hash).unwrap();
        Self {
            owner,
            store,
            db,
            base,
        }
    }

    fn expected(&self, writes: &Writes, wipe: bool) -> Expected {
        let mut slots = if wipe {
            Storage::new()
        } else {
            self.base.clone()
        };
        for &(key, value) in writes {
            if let Some(v) = value {
                slots.insert((self.owner, key), v);
            } else {
                slots.remove(&(self.owner, key));
            }
        }
        let (root, storage) =
            compute_yellow_paper_state_root(&BTreeMap::from([(self.owner, account())]), &slots);
        Expected {
            root,
            owner: self.owner,
            storage_root: storage[&self.owner],
            slots,
        }
    }

    fn speculative(
        &self,
        predicted: &Writes,
        update: FlatBlockUpdate,
    ) -> ethrexdb::V2CommitReceipt {
        let mut session = self
            .db
            .begin_v2_block_session(update.parent, update.block_number, update.block_hash)
            .unwrap();
        session.submit_contract_update(self.owner, Some(account()), predicted, false);
        session.soundness_wait_for_storage(self.owner);
        session.finish(update).unwrap()
    }
}

struct Expected {
    root: H256,
    owner: AccountHash,
    storage_root: H256,
    slots: Storage,
}

impl Expected {
    fn check(&self, snap: &ReadSnapshot) {
        assert_eq!(snap.block().state_root, self.root);
        let probes = [
            slot(0x20, 0),
            slot(0x20, 1),
            slot(0x21, 1),
            slot(0x22, 2),
            slot(0x23, 1),
            slot(0x86, 1),
            slot(0x87, 0),
            slot(0x20, 333),
        ];
        let proof = snap.get_proof_v6(self.owner, &probes).unwrap();
        let expected = AccountState {
            storage_root: self.storage_root,
            ..account()
        };
        assert_eq!(proof.state, Some(expected));
        assert_eq!(
            verify_mpt_proof(
                self.root,
                &NibblePath::from_account(self.owner),
                &proof.account_proof
            )
            .unwrap(),
            Some(encode_account_rlp(&expected))
        );
        assert_eq!(proof.storage_proofs.len(), probes.len());
        for (p, key) in proof.storage_proofs.iter().zip(probes) {
            assert_eq!(p.slot, key);
            let v = self.slots.get(&(self.owner, key)).copied();
            assert_eq!(snap.storage(self.owner, key).unwrap(), v);
            assert_eq!(
                verify_mpt_proof(self.storage_root, &NibblePath::from_h256(&key.0), &p.proof)
                    .unwrap(),
                v.map(encode_storage_slot_rlp)
            );
        }
    }
}

fn prediction(count: u64) -> Writes {
    let values = [
        None,
        Some(U256::from_u64(127)),
        Some(U256::from_u64(128)),
        Some(U256::MAX),
        Some(U256::from_u64(256)),
        Some(U256::from_u64(1)),
    ];
    PREFIXES
        .iter()
        .flat_map(|&byte| {
            (0..count).map(move |i| (slot(byte, i), values[i as usize % values.len()]))
        })
        .collect()
}

#[test]
fn all_late_write_masks_match_whole_split_speculative_and_reference_roots() {
    let f = Fixture::new();
    let old = f.db.begin_read(At::Head).unwrap();
    let parent = old.block();
    let original = f.expected(&vec![], false);
    for count in [31, 32, 33, 64] {
        let predicted = prediction(count);
        for mask in 0u32..32 {
            let mut writes = predicted.clone();
            for b in 0..5 {
                if mask & (1 << b) != 0 {
                    writes[b * count as usize + 1].1 = Some(U256::from_u64(1024 + b as u64));
                }
            }
            let expected = f.expected(&writes, false);
            for plan in ["whole", "d2", "split", "speculative"] {
                let update = block(parent, f.owner, writes.clone());
                let receipt = match plan {
                    "whole" => f.db.soundness_commit_whole(update),
                    "d2" => f.db.soundness_commit_d2(update),
                    "split" => f.db.commit_flat_v2(update),
                    "speculative" => Ok(f.speculative(&predicted, update)),
                    _ => unreachable!(),
                }
                .unwrap();
                let changed = mask.count_ones() as usize;
                let d2_hits = if plan == "speculative" && mask & 15 != 0 {
                    4 - (mask & 15).count_ones() as usize
                } else {
                    0
                };
                let splits = match plan {
                    _ if count < 32 => 0,
                    "split" => 5,
                    "speculative" => changed,
                    _ => 0,
                };
                let t = receipt.session_telemetry;
                assert_eq!(
                    (t.stor_d2_hits, t.stor_d3_splits, t.stor_ready),
                    (
                        d2_hits,
                        splits,
                        usize::from(plan == "speculative" && mask == 0)
                    ),
                    "count={count} mask={mask} plan={plan}"
                );
                assert_eq!(
                    receipt.state_root, expected.root,
                    "count={count} mask={mask} plan={plan}"
                );
                expected.check(&f.db.begin_read(At::Head).unwrap());
                assert_eq!(f.db.rollback(1).unwrap(), parent);
            }
            original.check(&old);
            original.check(&f.db.begin_read(At::Head).unwrap());
        }
    }
}

#[test]
fn matched_deletions_survive_checkpoint_and_speculative_only_changes_disappear() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    let mut writes: Writes = (1..256).map(|i| (slot(0x20, i), None)).collect();
    writes.push((slot(0x21, 1), Some(U256::MAX)));
    let mut predicted = writes.clone();
    predicted.push((slot(0x21, 1), Some(U256::from_u64(17))));
    predicted.push((slot(0x22, 2), None));
    writes.push((slot(0x23, 1), None));
    for wipe in [true, false] {
        let expected = f.expected(&writes, wipe);
        let mut update = block(parent, f.owner, writes.clone());
        if wipe {
            update.wiped_storages.push(f.owner);
        }
        let receipt = f.speculative(&predicted, update);
        assert_eq!(receipt.session_telemetry.stor_d2_hits, usize::from(!wipe));
        expected.check(&f.db.begin_read(At::Head).unwrap());
        if wipe {
            f.db.rollback(1).unwrap();
        } else {
            f.db.checkpoint_through(receipt.visible.block.hash).unwrap();
            let db = Database::open(Arc::new(f.store.crash_drop_all_unsynced()), config()).unwrap();
            expected.check(&db.begin_read(At::Head).unwrap());
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected.root);
            db.audit_allocator().unwrap();
        }
    }
}

#[test]
fn last_storage_producer_joins_shared_buckets_and_defers_mixed_buckets() {
    let f = Fixture::new();
    let parent = f.db.head_block();
    let old = f.db.begin_read(At::Head).unwrap();
    let owner = |bucket: u8, suffix: u8| {
        let mut key = f.owner;
        key.0.0[0] ^= bucket;
        key.0.0[31] ^= suffix;
        key
    };
    let a = owner(1, 1);
    let b = owner(1, 2);
    let c = owner(2, 3);
    let mixed = owner(3, 4);
    let sibling = owner(3, 5);
    let split_peer = owner(0, 6);
    let key = slot(0x21, 1);
    let mut update = block(parent, f.owner, prediction(32));
    let mut accounts = BTreeMap::from([(f.owner, account())]);
    let mut slots = f.base.clone();
    for (i, addr) in [a, b, c, mixed, split_peer].into_iter().enumerate() {
        let value = U256::from_u64(40 + i as u64);
        update.accounts.push((addr, Some(account())));
        accounts.insert(addr, account());
        update.storage.push((addr, vec![(key, Some(value))]));
    }
    update.accounts.push((sibling, Some(account())));
    accounts.insert(sibling, account());
    for (addr, changes) in &update.storage {
        for &(k, v) in changes {
            if let Some(word) = v {
                slots.insert((*addr, k), word);
            } else {
                slots.remove(&(*addr, k));
            }
        }
    }
    let (root, roots) = compute_yellow_paper_state_root(&accounts, &slots);
    // A + B share a bucket, C is alone. A split owner and a plain account edit
    // each force their entire bucket back onto the existing reduction path.
    for (enabled, speculate) in [(false, false), (true, false), (true, true)] {
        f.db.set_dependency_merkle_enabled(enabled);
        let before = f.db.dependency_merkle_buckets();
        let receipt = if speculate {
            let mut session =
                f.db.begin_v2_block_session(parent, 2, update.block_hash)
                    .unwrap();
            session.submit_contract_update(a, Some(account()), &[(key, Some(U256::MAX))], false);
            session.soundness_wait_for_storage(a);
            session.finish(update.clone()).unwrap()
        } else {
            f.db.commit_flat_v2(update.clone()).unwrap()
        };
        assert_eq!(receipt.state_root, root);
        assert_eq!(receipt.dirty_state_buckets, 4);
        assert_eq!(receipt.session_telemetry.b_total, 4);
        assert!(receipt.session_telemetry.stor_d3_splits > 0);
        assert_eq!(
            f.db.dependency_merkle_buckets() - before,
            if enabled { 2 } else { 0 }
        );
        let snap = f.db.begin_read(At::Head).unwrap();
        for (&addr, state) in &accounts {
            let proof = snap.get_proof_v6(addr, &[key]).unwrap();
            let expected = AccountState {
                storage_root: roots[&addr],
                ..*state
            };
            assert_eq!(proof.state, Some(expected));
            assert_eq!(
                verify_mpt_proof(root, &NibblePath::from_account(addr), &proof.account_proof)
                    .unwrap(),
                Some(encode_account_rlp(&expected))
            );
            assert_eq!(
                verify_mpt_proof(
                    roots[&addr],
                    &NibblePath::from_h256(&key.0),
                    &proof.storage_proofs[0].proof
                )
                .unwrap(),
                slots
                    .get(&(addr, key))
                    .copied()
                    .map(encode_storage_slot_rlp)
            );
        }
        assert_eq!(old.storage(a, key).unwrap(), None);
        if !speculate {
            assert_eq!(f.db.rollback(1).unwrap(), parent);
        }
    }

    // Exercise an uncheckpointed parent override, a wipe and a deletion in a
    // shared bucket. A tombstone next to a whole task must still be included.
    let next = f.db.head_block();
    let mut second = block(next, a, vec![(slot(0x22, 3), Some(U256::MAX))]);
    second.wiped_storages.push(a);
    second.storage.push((b, vec![(key, None)]));
    second.storage.push((mixed, vec![(key, Some(U256::MAX))]));
    second.accounts.push((sibling, None));
    slots.remove(&(a, key));
    slots.remove(&(b, key));
    slots.insert((a, slot(0x22, 3)), U256::MAX);
    slots.insert((mixed, key), U256::MAX);
    accounts.remove(&sibling);
    let (expected, _) = compute_yellow_paper_state_root(&accounts, &slots);
    let before = f.db.dependency_merkle_buckets();
    let receipt = f.db.commit_flat_v2(second).unwrap();
    assert_eq!(receipt.state_root, expected);
    assert_eq!(f.db.dependency_merkle_buckets() - before, 1);
    f.db.checkpoint_through(receipt.visible.block.hash).unwrap();
    let db = Database::open(Arc::new(f.store.crash_drop_all_unsynced()), config()).unwrap();
    assert_eq!(db.verify_inline_merkle_v2().unwrap(), expected);
    db.audit_allocator().unwrap();
}
