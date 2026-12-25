//! Shared test databases, and a plain in-memory state hashed from scratch as their oracle.
use super::*;
use crate::merkle_v2::compute_root_from_sorted_accounts;
use crate::{FaultInjectingMemoryStore, keccak256};
use proptest::prelude::*;
use std::collections::BTreeMap;

pub(super) const ACCOUNTS: u8 = 60;
pub(super) const SLOTS: u8 = 96;
pub(super) const UNIFORM: u8 = 128;
pub(super) const SECOND: std::ops::Range<u8> = 128..168;

/// A third of the hashes share six nibbles, a third share four and a sixth share exactly three or
/// more, so tries split below `D = 4` and `D = 3` buckets hold several `D = 4` ones.
pub(super) fn clustered(tag: u8, i: u8, lead: [u8; 3]) -> H256 {
    let mut hash = keccak256(&[tag, i]).0;
    match i % 6 {
        0 | 3 => hash[..3].copy_from_slice(&lead),
        1 | 4 => hash[..2].copy_from_slice(&lead[..2]),
        2 => (hash[0], hash[1]) = (lead[0], (lead[1] & 0xf0) | (hash[1] & 0x0f)),
        _ => {}
    }
    H256(hash)
}

/// Accounts in `SECOND` fill another `D = 3` bucket, so two split buckets can change together.
pub(super) fn acct(i: u8) -> AccountHash {
    if SECOND.contains(&i) {
        let mut hash = keccak256(&[b'a', i]).0;
        (hash[0], hash[1]) = (0x5a, 0x70 | (hash[1] & 0x0f));
        return AccountHash(H256(hash));
    }
    AccountHash(clustered(b'a', i, [0xab, 0xcd, 0xef]))
}

/// Slots from `UNIFORM` on share no prefix, so a contract holding only those splits just once.
pub(super) fn slot(i: u8) -> SlotHash {
    if i >= UNIFORM {
        return SlotHash(keccak256(&[b'u', i]));
    }
    SlotHash(clustered(b's', i, [0x12, 0x34, 0x56]))
}

#[derive(Clone, Debug)]
pub(super) enum Op {
    Touch(u8),
    /// Zero deletes the slot.
    Write(u8, Vec<(u8, u8)>),
    Delete(u8),
    Wipe(u8, Vec<(u8, u8)>),
}

#[derive(Clone, Default)]
struct Change {
    deleted: bool,
    wiped: bool,
    slots: BTreeMap<u8, u8>,
}

#[derive(Clone, Default)]
pub(super) struct Model(pub(super) BTreeMap<u8, (u64, BTreeMap<u8, u8>)>);

impl Model {
    /// Apply `ops` and return the equivalent flat delta on top of `parent`.
    pub(super) fn step(&mut self, parent: BlockId, fork: u64, ops: &[Op]) -> FlatBlockUpdate {
        let mut changes = BTreeMap::<u8, Change>::new();
        for op in ops {
            let &(Op::Touch(a) | Op::Write(a, _) | Op::Delete(a) | Op::Wipe(a, _)) = op;
            let change = changes.entry(a).or_default();
            match op {
                Op::Delete(_) => {
                    *change = Change {
                        deleted: true,
                        ..Default::default()
                    };
                    continue;
                }
                Op::Wipe(..) => {
                    *change = Change {
                        wiped: true,
                        ..Default::default()
                    }
                }
                Op::Touch(_) | Op::Write(..) => {}
            }
            // Writing to an account deleted by an earlier operation recreates it.
            change.wiped |= std::mem::take(&mut change.deleted);
            if let Op::Write(_, writes) | Op::Wipe(_, writes) = op {
                change.slots.extend(writes.iter().copied());
            }
        }
        let number = parent.number + 1;
        let mut update = FlatBlockUpdate {
            parent,
            block_number: number,
            block_hash: keccak256(&[number.to_be_bytes(), fork.to_be_bytes()].concat()),
            accounts: vec![],
            storage: vec![],
            wiped_storages: vec![],
        };
        for (i, change) in changes {
            if change.deleted {
                self.0.remove(&i);
                update.accounts.push((acct(i), None));
                continue;
            }
            let nonce = number * 1_000 + fork * 100 + u64::from(i);
            let state = self.0.entry(i).or_default();
            state.0 = nonce;
            if change.wiped {
                state.1.clear();
                update.wiped_storages.push(acct(i));
            }
            update.accounts.push((
                acct(i),
                Some(AccountState {
                    nonce,
                    ..Default::default()
                }),
            ));
            let mut writes = Vec::new();
            for (s, value) in change.slots {
                writes.push((slot(s), (value != 0).then(|| U256::from_u64(value.into()))));
                if value == 0 {
                    state.1.remove(&s);
                } else {
                    state.1.insert(s, value);
                }
            }
            if !writes.is_empty() {
                update.storage.push((acct(i), writes));
            }
        }
        update
    }

    pub(super) fn account(&self, i: u8) -> Option<AccountState> {
        let (nonce, slots) = self.0.get(&i)?;
        let mut rows: Vec<_> = slots
            .iter()
            .map(|(&s, &v)| (NibblePath::from_h256(&slot(s).0), U256::from_u64(v.into())))
            .collect();
        rows.sort_unstable();
        let storage_root = compute_root_from_sorted_slots(&rows);
        Some(AccountState {
            nonce: *nonce,
            storage_root,
            ..Default::default()
        })
    }

    pub(super) fn root(&self) -> H256 {
        let mut rows: Vec<_> = self
            .0
            .keys()
            .map(|&i| (NibblePath::from_account(acct(i)), self.account(i).unwrap()))
            .collect();
        rows.sort_unstable_by_key(|r| r.0);
        compute_root_from_sorted_accounts(&rows)
    }
}

pub(super) fn config() -> Config {
    Config::default()
        .cache_bytes(8 << 20)
        .row_cache_bytes(1 << 20)
        .hot_subtree_cache_bytes_strict(1 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

pub(super) type Create = fn(Arc<dyn PageStore>, Config, BlockId) -> Result<Database>;

pub(super) fn database(create: Create, config: Config) -> Database {
    let genesis = BlockId {
        state_root: EMPTY_TRIE_HASH,
        ..Default::default()
    };
    create(Arc::new(FaultInjectingMemoryStore::new()), config, genesis).unwrap()
}

pub(super) fn commit(db: &Database, model: &mut Model, fork: u64, ops: &[Op]) -> BlockId {
    let update = model.step(db.head_block(), fork, ops);
    let block = db.commit_flat_v2(update).unwrap().visible.block;
    assert_eq!(block.state_root, model.root());
    block
}

/// Deterministic filler that never wipes, so the scripted wipes stay where they are.
pub(super) fn filler(block: u8) -> Vec<Op> {
    let mut ops = vec![
        Op::Touch(block.wrapping_mul(7) % ACCOUNTS),
        Op::Touch(SECOND.start + block % 40),
    ];
    for a in [0, 1, 2, 5] {
        let write = |k: u8| {
            (
                block.wrapping_mul(11).wrapping_add(k * 5 + a) % SLOTS,
                block ^ k,
            )
        };
        ops.push(Op::Write(a, (0..4).map(write).collect()));
    }
    ops
}

pub(super) const INDEXED: usize = 22;
pub(super) const TAIL: usize = 5;

/// 22 indexed overlays and 5 newer ones over a checkpoint, with wipes in both parts:
///
/// - 0: never wiped.
/// - 1: two wipes in the indexed part, the first with recreated slots.
/// - 2: a wipe in the indexed part and one with recreated slots in the tail.
/// - 3: deleted and recreated in the indexed part.
/// - 4: deleted in the tail.
/// - 5: a wipe with recreated slots in the indexed part.
/// - 6: a co-located split root. The roots of 0 and 1 are interior splits, and 5 has none.
///
/// Returns every block with the state after it. Block `b` is at `b - 1`.
pub(super) fn layered(config: Config) -> (Database, Vec<(BlockId, Model)>) {
    layered_in(Database::create_v6, config)
}

pub(super) fn layered_in(create: Create, config: Config) -> (Database, Vec<(BlockId, Model)>) {
    let db = database(create, config);
    let mut model = Model::default();
    let mut blocks = Vec::new();
    for block in 1..=(4 + INDEXED + TAIL) as u8 {
        let mut ops = filler(block);
        let some = |from: u8| (from..from + 6).map(|s| (s, s + 1)).collect::<Vec<_>>();
        match block {
            1 => {
                ops = (0..ACCOUNTS)
                    .step_by(2)
                    .chain(SECOND)
                    .map(Op::Touch)
                    .collect();
                for a in 0..6 {
                    let count = [SLOTS, SLOTS, 40, 30, 30, 12][usize::from(a)];
                    ops.push(Op::Write(a, (0..count).map(|s| (s, 200 - s)).collect()));
                }
                ops.push(Op::Write(
                    6,
                    (0..44).map(|s| (UNIFORM + s, s + 1)).collect(),
                ));
            }
            10 => ops.push(Op::Wipe(1, some(30))),
            12 => ops.push(Op::Wipe(2, vec![])),
            14 => ops.push(Op::Delete(3)),
            15 => ops.push(Op::Wipe(1, vec![])),
            17 => ops.push(Op::Write(3, some(10))),
            18 => ops.push(Op::Wipe(5, some(60))),
            29 => ops.push(Op::Wipe(2, some(20))),
            30 => ops.push(Op::Delete(4)),
            _ => {}
        }
        blocks.push((commit(&db, &mut model, 0, &ops), model.clone()));
        if usize::from(block) == 4 + INDEXED {
            // The checkpoint installs a tip index over every overlay that it leaves behind.
            db.checkpoint_through(blocks[3].0.hash).unwrap();
        }
    }
    let snap = db.begin_read(At::Head).unwrap();
    let (index, base_len, _) = snap.tip_index_parts().expect("indexed tip");
    assert_eq!((base_len, snap.overlay_end), (INDEXED, INDEXED + TAIL));
    let wipe = |i| index.wiped_overlay_idx(acct(i));
    // Block `b` is overlay `b - 5`.
    assert_eq!(
        [0, 1, 2, 3, 4, 5].map(wipe),
        [None, Some(10), Some(7), Some(9), None, Some(13)]
    );
    let tail = &snap.overlays()[base_len..];
    assert!(tail[2].wiped_owners.contains_key(&acct(2)));
    assert!(
        tail[2]
            .storage_in_prefix(acct(2), &NibblePath::empty())
            .len()
            >= 6
    );
    assert_eq!(tail[3].accounts[&acct(4)], None);
    (db, blocks)
}

/// Private writes that contradict the canonical state in every way: a new account and slot, an
/// overwrite, a deleted slot, a wipe, a deletion, and recreation after both.
pub(super) fn private_blocks() -> Vec<Vec<Op>> {
    vec![
        vec![
            Op::Write(7, vec![(3, 33)]),
            Op::Write(0, vec![(95, 0), (94, 7), (93, 0)]),
        ],
        vec![Op::Wipe(0, vec![])],
        vec![Op::Write(0, vec![(1, 11), (30, 12)]), Op::Delete(1)],
        vec![],
        vec![
            Op::Wipe(2, vec![(20, 9), (21, 8)]),
            Op::Write(1, vec![(4, 44)]),
        ],
        vec![Op::Delete(7), Op::Write(5, vec![(60, 0), (61, 61)])],
        vec![
            Op::Write(7, vec![(4, 4)]),
            Op::Write(4, vec![(0, 1), (90, 2)]),
        ],
        filler(200),
    ]
}

/// Blocks that move contracts between storage layouts and collapse or grow state buckets:
/// interior, co-located and unsplit roots, single leaves, empty tries, wipes and recreation.
pub(super) fn layout_blocks() -> Vec<Vec<Op>> {
    let write = |a: u8, slots: std::ops::Range<u8>, value: u8| {
        Op::Write(a, slots.map(|s| (s, value)).collect())
    };
    let uniform = |n: u8| UNIFORM..UNIFORM + n;
    // Accounts 0, 3, 6, .. share six nibbles.
    let cluster = || (9..ACCOUNTS).step_by(3);
    vec![
        // Each layout once, so split branches of several contracts meet at the same depth.
        vec![
            write(0, 0..12, 9),
            write(3, 0..30, 8),
            write(5, 3..7, 7),
            write(6, uniform(9), 6),
            write(8, 0..60, 5),
        ],
        // Co-located to a single leaf, interior to co-located or smaller, new account.
        vec![
            write(6, UNIFORM + 1..UNIFORM + 44, 0),
            write(8, 0..58, 0),
            Op::Write(
                0,
                (0..SLOTS).filter(|s| s % 6 != 5).map(|s| (s, 0)).collect(),
            ),
            write(7, uniform(30), 4),
        ],
        // Back up from each of those, and an unsplit contract to an interior split.
        vec![
            write(6, uniform(44), 3),
            write(8, 0..90, 3),
            write(0, 0..90, 3),
            write(5, 0..80, 2),
        ],
        vec![
            Op::Wipe(0, (0..70).map(|s| (s, 1)).collect()),
            Op::Delete(5),
            write(6, uniform(48), 0),
            write(8, 10..20, 0),
        ],
        cluster()
            .chain(SECOND.skip(2))
            .map(Op::Delete)
            .chain([write(0, 5..25, 6)])
            .collect(),
        cluster()
            .chain(SECOND)
            .map(Op::Touch)
            .chain([write(6, uniform(25), 2), write(5, 0..3, 1)])
            .collect(),
        (60..124)
            .map(Op::Touch)
            .chain([write(0, 0..3, 9), write(8, 0..3, 9)])
            .collect(),
    ]
}

pub(super) fn op() -> impl Strategy<Value = Op> {
    let slots = || prop_oneof![2 => 0..SLOTS, 1 => UNIFORM..UNIFORM + 48];
    let writes = |max| prop::collection::vec((slots(), 0..4u8), 0..max);
    prop_oneof![
        1 => SECOND.prop_map(Op::Touch),
        1 => SECOND.prop_map(Op::Delete),
        2 => (0..12u8).prop_map(Op::Touch),
        5 => (0..12u8, writes(24)).prop_map(|(a, w)| Op::Write(a, w)),
        1 => (0..12u8).prop_map(Op::Delete),
        1 => (0..12u8, writes(12)).prop_map(|(a, w)| Op::Wipe(a, w)),
    ]
}

pub(super) fn blocks(len: std::ops::RangeInclusive<usize>) -> impl Strategy<Value = Vec<Vec<Op>>> {
    prop::collection::vec(prop::collection::vec(op(), 0..6), len)
}
