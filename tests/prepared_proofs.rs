#![forbid(unsafe_code)]

//! Proof parity across formats, historical snapshots and storage shapes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ethrexdb::codec::{FlatAccountRow, FlatStorageRow, rlp_encode_u256};
use ethrexdb::merkle_v2::{MptChildRef, SmallRlp, SplitChildren16, SubtreeSummary};
use ethrexdb::page::{KvPageView, encode_data_page_for_format, encode_data_v6_page};
use ethrexdb::{
    AccountHash, AccountProofV2, AccountState, AlignedPage, At, BlockId, BranchLimits, CodecError,
    CompactPath, Config, Database, DbError, DbKey, DiffError, EMPTY_TRIE_HASH, EthrexStateStore,
    FaultInjectingMemoryStore, FlatBlockUpdate, H256, KeyTag, NibblePath, PageError, PageRef,
    PageStore, PathUpdate, PreparedProofsV2, ReadSnapshot, SlotHash, StateDiff, U256, WritePage,
    keccak256, verify_mpt_proof,
};

type Writes = Vec<(SlotHash, Option<U256>)>;
type Request = (AccountHash, Vec<SlotHash>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    V2,
    V3,
    V4,
    V5,
    V6,
}

const FORMATS: [Format; 5] = [Format::V2, Format::V3, Format::V4, Format::V5, Format::V6];

fn config() -> Config {
    Config::default()
        .cache_bytes(16 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

fn create(format: Format) -> (Database, Arc<FaultInjectingMemoryStore>) {
    create_with(format, config())
}

fn create_with(format: Format, config: Config) -> (Database, Arc<FaultInjectingMemoryStore>) {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let make = match format {
        Format::V2 => Database::create_v2,
        Format::V3 => Database::create_v3,
        Format::V4 => Database::create_v4,
        Format::V5 => Database::create_v5,
        Format::V6 => Database::create_v6,
    };
    let db = make(store.clone(), config, BlockId::default()).unwrap();
    (db, store)
}

fn hash(seed: &str, i: u64) -> H256 {
    let mut buf = seed.as_bytes().to_vec();
    buf.extend_from_slice(&i.to_be_bytes());
    keccak256(&buf)
}

/// Overwrite the leading nibbles of `h` so keys share a chosen trie prefix.
fn with_nibbles(mut h: H256, nibbles: &[u8]) -> H256 {
    for (i, &n) in nibbles.iter().enumerate() {
        let b = &mut h.0[i / 2];
        *b = if i % 2 == 0 {
            (n << 4) | (*b & 0x0f)
        } else {
            (*b & 0xf0) | n
        };
    }
    h
}

fn acct(seed: &str, i: u64) -> AccountHash {
    AccountHash(hash(seed, i))
}

fn acct_at(nibbles: &[u8], seed: &str, i: u64) -> AccountHash {
    AccountHash(with_nibbles(hash(seed, i), nibbles))
}

fn slot(seed: &str, i: u64) -> SlotHash {
    SlotHash(hash(seed, i))
}

fn slot_at(nibbles: &[u8], seed: &str, i: u64) -> SlotHash {
    SlotHash(with_nibbles(hash(seed, i), nibbles))
}

/// Slots differing only in the last byte: their leaves sit at depth 62..64, so leaf and
/// branch nodes are shorter than 32 bytes and get embedded inline in their parents.
fn inline_cluster(seed: &str) -> Vec<SlotHash> {
    let base = hash(seed, 0);
    [0x01u8, 0x02, 0x11, 0x12, 0x13]
        .iter()
        .map(|&last| {
            let mut h = base;
            h.0[31] = last;
            SlotHash(h)
        })
        .collect()
}

fn value(i: u64) -> U256 {
    if i.is_multiple_of(5) {
        // Full-width values produce 33-byte value RLPs.
        U256::from_be_bytes(hash("wide-value", i).0)
    } else {
        U256::from_u64(i + 1)
    }
}

fn state(nonce: u64) -> AccountState {
    AccountState {
        nonce,
        balance: U256::from_u64(nonce * 7 + 1),
        ..Default::default()
    }
}

struct Contract {
    account: AccountHash,
    /// Every slot ever written, live or not.
    universe: Vec<SlotHash>,
}

struct Builder {
    db: Database,
    store: Arc<FaultInjectingMemoryStore>,
    number: u64,
}

impl Builder {
    fn new(format: Format) -> Self {
        Self::with_config(format, config())
    }

    fn with_config(format: Format, config: Config) -> Self {
        let (db, store) = create_with(format, config);
        Self {
            db,
            store,
            number: 0,
        }
    }

    fn commit(
        &mut self,
        accounts: Vec<(AccountHash, Option<AccountState>)>,
        storage: Vec<(AccountHash, Writes)>,
        wiped: Vec<AccountHash>,
    ) -> BlockId {
        self.number += 1;
        let receipt = self
            .db
            .commit_flat_v2(FlatBlockUpdate {
                parent: self.db.head_block(),
                block_number: self.number,
                block_hash: hash("block", self.number),
                accounts,
                storage,
                wiped_storages: wiped,
            })
            .unwrap();
        let head = self.db.head_block();
        assert_eq!(head.state_root, receipt.state_root);
        head
    }

    fn checkpoint(&self, block: BlockId) {
        self.db.checkpoint_through(block.hash).unwrap();
    }
}

fn writes(slots: &[SlotHash], offset: u64) -> Writes {
    slots
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, Some(value(offset + i as u64))))
        .collect()
}

fn deletes(slots: &[SlotHash]) -> Writes {
    slots.iter().map(|&s| (s, None)).collect()
}

/// A database with split and unsplit state buckets and storages, deletions, wipes and
/// recreations, plus snapshots taken at durable and overlay-only heights.
struct World {
    db: Database,
    store: Arc<FaultInjectingMemoryStore>,
    snapshots: Vec<(&'static str, ReadSnapshot)>,
    requests: Vec<Request>,
}

fn build_world(format: Format) -> World {
    let mut b = Builder::new(format);
    let mut snapshots = Vec::new();

    let eoas: Vec<AccountHash> = (0..300).map(|i| acct("eoa", i)).collect();
    // One depth-three bucket deep enough to split, with a deeper split chain inside it.
    let dense: Vec<AccountHash> = (0..40)
        .map(|i| acct_at(&[0xa, 0xb, 0xc], "dense", i))
        .chain((0..24).map(|i| acct_at(&[0xa, 0xb, 0xc, 0xd, 0xe], "deeper", i)))
        .collect();
    let sparse = vec![
        acct_at(&[5, 5, 5, 1], "sparse", 0),
        acct_at(&[5, 5, 5, 2], "sparse", 1),
    ];

    let contract = |name: &str, universe: Vec<SlotHash>| Contract {
        account: AccountHash(keccak256(format!("contract-{name}").as_bytes())),
        universe,
    };
    let small = contract("small", (0..12).map(|i| slot("small", i)).collect());
    let medium = contract("medium", (0..60).map(|i| slot("medium", i)).collect());
    let large = contract("large", (0..480).map(|i| slot("large", i)).collect());
    let skew = contract(
        "skew",
        (0..120)
            .map(|i| slot_at(&[3, 7], "skew", i))
            .chain((0..60).map(|i| slot_at(&[3, 7, 1, 2], "skew-deep", i)))
            .chain((0..20).map(|i| slot("skew-rand", i)))
            .collect(),
    );
    let tiny_inline = contract("tiny-inline", inline_cluster("tiny-inline"));
    let split_inline = contract(
        "split-inline",
        inline_cluster("split-inline")
            .into_iter()
            .chain((0..40).map(|i| slot("split-inline", i)))
            .collect(),
    );
    let wipe = contract("wipe", (0..70).map(|i| slot("wipe", i)).collect());
    let delete = contract("delete", (0..60).map(|i| slot("delete", i)).collect());

    // Block 1: initial state, made durable.
    let mut accounts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    for (i, &a) in eoas.iter().chain(&dense).chain(&sparse).enumerate() {
        accounts.push((a, Some(state(i as u64 + 1))));
    }
    let mut storage = Vec::new();
    for (i, (c, n)) in [
        (&small, 8),
        (&medium, 36),
        (&large, 400),
        (&skew, 200),
        (&tiny_inline, 5),
        (&split_inline, 45),
        (&wipe, 50),
        (&delete, 60),
    ]
    .into_iter()
    .enumerate()
    {
        accounts.push((c.account, Some(state(1000 + i as u64))));
        storage.push((c.account, writes(&c.universe[..n], 0)));
    }
    let b1 = b.commit(accounts, storage, vec![]);
    b.checkpoint(b1);
    snapshots.push(("b1-durable", b.db.begin_read(At::Head).unwrap()));

    // Block 2: account updates and deletions, slot deletions and growth, made durable.
    let mut accounts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    for (i, &a) in eoas[..20].iter().enumerate() {
        accounts.push((a, Some(state(5000 + i as u64))));
    }
    for &a in &eoas[20..25] {
        accounts.push((a, None));
    }
    for (i, &a) in dense[..10].iter().enumerate() {
        accounts.push((a, Some(state(6000 + i as u64))));
    }
    for &a in &dense[40..43] {
        accounts.push((a, None));
    }
    accounts.push((delete.account, Some(state(7000))));
    accounts.push((large.account, Some(state(7001))));
    let mut large_writes = writes(&large.universe[400..450], 400);
    large_writes.extend(deletes(&large.universe[..20]));
    let b2 = b.commit(
        accounts,
        vec![
            (delete.account, deletes(&delete.universe[..30])),
            (large.account, large_writes),
        ],
        vec![],
    );
    b.checkpoint(b2);
    snapshots.push(("b2-durable", b.db.begin_read(At::Head).unwrap()));

    // Block 3 (overlay): wipe and recreate in one block, grow a bucket and a storage.
    let mut accounts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    accounts.push((wipe.account, Some(state(8000))));
    accounts.push((medium.account, Some(state(8001))));
    for i in 0..10 {
        accounts.push((
            acct_at(&[0xa, 0xb, 0xc], "dense-late", i),
            Some(state(8100 + i)),
        ));
    }
    let b3 = b.commit(
        accounts,
        vec![
            (wipe.account, writes(&wipe.universe[50..60], 50)),
            (medium.account, writes(&medium.universe[36..50], 36)),
        ],
        vec![wipe.account],
    );

    // Block 4 (overlay): destroy an account, reshape a skewed storage.
    let mut accounts: Vec<(AccountHash, Option<AccountState>)> = Vec::new();
    accounts.push((small.account, None));
    accounts.push((skew.account, Some(state(9000))));
    for (i, &a) in eoas[100..110].iter().enumerate() {
        accounts.push((a, Some(state(9100 + i as u64))));
    }
    let mut skew_writes = deletes(&skew.universe[120..150]);
    skew_writes.extend(writes(&skew.universe[..10], 9000));
    let b4 = b.commit(accounts, vec![(skew.account, skew_writes)], vec![]);

    // Block 5 (overlay): recreate the destroyed account, wipe a storage to empty.
    let b5 = b.commit(
        vec![
            (small.account, Some(state(10_000))),
            (delete.account, Some(state(10_001))),
        ],
        vec![(small.account, writes(&small.universe[8..11], 10_000))],
        vec![delete.account],
    );
    let _ = b5;

    snapshots.push(("head", b.db.begin_read(At::Head).unwrap()));
    snapshots.push((
        "b3-by-hash",
        b.db.begin_read(At::BlockHash(b3.hash)).unwrap(),
    ));
    snapshots.push((
        "b4-by-root",
        b.db.begin_read(At::StateRoot(b4.state_root)).unwrap(),
    ));
    snapshots.push((
        "b2-by-hash",
        b.db.begin_read(At::BlockHash(b2.hash)).unwrap(),
    ));

    let mut requests: Vec<Request> = Vec::new();
    let absent_slots = [
        slot("absent-slot", 0),
        slot_at(&[3, 7], "absent-slot", 1),
        slot_at(&[3, 7, 1, 2], "absent-slot", 2),
    ];
    for c in [
        &small,
        &medium,
        &large,
        &skew,
        &tiny_inline,
        &split_inline,
        &wipe,
        &delete,
    ] {
        requests.push((c.account, vec![]));
        requests.push((c.account, vec![c.universe[0]]));
        // Out of order, with duplicates and absent slots.
        let mut slots: Vec<SlotHash> = c
            .universe
            .iter()
            .rev()
            .step_by(3)
            .take(56)
            .copied()
            .collect();
        slots.push(c.universe[0]);
        slots.push(slots[1]);
        slots.push(c.universe[c.universe.len() / 2]);
        slots.extend(absent_slots);
        slots.push(slots[0]);
        requests.push((c.account, slots));
    }
    // Sixty-four live and deleted slots of one large storage.
    requests.push((large.account, large.universe[..64].to_vec()));
    for &a in dense.iter().chain(&sparse) {
        requests.push((a, vec![]));
    }
    for i in 0..5 {
        requests.push((acct_at(&[0xa, 0xb, 0xc], "dense-absent", i), vec![]));
        requests.push((
            acct_at(&[0xa, 0xb, 0xc, 0xd, 0xe], "deeper-absent", i),
            vec![],
        ));
        requests.push((
            acct_at(&[0xa, 0xb, 0xc, 0xd, 0xf], "deeper-absent", i),
            vec![],
        ));
        requests.push((acct("absent", i), vec![]));
    }
    requests.push((acct_at(&[5, 5, 5, 3], "sparse-absent", 0), vec![]));
    requests.push((acct_at(&[5, 5, 6], "sparse-absent", 1), vec![]));
    for &a in eoas.iter().step_by(10) {
        requests.push((a, vec![]));
    }
    // Accounts with empty storage, or deleted, still answer storage requests.
    requests.push((eoas[1], vec![slot("eoa-slot", 0), slot("eoa-slot", 1)]));
    requests.push((eoas[21], vec![slot("eoa-slot", 2)]));

    World {
        db: b.db,
        store: b.store,
        snapshots,
        requests,
    }
}

/// The same state after a restart, before any commit warms the in-memory anchor cache.
fn reopened_world(format: Format) -> World {
    let world = build_world(format);
    world
        .db
        .checkpoint_through(world.db.head_block().hash)
        .unwrap();
    let World {
        db,
        store,
        snapshots,
        requests,
    } = world;
    drop(snapshots);
    db.shutdown().unwrap();
    drop(db);
    let db = Database::open(store.clone(), config()).unwrap();
    let snapshots = vec![("reopened", db.begin_read(At::Head).unwrap())];
    World {
        db,
        store,
        snapshots,
        requests,
    }
}

/// Tiny states where upper levels collapse into leaves and extensions.
fn sparse_worlds(format: Format) -> Vec<World> {
    let layouts: Vec<Vec<AccountHash>> = vec![
        vec![],
        vec![acct("only", 0)],
        // Same depth-three bucket.
        vec![
            acct_at(&[1, 2, 3, 4], "pair", 0),
            acct_at(&[1, 2, 3, 5], "pair", 1),
        ],
        // Diverging at the first nibble.
        vec![acct_at(&[1], "split", 0), acct_at(&[9], "split", 1)],
        // Sharing one nibble, diverging at the second.
        vec![acct_at(&[4, 1], "nib", 0), acct_at(&[4, 2], "nib", 1)],
    ];
    layouts
        .into_iter()
        .map(|accounts| {
            let mut b = Builder::new(format);
            let owner = accounts.first().copied();
            let mut storage = Vec::new();
            if let Some(o) = owner {
                storage.push((o, writes(&inline_cluster("sparse-owner"), 0)));
            }
            let head = b.commit(
                accounts.iter().map(|&a| (a, Some(state(1)))).collect(),
                storage,
                vec![],
            );
            b.checkpoint(head);
            let snapshots = vec![("durable", b.db.begin_read(At::Head).unwrap())];
            let mut requests: Vec<Request> = accounts.iter().map(|&a| (a, vec![])).collect();
            if let Some(o) = owner {
                let mut slots = inline_cluster("sparse-owner");
                slots.push(slot("sparse-absent", 0));
                slots.push(slots[2]);
                requests.push((o, slots));
            }
            for nibbles in [
                &[1u8][..],
                &[1, 2, 3],
                &[1, 2, 3, 6],
                &[4, 1],
                &[4, 3],
                &[9],
                &[0],
            ] {
                requests.push((acct_at(nibbles, "probe", 0), vec![]));
            }
            World {
                db: b.db,
                store: b.store,
                snapshots,
                requests,
            }
        })
        .collect()
}

fn rlp_value(v: &U256) -> Option<Vec<u8>> {
    (!v.is_zero()).then(|| {
        let mut out = Vec::new();
        rlp_encode_u256(v, &mut out);
        out
    })
}

/// Check one proof cryptographically and against the request shape.
fn verify(snap: &ReadSnapshot, request: &Request, proof: &AccountProofV2) {
    let (account, slots) = request;
    assert_eq!(proof.account, *account);
    assert_eq!(proof.state, snap.account(*account).unwrap());
    let proven = verify_mpt_proof(
        snap.state_root(),
        &NibblePath::from_account(*account),
        &proof.account_proof,
    )
    .expect("account proof verifies");
    assert_eq!(proven, proof.state.map(|s| s.encode_rlp()));
    assert_eq!(proof.storage_proofs.len(), slots.len());
    let storage_root = proof.state.map_or(EMPTY_TRIE_HASH, |s| s.storage_root);
    for (sp, &s) in proof.storage_proofs.iter().zip(slots) {
        assert_eq!(sp.slot, s);
        assert_eq!(
            sp.value,
            snap.storage(*account, s).unwrap().unwrap_or(U256::ZERO)
        );
        if storage_root == EMPTY_TRIE_HASH {
            assert!(sp.proof.is_empty());
            continue;
        }
        let proven = verify_mpt_proof(storage_root, &NibblePath::from_h256(&s.0), &sp.proof)
            .expect("storage proof verifies");
        assert_eq!(proven, rlp_value(&sp.value));
    }
}

/// Order-sensitive digest of every proof byte.
fn absorb(digest: &mut Vec<u8>, proof: &AccountProofV2) {
    let mut buf = Vec::new();
    buf.extend_from_slice(&proof.account.0.0);
    match proof.state {
        Some(s) => buf.extend_from_slice(&s.encode_rlp()),
        None => buf.push(0xff),
    }
    let nodes = |nodes: &[Vec<u8>], buf: &mut Vec<u8>| {
        buf.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
        for n in nodes {
            buf.extend_from_slice(&(n.len() as u32).to_le_bytes());
            buf.extend_from_slice(n);
        }
    };
    nodes(&proof.account_proof, &mut buf);
    for sp in &proof.storage_proofs {
        buf.extend_from_slice(&sp.slot.0.0);
        buf.extend_from_slice(&sp.value.0);
        nodes(&sp.proof, &mut buf);
    }
    let mut chained = std::mem::take(digest);
    chained.extend_from_slice(keccak256(&buf).as_bytes());
    *digest = keccak256(&chained).as_bytes().to_vec();
}

fn digest_worlds(worlds: &[World]) -> H256 {
    let mut digest = Vec::new();
    for world in worlds {
        for (label, snap) in &world.snapshots {
            for request in &world.requests {
                let proof = snap
                    .get_proof_v2(request.0, &request.1)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                verify(snap, request, &proof);
                // Batching across slots must not change any single-slot answer.
                if request.1.len() > 1 {
                    for (sp, &s) in proof.storage_proofs.iter().zip(&request.1) {
                        let single = snap.get_proof_v2(request.0, &[s]).unwrap();
                        assert_eq!(single.storage_proofs, vec![sp.clone()], "{label}");
                        assert_eq!(single.account_proof, proof.account_proof, "{label}");
                    }
                }
                absorb(&mut digest, &proof);
            }
        }
    }
    H256(digest.try_into().expect("32-byte digest"))
}

/// Digest of every proof byte. Proofs depend on the state alone, so all formats share it.
const PROOF_DIGEST: &str = "4c04b35bf0a84621a019868e7c23e02a60718f95a28c306d60a699d3b6b1b858";

fn hex(h: &H256) -> String {
    h.0.iter().map(|b| format!("{b:02x}")).collect()
}

fn worlds(format: Format) -> Vec<World> {
    let mut worlds = vec![build_world(format), reopened_world(format)];
    worlds.extend(sparse_worlds(format));
    worlds
}

#[test]
fn proofs_match_recorded_bytes_in_every_format() {
    for format in FORMATS {
        let got = hex(&digest_worlds(&worlds(format)));
        assert_eq!(got, PROOF_DIGEST, "{format:?} proof bytes changed");
    }
}

/// Prepared proofs equal `get_proof_v2` byte for byte, one by one and in batches, and
/// reproduce the recorded digest.
fn check_prepared(format: Format) {
    let mut digest = Vec::new();
    for world in &worlds(format) {
        for (label, snap) in &world.snapshots {
            let prepared = snap.prepare_proofs_v2().unwrap();
            assert_eq!(prepared.state_root(), snap.state_root(), "{label}");
            let mut proofs = Vec::new();
            for request in &world.requests {
                let proof = prepared.prove_account(request.0, &request.1).unwrap();
                let reference = snap.get_proof_v2(request.0, &request.1).unwrap();
                assert_eq!(proof, reference, "{label}: {:?}", request.0);
                verify(snap, request, &proof);
                absorb(&mut digest, &proof);
                proofs.push(proof);
            }
            let requests: Vec<(AccountHash, &[SlotHash])> = world
                .requests
                .iter()
                .map(|(a, slots)| (*a, slots.as_slice()))
                .collect();
            assert_eq!(prepared.prove_many(&requests).unwrap(), proofs, "{label}");
        }
    }
    let got = hex(&H256(digest.try_into().expect("32-byte digest")));
    assert_eq!(got, PROOF_DIGEST, "{format:?} prepared proof bytes changed");
}

#[test]
fn prepared_proofs_match_get_proof_v2_in_every_format() {
    for format in FORMATS {
        check_prepared(format);
    }
}

#[test]
fn state_view_prepares_the_same_proofs() {
    let world = build_world(Format::V6);
    let store = EthrexStateStore::new(Arc::new(world.db));
    let view = store.state_view(At::Head).unwrap();
    let prepared = view.prepare_proofs_v2().unwrap();
    for (account, slots) in &world.requests {
        assert_eq!(
            prepared.prove_account(*account, slots).unwrap(),
            view.get_proof_v2_hashed(*account, slots).unwrap()
        );
    }
}

#[test]
fn prepared_proofs_are_shared_across_threads() {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<ethrexdb::PreparedProofsV2>();

    const THREADS: usize = 8;
    let world = build_world(Format::V6);
    let requests = Arc::new(world.requests.clone());
    for (label, snap) in &world.snapshots {
        let expected: Arc<Vec<AccountProofV2>> = Arc::new(
            requests
                .iter()
                .map(|(a, slots)| snap.get_proof_v2(*a, slots).unwrap())
                .collect(),
        );
        let prepared = Arc::new(snap.prepare_proofs_v2().unwrap());
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let (prepared, expected, requests) =
                    (prepared.clone(), expected.clone(), requests.clone());
                std::thread::spawn(move || {
                    // Each thread starts elsewhere so first uses of shared nodes race.
                    let n = requests.len();
                    for i in 0..n {
                        let k = (i + t * n / THREADS) % n;
                        let (account, slots) = &requests[k];
                        let proof = prepared.prove_account(*account, slots).unwrap();
                        assert_eq!(proof, expected[k]);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join()
                .unwrap_or_else(|_| panic!("{label}: worker panicked"));
        }
    }
}

/// One prepared proof checked against `get_proof_v2` and verified on its own.
fn check_one(snap: &ReadSnapshot, prepared: &PreparedProofsV2, request: &Request) {
    let proof = prepared.prove_account(request.0, &request.1).unwrap();
    assert_eq!(proof, snap.get_proof_v2(request.0, &request.1).unwrap());
    verify(snap, request, &proof);
}

#[test]
fn an_empty_database_proves_absence() {
    for format in FORMATS {
        let (db, store) = create(format);
        let request = (acct("nobody", 0), vec![slot("nothing", 0); 3]);
        let check = |db: &Database| {
            let snap = db.begin_read(At::Head).unwrap();
            assert_eq!(snap.state_root(), EMPTY_TRIE_HASH);
            let prepared = snap.prepare_proofs_v2().unwrap();
            check_one(&snap, &prepared, &request);
            let proof = prepared.prove_account(request.0, &request.1).unwrap();
            assert!(proof.state.is_none() && proof.account_proof.is_empty());
            assert_eq!(prepared.prove_many(&[]).unwrap(), vec![]);
        };
        check(&db);
        db.shutdown().unwrap();
        drop(db);
        check(&Database::open(store, config()).unwrap());
    }
}

/// Legacy block diff that changes one account and one of its slots without trie nodes.
fn legacy_diff(parent: BlockId, number: u64, account: AccountHash) -> StateDiff {
    StateDiff {
        parent,
        block: BlockId {
            number,
            hash: hash("legacy-block", number),
            state_root: hash("legacy-root", number),
        },
        state_updates: vec![PathUpdate::FlatAccount {
            account,
            state: Some(state(number)),
        }],
        storage_updates: vec![(
            account,
            vec![PathUpdate::FlatStorage {
                slot: slot("legacy", 0),
                value: Some(U256::from_u64(number)),
            }],
        )],
        wiped_storages: vec![],
    }
}

#[test]
fn a_format_without_anchors_is_refused() {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = Database::create(store, config(), BlockId::default(), None).unwrap();
    let account = acct("v1", 0);
    let check = |snap: &ReadSnapshot| {
        for err in [
            snap.prepare_proofs_v2().map(|_| ()).unwrap_err(),
            snap.get_proof_v2(account, &[]).map(|_| ()).unwrap_err(),
            snap.get_proof_v6(account, &[slot("legacy", 0)])
                .map(|_| ())
                .unwrap_err(),
        ] {
            assert!(
                matches!(
                    err,
                    DbError::Page(PageError::UnsupportedVersion { major: 1, .. })
                ),
                "{err:?}"
            );
        }
    };
    check(&db.begin_read(At::Head).unwrap());
    db.commit_block(legacy_diff(BlockId::default(), 1, account))
        .unwrap();
    check(&db.begin_read(At::Head).unwrap());
}

#[test]
fn blocks_committed_without_anchors_are_refused() {
    // Format v6 rejects `commit_block` itself.
    for format in [Format::V2, Format::V3, Format::V4, Format::V5] {
        let mut b = Builder::new(format);
        let account = acct("legacy-owner", 0);
        let head = b.commit(
            (0..40)
                .map(|i| (acct("legacy-owner", i), Some(state(i))))
                .collect(),
            vec![(account, writes(&[slot("legacy", 0), slot("legacy", 1)], 0))],
            vec![],
        );
        let anchored = b.db.begin_read(At::Head).unwrap();
        b.db.commit_block(legacy_diff(head, 2, account)).unwrap();
        let requests: [&[SlotHash]; 2] = [&[], &[slot("legacy", 0)]];
        let refused = |db: &Database| {
            let snap = db.begin_read(At::Head).unwrap();
            let root = snap.state_root();
            for target in [account, acct("legacy-owner", 7), acct("absent", 0)] {
                for slots in requests {
                    let err = snap.get_proof_v2(target, slots).unwrap_err();
                    assert!(
                        matches!(
                            err,
                            DbError::Diff(DiffError::StateRootMismatch { expected, .. })
                                if expected == root
                        ),
                        "{format:?}: {err:?}"
                    );
                }
            }
            assert!(matches!(
                snap.prepare_proofs_v2(),
                Err(DbError::Diff(DiffError::StateRootMismatch { .. }))
            ));
        };
        refused(&b.db);
        b.checkpoint(b.db.head_block());
        refused(&b.db);
        // The state before the legacy block still has its anchors.
        let prepared = anchored.prepare_proofs_v2().unwrap();
        check_one(&anchored, &prepared, &(account, requests[1].to_vec()));

        b.db.shutdown().unwrap();
        let store = b.store.clone();
        drop((anchored, prepared, b));
        refused(&Database::open(store, config()).unwrap());
    }
}

#[test]
fn one_slot_requests_match_batches_on_split_storages() {
    for format in FORMATS {
        let mut b = Builder::new(format);
        // Seven shared nibbles put the deepest anchors at the depth limit of every format.
        let deep: Vec<SlotHash> = (0..48)
            .map(|i| slot_at(&[1, 2, 3, 4, 5, 6, 7], "deep", i))
            .chain((0..30).map(|i| slot_at(&[1, 2, 3], "mid", i)))
            .chain((0..90).map(|i| slot("wide", i)))
            .chain([slot_at(&[9, 9, 9], "lone", 0)])
            .collect();
        let owner = acct("deep-owner", 0);
        let head = b.commit(
            vec![(owner, Some(state(1)))],
            vec![(owner, writes(&deep, 0))],
            vec![],
        );
        let mut slots = deep.clone();
        slots.extend([
            slot("absent", 0),
            slot_at(&[1, 2, 3, 4, 5, 6, 7], "absent", 1),
            slot_at(&[1, 2, 3, 4, 5, 6, 8], "absent", 2),
            slot_at(&[1, 2, 3, 4, 6], "absent", 3),
            slot_at(&[9, 9, 9], "absent", 4),
        ]);
        for durable in [false, true] {
            if durable {
                b.checkpoint(head);
            }
            let snap = b.db.begin_read(At::Head).unwrap();
            let prepared = snap.prepare_proofs_v2().unwrap();
            let batch = prepared.prove_account(owner, &slots).unwrap();
            verify(&snap, &(owner, slots.clone()), &batch);
            assert_eq!(batch, snap.get_proof_v2(owner, &slots).unwrap());
            for (i, &s) in slots.iter().enumerate() {
                let one = prepared.prove_account(owner, &[s]).unwrap();
                assert_eq!(one.storage_proofs[0], batch.storage_proofs[i], "{format:?}");
            }
            // The deepest leaf bucket sits below seven branch nodes.
            assert!(batch.storage_proofs[0].proof.len() >= 8, "{format:?}");
            // Any order and any repetition give the same proof for the same slot.
            let shuffled: Vec<usize> = (0..slots.len() * 2).map(|i| i * 37 % slots.len()).collect();
            let request: Vec<SlotHash> = shuffled.iter().map(|&i| slots[i]).collect();
            for len in [2, 15, 16, 17, 40, request.len()] {
                let got = prepared.prove_account(owner, &request[..len]).unwrap();
                assert_eq!(got.storage_proofs.len(), len);
                for (proof, &i) in got.storage_proofs.iter().zip(&shuffled) {
                    assert_eq!(*proof, batch.storage_proofs[i], "{format:?} len {len}");
                }
            }
        }
    }
}

#[test]
fn repeated_slots_keep_their_places() {
    let world = build_world(Format::V6);
    let snap = world.db.begin_read(At::Head).unwrap();
    let prepared = snap.prepare_proofs_v2().unwrap();
    let owner = AccountHash(keccak256(b"contract-large"));
    let pool: Vec<SlotHash> = (0..40).map(|i| slot("large", 30 + i)).collect();
    let single: Vec<_> = pool
        .iter()
        .map(|&s| {
            let mut proof = prepared.prove_account(owner, &[s]).unwrap();
            proof.storage_proofs.remove(0)
        })
        .collect();
    // Sizes on both sides of the pairwise-comparison limit, with the first repeat anywhere.
    for len in [2usize, 3, 15, 16, 17, 33] {
        for first_repeat in 1..len {
            let picks: Vec<usize> = (0..len)
                .map(|i| match i.cmp(&first_repeat) {
                    std::cmp::Ordering::Less => i,
                    std::cmp::Ordering::Equal => i / 2,
                    std::cmp::Ordering::Greater => (i * 7) % len,
                })
                .collect();
            let slots: Vec<SlotHash> = picks.iter().map(|&p| pool[p]).collect();
            let proof = prepared.prove_account(owner, &slots).unwrap();
            let got: Vec<_> = proof.storage_proofs;
            let want: Vec<_> = picks.iter().map(|&p| single[p].clone()).collect();
            assert_eq!(got, want, "len {len}, first repeat {first_repeat}");
        }
    }
}

#[test]
fn unpublished_branches_prepare_proofs() {
    for format in FORMATS {
        let mut b = Builder::new(format);
        let owner = acct("branch-owner", 0);
        let slots: Vec<SlotHash> = (0..80).map(|i| slot("branch", i)).collect();
        let head = b.commit(
            (0..30)
                .map(|i| (acct("branch-owner", i), Some(state(i))))
                .collect(),
            vec![(owner, writes(&slots[..50], 0))],
            vec![],
        );
        b.checkpoint(head);
        let base =
            b.db.begin_branch(At::Head, BranchLimits::default())
                .unwrap();
        let child = |parent: &ethrexdb::StateBranch, tag: u64| {
            parent
                .apply(&FlatBlockUpdate {
                    parent: parent.block(),
                    block_number: parent.block().number + 1,
                    block_hash: hash("branch-block", tag),
                    accounts: vec![(owner, Some(state(100 + tag)))],
                    storage: vec![(owner, writes(&slots[40..80], tag))],
                    wiped_storages: vec![],
                })
                .unwrap()
        };
        let (left, right) = (child(&base, 1), child(&base, 2));
        let grandchild = child(&left, 3);
        for branch in [&base, &left, &right, &grandchild] {
            let snap = branch.snapshot();
            let prepared = snap.prepare_proofs_v2().unwrap();
            assert_eq!(prepared.state_root(), branch.state_root());
            check_one(snap, &prepared, &(owner, slots.clone()));
            check_one(snap, &prepared, &(acct("branch-owner", 9), vec![]));
        }
    }
}

/// Proofs keep matching their own state while a writer commits, rolls back, checkpoints in the
/// background and compacts.
#[test]
fn prepared_proofs_hold_while_the_database_moves_on() {
    const BLOCKS: u64 = 60;
    let mut b = Builder::with_config(
        Format::V6,
        Config::default()
            .cache_bytes(4 << 20)
            .auto_checkpoint(true)
            .async_checkpoint(true)
            .checkpoint_lag(3)
            .max_pending_sealed(4),
    );
    let accounts: Vec<AccountHash> = (0..200).map(|i| acct("live", i)).collect();
    let owner = accounts[0];
    let slots: Vec<SlotHash> = (0..150).map(|i| slot("live", i)).collect();
    b.commit(
        accounts.iter().map(|&a| (a, Some(state(1)))).collect(),
        vec![(owner, writes(&slots, 0))],
        vec![],
    );
    let requests: Vec<Request> = vec![
        (owner, slots.iter().step_by(9).copied().collect()),
        (
            owner,
            vec![slots[3], slot("live-absent", 0), slots[3], slots[90]],
        ),
        (accounts[17], vec![]),
        (acct("live-absent", 1), vec![slots[0]]),
    ];

    // Taken before anything else happens and used after everything has.
    let first_snap = b.db.begin_read(At::Head).unwrap();
    let first = first_snap.prepare_proofs_v2().unwrap();
    let first_proofs: Vec<AccountProofV2> = requests
        .iter()
        .map(|(a, s)| first.prove_account(*a, s).unwrap())
        .collect();

    let running = std::sync::atomic::AtomicBool::new(true);
    let (mut compactions, mut rollbacks) = (0usize, 0usize);
    let proven = std::thread::scope(|scope| {
        let db = &b.db;
        let (first, first_proofs, requests, running) = (&first, &first_proofs, &requests, &running);
        let readers: Vec<_> = (0..4usize)
            .map(|t| {
                scope.spawn(move || {
                    let mut proven = 0usize;
                    let mut held: Option<(ReadSnapshot, PreparedProofsV2)> = None;
                    while running.load(std::sync::atomic::Ordering::Acquire) {
                        // Every other iteration reuses proofs prepared against an older head.
                        if proven.is_multiple_of(2) || held.is_none() {
                            let snap = db.begin_read(At::Head).unwrap();
                            let prepared = snap.prepare_proofs_v2().unwrap();
                            held = Some((snap, prepared));
                        }
                        let (snap, prepared) = held.as_ref().unwrap();
                        assert_eq!(prepared.state_root(), snap.state_root());
                        let batch: Vec<(AccountHash, &[SlotHash])> =
                            requests.iter().map(|(a, s)| (*a, s.as_slice())).collect();
                        let proofs = prepared.prove_many(&batch).unwrap();
                        for (request, proof) in requests.iter().zip(&proofs) {
                            verify(snap, request, proof);
                        }
                        let (a, s) = &requests[(proven + t) % requests.len()];
                        assert_eq!(
                            first.prove_account(*a, s).unwrap(),
                            first_proofs[(proven + t) % requests.len()]
                        );
                        proven += 1;
                    }
                    proven
                })
            })
            .collect();

        for number in 2..=BLOCKS {
            let touched = accounts
                .iter()
                .skip(number as usize % 7)
                .step_by(5)
                .map(|&a| (a, Some(state(number * 10))))
                .chain([(owner, Some(state(number)))]);
            // The last value for a repeated account wins, so drop the owner's first entry.
            let mut updates: Vec<_> = touched.collect();
            let last = updates.pop().unwrap();
            updates.retain(|(a, _)| *a != owner);
            updates.push(last);
            let commit = |salt: u64| {
                let parent = db.head_block();
                db.commit_flat_v2(FlatBlockUpdate {
                    parent,
                    block_number: parent.number + 1,
                    block_hash: hash("live-block", number * 10 + salt),
                    accounts: updates.clone(),
                    storage: vec![(
                        owner,
                        writes(&slots[(number as usize % 100)..][..30], number * 100 + salt),
                    )],
                    wiped_storages: if number.is_multiple_of(20) {
                        vec![owner]
                    } else {
                        vec![]
                    },
                })
                .unwrap();
            };
            commit(0);
            if number.is_multiple_of(4) && db.rollback(1).is_ok() {
                rollbacks += 1;
                commit(1);
            }
            if number.is_multiple_of(10) {
                db.compact_underfilled_pages(90, 64).unwrap();
                compactions += 1;
            }
        }
        running.store(false, std::sync::atomic::Ordering::Release);
        readers
            .into_iter()
            .map(|r| r.join().expect("reader"))
            .sum::<usize>()
    });
    b.db.wait_idle().unwrap();
    assert!(proven > 0 && compactions > 0 && rollbacks > 0);
    assert!(b.db.total_checkpoints() > 0);
    for ((a, s), want) in requests.iter().zip(&first_proofs) {
        assert_eq!(first.prove_account(*a, s).unwrap(), *want);
    }
    let snap = b.db.begin_read(At::Head).unwrap();
    assert_ne!(first.state_root(), snap.state_root());
    check_one(&snap, &snap.prepare_proofs_v2().unwrap(), &requests[0]);
}

// ---------------------------------------------------------------------------
// Damaged anchors and rows in pages with a valid checksum
// ---------------------------------------------------------------------------

/// A copy of `store` whose anchors went through `edit`. `edit` gets the anchor's key, its prefix
/// length and its summary. Returns the number of anchors changed.
fn with_edited_anchors(
    store: &FaultInjectingMemoryStore,
    format: Format,
    edit: &mut dyn FnMut(&DbKey, usize, &SubtreeSummary) -> Option<SubtreeSummary>,
) -> (Arc<FaultInjectingMemoryStore>, usize) {
    with_edited_entries(store, format, &mut |key, value| match key.tag {
        KeyTag::StateMerkleAnchor => {
            let anchor = SubtreeSummary::decode(value).unwrap();
            edit(key, key.path.len(), &anchor).map(|a| a.encode_v4())
        }
        KeyTag::StorageMerkleAnchor => {
            let (generation, anchor) = SubtreeSummary::decode_storage(value).unwrap();
            edit(key, key.path.len() - 64, &anchor).map(|a| a.encode_storage_v4(generation))
        }
        _ => None,
    })
}

/// A leaf page with a valid checksum, or `None` if `entries` do not fit.
fn encode_leaf(
    format: Format,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Option<AlignedPage> {
    match format {
        Format::V6 => encode_data_v6_page(own_ref, entries),
        _ => encode_data_page_for_format(format == Format::V5, own_ref, entries),
    }
    .ok()
}

/// New value for a leaf entry, or `None` to keep it.
type EditEntry<'a> = &'a mut dyn FnMut(&DbKey, &[u8]) -> Option<Vec<u8>>;

/// A copy of `store` whose leaf entries went through `edit`, in pages encoded again with a valid
/// checksum. Returns the number of entries changed.
fn with_edited_entries(
    store: &FaultInjectingMemoryStore,
    format: Format,
    edit: EditEntry<'_>,
) -> (Arc<FaultInjectingMemoryStore>, usize) {
    let copy = Arc::new(store.crash_drop_all_unsynced());
    let mut changed = 0;
    for id in 2..copy.stable_page_count() {
        let Some(bytes) = copy.copy_stable_page(id) else {
            continue;
        };
        let mut page = AlignedPage::zeroed();
        page.0.copy_from_slice(&bytes);
        let Ok(view) = KvPageView::decode(&page, None, None, None) else {
            continue;
        };
        if !view.is_data() {
            continue;
        }
        let entries = view.to_data_entries();
        let edits: Vec<(usize, Vec<u8>)> = entries
            .iter()
            .enumerate()
            .filter_map(|(i, (key, value))| Some((i, edit(key, value)?)))
            .collect();
        let encode = |edits: &[(usize, Vec<u8>)]| {
            let mut refs: Vec<(DbKey, &[u8])> =
                entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
            for (i, bytes) in edits {
                refs[*i].1 = bytes;
            }
            encode_leaf(format, view.header.own_ref, &refs)
        };
        // An edited entry can be larger. If a page cannot hold them all, keep one that fits.
        let forged = std::iter::once(&edits[..])
            .chain(edits.chunks(1))
            .filter(|edits| !edits.is_empty())
            .find_map(|edits| Some((encode(edits)?, edits.len())));
        if let Some((forged, applied)) = forged {
            copy.write_pages(&[WritePage { id, data: &forged }])
                .unwrap();
            changed += applied;
        }
    }
    copy.sync_data().unwrap();
    (copy, changed)
}

struct DamagedWorld {
    store: Arc<FaultInjectingMemoryStore>,
    owner: AccountHash,
    slots: Vec<SlotHash>,
    dense: Vec<AccountHash>,
}

/// Durable state with split anchors at several depths of the state and of one storage.
fn anchored_world(format: Format) -> DamagedWorld {
    let mut b = Builder::new(format);
    let dense: Vec<AccountHash> = (0..60)
        .map(|i| acct_at(&[0xa, 0xb, 0xc], "dense", i))
        .chain((0..40).map(|i| acct_at(&[0xa, 0xb, 0xc, 0xd], "denser", i)))
        .collect();
    let owner = acct("anchored-owner", 0);
    let slots: Vec<SlotHash> = (0..120)
        .map(|i| slot("anchored", i))
        .chain((0..60).map(|i| slot_at(&[3, 7], "anchored-deep", i)))
        .collect();
    let mut accounts: Vec<_> = dense
        .iter()
        .chain([&owner])
        .map(|&a| (a, Some(state(5))))
        .collect();
    accounts.extend((0..100).map(|i| (acct("spread", i), Some(state(i)))));
    let head = b.commit(accounts, vec![(owner, writes(&slots, 0))], vec![]);
    b.checkpoint(head);
    b.db.shutdown().unwrap();
    DamagedWorld {
        store: b.store.clone(),
        owner,
        slots,
        dense,
    }
}

/// Run `check` for each format on its own thread.
fn for_each_format(formats: &[Format], check: impl Fn(Format) + Sync) {
    std::thread::scope(|scope| {
        for &format in formats {
            let check = &check;
            scope.spawn(move || check(format));
        }
    });
}

/// Every proof the world can be asked for: `Err` for a refused one.
fn all_proofs(
    store: Arc<FaultInjectingMemoryStore>,
    world: &DamagedWorld,
) -> Vec<Result<AccountProofV2, DbError>> {
    let db = Database::open(store, config()).expect("the root page is intact");
    let snap = db.begin_read(At::Head).unwrap();
    let mut requests: Vec<Request> = world.dense.iter().map(|&a| (a, vec![])).collect();
    requests.extend((0..8).map(|i| (acct_at(&[0xa, 0xb, 0xc], "gone", i), vec![])));
    requests.extend(world.slots.iter().map(|&s| (world.owner, vec![s])));
    requests.push((world.owner, world.slots.clone()));
    let prepared = snap.prepare_proofs_v2();
    requests
        .iter()
        .map(|(account, slots)| {
            let direct = snap.get_proof_v2(*account, slots);
            match (&prepared, &direct) {
                (Ok(prepared), Ok(direct)) => {
                    assert_eq!(prepared.prove_account(*account, slots).unwrap(), *direct);
                }
                (Ok(prepared), Err(_)) => {
                    assert!(prepared.prove_account(*account, slots).is_err());
                }
                (Err(_), direct) => assert!(direct.is_err()),
            }
            direct
        })
        .collect()
}

/// Every proof of a damaged copy is the intact one or refused, both one-shot and prepared.
/// Returns how many were refused.
fn count_refused(
    store: Arc<FaultInjectingMemoryStore>,
    world: &DamagedWorld,
    intact: &[AccountProofV2],
    context: &str,
) -> usize {
    count_refused_proofs(all_proofs(store, world), intact, context)
}

fn count_refused_proofs(
    proofs: Vec<Result<AccountProofV2, DbError>>,
    intact: &[AccountProofV2],
    context: &str,
) -> usize {
    assert_eq!(proofs.len(), intact.len());
    proofs
        .into_iter()
        .zip(intact)
        .filter(|(proof, want)| match proof {
            Ok(proof) => {
                assert_eq!(proof, *want, "{context}");
                false
            }
            Err(e) => {
                assert!(
                    matches!(
                        e,
                        DbError::Diff(
                            DiffError::StateRootMismatch { .. }
                                | DiffError::StorageRootMismatch { .. }
                        ) | DbError::Codec(_)
                    ),
                    "{context}: {e:?}"
                );
                true
            }
        })
        .count()
}

fn intact_proofs(world: &DamagedWorld) -> Vec<AccountProofV2> {
    all_proofs(world.store.clone(), world)
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

fn nibbles(path: &CompactPath, len: usize) -> CompactPath {
    path.slice(0, len)
}

#[test]
fn damaged_anchors_are_refused_without_panicking() {
    type Edit = fn(usize, &SubtreeSummary) -> Option<SubtreeSummary>;
    fn split(
        anchor: &SubtreeSummary,
    ) -> Option<(CompactPath, MptChildRef, &Arc<SplitChildren16>, u16)> {
        match anchor {
            SubtreeSummary::SplitBranch16 {
                branch_path,
                branch_ref,
                children,
                child_heap_bytes,
            } => Some((*branch_path, *branch_ref, children, *child_heap_bytes)),
            _ => None,
        }
    }
    /// `anchor` with its first child that `change` rewrites replaced.
    fn with_child(
        anchor: &SubtreeSummary,
        change: impl Fn(SubtreeSummary) -> Option<SubtreeSummary>,
    ) -> Option<SubtreeSummary> {
        let (branch_path, branch_ref, children, _) = split(anchor)?;
        let mut all: [SubtreeSummary; 16] = std::array::from_fn(|n| children.get_summary(n));
        let (n, changed) = (0..16).find_map(|n| Some((n, change(all[n].clone())?)))?;
        all[n] = changed;
        let branch = SubtreeSummary::BranchAt {
            branch_path,
            branch_ref,
        };
        Some(branch.into_split16_owned(all))
    }
    let edits: [(&str, Edit); 9] = [
        // The anchor still names the right branch node, but its children no longer hash to it.
        ("a child with another hash", |_, anchor| {
            with_child(anchor, |child| {
                let branch_ref = MptChildRef::Hash(H256([0x22; 32]));
                match child {
                    SubtreeSummary::BranchAt { branch_path, .. } => {
                        Some(SubtreeSummary::BranchAt {
                            branch_path,
                            branch_ref,
                        })
                    }
                    SubtreeSummary::SplitBranchAt { branch_path, .. } => {
                        Some(SubtreeSummary::SplitBranchAt {
                            branch_path,
                            branch_ref,
                        })
                    }
                    SubtreeSummary::CoLocatedSplitBranchAt { branch_path, .. } => {
                        Some(SubtreeSummary::CoLocatedSplitBranchAt {
                            branch_path,
                            branch_ref,
                        })
                    }
                    _ => None,
                }
            })
        }),
        ("a leaf child with another value", |_, anchor| {
            with_child(anchor, |child| match child {
                SubtreeSummary::SingleLeaf { key, value_rlp } => {
                    let mut value = value_rlp.as_slice().to_vec();
                    *value.last_mut()? ^= 1;
                    Some(SubtreeSummary::SingleLeaf {
                        key,
                        value_rlp: SmallRlp::from_vec(value),
                    })
                }
                _ => None,
            })
        }),
        ("branch path shorter than its anchor", |depth, anchor| {
            let (path, branch_ref, children, child_heap_bytes) = split(anchor)?;
            (depth > 0).then(|| SubtreeSummary::SplitBranch16 {
                branch_path: nibbles(&path, depth - 1),
                branch_ref,
                children: children.clone(),
                child_heap_bytes,
            })
        }),
        ("branch path off its anchor", |depth, anchor| {
            let (path, branch_ref, children, child_heap_bytes) = split(anchor)?;
            let mut moved: Vec<u8> = (0..path.len()).map(|i| path.get(i)).collect();
            *moved.get_mut(depth.checked_sub(1)?)? ^= 1;
            Some(SubtreeSummary::SplitBranch16 {
                branch_path: CompactPath::from_mpt_path(NibblePath::from_nibbles(&moved).unwrap()),
                branch_ref,
                children: children.clone(),
                child_heap_bytes,
            })
        }),
        (
            "unsplit branch path shorter than its anchor",
            |depth, anchor| {
                let (path, branch_ref, ..) = split(anchor)?;
                (depth > 0).then(|| SubtreeSummary::BranchAt {
                    branch_path: nibbles(&path, depth - 1),
                    branch_ref,
                })
            },
        ),
        ("a single leaf child", |_, anchor| {
            let (branch_path, branch_ref, children, _) = split(anchor)?;
            let leaf = (0..16)
                .find(|&n| matches!(children.get_summary(n), SubtreeSummary::SingleLeaf { .. }))?;
            let mut only: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
            only[leaf] = children.get_summary(leaf);
            Some(
                SubtreeSummary::BranchAt {
                    branch_path,
                    branch_ref,
                }
                .into_split16_owned(only),
            )
        }),
        ("no children", |_, anchor| {
            let (branch_path, branch_ref, ..) = split(anchor)?;
            Some(
                SubtreeSummary::BranchAt {
                    branch_path,
                    branch_ref,
                }
                .into_split16_owned(std::array::from_fn(|_| SubtreeSummary::Empty)),
            )
        }),
        ("another branch node", |_, anchor| {
            let (branch_path, _, children, child_heap_bytes) = split(anchor)?;
            Some(SubtreeSummary::SplitBranch16 {
                branch_path,
                branch_ref: MptChildRef::Hash(H256([0x11; 32])),
                children: children.clone(),
                child_heap_bytes,
            })
        }),
        ("a leaf of another key", |_, anchor| {
            split(anchor)?;
            Some(SubtreeSummary::SingleLeaf {
                key: CompactPath::from_mpt_path(NibblePath::from_h256(&H256([0xff; 32]))),
                value_rlp: SmallRlp::from_vec(vec![1]),
            })
        }),
    ];
    let formats = [Format::V2, Format::V4, Format::V5, Format::V6];
    for_each_format(&formats, |format| {
        let world = anchored_world(format);
        let intact = intact_proofs(&world);
        for (what, edit) in edits {
            let mut refused = 0;
            // Damage one kind of anchor at one depth at a time.
            for (tag, depths) in [
                (KeyTag::StateMerkleAnchor, 3..5usize),
                (KeyTag::StorageMerkleAnchor, 0..3),
            ] {
                for at in depths {
                    let context = format!("{format:?}: {what}, {tag:?} at depth {at}");
                    let (store, changed) =
                        with_edited_anchors(&world.store, format, &mut |key, depth, anchor| {
                            (key.tag == tag && depth == at)
                                .then(|| edit(depth, anchor))
                                .flatten()
                        });
                    if changed == 0 {
                        continue;
                    }
                    refused += count_refused(store, &world, &intact, &context);
                }
            }
            assert!(refused > 0, "{format:?}: {what} was never refused");
        }
    });
}

#[test]
fn anchors_with_flipped_bits_never_change_a_proof() {
    for_each_format(&[Format::V2, Format::V5, Format::V6], |format| {
        let world = anchored_world(format);
        let intact = intact_proofs(&world);
        let mut refused = 0;
        let mut seed = 0u64;
        for sample in 0..40u64 {
            // Flip one bit in the encoding of some anchors, keeping those that still decode.
            let (store, _) = with_edited_anchors(&world.store, format, &mut |_, _, anchor| {
                seed += 1;
                if !(seed + sample).is_multiple_of(5) {
                    return None;
                }
                let mut bytes = anchor.encode_v4();
                let r = u64::from_le_bytes(hash("flip", seed).0[..8].try_into().unwrap());
                let at = r as usize % bytes.len();
                bytes[at] ^= 1 << (r >> 32 & 7);
                SubtreeSummary::decode(&bytes).ok()
            });
            let context = format!("{format:?}, sample {sample}");
            refused += count_refused(store, &world, &intact, &context);
        }
        assert!(refused > 0, "{format:?}: no flip reached a proof");
    });
}

/// The flat rows answer reads and fill the last nodes of a proof, while the anchors above them
/// carry the committed hashes. A row that changed under intact anchors must not reach a caller,
/// neither as an unverifiable proof nor as a value its proof does not show.
#[test]
fn rows_changed_under_intact_anchors_are_refused() {
    type Edit = fn(Format, &[u8]) -> Vec<u8>;
    let edits: [(&str, KeyTag, Edit); 4] = [
        ("nonce", KeyTag::FlatAccount, |format, value| {
            let (mut row, loc) = decode_account_row(format, value);
            row.account.nonce ^= 1;
            row.encode_v6(loc)
        }),
        ("storage root", KeyTag::FlatAccount, |format, value| {
            let (mut row, loc) = decode_account_row(format, value);
            row.account.storage_root = H256([0x33; 32]);
            row.encode_v6(loc)
        }),
        ("slot value", KeyTag::FlatStorage, |_, value| {
            let mut row = FlatStorageRow::decode(value).unwrap();
            row.value.0[31] ^= 1;
            if row.value.is_zero() {
                row.value.0[31] = 2;
            }
            row.encode().unwrap()
        }),
        ("slot generation", KeyTag::FlatStorage, |_, value| {
            let mut row = FlatStorageRow::decode(value).unwrap();
            row.storage_generation += 1;
            row.encode().unwrap()
        }),
    ];
    fn decode_account_row(
        format: Format,
        value: &[u8],
    ) -> (FlatAccountRow, ethrexdb::StorageAnchorLoc) {
        FlatAccountRow::decode_for_format(value, format == Format::V6).unwrap()
    }
    for_each_format(&FORMATS, |format| {
        let world = anchored_world(format);
        let intact = intact_proofs(&world);
        for (what, tag, edit) in edits {
            // One account below a split anchor, one owner or slot, then every row of the kind.
            let owner = NibblePath::from_account(world.owner);
            let dense = NibblePath::from_account(world.dense[70]);
            let slot = NibblePath::from_h256(&world.slots[130].0);
            for target in ["dense account", "owner", "every row"] {
                let context = format!("{format:?}: {what} of {target}");
                let (store, changed) =
                    with_edited_entries(&world.store, format, &mut |key, value| {
                        if key.tag != tag {
                            return None;
                        }
                        let hit = match (target, tag) {
                            ("dense account", KeyTag::FlatAccount) => key.path == dense,
                            ("owner", KeyTag::FlatAccount) => key.path == owner,
                            ("owner", _) => key.path.slice(64, key.path.len()) == slot,
                            ("every row", _) => true,
                            _ => false,
                        };
                        hit.then(|| edit(format, value))
                    });
                if (target, tag) == ("dense account", KeyTag::FlatStorage) {
                    assert_eq!(changed, 0);
                    continue;
                }
                assert!(changed > 0, "{context}: no row was changed");
                let refused = count_refused(store, &world, &intact, &context);
                assert!(refused > 0, "{context}: every proof was returned");
            }
        }
    });
}

/// How two neighbouring leaves end up with the rows of one bucket out of order. The keys of each
/// leaf still ascend, which is all that decoding a page can check.
#[derive(Clone, Copy, Debug)]
enum OutOfOrder {
    /// The last row in the left leaf and the first one in the right leaf trade places.
    Traded,
    /// The first row in the right leaf also ends the left one.
    Repeated,
    /// Both leaves hold every row, like a page written over its neighbour.
    Doubled,
}

/// Rows in the buckets of [`unsplit_store`] that a damaged one is chosen from.
const CROWDED: usize = 14;

/// Contracts and depth-three state buckets that are just small enough not to be split, so that a
/// proof scans all their rows, and enough of them that some lie across two leaves. Their keys
/// come in pairs, each under a nibble of its own.
fn unsplit_store(format: Format) -> Arc<FaultInjectingMemoryStore> {
    let mut b = Builder::new(format);
    let pairs = |count: u8| (0..count).flat_map(|n| [[n, 0], [n, 1]]);
    let in_bucket = if format == Format::V6 { 7 } else { 9 };
    let mut accounts = Vec::new();
    for bucket in 0..24u8 {
        // A smaller bucket keeps the others from ending exactly where a leaf does.
        let pairs = pairs(if bucket % 16 == 0 { 2 } else { in_bucket });
        accounts.extend(pairs.map(|[n, k]| {
            let at = [3, bucket / 16, bucket % 16, n, k];
            (acct_at(&at, "crowd", 0), Some(state(u64::from(bucket) + 1)))
        }));
    }
    let slots: Vec<SlotHash> = pairs(9).map(|at| slot_at(&at, "crowded", 0)).collect();
    // Format v3 and later start a leaf for every first byte, so the owners share theirs.
    let owners: Vec<AccountHash> = (0..40)
        .map(|i| acct_at(&[5, 5], "crowded-owner", i))
        .collect();
    accounts.extend(owners.iter().map(|&a| (a, Some(state(9)))));
    let storage = owners.iter().map(|&a| (a, writes(&slots, 0))).collect();
    let head = b.commit(accounts, storage, vec![]);
    b.checkpoint(head);
    b.db.shutdown().unwrap();
    b.store
}

/// A copy of `store` with the `tag` rows of one bucket out of order across two leaves, and the
/// intact world to compare its proofs with.
fn with_rows_out_of_order(
    store: &Arc<FaultInjectingMemoryStore>,
    format: Format,
    tag: KeyTag,
    how: OutOfOrder,
) -> Option<(Arc<FaultInjectingMemoryStore>, DamagedWorld)> {
    let copy = Arc::new(store.crash_drop_all_unsynced());
    let mut leaves = Vec::new();
    for id in 2..copy.stable_page_count() {
        let Some(bytes) = copy.copy_stable_page(id) else {
            continue;
        };
        let mut page = AlignedPage::zeroed();
        page.0.copy_from_slice(&bytes);
        if let Ok(view) = KvPageView::decode(&page, None, None, None)
            && view.is_data()
        {
            let entries = view.to_data_entries();
            if entries.iter().any(|(key, _)| key.tag == tag) {
                leaves.push((id, view.header.own_ref, entries));
            }
        }
    }
    leaves.sort_by_key(|(_, _, entries)| entries[0].0);

    let bucket_depth = if tag == KeyTag::FlatStorage { 64 } else { 3 };
    for pair in leaves.windows(2) {
        let [(left_id, left_ref, left), (right_id, right_ref, right)] = pair else {
            unreachable!()
        };
        let mut left_rows = left.iter().filter(|(key, _)| key.tag == tag);
        let last = left_rows.next_back().unwrap();
        let first = right.iter().find(|(key, _)| key.tag == tag).unwrap();
        let bucket = last.0.path.slice(0, bucket_depth);
        if first.0.path.slice(0, bucket_depth) != bucket {
            continue;
        }
        let in_bucket = |key: &DbKey| key.path.slice(0, bucket_depth) == bucket;
        let is_row = |(key, _): &&(DbKey, Vec<u8>)| key.tag == tag && in_bucket(key);
        let rows: Vec<H256> = left
            .iter()
            .chain(right)
            .filter(is_row)
            .map(|(key, _)| key.path.slice(key.path.len() - 64, key.path.len()))
            .map(|path| path.prefix_h256().unwrap())
            .collect();
        if rows.len() < CROWDED {
            continue;
        }
        let (mut new_left, mut new_right) = (left.clone(), right.clone());
        match how {
            OutOfOrder::Traded => {
                new_left.retain(|(key, _)| *key != last.0);
                new_left.push(first.clone());
                new_right.retain(|(key, _)| *key != first.0);
                new_right.push(last.clone());
            }
            OutOfOrder::Repeated => new_left.push(first.clone()),
            OutOfOrder::Doubled => {
                new_left.extend(right.iter().filter(is_row).cloned());
                new_right.extend(left.iter().filter(is_row).cloned());
            }
        }
        // Rows of other buckets make room, those furthest from the shared bucket first.
        let forge = |mut entries: Vec<(DbKey, Vec<u8>)>, own_ref: PageRef, from_front: bool| {
            entries.sort_by_key(|(key, _)| *key);
            loop {
                let refs: Vec<_> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                if let Some(page) = encode_leaf(format, own_ref, &refs) {
                    return Some(page);
                }
                let other = |(key, _): &(DbKey, Vec<u8>)| {
                    matches!(key.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) && !in_bucket(key)
                };
                let at = if from_front {
                    entries.iter().position(other)
                } else {
                    entries.iter().rposition(other)
                };
                entries.remove(at?);
            }
        };
        let (Some(new_left), Some(new_right)) = (
            forge(new_left, *left_ref, true),
            forge(new_right, *right_ref, false),
        ) else {
            continue;
        };
        for (id, data) in [(left_id, &new_left), (right_id, &new_right)] {
            copy.write_pages(&[WritePage { id: *id, data }]).unwrap();
        }
        copy.sync_data().unwrap();

        // Also ask for a key that is not there, under a nibble that no row starts with.
        let world = if tag == KeyTag::FlatStorage {
            let owner = AccountHash(bucket.prefix_h256().unwrap());
            let absent = slot_at(&[0xf], "crowded-absent", 0);
            DamagedWorld {
                store: store.clone(),
                owner,
                slots: rows.into_iter().map(SlotHash).chain([absent]).collect(),
                dense: vec![owner],
            }
        } else {
            let mut absent = rows[0];
            absent.0[1] |= 0x0f;
            DamagedWorld {
                store: store.clone(),
                owner: AccountHash(rows[0]),
                slots: vec![],
                dense: rows.into_iter().chain([absent]).map(AccountHash).collect(),
            }
        };
        return Some((copy, world));
    }
    None
}

/// A checksum covers one page and says nothing about its neighbours. Rows that repeat or go
/// backwards from one leaf to the next must end a proof with an error, in the scan that reads them.
#[test]
fn rows_out_of_order_across_leaves_are_refused_without_panicking() {
    for_each_format(&FORMATS, |format| {
        let store = unsplit_store(format);
        for tag in [KeyTag::FlatStorage, KeyTag::FlatAccount] {
            for how in [
                OutOfOrder::Traded,
                OutOfOrder::Repeated,
                OutOfOrder::Doubled,
            ] {
                let context = format!("{format:?}: {how:?} {tag:?} rows");
                let (damaged, world) = with_rows_out_of_order(&store, format, tag, how)
                    .unwrap_or_else(|| panic!("{context}: no bucket spans two leaves"));
                let intact = intact_proofs(&world);
                let proofs = all_proofs(damaged, &world);
                let by_scan = proofs
                    .iter()
                    .filter(|proof| match proof {
                        Err(DbError::Codec(CodecError::MalformedRlp(why))) => {
                            *why == "durable rows are not in key order across pages"
                        }
                        _ => false,
                    })
                    .count();
                // Every proof that scans the bucket is refused there: one per slot and one for all
                // slots together, or one per account.
                let expected = if tag == KeyTag::FlatStorage {
                    world.slots.len() + 1
                } else {
                    world.dense.len()
                };
                assert!(by_scan >= expected, "{context}: {by_scan} of {expected}");
                assert!(count_refused_proofs(proofs, &intact, &context) >= by_scan);
            }
        }
    });
}

/// The keys a range read visits from `first` on: slots of `owner`, or accounts without one.
fn keys_from(
    snap: &ReadSnapshot,
    owner: Option<AccountHash>,
    first: H256,
) -> Result<Vec<H256>, DbError> {
    let (last, mut keys) = (H256([0xff; 32]), Vec::new());
    match owner {
        Some(owner) => {
            snap.visit_storage_in_range(owner, SlotHash(first), SlotHash(last), |slot, _| {
                keys.push(slot.0);
                true
            })?;
        }
        None => {
            snap.visit_accounts_in_range(AccountHash(first), AccountHash(last), |account, _| {
                keys.push(account.0);
                true
            })?;
        }
    }
    Ok(keys)
}

/// Every pair of neighbouring leaves in turn trades the rows where they meet, or one becomes a
/// copy of the other, all with valid checksums. Wherever a range read starts, it returns what the
/// intact database does or an error, and never a range that lacks or repeats a row. The proofs of
/// the first and the last key would not show that, as they do not read what is between them.
#[test]
fn range_reads_refuse_leaves_with_rows_of_their_neighbours() {
    type Leaf = (ethrexdb::PageId, PageRef, Vec<(DbKey, Vec<u8>)>);
    for_each_format(&FORMATS, |format| {
        let store = unsplit_store(format);
        let mut leaves: Vec<Leaf> = Vec::new();
        for id in 2..store.stable_page_count() {
            let Some(bytes) = store.copy_stable_page(id) else {
                continue;
            };
            let mut page = AlignedPage::zeroed();
            page.0.copy_from_slice(&bytes);
            if let Ok(view) = KvPageView::decode(&page, None, None, None)
                && view.is_data()
                && let entries = view.to_data_entries()
                && entries.iter().any(|(key, _)| {
                    matches!(key.tag, KeyTag::FlatAccount | KeyTag::FlatStorage)
                })
            {
                leaves.push((id, view.header.own_ref, entries));
            }
        }
        leaves.sort_by_key(|(_, _, entries)| entries[0].0);
        let intact = Database::open(store.clone(), config()).unwrap();
        let intact = intact.begin_read(At::Head).unwrap();

        let (mut damages, mut refused) = (0, 0);
        for pair in leaves.windows(2) {
            let [(left_id, left_ref, left), (right_id, right_ref, right)] = pair else {
                unreachable!()
            };
            let (mut to_left, mut to_right) = (left.clone(), right.clone());
            let (last, first) = (to_left.pop().unwrap(), to_right.remove(0));
            to_left.push(first);
            to_right.insert(0, last);
            to_left.sort_by_key(|(key, _)| *key);
            to_right.sort_by_key(|(key, _)| *key);
            for (what, new_left, new_right) in [
                ("traded", &to_left, &to_right),
                ("left twice", left, left),
                ("right twice", right, right),
            ] {
                let context = format!("{format:?}: {what}, pages {left_id} and {right_id}");
                let encode = |own_ref: PageRef, entries: &[(DbKey, Vec<u8>)]| {
                    let entries: Vec<_> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                    encode_leaf(format, own_ref, &entries)
                };
                let (Some(new_left), Some(new_right)) =
                    (encode(*left_ref, new_left), encode(*right_ref, new_right))
                else {
                    continue;
                };
                let copy = Arc::new(store.crash_drop_all_unsynced());
                for (id, data) in [(left_id, &new_left), (right_id, &new_right)] {
                    copy.write_pages(&[WritePage { id: *id, data }]).unwrap();
                }
                copy.sync_data().unwrap();
                let damaged = Database::open(copy, config()).unwrap();
                let damaged = damaged.begin_read(At::Head).unwrap();

                // From the start, and from every row in the two leaves.
                let mut reads = vec![(None, H256([0; 32]))];
                for (key, _) in left.iter().chain(right) {
                    if !matches!(key.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                        continue;
                    }
                    let account = AccountHash(key.path.prefix_h256().unwrap());
                    if key.tag == KeyTag::FlatAccount {
                        reads.push((None, account.0));
                    } else if key.tag == KeyTag::FlatStorage {
                        let slot = key.path.slice(64, 128).prefix_h256().unwrap();
                        reads.extend([(Some(account), H256([0; 32])), (Some(account), slot)]);
                    }
                }
                let mut errors = 0;
                for (owner, first) in reads {
                    match keys_from(&damaged, owner, first) {
                        Ok(keys) => {
                            let expected = keys_from(&intact, owner, first).unwrap();
                            assert!(keys == expected, "{context}: {owner:?} from {first:?}");
                        }
                        Err(_) => errors += 1,
                    }
                }
                assert!(errors > 0, "{context}: no read noticed");
                damages += 1;
                refused += errors;
            }
        }
        assert!(damages >= 20, "{format:?}: {damages} damaged databases");
        assert!(refused > damages, "{format:?}");
    });
}

/// `commit_block` can publish rows without trie nodes under a state root it repeats from its
/// parent, so the root alone does not show that rows and anchors disagree.
#[test]
fn rows_committed_under_a_repeated_state_root_are_refused() {
    // Format v6 rejects `commit_block` itself.
    for format in [Format::V2, Format::V3, Format::V4, Format::V5] {
        let mut b = Builder::new(format);
        let owner = acct("repeat-owner", 0);
        let slots: Vec<SlotHash> = (0..90).map(|i| slot("repeat", i)).collect();
        let others: Vec<AccountHash> = (0..200).map(|i| acct("repeat-other", i)).collect();
        let accounts = others.iter().map(|&a| (a, Some(state(3))));
        let head = b.commit(
            accounts.chain([(owner, Some(state(1)))]).collect(),
            vec![(owner, writes(&slots, 0))],
            vec![],
        );
        b.checkpoint(head);
        let intact = b.db.begin_read(At::Head).unwrap();
        let expected = |account, slots: &[SlotHash]| intact.get_proof_v2(account, slots).unwrap();

        // Another account changes, then one slot of `owner`. Neither block says so in its root.
        let repeat = |number: u64, parent: BlockId| BlockId {
            number,
            hash: hash("repeat-block", number),
            state_root: parent.state_root,
        };
        let b2 = repeat(2, head);
        b.db.commit_block(StateDiff {
            parent: head,
            block: b2,
            state_updates: vec![PathUpdate::FlatAccount {
                account: others[0],
                state: Some(state(77)),
            }],
            storage_updates: vec![],
            wiped_storages: vec![],
        })
        .unwrap();
        b.db.commit_block(StateDiff {
            parent: b2,
            block: repeat(3, b2),
            state_updates: vec![],
            storage_updates: vec![(
                owner,
                vec![PathUpdate::FlatStorage {
                    slot: slots[5],
                    value: Some(U256::from_u64(0xdead)),
                }],
            )],
            wiped_storages: vec![],
        })
        .unwrap();

        for durable in [false, true] {
            if durable {
                b.checkpoint(b.db.head_block());
            }
            let snap = b.db.begin_read(At::Head).unwrap();
            assert_eq!(snap.state_root(), intact.state_root());
            assert_eq!(snap.account(others[0]).unwrap().unwrap().nonce, 77);
            // The anchors still commit to the state root, so preparing succeeds.
            let prepared = snap.prepare_proofs_v2().unwrap();
            let refused = |account: AccountHash, slots: &[SlotHash]| {
                for proof in [
                    snap.get_proof_v2(account, slots),
                    prepared.prove_account(account, slots),
                    prepared
                        .prove_many(&[(account, slots)])
                        .map(|mut proofs| proofs.remove(0)),
                ] {
                    assert!(
                        matches!(proof, Err(DbError::Codec(_) | DbError::Diff(_))),
                        "{format:?}, durable={durable}: {proof:?}"
                    );
                }
            };
            refused(others[0], &[]);
            refused(owner, &[slots[5]]);
            refused(owner, &[slots[7], slots[5], slots[7]]);
            // What did not change is still proven, with the same bytes.
            let mut proven = 0;
            for &account in &others[1..] {
                if let Ok(proof) = snap.get_proof_v2(account, &[]) {
                    assert_eq!(proof, expected(account, &[]));
                    assert_eq!(prepared.prove_account(account, &[]).unwrap(), proof);
                    proven += 1;
                }
            }
            assert!(proven > 100, "{format:?}: only {proven} accounts proven");
            assert_eq!(
                prepared.prove_account(owner, &[]).unwrap(),
                expected(owner, &[])
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

const RUNS: usize = 31;

fn stats(mut samples: Vec<Duration>) -> (f64, f64) {
    samples.sort();
    let us: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e6).collect();
    let median = us[us.len() / 2];
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    let var = us.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (us.len() - 1) as f64;
    (median, var.sqrt())
}

fn time(mut f: impl FnMut()) -> (f64, f64) {
    f();
    let samples = (0..RUNS)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .collect();
    stats(samples)
}

struct BenchWorld {
    _db: Database,
    snap: ReadSnapshot,
    accounts: Vec<AccountHash>,
    contract: AccountHash,
    slots: Vec<SlotHash>,
}

fn bench_world() -> BenchWorld {
    let mut b = Builder::new(Format::V6);
    let all: Vec<AccountHash> = (0..40_000).map(|i| acct("bench", i)).collect();
    let contract = acct("bench-contract", 0);
    let universe: Vec<SlotHash> = (0..8_000).map(|i| slot("bench-slot", i)).collect();
    let mut accounts: Vec<(AccountHash, Option<AccountState>)> = all
        .iter()
        .enumerate()
        .map(|(i, &a)| (a, Some(state(i as u64))))
        .collect();
    accounts.push((contract, Some(state(1))));
    let head = b.commit(accounts, vec![(contract, writes(&universe, 0))], vec![]);
    b.checkpoint(head);
    // Three overlay blocks so state anchors differ from the durable cache.
    for block in 0..3u64 {
        let accounts = all
            .iter()
            .skip(block as usize)
            .step_by(80)
            .map(|&a| (a, Some(state(100_000 + block))))
            .collect();
        let slots = writes(
            &universe[(block as usize * 100)..(block as usize * 100 + 100)],
            50_000,
        );
        b.commit(accounts, vec![(contract, slots)], vec![]);
    }
    let snap = b.db.begin_read(At::Head).unwrap();
    BenchWorld {
        _db: b.db,
        snap,
        accounts: all.iter().step_by(200).copied().take(200).collect(),
        contract,
        slots: universe.iter().step_by(97).copied().take(64).collect(),
    }
}

#[test]
#[ignore = "timing report; run with --ignored --nocapture in release mode"]
fn proof_timing_report() {
    let w = bench_world();
    let threads = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(8);
    let serial = time(|| {
        for &a in &w.accounts {
            std::hint::black_box(w.snap.get_proof_v2(a, &[]).unwrap());
        }
    });
    let prepared_serial = time(|| {
        let prepared = w.snap.prepare_proofs_v2().unwrap();
        for &a in &w.accounts {
            std::hint::black_box(prepared.prove_account(a, &[]).unwrap());
        }
    });
    let prepared_parallel = time(|| {
        let prepared = w.snap.prepare_proofs_v2().unwrap();
        let chunk = w.accounts.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for part in w.accounts.chunks(chunk) {
                let prepared = &prepared;
                scope.spawn(move || {
                    for &a in part {
                        std::hint::black_box(prepared.prove_account(a, &[]).unwrap());
                    }
                });
            }
        });
    });
    let storage = time(|| {
        std::hint::black_box(w.snap.get_proof_v2(w.contract, &w.slots).unwrap());
    });
    let storage_one_by_one = time(|| {
        for &s in &w.slots {
            std::hint::black_box(w.snap.get_proof_v2(w.contract, &[s]).unwrap());
        }
    });
    let prepared = w.snap.prepare_proofs_v2().unwrap();
    let storage_prepared = time(|| {
        std::hint::black_box(prepared.prove_account(w.contract, &w.slots).unwrap());
    });
    println!("| case | median us | stddev us |");
    println!("|---|---|---|");
    let row = |name: &str, (median, stddev): (f64, f64)| {
        println!("| {name} | {median:.0} | {stddev:.0} |");
    };
    row("200 accounts, get_proof_v2 serial", serial);
    row("200 accounts, prepare + prove serial", prepared_serial);
    row(
        &format!("200 accounts, prepare + prove on {threads} threads"),
        prepared_parallel,
    );
    row("64 slots, get_proof_v2", storage);
    row(
        "64 slots, 64 single-slot get_proof_v2 calls",
        storage_one_by_one,
    );
    row("64 slots, prepared prove_account", storage_prepared);
}
