#![forbid(unsafe_code)]

//! Proof parity across formats, historical snapshots and storage shapes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ethrexdb::codec::rlp_encode_u256;
use ethrexdb::{
    AccountHash, AccountProofV2, AccountState, At, BlockId, Config, Database, EMPTY_TRIE_HASH,
    EthrexStateStore, FaultInjectingMemoryStore, FlatBlockUpdate, H256, NibblePath, ReadSnapshot,
    SlotHash, U256, keccak256, verify_mpt_proof,
};

type Writes = Vec<(SlotHash, Option<U256>)>;
type Request = (AccountHash, Vec<SlotHash>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    V2,
    V6,
}

fn config() -> Config {
    Config::default()
        .cache_bytes(16 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

fn create(format: Format) -> (Database, Arc<FaultInjectingMemoryStore>) {
    let store = Arc::new(FaultInjectingMemoryStore::new());
    let db = match format {
        Format::V2 => Database::create_v2(store.clone(), config(), BlockId::default()),
        Format::V6 => Database::create_v6(store.clone(), config(), BlockId::default()),
    }
    .unwrap();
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
        let (db, store) = create(format);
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

/// Proof bytes recorded before any proof path refactor. A change here means proofs changed.
const DIGEST_V2: &str = "4c04b35bf0a84621a019868e7c23e02a60718f95a28c306d60a699d3b6b1b858";
const DIGEST_V6: &str = "4c04b35bf0a84621a019868e7c23e02a60718f95a28c306d60a699d3b6b1b858";

fn hex(h: &H256) -> String {
    h.0.iter().map(|b| format!("{b:02x}")).collect()
}

fn worlds(format: Format) -> Vec<World> {
    let mut worlds = vec![build_world(format), reopened_world(format)];
    worlds.extend(sparse_worlds(format));
    worlds
}

fn check_digest(format: Format, expected: &str) {
    let got = hex(&digest_worlds(&worlds(format)));
    println!("{format:?} proof digest: {got}");
    if !expected.is_empty() {
        assert_eq!(got, expected, "{format:?} proof bytes changed");
    }
}

#[test]
fn proofs_match_recorded_bytes_v2() {
    check_digest(Format::V2, DIGEST_V2);
}

#[test]
fn proofs_match_recorded_bytes_v6() {
    check_digest(Format::V6, DIGEST_V6);
}

/// Prepared proofs equal `get_proof_v2` byte for byte, one by one and in batches, and
/// reproduce the recorded digest.
fn check_prepared(format: Format, expected: &str) {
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
    assert_eq!(got, expected, "{format:?} prepared proof bytes changed");
}

#[test]
fn prepared_proofs_match_get_proof_v2() {
    check_prepared(Format::V2, DIGEST_V2);
}

#[test]
fn prepared_proofs_match_get_proof_v6() {
    check_prepared(Format::V6, DIGEST_V6);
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
