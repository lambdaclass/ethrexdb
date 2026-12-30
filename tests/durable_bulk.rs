//! A bulk session whose finished shards survive the end of its process: `V6ShardedBulkSession::reopen`.
//!
//! The owner of a session deletes the source of a shard once its record is stored. So whatever happens
//! after that, a power cut included, the shard must still be there, with the same rows.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ethrexdb::{
    AccountHash, AccountState, AlignedPage, AnchorDensity, BulkConfig, BulkError, Config, Database,
    EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, IoError, IoStatsSnapshot, PAGE_SIZE, PageId, PageStore,
    ReadBatch, SHARD_RANGES_16, SlotHash, U256, V6ShardedBulkSession, WritePage, keccak256,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

type Shard = BTreeMap<AccountHash, (AccountState, BTreeMap<SlotHash, U256>)>;

/// Pages in memory. A power cut keeps any part of what was written since the last sync.
#[derive(Default)]
struct PowerCutStore {
    id: u64,
    synced: Mutex<HashMap<PageId, Arc<AlignedPage>>>,
    written: Mutex<HashMap<PageId, Arc<AlignedPage>>>,
    pages: AtomicU64,
    fail_next_sync: AtomicBool,
}

impl PowerCutStore {
    fn new(pages: HashMap<PageId, Arc<AlignedPage>>) -> Arc<Self> {
        static ID: AtomicU64 = AtomicU64::new(1 << 40);
        Arc::new(Self {
            id: ID.fetch_add(1, Ordering::Relaxed),
            pages: AtomicU64::new(pages.keys().max().map_or(0, |last| last + 1)),
            synced: Mutex::new(pages),
            written: Mutex::default(),
            fail_next_sync: AtomicBool::new(false),
        })
    }

    fn cut(&self, rng: &mut StdRng) -> Arc<Self> {
        let mut pages = self.synced.lock().unwrap().clone();
        let written = self.written.lock().unwrap();
        let kept = [0.0, 0.5, 0.95, 1.0][rng.gen_range(0..4)];
        for (id, page) in written.iter() {
            if rng.gen_bool(kept) {
                let mut page = AlignedPage(page.0);
                if rng.gen_bool(0.1) {
                    page.0[rng.gen_range(0..PAGE_SIZE / 512) * 512..].fill(0); // torn
                }
                pages.insert(*id, Arc::new(page));
            }
        }
        Self::new(pages)
    }
}

impl PageStore for PowerCutStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        let (written, synced) = (self.written.lock().unwrap(), self.synced.lock().unwrap());
        let outcomes = ids
            .iter()
            .map(|id| {
                let page = written.get(id).or_else(|| synced.get(id));
                page.cloned().ok_or(IoError::UnexpectedEof { page_id: *id, got: 0 })
            })
            .collect();
        Ok(ReadBatch { outcomes })
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        let mut written = self.written.lock().unwrap();
        for page in pages {
            written.insert(page.id, Arc::new(AlignedPage(page.data.0)));
            self.pages.fetch_max(page.id + 1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        if self.fail_next_sync.swap(false, Ordering::Relaxed) {
            return Err(IoError::Injected("write back".to_string()));
        }
        let written = std::mem::take(&mut *self.written.lock().unwrap());
        self.synced.lock().unwrap().extend(written);
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        self.pages.fetch_max(pages, Ordering::Relaxed);
        Ok(())
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        Ok(self.pages.load(Ordering::Relaxed) * PAGE_SIZE as u64)
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        self.pages.store(pages, Ordering::Relaxed);
        Ok(())
    }

    fn instance_id(&self) -> u64 {
        self.id
    }

    fn stats(&self) -> IoStatsSnapshot {
        IoStatsSnapshot::default()
    }

    fn reset_stats(&self) {}
}

fn bulk_config(density: AnchorDensity) -> BulkConfig {
    let mut config = BulkConfig::default().with_workers(4);
    config.anchor_density = density;
    config
}

fn config() -> Config {
    Config::default().cache_bytes(1 << 20)
}

fn open(
    store: Arc<dyn PageStore>,
    density: AnchorDensity,
    records: &[Vec<u8>],
) -> Result<V6ShardedBulkSession, ethrexdb::DbError> {
    let budget = 1 << 20;
    V6ShardedBulkSession::reopen(
        store,
        config(),
        bulk_config(density),
        &SHARD_RANGES_16,
        budget,
        budget,
        records,
    )
}

fn random_hash(rng: &mut StdRng, first: u8) -> H256 {
    let mut hash: [u8; 32] = rng.r#gen();
    hash[0] = first;
    H256(hash)
}

fn random_shard(rng: &mut StdRng, shard: usize) -> Shard {
    let accounts = [0, 1, 3, 40, 300][rng.gen_range(0..5)];
    (0..accounts)
        .map(|_| {
            let first = (shard as u8) << 4 | rng.gen_range(0..16);
            let slots = [0, 0, 1, 2, 30, 700][rng.gen_range(0..6)];
            let slots = (0..slots).map(|_| {
                let first = rng.r#gen();
                (SlotHash(random_hash(rng, first)), U256::from_u64(rng.gen_range(1..1 << 40)))
            });
            let slots: BTreeMap<_, _> = slots.collect();
            let state = AccountState {
                nonce: rng.gen_range(0..5),
                balance: U256::from_u64(rng.r#gen()),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            (AccountHash(random_hash(rng, first)), (state, slots))
        })
        .collect()
}

fn build(session: &V6ShardedBulkSession, idx: usize, shard: &Shard) {
    session
        .build_and_verify_shard(
            idx,
            shard.iter().map(|(account, (state, _))| Ok::<_, BulkError>((*account, *state))),
            |account| {
                let slots = shard[&account].1.iter().map(|(slot, value)| Ok((*slot, *value)));
                Ok::<_, BulkError>(slots.collect::<Vec<Result<_, BulkError>>>().into_iter())
            },
        )
        .expect("build");
}

fn rows(shard: &Shard) -> Vec<(AccountHash, SlotHash, U256)> {
    shard
        .iter()
        .flat_map(|(account, (_, slots))| slots.iter().map(|(slot, value)| (*account, *slot, *value)))
        .collect()
}

fn assert_shard(session: &V6ShardedBulkSession, idx: usize, shard: &Shard, rng: &mut StdRng) {
    let reader = session.shard_reader(idx).expect("built");
    let rows = rows(shard);
    let first = H256([(idx as u8) << 4; 32]);
    let mut start = first;
    start.0[1..].fill(0);
    let read = |account, slot| -> Vec<_> {
        reader.slots_from(account, slot).collect::<Result<_, _>>().expect("read")
    };
    assert_eq!(read(AccountHash(start), SlotHash(H256([0; 32]))), rows);
    let accounts: Vec<_> = reader.accounts().collect::<Result<_, _>>().expect("accounts");
    assert_eq!(accounts.len(), shard.len());
    for ((account, state), (expected, (built, slots))) in accounts.iter().zip(shard) {
        assert_eq!(account, expected);
        assert_eq!((state.nonce, state.balance), (built.nonce, built.balance));
        assert_eq!(state.storage_root == EMPTY_TRIE_HASH, slots.is_empty());
    }
    for _ in 0..5 {
        let (account, slot) = if rows.is_empty() || rng.gen_bool(0.3) {
            (AccountHash(random_hash(rng, first.0[0])), SlotHash(random_hash(rng, 0x80)))
        } else {
            let (account, slot, _) = rows[rng.gen_range(0..rows.len())];
            (account, slot)
        };
        let from = rows.partition_point(|(a, s, _)| (*a, *s) < (account, slot));
        assert_eq!(read(account, slot), rows[from..]);
    }
}

type Entries = Vec<(String, Vec<u8>)>;

/// All rows of a database, and the pages of its file.
fn trees(db: &Database) -> (Entries, u64) {
    let mut entries = Vec::new();
    for merkle in [false, true] {
        let push = |key: ethrexdb::DbKey, value: &[u8]| {
            entries.push((format!("{key:?}"), value.to_vec()));
            Ok(())
        };
        if merkle {
            db.visit_durable_merkle_entries_streaming(push).unwrap();
        } else {
            db.visit_durable_entries_streaming(push).unwrap();
        }
    }
    let (audit, _) = db.audit_allocator_and_stats().expect("audit");
    assert_eq!(
        audit.next_id,
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages + 2
    );
    (entries, audit.next_id)
}

/// Builds, stores records and frees pages in random order, and cuts the power at any point.
#[test]
fn recorded_shards_survive_a_power_cut_at_any_point() {
    let seeds = std::env::var("SEEDS").map_or(12, |seeds| seeds.parse().unwrap());
    for seed in 0..seeds {
        let rng = &mut StdRng::seed_from_u64(seed);
        let density = [AnchorDensity::Dense, AnchorDensity::Sparse][seed as usize % 2];
        let mut store = PowerCutStore::new(HashMap::new());
        let mut session = open(store.clone(), density, &[]).unwrap();
        // What the owner has stored durably, and what is built only.
        let mut stored: BTreeMap<usize, (Vec<u8>, Shard)> = BTreeMap::new();
        let mut built: BTreeMap<usize, Shard> = BTreeMap::new();
        let mut cuts = 0;
        for _ in 0..60 {
            let idx = rng.gen_range(0..16);
            let cut_after = if rng.gen_bool(0.3) { rng.gen_range(0..4) } else { 9 };
            'step: {
                let shard = random_shard(rng, idx);
                // Of an older version, over the time in which its pages are given to other shards.
                let old = built.get(&idx).cloned().zip(session.shard_reader(idx));
                build(&session, idx, &shard);
                built.insert(idx, shard.clone());
                if cut_after == 0 {
                    break 'step;
                }
                session.sync().unwrap();
                if cut_after == 1 {
                    break 'step;
                }
                let record = session.shard_record(idx).unwrap().unwrap();
                stored.insert(idx, (record, shard));
                if cut_after == 2 {
                    break 'step;
                }
                session.release_superseded(idx);
                if let Some((old, reader)) = old {
                    let other = (idx + 1) % 16;
                    let shard = random_shard(rng, other);
                    build(&session, other, &shard);
                    built.insert(other, shard);
                    let start = AccountHash(H256([0; 32]));
                    let read: Vec<_> = reader
                        .slots_from(start, SlotHash(H256([0; 32])))
                        .collect::<Result<_, _>>()
                        .unwrap();
                    assert_eq!(read, rows(&old), "a reader keeps its version");
                }
            }
            if cut_after < 9 {
                cuts += 1;
                store = store.cut(rng);
                let records: Vec<_> = stored.values().map(|(record, _)| record.clone()).collect();
                session = open(store.clone(), density, &records).expect("reopen");
                built = stored.iter().map(|(idx, (_, shard))| (*idx, shard.clone())).collect();
                assert_eq!(session.completed_shards(), stored.len());
            }
            for (idx, shard) in &built {
                assert_shard(&session, *idx, shard, rng);
            }
        }
        assert!(cuts > 5);
        for idx in 0..16 {
            built.entry(idx).or_insert_with(|| {
                let shard = random_shard(rng, idx);
                build(&session, idx, &shard);
                shard
            });
        }
        // The same database as one built without interruption.
        let fresh = open(PowerCutStore::new(HashMap::new()), density, &[]).unwrap();
        for (idx, shard) in &built {
            build(&fresh, *idx, shard);
        }
        let hash = keccak256(b"block");
        let (fresh, _, root) = fresh.finish(7, hash, None).unwrap();
        let (db, _, same_root) = session.finish(7, hash, Some(root)).unwrap();
        assert_eq!(root, same_root);
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), root);
        let ((entries, pages), (fresh_entries, fresh_pages)) = (trees(&db), trees(&fresh));
        assert_eq!(entries, fresh_entries);
        eprintln!("seed {seed}: {cuts} power cuts, {pages} pages, {fresh_pages} in a fresh file");
        db.shutdown().unwrap();
        drop(db);
        let db = Database::open(store.cut(rng), config()).expect("open after a last power cut");
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), root);
    }
}

/// Healing may have every shard built again a few times. The file must not grow with it.
#[test]
fn rebuilt_shards_use_the_pages_of_earlier_ones() {
    let rng = &mut StdRng::seed_from_u64(1);
    let store = PowerCutStore::new(HashMap::new());
    let session = open(store.clone(), AnchorDensity::Sparse, &[]).unwrap();
    let mut shards: Vec<Shard> = (0..16)
        .map(|idx| {
            let mut shard = random_shard(rng, idx);
            while shard.len() < 300 {
                shard = random_shard(rng, idx);
            }
            shard
        })
        .collect();
    let mut sizes = Vec::new();
    for _ in 0..6 {
        for (idx, shard) in shards.iter_mut().enumerate() {
            for (state, slots) in shard.values_mut() {
                state.nonce += 1;
                slots.values_mut().take(1).for_each(|value| *value = U256::from_u64(state.nonce));
            }
            build(&session, idx, shard);
            session.sync().unwrap();
            session.release_superseded(idx);
        }
        sizes.push(store.len_bytes().unwrap());
    }
    eprintln!("bytes after each round: {sizes:?}");
    assert!(sizes[5] < sizes[0] * 5 / 4, "{sizes:?}");
}

#[test]
fn damaged_or_foreign_sessions_are_refused() {
    let rng = &mut StdRng::seed_from_u64(2);
    let density = AnchorDensity::Sparse;
    let store = PowerCutStore::new(HashMap::new());
    let session = open(store.clone(), density, &[]).unwrap();
    let mut records = Vec::new();
    for idx in 0..3 {
        let mut shard = random_shard(rng, idx);
        while rows(&shard).len() < 500 {
            shard = random_shard(rng, idx);
        }
        build(&session, idx, &shard);
        records.push(session.shard_record(idx).unwrap().unwrap());
    }
    assert!(session.shard_record(3).unwrap().is_none());
    session.sync().unwrap();
    drop(session);
    let pages = store.synced.lock().unwrap().clone();
    let refused = |pages: &HashMap<_, _>, density, records: &[Vec<u8>]| {
        assert!(open(PowerCutStore::new(pages.clone()), density, records).is_err());
    };
    open(PowerCutStore::new(pages.clone()), density, &records).expect("undamaged");
    refused(&pages, AnchorDensity::Dense, &records);
    refused(&pages, density, &[records[0].clone(), records[0].clone()]);
    refused(&HashMap::new(), density, &records);
    for _ in 0..200 {
        let mut damaged = records.clone();
        let record = &mut damaged[rng.gen_range(0..3)];
        if rng.gen_bool(0.2) {
            record.truncate(rng.gen_range(0..record.len()));
        } else {
            let at = rng.gen_range(0..record.len());
            record[at] ^= 1 << rng.gen_range(0..8);
        }
        refused(&pages, density, &damaged);
    }
    // Every page of a shard counts.
    let mut ids: Vec<PageId> = pages.keys().copied().collect();
    ids.sort_unstable();
    for _ in 0..100 {
        let id = ids[rng.gen_range(0..ids.len())];
        let mut damaged = pages.clone();
        let mut page = AlignedPage(damaged[&id].0);
        page.0[rng.gen_range(0..PAGE_SIZE)] ^= 0x10;
        damaged.insert(id, Arc::new(page));
        refused(&damaged, density, &records);
    }
}

/// A failed write is reported to one caller only, but concerns the shards of all.
#[test]
fn no_sync_succeeds_after_one_has_failed() {
    let rng = &mut StdRng::seed_from_u64(3);
    let store = PowerCutStore::new(HashMap::new());
    let session = open(store.clone(), AnchorDensity::Sparse, &[]).unwrap();
    for idx in 0..16 {
        build(&session, idx, &random_shard(rng, idx));
    }
    session.sync().unwrap();
    store.fail_next_sync.store(true, Ordering::Relaxed);
    let failed: usize = std::thread::scope(|scope| {
        let syncs: Vec<_> = (0..8).map(|_| scope.spawn(|| session.sync().is_err())).collect();
        syncs.into_iter().map(|sync| usize::from(sync.join().unwrap())).sum()
    });
    // Those before the failure are fine, and all after it have to fail.
    assert!(failed >= 1);
    assert!(session.sync().is_err());
    let err = session.finish(1, keccak256(b"block"), None).err().expect("not durable");
    assert!(!ethrexdb::is_damage(&err));
}

/// A database writes to the pages that a reader of the session would still read.
#[test]
fn a_reader_keeps_the_session_from_being_finished_or_opened_again() {
    let rng = &mut StdRng::seed_from_u64(4);
    for replaced in [false, true] {
        let store = PowerCutStore::new(HashMap::new());
        let session = open(store.clone(), AnchorDensity::Dense, &[]).unwrap();
        for idx in 0..16 {
            build(&session, idx, &random_shard(rng, idx));
        }
        let reader = session.shard_reader(5).unwrap();
        if replaced {
            build(&session, 5, &random_shard(rng, 5));
            session.release_superseded(5);
        }
        assert!(session.finish(1, keccak256(b"block"), None).is_err());
        let err = open(store.clone(), AnchorDensity::Dense, &[]).err().expect("in use");
        assert!(!ethrexdb::is_damage(&err), "{err}");
        drop(reader);
        open(store, AnchorDensity::Dense, &[]).unwrap();
    }
}

#[test]
fn pages_that_no_record_has_can_be_given_back() {
    let rng = &mut StdRng::seed_from_u64(5);
    let store = PowerCutStore::new(HashMap::new());
    let session = open(store.clone(), AnchorDensity::Sparse, &[]).unwrap();
    let shards: Vec<Shard> = (0..16).map(|idx| random_shard(rng, idx)).collect();
    let mut records = Vec::new();
    for (idx, shard) in shards.iter().enumerate() {
        build(&session, idx, shard);
        if idx % 3 == 1 {
            records.push(session.shard_record(idx).unwrap().unwrap());
        }
    }
    session.sync().unwrap();
    drop(session);
    let mut pages = store.synced.lock().unwrap().clone();
    let before = pages.len();
    let (unused, end) = ethrexdb::unused_pages_of_records(&records).unwrap();
    pages.retain(|id, _| *id < end && !unused.iter().any(|(first, n)| (*first..first + n).contains(id)));
    assert!(pages.len() < before / 2);
    let session = open(PowerCutStore::new(pages), AnchorDensity::Sparse, &records).unwrap();
    for idx in (0..16).filter(|idx| idx % 3 == 1) {
        assert_shard(&session, idx, &shards[idx], rng);
    }
    assert_eq!(ethrexdb::unused_pages_of_records(&[]).unwrap(), (Vec::new(), 2));
}
