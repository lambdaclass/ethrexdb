#![forbid(unsafe_code)]

//! Files with few Merkle anchors have the same roots and proofs as others, keep their setting for
//! good, and are refused by builds that do not know it.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use ethrexdb::codec::rlp_encode_u256;
use ethrexdb::io::WritePage;
use ethrexdb::io::posix::PosixFileStore;
use ethrexdb::page::{
    FORMAT_MAJOR_V5, FORMAT_MAJOR_V6, ROOT_FEATURE_V6_SPARSE_ANCHORS, ROOT_FEATURES_V6_ALL,
    RootPage, page_crc32c,
};
use ethrexdb::sim::{SimRng, VoprConfig, oracle_state_root, run_vopr_seed_v6_sparse};
use ethrexdb::{
    AccountHash, AccountState, AlignedPage, AnchorDensity, At, BlockId, BulkConfig, BulkError, Config, Database,
    FaultInjectingMemoryStore, FlatBlockUpdate, NibblePath, PageError, PageStore, SlotHash, U256,
    V6ShardedBulkSession, keccak256, verify_mpt_proof,
};

const DENSITIES: [AnchorDensity; 2] = [AnchorDensity::Dense, AnchorDensity::Sparse];

fn config() -> Config {
    Config::default()
        .cache_bytes(8 << 20)
        .row_cache_bytes(1 << 20)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}

/// Hashes that share their first two bytes, so that many of them are under one anchor.
fn hash(group: u8, i: u64) -> ethrexdb::H256 {
    let mut hash = keccak256(&[&[group][..], &i.to_be_bytes()].concat());
    hash.0[..2].copy_from_slice(&[0x31, group]);
    hash
}

type Slots = BTreeMap<SlotHash, U256>;

#[derive(Clone, Default)]
struct World {
    accounts: BTreeMap<AccountHash, AccountState>,
    storage: BTreeMap<AccountHash, Slots>,
}

impl World {
    fn root(&self) -> ethrexdb::H256 {
        oracle_state_root(&self.accounts, &self.storage)
    }

    /// Bring a group of accounts, or the slots of the contract, to `count` rows.
    fn resize(&mut self, update: &mut FlatBlockUpdate, group: u8, count: u64, rng: &mut SimRng) {
        for i in 0..200 {
            let account = AccountHash(hash(group, i));
            if i >= count {
                if self.accounts.remove(&account).is_some() {
                    self.storage.remove(&account);
                    update.accounts.push((account, None));
                }
            } else if !self.accounts.contains_key(&account) || rng.gen_bool(1, 8) {
                let state = AccountState {
                    nonce: rng.next_u64(),
                    ..Default::default()
                };
                self.accounts.insert(account, state);
                update.accounts.push((account, Some(state)));
            }
        }
    }

    fn resize_storage(
        &mut self,
        update: &mut FlatBlockUpdate,
        owner: AccountHash,
        count: u64,
        rng: &mut SimRng,
    ) {
        if let Entry::Vacant(entry) = self.accounts.entry(owner) {
            let state = AccountState {
                nonce: 1,
                ..Default::default()
            };
            entry.insert(state);
            update.accounts.push((owner, Some(state)));
        }
        let slots = self.storage.entry(owner).or_default();
        let mut writes = Vec::new();
        for i in 0..200 {
            let slot = SlotHash(hash(7, i));
            if i >= count {
                if slots.remove(&slot).is_some() {
                    writes.push((slot, None));
                }
            } else if !slots.contains_key(&slot) || rng.gen_bool(1, 8) {
                let value = U256::from_u64(rng.next_u64() | 1);
                slots.insert(slot, value);
                writes.push((slot, Some(value)));
            }
        }
        writes.sort_unstable_by_key(|(slot, _)| *slot);
        update.storage.push((owner, writes));
        if slots.is_empty() {
            self.storage.remove(&owner);
        }
    }
}

fn owner() -> AccountHash {
    AccountHash(keccak256(b"contract"))
}

fn check(db: &Database, world: &World, context: &str) {
    let root = world.root();
    assert_eq!(db.state_root(), root, "{context}");
    let view = db.begin_read(At::Head).unwrap();
    let probes: Vec<_> = [0, 15, 16, 17, 19, 20, 21, 63, 64, 65, 199]
        .map(|i| SlotHash(hash(7, i)))
        .to_vec();
    let accounts = [1, 2].into_iter().flat_map(|group| {
        [0, 16, 17, 64, 65, 199].map(|i| AccountHash(hash(group, i)))
    });
    for account in accounts.chain([owner()]) {
        let proof = view.get_proof_v6(account, &probes).unwrap();
        let path = NibblePath::from_account(account);
        let value = verify_mpt_proof(root, &path, &proof.account_proof).unwrap();
        assert_eq!(value.is_some(), world.accounts.contains_key(&account), "{context}");
        let Some(state) = proof.state else { continue };
        assert_eq!(value, Some(state.encode_rlp()), "{context}");
        let slots = world.storage.get(&account);
        for proof in proof.storage_proofs {
            let expected = slots.and_then(|slots| slots.get(&proof.slot)).map(|value| {
                let mut rlp = Vec::new();
                rlp_encode_u256(value, &mut rlp);
                rlp
            });
            let path = NibblePath::from_h256(&proof.slot.0);
            let found = verify_mpt_proof(state.storage_root, &path, &proof.proof).unwrap();
            assert_eq!(found, expected, "{context}");
        }
    }
}

/// Groups of rows grow and shrink across both thresholds of both settings, on one and on several
/// blocks at once, through checkpoints and restarts.
#[test]
fn roots_and_proofs_do_not_depend_on_the_density() {
    let sizes = [0, 1, 2, 15, 16, 17, 20, 21, 40, 63, 64, 65, 90, 200];
    let mut entries = Vec::new();
    for density in DENSITIES {
        let mut rng = SimRng::new(0x5eed);
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let create = Database::create_v6_with_anchor_density;
        let mut db = create(store.clone(), config(), BlockId::default(), density).unwrap();
        let mut world = World::default();
        for step in 0..120 {
            let context = format!("{density:?}, step {step}");
            let parent = db.head_block();
            let mut update = FlatBlockUpdate {
                parent,
                block_number: parent.number + 1,
                block_hash: keccak256(&[parent.hash.0, [step as u8; 32]].concat()),
                accounts: Vec::new(),
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            };
            for group in [1, 2] {
                if rng.gen_bool(1, 2) {
                    let size = sizes[rng.gen_range(sizes.len())];
                    world.resize(&mut update, group, size, &mut rng);
                }
            }
            let size = sizes[rng.gen_range(sizes.len())];
            world.resize_storage(&mut update, owner(), size, &mut rng);
            update.accounts.sort_unstable_by_key(|(account, _)| *account);
            db.commit_flat_v2(update).unwrap();
            check(&db, &world, &context);
            if step % 3 == 2 {
                db.checkpoint_through(db.head_block().hash).unwrap();
                assert_eq!(db.verify_inline_merkle_v2().unwrap(), world.root());
                check(&db, &world, &context);
            }
            if step % 12 == 11 {
                db.shutdown().unwrap();
                drop(db);
                db = Database::open(store.clone(), config()).unwrap();
                assert_eq!(db.anchor_density(), density);
                check(&db, &world, &context);
            }
        }
        entries.push(world.root());
        db.scrub_all_pages().unwrap();
        db.audit_allocator().unwrap();
    }
    assert_eq!(entries[0], entries[1]);
}

/// Every way to make a file from sorted rows, and a copy of one, says which setting it has.
#[test]
fn bulk_loads_migrations_and_snapshots_keep_the_density() {
    let dir = tempfile::tempdir().unwrap();
    let mut world = World::default();
    let mut rng = SimRng::new(7);
    let mut update = FlatBlockUpdate {
        parent: BlockId::default(),
        block_number: 1,
        block_hash: keccak256(b"1"),
        accounts: Vec::new(),
        storage: Vec::new(),
        wiped_storages: Vec::new(),
    };
    for group in 0..40 {
        world.resize(&mut update, group, u64::from(group) * 3, &mut rng);
        let account = AccountHash(hash(group, 0));
        world.resize_storage(&mut update, account, u64::from(group) * 4 % 97, &mut rng);
    }
    let root = world.root();
    let rows = || {
        world.accounts.iter().map(|(&account, &state)| {
            let slots = world.storage.get(&account).cloned().unwrap_or_default();
            Ok::<_, BulkError>((account, state, slots.into_iter().collect::<Vec<_>>()))
        })
    };
    let mut entries = BTreeMap::new();
    for density in DENSITIES {
        let name = |what: &str| dir.path().join(format!("{density:?}-{what}"));
        let bulk = BulkConfig::default().with_anchor_density(density);
        let create = |what: &str| -> Arc<dyn PageStore> {
            Arc::new(PosixFileStore::create_new(name(what)).unwrap())
        };
        let hash = keccak256(b"block");
        let (whole, _, whole_root) =
            Database::bulk_load_v6_streaming(create("whole"), config(), 9, hash, bulk, rows())
                .unwrap();
        let accounts = || rows().map(|row| row.map(|(account, state, _)| (account, state)));
        let slots_of = |account: AccountHash| {
            let slots = world.storage.get(&account).cloned().unwrap_or_default();
            Ok::<_, BulkError>(slots.into_iter().map(Ok))
        };
        let (bounded, _, bounded_root) = Database::bulk_load_v6_streaming_bounded(
            create("bounded"),
            config(),
            9,
            hash,
            Some(root),
            bulk,
            accounts(),
            slots_of,
        )
        .unwrap();
        let (sharded, _, sharded_root) = Database::bulk_load_v6_sharded_parallel(
            create("sharded"),
            config(),
            9,
            hash,
            Some(root),
            bulk,
            &[(0x00, 0x30), (0x31, 0xff)],
            |_, lo, hi| {
                let in_shard = move |row: &Result<(AccountHash, AccountState), BulkError>| {
                    row.as_ref().is_ok_and(|(a, _)| (lo..=hi).contains(&a.0.0[0]))
                };
                Ok::<_, BulkError>((accounts().filter(in_shard), slots_of))
            },
        )
        .unwrap();
        let ranges = [(0x00, 0x30), (0x31, 0xff)];
        let session =
            V6ShardedBulkSession::create(create("session"), config(), bulk, &ranges).unwrap();
        for (shard, (lo, hi)) in ranges.into_iter().enumerate() {
            let in_shard = |row: &Result<(AccountHash, AccountState), BulkError>| {
                row.as_ref().is_ok_and(|(a, _)| (lo..=hi).contains(&a.0.0[0]))
            };
            session
                .build_and_verify_shard(shard, accounts().filter(in_shard), slots_of)
                .unwrap();
        }
        let (session, _, session_root) = session.finish(9, hash, Some(root)).unwrap();
        assert_eq!([whole_root, bounded_root, sharded_root, session_root], [root; 4]);
        for (db, what) in [
            (whole, "whole"),
            (bounded, "bounded"),
            (sharded, "sharded"),
            (session, "session"),
        ] {
            assert_eq!(db.anchor_density(), density, "{what}");
            assert_eq!(db.verify_inline_merkle_v2().unwrap(), root, "{what}");
            let (_, stats) = db.audit_allocator_and_stats().unwrap();
            let same = entries.entry(format!("{density:?}")).or_insert(stats.total_entries);
            assert_eq!(*same, stats.total_entries, "{what}");

            db.snapshot_to_file(name(&format!("{what}-snapshot"))).unwrap();
            for target in DENSITIES {
                let bulk = BulkConfig::default().with_anchor_density(target);
                db.migrate_to_v6(name(&format!("{what}-to-{target:?}")), bulk).unwrap();
            }
            db.shutdown().unwrap();
            drop(db);
            let mut files = vec![(what.to_string(), density)];
            files.push((format!("{what}-snapshot"), density));
            files.extend(DENSITIES.map(|to| (format!("{what}-to-{to:?}"), to)));
            for (file, expected) in files {
                let store = Arc::new(PosixFileStore::open_read_only_shared_lock(name(&file)).unwrap());
                let db = Database::open_read_only(store, config()).unwrap();
                assert_eq!(db.anchor_density(), expected, "{file}");
                assert_eq!(db.state_root(), root, "{file}");
            }
        }
        // The setting has a meaning in Format v6 only.
        whole_v5(create("v5"), bulk, rows());
    }
    assert!(entries["Sparse"] < entries["Dense"], "{entries:?}");
}

fn whole_v5(
    store: Arc<dyn PageStore>,
    bulk: BulkConfig,
    rows: impl Iterator<
        Item = Result<(AccountHash, AccountState, Vec<(SlotHash, U256)>), BulkError>,
    >,
) {
    let hash = keccak256(b"block");
    let (db, ..) =
        Database::bulk_load_v5_streaming(store.clone(), config(), 9, hash, bulk, rows).unwrap();
    assert_eq!(db.anchor_density(), AnchorDensity::Dense);
    db.shutdown().unwrap();
    drop(db);
    Database::open(store, config()).unwrap().shutdown().unwrap();
}

/// The bit is in both root pages of a sparse file after its first checkpoints and never in a dense
/// one. What an older build knows is [`ROOT_FEATURES_V6_ALL`], and it refuses any other bit.
#[test]
fn only_sparse_files_have_the_feature_bit() {
    for density in DENSITIES {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let create = Database::create_v6_with_anchor_density;
        let db = create(store.clone(), config(), BlockId::default(), density).unwrap();
        for i in 0..2 {
            let parent = db.head_block();
            db.commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: parent.number + 1,
                block_hash: keccak256(&[i]),
                accounts: vec![(owner(), Some(AccountState::default()))],
                storage: Vec::new(),
                wiped_storages: Vec::new(),
            })
            .unwrap();
            db.checkpoint_through(db.head_block().hash).unwrap();
        }
        db.shutdown().unwrap();
        drop(db);
        for (slot, page) in (0..).zip(store.read_pages(&[0, 1]).unwrap().outcomes) {
            let page = page.unwrap();
            let bits = u32::from_le_bytes(page.0[20..24].try_into().unwrap());
            let sparse = density == AnchorDensity::Sparse;
            assert_eq!(bits & !ROOT_FEATURES_V6_ALL != 0, sparse);
            let extra = if sparse { ROOT_FEATURE_V6_SPARSE_ANCHORS } else { 0 };
            assert_eq!(bits, ROOT_FEATURES_V6_ALL | extra);
            assert_eq!(RootPage::anchor_density(&page), density);
            let (root, major) = RootPage::decode_with_major(&page, slot).unwrap();
            assert_eq!(major, FORMAT_MAJOR_V6);

            // It is no feature of the format before, and does not change the rest of the page.
            let mut other = root.encode_with_major(FORMAT_MAJOR_V6).unwrap();
            RootPage::set_anchor_density(&mut other, density);
            assert!(other.0 == page.0);
            let mut v5 = root.encode_with_major(FORMAT_MAJOR_V5).unwrap();
            v5.0[20] = ROOT_FEATURE_V6_SPARSE_ANCHORS as u8;
            let crc = page_crc32c(&v5.0, 16);
            v5.0[16..20].copy_from_slice(&crc.to_le_bytes());
            assert_eq!(
                RootPage::decode_with_major(&v5, slot),
                Err(PageError::UnsupportedFeatures(ROOT_FEATURE_V6_SPARSE_ANCHORS))
            );
        }
    }
}

/// A root page whose bit was changed, with a valid checksum, is noticed as long as the other one is
/// there, whichever of the two it is, and by a scrub while the file is open.
#[test]
fn a_root_page_with_another_density_is_refused() {
    for density in DENSITIES {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let create = Database::create_v6_with_anchor_density;
        let db = create(store.clone(), config(), BlockId::default(), density).unwrap();
        let mut world = World::default();
        let mut update = FlatBlockUpdate {
            parent: db.head_block(),
            block_number: 1,
            block_hash: keccak256(b"1"),
            accounts: Vec::new(),
            storage: Vec::new(),
            wiped_storages: Vec::new(),
        };
        world.resize_storage(&mut update, owner(), 40, &mut SimRng::new(3));
        db.commit_flat_v2(update).unwrap();
        db.checkpoint_through(db.head_block().hash).unwrap();
        db.scrub_all_pages().unwrap();
        let other = DENSITIES.into_iter().find(|other| *other != density).unwrap();
        let mut db = db;
        for slot in [0, 1] {
            let page = store.read_pages(&[slot]).unwrap().outcomes.remove(0).unwrap();
            let mut changed = (*page).clone();
            RootPage::set_anchor_density(&mut changed, other);
            let write = |data: &AlignedPage| {
                store.write_pages(&[WritePage { id: slot, data }]).unwrap();
                store.sync_data().unwrap();
            };
            write(&changed);
            assert!(db.scrub_all_pages().is_err(), "{density:?}, slot {slot}");
            db.shutdown().unwrap();
            drop(db);
            assert!(Database::open(store.clone(), config()).is_err());
            assert!(Database::open_read_only(store.clone(), config()).is_err());
            write(&page);
            db = Database::open(store.clone(), config()).unwrap();
            db.scrub_all_pages().unwrap();
            check(&db, &world, "restored");
        }
    }
}

/// Random blocks, rollbacks, crashes, torn writes and restarts, checked against a model.
#[test]
fn simulated_faults_do_no_harm_to_sparse_files() {
    for async_checkpoint in [false, true] {
        let config = VoprConfig {
            steps: 80,
            async_checkpoint,
            max_ring_depth: 12,
            check_bitrot: true,
            swarm: true,
        };
        for seed in 0..40 {
            run_vopr_seed_v6_sparse(0x5fa2_5e00 + seed, config).unwrap();
        }
    }
}
