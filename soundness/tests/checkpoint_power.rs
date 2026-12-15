#![forbid(unsafe_code)]

//! Executable write preconditions and bounded crash replay for synchronous v6
//! checkpoints. No compaction, concurrent writers or background checkpoints.
use ethrexdb::{
    AccountHash, AccountState, AlignedPage, At, BlockId, Config, Database, Durable,
    FaultInjectingMemoryStore as Media, FlatBlockUpdate, IoError, IoStatsSnapshot, PageId,
    PageStore, ROOT_HEADER_LEN_V4, ReadBatch, RootPage, SlotHash, U256, WritePage,
    alloc::audit_partition, io::fault::TraceEvent, keccak256,
};
use ethrexdb_soundness::yellow_paper::compute_yellow_paper_state_root;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

#[derive(Debug, PartialEq, Eq)]
enum Phase {
    Data,
    SyncedData,
    Root,
    Published,
}

struct Contract {
    active: RootPage,
    protected: BTreeSet<PageId>,
    target: BlockId,
    phase: Phase,
}

impl Contract {
    fn permit(&self, batch: &[WritePage<'_>], media: &Media) -> Result<Phase, &'static str> {
        if batch.iter().all(|p| p.id >= 2) {
            if self.phase != Phase::Data {
                return Err("data after barrier one");
            }
            if batch.iter().any(|p| self.protected.contains(&p.id)) {
                return Err("overwriting recoverable pages");
            }
            return Ok(Phase::Data);
        }
        let [wp] = batch else {
            return Err("mixed publication");
        };
        if self.phase != Phase::SyncedData {
            return Err("unsynced dependencies");
        }
        let generation = self.active.generation + 1;
        if wp.id != generation % 2 {
            return Err("overwriting active root");
        }
        let (r, major) = RootPage::decode_with_major(wp.data, wp.id).map_err(|_| "bad root")?;
        if major != 6
            || r.generation != generation
            || r.db_uuid != self.active.db_uuid
            || r.genesis_hash != self.active.genesis_hash
            || block_id(r) != self.target
            || r.next_id > media.stable_page_count()
        {
            return Err("unexpected publication");
        }
        // Prove the candidate references a complete partition using stable bytes
        // alone. An audit on the live store would also see unflushed sectors.
        audit_partition(&media.crash_drop_all_unsynced(), &r)
            .map_err(|_| "incomplete dependencies")?;
        Ok(Phase::Root)
    }
}

fn block_id(r: RootPage) -> BlockId {
    BlockId {
        number: r.block_number,
        hash: r.block_hash,
        state_root: r.state_root,
    }
}

struct CheckedStore {
    media: Media,
    reads: Mutex<Option<BTreeSet<PageId>>>,
    contract: Mutex<Option<Contract>>,
}

impl CheckedStore {
    fn new(media: Media) -> Self {
        Self {
            media,
            reads: Mutex::new(None),
            contract: Mutex::new(None),
        }
    }

    fn arm(&self, old: Durable, target: BlockId) {
        let slot = old.generation % 2;
        let page = AlignedPage(self.media.copy_stable_page(slot).unwrap());
        let active = RootPage::decode(&page, slot).unwrap();
        assert_eq!(
            (active.generation, block_id(active)),
            (old.generation, old.block)
        );
        // Observe the entire physical + Merkle + free-list metadata traversal.
        *self.reads.lock().unwrap() = Some(BTreeSet::new());
        let report = audit_partition(self, &active).unwrap();
        let protected = self.reads.lock().unwrap().take().unwrap();
        assert_eq!(
            protected.len() as u64,
            report.live_tree_pages + report.free_list_meta_pages
        );
        let mut guard = self.contract.lock().unwrap();
        assert!(guard.is_none());
        *guard = Some(Contract {
            active,
            protected,
            target,
            phase: Phase::Data,
        });
        self.media.clear_history();
        self.media.set_record_history(true);
    }

    fn finish(&self) {
        assert_eq!(
            self.contract.lock().unwrap().take().unwrap().phase,
            Phase::Published
        );
    }
}

impl PageStore for CheckedStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        if let Some(set) = self.reads.lock().unwrap().as_mut() {
            set.extend(ids);
        }
        self.media.read_pages(ids)
    }
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        let mut guard = self.contract.lock().unwrap();
        let Some(c) = guard.as_mut() else {
            // Database::open re-dirties the winning root before returning.
            // Every possible tear of an identical rewrite is a no-op.
            let [p] = pages else {
                panic!("unexpected recovery batch")
            };
            assert!(p.id < 2);
            assert_eq!(Some(p.data.0), self.media.copy_stable_page(p.id));
            return self.media.write_pages(pages);
        };
        let next = c
            .permit(pages, &self.media)
            .expect("checkpoint precondition");
        self.media.write_pages(pages)?;
        c.phase = next;
        Ok(())
    }
    fn sync_data(&self) -> Result<(), IoError> {
        let mut guard = self.contract.lock().unwrap();
        let Some(c) = guard.as_mut() else {
            return self.media.sync_data();
        };
        let next = match c.phase {
            Phase::Data => Phase::SyncedData,
            Phase::Root => Phase::Published,
            _ => panic!("out-of-order barrier"),
        };
        self.media.sync_data()?;
        c.phase = next;
        Ok(())
    }
    fn ensure_len(&self, n: u64) -> Result<(), IoError> {
        assert_eq!(
            self.contract.lock().unwrap().as_ref().unwrap().phase,
            Phase::Data
        );
        self.media.ensure_len(n)
    }
    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        assert_eq!(
            self.contract.lock().unwrap().as_ref().unwrap().phase,
            Phase::Published
        );
        for id in 0..2 {
            let page = AlignedPage(self.media.copy_stable_page(id).unwrap());
            assert!(RootPage::decode(&page, id).unwrap().next_id <= pages);
        }
        self.media.truncate_len(pages)
    }
    fn len_bytes(&self) -> Result<u64, IoError> {
        self.media.len_bytes()
    }
    fn instance_id(&self) -> u64 {
        self.media.instance_id()
    }
    fn stats(&self) -> IoStatsSnapshot {
        self.media.stats()
    }
    fn reset_stats(&self) {
        self.media.reset_stats()
    }
}

fn config() -> Config {
    Config::default()
        .cache_bytes(0)
        .row_cache_bytes(0)
        .auto_checkpoint(false)
        .async_checkpoint(false)
}
fn owner() -> AccountHash {
    AccountHash(keccak256(b"contract"))
}
fn slot(i: u64) -> SlotHash {
    SlotHash(keccak256(&i.to_be_bytes()))
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Grow,
    Collapse,
    Wipe,
    Change,
}
const OPS: [Op; 4] = [Op::Grow, Op::Collapse, Op::Wipe, Op::Change];

#[derive(Clone)]
struct Model {
    block: BlockId,
    slots: BTreeMap<(AccountHash, SlotHash), U256>,
}

impl Model {
    fn prepare(&self, op: Op) -> (Self, FlatBlockUpdate) {
        let a = owner();
        let mut slots = self.slots.clone();
        let n = self.block.number + 1;
        let state = AccountState {
            nonce: n,
            ..Default::default()
        };
        let mut writes = vec![];
        match op {
            Op::Grow => {
                for i in 0..64 {
                    writes.push((slot(i), Some(U256::from_u64(i + n))));
                }
            }
            Op::Collapse => {
                for i in 1..64 {
                    writes.push((slot(i), None));
                }
            }
            Op::Wipe => {
                slots.clear();
                writes.push((slot(0), Some(U256::MAX)));
            }
            Op::Change => writes.extend([(slot(0), None), (slot(42), Some(U256::from_u64(n)))]),
        }
        for &(k, v) in &writes {
            if let Some(x) = v {
                slots.insert((a, k), x);
            } else {
                slots.remove(&(a, k));
            }
        }
        let (state_root, _) =
            compute_yellow_paper_state_root(&BTreeMap::from([(a, state)]), &slots);
        let block = BlockId {
            number: n,
            hash: keccak256(format!("{:?}-{op:?}", self.block.hash).as_bytes()),
            state_root,
        };
        let update = FlatBlockUpdate {
            parent: self.block,
            block_number: n,
            block_hash: block.hash,
            accounts: vec![(a, Some(state))],
            storage: vec![(a, writes)],
            wiped_storages: if matches!(op, Op::Wipe) {
                vec![a]
            } else {
                vec![]
            },
        };
        (Self { block, slots }, update)
    }

    fn apply(&self, db: &Database, op: Op) -> Self {
        let (next, update) = self.prepare(op);
        assert_eq!(db.commit_flat_v2(update).unwrap().visible.block, next.block);
        next
    }

    fn check_recovery(&self, media: Media, progress: bool) {
        let db = Database::open(Arc::new(media), config()).unwrap();
        assert_eq!(db.durable_head().block, self.block);
        assert_eq!(db.head_block(), self.block);
        assert_eq!(db.verify_inline_merkle_v2().unwrap(), self.block.state_root);
        db.audit_allocator().unwrap();
        let snap = db.begin_read(At::Head).unwrap();
        for i in 0..=64 {
            assert_eq!(
                snap.storage(owner(), slot(i)).unwrap(),
                self.slots.get(&(owner(), slot(i))).copied()
            );
        }
        drop(snap);
        if progress {
            let next = self.apply(&db, Op::Change);
            assert_eq!(
                db.checkpoint_through(next.block.hash).unwrap().block,
                next.block
            );
            db.audit_allocator().unwrap();
        }
    }
}

fn seed() -> (Media, Model) {
    let media = Arc::new(Media::new());
    let db = Database::create_v6(media.clone(), config(), BlockId::default()).unwrap();
    let initial = Model {
        block: db.head_block(),
        slots: BTreeMap::new(),
    }
    .apply(&db, Op::Grow);
    db.checkpoint_through(initial.block.hash).unwrap();
    (media.crash_drop_all_unsynced(), initial)
}

fn checkpoint(
    db: &Database,
    store: &CheckedStore,
    old: &Model,
    new: &Model,
    all_tears: bool,
) -> usize {
    let durable = db.durable_head();
    assert_eq!(durable.block, old.block);
    store.arm(durable, new.block);
    let done = db.checkpoint_through(new.block.hash).unwrap();
    assert_eq!(done.generation, durable.generation + 1);
    assert_eq!(done.block, new.block);
    store.finish();
    let media = &store.media;
    let mut barriers = 0;
    let mut cuts = 0;
    for idx in 0..media.history_len() {
        match media.history_event(idx) {
            TraceEvent::Sync { .. } => barriers += 1,
            TraceEvent::WritePage { page_id, .. } if page_id < 2 => {
                assert_eq!(barriers, 1);
                // The v6 header fits entirely in sector zero. A prefix tear
                // can already be identical to the complete new page if its
                // remaining bytes match the previous occupant of this slot.
                let complete = media.copy_stable_page(page_id).unwrap();
                let end = ROOT_HEADER_LEN_V4 as usize;
                let tears = if all_tears {
                    (0..=end).collect()
                } else {
                    vec![0, 17, 88, 193, end]
                };
                for n in tears {
                    let image = media.crash_at_history_with_header_tear(idx, 0, Some(0), Some(n));
                    let published = image.copy_stable_page(page_id).unwrap() == complete;
                    let expected = if published { new } else { old };
                    expected.check_recovery(image, n == 0 || n == end);
                    cuts += 1;
                }
                continue;
            }
            _ => {}
        }
        let expected = if barriers == 2 { new } else { old };
        expected.check_recovery(media.crash_at_history(idx, idx as u64, None), false);
        cuts += 1;
    }
    assert_eq!(barriers, 2);
    new.check_recovery(media.crash_drop_all_unsynced(), false);
    media.set_record_history(false);
    cuts + 1
}

#[test]
fn bounded_v6_histories_recover_at_every_write_and_barrier() {
    let (media, base) = seed();
    let mut histories = 0;
    let mut cuts = 0;
    for first in OPS {
        for second in OPS {
            for boundary in ["pending", "rollback", "checkpoint"] {
                let store = Arc::new(CheckedStore::new(media.crash_drop_all_unsynced()));
                let db = Database::open(store.clone(), config()).unwrap();
                let a = base.apply(&db, first);
                let (durable, parent) = match boundary {
                    "pending" => (&base, &a),
                    "rollback" => {
                        assert_eq!(db.rollback(1).unwrap(), base.block);
                        (&base, &base)
                    }
                    _ => {
                        cuts += checkpoint(&db, &store, &base, &a, false);
                        (&a, &a)
                    }
                };
                let b = parent.apply(&db, second);
                cuts += checkpoint(&db, &store, durable, &b, histories == 0);
                histories += 1;
            }
        }
    }
    assert_eq!(histories, 48);
    assert!(cuts >= 64 * 7 + 204);
    eprintln!("{histories} histories, 64 checkpoints, {cuts} recovered crash images");
}

#[test]
fn write_contract_rejects_overwrite_early_publication_and_unsynced_references() {
    let (media, base) = seed();
    let store = CheckedStore::new(media);
    let root = RootPage::decode(&AlignedPage(store.media.copy_stable_page(1).unwrap()), 1).unwrap();
    store.arm(
        Durable {
            generation: root.generation,
            block: base.block,
        },
        base.block,
    );
    let mut guard = store.contract.lock().unwrap();
    let c = guard.as_mut().unwrap();
    let data = AlignedPage::zeroed();
    let write = |id| WritePage { id, data: &data };
    assert_eq!(
        c.permit(&[write(root.physical_root.id)], &store.media),
        Err("overwriting recoverable pages")
    );
    assert_eq!(
        c.permit(&[write(0)], &store.media),
        Err("unsynced dependencies")
    );
    c.phase = Phase::SyncedData;
    assert_eq!(
        c.permit(&[write(1)], &store.media),
        Err("overwriting active root")
    );
    let mut invalid = root;
    invalid.generation += 1;
    invalid.merkle_root = invalid.physical_root;
    let candidate = invalid.encode_with_major(6).unwrap();
    assert_eq!(
        c.permit(
            &[WritePage {
                id: 0,
                data: &candidate
            }],
            &store.media
        ),
        Err("incomplete dependencies")
    );
}

#[test]
fn failed_barriers_do_not_acknowledge_an_uncertain_checkpoint() {
    use ethrexdb::{DbError, InjectedFault};
    let (media, base) = seed();
    for fail_second in [false, true] {
        let store = Arc::new(CheckedStore::new(media.crash_drop_all_unsynced()));
        let db = Database::open(store.clone(), config()).unwrap();
        let next = base.apply(&db, Op::Wipe);
        let old = db.durable_head();
        store.arm(old, next.block);
        if fail_second {
            store.media.push_sync_fault(None);
        }
        store
            .media
            .push_sync_fault(Some(InjectedFault::IoError("barrier".into())));
        assert!(db.checkpoint_through(next.block.hash).is_err());
        assert_eq!(old, db.durable_head());
        base.check_recovery(store.media.crash_drop_all_unsynced(), false);
        let persisted = store.media.crash_with_filter(|_| true, true);
        if fail_second {
            // A failed sync cannot tell us whether the new root reached media.
            next.check_recovery(persisted, true);
            assert!(matches!(
                db.checkpoint_through(next.block.hash),
                Err(DbError::WriterTainted)
            ));
        } else {
            base.check_recovery(persisted, true);
        }
    }
}

#[path = "support/histories.rs"]
mod histories;
