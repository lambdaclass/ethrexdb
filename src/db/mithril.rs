//! Optional online storage prefetch. Only the caller's ordered demand stream
//! trains the table. Predictions can warm pages, never provide storage values.
use super::{ReadSnapshot, V2WorkerPool};
use crate::cache::FastBuildHasher;
use crate::{AccountHash, SlotHash};
use std::collections::HashMap;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

type Key = (AccountHash, SlotHash);
const LOOKAHEAD: usize = 4;
const FANOUT: usize = 2;
const MAX_KEYS: usize = 128;
const MAX_JOBS: usize = 2;
const MIN_SUPPORT: u8 = 3;
const MAX_SUPPORT: u8 = 32;
const WINDOW: u64 = 4096;

#[derive(Clone, Copy, Default)]
struct Edge {
    target: Key,
    support: u8,
}

#[derive(Clone, Default)]
struct Entry {
    source: Key,
    since: u64,
    visits: u8,
    edges: [Edge; LOOKAHEAD],
}

impl Entry {
    fn learn(&mut self, target: Key) {
        if self.visits > MAX_SUPPORT {
            return;
        }
        if let Some(edge) = self
            .edges
            .iter_mut()
            .find(|e| e.support > 0 && e.target == target)
        {
            edge.support += 1;
        } else if let Some(edge) = self.edges.iter_mut().find(|e| e.support == 0) {
            *edge = Edge { target, support: 1 };
        } else {
            // Bounded heavy-hitter tracking. A stream of unrelated successors
            // must not evict a repeatedly observed successor on every access.
            for edge in &mut self.edges {
                edge.support -= 1;
            }
        }
    }

    fn candidates(&self) -> impl Iterator<Item = Key> + '_ {
        self.edges
            .iter()
            .filter(move |e| {
                self.visits <= MAX_SUPPORT
                    && e.support >= MIN_SUPPORT
                    && u16::from(e.support) * 4 >= u16::from(self.visits) * 3
            })
            .map(|e| e.target)
    }
}

/// Bounded, Mithril-inspired association table. Use one model per ordered
/// execution stream. Carry the model across blocks, never the read snapshot.
pub struct Mithril {
    entries: Box<[Entry]>,
    clock: u64,
    outstanding: Arc<AtomicUsize>,
}

impl Mithril {
    /// Reserve at most 127 MiB of history, leaving room for bookkeeping.
    /// A failed reservation or a budget smaller than one entry
    /// disables prediction. No model is allocated by default by the database.
    pub fn new(history_bytes: usize) -> Self {
        let count = history_bytes.min(127 << 20) / size_of::<Entry>();
        let mut entries = Vec::new();
        if entries.try_reserve_exact(count).is_ok() {
            entries.resize(count, Entry::default());
        }
        Self {
            entries: entries.into_boxed_slice(),
            clock: 0,
            outstanding: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Exact table payload, excluding fixed bookkeeping and in-flight reads.
    pub fn history_bytes(&self) -> usize {
        size_of_val(&*self.entries)
    }

    /// Queued and running jobs across this model's block handles.
    pub fn outstanding_jobs(&self) -> usize {
        self.outstanding.load(Ordering::Acquire)
    }

    /// Start an ordered demand stream for one block. A zero budget trains
    /// without I/O. At most 128 target keys can be submitted per block.
    pub fn begin_block(&mut self, snapshot: &ReadSnapshot, key_budget: usize) -> MithrilBlock<'_> {
        let limit = if snapshot.cache.capacity_frames() == 0 || self.entries.is_empty() {
            0
        } else {
            key_budget.min(MAX_KEYS)
        };
        MithrilBlock {
            model: self,
            snapshot: (limit > 0).then(|| Arc::new(snapshot.clone())),
            limit,
            recent: [Key::default(); LOOKAHEAD],
            len: 0,
            issued: HashMap::with_capacity_and_hasher(limit, FastBuildHasher),
            cancelled: Arc::new(AtomicBool::new(false)),
            stats: MithrilStats::default(),
        }
    }

    fn index(&self, key: Key) -> usize {
        FastBuildHasher.hash_one(key) as usize % self.entries.len()
    }
}

/// Counters for one block. A later request for a predicted key does not by
/// itself prove that a device read was avoided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MithrilStats {
    pub observations: u64,
    pub candidates: u64,
    pub submitted_keys: usize,
    pub skipped_keys: u64,
    pub later_requested: usize,
    pub completed_before_request: usize,
    pub completed_jobs: usize,
    pub pages_fetched: u64,
    /// New submissions stopped because too few targets were demanded.
    pub suspended: bool,
}

#[derive(Default)]
struct Completion {
    done: AtomicBool,
    pages: AtomicU64,
}

struct Issued {
    completion: Arc<Completion>,
    requested: bool,
    first_in_job: bool,
}

/// One block's prefetch context. Dropping it invalidates queued work.
/// Already-running reads may complete on their original snapshot.
pub struct MithrilBlock<'a> {
    model: &'a mut Mithril,
    snapshot: Option<Arc<ReadSnapshot>>,
    limit: usize,
    recent: [Key; LOOKAHEAD],
    len: usize,
    issued: HashMap<Key, Issued, FastBuildHasher>,
    cancelled: Arc<AtomicBool>,
    stats: MithrilStats,
}

impl MithrilBlock<'_> {
    /// Call at every transaction boundary. Stop issuing hints for this
    /// block if fewer than a quarter of at least eight targets were used.
    /// Continue learning so the next block can adapt.
    pub fn reset_transaction(&mut self) {
        self.len = 0;
        if self.stats.submitted_keys >= 8
            && self.stats.later_requested * 4 < self.stats.submitted_keys
        {
            self.stats.suspended = true;
            self.cancelled.store(true, Ordering::Release);
        }
    }

    /// Record an actual storage demand, including demands served by prefetch.
    pub fn observe(&mut self, owner: AccountHash, slot: SlotHash) {
        self.observe_with(owner, slot, |_, _| true);
    }

    /// As `observe`, with a caller-side gate for prepared and in-flight keys.
    /// The gate runs on the calling thread before a worker is scheduled.
    pub fn observe_with(
        &mut self,
        owner: AccountHash,
        slot: SlotHash,
        mut admit: impl FnMut(AccountHash, SlotHash) -> bool,
    ) {
        let key = (owner, slot);
        self.stats.observations += 1;
        if self.model.entries.is_empty() {
            return;
        }
        if let Some(issue) = self.issued.get_mut(&key)
            && !std::mem::replace(&mut issue.requested, true)
        {
            self.stats.later_requested += 1;
            self.stats.completed_before_request +=
                usize::from(issue.completion.done.load(Ordering::Acquire));
        }

        self.model.clock = self.model.clock.wrapping_add(1);
        let now = self.model.clock;
        // Newest first. Stop on a repeat of this target so each source
        // occurrence votes at most once for any given successor.
        for &source in &self.recent[..self.len] {
            if source == key {
                break;
            }
            let index = self.model.index(source);
            let entry = &mut self.model.entries[index];
            if entry.source == source && entry.visits > 0 && now.wrapping_sub(entry.since) < WINDOW
            {
                entry.learn(key);
            }
        }
        let index = self.model.index(key);
        let entry = &mut self.model.entries[index];
        if entry.visits == 0 || entry.source != key || now.wrapping_sub(entry.since) >= WINDOW {
            *entry = Entry {
                source: key,
                since: now,
                ..Entry::default()
            };
        }
        let mut targets = [Key::default(); FANOUT];
        let mut count = 0;
        for target in entry.candidates() {
            self.stats.candidates += 1;
            if self.stats.suspended
                || self.issued.len() + count >= self.limit
                || self.recent[..self.len].contains(&target)
                || self.issued.contains_key(&target)
                || !admit(target.0, target.1)
            {
                self.stats.skipped_keys += 1;
                continue;
            }
            targets[count] = target;
            count += 1;
            if count == FANOUT {
                break;
            }
        }
        entry.visits = entry.visits.saturating_add(1);
        self.recent.rotate_right(1);
        self.recent[0] = key;
        self.len = (self.len + 1).min(LOOKAHEAD);

        if count > 0 {
            self.schedule(targets, count);
        }
    }

    fn schedule(&mut self, targets: [Key; FANOUT], count: usize) {
        let snapshot = self.snapshot.as_ref().expect("nonzero budget");
        let Some(pool) = snapshot.v2_pool.as_ref().and_then(Weak::upgrade) else {
            self.stats.skipped_keys += count as u64;
            return;
        };
        let Some(permit) = Permit::acquire(&self.model.outstanding) else {
            self.stats.skipped_keys += count as u64;
            return;
        };
        let completion = Arc::new(Completion::default());
        let result = Arc::clone(&completion);
        let weak = Arc::downgrade(snapshot);
        let cancelled = Arc::clone(&self.cancelled);
        let accepted = pool.try_mithril_prefetch(
            Arc::clone(&cancelled),
            Box::new(move || {
                let _permit = permit;
                if let Some(snap) = weak.upgrade()
                    && !cancelled.load(Ordering::Acquire)
                {
                    let traversal = snap.prefetch_storage(&targets[..count]);
                    result
                        .pages
                        .store(traversal.pages_fetched, Ordering::Relaxed);
                    result.done.store(true, Ordering::Release);
                }
            }),
        );
        if !accepted {
            self.stats.skipped_keys += count as u64;
            return;
        }
        // Keep one completion per job for stats, including two-key batches.
        for (idx, &target) in targets[..count].iter().enumerate() {
            self.issued.insert(
                target,
                Issued {
                    completion: Arc::clone(&completion),
                    requested: false,
                    first_in_job: idx == 0,
                },
            );
        }
        self.stats.submitted_keys += count;
    }

    /// Snapshot counters without waiting for workers.
    pub fn stats(&self) -> MithrilStats {
        let mut stats = self.stats;
        for issue in self.issued.values() {
            if issue.first_in_job && issue.completion.done.load(Ordering::Acquire) {
                stats.completed_jobs += 1;
                stats.pages_fetched += issue.completion.pages.load(Ordering::Relaxed);
            }
        }
        stats
    }
}

impl Drop for MithrilBlock<'_> {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

struct Permit(Arc<AtomicUsize>);

impl Permit {
    fn acquire(counter: &Arc<AtomicUsize>) -> Option<Self> {
        counter
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_JOBS).then_some(n + 1)
            })
            .ok()?;
        Some(Self(Arc::clone(counter)))
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl V2WorkerPool {
    // Speculative I/O must not wait behind another producer's queue lock or
    // displace existing prefetch work. Losing a hint is always safe.
    fn try_mithril_prefetch(&self, cancel: Arc<AtomicBool>, job: super::V2PoolJob) -> bool {
        let (lock, cvar) = &*self.state;
        let Ok(mut q) = lock.try_lock() else {
            return false;
        };
        if q.closed
            || !q.priority_jobs.is_empty()
            || q.has_any_spec_job()
            || !q.has_spec_capacity()
            || q.active_prefetch_workers >= MAX_JOBS.min(self.num_workers.saturating_sub(1))
        {
            return false;
        }
        q.prefetch_jobs.push_back((cancel, job));
        cvar.notify_one();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AccountState, At, BulkConfig, Config, Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH,
        FaultInjectingMemoryStore, PageStore, U256, keccak256,
    };
    use std::time::{Duration, Instant};

    fn key(i: u64) -> Key {
        (
            AccountHash(keccak256(&i.to_be_bytes())),
            SlotHash(keccak256(&i.to_le_bytes())),
        )
    }

    fn fixture() -> (Database, Arc<FaultInjectingMemoryStore>) {
        let store = Arc::new(FaultInjectingMemoryStore::new());
        let config = Config {
            auto_checkpoint: false,
            async_checkpoint: false,
            cache_bytes: 8 << 20,
            row_cache_bytes: 0,
            owner_gen_cache_bytes: 0,
            ..Config::default()
        };
        let state = AccountState {
            nonce: 1,
            balance: U256::from_u64(1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        let records = (1..=1024)
            .map(|i| {
                let (a, s) = key(i);
                (a, state, vec![(s, U256::from_u64(i))])
            })
            .collect::<Vec<_>>();
        let (db, _, _) = Database::bulk_load_v6(
            store.clone(),
            config,
            1,
            keccak256(b"train"),
            BulkConfig::default(),
            records,
        )
        .unwrap();
        db.build_leaf_directory().unwrap();
        db.clear_cache();
        store.reset_stats();
        (db, store)
    }

    fn distinct(model: &Mithril) -> [Key; 5] {
        let mut seen = std::collections::HashSet::new();
        let mut keys = (1..=1024).map(key).filter(|&k| seen.insert(model.index(k)));
        std::array::from_fn(|_| keys.next().unwrap())
    }

    fn observe(block: &mut MithrilBlock<'_>, keys: &[Key]) {
        for &(owner, slot) in keys {
            block.observe(owner, slot);
        }
    }

    #[test]
    fn repeated_correlations_warm_the_demand_path_and_respect_external_admission() {
        let (db, store) = fixture();
        let snap = db.begin_read(At::Head).unwrap();
        let mut model = Mithril::new(1 << 20);
        let [a, b, c, d, e] = distinct(&model);
        let expected = snap.storage(c.0, c.1).unwrap();
        assert!(expected.is_some());
        let baseline = store.stats().read_pages_completed;
        assert!(baseline > 0);
        db.clear_cache();
        store.reset_stats();
        // B and D are interleaved noise. A -> C recurs in all three streams.
        for middle in [b, d, e] {
            let mut training = model.begin_block(&snap, 0);
            observe(&mut training, &[a, middle, c]);
            assert_eq!(training.stats().submitted_keys, 0);
        }
        assert_eq!(store.stats().read_calls, 0);
        let mut block = model.begin_block(&snap, 1);
        let mut candidates = Vec::new();
        block.observe_with(a.0, a.1, |x, y| {
            candidates.push((x, y));
            false
        });
        assert_eq!(candidates, vec![c]);
        assert_eq!(block.stats().submitted_keys, 0);
        observe(&mut block, &[c]);
        block.reset_transaction();
        // Submission is opportunistic, e.g. a worker can hold the queue mutex.
        for _ in 0..10 {
            observe(&mut block, &[a]);
            if block.stats().submitted_keys == 1 {
                break;
            }
            observe(&mut block, &[c]);
            block.reset_transaction();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(block.stats().submitted_keys, 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while block.stats().completed_jobs == 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let prefetched = store.stats().read_pages_completed;
        assert!(prefetched > 0);
        let actual = snap.storage(c.0, c.1).unwrap();
        assert_eq!(expected, actual);
        let demand = store.stats().read_pages_completed - prefetched;
        assert!(demand < baseline);
        observe(&mut block, &[c, c, a, c]);
        let stats = block.stats();
        assert_eq!(stats.later_requested, 1);
        assert_eq!(stats.completed_before_request, 1);
        assert_eq!(stats.submitted_keys, 1);
        eprintln!("baseline_pages={baseline} prefetched_pages={prefetched} demand_pages={demand}");
    }

    #[test]
    fn history_is_bounded_ages_out_and_never_predicts_across_transaction_boundaries() {
        let (db, store) = fixture();
        let snap = db.begin_read(At::Head).unwrap();
        for bytes in [0, 1, 1024, 65_536] {
            let mut model = Mithril::new(bytes);
            assert!(model.history_bytes() <= bytes);
            let mut block = model.begin_block(&snap, usize::MAX);
            for i in 0..10_000 {
                observe(&mut block, &[key(i)]);
                block.reset_transaction();
            }
            assert_eq!(block.stats().candidates, 0);
            assert_eq!(
                block.limit,
                if bytes < size_of::<Entry>() {
                    0
                } else {
                    MAX_KEYS
                }
            );
        }
        let mut model = Mithril::new(65536);
        let [a, b, c, d, e] = distinct(&model);
        for _ in 0..3 {
            observe(&mut model.begin_block(&snap, 0), &[a, b, c, d, e]);
        }
        let mut block = model.begin_block(&snap, 128);
        observe(&mut block, &[a]);
        assert!(block.stats().submitted_keys <= FANOUT);
        assert_eq!(block.stats().candidates, FANOUT as u64);
        drop(block);
        let mut training = model.begin_block(&snap, 0);
        for _ in 0..MAX_SUPPORT {
            training.reset_transaction();
            observe(&mut training, &[a, b, c, d, e]);
        }
        drop(training);
        let mut hot = model.begin_block(&snap, 0);
        observe(&mut hot, &[a]);
        assert_eq!(hot.stats().candidates, 0);
        drop(hot);
        model.clock += WINDOW;
        observe(&mut model.begin_block(&snap, 0), &[a]);
        assert_eq!(model.entries[model.index(a)].visits, 1);
        assert_eq!(model.entries[model.index(a)].candidates().count(), 0);
        assert!(store.stats().read_calls <= 10);
    }

    #[test]
    fn changed_workload_stops_prefetch_but_keeps_learning() {
        let (db, store) = fixture();
        let snap = db.begin_read(At::Head).unwrap();
        let mut model = Mithril::new(65536);
        let [a, b, ..] = distinct(&model);
        let mut block = model.begin_block(&snap, 128);
        block.stats.submitted_keys = 8;
        block.stats.later_requested = 2;
        block.reset_transaction();
        assert!(!block.stats().suspended);
        block.stats.submitted_keys = 9;
        block.reset_transaction();
        assert!(block.stats().suspended);
        for _ in 0..5 {
            observe(&mut block, &[a, b]);
            block.reset_transaction();
        }
        assert!(block.stats().candidates > 0);
        assert_eq!(block.stats().submitted_keys, 9);
        assert_eq!(store.stats().read_calls, 0);
        drop(block);
        let mut next = model.begin_block(&snap, 0);
        observe(&mut next, &[a]);
        assert_eq!(next.stats().candidates, 1);
        assert!(!next.stats().suspended);
    }

    #[test]
    fn admission_permits_are_released_even_when_work_is_discarded() {
        let counter = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<_> = (0..MAX_JOBS)
            .map(|_| Permit::acquire(&counter).unwrap())
            .collect();
        assert!(Permit::acquire(&counter).is_none());
        drop(jobs);
        assert_eq!(counter.load(Ordering::Acquire), 0);
    }
}
