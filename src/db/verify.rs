//! Bounded account and storage batches for full snapshot verification.
use super::{
    AccountState, H256, NibblePath, PageError, Result, StreamingSortedAccountSummaryHasher,
    StreamingSortedSlotRootHasher, SubtreeSummary, U256, bucket_index_from_path,
    combine_bucket_summaries_to_root, combine_children,
};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::{Scope, ScopedJoinHandle};

const DEPTH: usize = super::DEFAULT_STATE_ANCHOR_DEPTH;
pub(super) const LANES: usize = 4;
const BATCH: usize = 2048;
const MIN_FIRST_BUCKET: u64 = 8192;
const SMALL_SLOTS: usize = 256;
const LANE_SLOTS: usize = 32_768;

type Slots = Vec<(NibblePath, U256)>;
type Summaries = Vec<(usize, SubtreeSummary)>;
type Lane<'scope> = (
    SyncSender<Slots>,
    ScopedJoinHandle<'scope, Result<Summaries>>,
);

// Each scan worker owns a disjoint set of depth-three account buckets.
// Within a bucket, hash complete depth-five prefixes together. Keep only
// the two active branch frames and fall back to streaming for skewed input.
const ACCOUNT_BATCH: usize = 1024;

pub(super) struct AccountBucket {
    batch: Vec<(NibblePath, AccountState)>,
    stream: StreamingSortedAccountSummaryHasher,
    last: Option<NibblePath>,
    count: usize,
    parents: [SubtreeSummary; 16],
    children: [SubtreeSummary; 16],
}

impl AccountBucket {
    pub(super) fn new() -> Self {
        Self {
            batch: Vec::new(),
            stream: StreamingSortedAccountSummaryHasher::new(),
            last: None,
            count: 0,
            parents: std::array::from_fn(|_| SubtreeSummary::Empty),
            children: std::array::from_fn(|_| SubtreeSummary::Empty),
        }
    }

    fn flush(&mut self, last: NibblePath, close_parent: bool) {
        self.children[last.get(DEPTH + 1) as usize] = if self.batch.is_empty() {
            self.stream.finish_and_reset()
        } else {
            let summary = crate::merkle_v2::compute_summary_from_sorted_accounts(&self.batch);
            self.batch.clear();
            summary
        };
        if close_parent {
            self.parents[last.get(DEPTH) as usize] =
                combine_children(last.slice(0, DEPTH + 1), &self.children);
            self.children.fill(SubtreeSummary::Empty);
        }
    }

    pub(super) fn push_account_path(&mut self, key: NibblePath, state: AccountState) -> Result<()> {
        StreamingSortedAccountSummaryHasher::validate_key(&key)?;
        if let Some(prev) = self.last {
            if key <= prev {
                return Err(PageError::KeysOutOfOrder(self.count).into());
            }
            let close = key.get(DEPTH) != prev.get(DEPTH);
            if close || key.get(DEPTH + 1) != prev.get(DEPTH + 1) {
                self.flush(prev, close);
            }
        }
        self.count += 1;
        self.last = Some(key);
        if self.stream.total_count == 0 && self.batch.len() < ACCOUNT_BATCH {
            self.batch.push((key, state));
            return Ok(());
        }
        for (path, account) in self.batch.drain(..) {
            self.stream.push_account_path(path, account)?;
        }
        self.stream.push_account_path(key, state)
    }

    pub(super) fn finish_and_reset(&mut self) -> SubtreeSummary {
        let Some(last) = self.last.take() else {
            return SubtreeSummary::Empty;
        };
        self.flush(last, true);
        self.count = 0;
        let result = combine_children(last.slice(0, DEPTH), &self.parents);
        self.parents.fill(SubtreeSummary::Empty);
        result
    }
}

/// Accumulate only a bounded prefix. Completed small tries can use SIMD
/// across their leaves. On overflow the streaming fold resumes from slot zero.
struct SlotBatch<const LIMIT: usize> {
    slots: Slots,
    stream: StreamingSortedSlotRootHasher,
}

impl<const LIMIT: usize> SlotBatch<LIMIT> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            stream: StreamingSortedSlotRootHasher::new(),
        }
    }

    fn push(&mut self, key: NibblePath, value: U256) -> Result<()> {
        if self.stream.total_count != 0 {
            return self.stream.push_slot_path(key, value);
        }
        if self.slots.len() < LIMIT {
            if self.slots.last().is_some_and(|(prev, _)| *prev >= key) {
                return Err(PageError::KeysOutOfOrder(self.slots.len()).into());
            }
            self.slots.push((key, value));
            return Ok(());
        }
        for (path, v) in self.slots.drain(..) {
            self.stream.push_slot_path(path, v)?;
        }
        self.stream.push_slot_path(key, value)
    }

    fn finish_summary(&mut self) -> SubtreeSummary {
        if self.slots.is_empty() {
            self.stream.finish_summary()
        } else {
            let result = crate::merkle_v2::compute_summary_from_sorted_slots(&self.slots);
            self.slots.clear();
            result
        }
    }
}

struct Parallel<'scope> {
    lanes: Vec<Lane<'scope>>,
    ready: Summaries,
    chunk: Slots,
    last: NibblePath,
    count: usize,
}

impl<'scope> Parallel<'scope> {
    fn new(
        scope: &'scope Scope<'scope, '_>,
        serial: &mut StreamingSortedSlotRootHasher,
    ) -> Result<Self> {
        let last = serial.pending.as_ref().unwrap().0;
        let count = serial.total_count as usize;
        let ready = vec![(
            bucket_index_from_path(&last, DEPTH),
            serial.finish_summary(),
        )];
        let mut lanes = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            // Up to 16 queued chunks per lane. Only the largest partition can
            // start this pipeline. Closing the senders releases workers on error.
            let (tx, rx) = sync_channel::<Slots>(16);
            let worker = std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    let mut hasher = SlotBatch::<LANE_SLOTS>::new();
                    let mut results = Vec::new();
                    let mut active = None;
                    for chunk in rx {
                        let index = bucket_index_from_path(&chunk[0].0, DEPTH);
                        if active != Some(index)
                            && let Some(previous) = active.replace(index)
                        {
                            results.push((previous, hasher.finish_summary()));
                        }
                        for (key, value) in chunk {
                            hasher.push(key, value)?;
                        }
                    }
                    if let Some(index) = active {
                        results.push((index, hasher.finish_summary()));
                    }
                    Ok(results)
                })
                .map_err(crate::IoError::Os)?;
            lanes.push((tx, worker));
        }
        Ok(Self {
            lanes,
            ready,
            chunk: Vec::new(),
            last,
            count,
        })
    }

    fn dispatch(&mut self) {
        if let Some((first, _)) = self.chunk.first() {
            let lane = bucket_index_from_path(first, DEPTH) % LANES;
            self.lanes[lane]
                .0
                .send(std::mem::take(&mut self.chunk))
                .expect("verified slot worker stopped before its input closed");
        }
    }

    fn push(&mut self, key: NibblePath, value: U256) -> Result<()> {
        // Check global ordering here as each worker sees only a subsequence.
        if key <= self.last {
            return Err(PageError::KeysOutOfOrder(self.count).into());
        }
        if self.chunk.len() == BATCH
            || bucket_index_from_path(&self.last, DEPTH) != bucket_index_from_path(&key, DEPTH)
        {
            self.dispatch();
        }
        if self.chunk.is_empty() {
            self.chunk.reserve(BATCH);
        }
        self.chunk.push((key, value));
        self.last = key;
        self.count += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<H256> {
        self.dispatch();
        for (sender, worker) in self.lanes {
            drop(sender);
            self.ready
                .extend(worker.join().expect("slot verification worker panicked")?);
        }
        let mut buckets = vec![SubtreeSummary::Empty; 1 << (4 * DEPTH)];
        for (idx, summary) in self.ready {
            buckets[idx] = summary;
        }
        Ok(combine_bucket_summaries_to_root(DEPTH, &buckets))
    }
}

pub(super) struct SlotVerifier<'scope, 'env> {
    scope: &'scope Scope<'scope, 'env>,
    serial: SlotBatch<SMALL_SLOTS>,
    first: usize,
    parallel: Option<Parallel<'scope>>,
}

impl<'scope, 'env> SlotVerifier<'scope, 'env> {
    pub(super) fn new(scope: &'scope Scope<'scope, 'env>) -> Self {
        Self {
            scope,
            serial: SlotBatch::new(),
            first: 0,
            parallel: None,
        }
    }

    pub(super) fn push(&mut self, key: NibblePath, value: U256, eligible: bool) -> Result<()> {
        StreamingSortedSlotRootHasher::validate_key(&key)?;
        if let Some(par) = self.parallel.as_mut() {
            return par.push(key, value);
        }
        if eligible {
            if self.serial.stream.total_count == 0 && self.serial.slots.is_empty() {
                self.first = bucket_index_from_path(&key, DEPTH);
            } else if self.serial.stream.total_count >= MIN_FIRST_BUCKET
                && bucket_index_from_path(&key, DEPTH) != self.first
                && self
                    .serial
                    .stream
                    .pending
                    .as_ref()
                    .is_some_and(|(last, _)| bucket_index_from_path(last, DEPTH) == self.first)
            {
                // The sorted prefix so far belongs to a single complete D=3
                // bucket. Keep its full summary so compact paths survive folding.
                let par = self
                    .parallel
                    .insert(Parallel::new(self.scope, &mut self.serial.stream)?);
                return par.push(key, value);
            }
        }
        self.serial.push(key, value)
    }

    pub(super) fn finish(&mut self) -> Result<H256> {
        match self.parallel.take() {
            Some(par) => par.finish(),
            None => Ok(self.serial.finish_summary().to_root_hash()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle_v2::compute_root_from_sorted_slots;

    fn slot(bucket: u16, index: u64) -> NibblePath {
        let mut raw = [0; 32];
        raw[..2].copy_from_slice(&(bucket << 4).to_be_bytes());
        raw[24..].copy_from_slice(&index.to_be_bytes());
        NibblePath::from_h256(&H256(raw))
    }

    #[test]
    fn account_prefixes_match_serial_across_gaps_and_overflow() {
        let mut batch = AccountBucket::new();
        let mut serial = StreamingSortedAccountSummaryHasher::new();
        let state = AccountState {
            balance: U256::MAX,
            nonce: 1,
            storage_root: crate::EMPTY_TRIE_HASH,
            code_hash: crate::EMPTY_KECCAK_HASH,
        };
        for n in [0, 1, 2, ACCOUNT_BATCH, ACCOUNT_BATCH + 1, 13] {
            for prefix in [0, 3, 15, 17, 255] {
                for i in 0..n {
                    let mut raw = [0u8; 32];
                    raw[1] = 0x50 | (prefix >> 4);
                    raw[2] = prefix << 4;
                    raw[24..].copy_from_slice(&(i as u64).to_be_bytes());
                    let key = NibblePath::from_h256(&H256(raw));
                    batch.push_account_path(key, state).unwrap();
                    serial.push_account_path(key, state).unwrap();
                }
            }
            assert_eq!(batch.finish_and_reset(), serial.finish_and_reset());
        }
        let key = slot(1, 1);
        assert!(batch.push_account_path(key.slice(0, 63), state).is_err());
        batch.push_account_path(key, state).unwrap();
        assert!(batch.push_account_path(key, state).is_err());
        assert!(batch.push_account_path(slot(1, 0), state).is_err());
    }

    #[test]
    fn batch_boundary_matches_stream_and_rejects_duplicate_or_reversed_keys() {
        let mut batch = SlotBatch::<SMALL_SLOTS>::new();
        for n in [0, 1, 2, 3, 63, 64, 65, SMALL_SLOTS, SMALL_SLOTS + 1, 512] {
            let mut stream = StreamingSortedSlotRootHasher::new();
            for i in 0..n {
                let k = slot((i / 13) as u16, i as u64);
                let v = U256::from_u64(i as u64);
                batch.push(k, v).unwrap();
                stream.push_slot_path(k, v).unwrap();
            }
            assert_eq!(
                batch.finish_summary().to_root_hash(),
                stream.finish_and_reset()
            );
        }
        for i in 0..SMALL_SLOTS {
            batch.push(slot(1, i as u64), U256::ZERO).unwrap();
        }
        assert!(batch.push(slot(1, 0), U256::ZERO).is_err());
    }

    #[test]
    fn bounded_lanes_match_single_stream_and_reject_disordered_slots() {
        let mut rows = Vec::new();
        for (bucket, n) in [(7, MIN_FIRST_BUCKET), (8, 1), (9, 3), (12, 5000), (4095, 2)] {
            for i in 0..n {
                rows.push((slot(bucket, i), U256::from_u64(i)));
            }
        }
        let expected = compute_root_from_sorted_slots(&rows);
        std::thread::scope(|s| {
            let mut verifier = SlotVerifier::new(s);
            for eligible in [true, false] {
                for &(path, value) in &rows {
                    verifier.push(path, value, eligible).unwrap();
                }
                assert_eq!(verifier.parallel.is_some(), eligible);
                assert_eq!(verifier.finish().unwrap(), expected);
                assert_eq!(verifier.finish().unwrap(), crate::EMPTY_TRIE_HASH);
            }
            for &(path, value) in &rows {
                verifier.push(path, value, true).unwrap();
            }
            for duplicate_or_stale in [slot(4095, 1), slot(9, 2)] {
                assert!(matches!(
                    verifier.push(duplicate_or_stale, U256::ZERO, true),
                    Err(crate::DbError::Page(PageError::KeysOutOfOrder(_)))
                ));
            }
            assert!(
                verifier
                    .push(NibblePath::empty(), U256::ZERO, true)
                    .is_err()
            );
            // Early termination must also close all lanes without a finish call.
        });
    }
}
