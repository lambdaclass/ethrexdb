//! Bounded parallel storage hashing for an unusually large contract during verification.
use super::{
    H256, NibblePath, PageError, Result, StreamingSortedSlotRootHasher, SubtreeSummary, U256,
    bucket_index_from_path, combine_bucket_summaries_to_root,
};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::{Scope, ScopedJoinHandle};

const DEPTH: usize = 3;
pub(super) const LANES: usize = 4;
const BATCH: usize = 2048;
const MIN_FIRST_BUCKET: u64 = 8192;

type Slots = Vec<(NibblePath, U256)>;
type Summaries = Vec<(usize, SubtreeSummary)>;
type Lane<'scope> = (
    SyncSender<Slots>,
    ScopedJoinHandle<'scope, Result<Summaries>>,
);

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
                    let mut hasher = StreamingSortedSlotRootHasher::new();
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
                            hasher.push_slot_path(key, value)?;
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
    serial: StreamingSortedSlotRootHasher,
    first: usize,
    parallel: Option<Parallel<'scope>>,
}

impl<'scope, 'env> SlotVerifier<'scope, 'env> {
    pub(super) fn new(scope: &'scope Scope<'scope, 'env>) -> Self {
        Self {
            scope,
            serial: StreamingSortedSlotRootHasher::new(),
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
            if self.serial.total_count == 0 {
                self.first = bucket_index_from_path(&key, DEPTH);
            } else if self.serial.total_count >= MIN_FIRST_BUCKET
                && bucket_index_from_path(&key, DEPTH) != self.first
                && self
                    .serial
                    .pending
                    .as_ref()
                    .is_some_and(|(last, _)| bucket_index_from_path(last, DEPTH) == self.first)
            {
                // The sorted prefix so far belongs to a single complete D=3
                // bucket. Keep its full summary so compact paths survive folding.
                let par = self
                    .parallel
                    .insert(Parallel::new(self.scope, &mut self.serial)?);
                return par.push(key, value);
            }
        }
        self.serial.push_slot_path(key, value)
    }

    pub(super) fn finish(&mut self) -> Result<H256> {
        match self.parallel.take() {
            Some(par) => par.finish(),
            None => Ok(self.serial.finish_and_reset()),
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
