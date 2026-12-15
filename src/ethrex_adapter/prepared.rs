#![forbid(unsafe_code)]

//! Immutable working sets for speculative execution and read-set checks.

use std::collections::{HashMap, hash_map::Entry};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};

use super::EthrexStateView;
use crate::cache::FastBuildHasher;
use crate::{AccountHash, AccountState, Result, SlotHash, TraversalStats, U256};

type Slot = (AccountHash, SlotHash);

// Bound the work already submitted when a payload supersedes mempool predictions.
const CHUNK: usize = 1024;

/// Preparation cost. Counts include keys that were absent at this snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreparedReadStats {
    pub accounts: usize,
    pub slots: usize,
    pub traversal: TraversalStats,
}

pub(super) struct PreparedReads {
    pub(super) accounts: Table<AccountHash, AccountState>,
    pub(super) slots: Table<Slot, U256>,
    traversal: TraversalStats,
}

pub(super) struct Table<K, V> {
    index: HashMap<K, usize, FastBuildHasher>,
    values: Vec<Option<V>>,
}

impl<K: Copy + Eq + Hash, V: Copy> Table<K, V> {
    fn plan(keys: &[K], limit: usize, cancel: &AtomicBool) -> Option<(Self, Vec<K>)> {
        let mut index = HashMap::with_hasher(FastBuildHasher);
        let mut unique = Vec::new();
        for &key in keys {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            if let Entry::Vacant(entry) = index.entry(key) {
                if unique.len() == limit {
                    return None;
                }
                entry.insert(unique.len());
                unique.push(key);
            }
        }
        let values = Vec::with_capacity(unique.len());
        Some((Self { index, values }, unique))
    }

    // The outer Option distinguishes a hint miss from a known absence.
    #[inline]
    pub(super) fn get(&self, key: &K) -> Option<Option<V>> {
        self.index.get(key).map(|&id| self.values[id])
    }
}

impl EthrexStateView {
    /// Prepare a shareable view of this exact snapshot using predicted or declared keys.
    /// Point reads for unpredicted keys fall through to the pinned snapshot. Batch reads,
    /// proofs and bytecode still use the normal paths. Wrap the returned view in an Arc
    /// to share it across workers. Drop it promptly to release its snapshot pin.
    ///
    /// Returns Ok(None) on cancellation or if the combined distinct key count exceeds
    /// max_keys. No I/O starts before both key sets fit. Cancellation is cooperative
    /// between batches of up to 1,024 accounts and 1,024 slots. Errors abort preparation.
    /// Re-preparing a view replaces its hints. The limit counts keys, not heap bytes.
    pub fn prepare_reads(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
        max_keys: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Self>> {
        let Some((mut accounts, owners)) = Table::plan(accounts, max_keys, cancel) else {
            return Ok(None);
        };
        let Some((mut slots, keys)) = Table::plan(slots, max_keys - owners.len(), cancel) else {
            return Ok(None);
        };
        let mut traversal = TraversalStats::default();
        let mut account_chunks = owners.chunks(CHUNK);
        let mut slot_chunks = keys.chunks(CHUNK);
        while account_chunks.len() > 0 || slot_chunks.len() > 0 {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let (rows, words, stats) = self.multi_get_mixed_direct_with_stats(
                account_chunks.next().unwrap_or_default(),
                slot_chunks.next().unwrap_or_default(),
            );
            traversal.merge_from(&stats);
            for row in rows {
                accounts.values.push(row?);
            }
            for word in words {
                slots.values.push(word?.map(U256));
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        Ok(Some(Self {
            snapshot: self.snapshot.clone(),
            code_slab: self.code_slab.clone(),
            prepared: Some(Box::new(PreparedReads {
                accounts,
                slots,
                traversal,
            })),
        }))
    }

    /// Counts and traversal costs for the preparation that produced this view.
    pub fn prepared_read_stats(&self) -> Option<PreparedReadStats> {
        self.prepared.as_ref().map(|r| PreparedReadStats {
            accounts: r.accounts.values.len(),
            slots: r.slots.values.len(),
            traversal: r.traversal,
        })
    }

    /// Compare recorded database reads with this view, stopping at the first difference.
    /// Call on the actual transaction pre-state (including earlier writes). A match only
    /// covers the values supplied. The execution engine must also check completeness,
    /// transaction and block context, fork rules and any other execution dependencies.
    pub fn matches_reads(
        &self,
        accounts: &[(AccountHash, Option<AccountState>)],
        slots: &[(AccountHash, SlotHash, Option<U256>)],
    ) -> Result<bool> {
        for &(account, expected) in accounts {
            if self.get_account_direct(account)? != expected {
                return Ok(false);
            }
        }
        for &(owner, slot, expected) in slots {
            if self.storage_at_hashed(owner, slot)? != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
