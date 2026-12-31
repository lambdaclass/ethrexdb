//! Many storage reads of one account at one snapshot.

use super::range_reads::{LeafOrder, merge, within};
use super::{
    AccountHash, AccountState, CodecError, CommitOverlay, CompactAnchorPrefix, DbKey,
    FastBuildHasher, FlatStorageRow, KeyTag, NibblePath, OverlayHit, ReadSnapshot, Result, SlotHash, SubtreeSummary, U256,
    collect_storage_overlay_rows, durable_storage_anchor, for_each_owner_overlay, merge_sorted_kv,
    scan_durable_storage_prefix,
};
use crate::ring::{AccountStorageSorted, TIP_INDEX_STRIDE};
use std::collections::HashMap;

/// The storage of one account at one snapshot.
///
/// The overlays that touch it are selected once, so a read only asks those instead of walking
/// every overlay of the snapshot. Each read returns what its counterpart over all overlays does.
pub(super) struct AccountStorage<'a> {
    snap: &'a ReadSnapshot,
    account: AccountHash,
    /// Rows and anchors of any other storage generation are not visible.
    generation: u64,
    /// The newest overlay that wiped this storage, if any, and the newer ones that touch it,
    /// oldest first. An overlay with anchors of an account also has slot rows of it or wipes it.
    layers: Vec<&'a CommitOverlay>,
    /// The slot rows in `layers`, oldest first.
    rows: Vec<&'a AccountStorageSorted>,
    /// Whether an overlay wiped this storage, which hides everything older and every durable row.
    wiped: bool,
    /// Ask the overlay tip index instead of `layers`. It answers in constant time, which is faster
    /// once many overlays touch the account, as they do for the busiest contracts.
    by_index: bool,
}

impl<'a> AccountStorage<'a> {
    /// `generation` is the storage generation in the account's row at `snap`.
    pub(super) fn new(snap: &'a ReadSnapshot, account: AccountHash, generation: u64) -> Self {
        let mut layers = Vec::new();
        let wiped = for_each_owner_overlay(snap, account, &NibblePath::empty(), |layer| {
            layers.push(layer)
        });
        let by_index = layers.len() > TIP_INDEX_STRIDE && snap.tip_index_parts().is_some();
        let rows = layers
            .iter()
            .filter(|_| !by_index)
            .filter_map(|layer| layer.storage_by_account.get(&account))
            .collect();
        Self {
            snap,
            account,
            generation,
            layers,
            rows,
            wiped,
            by_index,
        }
    }

    pub(super) fn account(&self) -> AccountHash {
        self.account
    }

    /// The first answer from newest to oldest. An overlay that wiped the storage may hold what was
    /// written after the wipe, so it is asked before the wipe counts.
    fn newest<T>(
        &self,
        find: impl FnMut(&&'a CommitOverlay) -> Option<Option<T>>,
    ) -> OverlayHit<T> {
        match self.layers.iter().rev().find_map(find) {
            Some(found) => OverlayHit::Resolved(found),
            None if self.wiped => OverlayHit::Resolved(None),
            None => OverlayHit::Fallthrough,
        }
    }

    fn overlay_anchor(
        &self,
        prefix: CompactAnchorPrefix,
        colocated: bool,
    ) -> OverlayHit<(u64, SubtreeSummary)> {
        let (snap, account) = (self.snap, self.account);
        match (self.by_index, colocated) {
            (true, true) => snap.lookup_storage_anchor_colocated_overlay(account, prefix),
            (true, false) => snap.lookup_storage_anchor_overlay(account, prefix),
            (false, _) => self.newest(|layer| {
                if !layer.bloom.might_contain_storage_anchor(account, prefix) {
                    return None;
                }
                let anchors = if colocated {
                    &layer.storage_anchors_colocated
                } else {
                    &layer.storage_anchors
                };
                anchors.get(&(account, prefix)).cloned()
            }),
        }
    }

    fn overlay_slot(&self, slot: SlotHash) -> OverlayHit<FlatStorageRow> {
        if self.by_index {
            return self.snap.lookup_storage_slot_fast(self.account, slot);
        }
        self.newest(|layer| {
            if !layer.bloom.might_contain_slot(self.account, slot) {
                return None;
            }
            layer.storage_slots.get(&(self.account, slot)).copied()
        })
    }

    /// Counterpart of `lookup_storage_anchor_v2_routed`.
    pub(super) fn anchor(
        &self,
        prefix: NibblePath,
        colocated: bool,
    ) -> Result<Option<SubtreeSummary>> {
        let compact =
            CompactAnchorPrefix::from_nibble_path(&prefix).ok_or(CodecError::MalformedRlp(
                "storage anchor prefix depth exceeds CompactAnchorPrefix::MAX_LEN",
            ))?;
        match self.overlay_anchor(compact, colocated) {
            OverlayHit::Resolved(found) => Ok(found
                .filter(|&(generation, _)| generation == self.generation)
                .map(|(_, anchor)| anchor)),
            OverlayHit::Fallthrough => durable_storage_anchor(
                self.snap,
                self.account,
                self.generation,
                prefix,
                compact,
                colocated,
            ),
        }
    }

    /// Counterpart of `scan_account_storage_prefix_sorted_v2`: the live slots under `prefix`,
    /// sorted.
    pub(super) fn scan(&self, prefix: NibblePath) -> Result<Vec<(NibblePath, U256)>> {
        let mut durable = if self.wiped {
            Vec::new()
        } else {
            scan_durable_storage_prefix(self.snap, self.account, self.generation, prefix)?
        };
        let mut newest: HashMap<NibblePath, Option<U256>, FastBuildHasher> = HashMap::default();
        if self.by_index {
            collect_storage_overlay_rows(
                self.snap,
                self.account,
                self.generation,
                &prefix,
                &mut durable,
                &mut newest,
            );
        } else {
            for &(path, row) in self.rows.iter().flat_map(|rows| rows.in_prefix(&prefix)) {
                let live = row.filter(|row| row.storage_generation == self.generation);
                newest.insert(path, live.map(|row| row.value));
            }
        }
        if newest.is_empty() {
            return Ok(durable);
        }
        let mut newest: Vec<_> = newest.into_iter().collect();
        newest.sort_unstable_by_key(|&(path, _)| path);
        Ok(merge_sorted_kv(durable, &newest))
    }

    /// The live slots from `lo` to `hi`, both inclusive, sorted, or `None` if they lie in too many
    /// pages to read at once.
    pub(super) fn in_window(
        &self,
        lo: SlotHash,
        hi: SlotHash,
        leaves: &mut LeafOrder,
    ) -> Result<Option<Vec<(NibblePath, U256)>>> {
        let mut durable = Vec::new();
        if !self.wiped {
            let (first, last) = (
                DbKey::flat_storage(self.account, lo),
                DbKey::flat_storage(self.account, hi),
            );
            let fits = leaves.scan::<false>(self.snap, first, last, |key, value| {
                if key.tag == KeyTag::FlatStorage {
                    let row = FlatStorageRow::decode(value)?;
                    if row.storage_generation == self.generation {
                        durable.push((key.path.slice(64, 128), row.value));
                    }
                }
                Ok(())
            })?;
            if !fits {
                return Ok(None);
            }
        }
        let (lo, hi) = (NibblePath::from_h256(&lo.0), NibblePath::from_h256(&hi.0));
        let mut newest: HashMap<_, _, FastBuildHasher> = HashMap::default();
        for layer in &self.layers {
            let Some(rows) = layer.storage_by_account.get(&self.account) else {
                continue;
            };
            for &(path, row) in within(rows.in_prefix(&NibblePath::empty()), &lo, &hi) {
                let live = row.filter(|row| row.storage_generation == self.generation);
                newest.insert(path, live.map(|row| row.value));
            }
        }
        Ok(Some(merge(durable, newest)))
    }

    /// Counterpart of [`ReadSnapshot::storage`].
    pub(super) fn slot(&self, slot: SlotHash) -> Result<Option<U256>> {
        match self.overlay_slot(slot) {
            OverlayHit::Resolved(row) => Ok(row
                .filter(|row| row.storage_generation == self.generation)
                .map(|row| row.value)),
            OverlayHit::Fallthrough => {
                let filter = self.snap.storage_filter.as_ref();
                if filter.is_some_and(|f| !f.may_contain(self.account, slot)) {
                    return Ok(None);
                }
                self.snap
                    .durable_storage(self.account, self.generation, slot)
            }
        }
    }
}

impl ReadSnapshot {
    /// Accounts in the order of `accounts`, each as [`Self::account`] returns it.
    ///
    /// Distinct accounts are read once, in key order. The first failed read fails the batch.
    /// [`Self::multi_get_accounts`] instead joins the page reads of a cold batch and reports
    /// errors per key.
    pub fn get_accounts_batch(
        &self,
        accounts: &[AccountHash],
    ) -> Result<Vec<Option<AccountState>>> {
        read_in_key_order(accounts, |account| self.account(account))
    }

    /// Slot values in the order of `keys`, each as [`Self::storage`] returns it.
    ///
    /// Distinct slots are read once, in key order. The slots of an account share its storage
    /// generation and the overlays that touch it. The first failed read fails the batch.
    /// [`Self::multi_get_storage`] instead joins the page reads of a cold batch and reports errors
    /// per key.
    pub fn get_storage_batch(&self, keys: &[(AccountHash, SlotHash)]) -> Result<Vec<Option<U256>>> {
        if let &[(account, slot)] = keys {
            return Ok(vec![self.storage(account, slot)?]);
        }
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_unstable_by_key(|&i| keys[i]);
        let mut values = vec![None; keys.len()];
        for of_account in order.chunk_by(|&a, &b| keys[a].0 == keys[b].0) {
            let account = keys[of_account[0]].0;
            if of_account.len() == 1 {
                values[of_account[0]] = self.storage(account, keys[of_account[0]].1)?;
                continue;
            }
            let Some(generation) = self.owner_storage_gen(account)? else {
                continue;
            };
            let storage = AccountStorage::new(self, account, generation);
            for repeats in of_account.chunk_by(|&a, &b| keys[a].1 == keys[b].1) {
                let value = storage.slot(keys[repeats[0]].1)?;
                for &i in repeats {
                    values[i] = value;
                }
            }
        }
        Ok(values)
    }

    /// [`Self::get_storage_batch`] for `slots` of one account.
    pub fn get_storage_for_account_batch(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<Vec<Option<U256>>> {
        if slots.len() <= 1 {
            return slots
                .iter()
                .map(|&slot| self.storage(account, slot))
                .collect();
        }
        let Some(generation) = self.owner_storage_gen(account)? else {
            return Ok(vec![None; slots.len()]);
        };
        let storage = AccountStorage::new(self, account, generation);
        read_in_key_order(slots, |slot| storage.slot(slot))
    }
}

/// `read` each distinct key once, in ascending order, and return the values in the order of `keys`.
fn read_in_key_order<K: Copy + Ord, T: Copy>(
    keys: &[K],
    mut read: impl FnMut(K) -> Result<Option<T>>,
) -> Result<Vec<Option<T>>> {
    if let &[key] = keys {
        return Ok(vec![read(key)?]);
    }
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by_key(|&i| keys[i]);
    let mut values = vec![None; keys.len()];
    for repeats in order.chunk_by(|&a, &b| keys[a] == keys[b]) {
        let value = read(keys[repeats[0]])?;
        for &i in repeats {
            values[i] = value;
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests;
