//! Ordered reads of a key range at one snapshot, as a peer syncing the state asks for.

use super::{
    AccountHash, AccountState, AccountStorage, DbKey, FastBuildHasher, H256, NibblePath,
    ReadSnapshot, Result, SlotHash, U256, merge_sorted_kv, scan_durable_accounts,
};
use std::collections::HashMap;

/// A window that gave fewer rows than this makes the next one 16 times as wide.
const FEW_ROWS: usize = 64;
/// A window that gave more rows than this halves the next one until windows are small again.
const MANY_ROWS: usize = 2048;
/// Bits of the first window. The keys are hashes, so 2^40 rows spread evenly would put 65,536 in
/// it, and the 2^28 accounts of Mainnet put 16.
const FIRST_WINDOW_BITS: u32 = 232;

/// Splits `first..=last` into adjacent windows whose width follows how many rows the last one had,
/// so that a walk that stops early has read little more than it used, whatever the density.
struct Windows {
    next: Option<[u8; 32]>,
    last: [u8; 32],
    bits: u32,
}

impl Windows {
    fn new(first: H256, last: H256) -> Self {
        Self {
            next: (first <= last).then_some(first.0),
            last: last.0,
            bits: FIRST_WINDOW_BITS,
        }
    }

    /// The bounds of the next window, both inclusive.
    fn take(&mut self) -> Option<([u8; 32], [u8; 32])> {
        let lo = self.next?;
        let hi = window_end(lo, self.bits).min(self.last);
        self.next = if hi < self.last { successor(hi) } else { None };
        Some((lo, hi))
    }

    fn adapt(&mut self, rows: usize) {
        if rows < FEW_ROWS {
            self.bits = (self.bits + 4).min(256);
        } else if rows > MANY_ROWS {
            self.bits = self
                .bits
                .saturating_sub(rows.div_ceil(MANY_ROWS).ilog2().max(1));
        }
    }
}

/// `lo + 2^bits - 1`, or the greatest key if that is less.
fn window_end(lo: [u8; 32], bits: u32) -> [u8; 32] {
    let mut width = [0u8; 32];
    for bit in 0..bits.min(256) as usize {
        width[31 - bit / 8] |= 1 << (bit % 8);
    }
    let mut end = [0u8; 32];
    let mut carry = 0u16;
    for i in (0..32).rev() {
        let sum = u16::from(lo[i]) + u16::from(width[i]) + carry;
        end[i] = sum.to_le_bytes()[0];
        carry = sum >> 8;
    }
    if carry != 0 { [0xff; 32] } else { end }
}

fn successor(mut key: [u8; 32]) -> Option<[u8; 32]> {
    for byte in key.iter_mut().rev() {
        let (next, overflowed) = byte.overflowing_add(1);
        *byte = next;
        if !overflowed {
            return Some(key);
        }
    }
    None
}

/// The part of `rows`, sorted by path, within `lo..=hi`.
pub(super) fn within<'a, V>(
    rows: &'a [(NibblePath, V)],
    lo: &NibblePath,
    hi: &NibblePath,
) -> &'a [(NibblePath, V)] {
    let start = rows.partition_point(|(path, _)| path < lo);
    let len = rows[start..].partition_point(|(path, _)| path <= hi);
    &rows[start..start + len]
}

/// `durable` with the newest overlay rows, `None` for a deleted one, applied to it.
pub(super) fn merge<V: Copy>(
    durable: Vec<(NibblePath, V)>,
    newest: HashMap<NibblePath, Option<V>, FastBuildHasher>,
) -> Vec<(NibblePath, V)> {
    let mut newest: Vec<_> = newest.into_iter().collect();
    newest.sort_unstable_by_key(|&(path, _)| path);
    merge_sorted_kv(durable, &newest)
}

fn hash_of(path: &NibblePath) -> H256 {
    path.prefix_h256().expect("a path of 64 nibbles")
}

impl ReadSnapshot {
    /// Gives `visit` the live accounts from `first` to `last`, both inclusive, in the order of
    /// their hashes, until it returns `false`.
    ///
    /// Every account is the one [`Self::account`] returns. Memory use is bounded by the rows of
    /// one window of keys, not by those of the range. Pages that are not cached are read and
    /// admitted to the cache like those of any other read.
    pub fn visit_accounts_in_range(
        &self,
        first: AccountHash,
        last: AccountHash,
        mut visit: impl FnMut(AccountHash, AccountState) -> bool,
    ) -> Result<()> {
        let mut windows = Windows::new(first.0, last.0);
        while let Some((lo, hi)) = windows.take() {
            let rows = self.accounts_in_window(AccountHash(H256(lo)), AccountHash(H256(hi)))?;
            windows.adapt(rows.len());
            for (path, account) in &rows {
                if !visit(AccountHash(hash_of(path)), *account) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn accounts_in_window(
        &self,
        lo: AccountHash,
        hi: AccountHash,
    ) -> Result<Vec<(NibblePath, AccountState)>> {
        let durable =
            scan_durable_accounts(self, DbKey::flat_account(lo), DbKey::flat_account(hi))?;
        let (lo, hi) = (NibblePath::from_account(lo), NibblePath::from_account(hi));
        let mut newest: HashMap<_, _, FastBuildHasher> = HashMap::default();
        for layer in self.overlays() {
            newest.extend(within(&layer.accounts_sorted, &lo, &hi).iter().copied());
        }
        Ok(merge(durable, newest))
    }

    /// Gives `visit` the live slots of `account` from `first` to `last`, both inclusive, in the
    /// order of their hashes, until it returns `false`. Returns `false` if there is no such
    /// account, in which case nothing is visited.
    ///
    /// Every value is the one [`Self::storage`] returns. See [`Self::visit_accounts_in_range`]
    /// for the memory use and the page cache.
    pub fn visit_storage_in_range(
        &self,
        account: AccountHash,
        first: SlotHash,
        last: SlotHash,
        mut visit: impl FnMut(SlotHash, U256) -> bool,
    ) -> Result<bool> {
        let Some(generation) = self.owner_storage_gen(account)? else {
            return Ok(false);
        };
        let storage = AccountStorage::new(self, account, generation);
        let mut windows = Windows::new(first.0, last.0);
        while let Some((lo, hi)) = windows.take() {
            let rows = storage.in_window(SlotHash(H256(lo)), SlotHash(H256(hi)))?;
            windows.adapt(rows.len());
            for (path, value) in &rows {
                if !visit(SlotHash(hash_of(path)), *value) {
                    return Ok(true);
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
