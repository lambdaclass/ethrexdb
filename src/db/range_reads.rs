//! Ordered reads of a key range at one snapshot, as a peer syncing the state asks for.

use super::{
    AccountHash, AccountState, AccountStorage, DbKey, FORMAT_MAJOR_V2, FastBuildHasher,
    FlatAccountRow, H256, NibblePath, PageError, ROWS_OUT_OF_ORDER, ReadSnapshot, Result, SlotHash,
    U256, merge_sorted_kv,
};
use crate::tree::{self, ScannedRow, TreeReadCtx};
use std::collections::HashMap;

/// A window that gave fewer rows than this makes the next one 16 times as wide.
const FEW_ROWS: usize = 64;
/// A window that gave more rows than this halves the next one until windows are small again.
const MANY_ROWS: usize = 2048;
/// Bits of the first window. The keys are hashes, so 2^40 rows spread evenly would put 65,536 in
/// it, and the 2^28 accounts of Mainnet put 16.
const FIRST_WINDOW_BITS: u32 = 232;
/// Pages of rows read for one window. A window that needs more is narrowed before any is read, so
/// this bounds the memory of a walk however the keys are spread. One key is never in more than two.
const MAX_LEAVES: usize = 512;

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

    /// Takes back the window that began at `lo` and makes the next one narrower.
    fn retry_narrower(&mut self, lo: [u8; 32]) {
        self.next = Some(lo);
        self.bits = self.bits.saturating_sub(4);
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

/// Checks that the leaves a walk opens follow each other in key order.
///
/// Decoding a leaf checks the order inside it only. If two leaves traded rows, each window would
/// leave out the row that is not where it belongs, as each scan only returns keys of its range. So
/// this compares whole leaves, also across windows.
#[derive(Default)]
pub(super) struct LeafOrder(Option<(DbKey, DbKey)>);

impl LeafOrder {
    /// The next window may open the last leaf again.
    fn follows(&mut self, first: DbKey, last: DbKey) -> bool {
        let previous = self.0.replace((first, last));
        previous.is_none_or(|leaf| leaf == (first, last) || leaf.1 < first)
    }

    /// Gives `visit` the durable rows from `lo` to `hi`, both inclusive. Returns `false`, having
    /// visited none, if they lie in more than [`MAX_LEAVES`] pages.
    pub(super) fn scan<const ACCOUNT_ONLY: bool>(
        &mut self,
        snap: &ReadSnapshot,
        lo: DbKey,
        hi: DbKey,
        mut visit: impl FnMut(DbKey, &[u8]) -> Result<()>,
    ) -> Result<bool> {
        let disk = &snap.published.disk;
        let ctx = TreeReadCtx::new(
            disk.physical_root,
            disk.next_id,
            snap.store.as_ref(),
            &snap.cache,
            snap.jump_table.as_deref(),
            snap.published.lidx.as_deref(),
        );
        let mut result = Ok(());
        let fits = tree::scan_rows_bounded::<ACCOUNT_ONLY>(&ctx, lo, hi, MAX_LEAVES, |scanned| {
            if result.is_err() {
                return;
            }
            result = match scanned {
                ScannedRow::Leaf(first, last) if !self.follows(first, last) => {
                    Err(ROWS_OUT_OF_ORDER.into())
                }
                ScannedRow::Leaf(..) => Ok(()),
                ScannedRow::Row(key, value) => visit(key, value),
            };
        })?;
        result.map(|()| fits)
    }
}

fn hash_of(path: &NibblePath) -> H256 {
    path.prefix_h256().expect("a path of 64 nibbles")
}

impl ReadSnapshot {
    /// Overlays of format v1 have no sorted index of their rows, which these reads need.
    fn check_range_reads(&self) -> Result<()> {
        if self.format_major < FORMAT_MAJOR_V2 {
            return Err(PageError::UnsupportedVersion {
                major: self.format_major,
                minor: crate::page::FORMAT_MINOR,
            }
            .into());
        }
        Ok(())
    }

    /// Gives `visit` the live accounts from `first` to `last`, both inclusive, in the order of
    /// their hashes, until it returns `false`.
    ///
    /// Every account is the one [`Self::account`] returns. The range is read in windows of keys of
    /// at most 512 pages each, so the memory use does not depend on how many rows the range holds
    /// or how they are spread. Pages that are not cached are read and admitted to the cache like
    /// those of any other read.
    ///
    /// Fails with [`PageError::UnsupportedVersion`] on format v1, and with a codec error if pages
    /// it reads hold rows out of order. A row that belongs just before `first` is not looked for:
    /// a proof of `first` from [`Self::get_proof_v2`] covers that.
    pub fn visit_accounts_in_range(
        &self,
        first: AccountHash,
        last: AccountHash,
        mut visit: impl FnMut(AccountHash, AccountState) -> bool,
    ) -> Result<()> {
        self.check_range_reads()?;
        let mut leaves = LeafOrder::default();
        let mut windows = Windows::new(first.0, last.0);
        while let Some((lo, hi)) = windows.take() {
            let window = (AccountHash(H256(lo)), AccountHash(H256(hi)));
            let Some(rows) = self.accounts_in_window(window.0, window.1, &mut leaves)? else {
                windows.retry_narrower(lo);
                continue;
            };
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
        leaves: &mut LeafOrder,
    ) -> Result<Option<Vec<(NibblePath, AccountState)>>> {
        let mut durable = Vec::new();
        let (first, last) = (DbKey::flat_account(lo), DbKey::flat_account(hi));
        let fits = leaves.scan::<true>(self, first, last, |key, value| {
            let (row, _) = FlatAccountRow::decode_for_format(value, self.is_format_v6())?;
            durable.push((key.path, row.account));
            Ok(())
        })?;
        if !fits {
            return Ok(None);
        }
        let (lo, hi) = (NibblePath::from_account(lo), NibblePath::from_account(hi));
        let mut newest: HashMap<_, _, FastBuildHasher> = HashMap::default();
        for layer in self.overlays() {
            newest.extend(within(&layer.accounts_sorted, &lo, &hi).iter().copied());
        }
        Ok(Some(merge(durable, newest)))
    }

    /// Gives `visit` the live slots of `account` from `first` to `last`, both inclusive, in the
    /// order of their hashes, until it returns `false`. Returns `false` if there is no such
    /// account, in which case nothing is visited.
    ///
    /// Every value is the one [`Self::storage`] returns. See [`Self::visit_accounts_in_range`]
    /// for the memory use, the page cache and errors.
    pub fn visit_storage_in_range(
        &self,
        account: AccountHash,
        first: SlotHash,
        last: SlotHash,
        mut visit: impl FnMut(SlotHash, U256) -> bool,
    ) -> Result<bool> {
        self.check_range_reads()?;
        let Some(generation) = self.owner_storage_gen(account)? else {
            return Ok(false);
        };
        let storage = AccountStorage::new(self, account, generation);
        let mut leaves = LeafOrder::default();
        let mut windows = Windows::new(first.0, last.0);
        while let Some((lo, hi)) = windows.take() {
            let window = (SlotHash(H256(lo)), SlotHash(H256(hi)));
            let Some(rows) = storage.in_window(window.0, window.1, &mut leaves)? else {
                windows.retry_narrower(lo);
                continue;
            };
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
