//! Ordered reads of a key range at one snapshot, as a peer syncing the state asks for.

use super::{
    AccountHash, AccountState, AccountStorage, DbKey, FORMAT_MAJOR_V2, FlatAccountRow,
    FlatStorageRow, H256, KeyTag, NibblePath, OverlayHit, PageError, ReadSnapshot, Result,
    SlotHash, U256,
};
use crate::tree;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The rows of several overlays from one path to another, in order, the newest of each path.
///
/// Reads the sorted rows where they are, so its memory depends on the number of overlays only.
struct OverlayRows<'a, V> {
    /// The unread rows of each overlay.
    unread: Vec<&'a [(NibblePath, Option<V>)]>,
    /// The first unread path of every overlay that has one. Of equal paths, the newest overlay's
    /// comes first.
    heads: BinaryHeap<Reverse<(NibblePath, Reverse<usize>)>>,
}

impl<'a, V: Copy> OverlayRows<'a, V> {
    /// `overlays` holds the rows of each overlay sorted by path, oldest overlay first.
    fn new(
        overlays: impl Iterator<Item = &'a [(NibblePath, Option<V>)]>,
        first: &NibblePath,
        last: &NibblePath,
    ) -> Self {
        let unread: Vec<_> = overlays
            .map(|rows| {
                let start = rows.partition_point(|(path, _)| path < first);
                let len = rows[start..].partition_point(|(path, _)| path <= last);
                &rows[start..start + len]
            })
            .collect();
        let head = |(i, rows): (usize, &&[(NibblePath, _)])| {
            rows.first().map(|&(path, _)| Reverse((path, Reverse(i))))
        };
        let heads = unread.iter().enumerate().filter_map(head).collect();
        Self { unread, heads }
    }

    fn next_path(&self) -> Option<NibblePath> {
        self.heads.peek().map(|&Reverse((path, _))| path)
    }

    /// The row at [`Self::next_path`], `None` if the newest overlay deleted it.
    fn take(&mut self) -> Option<(NibblePath, Option<V>)> {
        let mut newest = None;
        while let Some(&Reverse((path, Reverse(i)))) = self.heads.peek() {
            if newest.is_some_and(|(taken, _)| taken != path) {
                break;
            }
            self.heads.pop();
            newest = newest.or(Some((path, self.unread[i][0].1)));
            self.unread[i] = &self.unread[i][1..];
            if let Some(&(path, _)) = self.unread[i].first() {
                self.heads.push(Reverse((path, Reverse(i))));
            }
        }
        newest
    }

    /// Gives `visit` the live rows before `path`, or all that are left. Returns what it returned
    /// last, or `true`.
    fn visit_before(
        &mut self,
        path: Option<&NibblePath>,
        visit: &mut impl FnMut(NibblePath, V) -> bool,
    ) -> bool {
        while self
            .next_path()
            .is_some_and(|next| path.is_none_or(|path| next < *path))
        {
            if let Some((path, Some(row))) = self.take()
                && !visit(path, row)
            {
                return false;
            }
        }
        true
    }

    /// Gives `visit` the durable row `(path, row)` after the live rows before it, or what the
    /// overlays have in its place.
    fn visit_durable(
        &mut self,
        path: NibblePath,
        row: V,
        visit: &mut impl FnMut(NibblePath, V) -> bool,
    ) -> bool {
        if !self.visit_before(Some(&path), visit) {
            return false;
        }
        if self.next_path() == Some(path) {
            let newest = self.take().and_then(|(_, row)| row);
            return newest.is_none_or(|row| visit(path, row));
        }
        visit(path, row)
    }
}

/// The key to look for accounts at once those before `end` have been read. If `end` is inside the
/// storage of an account, that is the next account's: the rest of a large storage is not read.
fn next_account_key(end: DbKey) -> Option<DbKey> {
    let after_an_account = end.path.len() > 64
        || (end.path.len() == 64 && (end.tag as u8) > (KeyTag::FlatAccount as u8));
    if !after_an_account {
        return Some(end);
    }
    let mut account = end.path.prefix_h256()?.0;
    for byte in account.iter_mut().rev() {
        let (next, overflowed) = byte.overflowing_add(1);
        *byte = next;
        if !overflowed {
            return Some(DbKey::flat_account(AccountHash(H256(account))));
        }
    }
    None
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

    /// Gives `on_row` the durable rows from `first` to `last`, both inclusive and in order, until
    /// it returns `false`. After each leaf, `next` maps the key that the leaf ends before to the
    /// one to go on from, or to `None` to stop.
    ///
    /// Holds the rows of one leaf at a time, as `decode` returns them.
    fn visit_durable_rows<R>(
        &self,
        first: DbKey,
        last: DbKey,
        decode: impl Fn(DbKey, &[u8]) -> Result<Option<R>>,
        next: impl Fn(DbKey) -> Option<DbKey>,
        mut on_row: impl FnMut(R) -> bool,
    ) -> Result<()> {
        let disk = &self.published.disk;
        let (mut from, mut rows) = (first, Vec::new());
        while from <= last {
            let mut decoded = Ok(());
            let (_, end) = tree::visit_leaf_at(
                disk.physical_root,
                disk.next_id,
                &from,
                self.store.as_ref(),
                &self.cache,
                |leaf| {
                    // Not the visitor's turn yet: it may read, and the cache is locked here.
                    let start = leaf.lower_bound(&from);
                    for i in start..leaf.upper_bound_from(start, &last) {
                        match leaf.with_value_at(i, |value| decode(leaf.key_at(i), value)) {
                            Ok(row) => rows.extend(row),
                            Err(error) => {
                                decoded = Err(error);
                                return;
                            }
                        }
                    }
                },
            )?;
            decoded?;
            for row in rows.drain(..) {
                if !on_row(row) {
                    return Ok(());
                }
            }
            match end.and_then(&next) {
                Some(key) => from = key,
                None => return Ok(()),
            }
        }
        Ok(())
    }

    /// The storage generation of `account`, read like the rows that are compared with it. A point
    /// read may take the leaf from the leaf directory or the answer from a cache of such reads, so
    /// one damaged leaf could hide the storage of an account that is in another.
    fn owner_storage_gen_checked(&self, account: AccountHash) -> Result<Option<u64>> {
        if let OverlayHit::Resolved(row) = self.lookup_account_fast(account) {
            return Ok(row.map(|row| row.storage_generation));
        }
        let (key, is_v6, mut generation) =
            (DbKey::flat_account(account), self.is_format_v6(), None);
        self.visit_durable_rows(
            key,
            key,
            |_, value| Ok(Some(FlatAccountRow::decode_for_format(value, is_v6)?.0)),
            |_| None,
            |row| {
                generation = Some(row.storage_generation);
                false
            },
        )?;
        Ok(generation)
    }

    /// Gives `visit` the live accounts from `first` to `last`, both inclusive, in the order of
    /// their hashes, until it returns `false`.
    ///
    /// Every account is the one [`Self::account`] returns. Pages are read one at a time as the
    /// walk gets to them, through the page cache, and one page of rows is held in memory, whatever
    /// the range holds.
    ///
    /// Fails with [`PageError::UnsupportedVersion`] on format v1. Each page the walk reads must fit
    /// the ones above it: a branch that points outside its part of the tree or to one page twice,
    /// or a leaf whose rows belong in another one, is an error such as
    /// [`PageError::KeysOutOfOrder`]. A checksum does not show that.
    ///
    /// This does not prove that the range is complete. Rows that are gone from a page that is
    /// otherwise in order leave no trace here, nor in a point read. If a separator moved within
    /// its bounds, a point read can still find a row through a leaf directory from before the
    /// damage, and this walk not. Only the Merkle proof of the range shows that it is complete.
    /// Snap clients check one for every range.
    pub fn visit_accounts_in_range(
        &self,
        first: AccountHash,
        last: AccountHash,
        mut visit: impl FnMut(AccountHash, AccountState) -> bool,
    ) -> Result<()> {
        self.check_range_reads()?;
        let mut visit = |path: NibblePath, account| visit(AccountHash(hash_of(&path)), account);
        let mut newer = OverlayRows::new(
            (self.overlays().iter()).map(|layer| layer.accounts_sorted.as_slice()),
            &NibblePath::from_account(first),
            &NibblePath::from_account(last),
        );
        let (is_v6, mut go_on) = (self.is_format_v6(), true);
        self.visit_durable_rows(
            DbKey::flat_account(first),
            DbKey::flat_account(last),
            |key, value| {
                if key.tag != KeyTag::FlatAccount {
                    return Ok(None);
                }
                let (row, _) = FlatAccountRow::decode_for_format(value, is_v6)?;
                Ok(Some((key.path, row.account)))
            },
            next_account_key,
            |(path, account)| {
                go_on = newer.visit_durable(path, account, &mut visit);
                go_on
            },
        )?;
        if go_on {
            newer.visit_before(None, &mut visit);
        }
        Ok(())
    }

    /// Gives `visit` the live slots of `account` from `first` to `last`, both inclusive, in the
    /// order of their hashes, until it returns `false`. Returns `false` if there is no such
    /// account, in which case nothing is visited.
    ///
    /// Every value is the one [`Self::storage`] returns. See [`Self::visit_accounts_in_range`]
    /// for the reads, the memory use and errors.
    pub fn visit_storage_in_range(
        &self,
        account: AccountHash,
        first: SlotHash,
        last: SlotHash,
        mut visit: impl FnMut(SlotHash, U256) -> bool,
    ) -> Result<bool> {
        self.check_range_reads()?;
        let Some(generation) = self.owner_storage_gen_checked(account)? else {
            return Ok(false);
        };
        // Rows of another storage generation are not live.
        let live = |row: FlatStorageRow| (row.storage_generation == generation).then_some(row);
        let mut visit = |path: NibblePath, row: FlatStorageRow| {
            live(row).is_none_or(|row| visit(SlotHash(hash_of(&path)), row.value))
        };
        let storage = AccountStorage::new(self, account, generation);
        let mut newer = OverlayRows::new(
            storage.sorted_rows(),
            &NibblePath::from_h256(&first.0),
            &NibblePath::from_h256(&last.0),
        );
        let mut go_on = true;
        if !storage.is_wiped() {
            self.visit_durable_rows(
                DbKey::flat_storage(account, first),
                DbKey::flat_storage(account, last),
                |key, value| {
                    if key.tag != KeyTag::FlatStorage {
                        return Ok(None);
                    }
                    let row = live(FlatStorageRow::decode(value)?);
                    Ok(row.map(|row| (key.path.slice(64, 128), row)))
                },
                Some,
                |(path, row)| {
                    go_on = newer.visit_durable(path, row, &mut visit);
                    go_on
                },
            )?;
        }
        if go_on {
            newer.visit_before(None, &mut visit);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
