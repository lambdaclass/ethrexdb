//! State tries above the depth-three anchors, kept for the proofs of recent snapshots.

use super::{CachedTipL2, H256, PageRef, ReadSnapshot};
use crate::merkle_v2::UpperStateTrie;
use arc_swap::ArcSwapOption;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Everything the depth-three anchors of a canonical snapshot depend on.
///
/// Overlay incarnations are never reused, so a rollback that replays the same `BlockId`, a
/// checkpoint and a compaction all lead to another key. An entry is never served for a state it
/// was not built from, whether or not it was cleared in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UpperTrieKey {
    state_root: H256,
    physical_root: PageRef,
    disk_generation: u64,
    overlay_end: usize,
    incarnation: u64,
}

impl ReadSnapshot {
    /// `None` on a private branch. All its overlays have incarnation 0, which does not tell them
    /// from the overlays of another branch.
    pub(super) fn upper_trie_key(&self) -> Option<UpperTrieKey> {
        let incarnation = self.incarnation();
        if self.overlay_end > 0 && incarnation == 0 {
            return None;
        }
        Some(UpperTrieKey {
            state_root: self.state_root(),
            physical_root: self.published.disk.physical_root,
            disk_generation: self.published.disk.generation,
            overlay_end: self.overlay_end,
            incarnation,
        })
    }
}

struct CachedUpperStateTrie {
    key: UpperTrieKey,
    trie: Arc<UpperStateTrie>,
}

/// The upper state trie of the canonical tip, read without a lock, and those of at most
/// [`Self::RECENT`] other snapshots.
///
/// A trie holds its 4,096 anchors and up to 273 encoded branch nodes, half a megabyte. It also
/// keeps alive the split children of anchors that no overlay or checkpoint holds any more.
pub(super) struct UpperProofCache {
    tip: ArcSwapOption<CachedUpperStateTrie>,
    /// Most recently used first. Every insertion holds this lock.
    recent: Mutex<VecDeque<Arc<CachedUpperStateTrie>>>,
    /// Levels that commits already combined for the canonical tip.
    pub(super) tip_levels: Arc<ArcSwapOption<CachedTipL2>>,
}

impl UpperProofCache {
    const RECENT: usize = 8;

    pub(super) fn new(tip_levels: Arc<ArcSwapOption<CachedTipL2>>) -> Self {
        Self {
            tip: ArcSwapOption::empty(),
            recent: Mutex::new(VecDeque::new()),
            tip_levels,
        }
    }

    fn lock_recent(&self) -> std::sync::MutexGuard<'_, VecDeque<Arc<CachedUpperStateTrie>>> {
        // No code that can panic runs between two changes of the list.
        self.recent.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The trie stored under exactly `key`. `at_tip` is whether its snapshot was the canonical tip
    /// when it was pinned.
    pub(super) fn get(&self, key: &UpperTrieKey, at_tip: bool) -> Option<Arc<UpperStateTrie>> {
        if let Some(tip) = self.tip.load().as_ref()
            && tip.key == *key
        {
            return Some(Arc::clone(&tip.trie));
        }
        self.get_recent(&mut self.lock_recent(), key, at_tip)
    }

    fn get_recent(
        &self,
        recent: &mut VecDeque<Arc<CachedUpperStateTrie>>,
        key: &UpperTrieKey,
        at_tip: bool,
    ) -> Option<Arc<UpperStateTrie>> {
        let at = recent.iter().position(|entry| entry.key == *key)?;
        let entry = recent.remove(at)?;
        let trie = Arc::clone(&entry.trie);
        // A rollback leaves the slot empty and makes a recent block the tip again.
        if at_tip && self.tip.load().is_none() {
            self.tip.store(Some(entry));
        } else {
            recent.push_front(entry);
        }
        Some(trie)
    }

    /// Store `trie`, which must have been built from the snapshot of `key`, and return the one to
    /// use: another thread may have stored the same trie first.
    pub(super) fn insert(
        &self,
        key: UpperTrieKey,
        at_tip: bool,
        trie: Arc<UpperStateTrie>,
    ) -> Arc<UpperStateTrie> {
        let mut recent = self.lock_recent();
        let tip = self.tip.load_full();
        if let Some(tip) = &tip
            && tip.key == key
        {
            return Arc::clone(&tip.trie);
        }
        if let Some(stored) = self.get_recent(&mut recent, &key, at_tip) {
            return stored;
        }
        let entry = Arc::new(CachedUpperStateTrie {
            key,
            trie: Arc::clone(&trie),
        });
        // A reader that pinned an older tip does not displace a newer one, including after a
        // checkpoint-to-head preserves `incarnation` while advancing `disk_generation`.
        let newest = tip.is_none_or(|tip| {
            (tip.key.disk_generation, tip.key.incarnation)
                <= (key.disk_generation, key.incarnation)
        });
        let parked = if at_tip && newest {
            self.tip.swap(Some(entry))
        } else {
            Some(entry)
        };
        if let Some(parked) = parked {
            recent.push_front(parked);
        }
        let evicted = (recent.len() > Self::RECENT).then(|| recent.pop_back());
        // Freeing thousands of anchors does not need the lock.
        drop(recent);
        drop(evicted);
        trie
    }

    /// Forget the tip, after a rollback or a commit without anchors.
    pub(super) fn clear_tip(&self) {
        let recent = self.lock_recent();
        let old_tip = self.tip.swap(None);
        drop(recent);
        drop(old_tip);
    }

    /// Forget every trie, after the durable version changed and with it the key of each block.
    pub(super) fn clear(&self) {
        let mut recent = self.lock_recent();
        let old_tip = self.tip.swap(None);
        let dropped = std::mem::take(&mut *recent);
        drop(recent);
        drop(old_tip);
        drop(dropped);
    }
}

#[cfg(test)]
mod tests;
