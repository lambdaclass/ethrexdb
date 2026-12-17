//! Split work only at authenticated, already-resolved interior storage branches.
//! All pieces belong to the same pinned parent. No worker waits on another worker.

use super::{
    AccountHash, AnchorDeltaVec, CompactAnchorPrefix, NibblePath, PrefetchedStorageAnchors,
    SpeculativeStorageChildEntry, SubtreeSummary, U256,
};

type Mutation = (NibblePath, Option<U256>);

/// Limit the additional planner work per block, including unsuccessful probes.
/// A charge covers every possible task emitted for one branch. Descending into
/// one child costs another charge. Never allocate a 256-entry fanout table.
pub(super) struct SplitBudget(usize);

impl SplitBudget {
    pub fn new(workers: usize) -> Self {
        Self(if workers < 2 { 0 } else { workers.min(16) * 8 })
    }

    fn charge(&mut self, jobs: usize) -> bool {
        if jobs == 0 || jobs > self.0 {
            return false;
        }
        self.0 -= jobs;
        true
    }

    /// Keep just the busiest candidates. Ordering small (length, index)
    /// pairs leaves the authoritative work items and receipt order alone.
    pub fn stage_warm(
        &mut self,
        snap: &super::ReadSnapshot,
        items: &[super::StorageWorkItem],
        ram: &mut PrefetchedStorageAnchors,
    ) {
        use std::cmp::Reverse;
        let mut top = std::collections::BinaryHeap::new();
        for (index, item) in items.iter().enumerate() {
            if item.is_fresh_or_wiped || item.sorted_muts.len() < 8 || item.root_anchor.is_none() {
                continue;
            }
            top.push(Reverse((item.sorted_muts.len(), index)));
            if top.len() > 16 {
                top.pop();
            }
        }
        for Reverse((_, index)) in top.into_sorted_vec() {
            if self.0 == 0 {
                break;
            }
            self.stage(snap, &items[index], ram);
        }
    }

    /// Probe only the current parent overlays and generation-bound cache.
    /// A cache miss, tombstone, co-located leaf or stale generation leaves
    /// resolution to the ordinary pinned worker. No planner disk I/O.
    fn stage(
        &mut self,
        snap: &super::ReadSnapshot,
        item: &super::StorageWorkItem,
        ram: &mut PrefetchedStorageAnchors,
    ) {
        let Some(root) = item
            .root_anchor
            .as_ref()
            .and_then(SubtreeSummary::inline_children)
        else {
            return;
        };
        for sub in groups(&item.sorted_muts, 0) {
            if self.0 == 0 {
                break;
            }
            let child = &root[sub[0].0.get(0) as usize];
            let Some((key, branch)) = self.probe(snap, item, child, sub, 1) else {
                continue;
            };
            if let Some(children) = branch.inline_children() {
                for group in groups(sub, 1) {
                    let next = &children[group[0].0.get(1) as usize];
                    if let Some((key, summary)) = self.probe(snap, item, next, group, 2) {
                        ram.insert((item.acct, key), Some((item.new_gen, summary)));
                    }
                }
                ram.insert((item.acct, key), Some((item.new_gen, branch)));
            }
        }
    }

    fn probe(
        &mut self,
        snap: &super::ReadSnapshot,
        item: &super::StorageWorkItem,
        child: &SubtreeSummary,
        sub: &[Mutation],
        depth: usize,
    ) -> Option<(CompactAnchorPrefix, SubtreeSummary)> {
        if self.0 == 0 || sub.len() < 8 || !child.is_split() || child.is_colocated_split() {
            return None;
        }
        let jobs = groups(sub, depth).count();
        if (depth == 2 && jobs == 1) || !self.charge(jobs) {
            return None;
        }
        let prefix = CompactAnchorPrefix::from_path_prefix(&sub[0].0, depth);
        let (generation, summary) = match super::lookup_storage_anchor_in_overlays_with_bloom(
            snap.overlays(),
            snap.published.bloom.as_deref(),
            item.acct,
            prefix,
        ) {
            super::OverlayHit::Resolved(value) => value,
            super::OverlayHit::Fallthrough => super::snap_deep_cache(snap)
                .and_then(|cache| cache.get_storage_compact(item.acct, prefix)),
        }?;
        (generation == item.new_gen).then_some((prefix, summary))
    }

    /// Fresh generations have no authoritative parent subtree. Only live
    /// values contribute to the new trie. Split at the root when the normal
    /// v6 builder would emit an anchor and at least two children are dirty.
    pub fn fresh(&mut self, writes: &[Mutation]) -> bool {
        if self.0 < 16 || writes.len() < 64 {
            return false;
        }
        let mut mask = 0u16;
        let mut live = 0;
        for (path, value) in writes {
            if value.is_some() {
                live += 1;
                mask |= 1 << path.get(0);
                if live > super::V6_STORAGE_SPLIT_THRESHOLD && mask.count_ones() >= 2 {
                    // Charge for all possible first-level children, including
                    // groups later in the input that have not been scanned.
                    return self.charge(16);
                }
            }
        }
        false
    }
}

/// A D=1 or D=2 branch whose children will be filled by the worker results.
pub(super) struct SplitBranch {
    pub parent: usize,
    pub prefix: NibblePath,
    pub children: Box<[SubtreeSummary; 16]>,
}

pub(super) struct StorageChild {
    pub parent: usize,
    pub acct: AccountHash,
    pub generation: u64,
    pub prefix: NibblePath,
    pub known: Option<SubtreeSummary>,
    pub colocated: bool,
    pub weight: usize,
    pub mutations: Vec<Mutation>,
}

impl StorageChild {
    pub fn new(
        parent: usize,
        acct: AccountHash,
        generation: u64,
        depth: usize,
        child: &SubtreeSummary,
        mutations: &[Mutation],
    ) -> Self {
        Self {
            parent,
            acct,
            generation,
            prefix: mutations[0].0.slice(0, depth),
            known: (!child.is_split()).then(|| child.clone()),
            colocated: child.is_colocated_split(),
            weight: mutations.len(),
            mutations: mutations.to_vec(),
        }
    }
}

/// Only expand a heavy D=2 task if it carries at least half a worker's
/// share of the outstanding mutations. This bounds the extra split parents
/// to twice the parallelism, with at most 16 independent jobs per parent.
pub(super) fn deep_threshold(mutations: usize, workers: usize) -> usize {
    if workers < 2 {
        return usize::MAX;
    }
    mutations.div_ceil(workers.saturating_mul(2)).max(32)
}

pub(super) struct StoragePlan<'a> {
    pub acct: AccountHash,
    pub generation: u64,
    pub ram: &'a PrefetchedStorageAnchors,
    pub threshold: usize,
}

impl<'a> StoragePlan<'a> {
    fn interior(
        &self,
        child: &SubtreeSummary,
        path: &NibblePath,
        depth: usize,
    ) -> Option<&'a [SubtreeSummary; 16]> {
        if !child.is_split() || child.is_colocated_split() {
            return None;
        }
        let cp = CompactAnchorPrefix::from_path_prefix(path, depth);
        let (generation, branch) = self.ram.get(&(self.acct, cp))?.as_ref()?;
        if *generation != self.generation {
            return None;
        }
        branch.inline_children()
    }

    pub fn d3(&self, child: &SubtreeSummary, sub: &[Mutation]) -> Option<&'a [SubtreeSummary; 16]> {
        if sub.len() < self.threshold || sub.first()?.0.get(2) == sub.last()?.0.get(2) {
            return None;
        }
        self.interior(child, &sub[0].0, 2)
    }

    /// Preserve the existing 8-slot D=2 split. A single dirty D=2 branch
    /// may still fan out one level deeper if writes concentrate under it.
    pub fn d2(
        &self,
        child: &SubtreeSummary,
        sub: &[Mutation],
        can_reuse: bool,
    ) -> Option<&'a [SubtreeSummary; 16]> {
        if sub.len() < 8 && !(can_reuse && sub.len() >= 2) {
            return None;
        }
        let first = &sub[0].0;
        let next = first.get(1) as usize;
        let children = self.interior(child, first, 1)?;
        if first.get(1) == sub[sub.len() - 1].0.get(1) {
            self.d3(&children[next], sub)?;
        }
        Some(children)
    }

    /// A speculative D=1 result contains the compact child summaries and all
    /// emitted deltas. Retain only D=2 slices with identical ordered writes,
    /// including deletes. Never copy the D=1 transition: it depends on *all*
    /// current children and must be re-emitted after the misses complete.
    pub fn reuse(
        &self,
        prior: &SpeculativeStorageChildEntry,
        sub: &[Mutation],
        children: &mut [SubtreeSummary; 16],
        anchors: &mut AnchorDeltaVec,
    ) -> u16 {
        if prior.expected_gen != self.generation {
            return 0;
        }
        let Some(previous) = prior.summary.inline_children() else {
            return 0;
        };
        let mut mask = 0u16;
        let mut old = prior.sorted_sub_muts.as_slice();
        for group in groups(sub, 1) {
            let nib = group[0].0.get(1);
            let start = old.partition_point(|(key, _)| key.get(1) < nib);
            old = &old[start..];
            let len = old.partition_point(|(key, _)| key.get(1) == nib);
            if old[..len] == *group {
                children[nib as usize] = previous[nib as usize].clone();
                mask |= 1 << nib;
            }
            old = &old[len..];
        }
        if mask != 0 {
            anchors.extend(
                prior
                    .anchors
                    .iter()
                    .filter(|a| a.prefix.len() >= 2 && mask & (1 << a.prefix.get(1)) != 0)
                    .cloned(),
            );
        }
        mask
    }
}

pub(super) fn groups(sub: &[Mutation], depth: usize) -> impl Iterator<Item = &[Mutation]> {
    sub.chunk_by(move |a, b| a.0.get(depth) == b.0.get(depth))
}

#[cfg(test)]
mod tests {
    use super::deep_threshold;

    #[test]
    fn extra_tasks_are_bounded_even_with_extreme_parallelism() {
        for (workers, cap) in [
            (0, 0),
            (1, 0),
            (2, 16),
            (6, 48),
            (16, 128),
            (usize::MAX, 128),
        ] {
            let mut budget = super::SplitBudget::new(workers);
            assert!(!budget.charge(usize::MAX));
            assert!(!budget.charge(0));
            for _ in 0..cap / 16 {
                assert!(budget.charge(16));
            }
            assert!(!budget.charge(1));
        }
    }

    #[test]
    fn deep_splits_require_parallelism_and_bound_the_number_of_parents() {
        assert_eq!(deep_threshold(256, 1), usize::MAX);
        assert_eq!(deep_threshold(8, 6), 32);
        assert_eq!(deep_threshold(384, 6), 32);
        assert_eq!(deep_threshold(385, 6), 33);
    }
}
