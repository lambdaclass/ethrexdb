//! Split work only at authenticated, already-resolved interior storage branches.
//! All pieces belong to the same pinned parent. No worker waits on another worker.

use super::{
    AccountHash, AnchorDeltaVec, CompactAnchorPrefix, InlineChild, NibblePath,
    PrefetchedStorageAnchors, SpeculativeStorageChildEntry, SplitChildren16, SubtreeSummary, U256,
};

type Mutation = (NibblePath, Option<U256>);

/// A D=1 or D=2 branch whose children will be filled by the worker results.
pub(super) struct SplitBranch {
    pub parent: usize,
    pub prefix: NibblePath,
    pub children: SplitChildren16,
}

pub(super) struct StorageChild {
    pub parent: usize,
    pub acct: AccountHash,
    pub generation: u64,
    pub prefix: NibblePath,
    pub known: Option<SubtreeSummary>,
    pub colocated: bool,
    pub mutations: Vec<Mutation>,
}

impl StorageChild {
    pub fn new(
        parent: usize,
        acct: AccountHash,
        generation: u64,
        depth: usize,
        parent_children: &SplitChildren16,
        nib: usize,
        mutations: &[Mutation],
    ) -> Self {
        let child = &parent_children[nib];
        Self {
            parent,
            acct,
            generation,
            prefix: mutations[0].0.slice(0, depth),
            known: (!child.is_split()).then(|| parent_children.get_summary(nib)),
            colocated: child.is_colocated_split(),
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
        child: &InlineChild,
        path: &NibblePath,
        depth: usize,
    ) -> Option<&'a SplitChildren16> {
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

    pub fn d3(&self, child: &InlineChild, sub: &[Mutation]) -> Option<&'a SplitChildren16> {
        if sub.len() < self.threshold || sub.first()?.0.get(2) == sub.last()?.0.get(2) {
            return None;
        }
        self.interior(child, &sub[0].0, 2)
    }

    /// Preserve the existing 8-slot D=2 split. A single dirty D=2 branch
    /// may still fan out one level deeper if writes concentrate under it.
    pub fn d2(
        &self,
        child: &InlineChild,
        sub: &[Mutation],
        can_reuse: bool,
    ) -> Option<&'a SplitChildren16> {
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
        children: &mut SplitChildren16,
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
                let n = nib as usize;
                children.set_slot(n, previous.get_summary(n));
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
    fn deep_splits_require_parallelism_and_bound_the_number_of_parents() {
        assert_eq!(deep_threshold(256, 1), usize::MAX);
        assert_eq!(deep_threshold(8, 6), 32);
        assert_eq!(deep_threshold(384, 6), 32);
        assert_eq!(deep_threshold(385, 6), 33);
    }
}
