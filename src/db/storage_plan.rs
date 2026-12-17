//! Split work only at authenticated, already-resolved interior storage branches.
//! All pieces belong to the same pinned parent. No worker waits on another worker.

use super::{
    AccountHash, AnchorDeltaVec, CompactAnchorPrefix, NibblePath, PrefetchedStorageAnchors,
    SpeculativeStorageChildEntry, SubtreeSummary, U256,
};

type Mutation = (NibblePath, Option<U256>);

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
    pub fn d2<'b>(
        &'b self,
        child: &SubtreeSummary,
        sub: &[Mutation],
        prior: Option<&'b SpeculativeStorageChildEntry>,
    ) -> Option<&'b [SubtreeSummary; 16]> {
        if sub.len() < 8 && !(prior.is_some() && sub.len() >= 2) {
            return None;
        }
        let first = &sub[0].0;
        let next = first.get(1) as usize;
        let children = self.interior(child, first, 1).or_else(|| {
            // The warm path skips the anchor wave. A speculative D=1 branch
            // can seed this reduction only when every prior edit is reused.
            // Every new D=2 group then starts from an untouched parent child.
            let prior = prior?;
            if !child.is_split()
                || child.is_colocated_split()
                || prior.expected_gen != self.generation
                || prior.summary.is_leaf_split()
                || self
                    .ram
                    .contains_key(&(self.acct, CompactAnchorPrefix::from_path_prefix(first, 1)))
                || !extends_by_disjoint_groups(&prior.sorted_sub_muts, sub)
            {
                return None;
            }
            prior.summary.inline_children()
        })?;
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

/// Both slices are canonical writes for a single D=1 prefix. Comparing
/// entire groups also rejects a new write inside a previously edited child.
fn extends_by_disjoint_groups(previous: &[Mutation], current: &[Mutation]) -> bool {
    if previous.is_empty() || previous.len() >= current.len() {
        return false;
    }
    let mut remaining = groups(previous, 1).peekable();
    for group in groups(current, 1) {
        let Some(&old) = remaining.peek() else {
            return true;
        };
        if old[0].0.get(1) == group[0].0.get(1) {
            if group != old {
                return false;
            }
            remaining.next();
        }
    }
    remaining.peek().is_none()
}

pub(super) fn groups(sub: &[Mutation], depth: usize) -> impl Iterator<Item = &[Mutation]> {
    sub.chunk_by(move |a, b| a.0.get(depth) == b.0.get(depth))
}

#[cfg(test)]
mod tests {
    use super::deep_threshold;

    #[test]
    fn speculative_seed_requires_exact_groups_including_deletes() {
        use super::{NibblePath, U256, extends_by_disjoint_groups};
        let edit = |byte, tail, value| {
            let mut key = crate::H256::ZERO;
            key.0[0] = byte;
            key.0[31] = tail;
            (NibblePath::from_h256(&key), value)
        };
        let a = edit(0x20, 1, Some(U256::MAX));
        let b = edit(0x21, 1, None);
        let c = edit(0x22, 1, Some(U256::MAX));
        let d = edit(0x23, 1, None);
        assert!(extends_by_disjoint_groups(&[b, d], &[a, b, c, d]));
        assert!(extends_by_disjoint_groups(&[a], &[a, b]));
        assert!(!extends_by_disjoint_groups(&[a], &[a, edit(0x20, 2, None)]));
        assert!(!extends_by_disjoint_groups(&[b], &[a, c, d]));
        assert!(!extends_by_disjoint_groups(&[a], &[edit(0x20, 1, None), b]));
        assert!(!extends_by_disjoint_groups(
            &[b],
            &[a, edit(0x21, 1, Some(U256::MAX))]
        ));
        assert!(!extends_by_disjoint_groups(&[], &[a]));
    }

    #[test]
    fn warm_seed_recombines_new_sibling_without_the_parent_anchor() {
        use super::*;
        use crate::db::emit_adaptive_storage_anchors_deltas_v6;
        use crate::merkle_v2::{
            combine_children, compute_root_from_sorted_slots, compute_summary_from_sorted_slots,
        };
        let key = |byte, i| {
            let mut raw = crate::H256::ZERO;
            raw.0[0] = byte;
            raw.0[1] = i;
            NibblePath::from_h256(&raw)
        };
        let mut live: Vec<_> = (0..32)
            .map(|i| (key(0x20, i), U256::from_u64(i as u64 + 1)))
            .collect();
        live.push((key(0x22, 1), U256::MAX));
        let p = live[0].0.slice(0, 1);
        let parent =
            emit_adaptive_storage_anchors_deltas_v6(p, &live, &mut vec![]).compact_child_v6();
        live[0].1 = U256::MAX;
        let mut anchors = vec![];
        let prior = SpeculativeStorageChildEntry {
            expected_gen: 2,
            sorted_sub_muts: vec![(live[0].0, Some(U256::MAX))],
            summary: emit_adaptive_storage_anchors_deltas_v6(p, &live, &mut anchors),
            anchors,
        };
        let acct = AccountHash(crate::H256::ZERO);
        let mut ram = PrefetchedStorageAnchors::default();
        let edits = [
            (live[0].0, Some(U256::MAX)),
            (key(0x21, 0), Some(U256::MAX)),
        ];
        let plan = StoragePlan {
            acct,
            generation: 2,
            ram: &ram,
            threshold: usize::MAX,
        };
        let mut children = plan.d2(&parent, &edits, Some(&prior)).unwrap().clone();
        let mut deltas = vec![];
        assert_eq!(plan.reuse(&prior, &edits, &mut children, &mut deltas), 1);
        assert!(!deltas.is_empty());
        assert!(
            deltas
                .iter()
                .all(|a| a.prefix.len() >= 2 && a.prefix.get(1) == 0)
        );
        live.insert(32, (edits[1].0, U256::MAX));
        children[1] = compute_summary_from_sorted_slots(&live[32..33]);
        assert_eq!(
            combine_children(p, &children).to_root_hash(),
            compute_root_from_sorted_slots(&live)
        );

        let wrong = StoragePlan {
            generation: 3,
            ..plan
        };
        assert!(wrong.d2(&parent, &edits, Some(&prior)).is_none());
        ram.insert((acct, CompactAnchorPrefix::from_path_prefix(&p, 1)), None);
        let tombstone = StoragePlan {
            acct,
            generation: 2,
            ram: &ram,
            threshold: usize::MAX,
        };
        assert!(tombstone.d2(&parent, &edits, Some(&prior)).is_none());
    }

    #[test]
    fn deep_splits_require_parallelism_and_bound_the_number_of_parents() {
        assert_eq!(deep_threshold(256, 1), usize::MAX);
        assert_eq!(deep_threshold(8, 6), 32);
        assert_eq!(deep_threshold(384, 6), 32);
        assert_eq!(deep_threshold(385, 6), 33);
    }
}
