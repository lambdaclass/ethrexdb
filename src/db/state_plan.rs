//! A commit-local join from complete storage roots to D=3 account buckets.
//! No worker queues nested work or waits for another root to finish.

use super::{
    AccountHash, AccountState, DEFAULT_STATE_ANCHOR_DEPTH, FastBuildHasher, HashMap, Mutex,
    NibblePath, SubtreeSummary, bucket_index_from_path,
};

type Mutations = Vec<(NibblePath, Option<AccountState>)>;

struct Pending {
    remaining: usize,
    mutations: Mutations,
}

struct Bucket {
    parent: SubtreeSummary,
    // Most buckets have exactly one dirty contract. Only a collision needs a lock.
    shared: Option<Mutex<Pending>>,
}

pub(super) struct Plan(HashMap<usize, Bucket, FastBuildHasher>);

fn bucket(account: AccountHash) -> usize {
    bucket_index_from_path(
        &NibblePath::from_account(account),
        DEFAULT_STATE_ANCHOR_DEPTH,
    )
}

impl Plan {
    pub fn new<'a>(
        whole: impl Iterator<Item = AccountHash>,
        deferred: impl Iterator<Item = AccountHash>,
        parent: impl Fn(usize) -> &'a SubtreeSummary,
    ) -> Option<Self> {
        let mut counts = HashMap::<_, usize, _>::with_hasher(FastBuildHasher);
        for owner in whole {
            *counts.entry(bucket(owner)).or_default() += 1;
        }
        // A split contract only gets its root in the later SIMD reduction.
        // Keep buckets with already-resolved edits on the ordinary path too,
        // including tombstones and reusable speculative siblings.
        for owner in deferred {
            counts.remove(&bucket(owner));
        }
        if counts.is_empty() {
            return None;
        }
        let mut buckets = HashMap::with_capacity_and_hasher(counts.len(), FastBuildHasher);
        for (idx, remaining) in counts {
            let shared = (remaining > 1).then(|| {
                Mutex::new(Pending {
                    remaining,
                    mutations: Vec::with_capacity(remaining),
                })
            });
            buckets.insert(
                idx,
                Bucket {
                    parent: parent(idx).clone(),
                    shared,
                },
            );
        }
        Some(Self(buckets))
    }

    /// Called once per successful whole-contract task, with its final storage root.
    /// The last producer takes ownership before hashing, outside the lock.
    pub fn complete(
        &self,
        owner: AccountHash,
        account: AccountState,
    ) -> Option<(usize, &SubtreeSummary, Mutations)> {
        let idx = bucket(owner);
        let entry = self.0.get(&idx)?;
        let edit = (NibblePath::from_account(owner), Some(account));
        let mutations = if let Some(shared) = &entry.shared {
            let mut pending = shared.lock().expect("state dependency lock poisoned");
            pending.mutations.push(edit);
            pending.remaining -= 1;
            if pending.remaining != 0 {
                return None;
            }
            let mut mutations = std::mem::take(&mut pending.mutations);
            drop(pending);
            mutations.sort_unstable_by_key(|(path, _)| *path);
            mutations
        } else {
            vec![edit]
        };
        Some((idx, &entry.parent, mutations))
    }
}
