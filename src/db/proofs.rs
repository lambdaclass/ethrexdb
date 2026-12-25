//! Many account and storage proofs against one snapshot.

use super::{AccountHash, AccountProofV2, H256, ReadSnapshot, Result, SlotHash};
use crate::merkle_v2::UpperStateTrie;

/// Proof builder for one [`ReadSnapshot`], shared by every proof of a request.
///
/// [`ReadSnapshot::get_proof_v2`] resolves the 4,096 depth-three state anchors and combines
/// the 273 branch nodes above them on every call. Building this resolves and combines them
/// once; each upper branch node is encoded and hashed the first time a proof passes through it.
/// Each proof then only descends into its own account bucket and storage trie.
///
/// [`Self::prove_account`] returns exactly the bytes `get_proof_v2` returns for the same
/// snapshot, after the same check that each proof leads from its root to the value reported. The builder owns a clone of its snapshot, so it has no lifetime and one instance
/// can serve many threads. Its proofs stay valid while later blocks are committed, rolled back,
/// checkpointed or compacted, and holding it pins the snapshot's pages until it is dropped.
pub struct PreparedProofsV2 {
    snapshot: ReadSnapshot,
    upper: UpperStateTrie,
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<PreparedProofsV2>;
};

impl PreparedProofsV2 {
    pub(super) fn new(snapshot: &ReadSnapshot) -> Result<Self> {
        Ok(Self {
            upper: snapshot.upper_state_trie_v2()?.sharing_nodes(),
            snapshot: snapshot.clone(),
        })
    }

    /// State root of the snapshot every proof is against.
    #[inline]
    pub fn state_root(&self) -> H256 {
        self.snapshot.state_root()
    }

    /// Same output as [`ReadSnapshot::get_proof_v2`] for `account` and `slots`.
    pub fn prove_account(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.snapshot.prove_v2(&self.upper, account, slots)
    }

    /// [`Self::prove_account`] for each `(account, slots)` request, in order.
    pub fn prove_many(
        &self,
        requests: &[(AccountHash, &[SlotHash])],
    ) -> Result<Vec<AccountProofV2>> {
        requests
            .iter()
            .map(|&(account, slots)| self.prove_account(account, slots))
            .collect()
    }
}
