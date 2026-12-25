//! Mutable Merkle state for simulating a chain of blocks over one pinned snapshot.
//!
//! Only state and storage roots leave this module, never anchors, so all it has to guarantee is
//! that every node summarizes the live keys under its prefix. How prefixes split into nodes is a
//! performance choice that cannot change a root. Three rules keep that true:
//!
//! - A [`Node`] in a [`Trie`] holds the current contents of its prefix.
//! - A prefix without a node has not changed since the base snapshot, and its parent summarizes it.
//! - An account created, wiped or deleted here has no base. Its [`StorageSource`] then refuses to
//!   read the snapshot, so older slots cannot come back.
use super::branch::BranchError;
use super::{
    AccountHash, AccountState, AccountStorageDelta, At, BlockId, CompactAnchorPrefix, CompactPath,
    Database, DbError, DiffError, EMPTY_TRIE_HASH, FastBuildHasher, FlatBlockUpdate, H256, L3Delta,
    L3Overrides, NibblePath, ReadSnapshot, SlotHash, SplitChildren16, StorageAnchorLoc,
    StorageBucketAuth, SubtreeSummary, U256, UpperLevels, V2StateAnchorCache, collect_l3_overrides,
    collect_state_overlay_rows, collect_storage_overlay_rows, compute_summary_from_sorted_accounts,
    compute_summary_from_sorted_slots, lookup_state_anchor_v2_routed,
    lookup_state_anchors_batch_v2, lookup_storage_anchor_v2_routed,
    lookup_storage_anchors_batch_v2, owner_wiped_in_overlays, parent_accounts_batch_with_pool,
    prefix_from_bucket_index, push_nibble, scan_account_storage_prefix_sorted_v2,
    scan_state_bucket_sorted_v2,
};
use crate::codec::{CodecError, rlp_decode_u256};
use crate::merkle_v2::{
    BranchRefs, DEFAULT_STATE_ANCHOR_DEPTH, bucket_index_from_path, refresh_branches,
};
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;
use thiserror::Error;

/// Admission limits of one [`SimulationMerkleArena`].
#[derive(Clone, Copy, Debug)]
pub struct SimArenaLimits {
    /// Maximum number of applied steps.
    pub max_depth: usize,
    /// Maximum [`SimulationMerkleArena::estimated_bytes`].
    pub max_arena_bytes: usize,
}

/// One block of [`SimulationMerkleArena::apply_chain`]. Its parent is the block before it.
#[derive(Clone, Debug)]
pub struct SimChainStep {
    pub block_number: u64,
    /// Candidate label of this block, as in [`FlatBlockUpdate::block_hash`].
    pub block_hash: H256,
    pub accounts: Vec<(AccountHash, Option<AccountState>)>,
    pub storage: Vec<AccountStorageDelta>,
    pub wiped_storages: Vec<AccountHash>,
    /// `(account, slot)` that receives the previous block's hash as a big-endian integer, as the
    /// EIP-2935 history contract does. It replaces any write to that slot in `storage`.
    pub parent_hash_slot: Option<(AccountHash, SlotHash)>,
}

#[derive(Debug, Error)]
pub enum SimChainError<E> {
    #[error(transparent)]
    Branch(#[from] BranchError),
    #[error("block hash callback error: {0}")]
    Callback(E),
}

/// State root of a step, and the storage root of each account that it touched in ascending hash
/// order. The storage root is `None` if the account does not exist afterwards.
pub type SimStepRoots = (H256, Vec<(AccountHash, Option<H256>)>);

type DbResult<T> = Result<T, DbError>;

/// Hash tables and vectors reserve up to twice what they hold.
const SLACK: usize = 2;
const ACCOUNT_BYTES: usize = SLACK * size_of::<(AccountHash, Option<WorkingAccount>)>();
/// Heap part of an account leaf: at most 112 bytes of RLP and its reference counts.
const ACCOUNT_RLP_BYTES: usize = 128;
const L3_BYTES: usize = SLACK * size_of::<(usize, SubtreeSummary)>() + ACCOUNT_RLP_BYTES;
const UPPER_BYTES: usize = SLACK * size_of::<(CompactAnchorPrefix, UpperNode)>()
    + BranchRefs::HEAP_BYTES
    + ACCOUNT_RLP_BYTES;

struct Budget {
    used: usize,
    limit: usize,
}

impl Budget {
    fn total_with(&self, bytes: usize) -> Result<usize, BranchError> {
        self.used
            .checked_add(bytes)
            .filter(|&total| total <= self.limit)
            .ok_or(BranchError::OverlayLimit { limit: self.limit })
    }

    fn charge(&mut self, bytes: usize) -> Result<(), BranchError> {
        self.used = self.total_with(bytes)?;
        Ok(())
    }

    fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }
}

type Row<V> = (NibblePath, V);
type Write<V> = (NibblePath, Option<V>);

/// Rows under a prefix in the base snapshot.
struct Bucket<V> {
    rows: Vec<Row<V>>,
    /// Child references of `rows`, if they were already known.
    auth: Option<StorageBucketAuth>,
    /// Newer canonical writes that `rows` and `auth` do not include yet.
    newer: Vec<Write<V>>,
}

/// Reads one trie of the base snapshot and hashes its rows.
trait Source {
    type Value: Copy + PartialEq;
    /// Heap bytes behind the 16 child summaries of a node.
    const CHILD_HEAP_BYTES: usize;

    fn summary(rows: &[Row<Self::Value>]) -> SubtreeSummary;
    fn decode(value_rlp: &[u8]) -> Option<Self::Value>;

    fn anchor(&self, prefix: NibblePath, colocated: bool) -> DbResult<Option<SubtreeSummary>>;
    fn child_anchors(
        &self,
        children: &[(usize, NibblePath)],
        out: &mut [SubtreeSummary; 16],
    ) -> DbResult<()>;
    fn bucket(&self, prefix: NibblePath, cp: CompactAnchorPrefix) -> DbResult<Bucket<Self::Value>>;
}

struct StateSource<'a>(&'a ReadSnapshot);

impl Source for StateSource<'_> {
    type Value = AccountState;
    const CHILD_HEAP_BYTES: usize = 16 * (ACCOUNT_RLP_BYTES + size_of::<Option<Arc<[u8]>>>());

    fn summary(rows: &[Row<AccountState>]) -> SubtreeSummary {
        compute_summary_from_sorted_accounts(rows)
    }

    fn decode(value_rlp: &[u8]) -> Option<AccountState> {
        AccountState::decode_rlp(value_rlp).ok()
    }

    fn anchor(&self, prefix: NibblePath, colocated: bool) -> DbResult<Option<SubtreeSummary>> {
        count_base_read();
        lookup_state_anchor_v2_routed(self.0, prefix, colocated, None)
    }

    fn child_anchors(
        &self,
        children: &[(usize, NibblePath)],
        out: &mut [SubtreeSummary; 16],
    ) -> DbResult<()> {
        count_base_read();
        lookup_state_anchors_batch_v2(self.0, children, out)
    }

    fn bucket(
        &self,
        prefix: NibblePath,
        cp: CompactAnchorPrefix,
    ) -> DbResult<Bucket<AccountState>> {
        count_base_read();
        let snap = self.0;
        let Some(hot) = snap
            .hot_state_cache
            .get_entry(snap.published.disk.generation, cp)
        else {
            return Ok(Bucket::merged(scan_state_bucket_sorted_v2(snap, prefix)?));
        };
        let mut newer = HashMap::with_hasher(FastBuildHasher);
        collect_state_overlay_rows(snap, &prefix, &mut newer);
        Ok(Bucket::cached(&hot.accounts, hot.auth.as_deref(), newer))
    }
}

struct StorageSource<'a> {
    acct: AccountHash,
    /// Snapshot and storage generation of the live base slots. `None` once nothing in the base
    /// belongs to this account any more.
    base: Option<(&'a ReadSnapshot, u64)>,
}

impl<'a> StorageSource<'a> {
    fn base(&self) -> DbResult<(&'a ReadSnapshot, u64)> {
        count_base_read();
        self.base.ok_or(DbError::StateUnavailable)
    }

    /// What the base stores for the whole trie. `None` means that its rows have to be scanned.
    fn root(&self, account: &WorkingAccount) -> DbResult<Option<SubtreeSummary>> {
        let Some(base) = &account.base else {
            return Ok(Some(SubtreeSummary::Empty));
        };
        if account.state.storage_root == EMPTY_TRIE_HASH {
            return Ok(Some(SubtreeSummary::Empty));
        }
        let root = NibblePath::empty();
        let is_v6 = self.base()?.0.is_format_v6();
        let split = |anchor: Option<SubtreeSummary>| anchor.filter(SubtreeSummary::is_split);
        Ok(match base.anchor_loc {
            StorageAnchorLoc::Inline => None,
            StorageAnchorLoc::CoLocated => split(self.anchor(root, true)?),
            StorageAnchorLoc::MerkleTree => split(self.anchor(root, false)?),
            StorageAnchorLoc::Unknown => match split(self.anchor(root, false)?) {
                None if is_v6 => split(self.anchor(root, true)?),
                anchor => anchor,
            },
        })
    }
}

impl Source for StorageSource<'_> {
    type Value = U256;
    // Slot values fit inside the summaries.
    const CHILD_HEAP_BYTES: usize = 0;

    fn summary(rows: &[Row<U256>]) -> SubtreeSummary {
        compute_summary_from_sorted_slots(rows)
    }

    fn decode(value_rlp: &[u8]) -> Option<U256> {
        rlp_decode_u256(value_rlp).ok()
    }

    fn anchor(&self, prefix: NibblePath, colocated: bool) -> DbResult<Option<SubtreeSummary>> {
        let (snap, generation) = self.base()?;
        lookup_storage_anchor_v2_routed(snap, self.acct, generation, prefix, colocated, None)
    }

    fn child_anchors(
        &self,
        children: &[(usize, NibblePath)],
        out: &mut [SubtreeSummary; 16],
    ) -> DbResult<()> {
        let (snap, generation) = self.base()?;
        lookup_storage_anchors_batch_v2(snap, self.acct, generation, children, out)
    }

    fn bucket(&self, prefix: NibblePath, cp: CompactAnchorPrefix) -> DbResult<Bucket<U256>> {
        let (snap, generation) = self.base()?;
        let acct = self.acct;
        let disk = snap.published.disk.generation;
        let hot = snap
            .hot_subtree_cache
            .get_entry(disk, acct, cp, generation)
            .filter(|_| !owner_wiped_in_overlays(snap, acct));
        let Some(hot) = hot else {
            let rows = scan_account_storage_prefix_sorted_v2(snap, acct, generation, prefix)?;
            return Ok(Bucket::merged(rows));
        };
        let mut newer = HashMap::with_hasher(FastBuildHasher);
        // No overlay wiped the owner, so this cannot ask for the durable rows to be dropped.
        collect_storage_overlay_rows(snap, acct, generation, &prefix, &mut Vec::new(), &mut newer);
        Ok(Bucket::cached(&hot.slots, hot.auth.as_deref(), newer))
    }
}

impl<V: Copy> Bucket<V> {
    fn merged(rows: Vec<Row<V>>) -> Self {
        Self {
            rows,
            auth: None,
            newer: Vec::new(),
        }
    }

    fn cached(
        rows: &[(CompactPath, V)],
        auth: Option<&StorageBucketAuth>,
        newer: HashMap<NibblePath, Option<V>, FastBuildHasher>,
    ) -> Self {
        Self {
            rows: rows
                .iter()
                .map(|&(path, v)| (path.to_nibble_path(), v))
                .collect(),
            auth: auth.copied(),
            newer: newer.into_iter().collect(),
        }
    }
}

/// One summary per next nibble of a node, and the references to them that were hashed already.
#[derive(Default)]
struct Children {
    summaries: Box<SplitChildren16>,
    refs: BranchRefs,
}

impl Children {
    fn set(&mut self, nib: usize, summary: SubtreeSummary) {
        self.summaries.set_compact_slot(nib, summary, false);
        self.refs.mark(nib);
    }
}

/// The current contents of one prefix.
struct Node<V> {
    /// `None` before the first combine, and while the node is being combined.
    children: Option<Children>,
    /// Nibbles whose summary is older than the rows.
    dirty: u16,
    body: Body<V>,
}

enum Body<V> {
    /// All live rows, sorted by path.
    Rows(Vec<Row<V>>),
    /// Every child either has its own node or is unchanged since the base.
    Split {
        /// Whether the summary of an empty child, or of one with a single row, is known to
        /// describe the live rows. Formats before v6 may hold rows that no anchor covers, so
        /// those children are read again.
        exact: bool,
    },
}

impl<V: Copy + PartialEq> Node<V> {
    fn rows(rows: Vec<Row<V>>) -> Self {
        Self {
            children: None,
            dirty: 0,
            body: Body::Rows(rows),
        }
    }

    fn split(children: SplitChildren16, exact: bool) -> Self {
        Self {
            children: Some(Children {
                summaries: Box::new(children),
                refs: BranchRefs::default(),
            }),
            dirty: 0,
            body: Body::Split { exact },
        }
    }
}

fn find<V>(rows: &[Row<V>], path: &NibblePath) -> Result<usize, usize> {
    rows.binary_search_by(|(p, _)| p.cmp(path))
}

/// The rows whose nibble at `depth` is `nib`.
fn rows_at<V>(rows: &[Row<V>], depth: usize, nib: u8) -> &[Row<V>] {
    let start = rows.partition_point(|(p, _)| p.get(depth) < nib);
    let len = rows[start..].partition_point(|(p, _)| p.get(depth) == nib);
    &rows[start..start + len]
}

struct Trie<V> {
    nodes: HashMap<CompactAnchorPrefix, Node<V>, FastBuildHasher>,
    /// Bytes charged to the budget for `nodes`.
    bytes: usize,
}

impl<V> Default for Trie<V> {
    fn default() -> Self {
        Self {
            nodes: HashMap::with_hasher(FastBuildHasher),
            bytes: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SplitPolicy {
    /// Rows that an unsplit prefix may hold.
    threshold: usize,
    /// Depth from which prefixes never split.
    max_depth: usize,
    /// Whether split nodes of the base are exact. See [`Body::Split`].
    exact: bool,
}

/// A node that has to be combined.
struct Frame {
    job: usize,
    root: usize,
    prefix: NibblePath,
    cp: CompactAnchorPrefix,
}

struct Walk<'a> {
    policy: SplitPolicy,
    budget: &'a mut Budget,
    /// By depth.
    frames: [Vec<Frame>; CompactAnchorPrefix::MAX_LEN + 1],
    job: usize,
    root: usize,
}

impl Walk<'_> {
    fn queue(&mut self, prefix: NibblePath, cp: CompactAnchorPrefix) {
        self.frames[cp.len()].push(Frame {
            job: self.job,
            root: self.root,
            prefix,
            cp,
        });
    }
}

/// Fails for a prefix below the deepest anchor, which only a corrupt base can ask for.
fn compact(prefix: &NibblePath) -> DbResult<CompactAnchorPrefix> {
    CompactAnchorPrefix::from_nibble_path(prefix).ok_or(DbError::Codec(CodecError::MalformedRlp(
        "split anchor at CompactAnchorPrefix::MAX_LEN",
    )))
}

impl<V: Copy + PartialEq> Trie<V> {
    const ROW_BYTES: usize = SLACK * size_of::<Row<V>>();

    const fn node_bytes<S: Source<Value = V>>() -> usize {
        SLACK * size_of::<(CompactAnchorPrefix, Node<V>)>()
            + size_of::<SplitChildren16>()
            + S::CHILD_HEAP_BYTES
            + BranchRefs::HEAP_BYTES
    }

    fn node(&self, cp: CompactAnchorPrefix) -> DbResult<&Node<V>> {
        self.nodes.get(&cp).ok_or(DbError::StateUnavailable)
    }

    fn node_mut(&mut self, cp: CompactAnchorPrefix) -> DbResult<&mut Node<V>> {
        self.nodes.get_mut(&cp).ok_or(DbError::StateUnavailable)
    }

    fn charge(&mut self, budget: &mut Budget, bytes: usize) -> Result<(), BranchError> {
        budget.charge(bytes)?;
        // The budget holds at least the bytes of this trie, so this cannot overflow.
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(())
    }

    fn release(&mut self, budget: &mut Budget, bytes: usize) {
        budget.release(bytes);
        self.bytes = self.bytes.saturating_sub(bytes);
    }

    fn insert<S: Source<Value = V>>(
        &mut self,
        budget: &mut Budget,
        cp: CompactAnchorPrefix,
        node: Node<V>,
    ) -> Result<(), BranchError> {
        let rows = match &node.body {
            Body::Rows(rows) => rows.len(),
            Body::Split { .. } => 0,
        };
        let bytes = rows.saturating_mul(Self::ROW_BYTES);
        self.charge(budget, bytes.saturating_add(Self::node_bytes::<S>()))?;
        self.nodes.insert(cp, node);
        Ok(())
    }

    /// Apply `writes` with distinct paths to the rows at `cp`. Returns the new number of rows, or
    /// `None` without changing anything if the node is split.
    fn write_rows(
        &mut self,
        budget: &mut Budget,
        cp: CompactAnchorPrefix,
        writes: &[Write<V>],
    ) -> Result<Option<usize>, BranchError> {
        let Body::Rows(rows) = &self.node(cp)?.body else {
            return Ok(None);
        };
        let (mut added, mut removed) = (0usize, 0usize);
        for (path, value) in writes {
            match (find(rows, path), value) {
                (Err(_), Some(_)) => added += 1,
                (Ok(_), None) => removed += 1,
                _ => {}
            }
        }
        self.charge(budget, added.saturating_mul(Self::ROW_BYTES))?;
        self.release(budget, removed.saturating_mul(Self::ROW_BYTES));
        let node = self.node_mut(cp)?;
        let Body::Rows(rows) = &mut node.body else {
            return Ok(None);
        };
        for &(path, value) in writes {
            match (find(rows, &path), value) {
                (Ok(i), Some(value)) if rows[i].1 == value => continue,
                (Ok(i), Some(value)) => rows[i].1 = value,
                (Ok(i), None) => {
                    rows.remove(i);
                }
                (Err(i), Some(value)) => rows.insert(i, (path, value)),
                (Err(_), None) => continue,
            }
            node.dirty |= 1 << path.get(cp.len());
        }
        Ok(Some(rows.len()))
    }

    /// Create the node at `prefix` from the base snapshot. `known` is the summary that the parent
    /// holds, and `exact` whether it can be trusted for less than two rows.
    fn load<S: Source<Value = V>>(
        &mut self,
        walk: &mut Walk<'_>,
        source: &S,
        prefix: NibblePath,
        known: Option<SubtreeSummary>,
        exact: bool,
        writes: &[Write<V>],
    ) -> Result<(), BranchError> {
        let cp = compact(&prefix)?;
        let overwritten = |key: &CompactPath| {
            let path = key.to_nibble_path();
            writes.binary_search_by(|w| w.0.cmp(&path)).is_ok()
        };
        let rows = match &known {
            Some(SubtreeSummary::Empty) if exact => Some(Vec::new()),
            Some(SubtreeSummary::SingleLeaf { key, value_rlp }) if exact => {
                S::decode(value_rlp).map(|value| vec![(key.to_nibble_path(), value)])
            }
            // The only row is about to be replaced or deleted, so its value does not matter.
            Some(SubtreeSummary::HashedSingleLeaf { key, .. }) if exact && overwritten(key) => {
                Some(Vec::new())
            }
            _ => None,
        };
        if let Some(rows) = rows {
            return self.insert::<S>(walk.budget, cp, Node::rows(rows));
        }
        if let Some(known) = known.as_ref().filter(|known| known.is_split()) {
            let anchor = match known.inline_children() {
                Some(_) => Some(known.clone()),
                None => source.anchor(prefix, known.is_colocated_split())?,
            };
            if let Some(anchor) = anchor.filter(SubtreeSummary::is_split) {
                let (children, exact) = match anchor.into_inline_children_arc() {
                    Some((children, _)) => (Arc::unwrap_or_clone(children), walk.policy.exact),
                    // Older anchors keep their children in 16 separate rows.
                    None => {
                        let prefixes: Vec<_> = (0..16u8)
                            .map(|nib| (usize::from(nib), push_nibble(prefix, nib)))
                            .collect();
                        let mut children = std::array::from_fn(|_| SubtreeSummary::Empty);
                        source.child_anchors(&prefixes, &mut children)?;
                        (SplitChildren16::from_array(children), false)
                    }
                };
                let node = Node::split(children, exact);
                return self.insert::<S>(walk.budget, cp, node);
            }
        }
        let bucket = source.bucket(prefix, cp)?;
        let mut node = Node::rows(bucket.rows);
        node.children = bucket.auth.map(|auth| {
            // A branch that sits right at the child has the child's own reference.
            let mut children = Children::default();
            for (nib, &branch_ref) in (0..16u8).zip(&auth.child_refs) {
                if !branch_ref.is_empty() {
                    let branch_path = CompactPath::from_mpt_path(push_nibble(prefix, nib));
                    let child = SubtreeSummary::BranchAt {
                        branch_path,
                        branch_ref,
                    };
                    children.set(usize::from(nib), child);
                }
            }
            children
        });
        self.insert::<S>(walk.budget, cp, node)?;
        self.write_rows(walk.budget, cp, &bucket.newer)?;
        #[cfg(test)]
        if let (Some(known), true, Body::Rows(rows)) = (known, exact, &self.node(cp)?.body) {
            let depth = prefix.len();
            assert_eq!(
                S::summary(rows).to_child_ref(depth),
                known.to_child_ref(depth)
            );
        }
        Ok(())
    }

    /// Apply sorted `writes` below `prefix`, whose node must exist, and queue every changed node.
    fn descend<S: Source<Value = V>>(
        &mut self,
        walk: &mut Walk<'_>,
        source: &S,
        prefix: NibblePath,
        writes: &[Write<V>],
    ) -> Result<(), BranchError> {
        let depth = prefix.len();
        let cp = compact(&prefix)?;
        walk.queue(prefix, cp);
        if let Some(rows) = self.write_rows(walk.budget, cp, writes)? {
            if rows > walk.policy.threshold && depth < walk.policy.max_depth {
                self.split_rows::<S>(walk, prefix, cp)?;
            }
            return Ok(());
        }
        for group in writes.chunk_by(|a, b| a.0.get(depth) == b.0.get(depth)) {
            let nib = group[0].0.get(depth);
            let child = push_nibble(prefix, nib);
            if !self.nodes.contains_key(&compact(&child)?) {
                let node = self.node(cp)?;
                let (Some(children), &Body::Split { exact }) = (&node.children, &node.body) else {
                    return Err(DbError::StateUnavailable.into());
                };
                let known = children.summaries.get_summary(usize::from(nib));
                self.load(walk, source, child, Some(known), exact, group)?;
            }
            self.descend(walk, source, child, group)?;
        }
        Ok(())
    }

    /// Replace the rows at `prefix` with child nodes. Every non-empty child gets one, so nothing
    /// below can fall back to the base.
    fn split_rows<S: Source<Value = V>>(
        &mut self,
        walk: &mut Walk<'_>,
        prefix: NibblePath,
        cp: CompactAnchorPrefix,
    ) -> Result<(), BranchError> {
        // The old summaries go with the rows. A child that just lost its last row gets no node, so
        // nothing else would say that it is empty now.
        let split = Node::split(SplitChildren16::default(), true);
        let Body::Rows(rows) = std::mem::replace(self.node_mut(cp)?, split).body else {
            return Err(DbError::StateUnavailable.into());
        };
        self.release(walk.budget, rows.len().saturating_mul(Self::ROW_BYTES));
        let depth = prefix.len();
        for group in rows.chunk_by(|a, b| a.0.get(depth) == b.0.get(depth)) {
            let child = push_nibble(prefix, group[0].0.get(depth));
            let cp = compact(&child)?;
            self.insert::<S>(walk.budget, cp, Node::rows(group.to_vec()))?;
            walk.queue(child, cp);
            if group.len() > walk.policy.threshold && child.len() < walk.policy.max_depth {
                self.split_rows::<S>(walk, child, cp)?;
            }
        }
        Ok(())
    }

    /// Take the child summaries of the node at `cp`, after bringing them up to date with its rows.
    fn take_children<S: Source<Value = V>>(
        &mut self,
        cp: CompactAnchorPrefix,
    ) -> DbResult<Children> {
        let node = self.node_mut(cp)?;
        let mut dirty = std::mem::take(&mut node.dirty);
        let mut children = node.children.take().unwrap_or_else(|| {
            dirty = u16::MAX;
            Children::default()
        });
        if let Body::Rows(rows) = &node.body {
            for nib in (0..16u8).filter(|nib| dirty >> nib & 1 != 0) {
                let child = S::summary(rows_at(rows, cp.len(), nib));
                children.set(usize::from(nib), child);
            }
        }
        Ok(children)
    }

    /// Summarize `prefix`, which holds a single row or a single branch, without relying on hashes
    /// that are only valid at another depth.
    fn collapsed<S: Source<Value = V>>(
        &self,
        source: &S,
        prefix: NibblePath,
        children: &SplitChildren16,
        nib: usize,
    ) -> DbResult<SubtreeSummary> {
        let cp = compact(&prefix)?;
        if let Body::Rows(rows) = &self.node(cp)?.body {
            return Ok(S::summary(rows));
        }
        if !children[nib].is_hashed_single_leaf() {
            return Ok(children.get_summary(nib));
        }
        // Only the base stores leaves as hashes, and a write below would have replaced this one, so
        // the base still has the row. A nibble index always fits.
        let child = push_nibble(prefix, nib as u8);
        let child_cp = compact(&child)?;
        debug_assert!(!self.nodes.contains_key(&child_cp));
        #[cfg(test)]
        tests::HASHED_LEAVES.set(tests::HASHED_LEAVES.get() + 1);
        let bucket = source.bucket(child, child_cp)?;
        let mut rows: HashMap<NibblePath, Option<V>, FastBuildHasher> = bucket
            .rows
            .into_iter()
            .map(|(path, value)| (path, Some(value)))
            .collect();
        rows.extend(bucket.newer);
        let rows: Vec<Row<V>> = rows
            .into_iter()
            .filter_map(|(path, value)| Some((path, value?)))
            .collect();
        match rows.as_slice() {
            [_] => Ok(S::summary(&rows)),
            _ => Err(DbError::StateUnavailable),
        }
    }
}

/// Writes under one root prefix of a trie, and the resulting summary.
struct Root<'w, V> {
    prefix: NibblePath,
    /// Summary of the prefix in the base. Only used if the trie has no node for it yet.
    known: Option<SubtreeSummary>,
    /// Whether `known` describes the live rows if it is a leaf or empty.
    exact: bool,
    /// Sorted by path, each at most once.
    writes: &'w [Write<V>],
    summary: SubtreeSummary,
}

/// One trie and all of its writes in a step.
struct Job<'w, S: Source> {
    source: S,
    trie: Trie<S::Value>,
    roots: Vec<Root<'w, S::Value>>,
}

/// Apply every job, hashing the changed nodes of all of them together, deepest level first.
fn update_tries<S: Source>(
    jobs: &mut [Job<'_, S>],
    policy: SplitPolicy,
    budget: &mut Budget,
) -> Result<(), BranchError> {
    let mut walk = Walk {
        policy,
        budget,
        frames: std::array::from_fn(|_| Vec::new()),
        job: 0,
        root: 0,
    };
    for (
        j,
        Job {
            source,
            trie,
            roots,
        },
    ) in jobs.iter_mut().enumerate()
    {
        walk.job = j;
        for (r, root) in roots.iter_mut().enumerate() {
            walk.root = r;
            let (prefix, writes) = (root.prefix, root.writes);
            if !trie.nodes.contains_key(&compact(&prefix)?) {
                trie.load(
                    &mut walk,
                    source,
                    prefix,
                    root.known.take(),
                    root.exact,
                    writes,
                )?;
            }
            trie.descend(&mut walk, source, prefix, writes)?;
        }
    }

    for (depth, frames) in walk.frames.iter().enumerate().rev() {
        // Nodes with two or more children are hashed together. The others have no branch of their
        // own and take the summary of what is left below them.
        let mut wave = Vec::with_capacity(frames.len());
        for frame in frames {
            let Job { source, trie, .. } = &mut jobs[frame.job];
            let children = trie.take_children::<S>(frame.cp)?;
            let Children { summaries, refs } = &children;
            let live = refs.live(|nib| summaries[nib].is_empty());
            let collapsed = match live.count_ones() {
                0 => Some(SubtreeSummary::Empty),
                1 => {
                    let nib = live.trailing_zeros() as usize;
                    Some(trie.collapsed(source, frame.prefix, summaries, nib)?)
                }
                _ => None,
            };
            wave.push((frame, children, collapsed));
        }
        let branches = wave.iter_mut().filter(|(_, _, c)| c.is_none());
        let combined = refresh_branches(branches.map(|(_, children, _)| {
            let Children { summaries, refs } = children;
            let summaries: &SplitChildren16 = summaries;
            (depth + 1, refs, |nib| summaries.view(nib))
        }));
        let mut combined = combined.into_iter();
        for (frame, children, collapsed) in wave {
            let summary = match collapsed {
                Some(summary) => summary,
                None => SubtreeSummary::BranchAt {
                    branch_path: CompactPath::from_mpt_path(frame.prefix),
                    branch_ref: combined.next().ok_or(DbError::StateUnavailable)?,
                },
            };
            let Job { trie, roots, .. } = &mut jobs[frame.job];
            trie.node_mut(frame.cp)?.children = Some(children);
            let root = &mut roots[frame.root];
            match depth.checked_sub(1) {
                Some(above) if frame.prefix != root.prefix => {
                    let parent = CompactAnchorPrefix::from_path_prefix(&frame.prefix, above);
                    let nib = usize::from(frame.prefix.get(above));
                    let parent = trie.node_mut(parent)?.children.as_mut();
                    parent.ok_or(DbError::StateUnavailable)?.set(nib, summary);
                }
                _ => root.summary = summary,
            }
        }
    }
    Ok(())
}

/// A node of the state trie above `D = 3` with a changed bucket below it.
struct UpperNode {
    summary: SubtreeSummary,
    refs: BranchRefs,
}

/// Where the live base slots of an account are.
struct AccountBase {
    generation: u64,
    anchor_loc: StorageAnchorLoc,
}

struct WorkingAccount {
    state: AccountState,
    /// Advances as the canonical storage generation does, so the same deltas overflow it.
    generation: u64,
    /// `None` once the account was created or wiped here.
    base: Option<AccountBase>,
    /// Nodes of the storage trie. Dropping them with the account or its base is what forgets them.
    storage: Trie<U256>,
}

/// All changes of one step to one account.
struct Touched {
    acct: AccountHash,
    account: Option<Option<AccountState>>,
    wiped: bool,
    /// Sorted by path, each at most once, with zero as deletion. Empty for deleted accounts.
    slots: Vec<Write<U256>>,
}

type SlotWrites = (AccountHash, Vec<Write<U256>>);

/// Group `update` by account in ascending order. The last write to an account or slot wins.
fn normalize(update: &FlatBlockUpdate) -> Vec<Touched> {
    type ByAccount = HashMap<AccountHash, Touched, FastBuildHasher>;
    fn entry(touched: &mut ByAccount, acct: AccountHash) -> &mut Touched {
        touched.entry(acct).or_insert_with(|| Touched {
            acct,
            account: None,
            wiped: false,
            slots: Vec::new(),
        })
    }
    let mut touched = ByAccount::with_hasher(FastBuildHasher);
    for &(acct, account) in &update.accounts {
        entry(&mut touched, acct).account = Some(account);
    }
    for &acct in &update.wiped_storages {
        entry(&mut touched, acct).wiped = true;
    }
    for (acct, slots) in update.storage.iter().filter(|(_, slots)| !slots.is_empty()) {
        let writes = slots.iter().map(|(slot, value)| {
            (
                NibblePath::from_h256(&slot.0),
                value.filter(|v| !v.is_zero()),
            )
        });
        entry(&mut touched, *acct).slots.extend(writes);
    }
    let mut touched: Vec<Touched> = touched.into_values().collect();
    touched.sort_unstable_by_key(|t| t.acct);
    for t in &mut touched {
        if t.account == Some(None) {
            t.slots.clear();
        }
        // The sort is stable, so the last write to a slot ends its run and has to be kept.
        t.slots.sort_by_key(|w| w.0);
        t.slots.dedup_by(|next, kept| {
            let repeated = next.0 == kept.0;
            if repeated {
                std::mem::swap(next, kept);
            }
            repeated
        });
    }
    touched
}

/// The rules of [`super::StateBranch::apply`] for the height of a step.
fn check_height(
    parent: u64,
    number: u64,
    depth: usize,
    limits: SimArenaLimits,
) -> Result<(), BranchError> {
    let continuation = depth != 0 && number == parent;
    if !continuation && parent.checked_add(1) != Some(number) {
        return Err(BranchError::InvalidHeight { parent, number });
    }
    if depth >= limits.max_depth {
        return Err(BranchError::DepthLimit {
            limit: limits.max_depth,
        });
    }
    Ok(())
}

/// Uniquely owned Merkle state on top of one pinned canonical snapshot.
///
/// It computes the same roots as a chain of [`super::StateBranch`] deltas, but keeps no overlays:
/// each bucket, split branch and account is read from the snapshot once and updated in place by
/// every later step. It serves roots only. Use a branch for reads, proofs or forks. Nothing is
/// written to the database, to the ring or to the caches of buckets that commits fill. Reading
/// anchors from disk can warm pages and [`crate::merkle_v2::V2DeepAnchorCache`], which only ever
/// hold durable state.
///
/// If a step fails after it started to change the arena, the arena is poisoned and every later call
/// fails. A step rejected before that leaves it as it was.
#[must_use]
pub struct SimulationMerkleArena {
    snap: ReadSnapshot,
    anchors: Arc<V2StateAnchorCache>,
    /// `D = 3` summaries that the overlays of `snap` put over `anchors`.
    base_l3: L3Overrides,
    /// `D = 3` summaries of the buckets changed here.
    working_l3: HashMap<usize, SubtreeSummary, FastBuildHasher>,
    /// Levels above `D = 3` in the base.
    base_upper: UpperLevels,
    /// Nodes above `D = 3` with a bucket in `working_l3`. They replace those of `base_upper`.
    working_upper: HashMap<CompactAnchorPrefix, UpperNode, FastBuildHasher>,
    accounts: HashMap<AccountHash, Option<WorkingAccount>, FastBuildHasher>,
    state: Trie<AccountState>,
    state_policy: SplitPolicy,
    storage_policy: SplitPolicy,
    budget: Budget,
    limits: SimArenaLimits,
    block: BlockId,
    depth: usize,
    poisoned: bool,
}

impl Database {
    /// Pin the selected canonical state of a Format v2–v6 database and start a mutable simulation
    /// on it. The first anchor load can perform I/O. Like [`Self::begin_branch`], it shares the
    /// anchors and upper levels of the canonical head, and fails with
    /// [`DiffError::StateRootMismatch`] when the anchors do not commit to the block's state root.
    pub fn begin_sim_arena(
        &self,
        at: At,
        limits: SimArenaLimits,
    ) -> DbResult<SimulationMerkleArena> {
        let (snap, base_upper, l3_base) = self.pin_branch_base(at)?;
        let anchors = snap.v2_anchors.clone().ok_or(DbError::StateUnavailable)?;
        let base_l3 = match &l3_base {
            Some(base) => L3Overrides::for_branch(base, &L3Delta::default()),
            None => collect_l3_overrides(&snap),
        };
        let exact = snap.is_format_v6();
        Ok(SimulationMerkleArena {
            state_policy: SplitPolicy {
                threshold: snap.state_split_threshold(),
                max_depth: snap.state_max_adaptive_depth(),
                exact,
            },
            storage_policy: SplitPolicy {
                threshold: snap.storage_split_threshold(),
                max_depth: snap.storage_max_adaptive_depth(),
                exact,
            },
            block: snap.block(),
            snap,
            anchors,
            base_l3,
            working_l3: HashMap::with_hasher(FastBuildHasher),
            base_upper,
            working_upper: HashMap::with_hasher(FastBuildHasher),
            accounts: HashMap::with_hasher(FastBuildHasher),
            state: Trie::default(),
            budget: Budget {
                used: 0,
                limit: limits.max_arena_bytes,
            },
            limits,
            depth: 0,
            poisoned: false,
        })
    }
}

impl SimulationMerkleArena {
    /// The last applied step, or the base block. Its hash is the label given by the caller.
    pub fn block(&self) -> BlockId {
        self.block
    }

    pub fn state_root(&self) -> H256 {
        self.block.state_root
    }

    /// Number of applied steps.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Upper estimate of the memory that applied steps added. It excludes the pinned snapshot and
    /// the upper levels of its state trie.
    pub fn estimated_bytes(&self) -> usize {
        self.budget.used
    }

    /// Current storage root of `acct`, or `None` if it does not exist. Accounts that no step
    /// touched are read from the base snapshot.
    pub fn account_storage_root(&self, acct: AccountHash) -> Result<Option<H256>, DbError> {
        if self.poisoned {
            return Err(DbError::StateUnavailable);
        }
        let account = match self.accounts.get(&acct) {
            Some(account) => account.as_ref().map(|a| a.state),
            None => self.snap.account(acct)?,
        };
        Ok(account.map(|a| a.storage_root))
    }

    /// Apply one flat delta in place. It accepts the same deltas as [`super::StateBranch::apply`]
    /// and computes the same roots.
    pub fn apply_step(&mut self, update: &FlatBlockUpdate) -> Result<SimStepRoots, BranchError> {
        if self.poisoned {
            return Err(DbError::StateUnavailable.into());
        }
        if update.parent != self.block {
            return Err(DbError::ParentMismatch {
                expected: Box::new(self.block),
                got: Box::new(update.parent),
            }
            .into());
        }
        check_height(
            self.block.number,
            update.block_number,
            self.depth,
            self.limits,
        )?;
        let touched = normalize(update);
        let unknown: Vec<AccountHash> = touched
            .iter()
            .map(|t| t.acct)
            .filter(|acct| !self.accounts.contains_key(acct))
            .collect();
        let account_bytes = unknown.len().saturating_mul(ACCOUNT_BYTES);
        self.budget.total_with(account_bytes)?;
        let loaded = parent_accounts_batch_with_pool(&self.snap, &unknown, None)?;

        self.poisoned = true;
        self.budget.charge(account_bytes)?;
        for (acct, row) in unknown.into_iter().zip(loaded) {
            count_base_read();
            let account = row.map(|(row, anchor_loc)| WorkingAccount {
                state: row.account,
                generation: row.storage_generation,
                base: Some(AccountBase {
                    generation: row.storage_generation,
                    anchor_loc,
                }),
                storage: Trie::default(),
            });
            self.accounts.insert(acct, account);
        }
        let roots = self.advance(update, touched)?;
        self.poisoned = false;
        Ok(roots)
    }

    /// Apply a chain of blocks in place. After each one, `make_block_hash(index, state_root)`
    /// returns its hash, which the next step stores in its [`SimChainStep::parent_hash_slot`]. The
    /// first step stores `parent_hash`.
    ///
    /// Heights and depth are checked for the whole chain before anything changes. If a later step or
    /// the callback fails, the steps before the failure stay applied. A callback error does not
    /// poison the arena, whose last block is then the one that the callback was asked about.
    pub fn apply_chain<E>(
        &mut self,
        mut parent_hash: H256,
        steps: Vec<SimChainStep>,
        mut make_block_hash: impl FnMut(usize, H256) -> Result<H256, E>,
    ) -> Result<Vec<SimStepRoots>, SimChainError<E>> {
        if self.poisoned {
            return Err(BranchError::from(DbError::StateUnavailable).into());
        }
        let (mut number, mut depth) = (self.block.number, self.depth);
        for step in &steps {
            check_height(number, step.block_number, depth, self.limits)?;
            number = step.block_number;
            depth += 1;
        }
        let mut roots = Vec::with_capacity(steps.len());
        for (index, step) in steps.into_iter().enumerate() {
            let mut storage = step.storage;
            if let Some((acct, slot)) = step.parent_hash_slot {
                // The last write to a slot wins.
                storage.push((acct, vec![(slot, Some(U256::from_be_bytes(parent_hash.0)))]));
            }
            let step_roots = self.apply_step(&FlatBlockUpdate {
                parent: self.block,
                block_number: step.block_number,
                block_hash: step.block_hash,
                accounts: step.accounts,
                storage,
                wiped_storages: step.wiped_storages,
            })?;
            parent_hash = make_block_hash(index, step_roots.0).map_err(SimChainError::Callback)?;
            roots.push(step_roots);
        }
        Ok(roots)
    }

    /// Change the tables. Every touched account is already in `self.accounts`.
    fn advance(
        &mut self,
        update: &FlatBlockUpdate,
        mut touched: Vec<Touched>,
    ) -> Result<SimStepRoots, BranchError> {
        let jobs = self.update_accounts(update.block_number, &mut touched)?;
        self.update_storage(jobs)?;

        let mut storage_roots = Vec::with_capacity(touched.len());
        let mut writes: Vec<Write<AccountState>> = Vec::with_capacity(touched.len());
        for t in &touched {
            let state = self
                .accounts
                .get(&t.acct)
                .and_then(Option::as_ref)
                .map(|a| a.state);
            storage_roots.push((t.acct, state.map(|s| s.storage_root)));
            // Wiping an account that does not exist changes nothing.
            if state.is_some() || t.account.is_some() {
                writes.push((NibblePath::from_account(t.acct), state));
            }
        }
        let state_root = self.update_state(&writes)?;
        self.block = BlockId {
            number: update.block_number,
            hash: update.block_hash,
            state_root,
        };
        self.depth += 1;
        Ok((state_root, storage_roots))
    }

    /// Apply everything except slot writes, which are returned by account.
    fn update_accounts(
        &mut self,
        number: u64,
        touched: &mut [Touched],
    ) -> Result<Vec<SlotWrites>, BranchError> {
        let overflow = |generation| DbError::Diff(DiffError::GenerationOverflow(generation));
        let mut jobs = Vec::new();
        for t in touched {
            let account = self
                .accounts
                .get_mut(&t.acct)
                .ok_or(DbError::StateUnavailable)?;
            if t.account == Some(None) {
                if let Some(deleted) = account.take() {
                    self.budget.release(deleted.storage.bytes);
                }
                continue;
            }
            if account.is_none() && t.account.is_none() && t.slots.is_empty() {
                continue;
            }
            let existed = account.is_some();
            let created = number.checked_add(1).ok_or_else(|| overflow(number))?;
            let account = account.get_or_insert_with(|| WorkingAccount {
                state: AccountState::default(),
                generation: created,
                base: None,
                storage: Trie::default(),
            });
            if t.wiped && existed {
                let previous = account.generation;
                account.generation = previous
                    .max(number)
                    .checked_add(1)
                    .ok_or_else(|| overflow(previous))?;
                self.budget.release(account.storage.bytes);
                account.storage = Trie::default();
                account.base = None;
                account.state.storage_root = EMPTY_TRIE_HASH;
            }
            if let Some(Some(state)) = t.account {
                let storage_root = account.state.storage_root;
                account.state = AccountState {
                    storage_root,
                    ..state
                };
            }
            if !t.slots.is_empty() {
                jobs.push((t.acct, std::mem::take(&mut t.slots)));
            }
        }
        Ok(jobs)
    }

    fn update_storage(&mut self, writes: Vec<SlotWrites>) -> Result<(), BranchError> {
        let mut jobs = Vec::with_capacity(writes.len());
        for &(acct, ref writes) in &writes {
            let account = self.accounts.get_mut(&acct).and_then(Option::as_mut);
            let account = account.ok_or(DbError::StateUnavailable)?;
            let source = StorageSource {
                acct,
                base: account
                    .base
                    .as_ref()
                    .map(|base| (&self.snap, base.generation)),
            };
            let known = if account
                .storage
                .nodes
                .contains_key(&CompactAnchorPrefix::EMPTY)
            {
                None
            } else {
                source.root(account)?
            };
            jobs.push(Job {
                source,
                trie: std::mem::take(&mut account.storage),
                roots: vec![Root {
                    prefix: NibblePath::empty(),
                    known,
                    // An empty root says that there are no slots in every format.
                    exact: true,
                    writes,
                    summary: SubtreeSummary::Empty,
                }],
            });
        }
        update_tries(&mut jobs, self.storage_policy, &mut self.budget)?;
        for Job {
            source,
            trie,
            roots,
        } in jobs
        {
            let account = self.accounts.get_mut(&source.acct).and_then(Option::as_mut);
            let account = account.ok_or(DbError::StateUnavailable)?;
            account.storage = trie;
            for root in roots {
                account.state.storage_root = root.summary.to_root_hash();
            }
        }
        Ok(())
    }

    /// Write sorted account rows and return the new state root.
    fn update_state(&mut self, writes: &[Write<AccountState>]) -> Result<H256, BranchError> {
        if writes.is_empty() {
            return Ok(self.block.state_root);
        }
        let bucket = |path: &NibblePath| bucket_index_from_path(path, DEFAULT_STATE_ANCHOR_DEPTH);
        let mut buckets = Vec::new();
        let mut roots = Vec::new();
        for writes in writes.chunk_by(|a, b| bucket(&a.0) == bucket(&b.0)) {
            let index = bucket(&writes[0].0);
            let cp = CompactAnchorPrefix::from_bucket_index(index, DEFAULT_STATE_ANCHOR_DEPTH);
            // A bucket without a node has not changed yet, so the base still describes it.
            let known = (!self.state.nodes.contains_key(&cp)).then(|| {
                let base = self.base_l3.get(&index);
                base.unwrap_or(&self.anchors.level3[index]).clone()
            });
            buckets.push(index);
            roots.push(Root {
                prefix: prefix_from_bucket_index(index, DEFAULT_STATE_ANCHOR_DEPTH),
                known,
                exact: self.state_policy.exact,
                writes,
                summary: SubtreeSummary::Empty,
            });
        }
        let mut job = [Job {
            source: StateSource(&self.snap),
            trie: std::mem::take(&mut self.state),
            roots,
        }];
        update_tries(&mut job, self.state_policy, &mut self.budget)?;
        let [Job { trie, roots, .. }] = job;
        self.state = trie;

        for (&index, root) in buckets.iter().zip(roots) {
            if !self.working_l3.contains_key(&index) {
                self.budget.charge(L3_BYTES)?;
            }
            self.working_l3.insert(index, root.summary);
        }
        self.update_upper(buckets)
    }

    /// Combine the ancestors of the `D = 3` buckets in `changed`, which is sorted and not empty,
    /// and return the new state root.
    fn update_upper(&mut self, mut changed: Vec<usize>) -> Result<H256, BranchError> {
        let (anchors, base_l3, base) = (&self.anchors, &self.base_l3, &self.base_upper);
        for depth in (0..DEFAULT_STATE_ANCHOR_DEPTH).rev() {
            let mut wave = Vec::with_capacity(changed.len());
            for children in changed.chunk_by(|a, b| a >> 4 == b >> 4) {
                let index = children[0] >> 4;
                let cp = CompactAnchorPrefix::from_bucket_index(index, depth);
                let node = self.working_upper.get_mut(&cp);
                let mut refs = node
                    .map(|n| std::mem::take(&mut n.refs))
                    .unwrap_or_default();
                for child in children {
                    refs.mark(child & 15);
                }
                wave.push((index, cp, refs, None));
            }

            let (working_l3, working_upper) = (&self.working_l3, &self.working_upper);
            let summary = |index: usize| {
                if depth + 1 == DEFAULT_STATE_ANCHOR_DEPTH {
                    let changed = working_l3.get(&index).or_else(|| base_l3.get(&index));
                    return changed.unwrap_or(&anchors.level3[index]);
                }
                let cp = CompactAnchorPrefix::from_bucket_index(index, depth + 1);
                match working_upper.get(&cp) {
                    Some(node) => &node.summary,
                    None if depth == 1 => &base.level2[index],
                    None => &base.level1[index],
                }
            };
            for (index, _, refs, collapsed) in &mut wave {
                let child = |nib| summary(*index * 16 + nib);
                let live = refs.live(|nib| matches!(child(nib), SubtreeSummary::Empty));
                *collapsed = match live.count_ones() {
                    0 => Some(SubtreeSummary::Empty),
                    1 => Some(child(live.trailing_zeros() as usize).compact_child()),
                    _ => None,
                };
            }
            let branches = wave.iter_mut().filter(|(.., c)| c.is_none());
            let combined = refresh_branches(branches.map(|(index, _, refs, _)| {
                let first = *index * 16;
                (depth + 1, refs, move |nib| summary(first + nib).view())
            }));
            let mut combined = combined.into_iter();

            changed.clear();
            for (index, cp, refs, collapsed) in wave {
                let summary = match collapsed {
                    Some(summary) => summary,
                    None => SubtreeSummary::BranchAt {
                        branch_path: CompactPath::from_mpt_path(cp.to_nibble_path()),
                        branch_ref: combined.next().ok_or(DbError::StateUnavailable)?,
                    },
                };
                if !self.working_upper.contains_key(&cp) {
                    self.budget.charge(UPPER_BYTES)?;
                }
                self.working_upper.insert(cp, UpperNode { summary, refs });
                changed.push(index);
            }
        }
        let root = self.working_upper.get(&CompactAnchorPrefix::EMPTY);
        Ok(root
            .ok_or(DbError::StateUnavailable)?
            .summary
            .to_root_hash())
    }
}

/// Count reads of the base snapshot, for tests that depend on them happening once.
fn count_base_read() {
    #[cfg(test)]
    tests::BASE_READS.set(tests::BASE_READS.get() + 1);
}

#[cfg(test)]
mod tests;
