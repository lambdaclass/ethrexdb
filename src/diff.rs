#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use bytes::Bytes;
use thiserror::Error;

use crate::cache::FastBuildHasher;
use crate::codec::{
    AccountState, CodecError, FlatAccountRow, FlatStorageRow, NodeKind, NodeValue, StorageNodeRow,
    decode_hp_compact, rlp_decode_bytes, rlp_decode_list,
};
use crate::key::{
    AccountHash, EMPTY_TRIE_HASH, H256, KeyError, NibblePath, SlotHash, U256, keccak256,
};
use crate::ring::{BlockId, CommitOverlay};

#[derive(Debug, Error)]
pub enum DiffError {
    #[error("key error: {0}")]
    Key(#[from] KeyError),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("storage generation overflow at block {0}")]
    GenerationOverflow(u64),
    #[error("post-state root mismatch: header {expected}, supplied root node {actual}")]
    StateRootMismatch { expected: H256, actual: H256 },
    #[error("storage root mismatch for {account:?}: account {expected}, supplied root node {actual}")]
    StorageRootMismatch {
        account: AccountHash,
        expected: H256,
        actual: H256,
    },
    #[error("unresolved MPT child reference {hash} at path {path:?}")]
    UnresolvedChild { path: NibblePath, hash: H256 },
    #[error("invalid ethrex terminated key format")]
    InvalidTerminatedKey,
    #[error("parent lookup failed: {0}")]
    ParentRead(String),
}

/// Logical key for an MPT node lookup per ARCHITECTURE.md §6.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NodeKey {
    State(NibblePath),
    Storage {
        account: AccountHash,
        path: NibblePath,
    },
}

/// Update entry inside `StateDiff`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathUpdate {
    /// MPT node put (`Some(rlp_bytes)` where `[0x80]` at empty path is empty root) or delete (`None` / empty bytes).
    Node {
        path: NibblePath,
        value: Option<Bytes>,
    },
    /// Flat account put or delete.
    FlatAccount {
        account: AccountHash,
        state: Option<AccountState>,
    },
    /// Flat storage slot put or delete (`Some(U256::ZERO)` normalizes to delete).
    FlatStorage {
        slot: SlotHash,
        value: Option<U256>,
    },
}

/// Block-level state mutation input per ARCHITECTURE.md §6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDiff {
    pub parent: BlockId,
    pub block: BlockId,
    pub state_updates: Vec<PathUpdate>,
    pub storage_updates: Vec<(AccountHash, Vec<PathUpdate>)>,
    pub wiped_storages: Vec<AccountHash>,
}

/// Decoded ethrex terminated flat/node key (ARCHITECTURE.md §1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslatedEthrexKey {
    StateNode(NibblePath),
    FlatAccount(AccountHash),
    StorageNode {
        account: AccountHash,
        path: NibblePath,
    },
    FlatStorage {
        account: AccountHash,
        slot: SlotHash,
    },
}

/// Fast zero-copy packer for 64 validated nibbles into a 32-byte `H256` without allocating
/// an intermediate 64-byte `NibblePath`.
#[inline]
fn pack_64_nibbles_to_h256(nibbles: &[u8]) -> Result<H256, DiffError> {
    debug_assert_eq!(nibbles.len(), 64);
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 32 {
        let hi = nibbles[i * 2];
        let lo = nibbles[i * 2 + 1];
        if ((hi | lo) & 0xf0) != 0 {
            let bad = if hi >= 16 { hi } else { lo };
            return Err(DiffError::Key(KeyError::InvalidNibble(bad)));
        }
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    Ok(H256(out))
}

/// Translate native `ethrex` `layering.rs` terminated nibble keys:
/// - `64 nibbles + [16]` -> `FlatAccount` (65 bytes)
/// - `64 nibbles + [16] + [17] + 64 nibbles + [16]` -> `FlatStorage` (131 bytes)
/// - `64 nibbles + [16] + [17] + q (0..=64 nibbles)` -> `StorageNode` (66..=130 bytes)
/// - `p (0..=64 nibbles)` -> `StateNode` (0..=64 bytes)
#[inline]
pub fn translate_ethrex_key(nibbles: &[u8]) -> Result<TranslatedEthrexKey, DiffError> {
    let len = nibbles.len();
    if len == 65 && nibbles[64] == 16 {
        let h = pack_64_nibbles_to_h256(&nibbles[..64])?;
        return Ok(TranslatedEthrexKey::FlatAccount(AccountHash(h)));
    }
    if len >= 66 && nibbles[64] == 16 && nibbles[65] == 17 {
        let acct = AccountHash(pack_64_nibbles_to_h256(&nibbles[..64])?);
        let rest = &nibbles[66..];
        if rest.len() == 65 && rest[64] == 16 {
            let slot = SlotHash(pack_64_nibbles_to_h256(&rest[..64])?);
            return Ok(TranslatedEthrexKey::FlatStorage {
                account: acct,
                slot,
            });
        }
        if rest.len() <= 64 {
            let path = NibblePath::from_nibbles(rest)?;
            return Ok(TranslatedEthrexKey::StorageNode {
                account: acct,
                path,
            });
        }
        return Err(DiffError::InvalidTerminatedKey);
    }
    if len <= 64 {
        return Ok(TranslatedEthrexKey::StateNode(NibblePath::from_nibbles(
            nibbles,
        )?));
    }
    Err(DiffError::InvalidTerminatedKey)
}

/// Parent snapshot reader interface used during `StateDiff` normalization.
pub trait ParentStateView {
    fn parent_account(&self, account: AccountHash) -> Result<Option<FlatAccountRow>, DiffError>;
    fn parent_accounts_batch(
        &self,
        accounts: &[AccountHash],
    ) -> Result<Vec<Option<FlatAccountRow>>, DiffError> {
        accounts.iter().map(|&a| self.parent_account(a)).collect()
    }
    fn parent_state_node(&self, path: &NibblePath) -> Result<Option<NodeValue>, DiffError>;
    fn parent_storage_node(
        &self,
        account: AccountHash,
        path: &NibblePath,
    ) -> Result<Option<StorageNodeRow>, DiffError>;
}

/// Normalize and validate a `StateDiff` against its pinned parent snapshot into an immutable
/// `CommitOverlay`, enforcing storage incarnation tokens, wipe barriers, zero-slot deletion,
/// root hash authentication, and changed-path obsolete node cleanup (ARCHITECTURE.md §2–§3).
pub fn normalize_diff(
    diff: &StateDiff,
    parent_view: &dyn ParentStateView,
    is_genesis: bool,
) -> Result<CommitOverlay, DiffError> {
    normalize_diff_inner(diff, parent_view, is_genesis, true)
}

/// Normalize a `StateDiff` produced by an already-authenticated merkleizer (e.g. `ethrex`'s
/// `commit_to_disk` where obsolete node deletions and state/storage roots were already computed
/// and verified), skipping redundant parent-sibling MPT walks while still enforcing storage
/// incarnation tokens, wipe barriers, zero-slot deletions, and root-node hash checks.
pub fn normalize_diff_prevalidated(
    diff: &StateDiff,
    parent_view: &dyn ParentStateView,
    is_genesis: bool,
) -> Result<CommitOverlay, DiffError> {
    normalize_diff_inner(diff, parent_view, is_genesis, false)
}

fn normalize_diff_inner(
    diff: &StateDiff,
    parent_view: &dyn ParentStateView,
    is_genesis: bool,
    reconcile_mpt: bool,
) -> Result<CommitOverlay, DiffError> {
    let new_incarnation = if is_genesis {
        1u64
    } else {
        diff.block
            .number
            .checked_add(1)
            .ok_or(DiffError::GenerationOverflow(diff.block.number))?
    };

    let mut wiped_set: HashSet<AccountHash> = HashSet::new();
    for &owner in &diff.wiped_storages {
        wiped_set.insert(owner);
    }

    // Batch-prefetch every parent account referenced in this diff in a single physical traversal!
    let mut unique_accts: Vec<AccountHash> = Vec::new();
    let mut seen_accts: HashSet<AccountHash> = HashSet::new();
    for upd in &diff.state_updates {
        if let PathUpdate::FlatAccount { account, .. } = upd
            && seen_accts.insert(*account)
        {
            unique_accts.push(*account);
        }
    }
    for &owner in &diff.wiped_storages {
        if seen_accts.insert(owner) {
            unique_accts.push(owner);
        }
    }
    for (owner, _) in &diff.storage_updates {
        if seen_accts.insert(*owner) {
            unique_accts.push(*owner);
        }
    }
    let prefetched_rows = if unique_accts.is_empty() {
        Vec::new()
    } else {
        parent_view.parent_accounts_batch(&unique_accts)?
    };
    let parent_accts: HashMap<AccountHash, Option<FlatAccountRow>> = unique_accts
        .into_iter()
        .zip(prefetched_rows)
        .collect();

    let mut accounts: HashMap<AccountHash, Option<FlatAccountRow>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut raw_state_nodes: HashMap<NibblePath, Option<NodeValue>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut wiped_owners: HashMap<AccountHash, u64, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    // 1. Apply state updates in producer order (preserving last update for repeated addresses).
    for upd in &diff.state_updates {
        match upd {
            PathUpdate::FlatAccount { account, state } => match state {
                Some(acc_state) => {
                    let parent_row = parent_accts.get(account).copied().flatten();
                    let storage_generation = match parent_row {
                        Some(pr) if !wiped_set.contains(account) => pr.storage_generation,
                        _ => new_incarnation,
                    };
                    accounts.insert(
                        *account,
                        Some(FlatAccountRow {
                            storage_generation,
                            account: *acc_state,
                        }),
                    );
                }
                None => {
                    accounts.insert(*account, None);
                    wiped_set.insert(*account);
                    wiped_owners.insert(*account, 0);
                }
            },
            PathUpdate::Node { path, value } => {
                if path.len() > 64 {
                    return Err(DiffError::Key(KeyError::PathTooLong(path.len())));
                }
                match value {
                    None => {
                        raw_state_nodes.insert(*path, None);
                    }
                    Some(bytes) if bytes.is_empty() => {
                        raw_state_nodes.insert(*path, None);
                    }
                    Some(bytes) => {
                        let nv = NodeValue::from_rlp(bytes.clone())?;
                        raw_state_nodes.insert(*path, Some(nv));
                    }
                }
            }
            PathUpdate::FlatStorage { .. } => {
                // Ignored in state_updates; storage belongs in storage_updates.
            }
        }
    }

    // Ensure every explicitly wiped owner has a wipe barrier with its new incarnation token.
    for &owner in &wiped_set {
        let gen_token = match accounts.get(&owner) {
            Some(Some(row)) => row.storage_generation,
            Some(None) => 0,
            None => {
                // Account was wiped without an explicit FlatAccount update in state_updates:
                // if it existed in parent, bump its incarnation token and reset its storage_root
                // to EMPTY_TRIE_HASH so stale pre-wipe roots are never retained.
                if let Some(mut parent_row) = parent_accts.get(&owner).copied().flatten() {
                    parent_row.storage_generation = new_incarnation;
                    parent_row.account.storage_root = EMPTY_TRIE_HASH;
                    accounts.insert(owner, Some(parent_row));
                    new_incarnation
                } else {
                    new_incarnation
                }
            }
        };
        wiped_owners.insert(owner, gen_token);
    }

    // 2. Verify post-state root node hash if supplied, and run authenticated changed-path walk
    //    to emit deletes for obsolete internal state MPT paths.
    let mut state_nodes = raw_state_nodes.clone();
    if let Some(root_entry) = raw_state_nodes.get(&NibblePath::empty()) {
        let supplied_hash = match root_entry {
            Some(nv) => nv.hash,
            None => EMPTY_TRIE_HASH,
        };
        if supplied_hash != diff.block.state_root {
            return Err(DiffError::StateRootMismatch {
                expected: diff.block.state_root,
                actual: supplied_hash,
            });
        }
        if reconcile_mpt {
            reconcile_mpt_scope(
                &raw_state_nodes,
                &|p| parent_view.parent_state_node(p),
                false,
                &mut state_nodes,
            )?;
        }
    }

    // 3. Apply per-owner storage updates in order (resolving owner's final storage_generation).
    let mut storage_slots: HashMap<(AccountHash, SlotHash), Option<FlatStorageRow>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);
    let mut storage_nodes: HashMap<(AccountHash, NibblePath), Option<StorageNodeRow>, FastBuildHasher> =
        HashMap::with_hasher(FastBuildHasher);

    for (owner, updates) in &diff.storage_updates {
        let final_owner_row = match accounts.get(owner) {
            Some(Some(r)) => Some(*r),
            Some(None) => None,
            None => parent_accts.get(owner).copied().flatten(),
        };
        let Some(owner_row) = final_owner_row else {
            // Owner does not exist after this block; storage namespace is empty/deleted.
            continue;
        };
        let gen_token = owner_row.storage_generation;
        let mut raw_owner_nodes: HashMap<NibblePath, Option<NodeValue>, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);

        for upd in updates {
            match upd {
                PathUpdate::FlatStorage { slot, value } => match value {
                    Some(v) if !v.is_zero() => {
                        storage_slots.insert(
                            (*owner, *slot),
                            Some(FlatStorageRow {
                                storage_generation: gen_token,
                                value: *v,
                            }),
                        );
                    }
                    _ => {
                        storage_slots.insert((*owner, *slot), None);
                    }
                },
                PathUpdate::Node { path, value } => {
                    if path.len() > 64 {
                        return Err(DiffError::Key(KeyError::PathTooLong(64 + path.len())));
                    }
                    match value {
                        None => {
                            raw_owner_nodes.insert(*path, None);
                        }
                        Some(bytes) if bytes.is_empty() => {
                            raw_owner_nodes.insert(*path, None);
                        }
                        Some(bytes) => {
                            let nv = NodeValue::from_rlp(bytes.clone())?;
                            raw_owner_nodes.insert(*path, Some(nv));
                        }
                    }
                }
                PathUpdate::FlatAccount { .. } => {}
            }
        }

        // Verify storage root node hash against owner account's storage_root if root supplied.
        let mut reconciled_owner_nodes = raw_owner_nodes.clone();
        if let Some(root_entry) = raw_owner_nodes.get(&NibblePath::empty()) {
            let supplied_hash = match root_entry {
                Some(nv) => nv.hash,
                None => EMPTY_TRIE_HASH,
            };
            if supplied_hash != owner_row.account.storage_root {
                return Err(DiffError::StorageRootMismatch {
                    account: *owner,
                    expected: owner_row.account.storage_root,
                    actual: supplied_hash,
                });
            }
            if reconcile_mpt {
                let was_wiped = wiped_owners.contains_key(owner);
                reconcile_mpt_scope(
                    &raw_owner_nodes,
                    &|p| {
                        if was_wiped {
                            Ok(None)
                        } else {
                            Ok(parent_view
                                .parent_storage_node(*owner, p)?
                                .map(|r| r.node))
                        }
                    },
                    was_wiped,
                    &mut reconciled_owner_nodes,
                )?;
            }
        }

        for (path, nv_opt) in reconciled_owner_nodes {
            storage_nodes.insert(
                (*owner, path),
                nv_opt.map(|node| StorageNodeRow {
                    storage_generation: gen_token,
                    node,
                }),
            );
        }
    }

    let mut overlay = CommitOverlay {
        block: diff.block,
        parent: diff.parent,
        state_nodes,
        accounts,
        wiped_owners,
        storage_nodes,
        storage_slots,
        state_anchors: HashMap::with_hasher(FastBuildHasher),
        state_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
        storage_anchors: HashMap::with_hasher(FastBuildHasher),
        storage_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
        account_anchor_locs: HashMap::with_hasher(FastBuildHasher),
        accounts_sorted: Vec::new(),
        storage_by_account: HashMap::with_hasher(FastBuildHasher),
        state_anchors_l3: Vec::new(),
        state_anchors_l2: Vec::new(),
        state_anchors_decoded: HashMap::with_hasher(FastBuildHasher),
        storage_anchors_decoded: HashMap::with_hasher(FastBuildHasher),
        bloom: Box::default(),
        approx_bytes: 0,
    };
    overlay.build_bloom();
    overlay.approx_bytes = overlay.estimate_bytes();
    Ok(overlay)
}

/// Authenticated changed-path walk comparing parent and new MPTs from root `[]`.
/// Skips subtrees where `(path, hash)` matches parent, validates changed child references,
/// and emits `None` deletes for old-only paths that became unreachable after branch collapse.
fn reconcile_mpt_scope<F>(
    supplied: &HashMap<NibblePath, Option<NodeValue>, FastBuildHasher>,
    parent_get: &F,
    old_is_empty: bool,
    out: &mut HashMap<NibblePath, Option<NodeValue>, FastBuildHasher>,
) -> Result<(), DiffError>
where
    F: Fn(&NibblePath) -> Result<Option<NodeValue>, DiffError>,
{
    let root_path = NibblePath::empty();
    let old_root = if old_is_empty {
        None
    } else {
        parent_get(&root_path)?
    };
    let new_root = supplied.get(&root_path).and_then(|o| o.clone());

    let mut old_visited: HashSet<NibblePath> = HashSet::new();
    let mut new_reachable: HashSet<NibblePath> = HashSet::new();

    walk_pair(
        root_path,
        old_root.as_ref(),
        new_root.as_ref(),
        supplied,
        parent_get,
        &mut old_visited,
        &mut new_reachable,
    )?;

    // Emit explicit deletes for old-only paths that are no longer reachable in the new trie.
    for old_path in old_visited {
        if !new_reachable.contains(&old_path) {
            out.insert(old_path, None);
        }
    }
    Ok(())
}

fn walk_pair<F>(
    path: NibblePath,
    old_node: Option<&NodeValue>,
    new_node: Option<&NodeValue>,
    supplied: &HashMap<NibblePath, Option<NodeValue>, FastBuildHasher>,
    parent_get: &F,
    old_visited: &mut HashSet<NibblePath>,
    new_reachable: &mut HashSet<NibblePath>,
) -> Result<(), DiffError>
where
    F: Fn(&NibblePath) -> Result<Option<NodeValue>, DiffError>,
{
    if let (Some(o), Some(n)) = (old_node, new_node)
        && o.hash == n.hash
    {
        new_reachable.insert(path);
        return Ok(());
    }

    if let Some(o) = old_node {
        old_visited.insert(path);
        for (child_path, child_ref) in extract_hashed_children(&path, o)? {
            if let Some(old_child) = parent_get(&child_path)?
                && old_child.hash == child_ref
            {
                // If new_node doesn't share this exact child, we'll inspect below.
                // Mark old subtree if it wasn't preserved.
                let preserved = new_node
                    .map(|n| {
                        extract_hashed_children(&path, n)
                            .unwrap_or_default()
                            .into_iter()
                            .any(|(np, nh)| np == child_path && nh == child_ref)
                    })
                    .unwrap_or(false);
                if !preserved {
                    collect_old_subtree(child_path, &old_child, parent_get, old_visited)?;
                }
            }
        }
    }

    if let Some(n) = new_node {
        new_reachable.insert(path);
        for (child_path, child_hash) in extract_hashed_children(&path, n)? {
            let old_child = parent_get(&child_path)?;
            if let Some(ref oc) = old_child
                && oc.hash == child_hash
                && !supplied.contains_key(&child_path)
            {
                // Unchanged subtree: skip!
                new_reachable.insert(child_path);
                continue;
            }
            let resolved_new = match supplied.get(&child_path) {
                Some(Some(nv)) if nv.hash == child_hash => Some(nv.clone()),
                _ => match old_child.as_ref() {
                    Some(oc) if oc.hash == child_hash => Some(oc.clone()),
                    _ => {
                        return Err(DiffError::UnresolvedChild {
                            path: child_path,
                            hash: child_hash,
                        });
                    }
                },
            };
            walk_pair(
                child_path,
                old_child.as_ref(),
                resolved_new.as_ref(),
                supplied,
                parent_get,
                old_visited,
                new_reachable,
            )?;
        }
    }
    Ok(())
}

fn collect_old_subtree<F>(
    path: NibblePath,
    node: &NodeValue,
    parent_get: &F,
    old_visited: &mut HashSet<NibblePath>,
) -> Result<(), DiffError>
where
    F: Fn(&NibblePath) -> Result<Option<NodeValue>, DiffError>,
{
    old_visited.insert(path);
    for (child_path, child_hash) in extract_hashed_children(&path, node)? {
        if let Some(child) = parent_get(&child_path)?
            && child.hash == child_hash
        {
            collect_old_subtree(child_path, &child, parent_get, old_visited)?;
        }
    }
    Ok(())
}

/// Extract `(child_path, 32-byte_child_hash)` references from a Branch or Extension node
/// (recursing into inline embedded nodes shorter than 32 bytes).
fn extract_hashed_children(
    parent_path: &NibblePath,
    node: &NodeValue,
) -> Result<Vec<(NibblePath, H256)>, DiffError> {
    let mut out = Vec::new();
    match node.kind {
        NodeKind::EmptyRoot | NodeKind::Leaf => {}
        NodeKind::Branch => {
            let items = rlp_decode_list(&node.rlp)?;
            for (nib, &item) in items[..16].iter().enumerate() {
                if item == [0x80] {
                    continue;
                }
                let mut child_path = *parent_path;
                child_path.push(nib as u8)?;
                collect_child_ref(child_path, item, &mut out)?;
            }
        }
        NodeKind::Extension => {
            let items = rlp_decode_list(&node.rlp)?;
            let compact = rlp_decode_bytes(items[0])?;
            let (nibbles, _) = decode_hp_compact(compact)?;
            let ext_suffix = NibblePath::from_nibbles(&nibbles)?;
            let child_path = parent_path.concat(&ext_suffix)?;
            collect_child_ref(child_path, items[1], &mut out)?;
        }
    }
    Ok(out)
}

fn collect_child_ref(
    child_path: NibblePath,
    item_rlp: &[u8],
    out: &mut Vec<(NibblePath, H256)>,
) -> Result<(), DiffError> {
    if item_rlp[0] < 0xc0 {
        // Hashed child reference (32-byte RLP string).
        let bytes = rlp_decode_bytes(item_rlp)?;
        if bytes.len() == 32 {
            out.push((child_path, H256::from_slice(bytes)?));
        }
    } else {
        // Embedded inline RLP node (< 32 bytes): recurse into its children!
        let embedded = NodeValue::from_rlp(Bytes::copy_from_slice(item_rlp))?;
        let nested = extract_hashed_children(&child_path, &embedded)?;
        out.extend(nested);
    }
    Ok(())
}

/// Helper to build a minimal valid Ethereum MPT leaf node RLP (useful for tests and adapters).
pub fn encode_mpt_leaf_rlp(remaining_nibbles: &[u8], value_bytes: &[u8]) -> Bytes {
    let compact = crate::codec::encode_hp_compact(remaining_nibbles, true);
    let mut payload = Vec::new();
    crate::codec::rlp_encode_bytes(&compact, &mut payload);
    crate::codec::rlp_encode_bytes(value_bytes, &mut payload);
    let mut out = Vec::with_capacity(payload.len() + 3);
    crate::codec::rlp_encode_list_header(payload.len(), &mut out);
    out.extend_from_slice(&payload);
    Bytes::from(out)
}

/// Helper to build a valid Ethereum MPT branch node RLP from 16 optional child RLPs (32-byte
/// hashes are encoded as RLP byte strings; shorter nodes are embedded inline).
pub fn encode_mpt_branch_rlp(children: &[Option<&[u8]>; 16]) -> Bytes {
    let mut payload = Vec::new();
    for child in children {
        match child {
            None => payload.push(0x80),
            Some(node_rlp) => {
                if node_rlp.len() < 32 {
                    payload.extend_from_slice(node_rlp);
                } else {
                    let h = keccak256(node_rlp);
                    crate::codec::rlp_encode_bytes(h.as_bytes(), &mut payload);
                }
            }
        }
    }
    // 17th value item (always empty for fixed-length secure Ethereum tries)
    payload.push(0x80);
    let mut out = Vec::with_capacity(payload.len() + 3);
    crate::codec::rlp_encode_list_header(payload.len(), &mut out);
    out.extend_from_slice(&payload);
    Bytes::from(out)
}
