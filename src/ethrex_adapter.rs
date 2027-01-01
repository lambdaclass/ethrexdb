#![forbid(unsafe_code)]

//! Clean, zero-copy-friendly `ethrex` `StateView` / `TrieDB` / `Store` integration adapter.
//!
//! Mirrors `ethrex`'s exact batch read and block-update contracts (`crates/storage/store.rs`,
//! `crates/common/trie/db.rs`, `crates/common/types/account_update.rs`) without pulling heavy
//! workspace dependencies into `ethrexdb`, ready to drop into `ethrex/crates/storage/` as an
//! opt-in live-state backend.
//!
//! - `EthrexStateView::account_states_batch(&[[u8; 20]])` (hashes each raw address once)
//! - `EthrexStateView::storage_slots_batch(&[(AccountHash, SlotHash)])`
//! - `EthrexStateView::storage_values_batch_raw(&[(AccountHash, H256, H256)])`
//! - `EthrexStateView::trie_nodes_batch(&[NodeKey])`
//! - `EthrexTrieDb::get` / `EthrexTrieDb::multi_get` returning canonical full `AccountState` RLP
//!   for flat account leaves (while storing `SlimAccount` on disk) and raw MPT node RLP
//! - `EthrexStateStore::apply_account_updates` honoring producer order for repeated addresses,
//!   `removed`, `removed_storage` wipe barriers, same-block post-wipe writes, and zero-slot deletes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwapOption;
use bytes::Bytes;

use crate::block_journal::{
    BlockJournal, BlockJournalStats, JournalEntry, JournalError, JournalIdentity,
    JournalScrubReport,
};
use crate::bulk::{BulkConfig, BulkError, BulkLoadStats};
use crate::code_slab::{CodeScrubReport, CodeSlab, CodeSlabStats};
use crate::codec::{AccountState, rlp_decode_u256};
pub use crate::db::{PrewarmStats, V2SessionPrefetchHandle};
use crate::db::{
    At, Batch, BulkFlatAccount, Config, Database, DbError, Durable, FlatBlockUpdate, MigrateReport,
    PreparedProofsV2, ReadSnapshot, Result, ScrubRangeReport, ScrubReport, SnapshotReport,
    V2BlockCommitSession, V2CommitReceipt, Visible, WarmBatchReport,
};
use crate::diff::{
    DiffError, NodeKey, PathUpdate, StateDiff, TranslatedEthrexKey, translate_ethrex_key,
};
use crate::io::{IoError, PageStore};
#[cfg(not(target_os = "linux"))]
use crate::io::posix::PosixFileStore;
#[cfg(target_os = "linux")]
use crate::io::uring::{
    IoUringDirectStore, RECOMMENDED_ETHREX_QUEUE_DEPTH, RECOMMENDED_ETHREX_WORKERS,
};
use crate::key::{
    AccountHash, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash, U256, hash_address, hash_slot,
};
use crate::merkle_v2::AccountProofV2;
use crate::ring::BlockId;
use crate::tree::TraversalStats;

mod prepared;
pub use prepared::PreparedReadStats;

/// 20-byte raw Ethereum address matching `ethrex_common::Address`.
pub type Address = [u8; 20];

/// Mirrors `ethrex_common::types::AccountUpdate` for live-state mutation commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EthrexAccountUpdate {
    /// Raw 20-byte Ethereum address (hashed once inside the adapter).
    pub address: Address,
    /// When true, deletes the account and erases its storage namespace.
    pub removed: bool,
    /// Optional updated canonical account state (`None` leaves existing account info unchanged
    /// unless `removed == true`).
    pub info: Option<AccountState>,
    /// Raw 32-byte storage slot keys and post-execution values (`U256::ZERO` deletes the slot).
    pub added_storage: Vec<(H256, U256)>,
    /// When true, wipes the account's prior storage trie BEFORE applying `added_storage`.
    pub removed_storage: bool,
}

impl EthrexAccountUpdate {
    pub fn new(address: Address) -> Self {
        Self {
            address,
            removed: false,
            info: None,
            added_storage: Vec::new(),
            removed_storage: false,
        }
    }

    pub fn removed(address: Address) -> Self {
        Self {
            address,
            removed: true,
            info: None,
            added_storage: Vec::new(),
            removed_storage: true,
        }
    }
}

/// Single MPT node update entry: `(unterminated_nibbles_or_ethrex_key, Some(node_rlp) | None)`.
pub type TrieNodeUpdate = (Vec<u8>, Option<Bytes>);

/// Optional batch of authenticated MPT node updates produced by `ethrex`'s merkleizer alongside
/// `EthrexAccountUpdate`s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EthrexTrieBatch {
    /// State MPT node updates.
    pub state_nodes: Vec<TrieNodeUpdate>,
    /// Per-account storage MPT node updates.
    pub storage_nodes: Vec<(AccountHash, Vec<TrieNodeUpdate>)>,
}

/// Zero-RLP typed account state paired with optional bytecode from `ethrexdb.code`.
pub type AccountWithCode = (AccountState, Option<Bytes>);

/// Snapshot-bound `ethrex` `StateView` adapter wrapping an immutable [`ReadSnapshot`] and an
/// optional lock-free handle to the attached [`CodeSlab`] bytecode sidecar.
pub struct EthrexStateView {
    prepared: Option<Box<prepared::PreparedReads>>,
    snapshot: ReadSnapshot,
    code_slab: Option<Arc<ArcSwapOption<CodeSlab>>>,
}

impl EthrexStateView {
    #[inline]
    pub fn new(snapshot: ReadSnapshot) -> Self {
        Self {
            prepared: None,
            snapshot,
            code_slab: None,
        }
    }

    #[inline]
    pub(crate) fn with_code_slab(
        snapshot: ReadSnapshot,
        code_slab: Arc<ArcSwapOption<CodeSlab>>,
    ) -> Self {
        Self {
            prepared: None,
            snapshot,
            code_slab: Some(code_slab),
        }
    }

    #[inline]
    pub fn snapshot(&self) -> &ReadSnapshot {
        &self.snapshot
    }

    #[inline]
    pub fn into_snapshot(self) -> ReadSnapshot {
        self.snapshot
    }

    #[inline]
    pub fn state_root(&self) -> H256 {
        self.snapshot.state_root()
    }

    #[inline]
    pub fn block(&self) -> BlockId {
        self.snapshot.block()
    }

    /// Advertises complete flat-KV coverage for this snapshot scope (ARCHITECTURE.md §6).
    #[inline]
    pub fn flatkeyvalue_computed(&self) -> bool {
        true
    }

    /// Point account lookup by raw 20-byte Ethereum address (hashes address once).
    #[inline]
    pub fn account_state(&self, address: &Address) -> Result<Option<AccountState>> {
        self.get_account_direct(hash_address(address))
    }

    /// Native zero-RLP typed account lookup by pre-hashed `AccountHash`.
    #[inline]
    pub fn get_account_direct(&self, hashed_addr: AccountHash) -> Result<Option<AccountState>> {
        if let Some(reads) = &self.prepared
            && let Some(value) = reads.accounts.get(&hashed_addr)
        {
            return Ok(value);
        }
        self.snapshot.get_account_direct(hashed_addr)
    }

    /// Exhaustively visit every live reachable `(AccountHash, AccountState)` visible at this
    /// pinned MVCC snapshot (durable pages + live overlays in one coherent snapshot boundary).
    pub fn visit_live_accounts<F>(&self, on_account: F) -> Result<()>
    where
        F: FnMut(AccountHash, AccountState) -> Result<()>,
    {
        self.snapshot.visit_live_accounts(on_account)
    }

    /// Read contract bytecode by `code_hash` from the attached `ethrexdb.code` sidecar (returns
    /// `Ok(Some(Bytes::new()))` for `EMPTY_KECCAK_HASH`, `Ok(None)` if not attached or missing).
    #[inline]
    pub fn get_code(&self, code_hash: H256) -> Result<Option<Bytes>> {
        if code_hash == crate::key::EMPTY_KECCAK_HASH {
            return Ok(Some(Bytes::new()));
        }
        let Some(ref slab_slot) = self.code_slab else {
            return Ok(None);
        };
        let guard = slab_slot.load();
        let Some(slab) = guard.as_deref() else {
            return Ok(None);
        };
        slab.get(code_hash)
    }

    /// O(1) pure-RAM contract bytecode length lookup from the attached `ethrexdb.code` sidecar
    /// index (returns `Some(0)` for `EMPTY_KECCAK_HASH`, `None` if unattached or absent).
    #[inline]
    pub fn get_code_len(&self, code_hash: H256) -> Option<u32> {
        if code_hash == crate::key::EMPTY_KECCAK_HASH {
            return Some(0);
        }
        let slab_slot = self.code_slab.as_ref()?;
        let guard = slab_slot.load();
        guard.as_deref()?.get_len(code_hash)
    }

    /// Milestone 25: Zero-RLP direct typed account + bytecode lookup by pre-hashed `AccountHash`
    /// for direct LEVM execution (returns `Ok(Some((state, Some(Bytes::new()))))` for EOAs without
    /// touching `CodeSlab`, or fetches contract bytecode zero-copy from the attached `CodeSlab`!).
    #[inline]
    pub fn get_account_and_code_hashed(
        &self,
        acct: AccountHash,
    ) -> Result<Option<AccountWithCode>> {
        let Some(state) = self.get_account_direct(acct)? else {
            return Ok(None);
        };
        let code = if state.code_hash == crate::key::EMPTY_KECCAK_HASH {
            Some(Bytes::new())
        } else {
            self.get_code(state.code_hash)?
        };
        Ok(Some((state, code)))
    }

    /// Milestone 25: Zero-RLP direct typed account + bytecode lookup by raw 20-byte Ethereum
    /// address (hashes address once and fetches `AccountState` + optional `CodeSlab` bytecode!).
    #[inline]
    pub fn get_account_and_code_direct(
        &self,
        addr: [u8; 20],
    ) -> Result<Option<AccountWithCode>> {
        self.get_account_and_code_hashed(hash_address(&addr))
    }

    /// Milestone 25: Coalesced batched zero-RLP `AccountState` + `CodeSlab` lookup resolving ALL
    /// accounts in ONE `multi_get_accounts_direct` wave and ALL cold non-empty contract bytecodes
    /// in ONE parallel sorted-offset `CodeSlab::get_batch` wave!
    pub fn multi_get_accounts_and_codes_hashed(
        &self,
        accounts: &[AccountHash],
    ) -> Result<Vec<Option<AccountWithCode>>> {
        let acct_batch = self.snapshot.multi_get_accounts_direct(accounts);
        let mut states: Vec<Option<AccountState>> = Vec::with_capacity(accounts.len());
        let mut code_hashes: Vec<H256> = Vec::new();
        let mut code_positions: Vec<usize> = Vec::new();
        for (i, res) in acct_batch.into_iter().enumerate() {
            let st_opt = res?;
            if let Some(st) = st_opt
                && st.code_hash != crate::key::EMPTY_KECCAK_HASH
            {
                code_hashes.push(st.code_hash);
                code_positions.push(i);
            }
            states.push(st_opt);
        }
        let mut out: Vec<Option<AccountWithCode>> = states
            .into_iter()
            .map(|st_opt| {
                st_opt.map(|st| {
                    let init_code = (st.code_hash == crate::key::EMPTY_KECCAK_HASH).then(Bytes::new);
                    (st, init_code)
                })
            })
            .collect();
        if !code_hashes.is_empty()
            && let Some(ref slab_slot) = self.code_slab
            && let Some(slab) = slab_slot.load().as_deref()
        {
            let fetched = slab.get_batch(&code_hashes);
            for (pos, code_res) in code_positions.into_iter().zip(fetched) {
                let code_opt = code_res?;
                if let Some((_, ref mut slot)) = out[pos] {
                    *slot = code_opt;
                }
            }
        }
        Ok(out)
    }

    /// Native zero-RLP typed account lookup by raw 32-byte `keccak256(address)`.
    #[inline]
    pub fn get_account_by_bytes(&self, hashed_addr: &[u8; 32]) -> Result<Option<AccountState>> {
        self.get_account_direct(AccountHash(H256(*hashed_addr)))
    }

    /// Native zero-RLP typed storage lookup returning big-endian `[u8; 32]`.
    #[inline]
    pub fn get_storage_direct(
        &self,
        hashed_addr: AccountHash,
        hashed_slot: SlotHash,
    ) -> Result<Option<[u8; 32]>> {
        Ok(self
            .storage_at_hashed(hashed_addr, hashed_slot)?
            .map(|v| v.0))
    }

    /// Native zero-RLP typed storage lookup accepting raw 32-byte hashed address and slot.
    #[inline]
    pub fn get_storage_by_bytes(
        &self,
        hashed_addr: &[u8; 32],
        hashed_slot: &[u8; 32],
    ) -> Result<Option<[u8; 32]>> {
        self.get_storage_direct(
            AccountHash(H256(*hashed_addr)),
            SlotHash(H256(*hashed_slot)),
        )
    }

    /// Native zero-RLP batched account lookup by pre-hashed `AccountHash` (zero re-hashing!).
    #[inline]
    pub fn multi_get_accounts_direct(&self, accounts: &[AccountHash]) -> Batch<AccountState> {
        self.snapshot.multi_get_accounts_direct(accounts)
    }

    /// Milestone 20: Single-wave coalesced zero-RLP mixed batch lookup resolving BOTH `accounts`
    /// and `(AccountHash, SlotHash)` storage slots in ONE sorted `FanOutPage`/branch walk + ONE
    /// coalesced ascending `io_uring` read wave + stack-only `DataV5` decode!
    #[inline]
    pub fn multi_get_mixed_direct(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
    ) -> (Batch<AccountState>, Batch<[u8; 32]>) {
        self.snapshot.multi_get_mixed_direct(accounts, slots)
    }

    /// Single-wave coalesced zero-RLP mixed batch lookup returning `(accounts, storage, stats)`.
    #[inline]
    pub fn multi_get_mixed_direct_with_stats(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
    ) -> (Batch<AccountState>, Batch<[u8; 32]>, TraversalStats) {
        self.snapshot
            .multi_get_mixed_direct_with_stats(accounts, slots)
    }

    /// Native zero-RLP batched storage lookup returning big-endian `[u8; 32]` words directly from
    /// `ReadSnapshot::multi_get_storage_direct` (zero intermediate `Vec` allocation!).
    #[inline]
    pub fn multi_get_storage_direct(&self, keys: &[(AccountHash, SlotHash)]) -> Batch<[u8; 32]> {
        self.snapshot.multi_get_storage_direct(keys)
    }

    /// On-demand canonical Yellow Paper `eth_getProof` for Format v2–v5 databases accepting raw
    /// 20-byte Ethereum address and raw 32-byte storage slot keys.
    pub fn get_proof_v2(
        &self,
        address: &Address,
        raw_slots: &[H256],
    ) -> Result<AccountProofV2> {
        let acct = hash_address(address);
        let hashed_slots: Vec<SlotHash> = raw_slots
            .iter()
            .map(|s| hash_slot(s.as_bytes()))
            .collect();
        self.snapshot.get_proof_v2(acct, &hashed_slots)
    }

    /// On-demand canonical Yellow Paper `eth_getProof` for Format v2–v5 databases accepting pre-hashed
    /// `AccountHash` and `SlotHash` keys.
    #[inline]
    pub fn get_proof_v2_hashed(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.snapshot.get_proof_v2(account, slots)
    }

    /// Format v4 alias for [`Self::get_proof_v2`].
    #[inline]
    pub fn get_proof_v4(&self, address: &Address, raw_slots: &[H256]) -> Result<AccountProofV2> {
        self.get_proof_v2(address, raw_slots)
    }

    /// Format v5 alias for [`Self::get_proof_v2`] (`DataV5` + dual-tree `merkle_root`).
    #[inline]
    pub fn get_proof_v5(&self, address: &Address, raw_slots: &[H256]) -> Result<AccountProofV2> {
        self.get_proof_v2(address, raw_slots)
    }

    /// Format v5 alias for [`Self::get_proof_v2_hashed`].
    #[inline]
    pub fn get_proof_v5_hashed(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.snapshot.get_proof_v5(account, slots)
    }

    /// Format v6 alias for [`Self::get_proof_v2`] (co-located leaf-Merkle + compact `merkle_root`).
    #[inline]
    pub fn get_proof_v6(&self, address: &Address, raw_slots: &[H256]) -> Result<AccountProofV2> {
        self.get_proof_v2(address, raw_slots)
    }

    /// Format v6 alias for [`Self::get_proof_v2_hashed`].
    #[inline]
    pub fn get_proof_v6_hashed(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<AccountProofV2> {
        self.snapshot.get_proof_v6(account, slots)
    }

    /// Share one snapshot's upper state trie across many proofs (for example a witness or a
    /// multi-account `eth_getProof`). Proofs equal [`Self::get_proof_v2_hashed`] byte for byte.
    #[inline]
    pub fn prepare_proofs_v2(&self) -> Result<PreparedProofsV2> {
        self.snapshot.prepare_proofs_v2()
    }

    /// Mirrors `ethrex_storage::StateView::account_states_batch`: hashes each 20-byte address
    /// once and resolves all accounts in ONE coalesced traversal (zero OS thread spawn overhead!).
    pub fn account_states_batch(&self, addresses: &[Address]) -> Batch<AccountState> {
        let hashed: Vec<AccountHash> = addresses.iter().map(hash_address).collect();
        self.snapshot.multi_get_accounts(&hashed)
    }

    pub fn account_states_batch_with_stats(
        &self,
        addresses: &[Address],
    ) -> (Batch<AccountState>, TraversalStats) {
        let hashed: Vec<AccountHash> = addresses.iter().map(hash_address).collect();
        self.snapshot.multi_get_accounts_with_stats(&hashed)
    }

    /// Point storage lookup by raw address and raw 32-byte slot key.
    #[inline]
    pub fn storage_at(&self, address: &Address, raw_slot: &H256) -> Result<Option<U256>> {
        self.storage_at_hashed(hash_address(address), hash_slot(raw_slot.as_bytes()))
    }

    /// Point storage lookup by pre-hashed account and slot.
    #[inline]
    pub fn storage_at_hashed(&self, account: AccountHash, slot: SlotHash) -> Result<Option<U256>> {
        if let Some(reads) = &self.prepared
            && let Some(value) = reads.slots.get(&(account, slot))
        {
            return Ok(value);
        }
        self.snapshot.storage(account, slot)
    }

    /// Batched storage slot lookup by pre-hashed `(AccountHash, SlotHash)` pairs, scheduling
    /// owner-account incarnation checks and storage-slot reads in the SAME coalesced physical
    /// traversal (zero OS thread spawn overhead!).
    #[inline]
    pub fn storage_slots_batch(&self, keys: &[(AccountHash, SlotHash)]) -> Batch<U256> {
        self.snapshot.multi_get_storage(keys)
    }

    #[inline]
    pub fn storage_slots_batch_with_stats(
        &self,
        keys: &[(AccountHash, SlotHash)],
    ) -> (Batch<U256>, TraversalStats) {
        self.snapshot.multi_get_storage_with_stats(keys)
    }

    /// [`ReadSnapshot::get_accounts_batch`] for pre-hashed accounts.
    #[inline]
    pub fn get_accounts_batch(
        &self,
        accounts: &[AccountHash],
    ) -> Result<Vec<Option<AccountState>>> {
        self.snapshot.get_accounts_batch(accounts)
    }

    /// [`ReadSnapshot::get_storage_batch`] for pre-hashed `(account, slot)` pairs.
    #[inline]
    pub fn get_storage_batch(&self, keys: &[(AccountHash, SlotHash)]) -> Result<Vec<Option<U256>>> {
        self.snapshot.get_storage_batch(keys)
    }

    /// [`ReadSnapshot::get_storage_for_account_batch`] for pre-hashed slots of one account.
    #[inline]
    pub fn get_storage_for_account_batch(
        &self,
        account: AccountHash,
        slots: &[SlotHash],
    ) -> Result<Vec<Option<U256>>> {
        self.snapshot.get_storage_for_account_batch(account, slots)
    }

    /// Mirrors `ethrex_storage::StateView::storage_values_batch(&[(hashed_address, storage_root, raw_slot)])`:
    /// short-circuits `storage_root == EMPTY_TRIE_HASH` without disk I/O and hashes each raw slot
    /// once before issuing a single batched traversal for all non-empty storage roots.
    pub fn storage_values_batch_raw(&self, slots: &[(AccountHash, H256, H256)]) -> Batch<U256> {
        self.storage_values_batch_raw_with_stats(slots).0
    }

    pub fn storage_values_batch_raw_with_stats(
        &self,
        slots: &[(AccountHash, H256, H256)],
    ) -> (Batch<U256>, TraversalStats) {
        let mut out: Batch<U256> = (0..slots.len()).map(|_| Ok(None)).collect();
        if slots.is_empty() {
            return (out, TraversalStats::default());
        }

        let mut query_keys = Vec::with_capacity(slots.len());
        let mut query_positions = Vec::with_capacity(slots.len());
        for (i, &(acct, storage_root, raw_slot)) in slots.iter().enumerate() {
            if storage_root == EMPTY_TRIE_HASH {
                continue;
            }
            query_keys.push((acct, hash_slot(raw_slot.as_bytes())));
            query_positions.push(i);
        }

        if query_keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let (batch_res, stats) = self.snapshot.multi_get_storage_with_stats(&query_keys);
        for (pos, res) in query_positions.into_iter().zip(batch_res) {
            out[pos] = res;
        }
        (out, stats)
    }

    /// Zero-copy, zero-allocation single raw MPT node RLP lookup invoking `f(Option<&[u8]>)`
    /// directly on the borrowed cached 4 KiB page slice.
    #[inline]
    pub fn trie_node_with<R, F>(&self, key: &NodeKey, f: F) -> Result<R>
    where
        F: FnOnce(Option<&[u8]>) -> R,
    {
        self.snapshot.trie_node_with(key, f)
    }

    /// Batched raw MPT node lookup (combining state and storage nodes in one physical traversal).
    #[inline]
    pub fn trie_nodes_batch(&self, keys: &[NodeKey]) -> Batch<Bytes> {
        self.snapshot.multi_get_trie_nodes(keys)
    }

    #[inline]
    pub fn trie_nodes_batch_with_stats(&self, keys: &[NodeKey]) -> (Batch<Bytes>, TraversalStats) {
        self.snapshot.multi_get_trie_nodes_with_stats(keys)
    }

    /// Borrow a zero-copy `TrieDB` adapter over this snapshot.
    #[inline]
    pub fn open_trie_db(&self) -> EthrexTrieDb<'_> {
        EthrexTrieDb {
            snapshot: &self.snapshot,
        }
    }

    /// Pre-BAL / BAL coalesced account prefetcher: hashes each 20-byte address once and warms
    /// all missing leaf pages into `S3FifoPageCache` in a single `io_uring` wave.
    pub fn prefetch_accounts(&self, addresses: &[Address]) -> TraversalStats {
        let hashed: Vec<AccountHash> = addresses.iter().map(hash_address).collect();
        self.snapshot.prefetch_accounts(&hashed)
    }

    /// Pre-BAL / BAL coalesced storage prefetcher (warms both unresolved owner accounts and
    /// storage leaf pages in the SAME `io_uring` wave).
    #[inline]
    pub fn prefetch_storage_slots(&self, keys: &[(AccountHash, SlotHash)]) -> TraversalStats {
        self.snapshot.prefetch_storage(keys)
    }

    /// Whole-block access-hint prefetcher using pre-hashed `AccountHash` keys (zero re-hashing!).
    #[inline]
    pub fn prefetch_mixed(
        &self,
        accounts: &[AccountHash],
        storage: &[(AccountHash, SlotHash)],
        trie_nodes: &[NodeKey],
    ) -> TraversalStats {
        self.snapshot.prefetch_mixed(accounts, storage, trie_nodes)
    }

    /// Whole-block access-hint prefetcher (usable today for pre-BAL speculative tx warming +
    /// EIP-2930 access lists, and directly for EIP-7928 BAL post-fork).
    pub fn prefetch_block_access_hints(
        &self,
        addresses: &[Address],
        storage: &[(AccountHash, SlotHash)],
        trie_nodes: &[NodeKey],
    ) -> TraversalStats {
        let hashed: Vec<AccountHash> = addresses.iter().map(hash_address).collect();
        self.snapshot.prefetch_mixed(&hashed, storage, trie_nodes)
    }
}

/// Zero-copy borrowed `TrieDB` adapter mirroring `ethrex_trie::TrieDB`.
///
/// Serves ethrex terminated nibble keys (`64 + [16]` flat accounts, `64 + [17] + 64 + [16]`
/// flat storage, `p` state nodes, `64 + [17] + q` storage nodes), converting on-disk `SlimAccount`
/// rows into **canonical full `AccountState` RLP** at the `TrieDB` boundary.
#[derive(Clone, Copy)]
pub struct EthrexTrieDb<'a> {
    snapshot: &'a ReadSnapshot,
}

impl<'a> EthrexTrieDb<'a> {
    #[inline]
    pub fn new(snapshot: &'a ReadSnapshot) -> Self {
        Self { snapshot }
    }

    #[inline]
    pub fn flatkeyvalue_computed(&self) -> bool {
        true
    }

    /// Zero-copy, zero-allocation `TrieDB::get` invoking `f(Option<&[u8]>)` directly on a
    /// stack-encoded RLP buffer or borrowed cached 4 KiB page slice (`get_pinned`-style).
    #[inline]
    pub fn get_with<R, F>(&self, ethrex_nibbles: &[u8], f: F) -> Result<R>
    where
        F: FnOnce(Option<&[u8]>) -> R,
    {
        self.snapshot.trie_db_get_with(ethrex_nibbles, f)
    }

    /// Single-key `TrieDB::get` returning canonical full RLP for flat leaves or raw MPT node RLP.
    #[inline]
    pub fn get(&self, ethrex_nibbles: &[u8]) -> Result<Option<Bytes>> {
        self.snapshot.trie_db_get(ethrex_nibbles)
    }

    /// Batched `TrieDB::multi_get` preserving input order, duplicates, misses, and per-key errors,
    /// executing all unresolved disk reads in ONE combined level-by-level physical traversal.
    #[inline]
    pub fn multi_get(&self, ethrex_keys: &[&[u8]]) -> Batch<Bytes> {
        self.snapshot.multi_get_trie_db_keys(ethrex_keys)
    }

    #[inline]
    pub fn multi_get_with_stats(&self, ethrex_keys: &[&[u8]]) -> (Batch<Bytes>, TraversalStats) {
        self.snapshot.multi_get_trie_db_keys_with_stats(ethrex_keys)
    }
}

/// Milestone 54: Clonable, `Send + Sync` adapter handle wrapping [`V2SessionPrefetchHandle`] so
/// `ethrex` `LEVM::warm_block` Wave-1 threads can submit raw `Address` / `U256` (or pre-hashed
/// `AccountHash` / `SlotHash`) dirty hints off Core 0 in ~40 ns without holding `&mut` on the
/// active block session.
#[derive(Clone)]
pub struct EthrexSessionPrefetchHandle {
    inner: V2SessionPrefetchHandle,
}

const _: () = {
    fn assert_send_sync<T: Clone + Send + Sync>() {}
    let _ = assert_send_sync::<EthrexSessionPrefetchHandle>;
};

impl From<V2SessionPrefetchHandle> for EthrexSessionPrefetchHandle {
    #[inline]
    fn from(inner: V2SessionPrefetchHandle) -> Self {
        Self { inner }
    }
}

impl EthrexSessionPrefetchHandle {
    #[inline]
    pub fn new(inner: V2SessionPrefetchHandle) -> Self {
        Self { inner }
    }

    #[inline]
    pub fn inner(&self) -> &V2SessionPrefetchHandle {
        &self.inner
    }

    /// Submit raw `Address` and `(Address, U256)` Wave-1 hints (hashes once per entry; aborts
    /// immediately before hashing if the owning session is already cancelled or inputs are empty).
    #[inline]
    pub fn submit_wave1_hints(&self, accounts: Vec<Address>, slots: Vec<(Address, U256)>) {
        self.inner.submit_wave1_addresses(&accounts, &slots);
    }

    /// Submit pre-hashed `(AccountHash, SlotHash)` Wave-1 hints with zero re-hashing.
    #[inline]
    pub fn submit_wave1_hashed_hints(
        &self,
        accounts: Vec<AccountHash>,
        slots: Vec<(AccountHash, SlotHash)>,
    ) {
        self.inner.submit_wave1_hints(accounts, slots);
    }

    /// Returns `true` once the owning block session has entered `finish()` or been dropped.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

/// Live-state store facade wrapping `Arc<Database>` with `ethrex`-shaped read/write entry points,
/// an optional content-addressed `ethrexdb.code` immutable bytecode sidecar, and an optional
/// zero-L1-overhead L2 [`BlockJournal`] logical WAL sidecar.
#[derive(Clone)]
pub struct EthrexStateStore {
    db: Arc<Database>,
    code_slab: Arc<ArcSwapOption<CodeSlab>>,
    block_journal: Arc<ArcSwapOption<BlockJournal>>,
    /// Serializes L2 `commit_l2_*` / `rollback_l2*` sequences across cloned store handles so
    /// `validate -> db mutate -> journal append/rollback` never interleaves. Never acquired by L1.
    l2_op_lock: Arc<Mutex<()>>,
}

impl EthrexStateStore {
    #[inline]
    pub fn new(db: Arc<Database>) -> Self {
        Self {
            db,
            code_slab: Arc::new(ArcSwapOption::empty()),
            block_journal: Arc::new(ArcSwapOption::empty()),
            l2_op_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Construct a store facade sharing an existing attached [`CodeSlab`] (e.g. across atomic
    /// database activation after snap sync).
    #[inline]
    pub fn with_shared_code_slab(db: Arc<Database>, code_slab: Option<Arc<CodeSlab>>) -> Self {
        Self {
            db,
            code_slab: Arc::new(ArcSwapOption::new(code_slab)),
            block_journal: Arc::new(ArcSwapOption::empty()),
            l2_op_lock: Arc::new(Mutex::new(())),
        }
    }

    #[inline]
    pub fn database(&self) -> &Database {
        &self.db
    }

    #[inline]
    pub fn database_arc(&self) -> Arc<Database> {
        Arc::clone(&self.db)
    }

    /// Attach (or create) an optional content-addressed `ethrexdb.code` bytecode sidecar so
    /// `ethrex` can drop its cold RocksDB `CODE` CF without touching `ethrexdb.dat`.
    ///
    /// # Durability order
    ///
    /// Bytecode must be durable before a checkpoint persists state that refers to it.
    /// [`Self::checkpoint_through`] and [`Self::shutdown`] flush the attached slab first. The
    /// automatic checkpoints of [`Database`] ([`crate::Config::auto_checkpoint`]), and calls made
    /// on [`Self::database`] directly, do not know about the slab. With those, call
    /// [`Self::flush_code_slab`] after storing new bytecode and **before** committing the block
    /// that refers to it. Otherwise a power cut can leave durable accounts without their code.
    pub fn attach_code_slab(&self, path: &Path, cache_bytes: usize) -> Result<CodeSlabStats> {
        self.attach_slab(CodeSlab::open_or_create(path, cache_bytes)?)
    }

    /// [`Self::attach_code_slab`], except that a new file stores its bytecode compressed. See
    /// [`CodeSlab::open_or_create_compressed`].
    pub fn attach_code_slab_compressed(
        &self,
        path: &Path,
        cache_bytes: usize,
    ) -> Result<CodeSlabStats> {
        self.attach_slab(CodeSlab::open_or_create_compressed(path, cache_bytes)?)
    }

    fn attach_slab(&self, slab: CodeSlab) -> Result<CodeSlabStats> {
        let slab = Arc::new(slab);
        let stats = slab.stats();
        self.code_slab.store(Some(slab));
        Ok(stats)
    }

    /// Attach an existing `ethrexdb.code` bytecode sidecar strictly read-only (`O_RDONLY` +
    /// `flock(LOCK_SH | LOCK_NB)`).
    pub fn attach_code_slab_read_only(
        &self,
        path: &Path,
        cache_bytes: usize,
    ) -> Result<CodeSlabStats> {
        let slab = Arc::new(CodeSlab::open_read_only(path, cache_bytes)?);
        let stats = slab.stats();
        self.code_slab.store(Some(slab));
        Ok(stats)
    }

    /// Detach the currently attached bytecode sidecar (if any), flushing its `.cidx` index first.
    pub fn detach_code_slab(&self) -> Result<()> {
        if let Some(slab) = self.code_slab.swap(None) {
            slab.sync_and_save_index()?;
        }
        Ok(())
    }

    /// Return a cloned handle to the currently attached [`CodeSlab`], if any.
    #[inline]
    pub fn code_slab(&self) -> Option<Arc<CodeSlab>> {
        self.code_slab.load_full()
    }

    /// Attach (or create) an optional L2 logical [`BlockJournal`] sidecar (`ethrexdb.journal`)
    /// bound strictly to this database's `(db_uuid, genesis_hash)`.
    ///
    /// Fails closed if:
    /// - The backing database was opened read-only ([`JournalError::ReadOnly`]),
    /// - The database has `checkpoint_lag == 0` ([`JournalError::UnsafeCheckpointLag`]),
    /// - Creating a brand-new journal while unsealed overlays exist (`head != durable`),
    /// - The existing journal's lineage disagrees with `durable_head()` or `head_block()`
    ///   ([`JournalError::BaseAheadOfDurable`], [`JournalError::JournalBehindDatabase`], or
    ///   [`JournalError::ForkMismatch`]).
    ///
    /// On sequencer restarts where a journal must already exist, prefer
    /// [`Self::attach_existing_block_journal`] so a misconfigured path or unmounted volume fails
    /// closed instead of creating an empty journal.
    pub fn attach_block_journal(&self, path: &Path) -> Result<BlockJournalStats> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.db.is_read_only() {
            return Err(JournalError::ReadOnly.into());
        }
        if self.db.checkpoint_lag_window() == 0 {
            return Err(JournalError::UnsafeCheckpointLag.into());
        }
        let identity = JournalIdentity {
            db_uuid: self.db.db_uuid(),
            genesis_hash: self.db.genesis_hash(),
        };
        let durable = self.db.durable_head().block;
        let fallback = self.db.durable_fallback_head();
        let head = self.db.head_block();
        // Verify lineage against `[durable, head]` BEFORE any atomic rewrite or header creation so
        // a rejected attach never mutates a mismatched journal or turns a 0-byte file into an
        // empty valid journal. Also stream/compact payloads `<= fallback` during reopen to bound
        // restart RAM while preserving dual-RootPage fallback redundancy!
        let journal = Arc::new(BlockJournal::open_or_create_at_base_verified(
            path,
            identity,
            durable,
            &[durable, head],
            Some(fallback),
        )?);
        let stats = journal.stats();
        self.block_journal.store(Some(journal));
        Ok(stats)
    }

    /// Attach an **existing** non-empty L2 logical [`BlockJournal`] sidecar (`ethrexdb.journal`).
    ///
    /// Recommended for sequencer restarts: fails closed if the file is missing or 0 bytes, or if
    /// its lineage disagrees with `durable_head()` / `head_block()` (without modifying disk).
    pub fn attach_existing_block_journal(&self, path: &Path) -> Result<BlockJournalStats> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.db.is_read_only() {
            return Err(JournalError::ReadOnly.into());
        }
        if self.db.checkpoint_lag_window() == 0 {
            return Err(JournalError::UnsafeCheckpointLag.into());
        }
        let identity = JournalIdentity {
            db_uuid: self.db.db_uuid(),
            genesis_hash: self.db.genesis_hash(),
        };
        let durable = self.db.durable_head().block;
        let fallback = self.db.durable_fallback_head();
        let head = self.db.head_block();
        let journal = Arc::new(BlockJournal::open_existing_verified(
            path,
            identity,
            &[durable, head],
            Some(fallback),
        )?);
        let stats = journal.stats();
        self.block_journal.store(Some(journal));
        Ok(stats)
    }

    /// Attach an existing L2 [`BlockJournal`] sidecar strictly read-only (`O_RDONLY | O_NOFOLLOW`,
    /// `flock(LOCK_SH | LOCK_NB)`), verifying `(db_uuid, genesis_hash)` and lineage against
    /// `durable_head()` without mutating disk.
    pub fn attach_block_journal_read_only(&self, path: &Path) -> Result<BlockJournalStats> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let identity = JournalIdentity {
            db_uuid: self.db.db_uuid(),
            genesis_hash: self.db.genesis_hash(),
        };
        let durable = self.db.durable_head().block;
        let journal = Arc::new(BlockJournal::open_read_only(path, identity)?);
        journal.verify_lineage(durable)?;
        let stats = journal.stats();
        self.block_journal.store(Some(journal));
        Ok(stats)
    }

    /// Detach the currently attached L2 [`BlockJournal`] (if any), syncing pending writes if
    /// writable and untainted.
    pub fn detach_block_journal(&self) -> Result<()> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(journal) = self.block_journal.swap(None)
            && !journal.is_read_only()
            && !journal.is_tainted()
        {
            journal.sync()?;
        }
        Ok(())
    }

    /// Return a cloned handle to the currently attached [`BlockJournal`], if any.
    #[inline]
    pub fn block_journal(&self) -> Option<Arc<BlockJournal>> {
        self.block_journal.load_full()
    }

    /// Return live telemetry for the attached [`BlockJournal`], if any.
    #[inline]
    pub fn block_journal_stats(&self) -> Option<BlockJournalStats> {
        self.block_journal.load().as_deref().map(|j| j.stats())
    }

    /// Return the exact ordered list of journaled blocks newer than `Database::head_block()`
    /// (verifying lineage against both `durable_head()` and `head_block()`) that must be replayed
    /// on startup after an unclean shutdown / `SIGKILL` — or after an in-process reattach — to
    /// recover 100% of preconfirmed L2 blocks with zero data loss.
    ///
    /// Serializes with `prune_block_journal()` under `l2_op_lock` so a concurrent prune cannot
    /// cause a spurious `BaseAheadOfDurable` error.
    pub fn pending_journal_blocks(&self) -> Result<Vec<JournalEntry>> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let durable = self.db.durable_head().block;
        let head = self.db.head_block();
        journal.verify_lineage(durable)?;
        journal.pending_replay_after(head)
    }

    /// Atomically compact the attached [`BlockJournal`] by discarding entries already covered by
    /// **both** double-buffered `RootPage` slots (`Database::durable_fallback_head()`).
    ///
    /// Keeping entries between `durable_fallback_head()` and `durable_head()` preserves local
    /// zero-data-loss recovery even if the newest 4 KiB `RootPage` slot suffers single-page
    /// corruption and `Database::open` falls back to the alternate slot. Use
    /// [`Self::prune_block_journal_to_durable_head`] only if you explicitly wish to trade that
    /// dual-slot fallback window for immediate compaction through `durable_head()`.
    ///
    /// Note: Holds `l2_op_lock` across the atomic rewrite and `sync_all`, which stalls concurrent
    /// `commit_l2_*` calls until compaction completes; schedule periodically (e.g. between blocks
    /// or after L1 batch submission) and ensure free disk space at least equal to the live journal
    /// size.
    pub fn prune_block_journal(&self) -> Result<usize> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        if journal.is_read_only() {
            return Err(JournalError::ReadOnly.into());
        }
        if journal.is_tainted() {
            return Err(JournalError::Tainted.into());
        }
        // Load `durable_fallback_head()` BEFORE `durable_head()` so a concurrent async checkpoint
        // advancing both slots can never yield `fallback > durable`.
        let fallback = self.db.durable_fallback_head();
        let durable = self.db.durable_head().block;
        journal.verify_lineage(durable)?;
        if fallback.number < journal.base_block_number() {
            // Dual-slot fallback still points to a pre-journal root (e.g. journal attached to an
            // already-synced DB); wait for the next checkpoint before advancing the base.
            return Ok(0);
        }
        journal.prune_through(fallback)
    }

    /// Atomically compact the attached [`BlockJournal`] through the newest `Database::durable_head()`
    /// (aggressively reclaiming entries between the two `RootPage` slots).
    ///
    /// Warning: If the newest 4 KiB `RootPage` slot later suffers single-page corruption and
    /// `Database::open` falls back to the older slot, blocks between the two slots will no longer
    /// be present locally in the journal (attach will fail closed with `BaseAheadOfDurable`).
    pub fn prune_block_journal_to_durable_head(&self) -> Result<usize> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let durable = self.db.durable_head().block;
        journal.prune_through(durable)
    }

    /// Deep CRC32C integrity scrub of the attached [`BlockJournal`] directly from disk.
    pub fn scrub_block_journal(&self) -> Result<Option<JournalScrubReport>> {
        let Some(journal) = self.block_journal() else {
            return Ok(None);
        };
        journal.scrub().map(Some)
    }

    /// Append one immutable contract bytecode to the attached `ethrexdb.code` sidecar (verifies
    /// `keccak256(bytecode) == code_hash` and deduplicates in O(1)).
    ///
    /// The bytecode is not durable yet. With automatic checkpoints, call
    /// [`Self::flush_code_slab`] before committing a block that refers to it (see
    /// [`Self::attach_code_slab`]).
    pub fn put_code(&self, code_hash: H256, bytecode: &[u8]) -> Result<bool> {
        let guard = self.code_slab.load();
        let Some(slab) = guard.as_deref() else {
            return Err(DbError::Io(crate::io::IoError::Injected(
                "code slab is not attached; call attach_code_slab() first".into(),
            )));
        };
        slab.put(code_hash, bytecode)
    }

    /// Append a batch of immutable contract bytecodes to the attached `ethrexdb.code` sidecar.
    ///
    /// They are not durable yet. With automatic checkpoints, call [`Self::flush_code_slab`] before
    /// committing a block that refers to them (see [`Self::attach_code_slab`]).
    pub fn put_codes_batch(&self, items: &[(H256, &[u8])]) -> Result<usize> {
        let guard = self.code_slab.load();
        let Some(slab) = guard.as_deref() else {
            return Err(DbError::Io(crate::io::IoError::Injected(
                "code slab is not attached; call attach_code_slab() first".into(),
            )));
        };
        slab.put_batch(items)
    }

    /// Alias for [`Self::bulk_load_codes`].
    #[inline]
    pub fn bulk_load_code<I, B, E>(&self, iter: I) -> Result<CodeSlabStats>
    where
        I: IntoIterator<Item = std::result::Result<(H256, B), E>>,
        B: AsRef<[u8]>,
        DbError: From<E>,
    {
        self.bulk_load_codes(iter)
    }

    /// Stream an iterator of `(code_hash, bytecode)` pairs directly into the attached
    /// `ethrexdb.code` sidecar with buffered I/O, `sync_all`, and atomic `.cidx` persistence.
    pub fn bulk_load_codes<I, B, E>(&self, iter: I) -> Result<CodeSlabStats>
    where
        I: IntoIterator<Item = std::result::Result<(H256, B), E>>,
        B: AsRef<[u8]>,
        DbError: From<E>,
    {
        let guard = self.code_slab.load();
        let Some(slab) = guard.as_deref() else {
            return Err(DbError::Io(crate::io::IoError::Injected(
                "code slab is not attached; call attach_code_slab() first".into(),
            )));
        };
        slab.bulk_load(iter)
    }

    /// Read contract bytecode by `code_hash` from the attached `ethrexdb.code` sidecar (returns
    /// `Ok(Some(Bytes::new()))` for `EMPTY_KECCAK_HASH`, `Ok(None)` if not attached or missing).
    /// Zero `Arc` refcount atomic RMWs via `ArcSwapOption::load()`.
    #[inline]
    pub fn get_code(&self, code_hash: H256) -> Result<Option<Bytes>> {
        if code_hash == crate::key::EMPTY_KECCAK_HASH {
            return Ok(Some(Bytes::new()));
        }
        let guard = self.code_slab.load();
        let Some(slab) = guard.as_deref() else {
            return Ok(None);
        };
        slab.get(code_hash)
    }

    /// O(1) pure-RAM contract bytecode length lookup from the attached `ethrexdb.code` sidecar
    /// index (returns `Some(0)` for `EMPTY_KECCAK_HASH`, `None` if unattached or absent).
    #[inline]
    pub fn get_code_len(&self, code_hash: H256) -> Option<u32> {
        if code_hash == crate::key::EMPTY_KECCAK_HASH {
            return Some(0);
        }
        let guard = self.code_slab.load();
        guard.as_deref()?.get_len(code_hash)
    }

    /// Batched bytecode read from the attached `ethrexdb.code` sidecar (deduplicated + parallel
    /// sorted-offset NVMe reads on cold misses).
    pub fn get_codes_batch(&self, hashes: &[H256]) -> Vec<Result<Option<Bytes>>> {
        let guard = self.code_slab.load();
        let Some(slab) = guard.as_deref() else {
            return hashes
                .iter()
                .map(|&h| {
                    if h == crate::key::EMPTY_KECCAK_HASH {
                        Ok(Some(Bytes::new()))
                    } else {
                        Ok(None)
                    }
                })
                .collect();
        };
        slab.get_batch(hashes)
    }

    /// O(1) existence check against the attached `ethrexdb.code` sidecar.
    #[inline]
    pub fn contains_code(&self, code_hash: H256) -> bool {
        if code_hash == crate::key::EMPTY_KECCAK_HASH {
            return true;
        }
        self.code_slab
            .load()
            .as_deref()
            .is_some_and(|s| s.contains(code_hash))
    }

    /// Live telemetry snapshot for the attached `ethrexdb.code` sidecar, if any.
    #[inline]
    pub fn code_slab_stats(&self) -> Option<CodeSlabStats> {
        self.code_slab.load().as_deref().map(|s| s.stats())
    }

    /// Fsync `ethrexdb.code` and atomically persist its `.cidx` index file.
    pub fn flush_code_slab(&self) -> Result<()> {
        if let Some(slab) = self.code_slab.load().as_deref() {
            slab.sync_and_save_index()?;
        }
        Ok(())
    }

    /// Deep-scrub every reachable page in `ethrexdb.dat` directly from disk (bypassing RAM cache).
    #[inline]
    pub fn scrub_all_pages(&self) -> Result<ScrubReport> {
        self.db.scrub_all_pages()
    }

    /// Zero-downtime online MVCC hot backup at the latest durable checkpoint (blocking neither
    /// concurrent commits nor readers).
    #[inline]
    pub fn snapshot_to_file(&self, dst_path: impl AsRef<Path>) -> Result<SnapshotReport> {
        self.db.snapshot_to_file(dst_path)
    }

    /// Milestone 23: Inter-slot mempool & EIP-7928 BAL single-wave cancellable pre-warmer across
    /// `physical_root` leaves (`S3FifoPageCache` + `OwnerGen` + `HotRowCache`), `merkle_root`
    /// `D = 4` `Tag 4` + `D = 0..=2` `Tag 5` anchors (`V2DeepAnchorCache`), AND attached
    /// `CodeSlab` bytecodes (`ethrexdb.code`, parallel deduplicated `get_batch`)!
    pub fn warm_batch_cancellable(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
        code_hashes: &[[u8; 32]],
        cancel: &AtomicBool,
    ) -> Result<WarmBatchReport> {
        let mut report = self.db.warm_batch_cancellable(accounts, slots, cancel)?;
        if report.cancelled || cancel.load(Ordering::Relaxed) {
            report.cancelled = true;
            return Ok(report);
        }
        if !code_hashes.is_empty()
            && let Some(slab) = self.code_slab.load().as_deref()
        {
            let hashes: Vec<H256> = code_hashes.iter().copied().map(H256).collect();
            let batch = slab.get_batch(&hashes);
            report.codes_warmed = batch.iter().filter(|r| matches!(r, Ok(Some(_)))).count();
        }
        report.cancelled = cancel.load(Ordering::Relaxed);
        Ok(report)
    }

    /// Milestone 54: Inter-slot mempool warmer (`11.9s` idle window) that cooperatively warms
    /// `S3FifoPageCache`, `V2DeepAnchorCache`, AND `HotStorageBucketCache` (`StorageBucketAuth`)
    /// from the latest read-only snapshot using pre-hashed `(AccountHash, SlotHash)` keys.
    #[inline]
    pub fn prewarm_merkle_working_set(
        &self,
        accounts: &[AccountHash],
        slots: &[(AccountHash, SlotHash)],
        cancel: Option<&AtomicBool>,
    ) -> PrewarmStats {
        self.db.prewarm_merkle_working_set(accounts, slots, cancel)
    }

    /// Milestone 54: Raw-address convenience wrapper over [`Self::prewarm_merkle_working_set`]
    /// accepting `Address` and `(Address, U256)` slot keys (aborts immediately before hashing if
    /// `cancel` is already set).
    pub fn prewarm_merkle_working_set_addresses(
        &self,
        accounts: &[Address],
        slots: &[(Address, U256)],
        cancel: Option<&AtomicBool>,
    ) -> PrewarmStats {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return PrewarmStats {
                cancelled: true,
                ..PrewarmStats::default()
            };
        }
        let mut hashed_accts: Vec<AccountHash> = Vec::with_capacity(accounts.len());
        for (i, a) in accounts.iter().enumerate() {
            if (i & 63) == 0 && cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return PrewarmStats {
                    cancelled: true,
                    ..PrewarmStats::default()
                };
            }
            hashed_accts.push(hash_address(a));
        }
        let mut hashed_slots: Vec<(AccountHash, SlotHash)> = Vec::with_capacity(slots.len());
        for (i, (a, s)) in slots.iter().enumerate() {
            if (i & 63) == 0 && cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return PrewarmStats {
                    cancelled: true,
                    ..PrewarmStats::default()
                };
            }
            hashed_slots.push((hash_address(a), hash_slot(s.as_be_bytes())));
        }
        self.db
            .prewarm_merkle_working_set(&hashed_accts, &hashed_slots, cancel)
    }

    /// Milestone 23: Stream-migrate this Format v2/v3/v4/v5 DB into a fresh compressed Format v5
    /// file at `dst_path` in O(height) RAM with bit-identical canonical `state_root` verification.
    #[inline]
    pub fn migrate_to_v5(
        &self,
        dst_path: impl AsRef<Path>,
        bulk_config: BulkConfig,
    ) -> Result<MigrateReport> {
        self.db.migrate_to_v5(dst_path, bulk_config)
    }

    /// Format v6: Stream-migrate this Format v2/v3/v4/v5/v6 DB into a fresh co-located leaf-Merkle
    /// Format v6 file at `dst_path` in O(height) RAM with bit-identical `state_root` verification.
    #[inline]
    pub fn migrate_to_v6(
        &self,
        dst_path: impl AsRef<Path>,
        bulk_config: BulkConfig,
    ) -> Result<MigrateReport> {
        self.db.migrate_to_v6(dst_path, bulk_config)
    }

    /// Milestone 23: Incremental low-priority idle-slot CRC32C scrubber over `[start_page,
    /// start_page + count)` with zero `S3FifoPageCache` pollution.
    #[inline]
    pub fn scrub_page_range(
        &self,
        start_page: crate::page::PageId,
        count: u64,
    ) -> Result<ScrubRangeReport> {
        self.db.scrub_page_range(start_page, count)
    }

    /// Deep-scrub every bytecode record in the attached `ethrexdb.code` sidecar (CRC32C + keccak256).
    pub fn scrub_code_slab(&self) -> Result<Option<CodeScrubReport>> {
        let Some(slab) = self.code_slab() else {
            return Ok(None);
        };
        Ok(Some(slab.scrub_all()?))
    }

    #[inline]
    pub fn state_view(&self, at: At) -> Result<EthrexStateView> {
        Ok(EthrexStateView::with_code_slab(
            self.db.begin_read(at)?,
            Arc::clone(&self.code_slab),
        ))
    }

    #[inline]
    pub fn row_cache_stats(&self) -> crate::row_cache::RowCacheStats {
        self.db.row_cache_stats()
    }

    #[inline]
    pub fn hot_subtree_cache_stats(&self) -> crate::hot_subtree_cache::HotStorageBucketStats {
        self.db.hot_subtree_cache_stats()
    }

    pub fn hot_state_cache_stats(&self) -> crate::hot_subtree_cache::HotStateBucketStats {
        self.db.hot_state_cache_stats()
    }

    #[inline]
    pub fn build_storage_filter(
        &self,
        max_budget_bytes: usize,
        min_contract_slots: u64,
    ) -> Result<crate::storage_filter::StorageFilterStats> {
        self.db
            .build_storage_filter(max_budget_bytes, min_contract_slots)
    }

    #[inline]
    pub fn build_storage_filter_auto(
        &self,
        max_budget_bytes: usize,
        min_bits_per_key: f64,
    ) -> Result<crate::storage_filter::StorageFilterStats> {
        self.db
            .build_storage_filter_auto(max_budget_bytes, min_bits_per_key)
    }

    /// Milestone 18 #4: Build and attach a 256-way sharded Standard Ribbon Filter + Lock-Free Live
    /// Delta (`.sflt` v2, `~7.35 bpk` at `r = 7` or `~8.40 bpk` at `r = 8`, saving `~20–30%` RAM
    /// vs Bloom!).
    #[inline]
    pub fn build_storage_filter_ribbon(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
    ) -> Result<crate::storage_filter::StorageFilterStats> {
        self.db
            .build_storage_filter_ribbon(max_budget_bytes, fingerprint_bits)
    }

    /// Milestone 18 #4: Build and attach a Dynamic L3-Resident (`~40–64 MiB`)
    /// Empty-`SLOAD`-Weighted Top-K Ribbon Filter prioritized by live `EmptySloadTracker` density.
    #[inline]
    pub fn build_storage_filter_l3_hot(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
    ) -> Result<crate::storage_filter::StorageFilterStats> {
        self.db
            .build_storage_filter_l3_hot(max_budget_bytes, fingerprint_bits)
    }

    /// Build and attach a filter while checkpoints continue. Call on a background task.
    pub fn build_storage_filter_l3_hot_from_snapshot(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
        max_workers: usize,
        cancel: &AtomicBool,
    ) -> Result<crate::storage_filter::StorageFilterStats> {
        self.db.build_storage_filter_l3_hot_from_snapshot(
            max_budget_bytes, fingerprint_bits, max_workers, cancel,
        )
    }

    #[inline]
    pub fn empty_sload_hot_contracts(&self, limit: usize) -> Vec<(AccountHash, u64)> {
        self.db.empty_sload_hot_contracts(limit)
    }

    #[inline]
    pub fn empty_sload_total_misses(&self) -> u64 {
        self.db.empty_sload_total_misses()
    }

    #[inline]
    pub fn reset_empty_sload_tracker(&self) {
        self.db.reset_empty_sload_tracker();
    }

    #[inline]
    pub fn save_storage_filter(&self, path: &std::path::Path) -> Result<bool> {
        self.db.save_storage_filter(path)
    }

    #[inline]
    pub fn load_storage_filter(
        &self,
        path: &std::path::Path,
    ) -> Result<Option<crate::storage_filter::StorageFilterStats>> {
        self.db.load_storage_filter(path)
    }

    #[inline]
    pub fn clear_storage_filter(&self) {
        self.db.clear_storage_filter();
    }

    #[inline]
    pub fn storage_filter_stats(&self) -> Option<crate::storage_filter::StorageFilterStats> {
        self.db.storage_filter_stats()
    }

    /// Milestone 57: Build and attach a compact 1-hop `.lidx` [`crate::LeafDirectory`] from `L1`
    /// branches only (zero `L0` leaf reads!).
    #[inline]
    pub fn build_leaf_directory(&self) -> Result<crate::leaf_dir::LeafDirStats> {
        self.db.build_leaf_directory()
    }

    #[inline]
    pub fn save_leaf_directory(&self, path: &std::path::Path) -> Result<bool> {
        self.db.save_leaf_directory(path)
    }

    #[inline]
    pub fn load_leaf_directory(
        &self,
        path: &std::path::Path,
    ) -> Result<Option<crate::leaf_dir::LeafDirStats>> {
        self.db.load_leaf_directory(path)
    }

    #[inline]
    pub fn clear_leaf_directory(&self) {
        self.db.clear_leaf_directory();
    }

    #[inline]
    pub fn leaf_directory_stats(&self) -> Option<crate::leaf_dir::LeafDirStats> {
        self.db.leaf_directory_stats()
    }

    /// Flush the attached [`CodeSlab`], then checkpoint through `block_hash` as
    /// [`Database::checkpoint_through`] does, so that durable state never refers to bytecode that
    /// was not synced. If the flush fails, nothing is checkpointed.
    ///
    /// Automatic checkpoints skip the flush: with them enabled, call [`Self::flush_code_slab`]
    /// before committing a block that refers to new bytecode. The flush waits for a running
    /// [`Self::bulk_load_codes`], whose source must not call this.
    #[inline]
    pub fn checkpoint_through(&self, block_hash: H256) -> Result<Durable> {
        let _guard = if self.block_journal.load().is_some() {
            // When an L2 BlockJournal is attached, fail closed if the journal is tainted and
            // serialize sealing with `commit_l2_*` under `l2_op_lock` so an in-flight commit can
            // never be checkpointed into `ethrexdb.dat` before its payload is synced in the
            // journal. Release `l2_op_lock` before CoW checkpoint I/O if `seal_if_present` sealed
            // the target so subsequent L2 commits are not stalled during the flush.
            let guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = self.block_journal.load().as_deref()
                && !j.is_read_only()
                && j.is_tainted()
            {
                return Err(JournalError::Tainted.into());
            }
            if self.db.seal_if_present(block_hash)? {
                drop(guard);
                None
            } else {
                Some(guard)
            }
        } else {
            None
        };
        self.flush_code_slab()?;
        self.db.checkpoint_through(block_hash)
    }

    /// See [`Database::overlay_bytes_used`].
    #[inline]
    pub fn overlay_bytes_used(&self) -> usize {
        self.db.overlay_bytes_used()
    }

    /// See [`Database::overlay_budget_bytes`].
    #[inline]
    pub fn overlay_budget_bytes(&self) -> usize {
        self.db.overlay_budget_bytes()
    }

    /// See [`Database::unsealed_overlay_count`].
    #[inline]
    pub fn unsealed_overlay_count(&self) -> usize {
        self.db.unsealed_overlay_count()
    }

    #[inline]
    pub fn rollback(&self, depth: usize) -> Result<BlockId> {
        if let Some(j) = self.block_journal.load().as_deref()
            && !j.is_read_only()
        {
            return Err(JournalError::RollbackBypassesJournal.into());
        }
        self.db.rollback(depth)
    }

    #[inline]
    pub fn rollback_to_block(&self, expected_parent: BlockId) -> Result<BlockId> {
        if let Some(j) = self.block_journal.load().as_deref()
            && !j.is_read_only()
        {
            return Err(JournalError::RollbackBypassesJournal.into());
        }
        self.db.rollback_to_block(expected_parent)
    }

    #[inline]
    pub fn rollback_if_head(&self, expected_head: BlockId) -> Result<bool> {
        if let Some(j) = self.block_journal.load().as_deref()
            && !j.is_read_only()
        {
            return Err(JournalError::RollbackBypassesJournal.into());
        }
        self.db.rollback_if_head(expected_head)
    }

    #[inline]
    pub fn has_state_root(&self, state_root: H256) -> bool {
        self.db.has_state_root(state_root)
    }

    #[inline]
    pub fn can_extend_state_root(&self, state_root: H256) -> bool {
        self.db.can_extend_state_root(state_root)
    }

    #[inline]
    pub fn wait_idle(&self) -> Result<()> {
        self.db.wait_idle()
    }

    /// Flush the attached [`CodeSlab`] and shut the database down as [`Database::shutdown`] does.
    /// The database is shut down even if the flush fails, and its error is returned before the
    /// one of the flush.
    #[inline]
    pub fn shutdown(&self) -> Result<()> {
        // Hold `l2_op_lock` across CodeSlab flush, `db.shutdown()`, and final journal prune/sync
        // (strict lock order `l2_op_lock -> pub_lock -> coord_lock`) so no in-flight `commit_l2_*`
        // or `attach_block_journal` can race shutdown. Fail closed before persisting DB state if
        // an attached writable journal is tainted.
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let journal = self.block_journal.load_full();
        if let Some(ref j) = journal
            && !j.is_read_only()
            && j.is_tainted()
        {
            return Err(JournalError::Tainted.into());
        }
        let code_res = self.flush_code_slab();
        let db_res = self.db.shutdown();
        db_res.and(code_res)?;
        if let Some(journal) = journal
            && !journal.is_read_only()
        {
            let fallback = self.db.durable_fallback_head();
            let durable = self.db.durable_head().block;
            journal.verify_lineage(durable)?;
            let pruned = if fallback.number >= journal.base_block_number() {
                journal.prune_through(fallback)?
            } else {
                0
            };
            // Ensure any `append_block_nosync` entries are synced even when no rewrite ran.
            if pruned == 0 {
                journal.sync()?;
            }
        }
        Ok(())
    }

    /// Return the on-disk format major version (`1..=5`).
    #[inline]
    pub fn format_major(&self) -> u16 {
        self.db.format_major()
    }

    /// Return `true` if the backing database uses Format v2–v5 Unified Inline-Merkle pages.
    #[inline]
    pub fn is_format_v2(&self) -> bool {
        self.db.is_format_v2()
    }

    /// Return `true` if the backing database uses Format v4 (`FORMAT_MAJOR_V4 = 4`).
    #[inline]
    pub fn is_format_v4(&self) -> bool {
        self.db.is_format_v4()
    }

    /// Return `true` if the backing database uses Format v5 (`FORMAT_MAJOR_V5 = 5`, `DataV5`).
    #[inline]
    pub fn is_format_v5(&self) -> bool {
        self.db.is_format_v5()
    }

    /// Return `true` if the backing database uses Format v6 (`FORMAT_MAJOR_V6 = 6`, co-located
    /// leaf-Merkle `physical_root` + compact upper `merkle_root`).
    #[inline]
    pub fn is_format_v6(&self) -> bool {
        self.db.is_format_v6()
    }

    /// Configure automatic idle background sibling compaction on the backing database.
    #[inline]
    pub fn set_auto_compact_policy(&self, min_fill_pct: Option<u8>, max_merges: usize) {
        self.db.set_auto_compact_policy(min_fill_pct, max_merges);
    }

    /// Streaming constant-RAM Format v2 inline-Merkle integrity verification.
    #[inline]
    pub fn verify_inline_merkle_v2(&self) -> Result<H256> {
        self.db.verify_inline_merkle_v2()
    }

    /// Open an existing v1–v5 `ethrexdb` file using buffered Linux `io_uring` sized with explicit
    /// `(queue_depth, workers)` (e.g. `queue_depth = 256` for single-wave coalesced `QD=256`
    /// batches, falling back cleanly to `PosixFileStore` on non-Linux platforms).
    pub fn open_buffered_path_with_qd(
        path: &Path,
        config: Config,
        queue_depth: usize,
        workers: usize,
    ) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::open_buffered(
            path,
            queue_depth,
            workers,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = {
            let _ = (queue_depth, workers);
            Arc::new(PosixFileStore::open(path)?)
        };
        Ok(Self::new(Arc::new(Database::open(store, config)?)))
    }

    /// Open an existing v1–v5 `ethrexdb` file using strict `O_DIRECT` Linux `io_uring` sized with
    /// explicit `(queue_depth, workers)` (e.g. `queue_depth = 256` for single-wave `QD=256` reads
    /// with `COOP_TASKRUN` + registered `ReadFixed` slab).
    pub fn open_direct_path_with_qd(
        path: &Path,
        config: Config,
        queue_depth: usize,
        workers: usize,
    ) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> =
            Arc::new(IoUringDirectStore::open(path, queue_depth, workers)?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = {
            let _ = (queue_depth, workers);
            Arc::new(PosixFileStore::open(path)?)
        };
        Ok(Self::new(Arc::new(Database::open(store, config)?)))
    }

    /// Open an existing v1 or v2 `ethrexdb` file using buffered Linux `io_uring` sized with
    /// `ethrex`-optimal `(queue_depth = 64, workers = 4)` (saving ~120–248 MiB RSS on 60-thread
    /// nodes, falling back cleanly to `PosixFileStore` on non-Linux platforms).
    pub fn open_buffered_path(path: &Path, config: Config) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::open_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::open(path)?);
        Ok(Self::new(Arc::new(Database::open(store, config)?)))
    }

    /// Create a brand-new Format v2 Unified Inline-Merkle database at `path` using buffered Linux
    /// `io_uring` (`queue_depth = 64, workers = 4`, or `PosixFileStore` on non-Linux).
    pub fn create_v2_buffered_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v2(
            store, config, genesis,
        )?)))
    }

    /// Create a brand-new Format v3 (`FORMAT_MAJOR_V3 = 3`, Paprika `FanOutPage` root + compact
    /// `BranchV3` + unified inline-Merkle) database at `path` using buffered Linux `io_uring` (`64 / 4`).
    pub fn create_v3_buffered_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v3(
            store, config, genesis,
        )?)))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v3 database
    /// at `path` in constant `O(1/4096)` RAM using buffered Linux `io_uring` (`64 / 4`).
    pub fn bulk_load_v3_streaming_path<I, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        let (db, stats, root) = Database::bulk_load_v3_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
        )?;
        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Create a brand-new Format v4 (`FORMAT_MAJOR_V4 = 4`, dual-tree pure flat `physical_root` +
    /// pure compact Merkle `merkle_root` + single-wave coalesced anchor fetch) database at `path`
    /// using buffered Linux `io_uring` (`64 / 4`).
    pub fn create_v4_buffered_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v4(
            store, config, genesis,
        )?)))
    }

    /// Create a brand-new Format v4 (`FORMAT_MAJOR_V4 = 4`) database at `path` using strict
    /// `O_DIRECT` Linux `io_uring` (`64 / 4`).
    pub fn create_v4_direct_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v4(
            store, config, genesis,
        )?)))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v4 dual-tree
    /// database at `path` in constant `O(1/4096)` RAM using buffered Linux `io_uring` (`64 / 4`).
    pub fn bulk_load_v4_streaming_path<I, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        let (db, stats, root) = Database::bulk_load_v4_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
        )?;
        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Create a brand-new Format v5 (`FORMAT_MAJOR_V5 = 5`, dual-tree pure flat `physical_root` +
    /// pure compact Merkle `merkle_root` + `PageKind::DataV5` per-page key prefix & row
    /// compression) database at `path` using buffered Linux `io_uring` (`64 / 4`).
    pub fn create_v5_buffered_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v5(
            store, config, genesis,
        )?)))
    }

    /// Create a brand-new Format v5 (`FORMAT_MAJOR_V5 = 5`) database at `path` using strict
    /// `O_DIRECT` Linux `io_uring` (`64 / 4`).
    pub fn create_v5_direct_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v5(
            store, config, genesis,
        )?)))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v5 dual-tree
    /// `DataV5`-compressed database at `path` in constant `O(1/4096)` RAM using buffered Linux
    /// `io_uring` (`64 / 4`).
    pub fn bulk_load_v5_streaming_path<I, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        let (db, stats, root) = Database::bulk_load_v5_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
        )?;
        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Create a brand-new Format v6 (`FORMAT_MAJOR_V6 = 6`, co-located leaf-Merkle `physical_root`
    /// + compact upper `merkle_root` + `DataV5`) database at `path` using buffered Linux `io_uring`.
    pub fn create_v6_buffered_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v6(
            store, config, genesis,
        )?)))
    }

    /// Create a brand-new Format v6 (`FORMAT_MAJOR_V6 = 6`) database at `path` using strict
    /// `O_DIRECT` Linux `io_uring` (`64 / 4`).
    pub fn create_v6_direct_path(path: &Path, config: Config, genesis: BlockId) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        Ok(Self::new(Arc::new(Database::create_v6(
            store, config, genesis,
        )?)))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v6 co-located
    /// leaf-Merkle database at `path` in strictly bounded RAM (streaming large contracts' storage
    /// slots without buffering them in memory) using buffered Linux `io_uring`.
    ///
    /// Writes into a uniquely named sibling staging file (`.<name>.staging.<pid>.<uuid>`) guarded
    /// by an RAII cleanup guard armed only after exclusive file creation succeeds. Keeps the
    /// exclusive file lock held continuously through atomic non-clobbering publication
    /// (`renameat2(RENAME_NOREPLACE)` on Linux, `hard_link` + unlink fallback, never falling back
    /// to a clobbering `rename`) and propagates parent-directory `fsync` errors.
    ///
    /// **Crash/failure recovery:**
    /// - Any error before publication releases the file lock and removes the staging file.
    /// - If parent-directory `fsync` fails *after* `path` was atomically linked/renamed, `path`
    ///   remains intact (its data and `RootPage` slot 0 were already synced) and the directory
    ///   sync error is returned to the caller.
    /// - If the process terminates via `SIGKILL` mid-import, operators/callers may sweep orphaned
    ///   `.<name>.staging.<pid>.<uuid>` files from the target directory before retrying.
    #[allow(clippy::too_many_arguments)]
    pub fn bulk_load_v6_streaming_bounded_path<I, F, S, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        expected_state_root: Option<H256>,
        bulk_config: BulkConfig,
        sorted_accounts: I,
        open_slots: F,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<(AccountHash, AccountState), E>>,
        F: FnMut(AccountHash) -> std::result::Result<S, E>,
        S: Iterator<Item = std::result::Result<(SlotHash, U256), E>>,
        BulkError: From<E>,
    {
        Self::bulk_load_v6_staged_path_with(path, |store| {
            Database::bulk_load_v6_streaming_bounded(
                store,
                config,
                block_number,
                block_hash,
                expected_state_root,
                bulk_config,
                sorted_accounts,
                open_slots,
            )
        })
    }

    /// Sharded parallel bounded-memory streaming Format v6 bulk loader writing into a new database
    /// at `path` with the exact same atomic sibling-staging, exclusive-`flock`, fail-closed
    /// `StateRootMismatch`, and non-clobbering publication guarantees as
    /// [`Self::bulk_load_v6_streaming_bounded_path`].
    #[allow(clippy::too_many_arguments)]
    pub fn bulk_load_v6_sharded_parallel_path<F, I, O, S, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        expected_state_root: Option<H256>,
        bulk_config: BulkConfig,
        shard_ranges: &[(u8, u8)],
        open_shard: F,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        F: Fn(usize, u8, u8) -> std::result::Result<(I, O), E> + Sync,
        I: IntoIterator<Item = std::result::Result<(AccountHash, AccountState), E>>,
        O: FnMut(AccountHash) -> std::result::Result<S, E>,
        S: Iterator<Item = std::result::Result<(SlotHash, U256), E>>,
        BulkError: From<E>,
    {
        Self::bulk_load_v6_staged_path_with(path, |store| {
            Database::bulk_load_v6_sharded_parallel(
                store,
                config,
                block_number,
                block_hash,
                expected_state_root,
                bulk_config,
                shard_ranges,
                open_shard,
            )
        })
    }

    fn bulk_load_v6_staged_path_with<B>(
        path: &Path,
        build: B,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        B: FnOnce(Arc<dyn PageStore>) -> Result<(Database, BulkLoadStats, H256)>,
    {
        struct StagingFileGuard {
            path: Option<PathBuf>,
        }
        impl StagingFileGuard {
            fn unarmed() -> Self {
                Self { path: None }
            }
            fn arm(&mut self, path: PathBuf) {
                self.path = Some(path);
            }
            fn disarm(&mut self) {
                self.path = None;
            }
            fn remove_now(&mut self) -> std::io::Result<()> {
                if let Some(p) = self.path.take() {
                    match std::fs::remove_file(&p) {
                        Ok(()) => Ok(()),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(())
                }
            }
        }
        impl Drop for StagingFileGuard {
            fn drop(&mut self) {
                if let Some(ref p) = self.path {
                    let _ = std::fs::remove_file(p);
                }
            }
        }

        if path.try_exists().map_err(IoError::from)? {
            return Err(DbError::Io(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("database file already exists: {}", path.display()),
            ))));
        }

        let parent_dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ethrexdb.dat");
        let staging_path = parent_dir.join(format!(
            ".{file_name}.staging.{}.{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));

        // Declared BEFORE `store`/`db` so if unwinding/early-return drops locals in reverse
        // order, the file handle & exclusive flock are released before the staging file is unlinked.
        let mut staging_guard = StagingFileGuard::unarmed();

        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_staged_buffered(
            &staging_path,
            path.to_path_buf(),
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new_staged(
            &staging_path,
            path.to_path_buf(),
        )?);
        // Arm cleanup guard ONLY after exclusive creation succeeded.
        staging_guard.arm(staging_path.clone());

        let (db, stats, root) = match build(store) {
            Ok(ok) => ok,
            Err(err) => {
                if let Err(cleanup_err) = staging_guard.remove_now() {
                    eprintln!(
                        "[ethrexdb] warning: failed to remove staging file {} after import error: {cleanup_err}",
                        staging_path.display()
                    );
                }
                return Err(err);
            }
        };

        // Publish `staging_path -> path` atomically WITHOUT releasing the exclusive flock on `db`
        // and WITHOUT ever clobbering an existing file at `path`.
        let publish_via_hard_link = |staging: &Path, dst: &Path| -> Result<()> {
            std::fs::hard_link(staging, dst).map_err(IoError::from)?;
            // Persist destination directory entry before unlinking the staging name.
            crate::io::posix::sync_parent_dir(dst)?;
            std::fs::remove_file(staging).map_err(IoError::from)?;
            crate::io::posix::sync_parent_dir(dst)?;
            Ok(())
        };

        #[cfg(target_os = "linux")]
        {
            match rustix::fs::renameat_with(
                rustix::fs::CWD,
                &staging_path,
                rustix::fs::CWD,
                path,
                rustix::fs::RenameFlags::NOREPLACE,
            ) {
                Ok(()) => {
                    staging_guard.disarm();
                    crate::io::posix::sync_parent_dir(path)?;
                }
                Err(errno)
                    if errno == rustix::io::Errno::INVAL
                        || errno == rustix::io::Errno::NOSYS
                        || errno == rustix::io::Errno::OPNOTSUPP =>
                {
                    publish_via_hard_link(&staging_path, path)?;
                    staging_guard.disarm();
                }
                Err(errno) => {
                    let io_err = std::io::Error::from_raw_os_error(errno.raw_os_error());
                    drop(db);
                    let _ = staging_guard.remove_now();
                    return Err(DbError::Io(IoError::Os(io_err)));
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            if let Err(err) = publish_via_hard_link(&staging_path, path) {
                drop(db);
                let _ = staging_guard.remove_now();
                return Err(err);
            }
            staging_guard.disarm();
        }

        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v6 co-located
    /// leaf-Merkle database at `path` in constant `O(1/4096)` RAM using buffered Linux `io_uring`.
    pub fn bulk_load_v6_streaming_path<I, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        let (db, stats, root) = Database::bulk_load_v6_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
        )?;
        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Stream a sorted mainnet/testnet flat-state iterator directly into a new Format v2 database
    /// at `path` in constant `O(1/4096)` RAM using buffered Linux `io_uring` (`64 / 4`).
    pub fn bulk_load_v2_streaming_path<I, E>(
        path: &Path,
        config: Config,
        block_number: u64,
        block_hash: H256,
        bulk_config: BulkConfig,
        sorted_accounts: I,
    ) -> Result<(Self, BulkLoadStats, H256)>
    where
        I: IntoIterator<Item = std::result::Result<BulkFlatAccount, E>>,
        BulkError: From<E>,
    {
        #[cfg(target_os = "linux")]
        let store: Arc<dyn PageStore> = Arc::new(IoUringDirectStore::create_new_buffered(
            path,
            RECOMMENDED_ETHREX_QUEUE_DEPTH,
            RECOMMENDED_ETHREX_WORKERS,
        )?);
        #[cfg(not(target_os = "linux"))]
        let store: Arc<dyn PageStore> = Arc::new(PosixFileStore::create_new(path)?);
        let (db, stats, root) = Database::bulk_load_v2_streaming(
            store,
            config,
            block_number,
            block_hash,
            bulk_config,
            sorted_accounts,
        )?;
        Ok((Self::new(Arc::new(db)), stats, root))
    }

    /// Begin a streaming Format v2 block commit session overlapping background page prefetching &
    /// speculative per-contract `storage_root` merkleization with `ethrex` EVM execution (`exec`).
    #[inline]
    pub fn begin_v2_block_session(
        &self,
        parent: BlockId,
        block_number: u64,
        block_hash: H256,
    ) -> Result<V2BlockCommitSession<'_>> {
        self.db
            .begin_v2_block_session(parent, block_number, block_hash)
    }

    /// Format v2 Unified Inline-Merkle block commit: accepts raw ordered `EthrexAccountUpdate`s
    /// with **zero** RLP MPT nodes, incrementally recomputes every contract's canonical Yellow
    /// Paper `storage_root` and the exact block `state_root` directly from co-located 4 KiB pages,
    /// and publishes the block atomically into the reorg ring.
    pub fn apply_account_updates_v2(
        &self,
        parent: BlockId,
        block_number: u64,
        block_hash: H256,
        updates: &[EthrexAccountUpdate],
    ) -> Result<V2CommitReceipt> {
        let flat = build_flat_block_update_from_account_updates(
            parent,
            block_number,
            block_hash,
            updates,
        );
        self.db.commit_flat_v2(flat)
    }

    /// L2 sequencer commit: pre-validates journal writability, size, and strict chain continuity
    /// *before* mutating `Database`, applies `update` via Format v2–v6 Inline-Merkle (computing
    /// canonical `state_root` and making the block `Visible` in the async `ReorgRing`), and
    /// durably appends `raw_block_payload` to the attached [`BlockJournal`] with `fdatasync`.
    ///
    /// Note: The block becomes visible to `At::Head` readers briefly before `fdatasync` finishes;
    /// L2 RPC / preconfirmation responders MUST wait for `commit_l2_*` to return `Ok(receipt)`
    /// before acknowledging soft confirmations. The checkpoint fence is per `EthrexStateStore`
    /// facade (and its clones): do not bypass it by calling `store.database().checkpoint_through()`
    /// directly, creating a second `EthrexStateStore::new(db)` on the same `Arc<Database>`, or
    /// mixing un-journaled L1 commits while a journal is attached.
    ///
    /// Fail-closed: if a synchronous auto-checkpoint or journaling fails after the overlay is
    /// published, rolls back the in-RAM overlay (or taints and returns
    /// [`JournalError::CommitDiverged`] if the overlay could no longer be rolled back).
    pub fn commit_l2_block(
        &self,
        update: FlatBlockUpdate,
        raw_block_payload: &[u8],
    ) -> Result<V2CommitReceipt> {
        self.commit_l2_block_inner(update, raw_block_payload, None)
    }

    /// Zero-copy [`Bytes`] variant of [`Self::commit_l2_block`]: avoids copying the payload into
    /// the journal's in-memory cache under `l2_op_lock`.
    pub fn commit_l2_block_bytes(
        &self,
        update: FlatBlockUpdate,
        raw_block_payload: bytes::Bytes,
    ) -> Result<V2CommitReceipt> {
        let slice_ref = raw_block_payload.clone();
        self.commit_l2_block_inner(update, &slice_ref, Some(raw_block_payload))
    }

    fn commit_l2_block_inner(
        &self,
        update: FlatBlockUpdate,
        raw_block_payload: &[u8],
        owned_payload: Option<bytes::Bytes>,
    ) -> Result<V2CommitReceipt> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let parent = update.parent;
        let parent_hash = parent.hash;
        let block_number = update.block_number;
        let block_hash = update.block_hash;
        // Pre-validate journal writability, taint, payload size, strict chain continuity, AND
        // exact parent `state_root` lineage BEFORE mutating `Database` so a diverged replay or
        // desynced call never leaks an uncommitted block to readers!
        journal.validate_next_block(block_number, parent_hash, raw_block_payload.len())?;
        journal.verify_lineage(parent)?;

        let receipt = match self.db.commit_flat_v2(update) {
            Ok(r) => r,
            Err(err @ DbError::ParentMismatch { .. }) => return Err(err),
            Err(err) => {
                let head = self.db.head_block();
                if head.number == block_number && head.hash == block_hash {
                    return match self.db.rollback_if_head(head) {
                        Ok(true) => Err(err),
                        Ok(false) | Err(_) => {
                            journal.mark_tainted();
                            Err(JournalError::CommitDiverged {
                                block_number,
                                reason: err.to_string(),
                            }
                            .into())
                        }
                    };
                }
                return Err(err);
            }
        };
        let append_res = match owned_payload {
            Some(b) => journal.append_block_bytes(receipt.visible.block, parent_hash, b),
            None => journal.append_block(receipt.visible.block, parent_hash, raw_block_payload),
        };
        if let Err(err) = append_res {
            return match self.db.rollback_if_head(receipt.visible.block) {
                Ok(true) => Err(err),
                Ok(false) | Err(_) => {
                    journal.mark_tainted();
                    Err(JournalError::CommitDiverged {
                        block_number: receipt.visible.block.number,
                        reason: err.to_string(),
                    }
                    .into())
                }
            };
        }
        Ok(receipt)
    }

    /// L2 sequencer streaming-session commit: pre-validates journal continuity and parent
    /// `state_root` lineage *before* finishing an active [`V2BlockCommitSession`] (getting full
    /// exec/Merkle overlap) and durably appends `raw_block_payload` to the attached
    /// [`BlockJournal`] with `fdatasync`, rolling back fail-closed if a sync checkpoint or
    /// journaling fails.
    pub fn finish_l2_block_session(
        &self,
        session: V2BlockCommitSession<'_>,
        update: FlatBlockUpdate,
        raw_block_payload: &[u8],
    ) -> Result<V2CommitReceipt> {
        self.finish_l2_block_session_inner(session, update, raw_block_payload, None)
    }

    /// Zero-copy [`Bytes`] variant of [`Self::finish_l2_block_session`].
    pub fn finish_l2_block_session_bytes(
        &self,
        session: V2BlockCommitSession<'_>,
        update: FlatBlockUpdate,
        raw_block_payload: bytes::Bytes,
    ) -> Result<V2CommitReceipt> {
        let slice_ref = raw_block_payload.clone();
        self.finish_l2_block_session_inner(session, update, &slice_ref, Some(raw_block_payload))
    }

    fn finish_l2_block_session_inner(
        &self,
        session: V2BlockCommitSession<'_>,
        update: FlatBlockUpdate,
        raw_block_payload: &[u8],
        owned_payload: Option<bytes::Bytes>,
    ) -> Result<V2CommitReceipt> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let parent = update.parent;
        let parent_hash = parent.hash;
        let block_number = update.block_number;
        let block_hash = update.block_hash;
        journal.validate_next_block(block_number, parent_hash, raw_block_payload.len())?;
        journal.verify_lineage(parent)?;

        let receipt = match session.finish(update) {
            Ok(r) => r,
            Err(err @ DbError::ParentMismatch { .. }) => return Err(err),
            Err(err) => {
                let head = self.db.head_block();
                if head.number == block_number && head.hash == block_hash {
                    return match self.db.rollback_if_head(head) {
                        Ok(true) => Err(err),
                        Ok(false) | Err(_) => {
                            journal.mark_tainted();
                            Err(JournalError::CommitDiverged {
                                block_number,
                                reason: err.to_string(),
                            }
                            .into())
                        }
                    };
                }
                return Err(err);
            }
        };
        let append_res = match owned_payload {
            Some(b) => journal.append_block_bytes(receipt.visible.block, parent_hash, b),
            None => journal.append_block(receipt.visible.block, parent_hash, raw_block_payload),
        };
        if let Err(err) = append_res {
            return match self.db.rollback_if_head(receipt.visible.block) {
                Ok(true) => Err(err),
                Ok(false) | Err(_) => {
                    journal.mark_tainted();
                    Err(JournalError::CommitDiverged {
                        block_number: receipt.visible.block.number,
                        reason: err.to_string(),
                    }
                    .into())
                }
            };
        }
        Ok(receipt)
    }

    /// L2 convenience wrapper matching [`EthrexStateStore::apply_account_updates_v2`] that also
    /// durably persists `raw_block_payload` in the attached [`BlockJournal`] before returning.
    pub fn commit_l2_account_updates(
        &self,
        parent: BlockId,
        block_number: u64,
        block_hash: H256,
        updates: &[EthrexAccountUpdate],
        raw_block_payload: &[u8],
    ) -> Result<V2CommitReceipt> {
        let flat = build_flat_block_update_from_account_updates(
            parent,
            block_number,
            block_hash,
            updates,
        );
        self.commit_l2_block(flat, raw_block_payload)
    }

    /// Roll back `depth` uncheckpointed overlays in the database AND persist a synced rollback
    /// marker to the attached [`BlockJournal`] so rolled-back blocks never resurrect on crash.
    ///
    /// Pre-validates the rollback target against the journal *before* mutating `Database` so a
    /// rejected rollback never leaves `Database` and `BlockJournal` diverged. Refuses to run
    /// while unreplayed journal blocks exist ahead of `db.head_block()`
    /// ([`JournalError::ReplayIncomplete`]); use [`Self::rollback_l2_to_block`] to explicitly
    /// discard unreplayed blocks to a named target.
    pub fn rollback_l2(&self, depth: usize) -> Result<BlockId> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let snap = self.db.begin_read_inner(At::Head, false)?;
        let head = snap.block();
        let (_, durable, _, _, _, chain, floor) = snap.ring_snapshot_info();
        drop(snap);

        let journal_head = journal.head_number();
        if journal_head > head.number {
            return Err(JournalError::ReplayIncomplete {
                db_head: head.number,
                journal_head,
            }
            .into());
        }

        if depth == 0 {
            let _ = journal.validate_rollback_target(head)?;
            return self.db.rollback(0);
        }
        let available = chain.len().saturating_sub(floor);
        if depth > available {
            // Ensure journal writability/taint and DB writability/shutdown are checked even when
            // rejecting with `BeyondRollbackFloor`.
            if journal.is_read_only() {
                return Err(JournalError::ReadOnly.into());
            }
            if journal.is_tainted() {
                return Err(JournalError::Tainted.into());
            }
            let _ = self.db.rollback(0)?;
            return Err(DbError::Ring(crate::ring::RingError::BeyondRollbackFloor {
                depth,
                available,
            }));
        }

        let target_head = if depth == chain.len() {
            durable
        } else {
            chain[chain.len() - depth - 1].1
        };
        let _ = journal.validate_rollback_target(target_head)?;
        // Verify DB is writable and not closing BEFORE persisting the rollback marker.
        let _ = self.db.rollback(0)?;
        // Journal-first rollback: durably persist & sync the rollback marker BEFORE rolling back
        // `Database` RAM overlays so a partial-write or sync failure in the journal never leaves
        // DB rolled back while the old blocks remain alive in the journal (preventing silent
        // resurrection on restart).
        journal.record_rollback(target_head)?;
        match self.db.rollback(depth) {
            Ok(new_head) => Ok(new_head),
            Err(err) => {
                journal.mark_tainted();
                Err(JournalError::CommitDiverged {
                    block_number: target_head.number,
                    reason: err.to_string(),
                }
                .into())
            }
        }
    }

    /// Roll back uncheckpointed overlays to `expected_parent` AND persist a synced rollback marker
    /// to the attached [`BlockJournal`].
    ///
    /// Pre-validates `expected_parent` against both the journal and `Database`, persists and syncs
    /// `journal.record_rollback(expected_parent)` (idempotent no-op if already at tip) BEFORE
    /// mutating `Database`, and then rolls back `Database` RAM overlays so unreplayed or
    /// post-sync-fault journal entries beyond `db.head_block()` are durably truncated and can
    /// never resurrect.
    pub fn rollback_l2_to_block(&self, expected_parent: BlockId) -> Result<BlockId> {
        let _l2_guard = self.l2_op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(journal) = self.block_journal.load_full() else {
            return Err(JournalError::NotAttached.into());
        };
        let _ = journal.validate_rollback_target(expected_parent)?;
        // Pre-validate DB writability, shutdown state, and rollback-window eligibility BEFORE
        // writing a rollback marker to the journal.
        let _ = self.db.rollback(0)?;
        let snap = self.db.begin_read_inner(At::Head, false)?;
        let current_head = snap.block();
        let (_, durable, _, _, _, chain, floor) = snap.ring_snapshot_info();
        drop(snap);

        if current_head != expected_parent {
            let target_tip = chain
                .iter()
                .rposition(|(_, b)| *b == expected_parent)
                .map(|pos| pos + 1)
                .or_else(|| (durable == expected_parent).then_some(0));
            let Some(target_tip) = target_tip else {
                return Err(DbError::ParentMismatch {
                    expected: Box::new(current_head),
                    got: Box::new(expected_parent),
                });
            };
            let depth = chain.len().saturating_sub(target_tip);
            if target_tip < floor {
                return Err(DbError::Ring(crate::ring::RingError::BeyondRollbackFloor {
                    depth,
                    available: chain.len().saturating_sub(floor),
                }));
            }
        }

        journal.record_rollback(expected_parent)?;
        match self.db.rollback_to_block(expected_parent) {
            Ok(new_head) => Ok(new_head),
            Err(err) => {
                journal.mark_tainted();
                Err(JournalError::CommitDiverged {
                    block_number: expected_parent.number,
                    reason: err.to_string(),
                }
                .into())
            }
        }
    }

    /// Translate an ordered slice of `EthrexAccountUpdate`s (plus optional merkleizer MPT nodes /
    /// terminated flat leaves) into a normalized `StateDiff` and publish it atomically into the
    /// reorg ring.
    ///
    /// Faithfully mirrors `ethrex`'s producer-order semantics for repeated addresses:
    /// - `removed == true` deletes the account, inserts a wipe barrier, discards earlier staged
    ///   storage mutations for that address, and unconditionally advances to the next update record
    ///   (a *subsequent* record for the same address can still recreate it).
    /// - `removed_storage == true` inserts a wipe barrier, resets the working account's
    ///   `storage_root` to `EMPTY_TRIE_HASH`, and discards earlier staged storage mutations before
    ///   applying `added_storage`.
    /// - Storage-only updates (`info: None`) inherit the parent account (or `AccountState::default()`
    ///   if deleted earlier in the same block) so post-delete/post-wipe storage writes survive.
    /// - `U256::ZERO` in `added_storage` removes the storage slot.
    pub fn apply_account_updates(
        &self,
        parent: BlockId,
        block: BlockId,
        updates: &[EthrexAccountUpdate],
        trie_batch: Option<EthrexTrieBatch>,
    ) -> Result<Visible> {
        let parent_snap = self
            .db
            .begin_read_inner(At::BlockHash(parent.hash), false)?;
        let diff = build_state_diff_from_account_updates_with_parent(
            parent,
            block,
            updates,
            trie_batch,
            Some(&parent_snap),
        )?;
        self.db.commit_block(diff)
    }
}

/// Convert ordered `EthrexAccountUpdate`s into a Format v2 [`FlatBlockUpdate`] with zero RLP
/// trie nodes, faithfully preserving producer-order repeated addresses, `removed`, `removed_storage`
/// wipe barriers, same-block delete+recreate, and `U256::ZERO` storage slot deletions.
pub fn build_flat_block_update_from_account_updates(
    parent: BlockId,
    block_number: u64,
    block_hash: H256,
    updates: &[EthrexAccountUpdate],
) -> FlatBlockUpdate {
    struct StagedAccount {
        /// `None` = inherit parent (unless `recreated_after_delete`), `Some(None)` = deleted,
        /// `Some(Some(st))` = explicit state put.
        account: Option<Option<AccountState>>,
        wiped: bool,
        deleted_earlier: bool,
        created_via_storage: bool,
        slots: HashMap<SlotHash, Option<U256>>,
    }

    let mut staged: HashMap<AccountHash, StagedAccount> = HashMap::with_capacity(updates.len());
    let mut order: Vec<AccountHash> = Vec::with_capacity(updates.len());

    for upd in updates {
        let acct = hash_address(&upd.address);
        let entry = staged.entry(acct).or_insert_with(|| {
            order.push(acct);
            StagedAccount {
                account: None,
                wiped: false,
                deleted_earlier: false,
                created_via_storage: false,
                slots: HashMap::new(),
            }
        });

        if upd.removed {
            entry.account = Some(None);
            entry.wiped = true;
            entry.deleted_earlier = true;
            entry.created_via_storage = false;
            entry.slots.clear();
            continue;
        }

        if upd.removed_storage {
            entry.wiped = true;
            entry.slots.clear();
        }

        if let Some(info) = upd.info {
            entry.account = Some(Some(info));
        } else if !upd.added_storage.is_empty() {
            if entry.deleted_earlier && matches!(entry.account, Some(None)) {
                entry.account = Some(Some(AccountState::default()));
            } else if entry.account.is_none() {
                entry.created_via_storage = true;
            }
        }

        for &(raw_slot, value) in &upd.added_storage {
            let slot_hash = hash_slot(raw_slot.as_bytes());
            let norm = if value.is_zero() { None } else { Some(value) };
            entry.slots.insert(slot_hash, norm);
        }
    }

    let mut accounts = Vec::with_capacity(order.len());
    let mut storage = Vec::new();
    let mut wiped_storages = Vec::new();

    for acct in order {
        let st = staged.remove(&acct).unwrap();
        if let Some(acct_opt) = st.account {
            accounts.push((acct, acct_opt));
        }
        if st.wiped && !matches!(st.account, Some(None)) {
            wiped_storages.push(acct);
        }
        if !matches!(st.account, Some(None)) {
            if !st.slots.is_empty() {
                storage.push((acct, st.slots.into_iter().collect()));
            } else if st.created_via_storage && st.account.is_none() {
                // Storage-only write followed by same-block `removed_storage = true`: preserve
                // owner creation for an absent parent (while inheriting an existing parent's
                // AccountState) via a no-op zero slot marker so ordered semantics match `StateDiff`.
                storage.push((acct, vec![(SlotHash(H256::ZERO), None)]));
            }
        }
    }

    FlatBlockUpdate {
        parent,
        block_number,
        block_hash,
        accounts,
        storage,
        wiped_storages,
    }
}

/// Convert ordered `EthrexAccountUpdate`s + optional `EthrexTrieBatch` into an `ethrexdb`
/// `StateDiff`, honoring repeated addresses, `removed`, `removed_storage` wipe barriers, and
/// zero-value slot deletions.
pub fn build_state_diff_from_account_updates(
    parent: BlockId,
    block: BlockId,
    updates: &[EthrexAccountUpdate],
    trie_batch: Option<EthrexTrieBatch>,
) -> Result<StateDiff> {
    build_state_diff_from_account_updates_with_parent(parent, block, updates, trie_batch, None)
}

fn build_state_diff_from_account_updates_with_parent(
    parent: BlockId,
    block: BlockId,
    updates: &[EthrexAccountUpdate],
    trie_batch: Option<EthrexTrieBatch>,
    parent_snap: Option<&ReadSnapshot>,
) -> Result<StateDiff> {
    // Batch-load parent accounts once if a parent snapshot is available (for storage-only /
    // wipe-only updates with `info: None`).
    let mut parent_accounts: HashMap<AccountHash, Option<AccountState>> = HashMap::new();
    if let Some(snap) = parent_snap
        && !updates.is_empty()
    {
        let mut unique: Vec<AccountHash> = Vec::with_capacity(updates.len());
        for upd in updates {
            let h = hash_address(&upd.address);
            if parent_accounts.insert(h, None).is_none() {
                unique.push(h);
            }
        }
        let fetched = snap.multi_get_accounts(&unique);
        for (h, res) in unique.into_iter().zip(fetched) {
            parent_accounts.insert(h, res?);
        }
    }

    let mut state_updates: Vec<PathUpdate> = Vec::with_capacity(updates.len());
    let mut wiped_storages: Vec<AccountHash> = Vec::new();
    let mut per_owner_storage: HashMap<AccountHash, Vec<PathUpdate>> = HashMap::new();
    let mut owner_order: Vec<AccountHash> = Vec::new();
    // Working account state for addresses touched in this block (`Some(None)` = deleted earlier
    // in this block, `Some(Some(st))` = live working account state).
    let mut working_accounts: HashMap<AccountHash, Option<AccountState>> = HashMap::new();

    for upd in updates {
        let acct_hash = hash_address(&upd.address);

        // Mirrors ethrex `store.rs`: `removed` unconditionally deletes the account, clears
        // staged storage, records a wipe barrier, and advances to the next record.
        if upd.removed {
            state_updates.push(PathUpdate::FlatAccount {
                account: acct_hash,
                state: None,
            });
            wiped_storages.push(acct_hash);
            working_accounts.insert(acct_hash, None);
            if let Some(slots) = per_owner_storage.get_mut(&acct_hash) {
                slots.clear();
            }
            continue;
        }

        if upd.removed_storage {
            wiped_storages.push(acct_hash);
            if let Some(slots) = per_owner_storage.get_mut(&acct_hash) {
                slots.clear();
            }
            if upd.info.is_none() {
                let mut base = match working_accounts.get(&acct_hash) {
                    Some(Some(st)) => Some(*st),
                    Some(None) => None,
                    None => parent_accounts.get(&acct_hash).copied().flatten(),
                };
                if let Some(ref mut st) = base {
                    st.storage_root = EMPTY_TRIE_HASH;
                    working_accounts.insert(acct_hash, Some(*st));
                    state_updates.push(PathUpdate::FlatAccount {
                        account: acct_hash,
                        state: Some(*st),
                    });
                }
            }
        }

        if let Some(acc_state) = upd.info {
            working_accounts.insert(acct_hash, Some(acc_state));
            state_updates.push(PathUpdate::FlatAccount {
                account: acct_hash,
                state: Some(acc_state),
            });
        } else if !upd.added_storage.is_empty() {
            // Storage-only update (`info: None`): ensure a live owner exists (recreating a
            // default AccountState if the account was deleted earlier in this block or absent,
            // matching ethrex `store.rs`).
            let needs_default_owner = match working_accounts.get(&acct_hash) {
                Some(Some(_)) => false,
                Some(None) => true,
                None => parent_accounts.get(&acct_hash).copied().flatten().is_none(),
            };
            if needs_default_owner {
                let def = AccountState::default();
                working_accounts.insert(acct_hash, Some(def));
                state_updates.push(PathUpdate::FlatAccount {
                    account: acct_hash,
                    state: Some(def),
                });
            }
        }

        if !upd.added_storage.is_empty() {
            let entry = per_owner_storage.entry(acct_hash).or_insert_with(|| {
                owner_order.push(acct_hash);
                Vec::new()
            });
            for &(raw_slot, val) in &upd.added_storage {
                let slot_hash = hash_slot(raw_slot.as_bytes());
                let opt_val = if val.is_zero() { None } else { Some(val) };
                entry.push(PathUpdate::FlatStorage {
                    slot: slot_hash,
                    value: opt_val,
                });
            }
        }
    }

    if let Some(batch) = trie_batch {
        let mut saw_state_root_node = false;
        let had_state_nodes = !batch.state_nodes.is_empty();

        for (raw_path, val) in batch.state_nodes {
            match translate_ethrex_key(&raw_path)? {
                TranslatedEthrexKey::StateNode(path) => {
                    if path.is_empty() {
                        saw_state_root_node = true;
                    }
                    state_updates.push(PathUpdate::Node { path, value: val });
                }
                TranslatedEthrexKey::FlatAccount(account) => {
                    // Native merkleizer terminated flat-account leaf emission (`64 + [16]`).
                    let decoded = match val {
                        None => None,
                        Some(ref b) if b.is_empty() => None,
                        Some(ref b) => Some(AccountState::decode_rlp(b)?),
                    };
                    working_accounts.insert(account, decoded);
                    state_updates.push(PathUpdate::FlatAccount {
                        account,
                        state: decoded,
                    });
                }
                TranslatedEthrexKey::FlatStorage { account, slot } => {
                    let entry = per_owner_storage.entry(account).or_insert_with(|| {
                        owner_order.push(account);
                        Vec::new()
                    });
                    let decoded = match val {
                        None => None,
                        Some(ref b) if b.is_empty() => None,
                        Some(ref b) => {
                            let v = rlp_decode_u256(b)?;
                            if v.is_zero() { None } else { Some(v) }
                        }
                    };
                    entry.push(PathUpdate::FlatStorage {
                        slot,
                        value: decoded,
                    });
                }
                TranslatedEthrexKey::StorageNode { account, path } => {
                    let entry = per_owner_storage.entry(account).or_insert_with(|| {
                        owner_order.push(account);
                        Vec::new()
                    });
                    entry.push(PathUpdate::Node { path, value: val });
                }
            }
        }

        // If a trie batch changed state nodes for a new state root, verify that it isn't
        // silently omitting the updated state root node when the parent already had a trie root.
        if had_state_nodes
            && block.state_root != parent.state_root
            && !saw_state_root_node
            && let Some(snap) = parent_snap
            && snap.trie_node(&NodeKey::State(NibblePath::empty()))?.is_some()
        {
            return Err(DbError::Diff(DiffError::StateRootMismatch {
                expected: block.state_root,
                actual: parent.state_root,
            }));
        }

        for (acct_hash, node_updates) in batch.storage_nodes {
            let entry = per_owner_storage.entry(acct_hash).or_insert_with(|| {
                owner_order.push(acct_hash);
                Vec::new()
            });
            for (raw_path, val) in node_updates {
                if raw_path.len() <= 64 && raw_path.iter().all(|&n| n < 16) {
                    let path = NibblePath::from_nibbles(&raw_path).map_err(DiffError::Key)?;
                    entry.push(PathUpdate::Node { path, value: val });
                } else {
                    match translate_ethrex_key(&raw_path)? {
                        TranslatedEthrexKey::StorageNode { account, path }
                            if account == acct_hash =>
                        {
                            entry.push(PathUpdate::Node { path, value: val });
                        }
                        TranslatedEthrexKey::FlatStorage { account, slot }
                            if account == acct_hash =>
                        {
                            let decoded = match val {
                                None => None,
                                Some(ref b) if b.is_empty() => None,
                                Some(ref b) => {
                                    let v = rlp_decode_u256(b)?;
                                    if v.is_zero() { None } else { Some(v) }
                                }
                            };
                            entry.push(PathUpdate::FlatStorage {
                                slot,
                                value: decoded,
                            });
                        }
                        _ => return Err(DbError::Diff(DiffError::InvalidTerminatedKey)),
                    }
                }
            }
        }
    }

    let mut storage_updates = Vec::with_capacity(owner_order.len());
    for owner in owner_order {
        if let Some(ups) = per_owner_storage.remove(&owner)
            && !ups.is_empty()
        {
            storage_updates.push((owner, ups));
        }
    }

    Ok(StateDiff {
        parent,
        block,
        state_updates,
        storage_updates,
        wiped_storages,
    })
}

/// Build an ethrex terminated flat-account nibble key (`64 nibbles + [16]`, 65 bytes),
/// byte-identical to `ethrex_storage::layering::account_leaf_key`.
pub fn encode_ethrex_flat_account_key(account: AccountHash) -> Vec<u8> {
    let mut out = NibblePath::from_account(account).to_nibbles();
    out.push(16);
    out
}

/// Build an ethrex terminated flat-storage nibble key
/// (`64 nibbles + [16] + [17] + 64 nibbles + [16]`, 131 bytes),
/// byte-identical to `ethrex_storage::layering::prefixed_storage_leaf_key`.
pub fn encode_ethrex_flat_storage_key(account: AccountHash, slot: SlotHash) -> Vec<u8> {
    let mut out = Vec::with_capacity(131);
    out.extend_from_slice(&NibblePath::from_account(account).to_nibbles());
    out.push(16);
    out.push(17);
    out.extend_from_slice(&NibblePath::from_h256(&slot.0).to_nibbles());
    out.push(16);
    out
}

/// Build an ethrex storage MPT node nibble key (`64 nibbles + [16] + [17] + q`, `66..=130` bytes),
/// byte-identical to `ethrex_storage::layering::apply_prefix(Some(account), q)`.
pub fn encode_ethrex_storage_node_key(account: AccountHash, path: &NibblePath) -> Vec<u8> {
    let mut out = Vec::with_capacity(66 + path.len());
    out.extend_from_slice(&NibblePath::from_account(account).to_nibbles());
    out.push(16);
    out.push(17);
    out.extend_from_slice(&path.to_nibbles());
    out
}

#[cfg(test)]
mod l2_fault_tests {
    use super::*;
    use crate::block_journal::fault_hooks::{self, JournalFault};
    use crate::block_journal::default_journal_path;
    use crate::db::Config;
    use crate::PosixFileStore;
    use crate::key::{EMPTY_TRIE_HASH, keccak256};

    #[test]
    fn commit_l2_fault_injection_rolls_back_ram_and_triggers_commit_diverged() {
        // Regression for M2 at the `EthrexStateStore` boundary:
        // 1. `FailWritePartial` rolls back RAM overlay cleanly without tainting journal.
        // 2. `FailSyncAppend` rolls back RAM overlay AND taints journal fail-closed.
        // 3. `FailSyncRollback` in `rollback_l2_to_block` taints journal fail-closed.
        // 4. When `rollback_if_head` fails after `FailSyncAppend` (e.g. DB already sealed/closed),
        //    `commit_l2_block` returns `JournalError::CommitDiverged` and taints journal.
        fault_hooks::clear_fault();
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("adapter_faults.dat");
        let jpath = default_journal_path(&db_path);
        let genesis = BlockId {
            number: 0,
            hash: keccak256(b"adapter-fault-genesis"),
            state_root: EMPTY_TRIE_HASH,
        };
        let cfg = Config::recommended_l2(4 * 1024 * 1024)
            .checkpoint_lag(16)
            .auto_checkpoint(false);
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let store = EthrexStateStore::new(db);
        store.attach_block_journal(&jpath).unwrap();

        let b1_hash = keccak256(b"af-b1");
        let b2_hash = keccak256(b"af-b2");
        let b3_hash = keccak256(b"af-b3");

        // 1. Clean partial write fault: DB rolls back to genesis, journal stays untainted!
        fault_hooks::arm_fault(JournalFault::FailWritePartial);
        let err = store
            .commit_l2_account_updates(genesis, 1, b1_hash, &[], b"b1-fail")
            .expect_err("partial write fault must fail commit_l2_account_updates");
        assert!(matches!(err, DbError::Io(_)));
        assert_eq!(store.database().head_block(), genesis);
        assert!(!store.block_journal().unwrap().is_tainted());

        // Retry b1 succeeds cleanly!
        let r1 = store
            .commit_l2_account_updates(genesis, 1, b1_hash, &[], b"b1-ok")
            .unwrap();
        assert_eq!(store.database().head_block(), r1.visible.block);

        // 2. `FailSyncAppend`: DB rolls back b2 cleanly AND journal becomes tainted!
        fault_hooks::arm_fault(JournalFault::FailSyncAppend);
        let err = store
            .commit_l2_account_updates(r1.visible.block, 2, b2_hash, &[], b"b2-sync-fail")
            .expect_err("sync fault must fail commit");
        assert!(matches!(err, DbError::Io(_)));
        assert_eq!(
            store.database().head_block(),
            r1.visible.block,
            "DB overlay must be rolled back on append sync fault"
        );
        assert!(store.block_journal().unwrap().is_tainted());
        assert!(matches!(
            store
                .commit_l2_account_updates(r1.visible.block, 2, b2_hash, &[], b"blocked")
                .unwrap_err(),
            DbError::BlockJournal(JournalError::Tainted)
        ));

        // Reattach in-process: b2 was written to OS file before sync failed, so journal has [1, 2]
        // while DB head is at 1 -> `rollback_l2_to_block(b1)` can test `FailSyncRollback`!
        store.detach_block_journal().unwrap();
        store.attach_existing_block_journal(&jpath).unwrap();
        assert_eq!(store.pending_journal_blocks().unwrap().len(), 1);
        fault_hooks::arm_fault(JournalFault::FailSyncRollback);
        let rb_err = store
            .rollback_l2_to_block(r1.visible.block)
            .expect_err("sync fault in rollback_l2_to_block must fail");
        assert!(matches!(rb_err, DbError::Io(_)));
        assert!(store.block_journal().unwrap().is_tainted());

        // Detach + reattach cleanly (rollback marker persisted -> journal tip is b1).
        store.detach_block_journal().unwrap();
        store.attach_existing_block_journal(&jpath).unwrap();
        assert!(store.pending_journal_blocks().unwrap().is_empty());

        // 3. Deterministic `CommitDiverged`: seal b3 out-of-band right before `sync_data()` fails
        //    so `rollback_if_head(b3)` deterministically returns `BeyondRollbackFloor` and
        //    `commit_l2_block` MUST return `JournalError::CommitDiverged` and taint the journal!
        let r2 = store
            .commit_l2_account_updates(r1.visible.block, 2, b2_hash, &[], b"b2-ok")
            .unwrap();
        let db_clone = Arc::clone(&store.db);
        fault_hooks::arm_before_sync_callback(move || {
            assert!(db_clone.seal_if_present(b3_hash).unwrap());
        });
        fault_hooks::arm_fault(JournalFault::FailSyncAppend);
        let err3 = store
            .commit_l2_account_updates(r2.visible.block, 3, b3_hash, &[], b"b3-diverged")
            .expect_err("sealed overlay + append sync fault MUST return CommitDiverged");
        assert!(
            matches!(
                err3,
                DbError::BlockJournal(JournalError::CommitDiverged { block_number: 3, .. })
            ),
            "expected CommitDiverged, got: {err3:?}"
        );
        assert!(store.block_journal().unwrap().is_tainted());
        // Tainted journal MUST fail closed on both `checkpoint_through` and `shutdown` so diverged
        // in-RAM state is never silently persisted into `ethrexdb.dat`.
        assert!(matches!(
            store.checkpoint_through(b3_hash).unwrap_err(),
            DbError::BlockJournal(JournalError::Tainted)
        ));
        assert!(matches!(
            store.shutdown().unwrap_err(),
            DbError::BlockJournal(JournalError::Tainted)
        ));

        fault_hooks::clear_fault();
        store.detach_block_journal().unwrap();
        store.shutdown().unwrap();
    }

    #[test]
    fn rollback_l2_fault_preserves_db_head_and_blocks_tainted_prune() {
        // Regression: `rollback_l2` and `rollback_l2_to_block` must persist and sync the journal
        // rollback marker BEFORE mutating `Database` overlays so a rollback I/O fault never leaves
        // DB rolled back while the old block stays alive in the journal (preventing resurrection
        // on restart), and `prune_block_journal()` must fail closed on a tainted journal even when
        // `fallback.number < base_block_number`.
        fault_hooks::clear_fault();
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("rollback_first.dat");
        let jpath = default_journal_path(&db_path);
        let genesis = BlockId {
            number: 0,
            hash: keccak256(b"rb-first-genesis"),
            state_root: EMPTY_TRIE_HASH,
        };
        let cfg = Config::recommended_l2(4 * 1024 * 1024)
            .checkpoint_lag(16)
            .auto_checkpoint(false);
        let s = Arc::new(PosixFileStore::create_new(&db_path).unwrap());
        let db = Arc::new(Database::create_v6(s, cfg, genesis).unwrap());
        let store = EthrexStateStore::new(db);
        store.attach_block_journal(&jpath).unwrap();

        let r1 = store
            .commit_l2_account_updates(genesis, 1, keccak256(b"rb-b1"), &[], b"b1")
            .unwrap();
        let r2 = store
            .commit_l2_account_updates(r1.visible.block, 2, keccak256(b"rb-b2"), &[], b"b2")
            .unwrap();

        // 1. `FailSyncRollback` in `rollback_l2(1)`: DB head MUST remain at b2 (no DB/journal
        //    split-brain), journal is tainted, and `prune_block_journal` + `shutdown` fail closed!
        fault_hooks::arm_fault(JournalFault::FailSyncRollback);
        let err = store
            .rollback_l2(1)
            .expect_err("rollback_l2 must propagate journal sync failure");
        assert!(matches!(err, DbError::Io(_)));
        assert_eq!(
            store.database().head_block(),
            r2.visible.block,
            "DB head must not roll back when journal rollback marker fails to sync"
        );
        assert!(store.block_journal().unwrap().is_tainted());
        assert!(matches!(
            store.prune_block_journal().unwrap_err(),
            DbError::BlockJournal(JournalError::Tainted)
        ));
        assert!(matches!(
            store.shutdown().unwrap_err(),
            DbError::BlockJournal(JournalError::Tainted)
        ));

        fault_hooks::clear_fault();
        store.detach_block_journal().unwrap();
        store.shutdown().unwrap();
    }
}
