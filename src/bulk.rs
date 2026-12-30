#![forbid(unsafe_code)]

//! Streaming sorted bottom-up 4 KiB CoW B+ tree bulk loader.
//!
//! Builds dense `DataPage` (level 0) and `BranchPage` (level >= 1) trees directly from a
//! strictly sorted `(DbKey, Vec<u8>)` stream in `O(height)` RAM (~2–4 MiB including write
//! batching) at a configurable target page fill factor (default `88%` leaves / `90%` branches),
//! preserving every `ethrexdb` format v1 invariant and passing the full `[2, next_id)`
//! allocator partition audit.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use thiserror::Error;

use crate::codec::{AccountState, CodecError, FlatAccountRow, FlatStorageRow, NodeValue, StorageNodeRow};
use crate::io::{IoError, PageStore, WritePage};
use crate::key::{AccountHash, DbKey, EMPTY_TRIE_HASH, H256, KeyError, KeyTag, NibblePath, SlotHash, U256};
use crate::merkle_v2::AnchorDensity;
use crate::page::{
    AlignedPage, BRANCH_V3_SLOT_BYTES, DATA_V5_SLOT_BYTES, DIR_SLOT_BYTES, FANOUT_USED_BYTES,
    FanOutPage, FreeExtent, ORDINARY_HEADER_LEN, PAGE_REF_48_BYTES, PAGE_SIZE, PageError, PageId,
    PageRef, columnar_var_val_encoded_len, encode_branch_page_for_format,
    encode_data_page_for_format, encode_data_page_with_flags,
    encoded_branch_page_bytes_for_format, encoded_data_page_bytes_for_format,
    encoded_data_page_bytes_with_flags, extract_state_anchor_single_leaves, fanout_bucket_for_key,
    flat_account_rlp_matches, patch_ordinary_page_ref, v5_encoded_value_len, varint_u64_len,
};

/// Default target fill factor for bulk-loaded leaf `DataPage`s (leaving ~12% headroom for
/// near-term updates without immediate split cascades).
pub const DEFAULT_BULK_LEAF_FILL: f64 = 0.88;

/// Default target fill factor for bulk-loaded `BranchPage`s.
pub const DEFAULT_BULK_BRANCH_FILL: f64 = 0.90;

/// Default number of 4 KiB pages buffered before flushing a single batched `PageStore::write_pages`
/// call (512 pages = 2 MiB, matching `DEFAULT_URING_QUEUE_DEPTH`).
pub const DEFAULT_BULK_WRITE_BATCH_PAGES: usize = 512;

/// Default maximum number of parallel shard worker threads for sharded Format v6 bulk loading.
pub const DEFAULT_BULK_WORKERS: usize = 16;

/// Canonical 16-shard contiguous first-byte bucket partition (`0x00..=0x0f` through `0xf0..=0xff`),
/// matching `snap1_flat_staging`'s 16 disjoint account/storage shards (`account_hash[0] >> 4`).
pub const SHARD_RANGES_16: [(u8, u8); 16] = [
    (0x00, 0x0f),
    (0x10, 0x1f),
    (0x20, 0x2f),
    (0x30, 0x3f),
    (0x40, 0x4f),
    (0x50, 0x5f),
    (0x60, 0x6f),
    (0x70, 0x7f),
    (0x80, 0x8f),
    (0x90, 0x9f),
    (0xa0, 0xaf),
    (0xb0, 0xbf),
    (0xc0, 0xcf),
    (0xd0, 0xdf),
    (0xe0, 0xef),
    (0xf0, 0xff),
];

const fn make_shard_ranges_256() -> [(u8, u8); 256] {
    let mut out = [(0u8, 0u8); 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = (i as u8, i as u8);
        i += 1;
    }
    out
}

/// Canonical 256-shard single-byte bucket partition (`(0x00, 0x00)` through `(0xff, 0xff)`),
/// ideal for high-core-count parallel builds and incremental per-bucket Snap Sync sessions.
pub const SHARD_RANGES_256: [(u8, u8); 256] = make_shard_ranges_256();

#[derive(Debug, Error)]
pub enum BulkError {
    #[error("invalid target fill factor {0} (must be in (0.10, 1.0])")]
    InvalidFillFactor(f64),
    #[error("keys are not strictly increasing: previous {prev:?}, got {got:?}")]
    KeysNotStrictlyIncreasing { prev: Box<DbKey>, got: Box<DbKey> },
    #[error("entry too large for a single 4 KiB page: key {key:?}, encoded size {needed} bytes")]
    EntryTooLarge { key: Box<DbKey>, needed: usize },
    #[error("orphan storage row for {account:?} without preceding flat account owner")]
    OrphanStorageRow { account: AccountHash },
    #[error("storage generation mismatch for {account:?}: owner has {owner_gen}, row has {row_gen}")]
    StorageGenerationMismatch {
        account: AccountHash,
        owner_gen: u64,
        row_gen: u64,
    },
    #[error("state root mismatch: expected {expected}, supplied root node {actual}")]
    StateRootMismatch { expected: H256, actual: H256 },
    #[error("storage root mismatch for {account:?}: owner has {expected}, supplied root node {actual}")]
    StorageRootMismatch {
        account: AccountHash,
        expected: H256,
        actual: H256,
    },
    #[error("empty bulk load requires EMPTY_TRIE_HASH state root, got {0}")]
    NonEmptyRootForEmptyImport(H256),
    #[error("key error: {0}")]
    Key(#[from] KeyError),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("page error: {0}")]
    Page(#[from] PageError),
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("maximum tree height exceeded")]
    MaxHeightExceeded,
    #[error("invalid bulk shard layout: {0}")]
    InvalidShardLayout(String),
    #[error("account {account:?} (bucket 0x{bucket:02x}) outside assigned shard range [0x{bucket_lo:02x}..=0x{bucket_hi:02x}]")]
    AccountOutOfShardRange {
        account: AccountHash,
        bucket: u8,
        bucket_lo: u8,
        bucket_hi: u8,
    },
    #[error("key {key:?} (bucket 0x{bucket:02x}) outside assigned shard range [0x{bucket_lo:02x}..=0x{bucket_hi:02x}]")]
    KeyOutOfShardRange {
        key: Box<DbKey>,
        bucket: u8,
        bucket_lo: u8,
        bucket_hi: u8,
    },
}

/// Configuration for streaming bottom-up bulk loading.
#[derive(Clone, Copy, Debug)]
pub struct BulkConfig {
    /// Target fill factor for level-0 `DataPage`s in `(0.10, 1.0]` (default `0.88`).
    pub target_leaf_fill: f64,
    /// Target fill factor for `BranchPage`s in `(0.10, 1.0]` (default `0.90`).
    pub target_branch_fill: f64,
    /// Number of 4 KiB pages accumulated before each batched `PageStore::write_pages` flush.
    pub write_batch_pages: usize,
    /// Maximum worker threads for sharded parallel bulk loading (clamped to `1..=64`, default `16`).
    pub workers: usize,
    /// How many rows the new file keeps under one Merkle anchor (Format v6 only, default dense).
    pub anchor_density: AnchorDensity,
}

impl Default for BulkConfig {
    fn default() -> Self {
        Self {
            target_leaf_fill: DEFAULT_BULK_LEAF_FILL,
            target_branch_fill: DEFAULT_BULK_BRANCH_FILL,
            write_batch_pages: DEFAULT_BULK_WRITE_BATCH_PAGES,
            workers: DEFAULT_BULK_WORKERS,
            anchor_density: AnchorDensity::Dense,
        }
    }
}

impl BulkConfig {
    pub fn with_fill(fill: f64) -> Self {
        let branch_fill = if fill.is_finite() {
            fill.clamp(DEFAULT_BULK_BRANCH_FILL, 1.0)
        } else {
            fill
        };
        Self {
            target_leaf_fill: fill,
            target_branch_fill: branch_fill,
            write_batch_pages: DEFAULT_BULK_WRITE_BATCH_PAGES,
            workers: DEFAULT_BULK_WORKERS,
            anchor_density: AnchorDensity::Dense,
        }
    }

    pub fn with_workers(mut self, workers: usize) -> Self {
        self.workers = workers;
        self
    }

    pub fn with_anchor_density(mut self, density: AnchorDensity) -> Self {
        self.anchor_density = density;
        self
    }

    pub fn validate(&self) -> Result<(usize, usize, usize), BulkError> {
        if !self.target_leaf_fill.is_finite()
            || self.target_leaf_fill <= 0.10
            || self.target_leaf_fill > 1.0
        {
            return Err(BulkError::InvalidFillFactor(self.target_leaf_fill));
        }
        if !self.target_branch_fill.is_finite()
            || self.target_branch_fill <= 0.10
            || self.target_branch_fill > 1.0
        {
            return Err(BulkError::InvalidFillFactor(self.target_branch_fill));
        }
        let leaf_bytes = ((PAGE_SIZE as f64) * self.target_leaf_fill)
            .floor()
            .clamp((ORDINARY_HEADER_LEN + 64) as f64, PAGE_SIZE as f64)
            as usize;
        let branch_bytes = ((PAGE_SIZE as f64) * self.target_branch_fill)
            .floor()
            .clamp((ORDINARY_HEADER_LEN + 64) as f64, PAGE_SIZE as f64)
            as usize;
        let batch_pages = self.write_batch_pages.max(1);
        Ok((leaf_bytes, branch_bytes, batch_pages))
    }
}

/// High-level typed Ethereum record that can be encoded into a physical `(DbKey, Vec<u8>)` pair
/// for sorted bulk loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BulkRecord {
    StateNode {
        path: NibblePath,
        node: NodeValue,
    },
    FlatAccount {
        account: AccountHash,
        storage_generation: u64,
        state: AccountState,
    },
    StorageNode {
        account: AccountHash,
        path: NibblePath,
        storage_generation: u64,
        node: NodeValue,
    },
    FlatStorage {
        account: AccountHash,
        slot: SlotHash,
        storage_generation: u64,
        value: U256,
    },
}

impl BulkRecord {
    /// Encode a typed Ethereum record into its physical `(DbKey, inline_bytes)` representation,
    /// checking singleton 4 KiB page fit before allocating large node buffers.
    pub fn into_raw(self) -> Result<(DbKey, Vec<u8>), BulkError> {
        match self {
            Self::StateNode { path, node } => {
                let key = DbKey::state_node(path)?;
                let needed = ORDINARY_HEADER_LEN
                    + key.path.packed_len()
                    + DIR_SLOT_BYTES
                    + 35
                    + node.rlp.len();
                if needed > PAGE_SIZE {
                    return Err(BulkError::EntryTooLarge {
                        key: Box::new(key),
                        needed,
                    });
                }
                Ok((key, node.encode()))
            }
            Self::FlatAccount {
                account,
                storage_generation,
                state,
            } => {
                let row = FlatAccountRow {
                    storage_generation,
                    account: state,
                };
                Ok((DbKey::flat_account(account), row.encode()))
            }
            Self::StorageNode {
                account,
                path,
                storage_generation,
                node,
            } => {
                let key = DbKey::storage_node(account, path)?;
                let needed = ORDINARY_HEADER_LEN
                    + key.path.packed_len()
                    + DIR_SLOT_BYTES
                    + 8
                    + 35
                    + node.rlp.len();
                if needed > PAGE_SIZE {
                    return Err(BulkError::EntryTooLarge {
                        key: Box::new(key),
                        needed,
                    });
                }
                let row = StorageNodeRow {
                    storage_generation,
                    node,
                };
                Ok((key, row.encode()))
            }
            Self::FlatStorage {
                account,
                slot,
                storage_generation,
                value,
            } => {
                let row = FlatStorageRow {
                    storage_generation,
                    value,
                };
                Ok((DbKey::flat_storage(account, slot), row.encode()?))
            }
        }
    }
}

/// Telemetry returned upon completion of a bulk load.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BulkLoadStats {
    pub entries: u64,
    pub leaf_pages: u64,
    pub branch_pages: u64,
    pub total_pages: u64,
    pub tree_height: u8,
    pub logical_bytes: u64,
    pub physical_bytes: u64,
    pub leaf_fill_factor: f64,
    pub branch_fill_factor: f64,
    pub avg_fill_factor: f64,
    pub elapsed_ms: f64,
    pub rows_per_sec: f64,
}

/// Output of `bulk_load_into_store` before root installation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BulkBuildOutput {
    pub physical_root: PageRef,
    pub next_id: PageId,
    pub stats: BulkLoadStats,
}

/// Output of Format v4 dual-tree `bulk_load_v4_dual_into_store` before root installation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BulkBuildOutputV4 {
    pub physical_root: PageRef,
    pub merkle_root: PageRef,
    pub next_id: PageId,
    pub stats: BulkLoadStats,
}

/// O(1)-RAM cryptographic commitment over an ordered stream of `(DbKey, &[u8])` Merkle anchor
/// records or `(AccountHash, u64)` owner tuples.
pub(crate) struct AnchorStreamDigest {
    hasher: tiny_keccak::Keccak,
    count: u64,
}

impl AnchorStreamDigest {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            hasher: tiny_keccak::Keccak::v256(),
            count: 0,
        }
    }

    #[inline]
    pub(crate) fn absorb_entry(&mut self, key: &DbKey, val: &[u8]) {
        use tiny_keccak::Hasher;
        self.hasher.update(&[key.tag as u8, key.path.len() as u8]);
        self.hasher.update(key.path.packed_bytes());
        self.hasher.update(&(val.len() as u64).to_le_bytes());
        self.hasher.update(val);
        self.count += 1;
    }

    #[inline]
    pub(crate) fn absorb_account_gen(&mut self, acct: AccountHash, storage_gen: u64) {
        use tiny_keccak::Hasher;
        self.hasher.update(&acct.0.0);
        self.hasher.update(&storage_gen.to_le_bytes());
        self.count += 1;
    }

    #[inline]
    pub(crate) fn finish(self) -> (u64, H256) {
        use tiny_keccak::Hasher;
        let mut out = [0u8; 32];
        self.hasher.finalize(&mut out);
        (self.count, H256(out))
    }
}

/// Output of a single disjoint first-byte shard worker in Format v6 parallel bulk loading.
#[derive(Clone, Debug)]
pub(crate) struct BulkShardOutputV6 {
    pub bucket_lo: u8,
    pub bucket_hi: u8,
    pub flat_subtrees: Vec<(u8, PageRef, u8)>,
    pub merkle_subtrees: Vec<(u8, PageRef, u8)>,
    pub flat_anchor_count: u64,
    pub flat_anchor_digest: H256,
    pub merkle_anchor_count: u64,
    pub merkle_anchor_digest: H256,
    pub entries: u64,
    pub leaf_pages: u64,
    pub branch_pages: u64,
    pub leaf_used_bytes: u64,
    pub branch_used_bytes: u64,
    pub logical_bytes: u64,
}

/// Validate that `shard_ranges` is non-empty, each `(lo, hi)` has `lo <= hi`, and ranges are
/// strictly ascending and pairwise disjoint.
pub(crate) fn validate_shard_ranges(shard_ranges: &[(u8, u8)]) -> Result<(), BulkError> {
    if shard_ranges.is_empty() {
        return Err(BulkError::InvalidShardLayout(
            "shard_ranges must not be empty".to_string(),
        ));
    }
    let mut prev_hi: Option<u8> = None;
    for (idx, &(lo, hi)) in shard_ranges.iter().enumerate() {
        if lo > hi {
            return Err(BulkError::InvalidShardLayout(format!(
                "shard {idx} has inverted bucket range [0x{lo:02x}..=0x{hi:02x}]"
            )));
        }
        if let Some(p_hi) = prev_hi
            && lo <= p_hi
        {
            return Err(BulkError::InvalidShardLayout(format!(
                "shard {idx} bucket range [0x{lo:02x}..=0x{hi:02x}] overlaps or is out of order after 0x{p_hi:02x}"
            )));
        }
        prev_hi = Some(hi);
    }
    Ok(())
}

/// Metadata propagated upward to a parent branch when a child page is emitted.
#[derive(Clone, Copy, Debug)]
struct ChildSummary {
    page_ref: PageRef,
    min_key: DbKey,
    max_key: DbKey,
}

/// Open level-0 leaf accumulator with incremental exact byte-size tracking.
#[derive(Default)]
struct LeafBuffer {
    entries: Vec<(DbKey, Vec<u8>)>,
    prefix_len: usize,
    encoded_bytes: usize,
    compact_v5: bool,
    columnar_v6: bool,
    // O(1) incremental Format v6 columnar single-owner storage leaf tracking:
    col_eligible: bool,
    col_owner: [u8; 32],
    col_sgen: u64,
    col_fixed_val_len: Option<u8>,
    col_raw_val_total: usize,
    col_var_val_total: usize,
    // O(1) incremental DataV5 owner-dictionary tracking when `prefix_len` is unchanged.
    v5_owner_count: usize,
    v5_last_dict_acct: Option<[u8; 32]>,
    v5_cur_acct: Option<[u8; 32]>,
    v5_cur_run_len: usize,
    v5_cur_run_first_tag: u8,
    v5_cur_run_used_dict: bool,
    // O(1) incremental DataV5 page-local singleton reference savings tracking.
    v5_pending_singletons: Vec<([u8; 32], usize, [u8; 112], u8)>,
    v5_pending_cursor: usize,
    v5_pending_exact: bool,
}

impl LeafBuffer {
    fn new(compact_v5: bool) -> Self {
        Self {
            entries: Vec::with_capacity(if compact_v5 { 96 } else { 64 }),
            prefix_len: 0,
            encoded_bytes: ORDINARY_HEADER_LEN,
            compact_v5,
            columnar_v6: false,
            col_eligible: false,
            col_owner: [0u8; 32],
            col_sgen: 0,
            col_fixed_val_len: None,
            col_raw_val_total: 0,
            col_var_val_total: 0,
            v5_owner_count: 0,
            v5_last_dict_acct: None,
            v5_cur_acct: None,
            v5_cur_run_len: 0,
            v5_cur_run_first_tag: 0,
            v5_cur_run_used_dict: false,
            v5_pending_singletons: Vec::new(),
            v5_pending_cursor: 0,
            v5_pending_exact: true,
        }
    }

    fn enable_columnar_v6(&mut self) {
        self.columnar_v6 = true;
        if self.entries.is_empty() {
            self.col_eligible = true;
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Recompute `v5_*` owner-dictionary run state after `prefix_len` shrinks (<= 2–3 times/page).
    fn rebuild_v5_dict_state(&mut self) {
        self.v5_owner_count = 0;
        self.v5_last_dict_acct = None;
        self.v5_cur_acct = None;
        self.v5_cur_run_len = 0;
        self.v5_cur_run_first_tag = 0;
        self.v5_cur_run_used_dict = false;
        if self.prefix_len > 60 {
            return;
        }
        let n = self.entries.len();
        let mut i = 0usize;
        while i < n {
            let k = self.entries[i].0;
            if matches!(k.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                let acct: [u8; 32] = k.path.packed_bytes()[0..32].try_into().unwrap();
                let mut j = i + 1;
                while j < n {
                    let kj = self.entries[j].0;
                    if matches!(kj.tag, KeyTag::FlatAccount | KeyTag::FlatStorage)
                        && kj.path.packed_bytes()[0..32] == acct
                    {
                        j += 1;
                    } else {
                        break;
                    }
                }
                let run_len = j - i;
                let use_dict = run_len >= 2
                    && self.v5_owner_count < 255
                    && self.v5_last_dict_acct != Some(acct);
                if use_dict {
                    self.v5_owner_count += 1;
                    self.v5_last_dict_acct = Some(acct);
                }
                if j == n {
                    self.v5_cur_acct = Some(acct);
                    self.v5_cur_run_len = run_len;
                    self.v5_cur_run_first_tag = k.tag as u8;
                    self.v5_cur_run_used_dict = use_dict;
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    /// Exact encoded byte size of this leaf if `(key, val)` were appended (O(1) steady-state for
    /// BOTH Format v1–v4 and Format v5 `DataV5`, including mixed-account Owner Dictionary pages!).
    fn projected_bytes_with(&self, key: DbKey, val: &[u8]) -> usize {
        if self.compact_v5 {
            if self.col_eligible && !self.entries.is_empty() {
                let n = self.entries.len();
                let new_n = n + 1;
                let entry_col_ok = key.tag == KeyTag::FlatStorage
                    && key.path.len() == 128
                    && (9..=40).contains(&val.len())
                    && val[8] != 0
                    && key.path.packed_bytes()[0..32] == self.col_owner
                    && u64::from_le_bytes(val[0..8].try_into().unwrap()) == self.col_sgen;
                if entry_col_ok {
                    let first_path = self.entries[0].0.path;
                    let new_prefix_len = first_path.common_prefix_len(&key.path);
                    let prefix_bytes = (new_prefix_len & !1) >> 1;
                    let key_stride = 64 - prefix_bytes;
                    let payload = &val[8..];
                    let plen = payload.len();
                    let new_fixed = if self.col_fixed_val_len == Some(plen as u8) {
                        Some(plen as u8)
                    } else {
                        None
                    };
                    let new_raw_total = self.col_raw_val_total + plen;
                    let new_var_total = self.col_var_val_total + columnar_var_val_encoded_len(payload);
                    let gen_hdr_bytes = if self.col_sgen == 1 {
                        0
                    } else {
                        varint_u64_len(self.col_sgen)
                    };
                    let keys_end =
                        ORDINARY_HEADER_LEN + prefix_bytes + 2 + gen_hdr_bytes + new_n * key_stride;
                    let mode0 = if new_fixed.is_some() {
                        keys_end + new_raw_total
                    } else {
                        usize::MAX
                    };
                    let mode1 = keys_end + new_n + ((new_n - 1) >> 5) * 2 + new_var_total;
                    return mode0.min(mode1);
                }
                if n >= 2 {
                    return encoded_data_page_bytes_with_flags(true, false, new_n, |i| {
                        if i < n {
                            (self.entries[i].0, self.entries[i].1.as_slice())
                        } else {
                            (key, val)
                        }
                    });
                }
            }
            if !self.v5_pending_exact && key.tag == KeyTag::FlatAccount {
                let n = self.entries.len();
                return encoded_data_page_bytes_for_format(true, n + 1, |i| {
                    if i < n {
                        (self.entries[i].0, self.entries[i].1.as_slice())
                    } else {
                        (key, val)
                    }
                });
            }
            let vlen = v5_encoded_value_len(key.tag, val);
            if self.entries.is_empty() {
                return ORDINARY_HEADER_LEN + key.path.packed_len() + 1 + DATA_V5_SLOT_BYTES + vlen;
            }
            let first_path = self.entries[0].0.path;
            let new_prefix_len = first_path.common_prefix_len(&key.path);
            if new_prefix_len == self.prefix_len {
                // O(1) check if this `FlatAccount` matches a pending `SingleLeaf` in the active
                // co-located `StateMerkleAnchor` (shaving ~78 B off the anchor via `ctag = 5`!).
                let anchor_saving = if key.tag == KeyTag::FlatAccount
                    && self.v5_pending_cursor < self.v5_pending_singletons.len()
                {
                    let acct: [u8; 32] = key.path.packed_bytes()[0..32].try_into().unwrap();
                    let mut c = self.v5_pending_cursor;
                    while c < self.v5_pending_singletons.len()
                        && self.v5_pending_singletons[c].0 < acct
                    {
                        c += 1;
                    }
                    if c < self.v5_pending_singletons.len()
                        && self.v5_pending_singletons[c].0 == acct
                        && flat_account_rlp_matches(
                            val,
                            &self.v5_pending_singletons[c].2
                                [..self.v5_pending_singletons[c].3 as usize],
                        )
                    {
                        self.v5_pending_singletons[c].1
                    } else {
                        0
                    }
                } else {
                    0
                };
                if new_prefix_len > 60 {
                    let suffix_nibbles = key.path.len() - new_prefix_len;
                    return self.encoded_bytes + DATA_V5_SLOT_BYTES + suffix_nibbles.div_ceil(2)
                        + vlen
                        - anchor_saving;
                }
                if matches!(key.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                    let acct: [u8; 32] = key.path.packed_bytes()[0..32].try_into().unwrap();
                    if self.v5_cur_acct == Some(acct) {
                        let new_dict_kbytes = if key.tag == KeyTag::FlatAccount { 0 } else { 32 };
                        if self.v5_cur_run_used_dict {
                            return self.encoded_bytes + DATA_V5_SLOT_BYTES + new_dict_kbytes
                                + vlen
                                - anchor_saving;
                        }
                        if self.v5_cur_run_len == 1
                            && self.v5_owner_count < 255
                            && self.v5_last_dict_acct != Some(acct)
                        {
                            let owner_suffix_bytes = (64 - new_prefix_len).div_ceil(2);
                            let prev_is_acct =
                                self.v5_cur_run_first_tag == KeyTag::FlatAccount as u8;
                            let old_prev_kbytes = ((if prev_is_acct { 64 } else { 128 })
                                - new_prefix_len)
                                .div_ceil(2);
                            let new_prev_kbytes = if prev_is_acct { 0 } else { 32 };
                            return self.encoded_bytes + owner_suffix_bytes + new_prev_kbytes
                                - old_prev_kbytes
                                + DATA_V5_SLOT_BYTES
                                + new_dict_kbytes
                                + vlen
                                - anchor_saving;
                        }
                    }
                }
                let suffix_nibbles = key.path.len() - new_prefix_len;
                return self.encoded_bytes + DATA_V5_SLOT_BYTES + suffix_nibbles.div_ceil(2) + vlen
                    - anchor_saving;
            }
            let n = self.entries.len();
            return encoded_data_page_bytes_for_format(true, n + 1, |i| {
                if i < n {
                    (self.entries[i].0, self.entries[i].1.as_slice())
                } else {
                    (key, val)
                }
            });
        }
        let val_len = val.len();
        if self.entries.is_empty() {
            return ORDINARY_HEADER_LEN + key.path.packed_len() + DIR_SLOT_BYTES + val_len;
        }
        let first_path = self.entries[0].0.path;
        let new_prefix_len = first_path.common_prefix_len(&key.path);
        if new_prefix_len == self.prefix_len {
            let suffix_nibbles = key.path.len() - new_prefix_len;
            self.encoded_bytes + DIR_SLOT_BYTES + suffix_nibbles.div_ceil(2) + val_len
        } else {
            let count = self.entries.len() + 1;
            let prefix_bytes = new_prefix_len.div_ceil(2);
            let mut total = ORDINARY_HEADER_LEN + prefix_bytes + count * DIR_SLOT_BYTES;
            for (k, v) in &self.entries {
                total += (k.path.len() - new_prefix_len).div_ceil(2) + v.len();
            }
            total += (key.path.len() - new_prefix_len).div_ceil(2) + val_len;
            total
        }
    }

    fn push(&mut self, key: DbKey, val: Vec<u8>, projected_bytes: usize) {
        let prev_prefix = self.prefix_len;
        let was_empty = self.entries.is_empty();
        let was_columnar_active = self.col_eligible && self.entries.len() >= 2;
        if was_empty {
            self.prefix_len = key.path.len();
        } else {
            self.prefix_len = self.entries[0].0.path.common_prefix_len(&key.path);
        }
        if self.col_eligible {
            let valid_row = key.tag == KeyTag::FlatStorage
                && key.path.len() == 128
                && (9..=40).contains(&val.len())
                && val[8] != 0;
            if !valid_row {
                self.col_eligible = false;
            } else {
                let owner: [u8; 32] = key.path.packed_bytes()[0..32].try_into().unwrap();
                let sgen = u64::from_le_bytes(val[0..8].try_into().unwrap());
                let payload = &val[8..];
                let plen = payload.len();
                if was_empty {
                    self.col_owner = owner;
                    self.col_sgen = sgen;
                    self.col_fixed_val_len = Some(plen as u8);
                    self.col_raw_val_total = plen;
                    self.col_var_val_total = columnar_var_val_encoded_len(payload);
                } else if owner == self.col_owner && sgen == self.col_sgen {
                    if self.col_fixed_val_len != Some(plen as u8) {
                        self.col_fixed_val_len = None;
                    }
                    self.col_raw_val_total += plen;
                    self.col_var_val_total += columnar_var_val_encoded_len(payload);
                } else {
                    self.col_eligible = false;
                }
            }
        }
        self.entries.push((key, val));
        self.encoded_bytes = projected_bytes;
        if self.compact_v5 {
            if key.tag == KeyTag::StateMerkleAnchor {
                if self.v5_pending_exact {
                    let prev_still_future = self.v5_pending_cursor
                        < self.v5_pending_singletons.len()
                        && self.v5_pending_singletons.last().is_some_and(|(k, ..)| {
                            DbKey::flat_account(AccountHash(H256(*k))) > key
                        });
                    if prev_still_future {
                        self.v5_pending_exact = false;
                        self.v5_pending_singletons.clear();
                        self.v5_pending_cursor = 0;
                    } else {
                        self.v5_pending_cursor = 0;
                        let anchor_val = self.entries.last().unwrap().1.as_slice();
                        if !extract_state_anchor_single_leaves(
                            key,
                            anchor_val,
                            &mut self.v5_pending_singletons,
                        ) {
                            self.v5_pending_exact = false;
                        }
                    }
                }
            } else if key.tag == KeyTag::FlatAccount
                && self.v5_pending_exact
                && self.v5_pending_cursor < self.v5_pending_singletons.len()
            {
                let acct: [u8; 32] = key.path.packed_bytes()[0..32].try_into().unwrap();
                while self.v5_pending_cursor < self.v5_pending_singletons.len()
                    && self.v5_pending_singletons[self.v5_pending_cursor].0 <= acct
                {
                    self.v5_pending_cursor += 1;
                }
            }
            if !self.col_eligible {
                if was_empty || was_columnar_active || self.prefix_len != prev_prefix {
                    self.rebuild_v5_dict_state();
                } else if self.prefix_len <= 60 {
                    if matches!(key.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                        let acct: [u8; 32] = key.path.packed_bytes()[0..32].try_into().unwrap();
                        if self.v5_cur_acct == Some(acct) {
                            self.v5_cur_run_len += 1;
                            if !self.v5_cur_run_used_dict
                                && self.v5_cur_run_len == 2
                                && self.v5_owner_count < 255
                                && self.v5_last_dict_acct != Some(acct)
                            {
                                self.v5_owner_count += 1;
                                self.v5_last_dict_acct = Some(acct);
                                self.v5_cur_run_used_dict = true;
                            }
                        } else {
                            self.v5_cur_acct = Some(acct);
                            self.v5_cur_run_len = 1;
                            self.v5_cur_run_first_tag = key.tag as u8;
                            self.v5_cur_run_used_dict = false;
                        }
                    } else {
                        self.v5_cur_acct = None;
                        self.v5_cur_run_len = 0;
                        self.v5_cur_run_used_dict = false;
                    }
                }
            }
            debug_assert_eq!(
                self.encoded_bytes,
                encoded_data_page_bytes_with_flags(
                    true,
                    self.columnar_v6,
                    self.entries.len(),
                    |i| (self.entries[i].0, self.entries[i].1.as_slice()),
                )
            );
        }
    }

    fn take(&mut self) -> Vec<(DbKey, Vec<u8>)> {
        self.prefix_len = 0;
        self.encoded_bytes = ORDINARY_HEADER_LEN;
        self.col_eligible = self.columnar_v6;
        self.col_owner = [0u8; 32];
        self.col_sgen = 0;
        self.col_fixed_val_len = None;
        self.col_raw_val_total = 0;
        self.col_var_val_total = 0;
        self.v5_owner_count = 0;
        self.v5_last_dict_acct = None;
        self.v5_cur_acct = None;
        self.v5_cur_run_len = 0;
        self.v5_cur_run_first_tag = 0;
        self.v5_cur_run_used_dict = false;
        self.v5_pending_singletons.clear();
        self.v5_pending_cursor = 0;
        self.v5_pending_exact = true;
        std::mem::take(&mut self.entries)
    }
}

/// Open level-`L` (`L >= 1`) branch accumulator with 1-page lookbehind support.
struct BranchLevel {
    level: u8,
    /// Previous completed branch waiting only in case the final branch at EOF needs rebalancing.
    pending_prev: Option<Vec<ChildSummary>>,
    /// Currently filling branch children (`children[0]` is leftmost, `children[1..]` have fences).
    current: Vec<ChildSummary>,
    /// Precomputed fences for `current[1..]`.
    current_fences: Vec<DbKey>,
    prefix_len: usize,
    encoded_bytes: usize,
    /// Whether any branch at this level has already been emitted to `level + 1`.
    emitted_any: bool,
    compact_v3: bool,
}

impl BranchLevel {
    fn new(level: u8, compact_v3: bool) -> Self {
        Self {
            level,
            pending_prev: None,
            current: Vec::with_capacity(if compact_v3 { 208 } else { 160 }),
            current_fences: Vec::with_capacity(if compact_v3 { 208 } else { 160 }),
            prefix_len: 0,
            encoded_bytes: ORDINARY_HEADER_LEN,
            emitted_any: false,
            compact_v3,
        }
    }

    /// Exact encoded byte size of `current` if `child` were appended.
    fn projected_bytes_with(&self, child: ChildSummary) -> (usize, Option<DbKey>) {
        if self.current.is_empty() {
            return (ORDINARY_HEADER_LEN, None);
        }
        let (slot_bytes, ref_bytes) = if self.compact_v3 {
            (BRANCH_V3_SLOT_BYTES, PAGE_REF_48_BYTES)
        } else {
            (DIR_SLOT_BYTES, 16)
        };
        let prev_max = self.current.last().unwrap().max_key;
        let fence = DbKey::shortest_fence(&prev_max, &child.min_key);
        if self.current_fences.is_empty() {
            let bytes = ORDINARY_HEADER_LEN + fence.path.packed_len() + slot_bytes + ref_bytes;
            return (bytes, Some(fence));
        }
        let first_fence_path = self.current_fences[0].path;
        let new_prefix_len = first_fence_path.common_prefix_len(&fence.path);
        if new_prefix_len == self.prefix_len {
            let suffix_nibbles = fence.path.len() - new_prefix_len;
            let bytes = self.encoded_bytes + slot_bytes + suffix_nibbles.div_ceil(2) + ref_bytes;
            (bytes, Some(fence))
        } else {
            let count = self.current_fences.len() + 1;
            let prefix_bytes = new_prefix_len.div_ceil(2);
            let mut total = ORDINARY_HEADER_LEN + prefix_bytes + count * slot_bytes;
            for f in &self.current_fences {
                total += (f.path.len() - new_prefix_len).div_ceil(2) + ref_bytes;
            }
            total += (fence.path.len() - new_prefix_len).div_ceil(2) + ref_bytes;
            (total, Some(fence))
        }
    }

    fn push_current(&mut self, child: ChildSummary, fence_opt: Option<DbKey>, projected_bytes: usize) {
        if let Some(fence) = fence_opt {
            if self.current_fences.is_empty() {
                self.prefix_len = fence.path.len();
            } else {
                self.prefix_len = self.current_fences[0].path.common_prefix_len(&fence.path);
            }
            self.current_fences.push(fence);
        }
        self.current.push(child);
        self.encoded_bytes = projected_bytes;
    }

    fn take_current(&mut self) -> Vec<ChildSummary> {
        self.current_fences.clear();
        self.prefix_len = 0;
        self.encoded_bytes = ORDINARY_HEADER_LEN;
        std::mem::take(&mut self.current)
    }
}

/// PageId allocator shared either within one thread (`Local`) or across parallel shard workers
/// (`Atomic` / `AtomicTracked`).
enum PageIdAllocator<'a> {
    Local(Rc<Cell<PageId>>),
    Atomic(&'a AtomicU64),
    /// Takes pages that are free again from the function, if it has enough in a row, before new ones.
    AtomicTracked(
        &'a AtomicU64,
        &'a dyn Fn(u64) -> Option<PageId>,
        Rc<RefCell<Vec<FreeExtent>>>,
    ),
}

/// Cuts `count` pages in a row off the smallest free extent that has as many.
pub(crate) fn take_free_run(free: &mut Vec<FreeExtent>, count: u64) -> Option<PageId> {
    let (idx, _) = free
        .iter()
        .enumerate()
        .filter(|(_, extent)| extent.page_count >= count)
        .min_by_key(|(_, extent)| extent.page_count)?;
    let extent = &mut free[idx];
    let first = extent.first_id;
    extent.first_id += count;
    extent.page_count -= count;
    if extent.page_count == 0 {
        free.swap_remove(idx);
    }
    Some(first)
}

impl PageIdAllocator<'_> {
    #[inline]
    fn alloc_range(&self, count: u64) -> PageId {
        match self {
            Self::Local(cell) => {
                let base = cell.get();
                cell.set(base + count);
                base
            }
            Self::Atomic(atom) => atom.fetch_add(count, Ordering::Relaxed),
            Self::AtomicTracked(atom, reuse, log) => {
                let base =
                    reuse(count).unwrap_or_else(|| atom.fetch_add(count, Ordering::Relaxed));
                if count > 0 {
                    let mut guard = log.borrow_mut();
                    if let Some(last) = guard.last_mut()
                        && last.first_id + last.page_count == base
                    {
                        last.page_count += count;
                    } else {
                        guard.push(FreeExtent {
                            first_id: base,
                            page_count: count,
                            death_generation: 0,
                        });
                    }
                }
                base
            }
        }
    }

    #[inline]
    fn alloc_one(&self) -> PageId {
        self.alloc_range(1)
    }

    #[inline]
    fn current(&self) -> PageId {
        match self {
            Self::Local(cell) => cell.get(),
            Self::Atomic(atom) | Self::AtomicTracked(atom, ..) => atom.load(Ordering::Acquire),
        }
    }
}

/// Streaming bottom-up B+ tree builder writing batched 4 KiB pages directly to a `PageStore`.
struct StreamingTreeBuilder<'a> {
    store: &'a dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    leaf_target_bytes: usize,
    branch_target_bytes: usize,
    write_batch_pages: usize,
    compact_v3: bool,
    compact_v5: bool,
    columnar_v6: bool,
    colocate_v6: bool,
    allow_v6_markers: bool,
    /// When set by internal `V6BoundedBulkRecordStream`-fed shard builders, skips redundant full
    /// `SubtreeSummary` re-decoding of freshly self-encoded anchor payloads while still checking
    /// storage-generation headers and ownership (full decode remains asserted in debug builds).
    skip_anchor_payload_redecode: bool,
    skip_storage_owner_check: bool,
    batch_leaves: bool,

    next_id: PageIdAllocator<'a>,
    write_buf: Vec<(PageId, AlignedPage)>,
    /// Fixed-size pre-encoded 4 KiB leaves awaiting contiguous PageId reservation & patch
    /// (`(encoded_page, min_key, max_key)`), strictly bounding RAM to 4 KiB per buffered leaf.
    pending_leaves: Vec<(AlignedPage, DbKey, DbKey)>,

    last_key: Option<DbKey>,
    /// Most recent `FlatAccount` owner seen in sorted `(path, tag)` order:
    /// `(account_hash, storage_generation, storage_root)`.
    /// Because `FlatAccount(A)` (`tag = 1`) immediately precedes `StorageNode(A, q)` (`tag = 2`)
    /// and `FlatStorage(A, S)` (`tag = 3`), tracking this single owner verifies storage ownership,
    /// incarnation tokens, and storage-root node hashes in `O(1)` memory.
    current_owner: Option<(AccountHash, u64, H256)>,
    leaf_pending_prev: Option<Vec<(DbKey, Vec<u8>)>>,
    leaf_current: LeafBuffer,
    leaf_emitted_any: bool,

    branches: Vec<BranchLevel>,

    // Telemetry accumulators
    entries: u64,
    leaf_pages: u64,
    branch_pages: u64,
    leaf_used_bytes: u64,
    branch_used_bytes: u64,
    logical_bytes: u64,
}

impl<'a> StreamingTreeBuilder<'a> {
    fn new(
        store: &'a dyn PageStore,
        generation: u64,
        expected_state_root: H256,
        config: BulkConfig,
        compact_v3: bool,
    ) -> Result<Self, BulkError> {
        Self::new_with_shared_id(
            store,
            generation,
            expected_state_root,
            config,
            compact_v3,
            false,
            Rc::new(Cell::new(2)),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_shared_id(
        store: &'a dyn PageStore,
        generation: u64,
        expected_state_root: H256,
        config: BulkConfig,
        compact_v3: bool,
        compact_v5: bool,
        next_id: Rc<Cell<PageId>>,
        skip_storage_owner_check: bool,
    ) -> Result<Self, BulkError> {
        Self::new_with_allocator(
            store,
            generation,
            expected_state_root,
            config,
            compact_v3,
            compact_v5,
            PageIdAllocator::Local(next_id),
            skip_storage_owner_check,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_allocator(
        store: &'a dyn PageStore,
        generation: u64,
        expected_state_root: H256,
        config: BulkConfig,
        compact_v3: bool,
        compact_v5: bool,
        next_id: PageIdAllocator<'a>,
        skip_storage_owner_check: bool,
        batch_leaves: bool,
    ) -> Result<Self, BulkError> {
        let (leaf_target_bytes, branch_target_bytes, write_batch_pages) = config.validate()?;
        Ok(Self {
            store,
            generation,
            expected_state_root,
            leaf_target_bytes,
            branch_target_bytes,
            write_batch_pages,
            compact_v3,
            compact_v5,
            columnar_v6: false,
            colocate_v6: false,
            allow_v6_markers: false,
            skip_anchor_payload_redecode: false,
            skip_storage_owner_check,
            batch_leaves,
            next_id,
            write_buf: Vec::with_capacity(write_batch_pages),
            pending_leaves: if batch_leaves {
                Vec::with_capacity(write_batch_pages)
            } else {
                Vec::new()
            },
            last_key: None,
            current_owner: None,
            leaf_pending_prev: None,
            leaf_current: LeafBuffer::new(compact_v5),
            leaf_emitted_any: false,
            branches: Vec::new(),
            entries: 0,
            leaf_pages: 0,
            branch_pages: 0,
            leaf_used_bytes: 0,
            branch_used_bytes: 0,
            logical_bytes: 0,
        })
    }

    fn alloc_ref(&mut self) -> PageRef {
        let id = self.next_id.alloc_one();
        PageRef::new(id, self.generation)
    }

    fn enqueue_page(&mut self, id: PageId, page: AlignedPage) -> Result<(), BulkError> {
        self.write_buf.push((id, page));
        if self.write_buf.len() >= self.write_batch_pages {
            self.flush_writes()?;
        }
        Ok(())
    }

    fn flush_writes(&mut self) -> Result<(), BulkError> {
        if self.write_buf.is_empty() {
            return Ok(());
        }
        let max_end = self
            .write_buf
            .iter()
            .map(|(id, _)| id.saturating_add(1))
            .max()
            .unwrap_or(0);
        self.store.ensure_len(max_end)?;
        let batch: Vec<WritePage<'_>> = self
            .write_buf
            .iter()
            .map(|(id, page)| WritePage { id: *id, data: page })
            .collect();
        self.store.write_pages(&batch)?;
        self.write_buf.clear();
        Ok(())
    }

    /// Encode a finalized leaf immediately into a fixed 4 KiB `AlignedPage` (dropping the decoded
    /// entry vectors so buffered RAM stays strictly `4 KiB / page`), and flush once `pending_leaves`
    /// reaches `write_batch_pages`.
    fn buffer_finalized_leaf(&mut self, entries: &[(DbKey, Vec<u8>)]) -> Result<(), BulkError> {
        let placeholder = PageRef::new(crate::alloc::FIRST_ORDINARY_PAGE_ID, self.generation);
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let page = encode_data_page_with_flags(
            self.compact_v5,
            self.columnar_v6,
            false,
            placeholder,
            &slices,
        )?;
        let used = used_bytes_of_page(&page);
        self.leaf_pages += 1;
        self.leaf_used_bytes += used as u64;
        let min_key = entries.first().expect("non-empty leaf").0;
        let max_key = entries.last().expect("non-empty leaf").0;
        self.pending_leaves.push((page, min_key, max_key));
        if self.pending_leaves.len() >= self.write_batch_pages {
            self.flush_pending_leaves()?;
        }
        Ok(())
    }

    /// Atomically reserve one exact contiguous `[base_id, base_id + n)` PageId range for all
    /// pre-encoded leaves in `pending_leaves`, patch their `own_ref` + CRC32C in place,
    /// write/coalesce them to `store`, and push their `ChildSummary` descriptors upward into
    /// `branches[0]`.
    fn flush_pending_leaves(&mut self) -> Result<(), BulkError> {
        if self.pending_leaves.is_empty() {
            return Ok(());
        }
        let mut leaves = std::mem::take(&mut self.pending_leaves);
        let count = leaves.len() as u64;
        let base_id = self.next_id.alloc_range(count);
        let mut summaries = Vec::with_capacity(leaves.len());
        for (i, (page, min_key, max_key)) in leaves.iter_mut().enumerate() {
            let own_ref = PageRef::new(base_id + i as u64, self.generation);
            patch_ordinary_page_ref(page, own_ref);
            summaries.push(ChildSummary {
                page_ref: own_ref,
                min_key: *min_key,
                max_key: *max_key,
            });
        }

        if leaves.len() >= self.write_batch_pages {
            self.store.ensure_len(base_id + count)?;
            let batch: Vec<WritePage<'_>> = leaves
                .iter()
                .enumerate()
                .map(|(i, (page, _, _))| WritePage {
                    id: base_id + i as u64,
                    data: page,
                })
                .collect();
            self.store.write_pages(&batch)?;
            leaves.clear();
        } else {
            if self.write_buf.len() + leaves.len() > self.write_batch_pages {
                self.flush_writes()?;
            }
            for (i, (page, _, _)) in leaves.drain(..).enumerate() {
                self.write_buf.push((base_id + i as u64, page));
            }
            if self.write_buf.len() >= self.write_batch_pages {
                self.flush_writes()?;
            }
        }
        // Preserve the preallocated vector capacity so subsequent pushes never double past
        // `write_batch_pages`.
        self.pending_leaves = leaves;

        for summary in summaries {
            self.push_to_branch(0, summary)?;
        }
        Ok(())
    }

    fn push(&mut self, key: DbKey, value: Vec<u8>) -> Result<(), BulkError> {
        key.validate_data_key()?;
        if let Some(prev) = self.last_key
            && key <= prev
        {
            return Err(BulkError::KeysNotStrictlyIncreasing {
                prev: Box::new(prev),
                got: Box::new(key),
            });
        }
        let single_needed =
            encoded_data_page_bytes_for_format(self.compact_v5, 1, |_| (key, value.as_slice()));
        if single_needed > PAGE_SIZE {
            return Err(BulkError::EntryTooLarge {
                key: Box::new(key),
                needed: single_needed,
            });
        }
        self.validate_row_value(&key, &value)?;
        self.last_key = Some(key);
        self.entries += 1;
        self.logical_bytes += (key.path.packed_len() + 1 + value.len()) as u64;

        let projected = self.leaf_current.projected_bytes_with(key, &value);
        // Format v6 nibble-boundary-aware bulk flush: before inserting a co-located leaf-split
        // anchor into a >=84%-full `DataV5` leaf page (or stranding a `StorageMerkleAnchor` at the
        // tail of a pure columnar storage leaf with < 1 storage row of room remaining), seal the
        // previous page so the anchor and its flat rows start together on the same 4 KiB page!
        let v6_anchor_flush = self.colocate_v6
            && !self.leaf_current.is_empty()
            && ((self.leaf_current.encoded_bytes >= 3450
                && (key.tag == KeyTag::StateMerkleAnchor
                    || (key.tag == KeyTag::StorageMerkleAnchor && key.path.len() > 64)))
                || (self.leaf_current.col_eligible
                    && key.tag == KeyTag::StorageMerkleAnchor
                    && key.path.len() > 64
                    && projected.saturating_add(48) > self.leaf_target_bytes));
        let keep_sole_owner_pair = self.colocate_v6
            && self.leaf_current.entries.len() == 1
            && is_colocated_owner_anchor_pair(&self.leaf_current.entries[0].0, &key)
            && projected <= PAGE_SIZE;
        if (!keep_sole_owner_pair && !self.leaf_current.is_empty() && projected > self.leaf_target_bytes)
            || v6_anchor_flush
        {
            // Codex Astra P2 #1: Keep `(FlatAccount(acct), D=0 StorageMerkleAnchor(acct))` as an
            // indivisible packing unit so co-located root anchors always share the owner's 4 KiB page!
            let carried_owner = if self.colocate_v6
                && self.leaf_current.entries.len() > 1
                && self
                    .leaf_current
                    .entries
                    .last()
                    .is_some_and(|(pk, _)| is_colocated_owner_anchor_pair(pk, &key))
            {
                let (pk, pv) = self.leaf_current.entries.last().unwrap();
                let pair_bytes = data_entries_encoded_bytes(
                    &[(*pk, pv.clone()), (key, value.clone())],
                    self.compact_v5,
                    self.columnar_v6,
                );
                if pair_bytes <= PAGE_SIZE {
                    self.leaf_current.entries.pop()
                } else {
                    None
                }
            } else {
                None
            };
            // Seal `leaf_current`. If we already had a `leaf_pending_prev`, emit or batch it now!
            let sealed = self.leaf_current.take();
            if let Some(prev) = self.leaf_pending_prev.replace(sealed) {
                self.leaf_emitted_any = true;
                if self.batch_leaves {
                    self.buffer_finalized_leaf(&prev)?;
                } else {
                    let summary = self.emit_leaf_page(&prev)?;
                    self.push_to_branch(0, summary)?;
                }
            }
            if let Some((ok, ov)) = carried_owner {
                let owner_proj = self.leaf_current.projected_bytes_with(ok, &ov);
                self.leaf_current.push(ok, ov, owner_proj);
            }
            let fresh_projected = self.leaf_current.projected_bytes_with(key, &value);
            self.leaf_current.push(key, value, fresh_projected);
        } else {
            self.leaf_current.push(key, value, projected);
        }
        Ok(())
    }

    fn validate_row_value(&mut self, key: &DbKey, value: &[u8]) -> Result<(), BulkError> {
        match key.tag {
            KeyTag::StateNode => {
                let node = NodeValue::decode(value)?;
                if key.path.is_empty() && node.hash != self.expected_state_root {
                    return Err(BulkError::StateRootMismatch {
                        expected: self.expected_state_root,
                        actual: node.hash,
                    });
                }
            }
            KeyTag::FlatAccount => {
                let (row, _) = FlatAccountRow::decode_for_format(value, self.colocate_v6)?;
                let acct = AccountHash(key.path.prefix_h256().expect("validated 64-nibble account"));
                self.current_owner = Some((acct, row.storage_generation, row.account.storage_root));
            }
            KeyTag::StorageNode => {
                let row = StorageNodeRow::decode(value)?;
                let acct = AccountHash(key.path.prefix_h256().expect("validated storage node owner"));
                match self.current_owner {
                    Some((owner, owner_gen, owner_root)) if owner == acct => {
                        if row.storage_generation != owner_gen {
                            return Err(BulkError::StorageGenerationMismatch {
                                account: acct,
                                owner_gen,
                                row_gen: row.storage_generation,
                            });
                        }
                        if key.path.len() == 64 && row.node.hash != owner_root {
                            return Err(BulkError::StorageRootMismatch {
                                account: acct,
                                expected: owner_root,
                                actual: row.node.hash,
                            });
                        }
                    }
                    _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                }
            }
            KeyTag::FlatStorage => {
                let row = FlatStorageRow::decode(value)?;
                let acct = AccountHash(key.path.prefix_h256().expect("validated storage slot owner"));
                match self.current_owner {
                    Some((owner, owner_gen, _)) if owner == acct => {
                        if row.storage_generation != owner_gen {
                            return Err(BulkError::StorageGenerationMismatch {
                                account: acct,
                                owner_gen,
                                row_gen: row.storage_generation,
                            });
                        }
                    }
                    _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                }
            }
            KeyTag::StateMerkleAnchor => {
                if self.skip_anchor_payload_redecode {
                    if value.is_empty() {
                        return Err(BulkError::Codec(CodecError::Truncated {
                            expected: 1,
                            actual: 0,
                        }));
                    }
                    debug_assert!(
                        crate::merkle_v2::SubtreeSummary::decode_for_format(
                            value,
                            self.allow_v6_markers,
                        )
                        .is_ok()
                    );
                } else {
                    let _ = crate::merkle_v2::SubtreeSummary::decode_for_format(
                        value,
                        self.allow_v6_markers,
                    )?;
                }
            }
            KeyTag::StorageMerkleAnchor => {
                let row_gen = if self.skip_anchor_payload_redecode {
                    let g = crate::merkle_v2::SubtreeSummary::decode_storage_generation(value)?;
                    debug_assert!(
                        crate::merkle_v2::SubtreeSummary::decode_storage_for_format(
                            value,
                            self.allow_v6_markers,
                        )
                        .is_ok()
                    );
                    g
                } else {
                    crate::merkle_v2::SubtreeSummary::decode_storage_for_format(
                        value,
                        self.allow_v6_markers,
                    )?
                    .0
                };
                if !self.skip_storage_owner_check {
                    let acct = AccountHash(
                        key.path
                            .prefix_h256()
                            .expect("validated storage anchor owner"),
                    );
                    match self.current_owner {
                        Some((owner, owner_gen, _)) if owner == acct => {
                            if row_gen != owner_gen {
                                return Err(BulkError::StorageGenerationMismatch {
                                    account: acct,
                                    owner_gen,
                                    row_gen,
                                });
                            }
                        }
                        _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_leaf_page(&mut self, entries: &[(DbKey, Vec<u8>)]) -> Result<ChildSummary, BulkError> {
        let own_ref = self.alloc_ref();
        let slices: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let page = encode_data_page_with_flags(
            self.compact_v5,
            self.columnar_v6,
            false,
            own_ref,
            &slices,
        )?;
        let used = used_bytes_of_page(&page);
        self.leaf_pages += 1;
        self.leaf_used_bytes += used as u64;
        self.enqueue_page(own_ref.id, page)?;

        let min_key = entries.first().expect("non-empty leaf").0;
        let max_key = entries.last().expect("non-empty leaf").0;
        Ok(ChildSummary {
            page_ref: own_ref,
            min_key,
            max_key,
        })
    }

    fn push_to_branch(&mut self, branch_idx: usize, child: ChildSummary) -> Result<(), BulkError> {
        if branch_idx >= 64 {
            return Err(BulkError::MaxHeightExceeded);
        }
        while self.branches.len() <= branch_idx {
            let level = (self.branches.len() + 1) as u8;
            self.branches.push(BranchLevel::new(level, self.compact_v3));
        }

        let (projected, fence_opt) = self.branches[branch_idx].projected_bytes_with(child);
        // Never seal a branch with < 2 children unless impossible (2 children always fit in 4 KiB).
        let can_seal = self.branches[branch_idx].current.len() >= 2;
        if can_seal && projected > self.branch_target_bytes {
            let sealed = self.branches[branch_idx].take_current();
            let to_emit = self.branches[branch_idx].pending_prev.replace(sealed);
            if let Some(prev_children) = to_emit {
                let level = self.branches[branch_idx].level;
                let summary = self.emit_branch_page(level, &prev_children)?;
                self.branches[branch_idx].emitted_any = true;
                self.push_to_branch(branch_idx + 1, summary)?;
            }
            let (fresh_proj, fresh_fence) = self.branches[branch_idx].projected_bytes_with(child);
            self.branches[branch_idx].push_current(child, fresh_fence, fresh_proj);
        } else {
            self.branches[branch_idx].push_current(child, fence_opt, projected);
        }
        Ok(())
    }

    fn emit_branch_page(
        &mut self,
        level: u8,
        children: &[ChildSummary],
    ) -> Result<ChildSummary, BulkError> {
        debug_assert!(!children.is_empty());
        let own_ref = self.alloc_ref();
        let leftmost = children[0].page_ref;
        let mut entries = Vec::with_capacity(children.len().saturating_sub(1));
        for i in 1..children.len() {
            let fence = DbKey::shortest_fence(&children[i - 1].max_key, &children[i].min_key);
            entries.push((fence, children[i].page_ref));
        }
        let page =
            encode_branch_page_for_format(self.compact_v3, level, own_ref, leftmost, &entries)?;
        let used = used_bytes_of_page(&page);
        self.branch_pages += 1;
        self.branch_used_bytes += used as u64;
        self.enqueue_page(own_ref.id, page)?;

        Ok(ChildSummary {
            page_ref: own_ref,
            min_key: children.first().unwrap().min_key,
            max_key: children.last().unwrap().max_key,
        })
    }

    /// Finalize the currently buffered leaf/branch levels into a single subtree `(root_ref, tree_level)`
    /// and reset per-subtree buffers while preserving global `next_id`, `write_buf`, and telemetry
    /// (used both by `finish()` and per-bucket in Format v3 `bulk_load_v3_into_store`!).
    fn finish_subtree(&mut self) -> Result<Option<(PageRef, u8)>, BulkError> {
        if self.leaf_current.is_empty() && self.leaf_pending_prev.is_none() && !self.leaf_emitted_any
        {
            return Ok(None);
        }
        let cur_leaf = self.leaf_current.take();
        let emitted_any = self.leaf_emitted_any;
        self.leaf_emitted_any = false;
        let maybe_root = match (emitted_any, self.leaf_pending_prev.take()) {
            (false, None) => {
                debug_assert!(self.pending_leaves.is_empty());
                let summary = self.emit_leaf_page(&cur_leaf)?;
                Some((summary.page_ref, 0u8))
            }
            (emitted_any, Some(prev_leaf)) => {
                let mut combined = prev_leaf;
                combined.extend(cur_leaf);
                let combined_bytes =
                    data_entries_encoded_bytes(&combined, self.compact_v5, self.columnar_v6);
                if combined_bytes <= PAGE_SIZE {
                    if !emitted_any {
                        debug_assert!(self.pending_leaves.is_empty());
                        let summary = self.emit_leaf_page(&combined)?;
                        Some((summary.page_ref, 0u8))
                    } else if self.batch_leaves {
                        self.buffer_finalized_leaf(&combined)?;
                        self.flush_pending_leaves()?;
                        None
                    } else {
                        let summary = self.emit_leaf_page(&combined)?;
                        self.push_to_branch(0, summary)?;
                        None
                    }
                } else {
                    let split = choose_balanced_leaf_split(
                        &combined,
                        self.compact_v5,
                        self.columnar_v6,
                        self.colocate_v6,
                    )?;
                    if self.batch_leaves {
                        self.buffer_finalized_leaf(&combined[..split])?;
                        self.buffer_finalized_leaf(&combined[split..])?;
                        self.flush_pending_leaves()?;
                    } else {
                        let left_summary = self.emit_leaf_page(&combined[..split])?;
                        let right_summary = self.emit_leaf_page(&combined[split..])?;
                        self.push_to_branch(0, left_summary)?;
                        self.push_to_branch(0, right_summary)?;
                    }
                    None
                }
            }
            (true, None) => {
                if self.batch_leaves {
                    self.buffer_finalized_leaf(&cur_leaf)?;
                    self.flush_pending_leaves()?;
                } else {
                    let summary = self.emit_leaf_page(&cur_leaf)?;
                    self.push_to_branch(0, summary)?;
                }
                None
            }
        };

        let result = if let Some((root, lvl)) = maybe_root {
            (root, lvl)
        } else {
            let mut idx = 0usize;
            loop {
                let level = self.branches[idx].level;
                let emitted_any = self.branches[idx].emitted_any;
                let prev_opt = self.branches[idx].pending_prev.take();
                let cur = self.branches[idx].take_current();

                match (emitted_any, prev_opt) {
                    (false, None) => {
                        debug_assert!(cur.len() >= 2, "root branch must have >= 2 children");
                        let summary = self.emit_branch_page(level, &cur)?;
                        break (summary.page_ref, level);
                    }
                    (emitted, Some(mut prev)) => {
                        prev.extend(cur);
                        let combined_bytes = branch_children_encoded_bytes(&prev, self.compact_v3);
                        if combined_bytes <= PAGE_SIZE {
                            let summary = self.emit_branch_page(level, &prev)?;
                            if !emitted {
                                break (summary.page_ref, level);
                            }
                            self.push_to_branch(idx + 1, summary)?;
                        } else {
                            let split = choose_balanced_branch_split(&prev, self.compact_v3)?;
                            let left_summary = self.emit_branch_page(level, &prev[..split])?;
                            let right_summary = self.emit_branch_page(level, &prev[split..])?;
                            self.push_to_branch(idx + 1, left_summary)?;
                            self.push_to_branch(idx + 1, right_summary)?;
                        }
                    }
                    (true, None) => {
                        debug_assert!(cur.len() >= 2);
                        let summary = self.emit_branch_page(level, &cur)?;
                        self.push_to_branch(idx + 1, summary)?;
                    }
                }
                idx += 1;
            }
        };
        self.branches.clear();
        Ok(Some(result))
    }

    fn finish(mut self, start: Instant) -> Result<BulkBuildOutput, BulkError> {
        // Case 0: Empty database -> require EMPTY_TRIE_HASH and write single empty level-0 DataPage.
        if self.entries == 0 {
            if self.expected_state_root != EMPTY_TRIE_HASH {
                return Err(BulkError::NonEmptyRootForEmptyImport(
                    self.expected_state_root,
                ));
            }
            let own_ref = self.alloc_ref();
            let page = encode_data_page_for_format(self.compact_v5, own_ref, &[])?;
            self.leaf_pages = 1;
            self.leaf_used_bytes = ORDINARY_HEADER_LEN as u64;
            self.enqueue_page(own_ref.id, page)?;
            self.flush_writes()?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(BulkBuildOutput {
                physical_root: own_ref,
                next_id: self.next_id.current(),
                stats: BulkLoadStats {
                    entries: 0,
                    leaf_pages: 1,
                    branch_pages: 0,
                    total_pages: 1,
                    tree_height: 1,
                    logical_bytes: 0,
                    physical_bytes: PAGE_SIZE as u64,
                    leaf_fill_factor: ORDINARY_HEADER_LEN as f64 / PAGE_SIZE as f64,
                    branch_fill_factor: 0.0,
                    avg_fill_factor: ORDINARY_HEADER_LEN as f64 / PAGE_SIZE as f64,
                    elapsed_ms,
                    rows_per_sec: 0.0,
                },
            });
        }

        let (physical_root, root_level) = self
            .finish_subtree()?
            .expect("non-empty builder produces root");
        let tree_height = root_level + 1;
        self.finish_stats(physical_root, tree_height, start)
    }

    fn finish_stats(
        mut self,
        physical_root: PageRef,
        tree_height: u8,
        start: Instant,
    ) -> Result<BulkBuildOutput, BulkError> {
        self.flush_writes()?;

        let elapsed_s = start.elapsed().as_secs_f64();
        let total_pages = self.leaf_pages + self.branch_pages;
        let physical_bytes = total_pages * PAGE_SIZE as u64;
        let leaf_fill_factor = if self.leaf_pages > 0 {
            self.leaf_used_bytes as f64 / (self.leaf_pages as f64 * PAGE_SIZE as f64)
        } else {
            0.0
        };
        let branch_fill_factor = if self.branch_pages > 0 {
            self.branch_used_bytes as f64 / (self.branch_pages as f64 * PAGE_SIZE as f64)
        } else {
            0.0
        };
        let avg_fill_factor = if total_pages > 0 {
            (self.leaf_used_bytes + self.branch_used_bytes) as f64 / physical_bytes as f64
        } else {
            0.0
        };
        let rows_per_sec = if elapsed_s > 0.0 {
            self.entries as f64 / elapsed_s
        } else {
            0.0
        };

        Ok(BulkBuildOutput {
            physical_root,
            next_id: self.next_id.current(),
            stats: BulkLoadStats {
                entries: self.entries,
                leaf_pages: self.leaf_pages,
                branch_pages: self.branch_pages,
                total_pages,
                tree_height,
                logical_bytes: self.logical_bytes,
                physical_bytes,
                leaf_fill_factor,
                branch_fill_factor,
                avg_fill_factor,
                elapsed_ms: elapsed_s * 1000.0,
                rows_per_sec,
            },
        })
    }
}

/// Stream a strictly sorted `(DbKey, Vec<u8>)` iterator directly into `store` as dense 4 KiB
/// CoW B+ tree pages (Format v1 / v2). Returns the physical root, `next_id`, and telemetry.
pub(crate) fn bulk_load_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    iter: I,
) -> Result<BulkBuildOutput, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>), E>>,
    BulkError: From<E>,
{
    let start = Instant::now();
    let mut builder =
        StreamingTreeBuilder::new(store, generation, expected_state_root, config, false)?;
    for item in iter {
        let (k, v) = item?;
        builder.push(k, v)?;
    }
    builder.finish(start)
}

/// Stream a strictly sorted Format v3 `(DbKey, Vec<u8>)` iterator directly into `store` as
/// `256` independent compact `BranchV3` (`4 B` slot + `12 B` `PageRef48`) subtrees capped by a
/// single Paprika-inspired `256`-way `FanOutPage` root in `O(height)` RAM (~2–4 MiB)!
pub(crate) fn bulk_load_v3_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    iter: I,
) -> Result<BulkBuildOutput, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>), E>>,
    BulkError: From<E>,
{
    let start = Instant::now();
    let mut builder =
        StreamingTreeBuilder::new(store, generation, expected_state_root, config, true)?;
    let mut fanout = FanOutPage::empty(PageRef::NULL);
    let mut cur_bucket: Option<u8> = None;

    for item in iter {
        let (k, v) = item?;
        let Some(b) = fanout_bucket_for_key(&k) else {
            return Err(BulkError::Page(PageError::InvalidPrefixLen(
                k.path.len() as u8,
            )));
        };
        if let Some(prev_b) = cur_bucket
            && prev_b != b
            && let Some((sub_root, sub_lvl)) = builder.finish_subtree()?
        {
            fanout.children[prev_b as usize] = sub_root;
            fanout.child_levels[prev_b as usize] = sub_lvl;
        }
        cur_bucket = Some(b);
        builder.push(k, v)?;
    }

    if let Some(last_b) = cur_bucket
        && let Some((sub_root, sub_lvl)) = builder.finish_subtree()?
    {
        fanout.children[last_b as usize] = sub_root;
        fanout.child_levels[last_b as usize] = sub_lvl;
    } else if builder.entries == 0 && builder.expected_state_root != EMPTY_TRIE_HASH {
        return Err(BulkError::NonEmptyRootForEmptyImport(
            builder.expected_state_root,
        ));
    }

    let root_ref = builder.alloc_ref();
    fanout.own_ref = root_ref;
    let tree_height = fanout.tree_level() + 1;
    let encoded_root = fanout.encode()?;
    builder.branch_pages += 1;
    builder.branch_used_bytes += FANOUT_USED_BYTES as u64;
    builder.enqueue_page(root_ref.id, encoded_root)?;
    builder.finish_stats(root_ref, tree_height, start)
}

/// Format v4 (`FORMAT_MAJOR_V4 = 4`) and Format v5 (`FORMAT_MAJOR_V5 = 5`) single-pass dual-tree
/// streaming bulk loader: routes pure flat state (`Tag 1 FlatAccount`, `Tag 3 FlatStorage`) into
/// `physical_root` (`256`-way `FanOutPage` + compact `BranchV3`) AND pure compact Merkle anchors
/// (`Tag 4`, `Tag 5`) into dedicated `merkle_root` (`256`-way `FanOutPage` + compact `BranchV3`,
/// `H ~ 3`) sharing one contiguous `PageId` counter in `O(height)` RAM!
///
/// When `compact_v5 == true` (Format v5), leaf pages are encoded as `PageKind::DataV5` with
/// in-page Owner Dictionary, 4-byte slots, 0-byte `gen == 1` elision, and trailing-zero `U256`
/// trimming.
pub(crate) fn bulk_load_v4_dual_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    iter: I,
) -> Result<BulkBuildOutputV4, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>), E>>,
    BulkError: From<E>,
{
    bulk_load_dual_into_store(store, generation, expected_state_root, config, false, iter)
}

/// Format v5 (`FORMAT_MAJOR_V5 = 5`) dual-tree streaming bulk loader (`PageKind::DataV5` leaves).
pub(crate) fn bulk_load_v5_dual_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    iter: I,
) -> Result<BulkBuildOutputV4, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>), E>>,
    BulkError: From<E>,
{
    bulk_load_dual_into_store(store, generation, expected_state_root, config, true, iter)
}

/// Format v6 (`FORMAT_MAJOR_V6 = 6`) dual-tree streaming bulk loader (`PageKind::DataV5` leaves):
/// routes `FlatAccount` (with 2-bit `StorageAnchorLoc`), `FlatStorage`, AND co-located leaf-split
/// `Tag 4`/`Tag 5` anchors (`colocated == true`) into `physical_root` with nibble-boundary-aware
/// leaf flushing, while routing strictly upper `Tag 4`/`Tag 5` anchors (`colocated == false`) into
/// the tiny hyper-dense `merkle_root`.
pub(crate) fn bulk_load_v6_dual_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    iter: I,
) -> Result<BulkBuildOutputV4, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>, bool), E>>,
    BulkError: From<E>,
{
    let start = Instant::now();
    let shared_next_id = Rc::new(Cell::new(2));
    let mut flat_builder = StreamingTreeBuilder::new_with_shared_id(
        store,
        generation,
        expected_state_root,
        config,
        true,
        true,
        Rc::clone(&shared_next_id),
        false,
    )?;
    flat_builder.colocate_v6 = true;
    flat_builder.columnar_v6 = true;
    flat_builder.leaf_current.enable_columnar_v6();
    flat_builder.allow_v6_markers = true;
    let mut merkle_builder = StreamingTreeBuilder::new_with_shared_id(
        store,
        generation,
        EMPTY_TRIE_HASH,
        config,
        true,
        true,
        Rc::clone(&shared_next_id),
        true,
    )?;
    merkle_builder.allow_v6_markers = true;
    let mut flat_fanout = FanOutPage::empty(PageRef::NULL);
    let mut merkle_fanout = FanOutPage::empty(PageRef::NULL);
    let mut flat_bucket: Option<u8> = None;
    let mut merkle_bucket: Option<u8> = None;

    for item in iter {
        let (k, v, colocated) = item?;
        let Some(b) = fanout_bucket_for_key(&k) else {
            return Err(BulkError::Page(PageError::InvalidPrefixLen(
                k.path.len() as u8,
            )));
        };
        let to_merkle =
            matches!(k.tag, KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor) && !colocated;
        if to_merkle {
            if k.tag == KeyTag::StorageMerkleAnchor {
                let row_gen = crate::merkle_v2::SubtreeSummary::decode_storage_generation(&v)?;
                let acct = AccountHash(
                    k.path
                        .prefix_h256()
                        .expect("validated storage anchor owner"),
                );
                match flat_builder.current_owner {
                    Some((owner, owner_gen, _)) if owner == acct => {
                        if row_gen != owner_gen {
                            return Err(BulkError::StorageGenerationMismatch {
                                account: acct,
                                owner_gen,
                                row_gen,
                            });
                        }
                    }
                    _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                }
            }
            if let Some(prev_b) = merkle_bucket
                && prev_b != b
                && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
            {
                merkle_fanout.children[prev_b as usize] = sub_root;
                merkle_fanout.child_levels[prev_b as usize] = sub_lvl;
            }
            merkle_bucket = Some(b);
            merkle_builder.push(k, v)?;
        } else {
            if let Some(prev_b) = flat_bucket
                && prev_b != b
                && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
            {
                flat_fanout.children[prev_b as usize] = sub_root;
                flat_fanout.child_levels[prev_b as usize] = sub_lvl;
            }
            flat_bucket = Some(b);
            flat_builder.push(k, v)?;
        }
    }

    if let Some(last_b) = flat_bucket
        && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
    {
        flat_fanout.children[last_b as usize] = sub_root;
        flat_fanout.child_levels[last_b as usize] = sub_lvl;
    } else if flat_builder.entries == 0 && flat_builder.expected_state_root != EMPTY_TRIE_HASH {
        return Err(BulkError::NonEmptyRootForEmptyImport(
            flat_builder.expected_state_root,
        ));
    }

    if let Some(last_b) = merkle_bucket
        && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
    {
        merkle_fanout.children[last_b as usize] = sub_root;
        merkle_fanout.child_levels[last_b as usize] = sub_lvl;
    }

    let flat_root_ref = flat_builder.alloc_ref();
    flat_fanout.own_ref = flat_root_ref;
    let flat_height = flat_fanout.tree_level() + 1;
    let encoded_flat = flat_fanout.encode()?;
    flat_builder.branch_pages += 1;
    flat_builder.branch_used_bytes += FANOUT_USED_BYTES as u64;
    flat_builder.enqueue_page(flat_root_ref.id, encoded_flat)?;
    flat_builder.flush_writes()?;

    let merkle_root_ref = merkle_builder.alloc_ref();
    merkle_fanout.own_ref = merkle_root_ref;
    let merkle_height = merkle_fanout.tree_level() + 1;
    let encoded_merkle = merkle_fanout.encode()?;
    merkle_builder.branch_pages += 1;
    merkle_builder.branch_used_bytes += FANOUT_USED_BYTES as u64;
    merkle_builder.enqueue_page(merkle_root_ref.id, encoded_merkle)?;
    merkle_builder.flush_writes()?;

    let elapsed_s = start.elapsed().as_secs_f64();
    let entries = flat_builder.entries + merkle_builder.entries;
    let leaf_pages = flat_builder.leaf_pages + merkle_builder.leaf_pages;
    let branch_pages = flat_builder.branch_pages + merkle_builder.branch_pages;
    let leaf_used = flat_builder.leaf_used_bytes + merkle_builder.leaf_used_bytes;
    let branch_used = flat_builder.branch_used_bytes + merkle_builder.branch_used_bytes;
    let total_pages = leaf_pages + branch_pages;
    let leaf_fill_factor = if leaf_pages == 0 {
        0.0
    } else {
        leaf_used as f64 / (leaf_pages as f64 * PAGE_SIZE as f64)
    };
    let branch_fill_factor = if branch_pages == 0 {
        0.0
    } else {
        branch_used as f64 / (branch_pages as f64 * PAGE_SIZE as f64)
    };
    let avg_fill_factor = if total_pages == 0 {
        0.0
    } else {
        (leaf_used + branch_used) as f64 / (total_pages as f64 * PAGE_SIZE as f64)
    };

    Ok(BulkBuildOutputV4 {
        physical_root: flat_root_ref,
        merkle_root: merkle_root_ref,
        next_id: shared_next_id.get(),
        stats: BulkLoadStats {
            entries,
            leaf_pages,
            branch_pages,
            total_pages,
            tree_height: flat_height.max(merkle_height),
            logical_bytes: flat_builder.logical_bytes + merkle_builder.logical_bytes,
            physical_bytes: total_pages * PAGE_SIZE as u64,
            leaf_fill_factor,
            branch_fill_factor,
            avg_fill_factor,
            elapsed_ms: elapsed_s * 1000.0,
            rows_per_sec: if elapsed_s > 0.0 {
                entries as f64 / elapsed_s
            } else {
                0.0
            },
        },
    })
}

/// Build one disjoint first-byte bucket shard `[bucket_lo..=bucket_hi]` of a Format v6 dual-tree
/// database directly into `store`, reserving contiguous leaf PageId batches atomically from
/// `shared_next_id` with zero wasted pages and zero cross-shard locking.
///
/// Returns `Ok(None)` immediately (without finalizing partial subtrees or flushing remaining
/// buffered pages) if `abort` is set by a sibling worker error or panic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bulk_load_v6_shard_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    shared_next_id: &AtomicU64,
    config: BulkConfig,
    bucket_lo: u8,
    bucket_hi: u8,
    abort: &AtomicBool,
    iter: I,
) -> Result<Option<BulkShardOutputV6>, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>, bool), E>>,
    BulkError: From<E>,
{
    bulk_load_v6_shard_into_store_with_allocator(
        store,
        generation,
        PageIdAllocator::Atomic(shared_next_id),
        PageIdAllocator::Atomic(shared_next_id),
        config,
        bucket_lo,
        bucket_hi,
        abort,
        iter,
    )
}

/// Like [`bulk_load_v6_shard_into_store`], while recording every allocated `[first_id, first_id + count)`
/// page extent into `allocated_log` so incremental sessions can reclaim superseded or failed shard
/// pages cleanly into the durable free-list chain with zero leaks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bulk_load_v6_shard_into_store_tracked<I, E>(
    store: &dyn PageStore,
    generation: u64,
    shared_next_id: &AtomicU64,
    reuse: &dyn Fn(u64) -> Option<PageId>,
    allocated_log: Rc<RefCell<Vec<FreeExtent>>>,
    config: BulkConfig,
    bucket_lo: u8,
    bucket_hi: u8,
    abort: &AtomicBool,
    iter: I,
) -> Result<Option<BulkShardOutputV6>, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>, bool), E>>,
    BulkError: From<E>,
{
    bulk_load_v6_shard_into_store_with_allocator(
        store,
        generation,
        PageIdAllocator::AtomicTracked(shared_next_id, reuse, Rc::clone(&allocated_log)),
        PageIdAllocator::AtomicTracked(shared_next_id, reuse, allocated_log),
        config,
        bucket_lo,
        bucket_hi,
        abort,
        iter,
    )
}

#[allow(clippy::too_many_arguments)]
fn bulk_load_v6_shard_into_store_with_allocator<I, E>(
    store: &dyn PageStore,
    generation: u64,
    flat_alloc: PageIdAllocator<'_>,
    merkle_alloc: PageIdAllocator<'_>,
    config: BulkConfig,
    bucket_lo: u8,
    bucket_hi: u8,
    abort: &AtomicBool,
    iter: I,
) -> Result<Option<BulkShardOutputV6>, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>, bool), E>>,
    BulkError: From<E>,
{
    let mut flat_builder = StreamingTreeBuilder::new_with_allocator(
        store,
        generation,
        EMPTY_TRIE_HASH,
        config,
        true,
        true,
        flat_alloc,
        false,
        true,
    )?;
    flat_builder.colocate_v6 = true;
    flat_builder.columnar_v6 = true;
    flat_builder.leaf_current.enable_columnar_v6();
    flat_builder.allow_v6_markers = true;
    flat_builder.skip_anchor_payload_redecode = true;

    let mut merkle_config = config;
    merkle_config.write_batch_pages = merkle_config.write_batch_pages.clamp(1, 64);
    let mut merkle_builder = StreamingTreeBuilder::new_with_allocator(
        store,
        generation,
        EMPTY_TRIE_HASH,
        merkle_config,
        true,
        true,
        merkle_alloc,
        true,
        true,
    )?;
    merkle_builder.allow_v6_markers = true;
    merkle_builder.skip_anchor_payload_redecode = true;

    let cap = (bucket_hi as usize) - (bucket_lo as usize) + 1;
    let mut flat_subtrees: Vec<(u8, PageRef, u8)> = Vec::with_capacity(cap);
    let mut merkle_subtrees: Vec<(u8, PageRef, u8)> = Vec::with_capacity(cap);
    let mut flat_bucket: Option<u8> = None;
    let mut merkle_bucket: Option<u8> = None;
    let mut flat_anchors = AnchorStreamDigest::new();
    let mut merkle_anchors = AnchorStreamDigest::new();

    for item in iter {
        if abort.load(Ordering::Acquire) {
            return Ok(None);
        }
        let (k, v, colocated) = item?;
        let Some(b) = fanout_bucket_for_key(&k) else {
            return Err(BulkError::Page(PageError::InvalidPrefixLen(
                k.path.len() as u8,
            )));
        };
        if b < bucket_lo || b > bucket_hi {
            return Err(BulkError::KeyOutOfShardRange {
                key: Box::new(k),
                bucket: b,
                bucket_lo,
                bucket_hi,
            });
        }
        let to_merkle =
            matches!(k.tag, KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor) && !colocated;
        if to_merkle {
            if k.tag == KeyTag::StorageMerkleAnchor {
                let row_gen = crate::merkle_v2::SubtreeSummary::decode_storage_generation(&v)?;
                let acct = AccountHash(
                    k.path
                        .prefix_h256()
                        .expect("validated storage anchor owner"),
                );
                match flat_builder.current_owner {
                    Some((owner, owner_gen, _)) if owner == acct => {
                        if row_gen != owner_gen {
                            return Err(BulkError::StorageGenerationMismatch {
                                account: acct,
                                owner_gen,
                                row_gen,
                            });
                        }
                    }
                    _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                }
            }
            if let Some(prev_b) = merkle_bucket
                && prev_b != b
                && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
            {
                merkle_subtrees.push((prev_b, sub_root, sub_lvl));
            }
            merkle_bucket = Some(b);
            merkle_anchors.absorb_entry(&k, &v);
            merkle_builder.push(k, v)?;
        } else {
            if matches!(k.tag, KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor) {
                flat_anchors.absorb_entry(&k, &v);
            }
            if let Some(prev_b) = flat_bucket
                && prev_b != b
                && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
            {
                flat_subtrees.push((prev_b, sub_root, sub_lvl));
            }
            flat_bucket = Some(b);
            flat_builder.push(k, v)?;
        }
    }

    if abort.load(Ordering::Acquire) {
        return Ok(None);
    }

    if let Some(last_b) = flat_bucket
        && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
    {
        flat_subtrees.push((last_b, sub_root, sub_lvl));
    }
    if let Some(last_b) = merkle_bucket
        && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
    {
        merkle_subtrees.push((last_b, sub_root, sub_lvl));
    }

    flat_builder.flush_writes()?;
    merkle_builder.flush_writes()?;

    let (flat_anchor_count, flat_anchor_digest) = flat_anchors.finish();
    let (merkle_anchor_count, merkle_anchor_digest) = merkle_anchors.finish();

    Ok(Some(BulkShardOutputV6 {
        bucket_lo,
        bucket_hi,
        flat_subtrees,
        merkle_subtrees,
        flat_anchor_count,
        flat_anchor_digest,
        merkle_anchor_count,
        merkle_anchor_digest,
        entries: flat_builder.entries + merkle_builder.entries,
        leaf_pages: flat_builder.leaf_pages + merkle_builder.leaf_pages,
        branch_pages: flat_builder.branch_pages + merkle_builder.branch_pages,
        leaf_used_bytes: flat_builder.leaf_used_bytes + merkle_builder.leaf_used_bytes,
        branch_used_bytes: flat_builder.branch_used_bytes + merkle_builder.branch_used_bytes,
        logical_bytes: flat_builder.logical_bytes + merkle_builder.logical_bytes,
    }))
}

/// Stitch completed shard outputs into the final 256-way `physical_root` and `merkle_root`
/// `FanOutPage`s, allocating their 2 PageIds from `shared_next_id` and writing them directly.
pub(crate) fn stitch_v6_sharded_fanouts(
    store: &dyn PageStore,
    generation: u64,
    shared_next_id: &AtomicU64,
    shard_outputs: &[BulkShardOutputV6],
    start: Instant,
) -> Result<BulkBuildOutputV4, BulkError> {
    let mut flat_fanout = FanOutPage::empty(PageRef::NULL);
    let mut merkle_fanout = FanOutPage::empty(PageRef::NULL);

    let mut entries = 0u64;
    let mut leaf_pages = 0u64;
    let mut branch_pages = 0u64;
    let mut leaf_used = 0u64;
    let mut branch_used = 0u64;
    let mut logical_bytes = 0u64;

    for out in shard_outputs {
        entries += out.entries;
        leaf_pages += out.leaf_pages;
        branch_pages += out.branch_pages;
        leaf_used += out.leaf_used_bytes;
        branch_used += out.branch_used_bytes;
        logical_bytes += out.logical_bytes;

        for &(b, sub_root, sub_lvl) in &out.flat_subtrees {
            if flat_fanout.children[b as usize] != PageRef::NULL {
                return Err(BulkError::InvalidShardLayout(format!(
                    "duplicate physical fanout bucket 0x{b:02x} across shards"
                )));
            }
            flat_fanout.children[b as usize] = sub_root;
            flat_fanout.child_levels[b as usize] = sub_lvl;
        }
        for &(b, sub_root, sub_lvl) in &out.merkle_subtrees {
            if merkle_fanout.children[b as usize] != PageRef::NULL {
                return Err(BulkError::InvalidShardLayout(format!(
                    "duplicate merkle fanout bucket 0x{b:02x} across shards"
                )));
            }
            merkle_fanout.children[b as usize] = sub_root;
            merkle_fanout.child_levels[b as usize] = sub_lvl;
        }
    }

    let root_base = shared_next_id.fetch_add(2, Ordering::AcqRel);
    let flat_root_ref = PageRef::new(root_base, generation);
    let merkle_root_ref = PageRef::new(root_base + 1, generation);

    flat_fanout.own_ref = flat_root_ref;
    let flat_height = flat_fanout.tree_level() + 1;
    let encoded_flat = flat_fanout.encode()?;

    merkle_fanout.own_ref = merkle_root_ref;
    let merkle_height = merkle_fanout.tree_level() + 1;
    let encoded_merkle = merkle_fanout.encode()?;

    branch_pages += 2;
    branch_used += 2 * FANOUT_USED_BYTES as u64;

    let next_id = shared_next_id.load(Ordering::Acquire);
    store.ensure_len(next_id)?;
    store.write_pages(&[
        WritePage {
            id: flat_root_ref.id,
            data: &encoded_flat,
        },
        WritePage {
            id: merkle_root_ref.id,
            data: &encoded_merkle,
        },
    ])?;

    let elapsed_s = start.elapsed().as_secs_f64();
    let total_pages = leaf_pages + branch_pages;
    let leaf_fill_factor = if leaf_pages == 0 {
        0.0
    } else {
        leaf_used as f64 / (leaf_pages as f64 * PAGE_SIZE as f64)
    };
    let branch_fill_factor = if branch_pages == 0 {
        0.0
    } else {
        branch_used as f64 / (branch_pages as f64 * PAGE_SIZE as f64)
    };
    let avg_fill_factor = if total_pages == 0 {
        0.0
    } else {
        (leaf_used + branch_used) as f64 / (total_pages as f64 * PAGE_SIZE as f64)
    };

    Ok(BulkBuildOutputV4 {
        physical_root: flat_root_ref,
        merkle_root: merkle_root_ref,
        next_id,
        stats: BulkLoadStats {
            entries,
            leaf_pages,
            branch_pages,
            total_pages,
            tree_height: flat_height.max(merkle_height),
            logical_bytes,
            physical_bytes: total_pages * PAGE_SIZE as u64,
            leaf_fill_factor,
            branch_fill_factor,
            avg_fill_factor,
            elapsed_ms: elapsed_s * 1000.0,
            rows_per_sec: if elapsed_s > 0.0 {
                entries as f64 / elapsed_s
            } else {
                0.0
            },
        },
    })
}

fn bulk_load_dual_into_store<I, E>(
    store: &dyn PageStore,
    generation: u64,
    expected_state_root: H256,
    config: BulkConfig,
    compact_v5: bool,
    iter: I,
) -> Result<BulkBuildOutputV4, BulkError>
where
    I: IntoIterator<Item = Result<(DbKey, Vec<u8>), E>>,
    BulkError: From<E>,
{
    let start = Instant::now();
    let shared_next_id = Rc::new(Cell::new(2));
    let mut flat_builder = StreamingTreeBuilder::new_with_shared_id(
        store,
        generation,
        expected_state_root,
        config,
        true,
        compact_v5,
        Rc::clone(&shared_next_id),
        false,
    )?;
    let mut merkle_builder = StreamingTreeBuilder::new_with_shared_id(
        store,
        generation,
        EMPTY_TRIE_HASH,
        config,
        true,
        compact_v5,
        Rc::clone(&shared_next_id),
        true,
    )?;
    let mut flat_fanout = FanOutPage::empty(PageRef::NULL);
    let mut merkle_fanout = FanOutPage::empty(PageRef::NULL);
    let mut flat_bucket: Option<u8> = None;
    let mut merkle_bucket: Option<u8> = None;

    for item in iter {
        let (k, v) = item?;
        let Some(b) = fanout_bucket_for_key(&k) else {
            return Err(BulkError::Page(PageError::InvalidPrefixLen(
                k.path.len() as u8,
            )));
        };
        match k.tag {
            KeyTag::StateMerkleAnchor | KeyTag::StorageMerkleAnchor => {
                if k.tag == KeyTag::StorageMerkleAnchor {
                    // Validate storage anchor ownership against `flat_builder`'s active owner!
                    let row_gen = crate::merkle_v2::SubtreeSummary::decode_storage_generation(&v)?;
                    let acct = AccountHash(
                        k.path
                            .prefix_h256()
                            .expect("validated storage anchor owner"),
                    );
                    match flat_builder.current_owner {
                        Some((owner, owner_gen, _)) if owner == acct => {
                            if row_gen != owner_gen {
                                return Err(BulkError::StorageGenerationMismatch {
                                    account: acct,
                                    owner_gen,
                                    row_gen,
                                });
                            }
                        }
                        _ => return Err(BulkError::OrphanStorageRow { account: acct }),
                    }
                }
                if let Some(prev_b) = merkle_bucket
                    && prev_b != b
                    && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
                {
                    merkle_fanout.children[prev_b as usize] = sub_root;
                    merkle_fanout.child_levels[prev_b as usize] = sub_lvl;
                }
                merkle_bucket = Some(b);
                merkle_builder.push(k, v)?;
            }
            _ => {
                if let Some(prev_b) = flat_bucket
                    && prev_b != b
                    && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
                {
                    flat_fanout.children[prev_b as usize] = sub_root;
                    flat_fanout.child_levels[prev_b as usize] = sub_lvl;
                }
                flat_bucket = Some(b);
                flat_builder.push(k, v)?;
            }
        }
    }

    if let Some(last_b) = flat_bucket
        && let Some((sub_root, sub_lvl)) = flat_builder.finish_subtree()?
    {
        flat_fanout.children[last_b as usize] = sub_root;
        flat_fanout.child_levels[last_b as usize] = sub_lvl;
    } else if flat_builder.entries == 0 && flat_builder.expected_state_root != EMPTY_TRIE_HASH {
        return Err(BulkError::NonEmptyRootForEmptyImport(
            flat_builder.expected_state_root,
        ));
    }

    if let Some(last_b) = merkle_bucket
        && let Some((sub_root, sub_lvl)) = merkle_builder.finish_subtree()?
    {
        merkle_fanout.children[last_b as usize] = sub_root;
        merkle_fanout.child_levels[last_b as usize] = sub_lvl;
    }

    let flat_root_ref = flat_builder.alloc_ref();
    flat_fanout.own_ref = flat_root_ref;
    let flat_height = flat_fanout.tree_level() + 1;
    let encoded_flat = flat_fanout.encode()?;
    flat_builder.branch_pages += 1;
    flat_builder.branch_used_bytes += FANOUT_USED_BYTES as u64;
    flat_builder.enqueue_page(flat_root_ref.id, encoded_flat)?;
    flat_builder.flush_writes()?;

    let merkle_root_ref = merkle_builder.alloc_ref();
    merkle_fanout.own_ref = merkle_root_ref;
    let merkle_height = merkle_fanout.tree_level() + 1;
    let encoded_merkle = merkle_fanout.encode()?;
    merkle_builder.branch_pages += 1;
    merkle_builder.branch_used_bytes += FANOUT_USED_BYTES as u64;
    merkle_builder.enqueue_page(merkle_root_ref.id, encoded_merkle)?;
    merkle_builder.flush_writes()?;

    let elapsed_s = start.elapsed().as_secs_f64();
    let entries = flat_builder.entries + merkle_builder.entries;
    let leaf_pages = flat_builder.leaf_pages + merkle_builder.leaf_pages;
    let branch_pages = flat_builder.branch_pages + merkle_builder.branch_pages;
    let leaf_used = flat_builder.leaf_used_bytes + merkle_builder.leaf_used_bytes;
    let branch_used = flat_builder.branch_used_bytes + merkle_builder.branch_used_bytes;
    let total_pages = leaf_pages + branch_pages;
    let leaf_fill_factor = if leaf_pages == 0 {
        0.0
    } else {
        leaf_used as f64 / (leaf_pages as f64 * PAGE_SIZE as f64)
    };
    let branch_fill_factor = if branch_pages == 0 {
        0.0
    } else {
        branch_used as f64 / (branch_pages as f64 * PAGE_SIZE as f64)
    };
    let avg_fill_factor = if total_pages == 0 {
        0.0
    } else {
        (leaf_used + branch_used) as f64 / (total_pages as f64 * PAGE_SIZE as f64)
    };
    let rows_per_sec = if elapsed_s > 0.0 {
        entries as f64 / elapsed_s
    } else {
        0.0
    };
    let next_id = shared_next_id.get();

    Ok(BulkBuildOutputV4 {
        physical_root: flat_root_ref,
        merkle_root: merkle_root_ref,
        next_id,
        stats: BulkLoadStats {
            entries,
            leaf_pages,
            branch_pages,
            total_pages,
            tree_height: flat_height.max(merkle_height),
            logical_bytes: flat_builder.logical_bytes + merkle_builder.logical_bytes,
            physical_bytes: total_pages * PAGE_SIZE as u64,
            leaf_fill_factor,
            branch_fill_factor,
            avg_fill_factor,
            elapsed_ms: elapsed_s * 1000.0,
            rows_per_sec,
        },
    })
}

#[inline]
fn used_bytes_of_page(page: &AlignedPage) -> usize {
    let lo = u16::from_le_bytes([page.0[14], page.0[15]]) as usize;
    let hi = u16::from_le_bytes([page.0[16], page.0[17]]) as usize;
    PAGE_SIZE - (hi - lo)
}

fn data_entries_encoded_bytes(
    entries: &[(DbKey, Vec<u8>)],
    compact_v5: bool,
    columnar_v6: bool,
) -> usize {
    encoded_data_page_bytes_with_flags(compact_v5, columnar_v6, entries.len(), |i| {
        (entries[i].0, entries[i].1.as_slice())
    })
}

fn branch_children_encoded_bytes(children: &[ChildSummary], compact_v3: bool) -> usize {
    if children.len() <= 1 {
        return ORDINARY_HEADER_LEN;
    }
    let fences: Vec<DbKey> = (1..children.len())
        .map(|i| DbKey::shortest_fence(&children[i - 1].max_key, &children[i].min_key))
        .collect();
    encoded_branch_page_bytes_for_format(compact_v3, fences.len(), |i| fences[i])
}

#[inline]
fn is_colocated_owner_anchor_pair(prev: &DbKey, cur: &DbKey) -> bool {
    prev.tag == KeyTag::FlatAccount
        && cur.tag == KeyTag::StorageMerkleAnchor
        && cur.path.len() == 64
        && prev.path == cur.path
}

fn choose_balanced_leaf_split(
    entries: &[(DbKey, Vec<u8>)],
    compact_v5: bool,
    columnar_v6: bool,
    colocate_v6: bool,
) -> Result<usize, BulkError> {
    let has_state_anchor = compact_v5
        && entries
            .iter()
            .any(|(k, _)| k.tag == KeyTag::StateMerkleAnchor);
    let mut best_safe: Option<(usize, usize)> = None;
    let mut best_any: Option<(usize, usize)> = None;
    for split in 1..entries.len() {
        let left_bytes = data_entries_encoded_bytes(&entries[..split], compact_v5, columnar_v6);
        if left_bytes > PAGE_SIZE {
            // Appending a co-located FlatAccount can shrink a StateMerkleAnchor via 35B ctag=5,
            // making `left_bytes` non-monotonic across split indices!
            if has_state_anchor {
                continue;
            }
            break;
        }
        let right_bytes = data_entries_encoded_bytes(&entries[split..], compact_v5, columnar_v6);
        if right_bytes <= PAGE_SIZE {
            let max_side = left_bytes.max(right_bytes);
            if best_any.is_none_or(|(best_max, _)| max_side < best_max) {
                best_any = Some((max_side, split));
            }
            let breaks_pair = colocate_v6
                && is_colocated_owner_anchor_pair(&entries[split - 1].0, &entries[split].0);
            if !breaks_pair && best_safe.is_none_or(|(best_max, _)| max_side < best_max) {
                best_safe = Some((max_side, split));
            }
        }
    }
    best_safe
        .or(best_any)
        .map(|(_, s)| s)
        .ok_or(BulkError::Page(PageError::PageOverflow {
            needed: data_entries_encoded_bytes(entries, compact_v5, columnar_v6),
        }))
}

fn choose_balanced_branch_split(
    children: &[ChildSummary],
    compact_v3: bool,
) -> Result<usize, BulkError> {
    let mut best: Option<(usize, usize)> = None;
    // Require at least 2 children on each side.
    for split in 2..=children.len().saturating_sub(2) {
        let left_bytes = branch_children_encoded_bytes(&children[..split], compact_v3);
        if left_bytes > PAGE_SIZE {
            break;
        }
        let right_bytes = branch_children_encoded_bytes(&children[split..], compact_v3);
        if right_bytes <= PAGE_SIZE {
            let max_side = left_bytes.max(right_bytes);
            match best {
                None => best = Some((max_side, split)),
                Some((best_max, _)) if max_side < best_max => best = Some((max_side, split)),
                _ => {}
            }
        }
    }
    best.map(|(_, s)| s).ok_or(BulkError::Page(PageError::PageOverflow {
        needed: branch_children_encoded_bytes(children, compact_v3),
    }))
}
