#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use bytes::Bytes;
use thiserror::Error;

use crate::alloc::{AllocError, AuditReport, EpochAllocator, audit_partition};
use crate::bulk::{BulkConfig, BulkError, BulkLoadStats, BulkRecord, bulk_load_into_store};
use crate::cache::{CacheStats, S3FifoPageCache};
use crate::codec::{
    AccountState, CodecError, FlatAccountRow, FlatStorageRow, NodeValue, StorageNodeRow,
};
use crate::diff::{
    DiffError, NodeKey, ParentStateView, StateDiff, TranslatedEthrexKey, normalize_diff,
    translate_ethrex_key,
};
use crate::io::{IoError, IoStatsSnapshot, PageStore, WritePage};
use crate::key::{AccountHash, DbKey, EMPTY_TRIE_HASH, H256, NibblePath, SlotHash, U256};
use crate::page::{
    AlignedPage, KvPageView, PAGE_SIZE, PageError, PageRef, RootPage,
};
use crate::ring::{
    BlockId, CommitOverlay, DiskVersion, OverlayHit, Published, ReorgRing, RingError,
    fold_overlays_for_checkpoint, lookup_account_in_overlays, lookup_state_node_in_overlays,
    lookup_storage_node_in_overlays, lookup_storage_slot_in_overlays,
};
use crate::tree::{
    self, MutationMetrics, TraversalStats, TreeError, TreeStats,
};

#[derive(Debug, Error)]
pub enum DbError {
    #[error("I/O error: {0}")]
    Io(#[from] IoError),
    #[error("page error: {0}")]
    Page(#[from] PageError),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("allocator error: {0}")]
    Alloc(#[from] AllocError),
    #[error("tree error: {0}")]
    Tree(#[from] TreeError),
    #[error("ring error: {0}")]
    Ring(#[from] RingError),
    #[error("diff validation error: {0}")]
    Diff(#[from] DiffError),
    #[error("bulk load error: {0}")]
    Bulk(#[from] BulkError),
    #[error("database file already initialized")]
    AlreadyInitialized,
    #[error("no valid root page found on open")]
    NoValidRoot,
    #[error("root slots belong to different database UUIDs")]
    UuidMismatch,
    #[error("file length {actual} is smaller than required logical length {required}")]
    TruncatedFile { actual: u64, required: u64 },
    #[error("parent block mismatch: expected {expected:?}, got {got:?}")]
    ParentMismatch {
        expected: Box<BlockId>,
        got: Box<BlockId>,
    },
    #[error("requested state is unavailable or beyond retention window")]
    StateUnavailable,
    #[error("durable writer tainted after ambiguous root write/sync; reopen database to recover")]
    WriterTainted,
}

pub type Result<T> = std::result::Result<T, DbError>;
pub type Batch<T> = Vec<Result<Option<T>>>;

/// Target state selector for `Database::begin_read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    Head,
    BlockHash(H256),
    StateRoot(H256),
}

/// Receipt proving a block is visible to new readers via the reorg ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visible {
    pub block: BlockId,
}

/// Receipt proving a block is durable across power loss after both sync barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Durable {
    pub generation: u64,
    pub block: BlockId,
}

/// Runtime database configuration.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Fixed userspace page cache byte budget (strictly bounded).
    pub cache_bytes: usize,
    /// Maximum uncheckpointed reorg ring window `K` (default 64).
    pub ring_capacity: usize,
    /// Maximum aggregate bytes for active in-RAM overlays (default 512 MiB).
    pub overlay_budget_bytes: usize,
    /// Automatically checkpoint sealed prefix when `commit_block` pushes beyond `ring_capacity`.
    pub auto_checkpoint: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            cache_bytes: 64 * 1024 * 1024,
            ring_capacity: 64,
            overlay_budget_bytes: 512 * 1024 * 1024,
            auto_checkpoint: true,
        }
    }
}

struct CheckpointState {
    db_uuid: [u8; 16],
    genesis_hash: H256,
    allocator: EpochAllocator,
    valid_slot_gens: [Option<u64>; 2],
    live_versions: Vec<Weak<DiskVersion>>,
    tainted: bool,
    last_metrics: MutationMetrics,
    total_checkpoints: u64,
}

impl CheckpointState {
    fn compute_safe_floor(&mut self) -> u64 {
        let mut floor = u64::MAX;
        for g in self.valid_slot_gens.into_iter().flatten() {
            floor = floor.min(g);
        }
        self.live_versions.retain(|w| {
            if let Some(arc) = w.upgrade() {
                floor = floor.min(arc.generation);
                true
            } else {
                false
            }
        });
        if floor == u64::MAX { 0 } else { floor }
    }
}

static ACTIVE_STORE_INITS: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();

struct StoreInitLease(u64);

impl StoreInitLease {
    fn try_acquire(instance_id: u64) -> Result<Self> {
        let map = ACTIVE_STORE_INITS.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = map.lock().unwrap();
        if !guard.insert(instance_id) {
            return Err(DbError::AlreadyInitialized);
        }
        Ok(Self(instance_id))
    }
}

impl Drop for StoreInitLease {
    fn drop(&mut self) {
        if let Some(map) = ACTIVE_STORE_INITS.get()
            && let Ok(mut guard) = map.lock()
        {
            guard.remove(&self.0);
        }
    }
}

/// Core `ethrexdb` database handle: one exclusive file owner, serialized durable checkpoints,
/// lock-free MVCC readers via `ArcSwap` + immutable overlays.
pub struct Database {
    store: Arc<dyn PageStore>,
    cache: Arc<S3FifoPageCache>,
    ring: ReorgRing,
    config: Config,
    /// Brief lock serializing overlay publications and rollbacks (never held across disk I/O).
    pub_lock: Mutex<()>,
    /// Lock serializing durable checkpoints (disk writes and root flips).
    checkpoint_lock: Mutex<CheckpointState>,
}

impl Database {
    /// Create a new database in an empty `PageStore`, building optional genesis state and
    /// installing generation 0 in RootPage slot 0 (slot 1 zeroed).
    pub fn create(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        initial_diff: Option<StateDiff>,
    ) -> Result<Self> {
        let _init_lease = StoreInitLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let cache = Arc::new(S3FifoPageCache::new(config.cache_bytes));
        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let mut allocator = EpochAllocator::new(2);

        let ops = if let Some(diff) = initial_diff {
            let empty_parent = EmptyParentView;
            let overlay = normalize_diff(&diff, &empty_parent, true)?;
            let (_, sorted_ops) = fold_overlays_for_checkpoint(&[Arc::new(overlay)]);
            sorted_ops
        } else {
            Vec::new()
        };

        let built = tree::build_initial_tree(&ops, store.as_ref(), &cache, &mut allocator, 0)?;
        let next_id = allocator.next_id();
        store.ensure_len(next_id)?;

        // Step 2: write all ordinary genesis pages + zeroed slot 1, then sync_data.
        let zero_slot1 = AlignedPage::zeroed();
        let mut write_batch: Vec<WritePage<'_>> = Vec::with_capacity(built.dirty_pages.len() + 1);
        write_batch.push(WritePage {
            id: 1,
            data: &zero_slot1,
        });
        for (pid, page) in &built.dirty_pages {
            write_batch.push(WritePage { id: *pid, data: page });
        }
        store.write_pages(&write_batch)?;
        store.sync_data()?;

        // Step 3 & 4: write RootPage generation 0 into slot 0, then sync_data.
        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.new_root,
            free_list_head: PageRef::NULL,
            next_id,
        };
        let encoded_root = root_page.encode()?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.new_root,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(disk_ver, config.ring_capacity, config.overlay_budget_bytes);

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            live_versions,
            tainted: false,
            last_metrics: built.metrics,
            total_checkpoints: 0,
        };

        Ok(Self {
            store,
            cache,
            ring,
            config,
            pub_lock: Mutex::new(()),
            checkpoint_lock: Mutex::new(ckpt),
        })
    }

    /// Create a new database by streaming a strictly sorted `(DbKey, Vec<u8>)` iterator
    /// bottom-up into dense 4 KiB CoW pages (~85–90% fill factor) in `O(height)` RAM.
    ///
    /// Preserves every format v1 invariant, writes zeroed slot 1 + all tree pages + `sync_data`,
    /// then writes `RootPage` generation 0 to slot 0 + `sync_data`.
    pub fn bulk_load<I, E>(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        bulk_config: BulkConfig,
        sorted_entries: I,
    ) -> Result<(Self, BulkLoadStats)>
    where
        I: IntoIterator<Item = std::result::Result<(DbKey, Vec<u8>), E>>,
        BulkError: From<E>,
    {
        let _init_lease = StoreInitLease::try_acquire(store.instance_id())?;
        if store.len_bytes()? > 0 {
            return Err(DbError::AlreadyInitialized);
        }

        let db_uuid = *uuid::Uuid::new_v4().as_bytes();
        let built = bulk_load_into_store(
            store.as_ref(),
            0,
            genesis.state_root,
            bulk_config,
            sorted_entries,
        )?;
        let next_id = built.next_id;
        store.ensure_len(next_id)?;

        // Write zeroed slot 1 and flush Barrier 1 before installing RootPage slot 0.
        let zero_slot1 = AlignedPage::zeroed();
        store.write_pages(&[WritePage {
            id: 1,
            data: &zero_slot1,
        }])?;
        store.sync_data()?;

        // Encode and write RootPage generation 0 into slot 0, then flush Barrier 2.
        let root_page = RootPage {
            generation: 0,
            db_uuid,
            genesis_hash: genesis.hash,
            block_number: genesis.number,
            block_hash: genesis.hash,
            state_root: genesis.state_root,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
        };
        let encoded_root = root_page.encode()?;
        store.write_pages(&[WritePage {
            id: 0,
            data: &encoded_root,
        }])?;
        store.sync_data()?;

        let cache = Arc::new(S3FifoPageCache::new(config.cache_bytes));
        let allocator = EpochAllocator::new(next_id);
        let disk_ver = Arc::new(DiskVersion {
            generation: 0,
            block: genesis,
            physical_root: built.physical_root,
            free_list_head: PageRef::NULL,
            next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(disk_ver, config.ring_capacity, config.overlay_budget_bytes);

        let ckpt = CheckpointState {
            db_uuid,
            genesis_hash: genesis.hash,
            allocator,
            valid_slot_gens: [Some(0), None],
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics {
                dirty_pages: built.stats.total_pages,
                ..MutationMetrics::default()
            },
            total_checkpoints: 0,
        };

        let db = Self {
            store,
            cache,
            ring,
            config,
            pub_lock: Mutex::new(()),
            checkpoint_lock: Mutex::new(ckpt),
        };
        Ok((db, built.stats))
    }

    /// Convenience wrapper around [`Database::bulk_load`] accepting typed [`BulkRecord`] items
    /// in strictly increasing `(nibble_path, tag)` order.
    pub fn bulk_load_records<I>(
        store: Arc<dyn PageStore>,
        config: Config,
        genesis: BlockId,
        bulk_config: BulkConfig,
        sorted_records: I,
    ) -> Result<(Self, BulkLoadStats)>
    where
        I: IntoIterator<Item = BulkRecord>,
    {
        Self::bulk_load(
            store,
            config,
            genesis,
            bulk_config,
            sorted_records.into_iter().map(BulkRecord::into_raw),
        )
    }

    /// Open an existing database, validating both root slots independently, selecting the
    /// highest valid generation, verifying the physical root and free-list chain.
    /// Never initializes an empty file.
    pub fn open(store: Arc<dyn PageStore>, config: Config) -> Result<Self> {
        let file_len = store.len_bytes()?;
        if file_len < (2 * PAGE_SIZE) as u64 {
            return Err(DbError::NoValidRoot);
        }

        let batch = store.read_pages(&[0, 1])?;
        let mut decoded_slots: [Option<RootPage>; 2] = [None, None];
        for (slot, outcome) in batch.outcomes.into_iter().enumerate() {
            if let Ok(page) = outcome
                && let Ok(root) = RootPage::decode(&page, slot as u64)
            {
                let req_bytes = root.next_id.saturating_mul(PAGE_SIZE as u64);
                if file_len >= req_bytes {
                    decoded_slots[slot] = Some(root);
                }
            }
        }

        let (winner, valid_slot_gens) = match (decoded_slots[0], decoded_slots[1]) {
            (None, None) => return Err(DbError::NoValidRoot),
            (Some(r0), None) => (r0, [Some(r0.generation), None]),
            (None, Some(r1)) => (r1, [None, Some(r1.generation)]),
            (Some(r0), Some(r1)) => {
                if r0.db_uuid != r1.db_uuid {
                    return Err(DbError::UuidMismatch);
                }
                let win = if r1.generation > r0.generation {
                    r1
                } else {
                    r0
                };
                (win, [Some(r0.generation), Some(r1.generation)])
            }
        };

        // Verify physical root page is readable and valid before enabling reads/writes.
        let root_tree_batch = store.read_pages(&[winner.physical_root.id])?;
        let root_tree_page = root_tree_batch.outcomes.into_iter().next().unwrap()?;
        let _ = KvPageView::decode(
            &root_tree_page,
            Some(winner.physical_root),
            None,
            Some(winner.next_id),
        )?;

        // Verify and load free-list chain.
        let allocator = EpochAllocator::load(store.as_ref(), &winner)?;

        let cache = Arc::new(S3FifoPageCache::new(config.cache_bytes));
        let disk_ver = Arc::new(DiskVersion {
            generation: winner.generation,
            block: BlockId {
                number: winner.block_number,
                hash: winner.block_hash,
                state_root: winner.state_root,
            },
            physical_root: winner.physical_root,
            free_list_head: winner.free_list_head,
            next_id: winner.next_id,
        });
        let live_versions = vec![Arc::downgrade(&disk_ver)];
        let ring = ReorgRing::new(disk_ver, config.ring_capacity, config.overlay_budget_bytes);

        let ckpt = CheckpointState {
            db_uuid: winner.db_uuid,
            genesis_hash: winner.genesis_hash,
            allocator,
            valid_slot_gens,
            live_versions,
            tainted: false,
            last_metrics: MutationMetrics::default(),
            total_checkpoints: 0,
        };

        Ok(Self {
            store,
            cache,
            ring,
            config,
            pub_lock: Mutex::new(()),
            checkpoint_lock: Mutex::new(ckpt),
        })
    }

    /// Lock-free read snapshot acquisition.
    pub fn begin_read(&self, at: At) -> Result<ReadSnapshot> {
        let published = self.ring.load();
        let overlay_end = match at {
            At::Head => published.tip,
            At::BlockHash(hash) => {
                if let Some(pos) = published.overlays[..published.tip]
                    .iter()
                    .rposition(|o| o.block.hash == hash)
                {
                    pos + 1
                } else if published.disk.block.hash == hash {
                    0
                } else {
                    return Err(DbError::StateUnavailable);
                }
            }
            At::StateRoot(root) => {
                if let Some(pos) = published.overlays[..published.tip]
                    .iter()
                    .rposition(|o| o.block.state_root == root)
                {
                    pos + 1
                } else if published.disk.block.state_root == root {
                    0
                } else {
                    return Err(DbError::StateUnavailable);
                }
            }
        };

        Ok(ReadSnapshot {
            published,
            overlay_end,
            store: Arc::clone(&self.store),
            cache: Arc::clone(&self.cache),
        })
    }

    /// Publish a validated block diff into the reorg ring, returning `Visible`.
    /// Idempotent on exact retry of the current tip block.
    pub fn commit_block(&self, diff: StateDiff) -> Result<Visible> {
        let overflow_seal = {
            let _guard = self.pub_lock.lock().unwrap();
            let cur = self.ring.load();
            let head = cur.head_block();

            // Idempotent retry check for identical tip block commitment.
            if cur.tip > 0 {
                let tip_overlay = &cur.overlays[cur.tip - 1];
                if tip_overlay.block == diff.block && tip_overlay.parent == diff.parent {
                    return Ok(Visible { block: diff.block });
                }
            }

            if diff.parent != head {
                return Err(DbError::ParentMismatch {
                    expected: Box::new(head),
                    got: Box::new(diff.parent),
                });
            }

            let parent_snap = ReadSnapshot {
                overlay_end: cur.tip,
                published: cur,
                store: Arc::clone(&self.store),
                cache: Arc::clone(&self.cache),
            };
            let overlay = Arc::new(normalize_diff(&diff, &parent_snap, false)?);
            let (_, seal_hash) = self.ring.append_overlay(overlay)?;
            seal_hash
        };

        if let Some(seal_hash) = overflow_seal
            && self.config.auto_checkpoint
        {
            self.checkpoint_through(seal_hash)?;
        }

        Ok(Visible { block: diff.block })
    }

    /// Explicitly seal through `block` and persist a durable checkpoint using the strict
    /// 4-step double-buffered commit protocol (ARCHITECTURE.md §5).
    ///
    /// Disk I/O executes OUTSIDE `pub_lock` so concurrent readers and `rollback()` never stall.
    pub fn checkpoint_through(&self, block: H256) -> Result<Durable> {
        let mut ckpt = self.checkpoint_lock.lock().unwrap();
        if ckpt.tainted {
            return Err(DbError::WriterTainted);
        }

        // Seal prefix under brief pub_lock so rollbacks cannot cross sealed prefix.
        let sealed_work = {
            let _pub_guard = self.pub_lock.lock().unwrap();
            self.ring.seal_through(block)?
        };

        let Some((base_disk, sealed_overlays)) = sealed_work else {
            let cur = self.ring.load();
            return Ok(Durable {
                generation: cur.disk.generation,
                block: cur.disk.block,
            });
        };

        let target_block = sealed_overlays.last().unwrap().block;
        let new_gen = base_disk.generation + 1;
        let safe_floor = ckpt.compute_safe_floor();

        // Fold overlays into wipes + sorted tree ops and work on a tentative allocator copy.
        let (wiped_owners, sorted_ops) = fold_overlays_for_checkpoint(&sealed_overlays);
        let mut next_alloc = ckpt.allocator.clone();

        // Prefetch all mutation target pages into S3FifoPageCache in a single batched traversal
        // so CoW mutations avoid serial 1-page O_DIRECT reads!
        if self.cache.capacity_frames() > 0 && !sorted_ops.is_empty() {
            let op_keys: Vec<DbKey> = sorted_ops.iter().map(|(k, _)| *k).collect();
            let _ = tree::multi_get(
                base_disk.physical_root,
                base_disk.next_id,
                &op_keys,
                self.store.as_ref(),
                &self.cache,
            );
        }

        // Step 1: CoW tree update + non-recursive free-list chain build + ensure_len.
        let tree_out = tree::apply_mutations(
            base_disk.physical_root,
            base_disk.next_id,
            &wiped_owners,
            &sorted_ops,
            self.store.as_ref(),
            &self.cache,
            &mut next_alloc,
            new_gen,
            safe_floor,
        )?;
        let (fl_pages, fl_head) =
            next_alloc.finalize_checkpoint(&tree_out.retired_pages, new_gen, safe_floor)?;
        let new_next_id = next_alloc.next_id();
        self.store.ensure_len(new_next_id)?;

        // Step 2: Write all dirty ordinary pages + new free-list pages, then sync_data (Barrier 1).
        let mut writes: Vec<WritePage<'_>> =
            Vec::with_capacity(tree_out.dirty_pages.len() + fl_pages.len());
        for (pid, page) in &tree_out.dirty_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        for (pid, page) in &fl_pages {
            writes.push(WritePage { id: *pid, data: page });
        }
        self.store.write_pages(&writes)?;
        self.store.sync_data()?;

        // Step 3: Encode and write new RootPage to slot `(g + 1) % 2`.
        let root_slot = new_gen % 2;
        let root_page = RootPage {
            generation: new_gen,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: target_block.number,
            block_hash: target_block.hash,
            state_root: target_block.state_root,
            physical_root: tree_out.new_root,
            free_list_head: fl_head,
            next_id: new_next_id,
        };
        let encoded_root = root_page.encode()?;
        if let Err(err) = self.store.write_pages(&[WritePage {
            id: root_slot,
            data: &encoded_root,
        }]) {
            ckpt.tainted = true;
            return Err(err.into());
        }

        // Step 4: Second durability barrier (Barrier 2).
        if let Err(err) = self.store.sync_data() {
            ckpt.tainted = true;
            return Err(err.into());
        }

        // Publish durable version and rebase current active suffix under brief pub_lock.
        let new_disk = Arc::new(DiskVersion {
            generation: new_gen,
            block: target_block,
            physical_root: tree_out.new_root,
            free_list_head: fl_head,
            next_id: new_next_id,
        });
        ckpt.live_versions.push(Arc::downgrade(&new_disk));
        ckpt.valid_slot_gens[root_slot as usize] = Some(new_gen);
        ckpt.allocator = next_alloc;
        ckpt.last_metrics = tree_out.metrics;
        ckpt.total_checkpoints += 1;

        {
            let _pub_guard = self.pub_lock.lock().unwrap();
            self.ring
                .rebase_after_checkpoint(Arc::clone(&new_disk), sealed_overlays.len());
        }

        Ok(Durable {
            generation: new_gen,
            block: target_block,
        })
    }

    /// `O(1)` rollback of `depth` blocks within the unsealed reorg window.
    pub fn rollback(&self, depth: usize) -> Result<BlockId> {
        let _guard = self.pub_lock.lock().unwrap();
        Ok(self.ring.rollback(depth)?)
    }

    /// Current head Ethereum state root.
    pub fn state_root(&self) -> H256 {
        self.ring.load().head_block().state_root
    }

    /// Current head block identity.
    pub fn head_block(&self) -> BlockId {
        self.ring.load().head_block()
    }

    /// Latest acknowledged durable checkpoint receipt.
    pub fn durable_head(&self) -> Durable {
        let disk = &self.ring.load().disk;
        Durable {
            generation: disk.generation,
            block: disk.block,
        }
    }

    /// Verify full `[2, next_id)` page ownership partition on the latest durable root.
    pub fn audit_allocator(&self) -> Result<AuditReport> {
        let ckpt = self.checkpoint_lock.lock().unwrap();
        let disk = self.ring.load().disk.clone();
        let root = RootPage {
            generation: disk.generation,
            db_uuid: ckpt.db_uuid,
            genesis_hash: ckpt.genesis_hash,
            block_number: disk.block.number,
            block_hash: disk.block.hash,
            state_root: disk.block.state_root,
            physical_root: disk.physical_root,
            free_list_head: disk.free_list_head,
            next_id: disk.next_id,
        };
        Ok(audit_partition(self.store.as_ref(), &root)?)
    }

    /// Inspect current durable tree shape and fill factor.
    pub fn tree_stats(&self) -> Result<TreeStats> {
        let disk = self.ring.load().disk.clone();
        Ok(tree::collect_tree_stats(
            disk.physical_root,
            disk.next_id,
            self.store.as_ref(),
        )?)
    }

    /// Current userspace page cache statistics.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Clear the userspace page cache (for cold-cache benchmark isolation).
    pub fn clear_cache(&self) {
        self.cache.clear();
        self.cache.reset_stats();
    }

    /// Current I/O telemetry counters from the underlying `PageStore`.
    pub fn io_stats(&self) -> IoStatsSnapshot {
        self.store.stats()
    }

    /// Reset I/O telemetry counters.
    pub fn reset_io_stats(&self) {
        self.store.reset_stats();
    }

    /// Ask the OS to drop buffered page-cache pages for POSIX cold-cache benchmarks.
    pub fn advise_dontneed(&self) -> Result<()> {
        Ok(self.store.advise_dontneed()?)
    }

    /// Return allocator reuse & mutation metrics from the most recent checkpoint.
    pub fn allocator_reused_pages(&self) -> u64 {
        self.checkpoint_lock.lock().unwrap().allocator.reused_pages()
    }

    pub fn last_mutation_metrics(&self) -> MutationMetrics {
        self.checkpoint_lock.lock().unwrap().last_metrics
    }

    /// Test helper: trigger checkpoint with a hook right between Seal and I/O (or run normal
    /// checkpoint) — normal callers use `checkpoint_through`.
    pub fn active_overlay_count(&self) -> usize {
        self.ring.load().tip
    }
}

/// Immutable point-in-time read snapshot owning its `DiskVersion` and overlay slice.
pub struct ReadSnapshot {
    published: Arc<Published>,
    overlay_end: usize,
    store: Arc<dyn PageStore>,
    cache: Arc<S3FifoPageCache>,
}

impl ReadSnapshot {
    #[inline]
    fn overlays(&self) -> &[Arc<CommitOverlay>] {
        &self.published.overlays[..self.overlay_end]
    }

    #[inline]
    pub fn block(&self) -> BlockId {
        if self.overlay_end == 0 {
            self.published.disk.block
        } else {
            self.published.overlays[self.overlay_end - 1].block
        }
    }

    #[inline]
    pub fn state_root(&self) -> H256 {
        self.block().state_root
    }

    #[inline]
    pub fn disk_generation(&self) -> u64 {
        self.published.disk.generation
    }

    /// Lookup a single flat account state.
    pub fn account(&self, a: AccountHash) -> Result<Option<AccountState>> {
        Ok(self.account_row(a)?.map(|r| r.account))
    }

    fn account_row(&self, a: AccountHash) -> Result<Option<FlatAccountRow>> {
        match lookup_account_in_overlays(self.overlays(), a) {
            OverlayHit::Resolved(opt) => Ok(opt),
            OverlayHit::Fallthrough => {
                let key = DbKey::flat_account(a);
                let (mut res, _) = tree::multi_get(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &[key],
                    self.store.as_ref(),
                    &self.cache,
                );
                match res.pop().unwrap()? {
                    Some(bytes) => Ok(Some(FlatAccountRow::decode(&bytes)?)),
                    None => Ok(None),
                }
            }
        }
    }

    /// Lookup a single storage slot (returning `None` for missing owner, absent slot,
    /// wiped slot, or mismatched `storage_generation`).
    pub fn storage(&self, a: AccountHash, s: SlotHash) -> Result<Option<U256>> {
        let mut batch = self.multi_get_storage(&[(a, s)]);
        batch.pop().unwrap()
    }

    /// Lookup a single raw MPT node RLP.
    /// Per ARCHITECTURE.md §2: for a live account with an empty storage trie (`EMPTY_TRIE_HASH`),
    /// synthesizes `[0x80]` on a raw storage-root-node lookup; a missing owner has no storage namespace.
    pub fn trie_node(&self, k: &NodeKey) -> Result<Option<Bytes>> {
        let mut batch = self.multi_get_trie_nodes(std::slice::from_ref(k));
        batch.pop().unwrap()
    }

    /// Batched flat account lookup preserving input order, duplicates, misses, and per-key errors.
    pub fn multi_get_accounts(&self, accounts: &[AccountHash]) -> Batch<AccountState> {
        self.multi_get_accounts_with_stats(accounts).0
    }

    pub fn multi_get_accounts_with_stats(
        &self,
        accounts: &[AccountHash],
    ) -> (Batch<AccountState>, TraversalStats) {
        let mut out: Batch<AccountState> = (0..accounts.len()).map(|_| Ok(None)).collect();
        let mut disk_keys = Vec::new();
        let mut disk_positions = Vec::new();

        for (i, &acct) in accounts.iter().enumerate() {
            match lookup_account_in_overlays(self.overlays(), acct) {
                OverlayHit::Resolved(opt) => {
                    out[i] = Ok(opt.map(|r| r.account));
                }
                OverlayHit::Fallthrough => {
                    disk_keys.push(DbKey::flat_account(acct));
                    disk_positions.push(i);
                }
            }
        }

        if disk_keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let (disk_res, stats) = tree::multi_get(
            self.published.disk.physical_root,
            self.published.disk.next_id,
            &disk_keys,
            self.store.as_ref(),
            &self.cache,
        );
        for (pos, res) in disk_positions.into_iter().zip(disk_res) {
            out[pos] = match res {
                Ok(Some(bytes)) => FlatAccountRow::decode(&bytes)
                    .map(|r| Some(r.account))
                    .map_err(DbError::from),
                Ok(None) => Ok(None),
                Err(e) => Err(DbError::from(e)),
            };
        }
        (out, stats)
    }

    /// Batched storage slot lookup: resolves overlays first, then schedules unresolved owner
    /// account lookups AND storage slot lookups in the **SAME** level-by-level physical
    /// traversal, joining by owner and `storage_generation` afterward (ARCHITECTURE.md §4).
    pub fn multi_get_storage(&self, keys: &[(AccountHash, SlotHash)]) -> Batch<U256> {
        self.multi_get_storage_with_stats(keys).0
    }

    pub fn multi_get_storage_with_stats(
        &self,
        keys: &[(AccountHash, SlotHash)],
    ) -> (Batch<U256>, TraversalStats) {
        let mut out: Batch<U256> = (0..keys.len()).map(|_| Ok(None)).collect();
        if keys.is_empty() {
            return (out, TraversalStats::default());
        }

        // Step 1: Resolve owners and slots in overlays; collect all disk keys for ONE traversal.
        let mut overlay_owners: HashMap<AccountHash, Option<FlatAccountRow>> = HashMap::new();
        let mut disk_owner_index: HashMap<AccountHash, usize> = HashMap::new();
        let mut disk_keys: Vec<DbKey> = Vec::new();

        enum SlotState {
            ImmediateNone,
            OverlayRow(FlatStorageRow),
            DiskIndex(usize),
        }
        let mut slot_states: Vec<SlotState> = Vec::with_capacity(keys.len());

        for &(owner, slot) in keys {
            // Check owner in overlays first (memoized per unique owner).
            if !overlay_owners.contains_key(&owner) && !disk_owner_index.contains_key(&owner) {
                match lookup_account_in_overlays(self.overlays(), owner) {
                    OverlayHit::Resolved(opt) => {
                        overlay_owners.insert(owner, opt);
                    }
                    OverlayHit::Fallthrough => {
                        let idx = disk_keys.len();
                        disk_keys.push(DbKey::flat_account(owner));
                        disk_owner_index.insert(owner, idx);
                    }
                }
            }

            // If owner is known deleted in overlays, slot is immediately absent.
            if matches!(overlay_owners.get(&owner), Some(None)) {
                slot_states.push(SlotState::ImmediateNone);
                continue;
            }

            match lookup_storage_slot_in_overlays(self.overlays(), owner, slot) {
                OverlayHit::Resolved(None) => slot_states.push(SlotState::ImmediateNone),
                OverlayHit::Resolved(Some(row)) => slot_states.push(SlotState::OverlayRow(row)),
                OverlayHit::Fallthrough => {
                    let idx = disk_keys.len();
                    disk_keys.push(DbKey::flat_storage(owner, slot));
                    slot_states.push(SlotState::DiskIndex(idx));
                }
            }
        }

        // Step 2: Single combined physical traversal for both owners and slots!
        let (disk_res, stats) = if disk_keys.is_empty() {
            (Vec::new(), TraversalStats::default())
        } else {
            tree::multi_get(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
            )
        };

        // Decode disk owners once.
        let mut resolved_disk_owners: HashMap<AccountHash, Result<Option<FlatAccountRow>>> =
            HashMap::with_capacity(disk_owner_index.len());
        for (owner, idx) in disk_owner_index {
            let decoded = match &disk_res[idx] {
                Ok(Some(bytes)) => FlatAccountRow::decode(bytes)
                    .map(Some)
                    .map_err(DbError::from),
                Ok(None) => Ok(None),
                Err(e) => Err(DbError::Tree(clone_tree_err(e))),
            };
            resolved_disk_owners.insert(owner, decoded);
        }

        // Step 3: Join each slot with its owner's storage_generation.
        for (i, ((owner, _), state)) in keys.iter().zip(slot_states).enumerate() {
            let owner_gen = if let Some(opt) = overlay_owners.get(owner) {
                match opt {
                    Some(r) => Ok(Some(r.storage_generation)),
                    None => Ok(None),
                }
            } else {
                match resolved_disk_owners.get(owner).unwrap() {
                    Ok(Some(r)) => Ok(Some(r.storage_generation)),
                    Ok(None) => Ok(None),
                    Err(e) => Err(clone_db_err(e)),
                }
            };

            let owner_gen = match owner_gen {
                Ok(Some(g)) => g,
                Ok(None) => {
                    out[i] = Ok(None);
                    continue;
                }
                Err(e) => {
                    out[i] = Err(e);
                    continue;
                }
            };

            out[i] = match state {
                SlotState::ImmediateNone => Ok(None),
                SlotState::OverlayRow(row) => {
                    if row.storage_generation == owner_gen {
                        Ok(Some(row.value))
                    } else {
                        Ok(None)
                    }
                }
                SlotState::DiskIndex(idx) => match &disk_res[idx] {
                    Ok(Some(bytes)) => match FlatStorageRow::decode(bytes) {
                        Ok(row) if row.storage_generation == owner_gen => Ok(Some(row.value)),
                        Ok(_) => Ok(None),
                        Err(e) => Err(DbError::from(e)),
                    },
                    Ok(None) => Ok(None),
                    Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                },
            };
        }

        (out, stats)
    }

    /// Batched MPT node lookup (combining state and storage nodes + owner checks in ONE traversal).
    pub fn multi_get_trie_nodes(&self, keys: &[NodeKey]) -> Batch<Bytes> {
        self.multi_get_trie_nodes_with_stats(keys).0
    }

    pub fn multi_get_trie_nodes_with_stats(
        &self,
        keys: &[NodeKey],
    ) -> (Batch<Bytes>, TraversalStats) {
        let mut out: Batch<Bytes> = (0..keys.len()).map(|_| Ok(None)).collect();
        if keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let mut overlay_owners: HashMap<AccountHash, Option<FlatAccountRow>> = HashMap::new();
        let mut disk_owner_index: HashMap<AccountHash, usize> = HashMap::new();
        let mut disk_keys: Vec<DbKey> = Vec::new();

        enum NodeState {
            Immediate(Result<Option<Bytes>>),
            OverlayStorageNode {
                owner: AccountHash,
                is_root: bool,
                row: Option<StorageNodeRow>,
            },
            DiskStateNode(usize),
            DiskStorageNode {
                owner: AccountHash,
                is_root: bool,
                idx: usize,
            },
        }
        let mut node_states: Vec<NodeState> = Vec::with_capacity(keys.len());

        for key in keys {
            match key {
                NodeKey::State(path) => {
                    let db_key = match DbKey::state_node(*path) {
                        Ok(k) => k,
                        Err(e) => {
                            node_states.push(NodeState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    match lookup_state_node_in_overlays(self.overlays(), path) {
                        OverlayHit::Resolved(opt) => {
                            node_states.push(NodeState::Immediate(Ok(opt.map(|n| n.rlp))));
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            node_states.push(NodeState::DiskStateNode(idx));
                        }
                    }
                }
                NodeKey::Storage { account, path } => {
                    let db_key = match DbKey::storage_node(*account, *path) {
                        Ok(k) => k,
                        Err(e) => {
                            node_states.push(NodeState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    if !overlay_owners.contains_key(account)
                        && !disk_owner_index.contains_key(account)
                    {
                        match lookup_account_in_overlays(self.overlays(), *account) {
                            OverlayHit::Resolved(opt) => {
                                overlay_owners.insert(*account, opt);
                            }
                            OverlayHit::Fallthrough => {
                                let idx = disk_keys.len();
                                disk_keys.push(DbKey::flat_account(*account));
                                disk_owner_index.insert(*account, idx);
                            }
                        }
                    }
                    let is_root = path.is_empty();
                    match lookup_storage_node_in_overlays(self.overlays(), *account, path) {
                        OverlayHit::Resolved(opt) => {
                            node_states.push(NodeState::OverlayStorageNode {
                                owner: *account,
                                is_root,
                                row: opt,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            node_states.push(NodeState::DiskStorageNode {
                                owner: *account,
                                is_root,
                                idx,
                            });
                        }
                    }
                }
            }
        }

        let (disk_res, stats) = if disk_keys.is_empty() {
            (Vec::new(), TraversalStats::default())
        } else {
            tree::multi_get(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
            )
        };

        let mut resolved_disk_owners: HashMap<AccountHash, Result<Option<FlatAccountRow>>> =
            HashMap::with_capacity(disk_owner_index.len());
        for (owner, idx) in disk_owner_index {
            let decoded = match &disk_res[idx] {
                Ok(Some(bytes)) => FlatAccountRow::decode(bytes)
                    .map(Some)
                    .map_err(DbError::from),
                Ok(None) => Ok(None),
                Err(e) => Err(DbError::Tree(clone_tree_err(e))),
            };
            resolved_disk_owners.insert(owner, decoded);
        }

        for (i, st) in node_states.into_iter().enumerate() {
            out[i] = match st {
                NodeState::Immediate(r) => r,
                NodeState::DiskStateNode(idx) => match &disk_res[idx] {
                    Ok(Some(bytes)) => NodeValue::decode(bytes)
                        .map(|n| Some(n.rlp))
                        .map_err(DbError::from),
                    Ok(None) => Ok(None),
                    Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                },
                NodeState::OverlayStorageNode {
                    owner,
                    is_root,
                    row,
                } => {
                    let owner_res = resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners);
                    match owner_res {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => match row {
                            Some(sr) if sr.storage_generation == owner_row.storage_generation => {
                                Ok(Some(sr.node.rlp))
                            }
                            _ if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH => {
                                Ok(Some(Bytes::from_static(&[0x80])))
                            }
                            _ => Ok(None),
                        },
                    }
                }
                NodeState::DiskStorageNode {
                    owner,
                    is_root,
                    idx,
                } => {
                    let owner_res = resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners);
                    match owner_res {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => match &disk_res[idx] {
                            Ok(Some(bytes)) => match StorageNodeRow::decode(bytes) {
                                Ok(sr) if sr.storage_generation == owner_row.storage_generation => {
                                    Ok(Some(sr.node.rlp))
                                }
                                Ok(_)
                                    if is_root
                                        && owner_row.account.storage_root == EMPTY_TRIE_HASH =>
                                {
                                    Ok(Some(Bytes::from_static(&[0x80])))
                                }
                                Ok(_) => Ok(None),
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None)
                                if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH =>
                            {
                                Ok(Some(Bytes::from_static(&[0x80])))
                            }
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                        },
                    }
                }
            };
        }

        (out, stats)
    }

    /// `TrieDB`-boundary lookup accepting ethrex terminated nibble keys and returning:
    /// - full canonical `AccountState` RLP for terminated flat account keys (ARCHITECTURE.md §1),
    /// - canonical RLP-encoded minimal storage value for terminated flat storage keys,
    /// - raw MPT node RLP for state/storage node keys.
    pub fn trie_db_get(&self, ethrex_nibbles: &[u8]) -> Result<Option<Bytes>> {
        let mut batch = self.multi_get_trie_db_keys(&[ethrex_nibbles]);
        batch.pop().unwrap()
    }

    /// Batched `TrieDB`-boundary lookup accepting arbitrary mixed ethrex nibble keys (flat accounts,
    /// flat storage slots, state MPT nodes, and storage MPT nodes), resolving ALL disk misses and
    /// storage owner checks in **ONE combined level-by-level physical traversal** while preserving
    /// input order, duplicates, misses, and per-key errors.
    pub fn multi_get_trie_db_keys(&self, ethrex_keys: &[&[u8]]) -> Batch<Bytes> {
        self.multi_get_trie_db_keys_with_stats(ethrex_keys).0
    }

    pub fn multi_get_trie_db_keys_with_stats(
        &self,
        ethrex_keys: &[&[u8]],
    ) -> (Batch<Bytes>, TraversalStats) {
        let mut out: Batch<Bytes> = (0..ethrex_keys.len()).map(|_| Ok(None)).collect();
        if ethrex_keys.is_empty() {
            return (out, TraversalStats::default());
        }

        let mut overlay_owners: HashMap<AccountHash, Option<FlatAccountRow>> = HashMap::new();
        let mut disk_owner_index: HashMap<AccountHash, usize> = HashMap::new();
        let mut disk_keys: Vec<DbKey> = Vec::new();

        enum EntryState {
            Immediate(Result<Option<Bytes>>),
            DiskFlatAccount(usize),
            OverlayFlatStorage {
                owner: AccountHash,
                row: FlatStorageRow,
            },
            DiskFlatStorage {
                owner: AccountHash,
                idx: usize,
            },
            DiskStateNode(usize),
            OverlayStorageNode {
                owner: AccountHash,
                is_root: bool,
                row: Option<StorageNodeRow>,
            },
            DiskStorageNode {
                owner: AccountHash,
                is_root: bool,
                idx: usize,
            },
        }

        let mut states: Vec<EntryState> = Vec::with_capacity(ethrex_keys.len());

        let ensure_owner = |owner: AccountHash,
                            overlays: &[Arc<CommitOverlay>],
                            overlay_owners: &mut HashMap<AccountHash, Option<FlatAccountRow>>,
                            disk_owner_index: &mut HashMap<AccountHash, usize>,
                            disk_keys: &mut Vec<DbKey>| {
            if !overlay_owners.contains_key(&owner) && !disk_owner_index.contains_key(&owner) {
                match lookup_account_in_overlays(overlays, owner) {
                    OverlayHit::Resolved(opt) => {
                        overlay_owners.insert(owner, opt);
                    }
                    OverlayHit::Fallthrough => {
                        let idx = disk_keys.len();
                        disk_keys.push(DbKey::flat_account(owner));
                        disk_owner_index.insert(owner, idx);
                    }
                }
            }
        };

        for &raw in ethrex_keys {
            let translated = match translate_ethrex_key(raw) {
                Ok(t) => t,
                Err(e) => {
                    states.push(EntryState::Immediate(Err(DbError::Diff(e))));
                    continue;
                }
            };

            match translated {
                TranslatedEthrexKey::FlatAccount(acct) => {
                    match lookup_account_in_overlays(self.overlays(), acct) {
                        OverlayHit::Resolved(opt) => {
                            let encoded = opt.map(|r| Bytes::from(r.account.encode_rlp()));
                            states.push(EntryState::Immediate(Ok(encoded)));
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(DbKey::flat_account(acct));
                            states.push(EntryState::DiskFlatAccount(idx));
                        }
                    }
                }
                TranslatedEthrexKey::FlatStorage { account, slot } => {
                    ensure_owner(
                        account,
                        self.overlays(),
                        &mut overlay_owners,
                        &mut disk_owner_index,
                        &mut disk_keys,
                    );
                    if matches!(overlay_owners.get(&account), Some(None)) {
                        states.push(EntryState::Immediate(Ok(None)));
                        continue;
                    }
                    match lookup_storage_slot_in_overlays(self.overlays(), account, slot) {
                        OverlayHit::Resolved(None) => states.push(EntryState::Immediate(Ok(None))),
                        OverlayHit::Resolved(Some(row)) => {
                            states.push(EntryState::OverlayFlatStorage {
                                owner: account,
                                row,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(DbKey::flat_storage(account, slot));
                            states.push(EntryState::DiskFlatStorage {
                                owner: account,
                                idx,
                            });
                        }
                    }
                }
                TranslatedEthrexKey::StateNode(path) => {
                    let db_key = match DbKey::state_node(path) {
                        Ok(k) => k,
                        Err(e) => {
                            states.push(EntryState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    match lookup_state_node_in_overlays(self.overlays(), &path) {
                        OverlayHit::Resolved(opt) => {
                            states.push(EntryState::Immediate(Ok(opt.map(|n| n.rlp))));
                        }
                        OverlayHit::Fallthrough => {
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            states.push(EntryState::DiskStateNode(idx));
                        }
                    }
                }
                TranslatedEthrexKey::StorageNode { account, path } => {
                    let db_key = match DbKey::storage_node(account, path) {
                        Ok(k) => k,
                        Err(e) => {
                            states.push(EntryState::Immediate(Err(DbError::Diff(
                                DiffError::Key(e),
                            ))));
                            continue;
                        }
                    };
                    let is_root = path.is_empty();
                    match lookup_storage_node_in_overlays(self.overlays(), account, &path) {
                        OverlayHit::Resolved(None) if !is_root => {
                            states.push(EntryState::Immediate(Ok(None)));
                        }
                        OverlayHit::Resolved(opt) => {
                            ensure_owner(
                                account,
                                self.overlays(),
                                &mut overlay_owners,
                                &mut disk_owner_index,
                                &mut disk_keys,
                            );
                            states.push(EntryState::OverlayStorageNode {
                                owner: account,
                                is_root,
                                row: opt,
                            });
                        }
                        OverlayHit::Fallthrough => {
                            ensure_owner(
                                account,
                                self.overlays(),
                                &mut overlay_owners,
                                &mut disk_owner_index,
                                &mut disk_keys,
                            );
                            let idx = disk_keys.len();
                            disk_keys.push(db_key);
                            states.push(EntryState::DiskStorageNode {
                                owner: account,
                                is_root,
                                idx,
                            });
                        }
                    }
                }
            }
        }

        let (disk_res, stats) = if disk_keys.is_empty() {
            (Vec::new(), TraversalStats::default())
        } else {
            tree::multi_get(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
            )
        };

        let mut resolved_disk_owners: HashMap<AccountHash, Result<Option<FlatAccountRow>>> =
            HashMap::with_capacity(disk_owner_index.len());
        for (owner, idx) in disk_owner_index {
            let decoded = match &disk_res[idx] {
                Ok(Some(bytes)) => FlatAccountRow::decode(bytes)
                    .map(Some)
                    .map_err(DbError::from),
                Ok(None) => Ok(None),
                Err(e) => Err(DbError::Tree(clone_tree_err(e))),
            };
            resolved_disk_owners.insert(owner, decoded);
        }

        let encode_slot_rlp = |v: U256| -> Bytes {
            let mut buf = Vec::with_capacity(34);
            crate::codec::rlp_encode_u256(&v, &mut buf);
            Bytes::from(buf)
        };

        for (i, st) in states.into_iter().enumerate() {
            out[i] = match st {
                EntryState::Immediate(r) => r,
                EntryState::DiskFlatAccount(idx) => match &disk_res[idx] {
                    Ok(Some(bytes)) => FlatAccountRow::decode(bytes)
                        .map(|r| Some(Bytes::from(r.account.encode_rlp())))
                        .map_err(DbError::from),
                    Ok(None) => Ok(None),
                    Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                },
                EntryState::OverlayFlatStorage { owner, row } => {
                    match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                        Err(e) => Err(e),
                        Ok(Some(owner_row))
                            if row.storage_generation == owner_row.storage_generation =>
                        {
                            Ok(Some(encode_slot_rlp(row.value)))
                        }
                        Ok(_) => Ok(None),
                    }
                }
                EntryState::DiskFlatStorage { owner, idx } => {
                    match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                        Err(e) => Err(e),
                        Ok(None) => Ok(None),
                        Ok(Some(owner_row)) => match &disk_res[idx] {
                            Ok(Some(bytes)) => match FlatStorageRow::decode(bytes) {
                                Ok(row)
                                    if row.storage_generation == owner_row.storage_generation =>
                                {
                                    Ok(Some(encode_slot_rlp(row.value)))
                                }
                                Ok(_) => Ok(None),
                                Err(e) => Err(DbError::from(e)),
                            },
                            Ok(None) => Ok(None),
                            Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                        },
                    }
                }
                EntryState::DiskStateNode(idx) => match &disk_res[idx] {
                    Ok(Some(bytes)) => NodeValue::decode(bytes)
                        .map(|n| Some(n.rlp))
                        .map_err(DbError::from),
                    Ok(None) => Ok(None),
                    Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                },
                EntryState::OverlayStorageNode {
                    owner,
                    is_root,
                    row,
                } => match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                    Err(e) => Err(e),
                    Ok(None) => Ok(None),
                    Ok(Some(owner_row)) => match row {
                        Some(sr) if sr.storage_generation == owner_row.storage_generation => {
                            Ok(Some(sr.node.rlp))
                        }
                        _ if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH => {
                            Ok(Some(Bytes::from_static(&[0x80])))
                        }
                        _ => Ok(None),
                    },
                },
                EntryState::DiskStorageNode {
                    owner,
                    is_root,
                    idx,
                } => match resolve_owner_ref(&owner, &overlay_owners, &resolved_disk_owners) {
                    Err(e) => Err(e),
                    Ok(None) => Ok(None),
                    Ok(Some(owner_row)) => match &disk_res[idx] {
                        Ok(Some(bytes)) => match StorageNodeRow::decode(bytes) {
                            Ok(sr) if sr.storage_generation == owner_row.storage_generation => {
                                Ok(Some(sr.node.rlp))
                            }
                            Ok(_)
                                if is_root
                                    && owner_row.account.storage_root == EMPTY_TRIE_HASH =>
                            {
                                Ok(Some(Bytes::from_static(&[0x80])))
                            }
                            Ok(_) => Ok(None),
                            Err(e) => Err(DbError::from(e)),
                        },
                        Ok(None)
                            if is_root && owner_row.account.storage_root == EMPTY_TRIE_HASH =>
                        {
                            Ok(Some(Bytes::from_static(&[0x80])))
                        }
                        Ok(None) => Ok(None),
                        Err(e) => Err(DbError::Tree(clone_tree_err(e))),
                    },
                },
            };
        }

        (out, stats)
    }
}

impl ParentStateView for ReadSnapshot {
    fn parent_account(
        &self,
        account: AccountHash,
    ) -> std::result::Result<Option<FlatAccountRow>, DiffError> {
        self.account_row(account)
            .map_err(|e| DiffError::ParentRead(e.to_string()))
    }

    fn parent_accounts_batch(
        &self,
        accounts: &[AccountHash],
    ) -> std::result::Result<Vec<Option<FlatAccountRow>>, DiffError> {
        let mut out: Vec<Option<FlatAccountRow>> = vec![None; accounts.len()];
        let mut disk_keys = Vec::new();
        let mut disk_positions = Vec::new();
        for (i, &acct) in accounts.iter().enumerate() {
            match lookup_account_in_overlays(self.overlays(), acct) {
                OverlayHit::Resolved(opt) => out[i] = opt,
                OverlayHit::Fallthrough => {
                    disk_keys.push(DbKey::flat_account(acct));
                    disk_positions.push(i);
                }
            }
        }
        if !disk_keys.is_empty() {
            let (disk_res, _) = tree::multi_get(
                self.published.disk.physical_root,
                self.published.disk.next_id,
                &disk_keys,
                self.store.as_ref(),
                &self.cache,
            );
            for (pos, res) in disk_positions.into_iter().zip(disk_res) {
                let bytes_opt = res.map_err(|e| DiffError::ParentRead(e.to_string()))?;
                out[pos] = match bytes_opt {
                    Some(b) => Some(FlatAccountRow::decode(&b)?),
                    None => None,
                };
            }
        }
        Ok(out)
    }

    fn parent_state_node(
        &self,
        path: &NibblePath,
    ) -> std::result::Result<Option<NodeValue>, DiffError> {
        match lookup_state_node_in_overlays(self.overlays(), path) {
            OverlayHit::Resolved(opt) => Ok(opt),
            OverlayHit::Fallthrough => {
                let key = DbKey::state_node(*path)?;
                let (mut res, _) = tree::multi_get(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &[key],
                    self.store.as_ref(),
                    &self.cache,
                );
                match res
                    .pop()
                    .unwrap()
                    .map_err(|e| DiffError::ParentRead(e.to_string()))?
                {
                    Some(bytes) => Ok(Some(NodeValue::decode(&bytes)?)),
                    None => Ok(None),
                }
            }
        }
    }

    fn parent_storage_node(
        &self,
        account: AccountHash,
        path: &NibblePath,
    ) -> std::result::Result<Option<StorageNodeRow>, DiffError> {
        let Some(owner) = self.parent_account(account)? else {
            return Ok(None);
        };
        match lookup_storage_node_in_overlays(self.overlays(), account, path) {
            OverlayHit::Resolved(opt) => Ok(opt.filter(|r| r.storage_generation == owner.storage_generation)),
            OverlayHit::Fallthrough => {
                let key = DbKey::storage_node(account, *path)?;
                let (mut res, _) = tree::multi_get(
                    self.published.disk.physical_root,
                    self.published.disk.next_id,
                    &[key],
                    self.store.as_ref(),
                    &self.cache,
                );
                match res
                    .pop()
                    .unwrap()
                    .map_err(|e| DiffError::ParentRead(e.to_string()))?
                {
                    Some(bytes) => {
                        let sr = StorageNodeRow::decode(&bytes)?;
                        if sr.storage_generation == owner.storage_generation {
                            Ok(Some(sr))
                        } else {
                            Ok(None)
                        }
                    }
                    None => Ok(None),
                }
            }
        }
    }
}

struct EmptyParentView;

impl ParentStateView for EmptyParentView {
    fn parent_account(
        &self,
        _account: AccountHash,
    ) -> std::result::Result<Option<FlatAccountRow>, DiffError> {
        Ok(None)
    }

    fn parent_state_node(
        &self,
        _path: &NibblePath,
    ) -> std::result::Result<Option<NodeValue>, DiffError> {
        Ok(None)
    }

    fn parent_storage_node(
        &self,
        _account: AccountHash,
        _path: &NibblePath,
    ) -> std::result::Result<Option<StorageNodeRow>, DiffError> {
        Ok(None)
    }
}

fn resolve_owner_ref(
    owner: &AccountHash,
    overlay_owners: &HashMap<AccountHash, Option<FlatAccountRow>>,
    disk_owners: &HashMap<AccountHash, Result<Option<FlatAccountRow>>>,
) -> Result<Option<FlatAccountRow>> {
    if let Some(opt) = overlay_owners.get(owner) {
        return Ok(*opt);
    }
    match disk_owners.get(owner).unwrap() {
        Ok(opt) => Ok(*opt),
        Err(e) => Err(clone_db_err(e)),
    }
}

fn clone_tree_err(e: &TreeError) -> TreeError {
    match e {
        TreeError::Io(io) => TreeError::Io(io.clone_kind()),
        TreeError::Page(p) => TreeError::Page(p.clone()),
        TreeError::ValueTooLarge(n) => TreeError::ValueTooLarge(*n),
        TreeError::LevelMismatch { expected, actual } => TreeError::LevelMismatch {
            expected: *expected,
            actual: *actual,
        },
    }
}

fn clone_db_err(e: &DbError) -> DbError {
    match e {
        DbError::Io(io) => DbError::Io(io.clone_kind()),
        DbError::Page(p) => DbError::Page(p.clone()),
        DbError::Codec(c) => DbError::Codec(c.clone()),
        DbError::Tree(t) => DbError::Tree(clone_tree_err(t)),
        DbError::StateUnavailable => DbError::StateUnavailable,
        DbError::WriterTainted => DbError::WriterTainted,
        other => DbError::Io(IoError::Injected(other.to_string())),
    }
}
