#![forbid(unsafe_code)]

//! Milestones `S8` + `S10`:
//! - `S8`: Deterministic CrashMonkey / ALICE `fsync`-barrier power-cut simulator over `PageStore`
//!   replaying chronologically exact, deduplicated crash images (dropped, prefix, exhaustive small
//!   subsets, reordered subsets, 512-byte sector tears, genuinely mixed sub-sector tears, and
//!   chronological `ensure_len`/`truncate_len` transitions) across every `sync_data` barrier epoch
//!   of Format v6 checkpoints, compaction + physical tail-shrink, `V6ShardedBulkSession`, and
//!   real-FS sidecar publication states.
//! - `S10`: Systematic 1-bit disk bit-rot chaos suite (`byte ^= (1 << bit)`) across Format v6
//!   `ethrexdb.dat` (active/backup/dual `RootPage`, `FanOut`, `BranchV3`, `DataV5`, `FreeList`),
//!   `CodeSlab` (`ethrexdb.code` + `.cidx`, including interior bit-rot with missing/stale `.cidx`),
//!   `.lidx`, `.sflt`, and `.hotpages` sidecars — asserting zero silent corruption on direct cold
//!   point reads and 100% fail-closed detection.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use tempfile::tempdir;

use ethrexdb::page::{FanOutPageView, FreeListPage, KvPageView, OrdinaryHeader, PageKind};
use ethrexdb::sim::{SimRng, oracle_state_root, oracle_storage_root};
use ethrexdb::{
    AccountHash, AccountState, AlignedPage, At, BlockId, BulkConfig, BulkError, CodeSlab, Config,
    Database, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, FaultInjectingMemoryStore, FlatBlockUpdate, H256,
    IoError, IoStatsSnapshot, PAGE_SIZE, PageId, PageStore, PosixFileStore, ReadBatch, RootPage,
    SHARD_RANGES_16, SlotHash, U256, V6ShardedBulkSession, WritePage, default_hot_pages_path,
    default_lidx_path, keccak256,
};

const SECTOR_SIZE: usize = 512;
const SECTORS_PER_PAGE: usize = PAGE_SIZE / SECTOR_SIZE;

// ============================================================================
// Deterministic ALICE / CrashMonkey fsync-Barrier Recorder & Crash Image Store
// ============================================================================

#[derive(Clone)]
enum AliceOp {
    WritePage {
        page_id: PageId,
        data: Box<[u8; PAGE_SIZE]>,
    },
    EnsureLen {
        pages: u64,
    },
    TruncateLen {
        pages: u64,
    },
    SyncData,
}

#[derive(Clone, Copy, Debug)]
enum LengthPolicy {
    /// Un-synced file extensions are lost on power cut (i_size stays bounded by pre-epoch length,
    /// subject to any earlier applied chronological truncates).
    StableLen,
    /// File length extends only as far as the highest persisted write in the crash subset.
    ExtendedToWritten,
    /// Un-synced `ensure_len` metadata survived while unpersisted pages remain zeroed.
    FullPendingLen,
}

struct BarrierEpoch {
    /// Exact durable disk image at the start of this epoch (right after the previous `SyncData`).
    base_image: Vec<u8>,
    /// All non-sync operations issued before the closing `SyncData` (or before end-of-trace).
    ops: Vec<AliceOp>,
    /// True if this epoch was closed by a completed `SyncData` barrier.
    closed_by_sync: bool,
}

struct RecorderInner {
    /// Live disk image visible to reads (includes un-synced writes, matching Linux page cache).
    live: Vec<u8>,
    /// Chronological operation log for ALICE crash-image generation.
    ops: Vec<AliceOp>,
    read_pages: u64,
    write_pages: u64,
    sync_calls: u64,
}

/// Deterministic `PageStore` recording every `write_pages`, `ensure_len`, `truncate_len`, and
/// `sync_data` barrier in exact submission order.
struct AliceBarrierRecorder {
    inner: Mutex<RecorderInner>,
    instance_id: u64,
}

impl AliceBarrierRecorder {
    fn new() -> Self {
        Self {
            inner: Mutex::new(RecorderInner {
                live: Vec::new(),
                ops: Vec::new(),
                read_pages: 0,
                write_pages: 0,
                sync_calls: 0,
            }),
            instance_id: FaultInjectingMemoryStore::new().instance_id(),
        }
    }

    fn barrier_epochs(&self) -> Vec<BarrierEpoch> {
        let g = self.inner.lock().unwrap();
        let mut epochs = Vec::new();
        let mut stable = Vec::<u8>::new();
        let mut cur_ops = Vec::new();

        for op in &g.ops {
            match op {
                AliceOp::SyncData => {
                    let next_stable = apply_ops_completely(&stable, &cur_ops);
                    epochs.push(BarrierEpoch {
                        base_image: stable,
                        ops: std::mem::take(&mut cur_ops),
                        closed_by_sync: true,
                    });
                    stable = next_stable;
                }
                other => cur_ops.push(other.clone()),
            }
        }
        if !cur_ops.is_empty() {
            epochs.push(BarrierEpoch {
                base_image: stable,
                ops: cur_ops,
                closed_by_sync: false,
            });
        }
        epochs
    }

    fn snapshot_live_bytes(&self) -> Vec<u8> {
        self.inner.lock().unwrap().live.clone()
    }
}

fn apply_ops_completely(base: &[u8], ops: &[AliceOp]) -> Vec<u8> {
    let mut img = base.to_vec();
    for op in ops {
        match op {
            AliceOp::EnsureLen { pages } => {
                let target = (*pages as usize) * PAGE_SIZE;
                if img.len() < target {
                    img.resize(target, 0);
                }
            }
            AliceOp::WritePage { page_id, data } => {
                let off = (*page_id as usize) * PAGE_SIZE;
                if img.len() < off + PAGE_SIZE {
                    img.resize(off + PAGE_SIZE, 0);
                }
                img[off..off + PAGE_SIZE].copy_from_slice(data.as_slice());
            }
            AliceOp::TruncateLen { pages } => {
                let target = (*pages as usize) * PAGE_SIZE;
                if img.len() > target {
                    img.truncate(target);
                }
            }
            AliceOp::SyncData => {}
        }
    }
    img
}

/// Synthesize a legal chronological ALICE crash image from `epoch.base_image`.
///
/// Replays `EnsureLen`, `WritePage`, and `TruncateLen` strictly in chronological submission order
/// so a shrink followed by regrowth properly zero-fills the discarded region, and an earlier no-op
/// `TruncateLen` never discards later selected writes!
fn build_crash_image(
    epoch: &BarrierEpoch,
    selected_writes: &BTreeMap<usize, u8>,
    len_policy: LengthPolicy,
    apply_truncates: bool,
) -> Vec<u8> {
    let mut img = epoch.base_image.clone();
    let mut stable_cap = img.len();
    let mut write_idx = 0usize;

    for op in &epoch.ops {
        match op {
            AliceOp::EnsureLen { pages } => {
                let target = (*pages as usize) * PAGE_SIZE;
                if matches!(len_policy, LengthPolicy::FullPendingLen) && img.len() < target {
                    img.resize(target, 0);
                }
            }
            AliceOp::WritePage { page_id, data } => {
                let idx = write_idx;
                write_idx += 1;
                let Some(&sector_mask) = selected_writes.get(&idx) else {
                    continue;
                };
                if sector_mask == 0 {
                    continue;
                }
                let page_off = (*page_id as usize) * PAGE_SIZE;
                match len_policy {
                    LengthPolicy::StableLen => {
                        if page_off + PAGE_SIZE > stable_cap {
                            continue;
                        }
                        if img.len() < page_off + PAGE_SIZE {
                            img.resize(page_off + PAGE_SIZE, 0);
                        }
                    }
                    LengthPolicy::ExtendedToWritten | LengthPolicy::FullPendingLen => {
                        if img.len() < page_off + PAGE_SIZE {
                            img.resize(page_off + PAGE_SIZE, 0);
                        }
                    }
                }
                for s in 0..SECTORS_PER_PAGE {
                    if (sector_mask & (1u8 << s)) != 0 {
                        let s_off = s * SECTOR_SIZE;
                        img[page_off + s_off..page_off + s_off + SECTOR_SIZE]
                            .copy_from_slice(&data[s_off..s_off + SECTOR_SIZE]);
                    }
                }
            }
            AliceOp::TruncateLen { pages } => {
                if apply_truncates {
                    let target = (*pages as usize) * PAGE_SIZE;
                    if img.len() > target {
                        img.truncate(target);
                    }
                    stable_cap = stable_cap.min(target);
                }
            }
            AliceOp::SyncData => {}
        }
    }
    img
}

impl PageStore for AliceBarrierRecorder {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        let mut g = self.inner.lock().unwrap();
        let mut outcomes = Vec::with_capacity(ids.len());
        for &pid in ids {
            let off = (pid as usize)
                .checked_mul(PAGE_SIZE)
                .ok_or(IoError::OffsetOverflow(pid))?;
            if off >= g.live.len() {
                outcomes.push(Err(IoError::UnexpectedEof {
                    page_id: pid,
                    got: 0,
                }));
            } else if off + PAGE_SIZE > g.live.len() {
                outcomes.push(Err(IoError::UnexpectedEof {
                    page_id: pid,
                    got: g.live.len() - off,
                }));
            } else {
                let mut page = AlignedPage::zeroed();
                page.0.copy_from_slice(&g.live[off..off + PAGE_SIZE]);
                outcomes.push(Ok(Arc::new(page)));
            }
            g.read_pages += 1;
        }
        Ok(ReadBatch { outcomes })
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        let mut g = self.inner.lock().unwrap();
        for wp in pages {
            let off = (wp.id as usize)
                .checked_mul(PAGE_SIZE)
                .ok_or(IoError::OffsetOverflow(wp.id))?;
            if g.live.len() < off + PAGE_SIZE {
                g.live.resize(off + PAGE_SIZE, 0);
            }
            g.live[off..off + PAGE_SIZE].copy_from_slice(&wp.data.0);
            g.ops.push(AliceOp::WritePage {
                page_id: wp.id,
                data: Box::new(wp.data.0),
            });
            g.write_pages += 1;
        }
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        let mut g = self.inner.lock().unwrap();
        g.ops.push(AliceOp::SyncData);
        g.sync_calls += 1;
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        let target = (pages as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or(IoError::OffsetOverflow(pages))?;
        let mut g = self.inner.lock().unwrap();
        if g.live.len() < target {
            g.live.resize(target, 0);
        }
        g.ops.push(AliceOp::EnsureLen { pages });
        Ok(())
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = (pages as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or(IoError::OffsetOverflow(pages))?;
        let mut g = self.inner.lock().unwrap();
        if g.live.len() > target {
            g.live.truncate(target);
        }
        g.ops.push(AliceOp::TruncateLen { pages });
        Ok(())
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        Ok(self.inner.lock().unwrap().live.len() as u64)
    }

    fn instance_id(&self) -> u64 {
        self.instance_id
    }

    fn stats(&self) -> IoStatsSnapshot {
        let g = self.inner.lock().unwrap();
        IoStatsSnapshot {
            read_calls: g.read_pages,
            write_pages: g.write_pages,
            sync_calls: g.sync_calls,
            ..Default::default()
        }
    }

    fn reset_stats(&self) {
        let mut g = self.inner.lock().unwrap();
        g.read_pages = 0;
        g.write_pages = 0;
        g.sync_calls = 0;
    }
}

struct RawImageState {
    durable: Vec<u8>,
    live: Vec<u8>,
}

/// Mutable in-memory `PageStore` initialized from a raw power-cut / bit-rot disk image that tracks
/// durable vs unsynced writes accurately across `sync_data()`.
struct RawImageStore {
    state: Mutex<RawImageState>,
    instance_id: u64,
}

impl RawImageStore {
    fn new(image: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(RawImageState {
                durable: image.clone(),
                live: image,
            }),
            instance_id: FaultInjectingMemoryStore::new().instance_id(),
        })
    }

    /// Return strictly durable (post-`sync_data`) bytes — dropping any unsynced tail!
    fn clone_durable_bytes(&self) -> Vec<u8> {
        self.state.lock().unwrap().durable.clone()
    }
}

impl PageStore for RawImageStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        let g = self.state.lock().unwrap();
        let mut outcomes = Vec::with_capacity(ids.len());
        for &pid in ids {
            let off = (pid as usize)
                .checked_mul(PAGE_SIZE)
                .ok_or(IoError::OffsetOverflow(pid))?;
            if off >= g.live.len() {
                outcomes.push(Err(IoError::UnexpectedEof {
                    page_id: pid,
                    got: 0,
                }));
            } else if off + PAGE_SIZE > g.live.len() {
                outcomes.push(Err(IoError::UnexpectedEof {
                    page_id: pid,
                    got: g.live.len() - off,
                }));
            } else {
                let mut page = AlignedPage::zeroed();
                page.0.copy_from_slice(&g.live[off..off + PAGE_SIZE]);
                outcomes.push(Ok(Arc::new(page)));
            }
        }
        Ok(ReadBatch { outcomes })
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        let mut g = self.state.lock().unwrap();
        for wp in pages {
            let off = (wp.id as usize)
                .checked_mul(PAGE_SIZE)
                .ok_or(IoError::OffsetOverflow(wp.id))?;
            if g.live.len() < off + PAGE_SIZE {
                g.live.resize(off + PAGE_SIZE, 0);
            }
            g.live[off..off + PAGE_SIZE].copy_from_slice(&wp.data.0);
        }
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        let mut g = self.state.lock().unwrap();
        g.durable = g.live.clone();
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        let target = (pages as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or(IoError::OffsetOverflow(pages))?;
        let mut g = self.state.lock().unwrap();
        if g.live.len() < target {
            g.live.resize(target, 0);
        }
        Ok(())
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = (pages as usize)
            .checked_mul(PAGE_SIZE)
            .ok_or(IoError::OffsetOverflow(pages))?;
        let mut g = self.state.lock().unwrap();
        if g.live.len() > target {
            g.live.truncate(target);
        }
        Ok(())
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        Ok(self.state.lock().unwrap().live.len() as u64)
    }

    fn instance_id(&self) -> u64 {
        self.instance_id
    }

    fn stats(&self) -> IoStatsSnapshot {
        IoStatsSnapshot::default()
    }

    fn reset_stats(&self) {}
}

// ============================================================================
// Shared Oracle & Exact Generation Verification Helpers
// ============================================================================

type AccountMap = BTreeMap<AccountHash, AccountState>;
type StorageMap = BTreeMap<AccountHash, BTreeMap<SlotHash, U256>>;

#[derive(Clone)]
struct CommittedSnapshot {
    generation: u64,
    block: BlockId,
    accounts: AccountMap,
    storage: StorageMap,
}

fn tagged_hash(tag: &str, n: u64) -> H256 {
    let mut buf = Vec::with_capacity(tag.len() + 8);
    buf.extend_from_slice(tag.as_bytes());
    buf.extend_from_slice(&n.to_le_bytes());
    keccak256(&buf)
}

fn cold_config() -> Config {
    Config {
        cache_bytes: 0,
        row_cache_bytes: 0,
        auto_checkpoint: false,
        async_checkpoint: false,
        ..Default::default()
    }
}

/// Independently inspect slots 0 and 1 of a raw disk image to determine the EXACT highest valid
/// `RootPage` generation present on media (or `None` if neither slot is valid).
fn highest_valid_root_gen_on_media(img: &[u8]) -> Option<u64> {
    let mut best = None::<u64>;
    for slot in 0u64..2 {
        let off = (slot as usize) * PAGE_SIZE;
        if img.len() < off + PAGE_SIZE {
            continue;
        }
        let mut page = AlignedPage::zeroed();
        page.0.copy_from_slice(&img[off..off + PAGE_SIZE]);
        if let Ok(root) = RootPage::decode(&page, slot) {
            best = Some(best.map_or(root.generation, |b| b.max(root.generation)));
        }
    }
    best
}

fn verify_full_db_matches_snapshot(
    db: &Database,
    expected: &CommittedSnapshot,
    universe_accts: &[AccountHash],
    universe_slots: &[SlotHash],
    ctx: &str,
) {
    assert_eq!(
        db.durable_head().generation,
        expected.generation,
        "{ctx}: durable generation mismatch (no obsolete rollback permitted!)"
    );
    assert_eq!(
        db.durable_head().block,
        expected.block,
        "{ctx}: durable head block mismatch"
    );
    assert_eq!(
        db.verify_inline_merkle_v2().unwrap_or_else(|e| {
            panic!("{ctx}: verify_inline_merkle_v2 failed: {e}");
        }),
        expected.block.state_root,
        "{ctx}: verify_inline_merkle_v2 state_root mismatch"
    );

    let audit = db
        .audit_allocator()
        .unwrap_or_else(|e| panic!("{ctx}: audit_allocator failed: {e}"));
    assert_eq!(
        audit.live_tree_pages + audit.free_list_meta_pages + audit.free_or_quarantined_pages,
        audit.next_id - 2,
        "{ctx}: allocator page partition leak"
    );

    let snap = db.begin_read(At::Head).expect("begin_read");
    for &acct in universe_accts {
        let want_acct = expected.accounts.get(&acct).map(|st| {
            let mut copy = *st;
            copy.storage_root = expected
                .storage
                .get(&acct)
                .filter(|m| !m.is_empty())
                .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
            copy
        });
        assert_eq!(
            snap.get_account_direct(acct)
                .unwrap_or_else(|e| panic!("{ctx}: get_account_direct failed: {e}")),
            want_acct,
            "{ctx}: account {acct:?} mismatch"
        );
        let acct_slots = expected.storage.get(&acct);
        for &slot in universe_slots {
            let want_slot = acct_slots.and_then(|m| m.get(&slot)).map(|v| v.0);
            assert_eq!(
                snap.get_storage_direct(acct, slot)
                    .unwrap_or_else(|e| panic!("{ctx}: get_storage_direct failed: {e}")),
                want_slot,
                "{ctx}: storage ({acct:?}, {slot:?}) mismatch"
            );
        }
    }
}

/// Prove that a recovered database accepts a brand-new live block commit + checkpoint (verified
/// via strictly durable post-`sync_data` bytes on second reopen!).
fn verify_post_recovery_forward_commit(
    recovered_store: Arc<RawImageStore>,
    recovered_db: Database,
    base: &CommittedSnapshot,
    universe_accts: &[AccountHash],
    universe_slots: &[SlotHash],
    ctx: &str,
) {
    let next_num = base.block.number + 1;
    let next_hash = tagged_hash(&format!("post-recover-{ctx}"), next_num);
    let target_acct = universe_accts[(next_num as usize) % universe_accts.len()];
    let target_slot = universe_slots[(next_num as usize) % universe_slots.len()];

    let mut next_accts = base.accounts.clone();
    let mut next_slots = base.storage.clone();
    let new_state = AccountState {
        nonce: next_num + 900,
        balance: U256::from_u64(next_num * 123_456 + 7),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let new_val = U256::from_u64(next_num * 98_765 + 3);
    next_accts.insert(target_acct, new_state);
    next_slots
        .entry(target_acct)
        .or_default()
        .insert(target_slot, new_val);
    let expected_root = oracle_state_root(&next_accts, &next_slots);

    let rec = recovered_db
        .commit_flat_v2(FlatBlockUpdate {
            parent: base.block,
            block_number: next_num,
            block_hash: next_hash,
            accounts: vec![(target_acct, Some(new_state))],
            storage: vec![(target_acct, vec![(target_slot, Some(new_val))])],
            wiped_storages: vec![],
        })
        .unwrap_or_else(|e| panic!("{ctx}: post-recovery commit failed: {e}"));
    assert_eq!(
        rec.state_root, expected_root,
        "{ctx}: post-recovery state_root mismatch"
    );
    let dur = recovered_db
        .checkpoint_through(next_hash)
        .unwrap_or_else(|e| panic!("{ctx}: post-recovery checkpoint failed: {e}"));
    assert_eq!(dur.generation, base.generation + 1);
    recovered_db.shutdown().expect("shutdown recovered_db");
    drop(recovered_db);

    let final_snap = CommittedSnapshot {
        generation: base.generation + 1,
        block: BlockId {
            number: next_num,
            hash: next_hash,
            state_root: expected_root,
        },
        accounts: next_accts,
        storage: next_slots,
    };
    // Reopen from strictly durable (post-sync_data) bytes!
    let reopen2 = Database::open(
        RawImageStore::new(recovered_store.clone_durable_bytes()),
        cold_config(),
    )
    .unwrap_or_else(|e| panic!("{ctx}: second reopen after forward commit failed: {e}"));
    verify_full_db_matches_snapshot(
        &reopen2,
        &final_snap,
        universe_accts,
        universe_slots,
        &format!("{ctx}-post-forward-reopen"),
    );
    reopen2.shutdown().expect("shutdown reopen2");
}

// ============================================================================
// S8 — CrashMonkey / ALICE fsync-Barrier Power-Cut Simulator
// ============================================================================

#[test]
fn s8_crashmonkey_alice_format_v6_checkpoints_compaction_and_truncate() {
    let recorder = Arc::new(AliceBarrierRecorder::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s8-v6-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(recorder.clone(), cold_config(), genesis).expect("create_v6");

    // Concentrate 128 accounts into 2 shared first-byte prefixes so growth builds deep multi-leaf
    // subtrees and heavy deletes leave adjacent <60%-full sibling leaves that genuinely compact
    // and physically shrink the backing file via `truncate_len`!
    let universe_accts: Vec<AccountHash> = (0..128u64)
        .map(|i| {
            let mut raw = tagged_hash("s8-acct", i).0;
            raw[0] = (i % 2) as u8;
            AccountHash(H256(raw))
        })
        .collect();
    let universe_slots: Vec<SlotHash> = (0..6u64)
        .map(|i| SlotHash(tagged_hash("s8-slot", i)))
        .collect();

    let mut oracle_accts: AccountMap = BTreeMap::new();
    let mut oracle_slots: StorageMap = BTreeMap::new();
    let mut snapshots_by_gen: BTreeMap<u64, CommittedSnapshot> = BTreeMap::new();
    snapshots_by_gen.insert(
        0,
        CommittedSnapshot {
            generation: 0,
            block: genesis,
            accounts: oracle_accts.clone(),
            storage: oracle_slots.clone(),
        },
    );

    let mut rng = SimRng::new(0x58A1_1CE0_2026);
    let mut peak_len_bytes = 0u64;

    // Phase 1 (blocks 1..=4): populate all 128 accounts × 6 slots across 2 checkpoints (gen 1, 2).
    // Phase 2 (blocks 5..=8): SELFDESTRUCT 75% of accounts across 2 checkpoints (gen 3, 4) to
    // create genuine underfilled pages and reclaimable tail extents.
    for blk in 1..=8u64 {
        let parent = db.head_block();
        let bhash = tagged_hash("s8-blk", blk);
        let mut acct_updates: BTreeMap<AccountHash, Option<AccountState>> = BTreeMap::new();
        let mut stor_updates: BTreeMap<AccountHash, Vec<(SlotHash, Option<U256>)>> =
            BTreeMap::new();
        let mut wiped: Vec<AccountHash> = Vec::new();

        if blk <= 4 {
            let start = ((blk - 1) as usize) * 32;
            for k in 0..32usize {
                let a = universe_accts[start + k];
                let st = AccountState {
                    nonce: blk * 10 + k as u64,
                    balance: U256::from_u64(blk * 10_000 + k as u64 + 1),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                };
                oracle_accts.insert(a, st);
                acct_updates.insert(a, Some(st));
                for &s in &universe_slots {
                    let v = U256::from_u64(blk * 1_000 + (rng.next_u64() % 500) + 1);
                    oracle_slots.entry(a).or_default().insert(s, v);
                    stor_updates.entry(a).or_default().push((s, Some(v)));
                }
            }
        } else {
            let start = ((blk - 5) as usize) * 32;
            for k in 0..32usize {
                let a = universe_accts[start + k];
                if k % 4 != 0 && oracle_accts.contains_key(&a) {
                    oracle_accts.remove(&a);
                    oracle_slots.remove(&a);
                    acct_updates.insert(a, None);
                    stor_updates.remove(&a);
                    wiped.push(a);
                } else {
                    let st = AccountState {
                        nonce: blk * 20 + k as u64,
                        balance: U256::from_u64(blk * 50_000 + k as u64 + 3),
                        storage_root: EMPTY_TRIE_HASH,
                        code_hash: EMPTY_KECCAK_HASH,
                    };
                    oracle_accts.insert(a, st);
                    acct_updates.insert(a, Some(st));
                    let s = universe_slots[k % universe_slots.len()];
                    let v = U256::from_u64(blk * 7_777 + k as u64 + 1);
                    oracle_slots.entry(a).or_default().insert(s, v);
                    stor_updates.entry(a).or_default().push((s, Some(v)));
                }
            }
        }

        let rec = db
            .commit_flat_v2(FlatBlockUpdate {
                parent,
                block_number: blk,
                block_hash: bhash,
                accounts: acct_updates.into_iter().collect(),
                storage: stor_updates.into_iter().collect(),
                wiped_storages: wiped,
            })
            .expect("commit_flat_v2");
        let want_root = oracle_state_root(&oracle_accts, &oracle_slots);
        assert_eq!(
            rec.state_root, want_root,
            "block #{blk} state_root mismatch"
        );

        if blk % 2 == 0 {
            let dur = db.checkpoint_through(bhash).expect("checkpoint");
            peak_len_bytes = peak_len_bytes.max(recorder.len_bytes().unwrap());
            snapshots_by_gen.insert(
                dur.generation,
                CommittedSnapshot {
                    generation: dur.generation,
                    block: rec.visible.block,
                    accounts: oracle_accts.clone(),
                    storage: oracle_slots.clone(),
                },
            );
        }
    }

    // Run compaction cycles and prove REAL compaction work AND physical tail-shrink (`truncate_len`)!
    let mut total_pages_merged = 0u64;
    let mut total_pages_freed = 0u64;
    for _ in 0..3 {
        let rep = db.compact_underfilled_pages(95, 128).expect("compaction");
        total_pages_merged += rep.pages_merged;
        total_pages_freed += rep.pages_freed;
        let dur = db.durable_head();
        snapshots_by_gen
            .entry(dur.generation)
            .or_insert_with(|| CommittedSnapshot {
                generation: dur.generation,
                block: dur.block,
                accounts: oracle_accts.clone(),
                storage: oracle_slots.clone(),
            });
    }
    let final_len_bytes = recorder.len_bytes().unwrap();
    let final_durable_gen = db.durable_head().generation;
    db.shutdown().expect("shutdown");

    assert!(
        total_pages_merged > 0 || total_pages_freed > 0,
        "compaction must perform real work (merged={total_pages_merged}, freed={total_pages_freed})"
    );
    assert!(
        final_len_bytes < peak_len_bytes,
        "compaction must physically shrink backing file (peak={peak_len_bytes}, final={final_len_bytes})"
    );

    let epochs = recorder.barrier_epochs();
    let completed_sync_count = epochs.iter().filter(|e| e.closed_by_sync).count();
    assert!(
        completed_sync_count >= 10,
        "expected >= 10 completed sync_data barriers, got {completed_sync_count}"
    );
    assert!(
        epochs.iter().any(|ep| ep
            .ops
            .iter()
            .any(|op| matches!(op, AliceOp::TruncateLen { .. }))),
        "expected recorded TruncateLen op during tail-shrink"
    );

    // 1. Strict CrashMonkey Barrier-Ordering Invariant:
    //    NO barrier epoch may EVER mix ordinary page writes (`id >= 2`) with a live `RootPage`
    //    write (`id <= 1`)!
    for (e_idx, ep) in epochs.iter().enumerate() {
        let mut wrote_ordinary = false;
        let mut wrote_live_root = false;
        for op in &ep.ops {
            if let AliceOp::WritePage { page_id, data } = op {
                if *page_id >= 2 {
                    wrote_ordinary = true;
                } else if data.iter().any(|&b| b != 0) {
                    wrote_live_root = true;
                }
            }
        }
        assert!(
            !(wrote_ordinary && wrote_live_root),
            "BARRIER ORDERING VIOLATION in epoch {e_idx}: mixed ordinary page write and non-zero RootPage write without an intervening sync_data barrier!"
        );
    }

    // 2. Replay deduplicated, chronologically exact ALICE power-cut crash images for EVERY epoch,
    //    checking against an INDEPENDENT monotonic `expected_cur_gen` state machine (NEVER derived
    //    circularly from media and NEVER allowing rollback to an obsolete generation!).
    let mut replay_rng = SimRng::new(0xC4A5_4000_0008);
    let mut unique_crash_hashes: BTreeSet<H256> = BTreeSet::new();
    let mut post_recovery_commits_verified = 0usize;
    let mut genuine_mixed_root_tears_tested = 0usize;
    let mut expected_cur_gen: Option<u64> = None;

    let sector_masks: &[u8] = &[0x01, 0xFE, 0x03, 0x0F, 0xF0, 0x3C, 0x55, 0xAA];

    for (e_idx, ep) in epochs.iter().enumerate() {
        let full_after = apply_ops_completely(&ep.base_image, &ep.ops);

        let write_count = ep
            .ops
            .iter()
            .filter(|op| matches!(op, AliceOp::WritePage { .. }))
            .count();
        let live_root_writes: Vec<(PageId, &[u8; PAGE_SIZE])> = ep
            .ops
            .iter()
            .filter_map(|op| match op {
                AliceOp::WritePage { page_id, data }
                    if *page_id <= 1 && data.iter().any(|&b| b != 0) =>
                {
                    Some((*page_id, data.as_ref()))
                }
                _ => None,
            })
            .collect();
        let has_live_root_write = !live_root_writes.is_empty();
        let has_truncate = ep
            .ops
            .iter()
            .any(|op| matches!(op, AliceOp::TruncateLen { .. }));

        // On every root-publishing epoch, verify independently BEFORE replay that:
        // (a) the epoch is closed by a completed `sync_data` barrier,
        // (b) exactly one alternating root slot (`expected_next_gen % 2`) is written, and
        // (c) its decoded `RootPage` matches our exact oracle snapshot for `expected_next_gen`!
        let expected_next_gen = if has_live_root_write {
            assert!(
                ep.closed_by_sync,
                "root-publishing epoch {e_idx} MUST close with a completed sync_data barrier"
            );
            assert_eq!(
                live_root_writes.len(),
                1,
                "root-publishing epoch {e_idx} must write exactly one live RootPage"
            );
            let next_g = expected_cur_gen.map_or(0, |g| g + 1);
            let (slot_pid, root_bytes) = live_root_writes[0];
            assert_eq!(
                slot_pid,
                next_g % 2,
                "epoch {e_idx}: gen {next_g} must target alternating root slot {}",
                next_g % 2
            );
            let mut rp = AlignedPage::zeroed();
            rp.0.copy_from_slice(root_bytes);
            let decoded = RootPage::decode(&rp, slot_pid)
                .unwrap_or_else(|e| panic!("epoch {e_idx}: written RootPage failed decode: {e}"));
            let want_snap = snapshots_by_gen.get(&next_g).unwrap_or_else(|| {
                panic!("epoch {e_idx}: missing oracle snapshot for gen {next_g}")
            });
            assert_eq!(decoded.generation, next_g);
            assert_eq!(decoded.block_number, want_snap.block.number);
            assert_eq!(decoded.block_hash, want_snap.block.hash);
            assert_eq!(decoded.state_root, want_snap.block.state_root);
            Some(next_g)
        } else {
            None
        };

        let mut candidate_images: Vec<(String, bool, Vec<u8>)> = Vec::new();
        let mut push_unique = |label: String, is_non_base: bool, img: Vec<u8>| -> bool {
            let digest = keccak256(&img);
            if unique_crash_hashes.insert(digest) {
                candidate_images.push((label, is_non_base, img));
                true
            } else {
                false
            }
        };

        // (a) Drop all un-synced writes in this epoch.
        push_unique(
            format!("e{e_idx}-drop-all"),
            false,
            build_crash_image(ep, &BTreeMap::new(), LengthPolicy::StableLen, false),
        );
        // (b) Un-synced ensure_len survived with zeroed pages (no writes persisted).
        push_unique(
            format!("e{e_idx}-pending-len-only"),
            true,
            build_crash_image(ep, &BTreeMap::new(), LengthPolicy::FullPendingLen, false),
        );

        if write_count > 0 {
            if write_count <= 4 {
                // Exhaustive 2^N subset enumeration for small write epochs!
                for mask in 1usize..(1usize << write_count) {
                    let mut sel = BTreeMap::new();
                    for i in 0..write_count {
                        if (mask & (1usize << i)) != 0 {
                            sel.insert(i, 0xFF);
                        }
                    }
                    push_unique(
                        format!("e{e_idx}-exhaustive-subset-0x{mask:x}"),
                        true,
                        build_crash_image(ep, &sel, LengthPolicy::ExtendedToWritten, false),
                    );
                }
            } else {
                // Prefix cuts, suffix/tail-only reordered subsets, strided subsets, and seeded random
                // mixed-sector subsets!
                for cut in [1usize, write_count / 2, write_count - 1, write_count] {
                    let sel: BTreeMap<usize, u8> = (0..cut).map(|i| (i, 0xFF)).collect();
                    push_unique(
                        format!("e{e_idx}-prefix-{cut}"),
                        true,
                        build_crash_image(ep, &sel, LengthPolicy::ExtendedToWritten, false),
                    );
                }
                let tail_sel: BTreeMap<usize, u8> = ((write_count / 2)..write_count)
                    .map(|i| (i, 0xFF))
                    .collect();
                push_unique(
                    format!("e{e_idx}-tail-only-reordered"),
                    true,
                    build_crash_image(ep, &tail_sel, LengthPolicy::ExtendedToWritten, false),
                );
                let even_sel: BTreeMap<usize, u8> = (0..write_count)
                    .filter(|i| i % 2 == 0)
                    .map(|i| (i, 0xFF))
                    .collect();
                let odd_sel: BTreeMap<usize, u8> = (0..write_count)
                    .filter(|i| i % 2 == 1)
                    .map(|i| (i, 0xFF))
                    .collect();
                push_unique(
                    format!("e{e_idx}-even-subset"),
                    true,
                    build_crash_image(ep, &even_sel, LengthPolicy::FullPendingLen, false),
                );
                push_unique(
                    format!("e{e_idx}-odd-subset"),
                    true,
                    build_crash_image(ep, &odd_sel, LengthPolicy::StableLen, false),
                );
            }

            // Seeded-random subsets with mixed torn 512-byte sector masks.
            for trial in 0..4usize {
                let mut sel = BTreeMap::new();
                for i in 0..write_count {
                    if replay_rng.gen_bool(1, 2) {
                        let mask = if replay_rng.gen_bool(1, 3) {
                            sector_masks[replay_rng.gen_range(sector_masks.len())]
                        } else {
                            0xFF
                        };
                        sel.insert(i, mask);
                    }
                }
                let policy = match trial % 3 {
                    0 => LengthPolicy::StableLen,
                    1 => LengthPolicy::ExtendedToWritten,
                    _ => LengthPolicy::FullPendingLen,
                };
                push_unique(
                    format!("e{e_idx}-rand-subset-{trial}"),
                    !sel.is_empty(),
                    build_crash_image(ep, &sel, policy, has_truncate && trial % 2 == 1),
                );
            }

            // RootPage 512-byte sector masks + genuinely mixed sub-sector byte tears across the
            // 208-byte v6 RootPage header!
            if has_live_root_write {
                for &mask in sector_masks {
                    let sel: BTreeMap<usize, u8> = (0..write_count).map(|i| (i, mask)).collect();
                    push_unique(
                        format!("e{e_idx}-root-sector-mask-0x{mask:02x}"),
                        true,
                        build_crash_image(ep, &sel, LengthPolicy::ExtendedToWritten, false),
                    );
                }
                for op in &ep.ops {
                    if let AliceOp::WritePage { page_id, data } = op
                        && *page_id <= 1
                        && data.iter().any(|&b| b != 0)
                    {
                        let off = (*page_id as usize) * PAGE_SIZE;
                        let old_slice = if ep.base_image.len() >= off + PAGE_SIZE {
                            &ep.base_image[off..off + PAGE_SIZE]
                        } else {
                            &[0u8; PAGE_SIZE]
                        };
                        // Tear across header bytes (CRC32C at 16..20, gen at 24..32, state_root at
                        // 120..152, next_id at 184..192, merkle_root at 192..208).
                        for tear_len in [20usize, 32, 64, 128, 160, 188, 200] {
                            let mut torn = ep.base_image.clone();
                            if torn.len() < off + PAGE_SIZE {
                                torn.resize(off + PAGE_SIZE, 0);
                            }
                            torn[off..off + tear_len].copy_from_slice(&data[..tear_len]);
                            if &torn[off..off + PAGE_SIZE] != old_slice
                                && &torn[off..off + PAGE_SIZE] != data.as_slice()
                                && push_unique(
                                    format!("e{e_idx}-root-subsector-tear-{tear_len}B"),
                                    true,
                                    torn,
                                )
                            {
                                genuine_mixed_root_tears_tested += 1;
                            }
                        }
                    }
                }
            }
        }

        if has_truncate {
            let all_sel: BTreeMap<usize, u8> = (0..write_count).map(|i| (i, 0xFF)).collect();
            push_unique(
                format!("e{e_idx}-with-truncate"),
                true,
                build_crash_image(ep, &all_sel, LengthPolicy::ExtendedToWritten, true),
            );
        }

        // Prefer a genuine PARTIAL/TORN/REORDERED image (strictly differing from BOTH `base_image`
        // AND complete `full_after`) for the post-recovery forward commit check!
        let mut forward_done = false;
        for (label, _is_non_base, img) in candidate_images {
            let is_genuinely_partial = img != ep.base_image && img != full_after;
            let expected_media_gen = highest_valid_root_gen_on_media(&img);
            let raw_store = RawImageStore::new(img);
            let opened = Database::open(raw_store.clone(), cold_config());

            let Some(cur_g) = expected_cur_gen else {
                // Before genesis gen 0 is durably published: MUST either fail closed (`Err`) OR
                // (strictly on the gen-0 root-publishing epoch) recover exact gen 0 if slot 0
                // persisted intact!
                if let Some(g_media) = expected_media_gen {
                    assert!(
                        has_live_root_write && g_media == 0,
                        "{label}: unexpected pre-genesis valid root gen {g_media}"
                    );
                    let reopened = opened.unwrap_or_else(|e| {
                        panic!("{label}: valid gen-0 root failed to open: {e}")
                    });
                    verify_full_db_matches_snapshot(
                        &reopened,
                        &snapshots_by_gen[&0],
                        &universe_accts,
                        &universe_slots,
                        &label,
                    );
                    reopened.shutdown().expect("shutdown");
                } else {
                    assert!(
                        opened.is_err(),
                        "{label}: pre-genesis image with no valid root MUST fail closed"
                    );
                }
                continue;
            };

            // Post-genesis: MUST open cleanly and recover the EXACT highest valid generation
            // present on media — strictly `cur_g` on non-root epochs, and `cur_g` or `cur_g + 1`
            // on root-publishing epochs!
            let want_gen = expected_media_gen.expect("post-genesis image must have valid root");
            if let Some(next_g) = expected_next_gen {
                assert!(
                    want_gen == cur_g || want_gen == next_g,
                    "{label}: unexpected media generation {want_gen} (expected {cur_g} or {next_g})"
                );
            } else {
                assert_eq!(
                    want_gen, cur_g,
                    "{label}: non-root epoch must retain exact prior durable generation {cur_g}"
                );
            }

            let reopened = opened.unwrap_or_else(|e| {
                panic!("{label}: post-genesis power-cut image failed to reopen: {e}");
            });
            let expected_snap = snapshots_by_gen
                .get(&want_gen)
                .unwrap_or_else(|| panic!("{label}: missing oracle snapshot for gen {want_gen}"));

            verify_full_db_matches_snapshot(
                &reopened,
                expected_snap,
                &universe_accts,
                &universe_slots,
                &label,
            );

            if !forward_done && is_genuinely_partial {
                forward_done = true;
                post_recovery_commits_verified += 1;
                verify_post_recovery_forward_commit(
                    raw_store,
                    reopened,
                    expected_snap,
                    &universe_accts,
                    &universe_slots,
                    &label,
                );
            } else {
                reopened.shutdown().expect("shutdown");
            }
        }

        // Unconditionally verify the post-sync durable image against our independent state machine
        // (NEVER skipping on `None` or tolerating a failed root publication!).
        if ep.closed_by_sync {
            if let Some(next_g) = expected_next_gen {
                let reopened = Database::open(RawImageStore::new(full_after), cold_config())
                    .unwrap_or_else(|e| {
                        panic!("e{e_idx}-post-sync (gen {next_g}) failed to reopen: {e}")
                    });
                let expected_snap = snapshots_by_gen.get(&next_g).unwrap_or_else(|| {
                    panic!("e{e_idx}-post-sync missing snapshot for gen {next_g}")
                });
                verify_full_db_matches_snapshot(
                    &reopened,
                    expected_snap,
                    &universe_accts,
                    &universe_slots,
                    &format!("e{e_idx}-post-sync-gen-{next_g}"),
                );
                reopened.shutdown().expect("shutdown");
                expected_cur_gen = Some(next_g);
            } else if let Some(cur_g) = expected_cur_gen {
                let reopened = Database::open(RawImageStore::new(full_after), cold_config())
                    .unwrap_or_else(|e| {
                        panic!("e{e_idx}-post-sync (retain gen {cur_g}) failed to reopen: {e}")
                    });
                verify_full_db_matches_snapshot(
                    &reopened,
                    &snapshots_by_gen[&cur_g],
                    &universe_accts,
                    &universe_slots,
                    &format!("e{e_idx}-post-sync-retain-gen-{cur_g}"),
                );
                reopened.shutdown().expect("shutdown");
            } else {
                assert!(
                    Database::open(RawImageStore::new(full_after), cold_config()).is_err(),
                    "e{e_idx}-post-sync pre-genesis ordinary epoch must still fail closed"
                );
            }
        }
    }

    assert_eq!(
        expected_cur_gen,
        Some(final_durable_gen),
        "independent generation state machine must advance cleanly through every durable generation"
    );
    assert!(
        final_durable_gen >= 5,
        "expected >= 5 durable generations (genesis + 4 block checkpoints + compaction), got {final_durable_gen}"
    );

    assert!(
        genuine_mixed_root_tears_tested >= 10,
        "expected >= 10 genuinely mixed sub-sector RootPage tears, got {genuine_mixed_root_tears_tested}"
    );
    assert!(
        unique_crash_hashes.len() >= 100,
        "expected >= 100 unique deduplicated ALICE crash images, got {}",
        unique_crash_hashes.len()
    );
    assert!(
        post_recovery_commits_verified >= 8,
        "expected >= 8 post-recovery forward commits on non-base crash images, got {post_recovery_commits_verified}"
    );
    println!(
        "[S8 v6 checkpoints+compaction] completed_barriers={completed_sync_count} unique_crash_images={} mixed_root_tears={genuine_mixed_root_tears_tested} post_recovery_commits={post_recovery_commits_verified} shrink={peak_len_bytes}->{final_len_bytes}",
        unique_crash_hashes.len()
    );
}

#[test]
fn s8_crashmonkey_alice_v6_sharded_bulk_session() {
    let recorder = Arc::new(AliceBarrierRecorder::new());

    let mut oracle_accts: AccountMap = BTreeMap::new();
    let mut oracle_slots: StorageMap = BTreeMap::new();
    for shard in 0u8..16 {
        for idx in 0u64..10 {
            let mut raw = tagged_hash("s8-bulk-acct", (shard as u64) * 100 + idx).0;
            raw[0] = (shard << 4) | (raw[0] & 0x0F);
            let acct = AccountHash(H256(raw));
            let st = AccountState {
                nonce: idx + 1,
                balance: U256::from_u64((shard as u64 + 1) * 1_000 + idx),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(acct, st);
            let entry = oracle_slots.entry(acct).or_default();
            for s in 0u64..3 {
                let slot = SlotHash(tagged_hash("s8-bulk-slot", s));
                entry.insert(
                    slot,
                    U256::from_u64((shard as u64 + 1) * 100 + idx * 10 + s + 1),
                );
            }
        }
    }
    let expected_root = oracle_state_root(&oracle_accts, &oracle_slots);
    let bulk_block_hash = keccak256(b"s8-bulk-blk-500");

    let session = V6ShardedBulkSession::create(
        recorder.clone(),
        cold_config(),
        BulkConfig::default().with_workers(4),
        &SHARD_RANGES_16,
    )
    .expect("create V6ShardedBulkSession");

    for (s_idx, &(b_lo, b_hi)) in SHARD_RANGES_16.iter().enumerate() {
        let mut shard_accts: Vec<(AccountHash, AccountState)> = oracle_accts
            .iter()
            .filter(|(a, _)| a.0.0[0] >= b_lo && a.0.0[0] <= b_hi)
            .map(|(&a, &st)| (a, st))
            .collect();
        shard_accts.sort_by_key(|(a, _)| *a);
        let slots_ref = &oracle_slots;
        session
            .build_and_verify_shard(
                s_idx,
                shard_accts.into_iter().map(Ok::<_, BulkError>),
                move |acct| {
                    let mut v: Vec<(SlotHash, U256)> = slots_ref
                        .get(&acct)
                        .map(|m| m.iter().map(|(&k, &val)| (k, val)).collect())
                        .unwrap_or_default();
                    v.sort_by_key(|(s, _)| *s);
                    Ok::<_, BulkError>(v.into_iter().map(Ok::<_, BulkError>))
                },
            )
            .expect("build_and_verify_shard");
    }

    let (db, _stats, computed_root) = session
        .finish(500, bulk_block_hash, Some(expected_root))
        .expect("finish bulk session");
    assert_eq!(computed_root, expected_root);
    let bulk_gen = db.durable_head().generation;
    db.shutdown().expect("shutdown bulk db");

    let epochs = recorder.barrier_epochs();
    // P1-2: Require >= 2 COMPLETED `sync_data` barriers (ordinary data barrier + root barrier)!
    let completed_sync_epochs: Vec<usize> = epochs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.closed_by_sync.then_some(i))
        .collect();
    assert!(
        completed_sync_epochs.len() >= 2,
        "bulk session must execute >= 2 COMPLETED sync_data barriers (data then root), got {}",
        completed_sync_epochs.len()
    );

    assert_eq!(
        bulk_gen, 0,
        "fresh V6ShardedBulkSession must publish generation 0"
    );
    let mut completed_root_epochs: Vec<usize> = Vec::new();
    let mut unclosed_root_epochs: Vec<usize> = Vec::new();
    let mut total_live_root_writes = 0usize;
    let mut completed_ordinary_before_root = false;
    for (e_idx, ep) in epochs.iter().enumerate() {
        let wrote_ordinary = ep
            .ops
            .iter()
            .any(|op| matches!(op, AliceOp::WritePage { page_id, .. } if *page_id >= 2));
        let live_roots: Vec<(PageId, &[u8; PAGE_SIZE])> = ep
            .ops
            .iter()
            .filter_map(|op| match op {
                AliceOp::WritePage { page_id, data }
                    if *page_id <= 1 && data.iter().any(|&b| b != 0) =>
                {
                    Some((*page_id, data.as_ref()))
                }
                _ => None,
            })
            .collect();
        let wrote_live_root = !live_roots.is_empty();
        assert!(
            !(wrote_ordinary && wrote_live_root),
            "bulk session epoch {e_idx} mixed ordinary writes with live RootPage write!"
        );
        if wrote_ordinary && ep.closed_by_sync && completed_root_epochs.is_empty() {
            completed_ordinary_before_root = true;
        }
        if wrote_live_root {
            total_live_root_writes += live_roots.len();
            assert_eq!(live_roots.len(), 1);
            let (slot_pid, root_bytes) = live_roots[0];
            assert_eq!(
                slot_pid, 0,
                "bulk session gen 0 MUST target RootPage slot 0"
            );
            let mut rp = AlignedPage::zeroed();
            rp.0.copy_from_slice(root_bytes);
            let decoded = RootPage::decode(&rp, 0).expect("decode bulk root slot 0");
            assert_eq!(decoded.generation, 0);
            assert_eq!(decoded.block_number, 500);
            assert_eq!(decoded.block_hash, bulk_block_hash);
            assert_eq!(decoded.state_root, expected_root);
            if ep.closed_by_sync {
                completed_root_epochs.push(e_idx);
            } else {
                unclosed_root_epochs.push(e_idx);
            }
        }
    }
    assert!(
        completed_ordinary_before_root,
        "bulk session MUST complete an ordinary-data sync_data barrier BEFORE publishing RootPage"
    );
    assert_eq!(
        total_live_root_writes, 1,
        "bulk session must issue exactly one live RootPage write"
    );
    assert!(
        unclosed_root_epochs.is_empty(),
        "bulk session must have zero unclosed root publications"
    );
    assert_eq!(
        completed_root_epochs.len(),
        1,
        "bulk session must close its single live RootPage publication with sync_data"
    );
    let root_epoch_idx = completed_root_epochs[0];

    let expected_snap = CommittedSnapshot {
        generation: bulk_gen,
        block: BlockId {
            number: 500,
            hash: bulk_block_hash,
            state_root: expected_root,
        },
        accounts: oracle_accts.clone(),
        storage: oracle_slots.clone(),
    };
    let universe_accts: Vec<AccountHash> = oracle_accts.keys().copied().collect();
    let universe_slots: Vec<SlotHash> = (0u64..3)
        .map(|s| SlotHash(tagged_hash("s8-bulk-slot", s)))
        .collect();

    // Replay deduplicated crash images across every bulk-session barrier epoch.
    let mut unique_bulk_hashes: BTreeSet<H256> = BTreeSet::new();
    for (e_idx, ep) in epochs.iter().enumerate() {
        let write_count = ep
            .ops
            .iter()
            .filter(|op| matches!(op, AliceOp::WritePage { .. }))
            .count();
        let mut imgs: Vec<(String, Vec<u8>)> = vec![
            (
                format!("bulk-e{e_idx}-drop-all"),
                build_crash_image(ep, &BTreeMap::new(), LengthPolicy::StableLen, false),
            ),
            (
                format!("bulk-e{e_idx}-half-prefix"),
                build_crash_image(
                    ep,
                    &(0..write_count / 2)
                        .map(|i| (i, 0xFF))
                        .collect::<BTreeMap<_, _>>(),
                    LengthPolicy::ExtendedToWritten,
                    false,
                ),
            ),
            (
                format!("bulk-e{e_idx}-tail-reordered"),
                build_crash_image(
                    ep,
                    &((write_count / 2)..write_count)
                        .map(|i| (i, 0xFF))
                        .collect::<BTreeMap<_, _>>(),
                    LengthPolicy::ExtendedToWritten,
                    false,
                ),
            ),
            (
                format!("bulk-e{e_idx}-sector-0x01"),
                build_crash_image(
                    ep,
                    &(0..write_count)
                        .map(|i| (i, 0x01))
                        .collect::<BTreeMap<_, _>>(),
                    LengthPolicy::ExtendedToWritten,
                    false,
                ),
            ),
            (
                format!("bulk-e{e_idx}-sector-0xFE"),
                build_crash_image(
                    ep,
                    &(0..write_count)
                        .map(|i| (i, 0xFE))
                        .collect::<BTreeMap<_, _>>(),
                    LengthPolicy::ExtendedToWritten,
                    false,
                ),
            ),
        ];

        // Add genuine mid-header sub-sector tears on the root publication epoch (stopping before
        // byte 192 where `merkle_root.id` resides so every prefix genuinely splits the header!).
        let mut bulk_mixed_tears = 0usize;
        if e_idx == root_epoch_idx {
            for op in &ep.ops {
                if let AliceOp::WritePage { page_id, data } = op
                    && *page_id <= 1
                    && data.iter().any(|&b| b != 0)
                {
                    let off = (*page_id as usize) * PAGE_SIZE;
                    let old_slice = if ep.base_image.len() >= off + PAGE_SIZE {
                        &ep.base_image[off..off + PAGE_SIZE]
                    } else {
                        &[0u8; PAGE_SIZE]
                    };
                    for tear_len in [20usize, 36, 92, 128, 160, 185] {
                        let mut torn = ep.base_image.clone();
                        if torn.len() < off + PAGE_SIZE {
                            torn.resize(off + PAGE_SIZE, 0);
                        }
                        torn[off..off + tear_len].copy_from_slice(&data[..tear_len]);
                        assert_ne!(
                            &torn[off..off + PAGE_SIZE],
                            old_slice,
                            "sub-sector tear at {tear_len}B must differ from old root"
                        );
                        assert_ne!(
                            &torn[off..off + PAGE_SIZE],
                            data.as_slice(),
                            "sub-sector tear at {tear_len}B must differ from complete root"
                        );
                        imgs.push((format!("bulk-e{e_idx}-subsector-{tear_len}B"), torn));
                    }
                }
            }
        }

        for (label, img) in imgs {
            if !unique_bulk_hashes.insert(keccak256(&img)) {
                continue;
            }
            if label.contains("-subsector-") {
                bulk_mixed_tears += 1;
            }
            let valid_root_gen = highest_valid_root_gen_on_media(&img);
            let raw = RawImageStore::new(img);
            let opened = Database::open(raw, cold_config());
            if let Some(g) = valid_root_gen {
                assert_eq!(g, bulk_gen);
                let reopened = opened.unwrap_or_else(|e| panic!("{label}: open failed: {e}"));
                verify_full_db_matches_snapshot(
                    &reopened,
                    &expected_snap,
                    &universe_accts,
                    &universe_slots,
                    &label,
                );
                reopened.shutdown().expect("shutdown");
            } else {
                assert!(
                    opened.is_err(),
                    "{label}: incomplete bulk image without valid root MUST fail closed"
                );
            }
        }
        if e_idx == root_epoch_idx {
            assert!(
                bulk_mixed_tears >= 5,
                "expected >= 5 unique replayed bulk sub-sector root tears, got {bulk_mixed_tears}"
            );
        }
    }

    // Verify every subsequent epoch (if any) after `root_epoch_idx` preserves exact gen 0, and
    // run mandatory post-sync recovery + forward commit on the ACTUAL final durable image!
    let last_completed_idx = *completed_sync_epochs.last().unwrap();
    assert!(
        last_completed_idx >= root_epoch_idx,
        "last completed sync epoch must be >= root_epoch_idx"
    );
    for (e_idx, ep) in epochs.iter().enumerate().skip(root_epoch_idx) {
        if ep.closed_by_sync {
            let after = apply_ops_completely(&ep.base_image, &ep.ops);
            assert_eq!(
                highest_valid_root_gen_on_media(&after),
                Some(0),
                "post-root completed epoch {e_idx} MUST preserve durable gen 0"
            );
        }
    }
    let final_durable = apply_ops_completely(
        &epochs[last_completed_idx].base_image,
        &epochs[last_completed_idx].ops,
    );
    let final_raw = RawImageStore::new(final_durable);
    let final_reopened = Database::open(final_raw.clone(), cold_config())
        .expect("final completed bulk durable image MUST reopen cleanly");
    verify_full_db_matches_snapshot(
        &final_reopened,
        &expected_snap,
        &universe_accts,
        &universe_slots,
        "bulk-final-post-sync",
    );
    verify_post_recovery_forward_commit(
        final_raw,
        final_reopened,
        &expected_snap,
        &universe_accts,
        &universe_slots,
        "bulk-final-post-sync",
    );

    println!(
        "[S8 V6ShardedBulkSession] completed_barriers={} unique_crash_images={} root_epoch={root_epoch_idx}",
        completed_sync_epochs.len(),
        unique_bulk_hashes.len()
    );
}

#[test]
fn s8_sidecar_publication_barriers_predecessor_and_dir_fsync_contract() {
    // 1. Verify production sidecar publication functions retain strict ordered durability barriers
    //    (flush/sync tmp file -> atomic rename -> parent-dir fsync) inside each exact save fn!
    fn assert_ordered_tokens_in_fn(src: &str, rel_path: &str, fn_sig: &str, ordered: &[&str]) {
        let start = src
            .find(fn_sig)
            .unwrap_or_else(|| panic!("{rel_path}: missing function signature `{fn_sig}`"));
        let rest = &src[start + fn_sig.len()..];
        let mut end = rest.len();
        for boundary in [
            "\n    pub fn ",
            "\n    fn ",
            "\npub fn ",
            "\nfn ",
            "\nimpl ",
        ] {
            if let Some(pos) = rest.find(boundary) {
                end = end.min(pos);
            }
        }
        let body = &rest[..end];
        let mut cursor = 0usize;
        for tok in ordered {
            let rel = body[cursor..].find(tok).unwrap_or_else(|| {
                panic!(
                    "{rel_path}::{fn_sig} missing ordered durability token `{tok}` after offset {cursor}"
                )
            });
            cursor += rel + tok.len();
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let leaf_dir_src =
        std::fs::read_to_string(manifest_dir.join("src/leaf_dir.rs")).expect("read leaf_dir.rs");
    assert_ordered_tokens_in_fn(
        &leaf_dir_src,
        "src/leaf_dir.rs",
        "pub fn save_to_path(",
        &[
            "self.write_to_file(file)",
            "fs::rename(&tmp_path, path)",
            "crate::io::posix::sync_parent_dir(path)",
        ],
    );
    assert_ordered_tokens_in_fn(
        &leaf_dir_src,
        "src/leaf_dir.rs",
        "fn write_to_file(",
        &["writer.flush()", "file.sync_all()"],
    );

    let sflt_src = std::fs::read_to_string(manifest_dir.join("src/storage_filter.rs"))
        .expect("read storage_filter.rs");
    assert_ordered_tokens_in_fn(
        &sflt_src,
        "src/storage_filter.rs",
        "pub fn save_to_file_bound(",
        &[
            "self.write_sidecar(",
            "fs::rename(&tmp_path, path)",
            "crate::io::posix::sync_parent_dir(path)",
        ],
    );
    assert_ordered_tokens_in_fn(
        &sflt_src,
        "src/storage_filter.rs",
        "fn write_sidecar(",
        &["writer.flush()", "writer.get_ref().sync_all()"],
    );

    let code_slab_src =
        std::fs::read_to_string(manifest_dir.join("src/code_slab.rs")).expect("read code_slab.rs");
    assert_ordered_tokens_in_fn(
        &code_slab_src,
        "src/code_slab.rs",
        "fn save_index_file_sharded(",
        &[
            "bw.flush()",
            ".sync_all()",
            "std::fs::rename(&tmp_path, index_path)",
            "sync_parent_dir(index_path)",
        ],
    );

    let db_src = std::fs::read_to_string(manifest_dir.join("src/db.rs")).expect("read db.rs");
    assert_ordered_tokens_in_fn(
        &db_src,
        "src/db.rs",
        "fn save_hot_page_hints_inner<F>(",
        &["self.save_hot_page_hints_inner_impl("],
    );
    assert_ordered_tokens_in_fn(
        &db_src,
        "src/db.rs",
        "fn save_hot_page_hints_inner_impl<F>(",
        &[
            "file.sync_data()",
            "renameat(&dir_fd, &tmp_name, &dir_fd, file_name)",
            "fsync(&dir_fd)",
            "std::fs::rename(&tmp_path, path)",
            "crate::io::posix::sync_parent_dir(path)",
        ],
    );

    // 2. Build a real gen-1 Format v6 DB + gen-1 predecessor sidecars (`.lidx`, `.sflt`,
    //    `.hotpages`, `ethrexdb.code` + `.cidx`), then advance DB to gen-2 and replay real
    //    pre-rename, post-rename/dropped-dir-fsync, and post-dir-fsync crash states!
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("ethrexdb.dat");
    let code_path = dir.path().join("ethrexdb.code");
    let lidx_path = default_lidx_path(&db_path);
    let sflt_path = db_path.with_extension("sflt");
    let hot_path = default_hot_pages_path(&db_path);

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s8-sidecar-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&db_path).expect("create posix"));
    let db = Database::create_v6(
        store,
        Config {
            cache_bytes: 2 * 1024 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .expect("create_v6");

    let mut oracle_accts: AccountMap = BTreeMap::new();
    let mut oracle_slots: StorageMap = BTreeMap::new();
    let mut b1_accts = Vec::new();
    let mut b1_slots = Vec::new();
    for i in 0..40u64 {
        let a = AccountHash(tagged_hash("sidecar-acct", i));
        let st = AccountState {
            nonce: i + 1,
            balance: U256::from_u64(10_000 + i),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        b1_accts.push((a, Some(st)));
        let mut sm = Vec::new();
        for s in 0..4u64 {
            let sh = SlotHash(tagged_hash("sidecar-slot", s));
            let v = U256::from_u64(i * 100 + s + 1);
            oracle_slots.entry(a).or_default().insert(sh, v);
            sm.push((sh, Some(v)));
        }
        b1_slots.push((a, sm));
    }
    let b1_hash = keccak256(b"sidecar-b1");
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: b1_accts,
            storage: b1_slots,
            wiped_storages: vec![],
        })
        .expect("commit b1");
    let root1 = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(rec1.state_root, root1);
    db.checkpoint_through(b1_hash).expect("ckpt 1");

    // Touch cache so `.hotpages` is non-empty, then persist gen-1 predecessor sidecars!
    {
        let snap = db.begin_read(At::Head).expect("read");
        for &a in oracle_accts.keys() {
            let _ = snap.get_account_direct(a).expect("read acct");
        }
    }
    db.build_leaf_directory().expect("build lidx gen1");
    assert!(db.save_leaf_directory(&lidx_path).expect("save lidx gen1"));
    db.build_storage_filter_auto(256 * 1024, 10.0)
        .expect("build sflt gen1");
    assert!(db.save_storage_filter(&sflt_path).expect("save sflt gen1"));
    let cancel = AtomicBool::new(false);
    assert!(matches!(
        db.save_hot_page_hints_cancellable(&hot_path, 256, &cancel)
            .expect("save hotpages gen1"),
        ethrexdb::SaveHintsOutcome::Saved(n) if n > 0
    ));

    // Snapshot gen-1 predecessor sidecar bytes!
    let pred_lidx = std::fs::read(&lidx_path).unwrap();
    let pred_sflt = std::fs::read(&sflt_path).unwrap();
    let pred_hot = std::fs::read(&hot_path).unwrap();

    // Advance DB to gen-2 and also generate fresh gen-2 sidecars!
    let b2_acct = AccountHash(tagged_hash("sidecar-acct", 0));
    let b2_slot = SlotHash(tagged_hash("sidecar-slot", 0));
    let b2_st = AccountState {
        nonce: 99,
        balance: U256::from_u64(999_999),
        storage_root: EMPTY_TRIE_HASH,
        code_hash: EMPTY_KECCAK_HASH,
    };
    let b2_val = U256::from_u64(888_888);
    oracle_accts.insert(b2_acct, b2_st);
    oracle_slots
        .entry(b2_acct)
        .or_default()
        .insert(b2_slot, b2_val);
    let b2_hash = keccak256(b"sidecar-b2");
    let rec2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: rec1.visible.block,
            block_number: 2,
            block_hash: b2_hash,
            accounts: vec![(b2_acct, Some(b2_st))],
            storage: vec![(b2_acct, vec![(b2_slot, Some(b2_val))])],
            wiped_storages: vec![],
        })
        .expect("commit b2");
    let root2 = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(rec2.state_root, root2);
    db.checkpoint_through(b2_hash).expect("ckpt 2");

    db.build_leaf_directory().expect("build lidx gen2");
    assert!(db.save_leaf_directory(&lidx_path).expect("save lidx gen2"));
    db.build_storage_filter_auto(256 * 1024, 10.0)
        .expect("build sflt gen2");
    assert!(db.save_storage_filter(&sflt_path).expect("save sflt gen2"));
    assert!(matches!(
        db.save_hot_page_hints_cancellable(&hot_path, 256, &cancel)
            .expect("save hotpages gen2"),
        ethrexdb::SaveHintsOutcome::Saved(n) if n > 0
    ));
    let gen2_lidx = std::fs::read(&lidx_path).unwrap();
    let gen2_sflt = std::fs::read(&sflt_path).unwrap();
    let gen2_hot = std::fs::read(&hot_path).unwrap();
    // Verify clean atomic overwrite of live gen-1 predecessor sidecars leaves ZERO `.tmp` files!
    let leftover_tmps: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp"))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "clean atomic sidecar overwrite must leave zero staging tmp files, found {leftover_tmps:?}"
    );
    db.shutdown().expect("shutdown");
    drop(db);

    // CodeSlab gen-1 predecessor + torn unsynced gen-2 tail!
    let code_a = vec![0x60u8, 0x01, 0x60, 0x00, 0x55, 0x00];
    let code_b = vec![0x60u8; 256];
    let hash_a = keccak256(&code_a);
    let hash_b = keccak256(&code_b);
    {
        let slab = CodeSlab::open_or_create(&code_path, 0).expect("open code_slab");
        slab.put(hash_a, &code_a).expect("put a");
        slab.put(hash_b, &code_b).expect("put b");
        slab.sync_and_save_index().expect("sync and save cidx");
    }
    // Simulate pre-rename / dropped-dir-fsync crash on CodeSlab: valid predecessor `.cidx`,
    // orphaned `.cidx.tmp` (exact production staging name), plus 19 bytes of unsynced torn tail
    // appended to `ethrexdb.code` after the committed watermark!
    std::fs::write(code_path.with_extension("code.cidx.tmp"), b"partial-cidx").unwrap();
    {
        let mut f = OpenOptions::new().append(true).open(&code_path).unwrap();
        f.write_all(&[0xDEu8; 19]).unwrap();
        f.sync_all().unwrap();
    }
    let slab_rec = CodeSlab::open_or_create(&code_path, 0).expect("recover code_slab torn tail");
    assert!(slab_rec.stats().recovered_from_scan);
    assert_eq!(slab_rec.stats().truncated_tail_bytes, 19);
    assert_eq!(
        slab_rec.get(hash_a).expect("get a").as_deref(),
        Some(code_a.as_slice())
    );
    assert_eq!(
        slab_rec.get(hash_b).expect("get b").as_deref(),
        Some(code_b.as_slice())
    );
    assert_eq!(slab_rec.scrub_all().expect("scrub").records_verified, 2);
    drop(slab_rec);

    // Crash State A (Pre-rename / dropped-dir-fsync rollback to valid gen-1 predecessor):
    // Destination retains gen-1 predecessor sidecars while production-named staging `.tmp` files
    // sit alongside in the directory!
    std::fs::write(&lidx_path, &pred_lidx).unwrap();
    std::fs::write(&sflt_path, &pred_sflt).unwrap();
    std::fs::write(&hot_path, &pred_hot).unwrap();
    std::fs::write(
        dir.path()
            .join(format!(".ethrexdb.dat.lidx.tmp.{}", uuid::Uuid::new_v4())),
        &gen2_lidx[..gen2_lidx.len() / 2],
    )
    .unwrap();
    std::fs::write(
        dir.path()
            .join(format!(".{}.sflt.tmp", uuid::Uuid::new_v4())),
        &gen2_sflt[..gen2_sflt.len() / 2],
    )
    .unwrap();
    std::fs::write(
        dir.path().join(format!(
            ".ethrexdb.dat.hotpages.tmp.{}",
            uuid::Uuid::new_v4()
        )),
        &gen2_hot[..gen2_hot.len() / 2],
    )
    .unwrap();

    let reopened_a = Database::open(
        Arc::new(PosixFileStore::open(&db_path).expect("reopen A")),
        Config {
            cache_bytes: 1024 * 1024,
            ..Default::default()
        },
    )
    .expect("reopen A");
    // Stale gen-1 predecessor `.lidx` and `.sflt` MUST fail closed (`Ok(None)`) against gen-2!
    assert!(
        reopened_a
            .load_leaf_directory(&lidx_path)
            .expect("stale pred lidx")
            .is_none(),
        "stale gen-1 predecessor .lidx MUST be rejected against gen-2"
    );
    assert!(
        reopened_a
            .load_storage_filter(&sflt_path)
            .expect("stale pred sflt")
            .is_none(),
        "stale gen-1 predecessor .sflt MUST be rejected against gen-2"
    );
    // Gen-1 `.hotpages` may safely warm still-valid pages (skipping recycled ones) without error
    // or corrupting canonical state!
    let _ = reopened_a.warm_cache_from_hints(&hot_path, 1024 * 1024, &cancel);
    assert_eq!(
        reopened_a.verify_inline_merkle_v2().expect("verify A"),
        root2
    );
    reopened_a.shutdown().expect("shutdown A");
    drop(reopened_a);

    // Crash State B (Post-dir-fsync publication of gen-2 sidecars):
    std::fs::write(&lidx_path, &gen2_lidx).unwrap();
    std::fs::write(&sflt_path, &gen2_sflt).unwrap();
    std::fs::write(&hot_path, &gen2_hot).unwrap();
    let reopened_b = Database::open(
        Arc::new(PosixFileStore::open(&db_path).expect("reopen B")),
        Config {
            cache_bytes: 1024 * 1024,
            ..Default::default()
        },
    )
    .expect("reopen B");
    assert!(
        reopened_b
            .load_leaf_directory(&lidx_path)
            .expect("gen2 lidx")
            .is_some()
    );
    assert!(
        reopened_b
            .load_storage_filter(&sflt_path)
            .expect("gen2 sflt")
            .is_some()
    );
    let warm_b = reopened_b
        .warm_cache_from_hints(&hot_path, 1024 * 1024, &cancel)
        .expect("gen2 hotpages");
    assert!(warm_b.pages_admitted > 0);
    assert_eq!(
        reopened_b.verify_inline_merkle_v2().expect("verify B"),
        root2
    );
    reopened_b.shutdown().expect("shutdown B");
}

// ============================================================================
// S10 — 1-Bit Disk Bit-Rot Chaos Suite (Format v6 + All Sidecars)
// ============================================================================

struct BitRotFixture {
    raw_db: Vec<u8>,
    gen_prev: CommittedSnapshot,
    gen_active: CommittedSnapshot,
    active_slot: u64,
    backup_slot: u64,
    universe_accts: Vec<AccountHash>,
    universe_slots: Vec<SlotHash>,
}

/// Build a live multi-generation Format v6 database guaranteed to contain ALL live page kinds:
/// `FanOut`, `BranchV3`, `DataV5`, AND `FreeList` (verified by explicit per-kind assertions!).
fn build_v6_bitrot_fixture() -> BitRotFixture {
    let recorder = Arc::new(AliceBarrierRecorder::new());
    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s10-v6-bitrot-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let db = Database::create_v6(recorder.clone(), cold_config(), genesis).expect("create_v6");

    // Concentrate 96 accounts into shared first byte `0x42` (guaranteeing multi-level `BranchV3`
    // subtrees under `FanOut`) + 32 spread accounts across other buckets!
    let mut universe_accts: Vec<AccountHash> = Vec::with_capacity(128);
    for i in 0..96u64 {
        let mut raw = tagged_hash("s10-dense-acct", i).0;
        raw[0] = 0x42;
        universe_accts.push(AccountHash(H256(raw)));
    }
    for i in 0..32u64 {
        universe_accts.push(AccountHash(tagged_hash("s10-spread-acct", i)));
    }
    let universe_slots: Vec<SlotHash> = (0..8u64)
        .map(|i| SlotHash(tagged_hash("s10-slot", i)))
        .collect();

    let mut oracle_accts: AccountMap = BTreeMap::new();
    let mut oracle_slots: StorageMap = BTreeMap::new();

    // Block 1 -> checkpoint gen 1.
    let mut b1_accts = Vec::new();
    let mut b1_slots = Vec::new();
    for (idx, &a) in universe_accts.iter().enumerate() {
        let st = AccountState {
            nonce: idx as u64 + 1,
            balance: U256::from_u64(100_000 + idx as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        b1_accts.push((a, Some(st)));
        let mut sm = Vec::new();
        for (si, &s) in universe_slots.iter().enumerate() {
            let v = U256::from_u64((idx as u64 + 1) * 1000 + si as u64 + 1);
            oracle_slots.entry(a).or_default().insert(s, v);
            sm.push((s, Some(v)));
        }
        b1_slots.push((a, sm));
    }
    let b1_hash = keccak256(b"s10-b1");
    let rec1 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: b1_accts,
            storage: b1_slots,
            wiped_storages: vec![],
        })
        .expect("commit b1");
    let root1 = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(rec1.state_root, root1);
    let dur1 = db.checkpoint_through(b1_hash).expect("ckpt 1");
    let gen_prev = CommittedSnapshot {
        generation: dur1.generation,
        block: rec1.visible.block,
        accounts: oracle_accts.clone(),
        storage: oracle_slots.clone(),
    };

    // Block 2 -> checkpoint gen 2 (updates & deletes so BOTH root slots are valid AND `FreeList`
    // metadata pages are allocated!).
    let mut b2_accts = Vec::new();
    let mut b2_slots = Vec::new();
    let mut b2_wiped = Vec::new();
    for (idx, &a) in universe_accts.iter().take(48).enumerate() {
        if idx % 3 == 0 {
            oracle_accts.remove(&a);
            oracle_slots.remove(&a);
            b2_accts.push((a, None));
            b2_wiped.push(a);
        } else {
            let st = AccountState {
                nonce: 200 + idx as u64,
                balance: U256::from_u64(999_000 + idx as u64),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            };
            oracle_accts.insert(a, st);
            b2_accts.push((a, Some(st)));
            let s = universe_slots[idx % universe_slots.len()];
            let v = U256::from_u64(777_000 + idx as u64);
            oracle_slots.entry(a).or_default().insert(s, v);
            b2_slots.push((a, vec![(s, Some(v))]));
        }
    }
    let b2_hash = keccak256(b"s10-b2");
    let rec2 = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: rec1.visible.block,
            block_number: 2,
            block_hash: b2_hash,
            accounts: b2_accts,
            storage: b2_slots,
            wiped_storages: b2_wiped,
        })
        .expect("commit b2");
    let root2 = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(rec2.state_root, root2);
    let dur2 = db.checkpoint_through(b2_hash).expect("ckpt 2");
    let gen_active = CommittedSnapshot {
        generation: dur2.generation,
        block: rec2.visible.block,
        accounts: oracle_accts,
        storage: oracle_slots,
    };

    db.shutdown().expect("shutdown");
    let raw_db = recorder.snapshot_live_bytes();

    let mut p0 = AlignedPage::zeroed();
    let mut p1 = AlignedPage::zeroed();
    p0.0.copy_from_slice(&raw_db[0..PAGE_SIZE]);
    p1.0.copy_from_slice(&raw_db[PAGE_SIZE..2 * PAGE_SIZE]);
    let r0 = RootPage::decode(&p0, 0).expect("decode r0");
    let r1 = RootPage::decode(&p1, 1).expect("decode r1");
    let (active_slot, backup_slot) = if r0.generation > r1.generation {
        (0u64, 1u64)
    } else {
        (1u64, 0u64)
    };
    assert_eq!(
        if active_slot == 0 {
            r0.generation
        } else {
            r1.generation
        },
        if backup_slot == 0 {
            r0.generation
        } else {
            r1.generation
        } + 1
    );

    BitRotFixture {
        raw_db,
        gen_prev,
        gen_active,
        active_slot,
        backup_slot,
        universe_accts,
        universe_slots,
    }
}

#[test]
fn s10_bitrot_format_v6_root_pages_failover_and_dual_corruption() {
    let fx = build_v6_bitrot_fixture();

    // Exact verified byte offsets from `src/page.rs:454-484` (Format v6 208-byte RootPage header):
    let root_probe_offsets: &[usize] = &[
        0,    // magic (0..8)
        8,    // format major (8..10)
        10,   // format minor (10..12)
        16,   // CRC32C (16..20)
        24,   // generation (24..32)
        32,   // db_uuid (32..48)
        48,   // genesis_hash (48..80)
        80,   // block_number (80..88)
        88,   // block_hash (88..120)
        120,  // state_root (120..152)
        152,  // physical_root (152..168)
        168,  // free_list_head (168..184)
        184,  // next_id (184..192)
        192,  // merkle_root (192..208)
        208,  // zero padding start (208..4096)
        2048, // zero padding mid
        4095, // zero padding tail
    ];

    // 1. Flip every single bit at every verified offset in the ACTIVE RootPage -> MUST fail over
    //    cleanly to the healthy BACKUP RootPage (`gen_prev`)!
    for &byte_off in root_probe_offsets {
        for bit in 0..8u8 {
            let mut img = fx.raw_db.clone();
            let abs = (fx.active_slot as usize) * PAGE_SIZE + byte_off;
            img[abs] ^= 1u8 << bit;

            let db = Database::open(RawImageStore::new(img), cold_config()).unwrap_or_else(|e| {
                panic!(
                    "active root 1-bit flip (byte {byte_off} bit {bit}) failed to fail over to backup root: {e}"
                )
            });
            assert_eq!(
                db.durable_head().generation,
                fx.gen_prev.generation,
                "active root flip (byte {byte_off} bit {bit}) must recover exact backup gen"
            );
            assert_eq!(
                db.verify_inline_merkle_v2()
                    .expect("verify failover merkle"),
                fx.gen_prev.block.state_root
            );
            if bit == 0 {
                verify_full_db_matches_snapshot(
                    &db,
                    &fx.gen_prev,
                    &fx.universe_accts,
                    &fx.universe_slots,
                    &format!("root-failover-off-{byte_off}"),
                );
            }
            db.shutdown().expect("shutdown");
        }
    }

    // 2. Flip single bits in the BACKUP RootPage -> active RootPage opens AND `scrub_all_pages()`
    //    explicitly confirms `alternate_root_valid == false` (proving backup rejection)!
    for &byte_off in &[0usize, 16, 24, 120, 192, 208, 4095] {
        let mut img = fx.raw_db.clone();
        let abs = (fx.backup_slot as usize) * PAGE_SIZE + byte_off;
        img[abs] ^= 0x01;
        let db = Database::open(RawImageStore::new(img), cold_config())
            .expect("backup root flip must still open active root");
        assert_eq!(db.durable_head().generation, fx.gen_active.generation);
        let scrub = db.scrub_all_pages().expect("scrub active");
        assert!(
            !scrub.alternate_root_valid,
            "corrupted backup root at offset {byte_off} MUST be reported invalid by scrub_all_pages"
        );
        db.shutdown().expect("shutdown");
    }

    // 3. Flip 1 bit in BOTH RootPages simultaneously -> MUST fail closed (`Err`), ZERO panics!
    for &byte_off in &[0usize, 16, 24, 120, 208, 2048] {
        let mut img = fx.raw_db.clone();
        img[(fx.active_slot as usize) * PAGE_SIZE + byte_off] ^= 1u8 << 3;
        img[(fx.backup_slot as usize) * PAGE_SIZE + byte_off] ^= 1u8 << 5;
        let res = Database::open(RawImageStore::new(img), cold_config());
        assert!(
            res.is_err(),
            "dual root 1-bit flip at offset {byte_off} MUST fail closed"
        );
    }
}

/// Traverse every reachable live page (`PageId >= 2`) from the active `RootPage`.
fn collect_all_live_pages(raw_db: &[u8], active_slot: u64) -> Vec<(PageId, PageKind)> {
    let mut root_page = AlignedPage::zeroed();
    let r_off = (active_slot as usize) * PAGE_SIZE;
    root_page
        .0
        .copy_from_slice(&raw_db[r_off..r_off + PAGE_SIZE]);
    let root = RootPage::decode(&root_page, active_slot).expect("decode active root");

    let mut seen: BTreeSet<PageId> = BTreeSet::new();
    let mut result: Vec<(PageId, PageKind)> = Vec::new();
    let mut stack: Vec<PageId> = Vec::new();
    if root.physical_root.id >= 2 {
        stack.push(root.physical_root.id);
    }
    if root.merkle_root.id >= 2 {
        stack.push(root.merkle_root.id);
    }
    if root.free_list_head.id >= 2 {
        stack.push(root.free_list_head.id);
    }

    while let Some(pid) = stack.pop() {
        if !seen.insert(pid) {
            continue;
        }
        let off = (pid as usize) * PAGE_SIZE;
        let mut page = AlignedPage::zeroed();
        page.0.copy_from_slice(&raw_db[off..off + PAGE_SIZE]);
        let hdr = OrdinaryHeader::decode_and_verify(&page, None)
            .unwrap_or_else(|e| panic!("live page {pid} failed decode_and_verify: {e}"));
        result.push((pid, hdr.kind));

        match hdr.kind {
            PageKind::FanOut => {
                let view = FanOutPageView::decode(&page, None, Some(root.next_id)).unwrap();
                for idx in 0u8..=255 {
                    if let Some((child, _)) = view.child(idx)
                        && child.id >= 2
                    {
                        stack.push(child.id);
                    }
                }
            }
            PageKind::Branch | PageKind::BranchV3 => {
                let view = KvPageView::decode(&page, None, None, Some(root.next_id)).unwrap();
                if view.header.aux_ref.id >= 2 {
                    stack.push(view.header.aux_ref.id);
                }
                for (_, cr) in view.to_branch_entries() {
                    if cr.id >= 2 {
                        stack.push(cr.id);
                    }
                }
            }
            PageKind::FreeList => {
                let fl = FreeListPage::decode(&page, None, root.next_id).unwrap();
                if fl.next_page.id >= 2 {
                    stack.push(fl.next_page.id);
                }
            }
            PageKind::Data | PageKind::DataV5 | PageKind::Root => {}
        }
    }
    result
}

#[test]
fn s10_bitrot_format_v6_internal_branch_leaf_merkle_and_freelist_pages() {
    let fx = build_v6_bitrot_fixture();
    let live_pages = collect_all_live_pages(&fx.raw_db, fx.active_slot);

    let fanout_count = live_pages
        .iter()
        .filter(|(_, k)| *k == PageKind::FanOut)
        .count();
    let branch_v3_count = live_pages
        .iter()
        .filter(|(_, k)| *k == PageKind::BranchV3)
        .count();
    let data_v5_count = live_pages
        .iter()
        .filter(|(_, k)| *k == PageKind::DataV5)
        .count();
    let freelist_count = live_pages
        .iter()
        .filter(|(_, k)| *k == PageKind::FreeList)
        .count();

    // P2-1/P2-5: Require EVERY Format v6 structural page kind to be genuinely present!
    assert!(fanout_count >= 1, "expected >= 1 FanOut page");
    assert!(
        branch_v3_count >= 1,
        "expected >= 1 internal BranchV3 page (got 0)"
    );
    assert!(data_v5_count >= 1, "expected >= 1 DataV5 leaf page");
    assert!(
        freelist_count >= 1,
        "expected >= 1 FreeList metadata page (got 0)"
    );

    // Precompute expected account & storage maps for direct point-read silent-corruption checks.
    let expected_accts: BTreeMap<AccountHash, Option<AccountState>> = fx
        .universe_accts
        .iter()
        .map(|&a| {
            let want = fx.gen_active.accounts.get(&a).map(|st| {
                let mut copy = *st;
                copy.storage_root = fx
                    .gen_active
                    .storage
                    .get(&a)
                    .filter(|m| !m.is_empty())
                    .map_or(EMPTY_TRIE_HASH, oracle_storage_root);
                copy
            });
            (a, want)
        })
        .collect();

    // Exact verified OrdinaryHeader offsets from `src/page.rs:676-707,771` + payload regions:
    let page_probe_points: &[(usize, u8)] = &[
        (0, 0),    // magic (0..4)
        (4, 1),    // PageKind (4)
        (8, 2),    // CRC32C (8..12)
        (24, 3),   // page_id (24..32)
        (32, 4),   // birth_generation (32..40)
        (40, 5),   // aux_ref (40..56)
        (64, 6),   // start of slot directory / FanOut table
        (256, 7),  // early payload
        (1024, 0), // quarter payload
        (2048, 3), // mid payload
        (3072, 5), // late payload
        (4095, 7), // final byte of 4 KiB page
    ];

    let mut point_read_detections = 0usize;
    let mut total_flips = 0usize;
    for &(pid, kind) in &live_pages {
        for &(byte_off, bit) in page_probe_points {
            total_flips += 1;
            let mut img = fx.raw_db.clone();
            let abs = (pid as usize) * PAGE_SIZE + byte_off;
            img[abs] ^= 1u8 << bit;

            // Open with cold cache (`cache_bytes: 0`) so reads hit the corrupted page directly.
            let detected = match Database::open(RawImageStore::new(img), cold_config()) {
                Err(_) => true,
                Ok(db) => {
                    // Unconditionally run direct account & ALL-slot storage point reads FIRST on
                    // EVERY single corrupted image (all 12 probe offsets × all live pages!) —
                    // every `Ok` result MUST strictly equal the exact oracle value (ZERO silent
                    // wrong values!), and any `Err` proves point-read fail-closed detection!
                    let mut point_read_err = false;
                    let snap = db.begin_read(At::Head).expect("begin_read");
                    for &a in &fx.universe_accts {
                        match snap.get_account_direct(a) {
                            Err(_) => point_read_err = true,
                            Ok(got) => assert_eq!(
                                got, expected_accts[&a],
                                "SILENT CORRUPTION on get_account_direct (page {pid} {kind:?} off {byte_off} bit {bit})!"
                            ),
                        }
                        let acct_slots = fx.gen_active.storage.get(&a);
                        for &slot in &fx.universe_slots {
                            let want_slot = acct_slots.and_then(|m| m.get(&slot)).map(|v| v.0);
                            match snap.get_storage_direct(a, slot) {
                                Err(_) => point_read_err = true,
                                Ok(got) => assert_eq!(
                                    got, want_slot,
                                    "SILENT CORRUPTION on get_storage_direct (page {pid} {kind:?} off {byte_off} bit {bit})!"
                                ),
                            }
                        }
                    }
                    drop(snap);
                    if point_read_err {
                        point_read_detections += 1;
                    }

                    let merkle_err = db.verify_inline_merkle_v2().is_err();
                    let audit_err = db.audit_allocator().is_err();
                    let next_id = db.audit_allocator().map_or(pid + 1, |a| a.next_id);
                    let scrub_err = db.scrub_page_range(0, next_id).is_err();
                    let _ = db.shutdown();
                    point_read_err || merkle_err || audit_err || scrub_err
                }
            };
            assert!(
                detected,
                "UNDETECTED 1-bit flip on live page {pid} ({kind:?}) at byte {byte_off} bit {bit}!"
            );
        }
    }

    assert!(
        point_read_detections > 0,
        "direct point reads must detect corrupted tree pages fail-closed"
    );
    println!(
        "[S10 Format v6 live pages] fanout={fanout_count} branch_v3={branch_v3_count} data_v5={data_v5_count} freelist={freelist_count} flips_caught={total_flips} point_read_detections={point_read_detections}"
    );
}

/// Power cuts around a failed `CodeSlab` bulk load and the short append that follows it.
///
/// Rollback cuts the failed load off the data file and syncs that cut, so the file as it stands
/// after rollback is what a power cut can at worst return to. Every image between it and the
/// finished append must open with all synced bytecode. The control image shows what the sync
/// rules out: the cut undone under the new append leaves intact records of the failed load
/// behind a torn one. Recovery refuses that image without a valid `.cidx`. With one, it cuts
/// everything past the synced records.
#[test]
fn s8_code_slab_failed_bulk_load_then_short_append_power_cuts() {
    let small = |i: u8| {
        let bytes = vec![i; 200 + i as usize];
        (keccak256(&bytes), bytes)
    };
    let big = |i: u8| {
        let bytes = vec![i; 700 * 1024];
        (keccak256(&bytes), bytes)
    };
    let (synced, appended) = (small(1), small(2));

    for source_panics in [false, true] {
        let dir = tempdir().expect("tempdir");
        let code_path = dir.path().join("ethrexdb.code");
        let slab = CodeSlab::open_or_create(&code_path, 0).expect("create");
        slab.put(synced.0, &synced.1).expect("put");
        slab.sync_and_save_index().expect("sync");
        let cidx = std::fs::read(slab.index_path()).expect("read .cidx");
        let clean = std::fs::read(&code_path).expect("read data");

        let mut failed_load_image = Vec::new();
        let items = (3..6u8).map(|i| Ok(big(i))).chain(std::iter::from_fn(|| {
            // What reached the file before the source failed.
            failed_load_image = std::fs::read(&code_path).expect("read data mid-load");
            if source_panics {
                panic!("bytecode source failed");
            }
            Some(Err(ethrexdb::DbError::StateUnavailable))
        }));
        let load = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| slab.bulk_load(items)));
        assert!(!matches!(load, Ok(Ok(_))), "the load must fail");
        assert!(failed_load_image.len() > clean.len() + 1024 * 1024);
        let durable = std::fs::read(&code_path).expect("read data after rollback");
        assert_eq!(durable, clean, "rollback restores the synced file");

        slab.put(appended.0, &appended.1).expect("short append");
        let finished = std::fs::read(&code_path).expect("read data after append");
        drop(slab);

        let open_image_with = |image: &[u8], cidx: Option<&[u8]>| {
            let sub = tempdir().expect("image dir");
            let path = sub.path().join("ethrexdb.code");
            std::fs::write(&path, image).unwrap();
            if let Some(cidx) = cidx {
                std::fs::write(CodeSlab::index_path_for(&path), cidx).unwrap();
            }
            CodeSlab::open_or_create(&path, 0).map(|slab| (sub, slab))
        };
        let open_image = |image: &[u8]| open_image_with(image, Some(&cidx));
        // Every cut through the 40-byte record header, then a sample of the payload.
        let payload_at = durable.len() + 40;
        let cuts = (durable.len()..payload_at)
            .chain((payload_at..finished.len()).step_by(16))
            .chain([finished.len() - 1, finished.len()]);
        for len in cuts {
            // The length can reach the disk before the bytes do.
            let mut unwritten = finished[..len].to_vec();
            unwritten[durable.len()..].fill(0);
            for (kind, image) in [("torn", &finished[..len]), ("zeroed", &unwritten[..])] {
                let (_sub, slab) = open_image(image).unwrap_or_else(|e| {
                    panic!("panic={source_panics} {kind} append of {len} bytes: {e}")
                });
                assert_eq!(
                    slab.get(synced.0).expect("synced code").as_deref(),
                    Some(synced.1.as_slice())
                );
                let complete = kind == "torn" && len == finished.len();
                assert_eq!(slab.contains(appended.0), complete, "{kind} at {len}");
                slab.scrub_all().expect("scrub");
            }
        }

        let mut cut_undone = failed_load_image.clone();
        let torn_at = finished.len() - 1;
        cut_undone[durable.len()..torn_at].copy_from_slice(&finished[durable.len()..torn_at]);
        assert!(
            open_image_with(&cut_undone, None).is_err(),
            "without the synced cut this image could follow the append"
        );
        let (_sub, slab) = open_image(&cut_undone).expect("cut at the watermark");
        assert_eq!(slab.stats().num_codes, 1);
        assert_eq!(slab.stats().data_bytes, durable.len() as u64);
        assert!(slab.contains(synced.0) && !slab.contains(appended.0));
        slab.scrub_all().expect("scrub");
    }
}

#[test]
fn s10_bitrot_codeslab_cidx_and_interior_recovery_safety() {
    let dir = tempdir().expect("tempdir");
    let code_path = dir.path().join("ethrexdb.code");
    let cidx_path = code_path.with_extension("code.cidx");

    let bytecodes: Vec<Vec<u8>> = vec![
        vec![0x60, 0x00, 0x60, 0x00, 0xf3], // record 0: bytes 64..109 (hdr 64..104, payload 104..109)
        (0..128u8).collect(), // record 1: bytes 109..277 (hdr 109..149, payload 149..277)
        (0..4096usize)
            .map(|i| ((i * 37 + 13) & 0xFF) as u8)
            .collect(), // record 2: bytes 277..4413
    ];
    let hashes: Vec<H256> = bytecodes.iter().map(|b| keccak256(b)).collect();

    // First save record 0 so we have a stale `.cidx` covering ONLY [0] (allowing isolated testing
    // of interior corruption BEYOND the stale watermark in record 1!), then save [0, 1] for a
    // stale watermark covering [0, 1], then append record 2 and save full `.cidx`.
    {
        let slab = CodeSlab::open_or_create(&code_path, 0).expect("create code slab");
        slab.put(hashes[0], &bytecodes[0]).expect("put 0");
        slab.sync_and_save_index().expect("save stale cidx r0");
    }
    let stale_r0_cidx = std::fs::read(&cidx_path).expect("read stale r0 cidx");
    {
        let slab = CodeSlab::open_or_create(&code_path, 0).expect("reopen code slab r1");
        slab.put(hashes[1], &bytecodes[1]).expect("put 1");
        slab.sync_and_save_index().expect("save stale cidx r0+r1");
    }
    let stale_valid_cidx = std::fs::read(&cidx_path).expect("read stale cidx");
    let rec01_boundary_len = 64 + (40 + 5) + (40 + 128);

    // Append record 2 and save full `.cidx`.
    {
        let slab = CodeSlab::open_or_create(&code_path, 0).expect("reopen code slab");
        slab.put(hashes[2], &bytecodes[2]).expect("put 2");
        slab.sync_and_save_index().expect("save full cidx");
    }

    let clean_code = std::fs::read(&code_path).expect("read ethrexdb.code");
    let clean_cidx = std::fs::read(&cidx_path).expect("read ethrexdb.code.cidx");
    assert_eq!(clean_code.len(), 64 + (40 + 5) + (40 + 128) + (40 + 4096));

    // 1. `.cidx` 1-bit flips -> MUST set `recovered_from_scan == true`, `truncated_tail_bytes == 0`,
    //    and recover all 3 exact bytecodes!
    let cidx_probes = [
        0usize,
        8,
        16,
        24,
        32,
        clean_cidx.len() / 2,
        clean_cidx.len() - 4,
        clean_cidx.len() - 1,
    ];
    for &off in &cidx_probes {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        std::fs::write(&cp, &clean_code).unwrap();
        let mut bad_cidx = clean_cidx.clone();
        bad_cidx[off] ^= 1u8 << ((off % 8) as u8);
        std::fs::write(&ip, &bad_cidx).unwrap();

        let slab = CodeSlab::open_or_create(&cp, 0)
            .unwrap_or_else(|e| panic!(".cidx flip at byte {off} failed to recover via scan: {e}"));
        assert!(
            slab.stats().recovered_from_scan,
            ".cidx flip at byte {off} MUST trigger scan recovery"
        );
        assert_eq!(slab.stats().truncated_tail_bytes, 0);
        for (h, want) in hashes.iter().zip(bytecodes.iter()) {
            assert_eq!(
                slab.get(*h).expect("get after cidx recovery").as_deref(),
                Some(want.as_slice())
            );
        }
    }

    // 2. `ethrexdb.code` 64-byte header 1-bit flips -> open MUST fail closed (`Err`)!
    for off in [0usize, 4, 8, 12, 16, 32, 48, 60, 63] {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let mut bad_code = clean_code.clone();
        bad_code[off] ^= 1u8 << 2;
        std::fs::write(&cp, &bad_code).unwrap();
        std::fs::write(&ip, &clean_cidx).unwrap();

        let open_res = CodeSlab::open_or_create(&cp, 0);
        assert!(
            open_res.is_err(),
            "ethrexdb.code 64-byte header flip at byte {off} MUST fail closed"
        );
    }

    // 3. `ethrexdb.code` record 1-bit flips with valid `.cidx` -> exact damaged record MUST fail
    //    closed (`Err`), EVERY unaffected record MUST return exact bytes, AND `scrub_all()` MUST
    //    fail closed (`Err`)!
    let data_probes: &[(usize, usize)] = &[
        (64, 0),                   // record 0 hash
        (96, 0),                   // record 0 len
        (100, 0),                  // record 0 CRC32C
        (104, 0),                  // record 0 payload byte 0
        (108, 0),                  // record 0 payload last byte
        (120, 1),                  // record 1 header
        (200, 1),                  // record 1 payload
        (500, 2),                  // record 2 payload early
        (2048, 2),                 // record 2 payload mid
        (clean_code.len() - 1, 2), // record 2 payload last byte
    ];
    for &(off, expected_bad_rec) in data_probes {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let mut bad_code = clean_code.clone();
        bad_code[off] ^= 1u8 << 4;
        std::fs::write(&cp, &bad_code).unwrap();
        std::fs::write(&ip, &clean_cidx).unwrap();

        let slab = CodeSlab::open_or_create(&cp, 0).expect("open with valid cidx");
        assert!(
            slab.scrub_all().is_err(),
            "scrub_all MUST fail closed for flip at offset {off}"
        );
        for (idx, (h, want)) in hashes.iter().zip(bytecodes.iter()).enumerate() {
            if idx == expected_bad_rec {
                assert!(
                    slab.get(*h).is_err(),
                    "damaged record {idx} at offset {off} MUST fail closed"
                );
            } else {
                assert_eq!(
                    slab.get(*h).expect("unaffected record").as_deref(),
                    Some(want.as_slice()),
                    "unaffected record {idx} must still read cleanly when offset {off} is flipped"
                );
            }
        }
    }

    // 4a. Interior 1-bit bit-rot with MISSING `.cidx` (hash, payload, CRC, in-bounds `len`, and
    //     `len > MAX_BYTECODE_LEN`) AND STALE VALID `.cidx` before watermark — MUST fail closed
    //     (`Err`) on BOTH `open_or_create` AND `open_read_only` AND preserve exact bit-identical
    //     file contents!
    for (case_label, cidx_opt, flip_off, flip_bit) in [
        ("missing-cidx-hash-flip", None, 64usize, 3u8),
        ("missing-cidx-payload-flip", None, 105usize, 3u8),
        ("missing-cidx-crc-flip", None, 100usize, 3u8),
        ("missing-cidx-len-flip-inbounds", None, 96usize, 3u8), // len 5 -> 13
        ("missing-cidx-len-flip-oob", None, 99usize, 0u8),      // len > MAX_BYTECODE_LEN
        (
            "stale-cidx-before-wm-payload",
            Some(&stale_valid_cidx),
            105usize,
            3u8,
        ),
        (
            "stale-cidx-before-wm-len",
            Some(&stale_valid_cidx),
            96usize,
            3u8,
        ),
        // Record 1 starts at 109 and is followed by intact record 2.
        ("missing-cidx-rec1-payload", None, 155usize, 2u8),
        ("missing-cidx-rec1-len", None, 141usize, 4u8),
    ] {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let mut bad_code = clean_code.clone();
        bad_code[flip_off] ^= 1u8 << flip_bit;
        std::fs::write(&cp, &bad_code).unwrap();
        if let Some(cidx_bytes) = cidx_opt {
            std::fs::write(&ip, cidx_bytes).unwrap();
        }
        assert!(
            CodeSlab::open_or_create(&cp, 0).is_err(),
            "{case_label}: open_or_create MUST fail closed on interior bit-rot!"
        );
        assert!(
            CodeSlab::open_read_only(&cp, 0).is_err(),
            "{case_label}: open_read_only MUST fail closed on interior bit-rot!"
        );
        assert_eq!(
            std::fs::read(&cp).unwrap(),
            bad_code,
            "{case_label}: ethrexdb.code bytes MUST remain bit-identical after rejected open"
        );
        if let Some(cidx_bytes) = cidx_opt {
            assert_eq!(
                std::fs::read(&ip).unwrap(),
                *cidx_bytes,
                "{case_label}: .cidx bytes MUST remain bit-identical after rejected open"
            );
        }
    }

    // 4b. The same damage to record 1 under a STALE VALID `.cidx` whose watermark is 109: no sync
    //     was ever acknowledged for records 1 and 2, so BOTH opens MUST recover record 0 alone, and
    //     `open_or_create` MUST cut the file at the watermark.
    let watermark = 64 + (40 + 5);
    assert_eq!(stale_r0_cidx[16..24], (watermark as u64).to_le_bytes());
    for (case_label, flip_off, flip_bit) in [
        ("stale-cidx-beyond-wm-rec1-payload", 155usize, 2u8),
        ("stale-cidx-beyond-wm-rec1-len", 141usize, 4u8),
    ] {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let mut bad_code = clean_code.clone();
        bad_code[flip_off] ^= 1u8 << flip_bit;
        std::fs::write(&cp, &bad_code).unwrap();
        std::fs::write(&ip, &stale_r0_cidx).unwrap();
        let check = |slab: &CodeSlab| {
            let stats = slab.stats();
            assert!(stats.recovered_from_scan, "{case_label}");
            assert_eq!(
                stats.truncated_tail_bytes,
                (clean_code.len() - watermark) as u64,
                "{case_label}"
            );
            assert_eq!(stats.num_codes, 1, "{case_label}");
            assert_eq!(
                slab.get(hashes[0]).expect("record 0").as_deref(),
                Some(bytecodes[0].as_slice()),
                "{case_label}"
            );
        };
        check(&CodeSlab::open_read_only(&cp, 0).expect(case_label));
        assert_eq!(std::fs::read(&cp).unwrap(), bad_code, "{case_label}");
        let slab = CodeSlab::open_or_create(&cp, 0).expect(case_label);
        check(&slab);
        assert_eq!(
            std::fs::read(&cp).unwrap(),
            &clean_code[..watermark],
            "{case_label}"
        );
        slab.scrub_all().expect(case_label);
    }

    // 5. Truncation of `ethrexdb.code` below a CRC32C-valid `.cidx` committed watermark — testing
    //    ALL THREE boundaries independently:
    //    (a) 1-byte truncation,
    //    (b) exact record-boundary truncation (all remaining records 100% valid, isolating the
    //        early `committed > file_len` guard!), and
    //    (c) complete 0-byte truncation (proving `file_len == 0` never overwrites surviving `.cidx`!).
    for (trunc_label, trunc_len) in [
        ("minus-1-byte", clean_code.len() - 1),
        ("exact-record-boundary", rec01_boundary_len),
        ("zero-bytes", 0usize),
    ] {
        let sub = tempdir().expect("sub tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let truncated_bytes = &clean_code[..trunc_len];
        std::fs::write(&cp, truncated_bytes).unwrap();
        std::fs::write(&ip, &clean_cidx).unwrap();
        assert!(
            CodeSlab::open_or_create(&cp, 0).is_err(),
            "open_or_create MUST fail closed on {trunc_label} truncation below valid .cidx watermark"
        );
        assert!(
            CodeSlab::open_read_only(&cp, 0).is_err(),
            "open_read_only MUST fail closed on {trunc_label} truncation below valid .cidx watermark"
        );
        assert_eq!(
            std::fs::read(&cp).unwrap(),
            truncated_bytes,
            "{trunc_label}: ethrexdb.code MUST remain bit-identical after rejected open"
        );
        assert_eq!(
            std::fs::read(&ip).unwrap(),
            clean_cidx,
            "{trunc_label}: surviving .cidx evidence MUST remain bit-identical after rejected open"
        );
    }

    // 6. Inconclusive bounded resynchronization (`> 2 MiB` remaining tail after corrupt `len`
    //    header with missing `.cidx`): MUST fail closed (`Err`) on BOTH `open_or_create` AND
    //    `open_read_only` instead of silently truncating an intact subsequent large record!
    {
        let sub = tempdir().expect("sub large tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        let big_code_0 = vec![0x5Bu8; 2 * 1024 * 1024 + 4096];
        let big_code_1 = vec![0x60u8; 4096];
        let h0 = keccak256(&big_code_0);
        let h1 = keccak256(&big_code_1);
        {
            let slab = CodeSlab::open_or_create(&cp, 0).expect("create big slab");
            slab.put(h0, &big_code_0).expect("put big 0");
            slab.put(h1, &big_code_1).expect("put big 1");
            slab.sync_and_save_index().expect("sync big");
        }
        std::fs::remove_file(&ip).expect("remove big cidx");
        let mut bad_big = std::fs::read(&cp).expect("read big slab");
        // Flip record 0's `len` header MSB so direct successor offset is lost and remaining tail
        // exceeds the 2 MiB resync scan window!
        bad_big[99] ^= 1u8;
        std::fs::write(&cp, &bad_big).unwrap();
        assert!(
            CodeSlab::open_or_create(&cp, 0).is_err(),
            "inconclusive >2 MiB resync MUST fail closed on open_or_create"
        );
        assert!(
            CodeSlab::open_read_only(&cp, 0).is_err(),
            "inconclusive >2 MiB resync MUST fail closed on open_read_only"
        );
        assert_eq!(
            std::fs::read(&cp).unwrap(),
            bad_big,
            "inconclusive resync MUST NOT mutate or truncate ethrexdb.code"
        );
    }

    // 7. Genuine OS I/O error reading `.cidx` (simulated deterministically via directory at
    //    `ethrexdb.code.cidx` — portable across ext4/tmpfs/btrfs where empty dirs may report
    //    `len() == 0`!) MUST propagate `DbError::Io(IoError::Os(_))` on BOTH `open_or_create` AND
    //    `open_read_only` without mutating `ethrexdb.code`!
    #[cfg(unix)]
    {
        let sub = tempdir().expect("sub eisdir tempdir");
        let cp = sub.path().join("ethrexdb.code");
        let ip = cp.with_extension("code.cidx");
        std::fs::write(&cp, &clean_code).unwrap();
        std::fs::create_dir(&ip).unwrap();
        assert!(
            matches!(
                CodeSlab::open_or_create(&cp, 0),
                Err(ethrexdb::DbError::Io(IoError::Os(_)))
            ),
            "open_or_create MUST propagate genuine .cidx IoError::Os instead of silently skipping watermark"
        );
        assert!(
            matches!(
                CodeSlab::open_read_only(&cp, 0),
                Err(ethrexdb::DbError::Io(IoError::Os(_)))
            ),
            "open_read_only MUST propagate genuine .cidx IoError::Os instead of silently skipping watermark"
        );
        assert_eq!(
            std::fs::read(&cp).unwrap(),
            clean_code,
            ".cidx OS I/O failure MUST leave ethrexdb.code bit-identical"
        );
    }
}

#[test]
fn s10_bitrot_lidx_sflt_and_hotpages_sidecars() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("ethrexdb.dat");
    let lidx_path = default_lidx_path(&db_path);
    let sflt_path = db_path.with_extension("sflt");
    let hot_path = default_hot_pages_path(&db_path);

    let genesis = BlockId {
        number: 0,
        hash: keccak256(b"s10-sidecar-genesis"),
        state_root: EMPTY_TRIE_HASH,
    };
    let store = Arc::new(PosixFileStore::create_new(&db_path).expect("create posix"));
    let db = Database::create_v6(
        store,
        Config {
            cache_bytes: 4 * 1024 * 1024,
            auto_checkpoint: false,
            async_checkpoint: false,
            ..Default::default()
        },
        genesis,
    )
    .expect("create_v6");

    let mut oracle_accts: AccountMap = BTreeMap::new();
    let mut oracle_slots: StorageMap = BTreeMap::new();
    let mut accts = Vec::new();
    let mut slots = Vec::new();
    let universe_accts: Vec<AccountHash> = (0..80u64)
        .map(|i| AccountHash(tagged_hash("s10-sc-acct", i)))
        .collect();
    let universe_slots: Vec<SlotHash> = (0..4u64)
        .map(|s| SlotHash(tagged_hash("s10-sc-slot", s)))
        .collect();
    let absent_slots: Vec<SlotHash> = (0..4u64)
        .map(|s| SlotHash(tagged_hash("s10-sc-absent", s)))
        .collect();

    for (i, &a) in universe_accts.iter().enumerate() {
        let st = AccountState {
            nonce: i as u64 + 1,
            balance: U256::from_u64(50_000 + i as u64),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        oracle_accts.insert(a, st);
        accts.push((a, Some(st)));
        let mut sm = Vec::new();
        for (s, &sh) in universe_slots.iter().enumerate() {
            let v = U256::from_u64((i as u64) * 1000 + s as u64 + 1);
            oracle_slots.entry(a).or_default().insert(sh, v);
            sm.push((sh, Some(v)));
        }
        slots.push((a, sm));
    }

    let b1_hash = keccak256(b"s10-sc-b1");
    let rec = db
        .commit_flat_v2(FlatBlockUpdate {
            parent: genesis,
            block_number: 1,
            block_hash: b1_hash,
            accounts: accts,
            storage: slots,
            wiped_storages: vec![],
        })
        .expect("commit");
    let want_root = oracle_state_root(&oracle_accts, &oracle_slots);
    assert_eq!(rec.state_root, want_root);
    let dur1 = db.checkpoint_through(b1_hash).expect("checkpoint");
    let expected_snap = CommittedSnapshot {
        generation: dur1.generation,
        block: rec.visible.block,
        accounts: oracle_accts,
        storage: oracle_slots,
    };

    // Touch pages so S3FifoPageCache has resident hot pages before saving `.hotpages`.
    {
        let snap = db.begin_read(At::Head).expect("read");
        for &a in &universe_accts {
            let _ = snap.get_account_direct(a).expect("read acct");
        }
    }

    db.build_leaf_directory().expect("build lidx");
    assert!(db.save_leaf_directory(&lidx_path).expect("save lidx"));
    db.build_storage_filter_auto(256 * 1024, 10.0)
        .expect("build bloom sflt");
    assert!(db.save_storage_filter(&sflt_path).expect("save bloom sflt"));
    let ribbon_sflt_path = dir.path().join("ethrexdb.ribbon.sflt");
    db.build_storage_filter_ribbon(256 * 1024, 8)
        .expect("build ribbon sflt");
    assert!(
        db.save_storage_filter(&ribbon_sflt_path)
            .expect("save ribbon sflt")
    );
    let cancel = AtomicBool::new(false);
    let saved_hints = db
        .save_hot_page_hints_cancellable(&hot_path, 512, &cancel)
        .expect("save hotpages");
    assert!(matches!(saved_hints, ethrexdb::SaveHintsOutcome::Saved(n) if n > 0));
    db.shutdown().expect("shutdown");
    drop(db);

    let clean_lidx = std::fs::read(&lidx_path).expect("read lidx");
    let clean_sflt = std::fs::read(&sflt_path).expect("read bloom sflt");
    let clean_ribbon_sflt = std::fs::read(&ribbon_sflt_path).expect("read ribbon sflt");
    let clean_hot = std::fs::read(&hot_path).expect("read hotpages");
    assert!(clean_lidx.len() > 96);
    assert_eq!(&clean_sflt[0..8], b"EDBSFLT1");
    assert!(clean_sflt.len() > 80);
    assert_eq!(&clean_ribbon_sflt[0..8], b"EDBSFLT2");
    assert!(clean_ribbon_sflt.len() > 96);
    assert!(clean_hot.len() > 72);

    // 1. Fresh cold DB in a sidecar-free directory for `.lidx` 1-bit bit-rot checks (so
    //    `Database::open` does not auto-attach the clean sibling `ethrexdb.dat.lidx`!):
    {
        let sub = tempdir().expect("lidx sub");
        let sub_db = sub.path().join("ethrexdb.dat");
        std::fs::copy(&db_path, &sub_db).unwrap();
        let db = Database::open(
            Arc::new(PosixFileStore::open(&sub_db).expect("reopen lidx")),
            cold_config(),
        )
        .expect("reopen lidx");
        assert!(db.leaf_directory_stats().is_none());
        let lidx_probes = [
            0usize,
            8,
            16,
            32,
            48,
            72,
            clean_lidx.len() / 2,
            clean_lidx.len() - 4,
            clean_lidx.len() - 1,
        ];
        for &off in &lidx_probes {
            let mut bad = clean_lidx.clone();
            bad[off] ^= 1u8 << ((off % 8) as u8);
            let p = sub.path().join(format!("bad_{off}.lidx"));
            std::fs::write(&p, &bad).unwrap();
            let rejected = matches!(db.load_leaf_directory(&p), Ok(None) | Err(_));
            assert!(
                rejected,
                "1-bit flip in .lidx at byte {off} MUST be rejected fail-closed"
            );
            assert!(db.leaf_directory_stats().is_none());
        }
        verify_full_db_matches_snapshot(
            &db,
            &expected_snap,
            &universe_accts,
            &universe_slots,
            "post-corrupt-lidx",
        );
        // Clean `.lidx` attaches cleanly and serves exact full universe.
        assert!(
            db.load_leaf_directory(&lidx_path)
                .expect("clean lidx")
                .is_some()
        );
        verify_full_db_matches_snapshot(
            &db,
            &expected_snap,
            &universe_accts,
            &universe_slots,
            "post-clean-lidx",
        );
        db.shutdown().expect("shutdown");
    }

    // 2. Fresh cold DB in a sidecar-free directory for BOTH `EDBSFLT1` (Bloom, CRC at offset 76)
    //    AND `EDBSFLT2` (Ribbon, state_root tag at 88 & CRC at offset 92) 1-bit bit-rot checks!
    for (fmt_label, clean_bytes, clean_path, probes) in [
        (
            "EDBSFLT1-bloom",
            &clean_sflt,
            &sflt_path,
            vec![
                0usize,
                8,
                16,
                32,
                48,
                64,
                76, // EDBSFLT1 Bloom CRC32C (`src/storage_filter.rs:1256,1410`)
                clean_sflt.len() / 2,
                clean_sflt.len() - 4,
                clean_sflt.len() - 1,
            ],
        ),
        (
            "EDBSFLT2-ribbon",
            &clean_ribbon_sflt,
            &ribbon_sflt_path,
            vec![
                0usize,
                8,
                16,
                32,
                48,
                64,
                76,
                88, // EDBSFLT2 state_root binding tag (`src/storage_filter.rs:1259`)
                92, // EDBSFLT2 Ribbon CRC32C (`src/storage_filter.rs:1257,1541`)
                clean_ribbon_sflt.len() / 2,
                clean_ribbon_sflt.len() - 4,
                clean_ribbon_sflt.len() - 1,
            ],
        ),
    ] {
        let sub = tempdir().expect("sflt sub");
        let sub_db = sub.path().join("ethrexdb.dat");
        std::fs::copy(&db_path, &sub_db).unwrap();
        let db = Database::open(
            Arc::new(PosixFileStore::open(&sub_db).expect("reopen sflt")),
            cold_config(),
        )
        .expect("reopen sflt");
        assert!(db.storage_filter_stats().is_none());
        for &off in &probes {
            let mut bad = clean_bytes.clone();
            bad[off] ^= 1u8 << (((off + 3) % 8) as u8);
            let p = sub.path().join(format!("bad_{fmt_label}_{off}.sflt"));
            std::fs::write(&p, &bad).unwrap();
            let rejected = matches!(db.load_storage_filter(&p), Ok(None) | Err(_));
            assert!(
                rejected,
                "1-bit flip in {fmt_label} .sflt at byte {off} MUST be rejected fail-closed"
            );
            assert!(db.storage_filter_stats().is_none());
        }
        verify_full_db_matches_snapshot(
            &db,
            &expected_snap,
            &universe_accts,
            &universe_slots,
            &format!("post-corrupt-{fmt_label}"),
        );
        // Clean `.sflt` attaches cleanly and produces 0 false negatives across ALL 80×4 keys!
        assert!(
            db.load_storage_filter(clean_path)
                .expect("clean sflt")
                .is_some(),
            "clean {fmt_label} .sflt must load cleanly"
        );
        verify_full_db_matches_snapshot(
            &db,
            &expected_snap,
            &universe_accts,
            &universe_slots,
            &format!("post-clean-{fmt_label}"),
        );
        let snap = db.begin_read(At::Head).expect("read");
        for &a in &universe_accts {
            for &abs in &absent_slots {
                assert_eq!(snap.get_storage_direct(a, abs).expect("absent slot"), None);
            }
        }
        drop(snap);
        db.shutdown().expect("shutdown");
    }

    // 3. Fresh cold-cache DB in a sidecar-free directory for `.hotpages` 1-bit bit-rot checks
    //    (including exact header & payload CRC32C fields at offsets 64 and 68 from
    //    `src/db.rs:10562-10564`!): assert ZERO cache frames admitted on every failed warm!
    {
        let sub = tempdir().expect("hot sub");
        let sub_db = sub.path().join("ethrexdb.dat");
        std::fs::copy(&db_path, &sub_db).unwrap();
        let db = Database::open(
            Arc::new(PosixFileStore::open(&sub_db).expect("reopen hotpages")),
            Config {
                cache_bytes: 2 * 1024 * 1024,
                auto_checkpoint: false,
                async_checkpoint: false,
                ..Default::default()
            },
        )
        .expect("reopen hotpages");
        let resident_before = db.cache_stats().resident_frames;
        let hot_probes = [
            0usize,
            8,
            16,
            32,
            48,
            64, // payload CRC32C (`src/db.rs:10562`)
            68, // header CRC32C (`src/db.rs:10564`)
            clean_hot.len() / 2,
            clean_hot.len() - 4,
            clean_hot.len() - 1,
        ];
        for &off in &hot_probes {
            let mut bad = clean_hot.clone();
            bad[off] ^= 1u8 << (((off + 5) % 8) as u8);
            let p = sub.path().join(format!("bad_{off}.hotpages"));
            std::fs::write(&p, &bad).unwrap();
            let res = db.warm_cache_from_hints(&p, 2 * 1024 * 1024, &cancel);
            assert!(
                res.is_err(),
                "1-bit flip in .hotpages at byte {off} MUST fail closed"
            );
            assert_eq!(
                db.cache_stats().resident_frames,
                resident_before,
                "failed .hotpages warm at byte {off} MUST NOT admit any partial cache frames"
            );
        }
        // Clean `.hotpages` warms cleanly after all failed corrupt loads!
        let warm_ok = db
            .warm_cache_from_hints(&hot_path, 2 * 1024 * 1024, &cancel)
            .expect("clean hotpages");
        assert!(warm_ok.pages_admitted > 0);
        verify_full_db_matches_snapshot(
            &db,
            &expected_snap,
            &universe_accts,
            &universe_slots,
            "post-clean-hotpages",
        );
        db.shutdown().expect("shutdown");
    }

    // 4. Real-file 1-bit flip directly on `ethrexdb.dat` active root `state_root` (offset 120)
    //    fails over cleanly to backup root (genesis)!
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&db_path)
        .unwrap();
    let mut r0 = AlignedPage::zeroed();
    let mut r1 = AlignedPage::zeroed();
    f.read_exact(&mut r0.0).unwrap();
    f.read_exact(&mut r1.0).unwrap();
    let d0 = RootPage::decode(&r0, 0).unwrap();
    let d1 = RootPage::decode(&r1, 1).unwrap();
    let active_slot = if d0.generation > d1.generation {
        0u64
    } else {
        1u64
    };
    f.seek(SeekFrom::Start(active_slot * PAGE_SIZE as u64 + 120))
        .unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    b[0] ^= 1u8;
    f.seek(SeekFrom::Start(active_slot * PAGE_SIZE as u64 + 120))
        .unwrap();
    f.write_all(&b).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let failover = Database::open(
        Arc::new(PosixFileStore::open(&db_path).expect("open failover")),
        cold_config(),
    )
    .expect("real-file 1-bit active root rot must fail over cleanly");
    assert_eq!(failover.durable_head().block, genesis);
    assert_eq!(
        failover.verify_inline_merkle_v2().expect("verify"),
        EMPTY_TRIE_HASH
    );
    let scrub = failover.scrub_all_pages().expect("scrub failover");
    assert!(!scrub.alternate_root_valid);
    failover.shutdown().expect("shutdown");
}
