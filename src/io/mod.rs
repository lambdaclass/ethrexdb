#![deny(unsafe_code)]

pub mod fault;
pub mod posix;
#[cfg(target_os = "linux")]
pub mod uring;
#[cfg(not(target_os = "linux"))]
pub(crate) mod uring {
    /// Safe no-op stub on non-Linux platforms.
    #[inline]
    pub(crate) fn lower_background_thread_priority_and_yield_core0() {}
}

use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use thiserror::Error;

use crate::cache::{FastBuildHasher, PageFramePool, StripedCounter};
use crate::page::{AlignedPage, PAGE_SIZE, PageError, PageId};

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn next_instance_id() -> u64 {
    NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Error)]
pub enum IoError {
    #[error("OS I/O error: {0}")]
    Os(#[from] io::Error),
    #[error("unexpected EOF reading page {page_id} (got {got} bytes, expected {PAGE_SIZE})")]
    UnexpectedEof { page_id: PageId, got: usize },
    #[error("short write on page {page_id} (wrote {wrote} bytes, expected {PAGE_SIZE})")]
    ShortWrite { page_id: PageId, wrote: usize },
    #[error("page validation error: {0}")]
    CorruptPage(#[from] PageError),
    #[error("O_DIRECT / io_uring unsupported: {0}")]
    DirectIoUnsupported(String),
    #[error("file is already exclusively locked by another process")]
    FileLocked,
    #[error("page offset overflow for page {0}")]
    OffsetOverflow(PageId),
    #[error("injected fault: {0}")]
    Injected(String),
    #[error("no space left on device (ENOSPC)")]
    NoSpace,
}

impl IoError {
    pub fn clone_kind(&self) -> Self {
        match self {
            Self::Os(e) => {
                if let Some(code) = e.raw_os_error() {
                    Self::Os(io::Error::from_raw_os_error(code))
                } else {
                    Self::Os(io::Error::new(e.kind(), e.to_string()))
                }
            }
            Self::UnexpectedEof { page_id, got } => Self::UnexpectedEof {
                page_id: *page_id,
                got: *got,
            },
            Self::ShortWrite { page_id, wrote } => Self::ShortWrite {
                page_id: *page_id,
                wrote: *wrote,
            },
            Self::CorruptPage(e) => Self::CorruptPage(e.clone()),
            Self::DirectIoUnsupported(s) => Self::DirectIoUnsupported(s.clone()),
            Self::FileLocked => Self::FileLocked,
            Self::OffsetOverflow(id) => Self::OffsetOverflow(*id),
            Self::Injected(s) => Self::Injected(s.clone()),
            Self::NoSpace => Self::NoSpace,
        }
    }
}

/// Checked byte offset for a page ID (`page_id * 4096`).
#[inline]
pub fn page_offset(id: PageId) -> Result<u64, IoError> {
    id.checked_mul(PAGE_SIZE as u64)
        .ok_or(IoError::OffsetOverflow(id))
}

/// Page write descriptor carrying page ID and an exact 4,096-byte aligned buffer.
#[derive(Clone, Copy, Debug)]
pub struct WritePage<'a> {
    pub id: PageId,
    pub data: &'a AlignedPage,
}

/// Owned indexed outcomes for a `PageStore::read_pages` batch.
///
/// Returned as `Arc<AlignedPage>` so cold NVMe reads admit directly into `S3FifoPageCache`
/// with zero intermediate `Box -> Arc` 4 KiB copy.
#[derive(Debug)]
pub struct ReadBatch {
    pub outcomes: Vec<Result<Arc<AlignedPage>, IoError>>,
}

/// Atomic I/O counters shared by all backends.
#[derive(Debug, Default)]
pub struct IoTelemetry {
    buffered_points: StripedCounter,
    slow_buffered_points: StripedCounter,
    pub(crate) read_calls: StripedCounter,
    pub(crate) read_pages_requested: StripedCounter,
    pub(crate) read_pages_completed: StripedCounter,
    pub(crate) read_bytes: StripedCounter,
    pub(crate) singleflight_coalesced_reads: StripedCounter,
    pub write_calls: AtomicU64,
    pub write_pages: AtomicU64,
    pub write_bytes: AtomicU64,
    pub sync_calls: AtomicU64,
    pub sync_total_ns: AtomicU64,
    pub uring_enters: AtomicU64,
    pub uring_sqes_submitted: AtomicU64,
    pub uring_extra_enters: AtomicU64,
    pub uring_fixed_sqes: AtomicU64,
    pub uring_coalesced_pages: AtomicU64,
    pub writeback_kicks: AtomicU64,
    pub writeback_bytes: AtomicU64,
    pub writeback_total_ns: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStatsSnapshot {
    pub read_calls: u64,
    pub read_pages_requested: u64,
    pub read_pages_completed: u64,
    pub read_bytes: u64,
    pub singleflight_coalesced_reads: u64,
    pub write_calls: u64,
    pub write_pages: u64,
    pub write_bytes: u64,
    pub sync_calls: u64,
    pub sync_total_ns: u64,
    pub uring_enters: u64,
    pub uring_sqes_submitted: u64,
    pub uring_extra_enters: u64,
    pub uring_fixed_sqes: u64,
    pub uring_coalesced_pages: u64,
    pub writeback_kicks: u64,
    pub writeback_bytes: u64,
    pub writeback_total_ns: u64,
}

impl IoTelemetry {
    #[inline]
    fn record_buffered_point(&self, start: std::time::Instant, success: bool) {
        if !success || start.elapsed() >= std::time::Duration::from_micros(40) {
            self.slow_buffered_points.inc();
        }
        self.buffered_points.inc();
    }

    fn buffered_points(&self) -> (u64, u64) {
        (
            self.buffered_points.load(),
            self.slow_buffered_points.load(),
        )
    }

    #[inline]
    pub fn record_read_call(&self, pages_requested: u64) {
        self.read_calls.inc();
        self.read_pages_requested.add(pages_requested);
    }

    #[inline]
    pub fn record_read_completed(&self, pages: u64, bytes: u64) {
        self.read_pages_completed.add(pages);
        self.read_bytes.add(bytes);
    }

    pub fn snapshot(&self) -> IoStatsSnapshot {
        IoStatsSnapshot {
            read_calls: self.read_calls.load(),
            read_pages_requested: self.read_pages_requested.load(),
            read_pages_completed: self.read_pages_completed.load(),
            read_bytes: self.read_bytes.load(),
            singleflight_coalesced_reads: self.singleflight_coalesced_reads.load(),
            write_calls: self.write_calls.load(Ordering::Relaxed),
            write_pages: self.write_pages.load(Ordering::Relaxed),
            write_bytes: self.write_bytes.load(Ordering::Relaxed),
            sync_calls: self.sync_calls.load(Ordering::Relaxed),
            sync_total_ns: self.sync_total_ns.load(Ordering::Relaxed),
            uring_enters: self.uring_enters.load(Ordering::Relaxed),
            uring_sqes_submitted: self.uring_sqes_submitted.load(Ordering::Relaxed),
            uring_extra_enters: self.uring_extra_enters.load(Ordering::Relaxed),
            uring_fixed_sqes: self.uring_fixed_sqes.load(Ordering::Relaxed),
            uring_coalesced_pages: self.uring_coalesced_pages.load(Ordering::Relaxed),
            writeback_kicks: self.writeback_kicks.load(Ordering::Relaxed),
            writeback_bytes: self.writeback_bytes.load(Ordering::Relaxed),
            writeback_total_ns: self.writeback_total_ns.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.read_calls.reset();
        self.read_pages_requested.reset();
        self.read_pages_completed.reset();
        self.read_bytes.reset();
        self.singleflight_coalesced_reads.reset();
        self.write_calls.store(0, Ordering::Relaxed);
        self.write_pages.store(0, Ordering::Relaxed);
        self.write_bytes.store(0, Ordering::Relaxed);
        self.sync_calls.store(0, Ordering::Relaxed);
        self.sync_total_ns.store(0, Ordering::Relaxed);
        self.uring_enters.store(0, Ordering::Relaxed);
        self.uring_sqes_submitted.store(0, Ordering::Relaxed);
        self.uring_extra_enters.store(0, Ordering::Relaxed);
        self.uring_fixed_sqes.store(0, Ordering::Relaxed);
        self.uring_coalesced_pages.store(0, Ordering::Relaxed);
        self.writeback_kicks.store(0, Ordering::Relaxed);
        self.writeback_bytes.store(0, Ordering::Relaxed);
        self.writeback_total_ns.store(0, Ordering::Relaxed);
    }
}

/// Storage backend contract per ARCHITECTURE.md §4.
pub trait PageStore: Send + Sync {
    /// Whether the backend bypasses the operating system page cache.
    fn uses_direct_io(&self) -> bool {
        false
    }

    /// Lifetime counts of buffered single-page requests and slow requests.
    /// Direct I/O and uninstrumented stores keep conservative prefetch behavior.
    fn buffered_point_reads(&self) -> Option<(u64, u64)> {
        None
    }

    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError>;

    /// Zero-allocation single-page read directly into caller-owned `dst` (e.g. an L1-hot
    /// thread-local buffer). Default delegates to [`Self::read_pages`]; buffered POSIX/uring
    /// stores override this to issue a direct `pread64` with zero `Vec`/`Arc`/`memset(0)` churn.
    fn read_page_into(&self, id: PageId, dst: &mut AlignedPage) -> Result<(), IoError> {
        let mut batch = self.read_pages(&[id])?;
        if batch.outcomes.len() != 1 {
            return Err(IoError::UnexpectedEof {
                page_id: id,
                got: 0,
            });
        }
        let page = batch.outcomes.pop().unwrap()?;
        dst.0.copy_from_slice(&page.0);
        Ok(())
    }

    /// Progressively read `ids`, invoking `on_page(idx, outcome)` as each page completes (in
    /// arbitrary completion order) so callers can overlap CPU CRC32C verification, page decoding,
    /// and cache admission with in-flight NVMe tail latency.
    ///
    /// Contract:
    /// - When returning `Ok(())`, every `idx in 0..ids.len()` is delivered at most once (and
    ///   exactly once for well-formed stores).
    /// - `on_page` MUST NOT block on application locks that may be held by another thread
    ///   concurrently awaiting singleflight reads on the same `PageStore`, and SHOULD NOT
    ///   re-entrantly invoke methods on the same `PageStore` instance.
    fn read_pages_streaming(
        &self,
        ids: &[PageId],
        on_page: &mut dyn FnMut(usize, Result<Arc<AlignedPage>, IoError>),
    ) -> Result<(), IoError> {
        let batch = self.read_pages(ids)?;
        for (idx, outcome) in batch.outcomes.into_iter().enumerate() {
            on_page(idx, outcome);
        }
        Ok(())
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError>;
    fn sync_data(&self) -> Result<(), IoError>;
    fn ensure_len(&self, pages: u64) -> Result<(), IoError>;
    fn len_bytes(&self) -> Result<u64, IoError>;

    /// Shrink the backing file down to `pages * PAGE_SIZE` bytes after BOTH durable root slots
    /// and all live MVCC snapshots have advanced to `next_id <= pages` (crash-safe tail shrink).
    fn truncate_len(&self, _pages: u64) -> Result<(), IoError> {
        Ok(())
    }

    /// Unique runtime identity of this store instance for cache-key isolation.
    /// Unique backing-store identity used for S3-FIFO cache keying and exclusive writer-lease
    /// arbitration. Wrappers forwarding I/O to an underlying `PageStore` MUST delegate
    /// `instance_id()` to that underlying store so concurrent aliases share one writer lease.
    fn instance_id(&self) -> u64;

    /// Read cumulative I/O telemetry counters.
    fn stats(&self) -> IoStatsSnapshot;

    /// Reset I/O telemetry counters (for benchmark phase isolation).
    fn reset_stats(&self);

    /// Advise the OS to drop buffered page-cache entries for this file (used by cold benchmarks).
    fn advise_dontneed(&self) -> Result<(), IoError> {
        Ok(())
    }

    /// Attach a shared pre-faulted / recycled `PageFramePool` so `read_pages` can reuse
    /// pre-faulted `Arc<AlignedPage>` buffers without hitting `malloc` / minor page faults.
    fn attach_frame_pool(&self, _pool: Arc<PageFramePool>) {}

    /// Detach any attached `PageFramePool` (called on `Database::shutdown` / drop so pooled
    /// frames are freed immediately even if the caller retains the `PageStore`).
    fn detach_frame_pool(&self) {}

    /// Optional filesystem path of the backing database file, used for automatic sidecar discovery
    /// (e.g., `<db_path>.lidx`). Returns `None` for in-memory or virtual stores.
    fn backing_path(&self) -> Option<&std::path::Path> {
        None
    }

    /// Current live filesystem path of the backing database file, reflecting any atomic
    /// `Database::relocate_backing_file` or `Database::set_sidecar_base_path` update even when
    /// the same `Arc<dyn PageStore>` is reused across reopen.
    fn current_backing_path(&self) -> Option<std::path::PathBuf> {
        self.backing_path().map(std::path::Path::to_path_buf)
    }

    /// Returns `true` iff `set_backing_path` actually updates `current_backing_path` on this store.
    fn supports_backing_path_update(&self) -> bool {
        false
    }

    /// Update the live filesystem path recorded on this store after relocating the backing file.
    fn set_backing_path(&self, _path: std::path::PathBuf) {}

    /// Optional `(dev, ino)` file identity obtained directly from the live open database file
    /// descriptor (`fstat`), immune to working-directory changes and symlink retargeting.
    fn backing_file_id(&self) -> Option<(u64, u64)> {
        None
    }
}

// ============================================================================
// Sharded cross-caller in-flight page coalescing (Singleflight on `(PageId, write_epoch)`)
// ============================================================================

const INFLIGHT_SHARDS: usize = 64;

#[inline]
fn clone_read_outcome(
    outcome: &Result<Arc<AlignedPage>, IoError>,
) -> Result<Arc<AlignedPage>, IoError> {
    match outcome {
        Ok(page) => Ok(Arc::clone(page)),
        Err(err) => Err(err.clone_kind()),
    }
}

#[inline]
fn leader_aborted_error() -> IoError {
    IoError::Os(io::Error::new(
        io::ErrorKind::Interrupted,
        "in-flight page read leader aborted before completion",
    ))
}

enum WaiterState {
    Pending,
    Done(Result<Arc<AlignedPage>, IoError>),
}

/// Shared completion slot allocated lazily ONLY when a second concurrent caller coalesces onto
/// an already in-flight `(PageId, write_epoch)` read.
pub(crate) struct WaiterSlot {
    state: Mutex<WaiterState>,
    cvar: Condvar,
}

impl WaiterSlot {
    #[inline]
    fn new() -> Self {
        Self {
            state: Mutex::new(WaiterState::Pending),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn complete(&self, outcome: Result<Arc<AlignedPage>, IoError>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = WaiterState::Done(outcome);
        self.cvar.notify_all();
    }

    pub(crate) fn wait(&self) -> Result<Arc<AlignedPage>, IoError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match &*guard {
                WaiterState::Pending => {
                    guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                WaiterState::Done(res) => return clone_read_outcome(res),
            }
        }
    }
}

struct InFlightEntry {
    /// True if the leader resolves pages progressively (`read_pages_streaming`) or owns a small
    /// batch (`<= 8` pages). False for large non-progressive `read_pages` batches so latency-
    /// sensitive small priority reads never suffer Head-of-Line blocking behind a giant
    /// wait-for-all batch.
    fast_wakeup: bool,
    waiter_state: Option<Arc<WaiterSlot>>,
}

#[repr(align(64))]
struct InFlightShard {
    map: Mutex<HashMap<(PageId, u64), InFlightEntry, FastBuildHasher>>,
}

impl InFlightShard {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::with_hasher(FastBuildHasher)),
        }
    }
}

/// Sharded, 100% safe singleflight table coalescing duplicate concurrent cold page reads onto a
/// single physical I/O while maintaining linearizability across writes/truncates via `write_epoch`.
///
/// Zero heap allocations (`Arc<WaiterSlot>`) occur on uncontended reads; waiters are guaranteed to
/// wake up with an `IoError` even if a leader panics or returns early (`Drop` guard cleanup).
pub(crate) struct InFlightPageTable {
    shards: Box<[InFlightShard]>,
    write_epoch: AtomicU64,
    active_mutations: AtomicUsize,
}

impl Default for InFlightPageTable {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard bracketing every mutating file operation (`write_pages`, `ensure_len`,
/// `truncate_len`): advances `write_epoch` on BOTH entry and exit and sets `active_mutations > 0`
/// for the full duration so concurrent reads bypass singleflight while a mutation is in progress,
/// guaranteeing full linearizability across overlapping reads and multi-chunk writes.
pub(crate) struct MutationGuard<'a> {
    table: &'a InFlightPageTable,
}

impl Drop for MutationGuard<'_> {
    fn drop(&mut self) {
        self.table.write_epoch.fetch_add(1, Ordering::Release);
        self.table.active_mutations.fetch_sub(1, Ordering::Release);
    }
}

impl InFlightPageTable {
    pub(crate) fn new() -> Self {
        let shards = (0..INFLIGHT_SHARDS)
            .map(|_| InFlightShard::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            write_epoch: AtomicU64::new(0),
            active_mutations: AtomicUsize::new(0),
        }
    }

    /// Begin a mutating file operation: marks a mutation active and advances `write_epoch`
    /// immediately so no new reader joins any pre-mutation flight, and advances `write_epoch`
    /// again on drop before clearing the active flag.
    #[inline]
    pub(crate) fn begin_mutation(&self) -> MutationGuard<'_> {
        self.active_mutations.fetch_add(1, Ordering::AcqRel);
        self.write_epoch.fetch_add(1, Ordering::Release);
        MutationGuard { table: self }
    }

    #[inline]
    fn mutation_in_progress(&self) -> bool {
        self.active_mutations.load(Ordering::Acquire) > 0
    }

    #[inline]
    fn current_epoch(&self) -> u64 {
        self.write_epoch.load(Ordering::Acquire)
    }

    #[inline]
    fn shard_for(&self, pid: PageId) -> &InFlightShard {
        let h = pid.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = ((h ^ (h >> 32)) as usize) & (INFLIGHT_SHARDS - 1);
        &self.shards[idx]
    }

    #[inline]
    fn remove_entry(&self, pid: PageId, epoch: u64) -> Option<Arc<WaiterSlot>> {
        let mut map = self
            .shard_for(pid)
            .map
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(&(pid, epoch)).and_then(|e| e.waiter_state)
    }

    /// Zero-allocation single-page acquire path for 1-page `O_DIRECT` reads.
    #[inline]
    pub(crate) fn acquire_single(&self, pid: PageId) -> SingleFlightAcquire<'_> {
        if self.mutation_in_progress() {
            return SingleFlightAcquire::Bypass;
        }
        let epoch = self.current_epoch();
        if self.mutation_in_progress() {
            return SingleFlightAcquire::Bypass;
        }
        let mut map = self
            .shard_for(pid)
            .map
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get_mut(&(pid, epoch)) {
            if !entry.fast_wakeup {
                // Avoid Head-of-Line blocking a single-page priority read behind a large
                // non-progressive wait-all batch; issue an independent direct read instead.
                return SingleFlightAcquire::Bypass;
            }
            let slot = entry
                .waiter_state
                .get_or_insert_with(|| Arc::new(WaiterSlot::new()))
                .clone();
            return SingleFlightAcquire::Wait(slot);
        }
        map.insert(
            (pid, epoch),
            InFlightEntry {
                fast_wakeup: true,
                waiter_state: None,
            },
        );
        SingleFlightAcquire::Lead(SingleLeaderGuard {
            table: self,
            pid,
            epoch,
            resolved: false,
        })
    }

    /// Acquire a multi-page batch plan, partitioning `ids` into:
    /// - `leaders`: unique pages this caller MUST fetch from storage BEFORE awaiting `waiters`,
    /// - `intra_dups`: duplicate indices within `ids` aliasing one of this caller's `leaders`,
    /// - `waiters`: pages already in-flight under another caller's leader,
    /// - `immediate_errs`: invalid page IDs (e.g. `OffsetOverflow`) resolved immediately.
    ///
    /// Never holds more than one shard lock at a time and never blocks while holding a shard lock.
    pub(crate) fn acquire_batch(&self, ids: &[PageId], fast_wakeup: bool) -> BatchFlightPlan<'_> {
        if self.mutation_in_progress() {
            return self.acquire_batch_bypass(ids);
        }
        let epoch = self.current_epoch();
        if self.mutation_in_progress() {
            return self.acquire_batch_bypass(ids);
        }
        let caller_is_small = ids.len() <= 8;
        let strictly_sorted_unique = ids.windows(2).all(|w| w[0] < w[1]);

        let mut leader_guard = BatchLeaderGuard {
            table: self,
            epoch,
            entries: Vec::with_capacity(ids.len()),
            unresolved: 0,
        };
        let mut leaders: Vec<(PageId, usize)> = Vec::with_capacity(ids.len());
        let mut intra_leader_dups: Vec<(usize, usize)> = Vec::new();
        let mut waiters: Vec<(usize, Arc<WaiterSlot>)> = Vec::new();
        let mut immediate_errs: Vec<(usize, IoError)> = Vec::new();

        #[derive(Clone, Copy)]
        enum SeenTarget {
            Leader(usize),
            Waiter(usize),
            ImmediateErr(usize),
        }
        let mut seen: Option<HashMap<PageId, SeenTarget, FastBuildHasher>> =
            if strictly_sorted_unique {
                None
            } else {
                Some(HashMap::with_capacity_and_hasher(
                    ids.len(),
                    FastBuildHasher,
                ))
            };

        for (orig_idx, &pid) in ids.iter().enumerate() {
            if let Some(ref seen_map) = seen
                && let Some(&target) = seen_map.get(&pid)
            {
                match target {
                    SeenTarget::Leader(leader_idx) => {
                        intra_leader_dups.push((leader_idx, orig_idx));
                    }
                    SeenTarget::Waiter(waiter_idx) => {
                        let slot = Arc::clone(&waiters[waiter_idx].1);
                        waiters.push((orig_idx, slot));
                    }
                    SeenTarget::ImmediateErr(err_idx) => {
                        let err = immediate_errs[err_idx].1.clone_kind();
                        immediate_errs.push((orig_idx, err));
                    }
                }
                continue;
            }

            if let Err(err) = page_offset(pid) {
                let err_idx = immediate_errs.len();
                immediate_errs.push((orig_idx, err));
                if let Some(ref mut seen_map) = seen {
                    seen_map.insert(pid, SeenTarget::ImmediateErr(err_idx));
                }
                continue;
            }
            let mut map = self
                .shard_for(pid)
                .map
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get_mut(&(pid, epoch)) {
                if caller_is_small && !entry.fast_wakeup {
                    // Bypass non-progressive large leader without touching its map entry;
                    // track registration ownership (`owns_reg = false`) separately from
                    // delivery (`delivered = false`) so fatal errors still deliver outcomes
                    // without disturbing the other caller's map entry.
                    let leader_idx = leaders.len();
                    leader_guard.entries.push(LeaderSlotState {
                        pid,
                        owns_reg: false,
                        reg_cleared: true,
                        delivered: false,
                    });
                    leaders.push((pid, orig_idx));
                    if let Some(ref mut seen_map) = seen {
                        seen_map.insert(pid, SeenTarget::Leader(leader_idx));
                    }
                } else {
                    let slot = entry
                        .waiter_state
                        .get_or_insert_with(|| Arc::new(WaiterSlot::new()))
                        .clone();
                    let waiter_idx = waiters.len();
                    waiters.push((orig_idx, slot));
                    if let Some(ref mut seen_map) = seen {
                        seen_map.insert(pid, SeenTarget::Waiter(waiter_idx));
                    }
                }
            } else {
                let leader_idx = leaders.len();
                leader_guard.entries.push(LeaderSlotState {
                    pid,
                    owns_reg: true,
                    reg_cleared: false,
                    delivered: false,
                });
                leader_guard.unresolved += 1;
                map.insert(
                    (pid, epoch),
                    InFlightEntry {
                        fast_wakeup,
                        waiter_state: None,
                    },
                );
                leaders.push((pid, orig_idx));
                if let Some(ref mut seen_map) = seen {
                    seen_map.insert(pid, SeenTarget::Leader(leader_idx));
                }
            }
        }

        BatchFlightPlan {
            leader_guard,
            leaders,
            intra_dups: intra_leader_dups,
            waiters,
            immediate_errs,
        }
    }

    /// Re-entrant safe bypass plan used ONLY when a caller invokes a nested read from inside a
    /// streaming `on_page` callback on the same thread (preventing any self-wait on unresolved
    /// outer leaders). Still deduplicates intra-batch duplicates cleanly.
    pub(crate) fn acquire_batch_bypass(&self, ids: &[PageId]) -> BatchFlightPlan<'_> {
        let mut leader_guard = BatchLeaderGuard {
            table: self,
            epoch: 0,
            entries: Vec::with_capacity(ids.len()),
            unresolved: 0,
        };
        let mut leaders: Vec<(PageId, usize)> = Vec::with_capacity(ids.len());
        let mut intra_dups: Vec<(usize, usize)> = Vec::new();
        let mut immediate_errs: Vec<(usize, IoError)> = Vec::new();
        let mut seen: HashMap<PageId, usize, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(ids.len(), FastBuildHasher);

        for (orig_idx, &pid) in ids.iter().enumerate() {
            if let Err(err) = page_offset(pid) {
                immediate_errs.push((orig_idx, err));
                continue;
            }
            if let Some(&leader_idx) = seen.get(&pid) {
                intra_dups.push((leader_idx, orig_idx));
            } else {
                let leader_idx = leaders.len();
                leader_guard.entries.push(LeaderSlotState {
                    pid,
                    owns_reg: false,
                    reg_cleared: true,
                    delivered: false,
                });
                leaders.push((pid, orig_idx));
                seen.insert(pid, leader_idx);
            }
        }

        BatchFlightPlan {
            leader_guard,
            leaders,
            intra_dups,
            waiters: Vec::new(),
            immediate_errs,
        }
    }
}

pub(crate) enum SingleFlightAcquire<'a> {
    Lead(SingleLeaderGuard<'a>),
    Wait(Arc<WaiterSlot>),
    /// Existing leader is a large non-progressive batch; bypass coalescing to prevent HoL blocking.
    Bypass,
}

pub(crate) struct SingleLeaderGuard<'a> {
    table: &'a InFlightPageTable,
    pid: PageId,
    epoch: u64,
    resolved: bool,
}

impl SingleLeaderGuard<'_> {
    #[inline]
    pub(crate) fn resolve(&mut self, outcome: &Result<Arc<AlignedPage>, IoError>) {
        if self.resolved {
            return;
        }
        self.resolved = true;
        if let Some(slot) = self.table.remove_entry(self.pid, self.epoch) {
            slot.complete(clone_read_outcome(outcome));
        }
    }
}

impl Drop for SingleLeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.resolved
            && let Some(slot) = self.table.remove_entry(self.pid, self.epoch)
        {
            slot.complete(Err(leader_aborted_error()));
        }
    }
}

#[derive(Clone, Copy)]
struct LeaderSlotState {
    pid: PageId,
    owns_reg: bool,
    reg_cleared: bool,
    delivered: bool,
}

pub(crate) struct BatchLeaderGuard<'a> {
    table: &'a InFlightPageTable,
    epoch: u64,
    entries: Vec<LeaderSlotState>,
    unresolved: usize,
}

impl BatchLeaderGuard<'_> {
    #[inline]
    pub(crate) fn is_delivered(&self, leader_idx: usize) -> bool {
        self.entries
            .get(leader_idx)
            .is_none_or(|state| state.delivered)
    }

    #[inline]
    pub(crate) fn resolve(
        &mut self,
        leader_idx: usize,
        outcome: &Result<Arc<AlignedPage>, IoError>,
    ) {
        if let Some(state) = self.entries.get_mut(leader_idx) {
            state.delivered = true;
            if state.owns_reg && !state.reg_cleared {
                state.reg_cleared = true;
                self.unresolved -= 1;
                let pid = state.pid;
                if let Some(slot) = self.table.remove_entry(pid, self.epoch) {
                    slot.complete(clone_read_outcome(outcome));
                }
            }
        }
    }
}

impl Drop for BatchLeaderGuard<'_> {
    fn drop(&mut self) {
        if self.unresolved == 0 {
            return;
        }
        for state in &self.entries {
            if state.owns_reg
                && !state.reg_cleared
                && let Some(slot) = self.table.remove_entry(state.pid, self.epoch)
            {
                slot.complete(Err(leader_aborted_error()));
            }
        }
    }
}

pub(crate) struct BatchFlightPlan<'a> {
    pub(crate) leader_guard: BatchLeaderGuard<'a>,
    pub(crate) leaders: Vec<(PageId, usize)>,
    pub(crate) intra_dups: Vec<(usize, usize)>,
    pub(crate) waiters: Vec<(usize, Arc<WaiterSlot>)>,
    pub(crate) immediate_errs: Vec<(usize, IoError)>,
}

#[cfg(test)]
mod inflight_tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn singleflight_coalesces_concurrent_readers_and_shares_exact_arc() {
        let table = Arc::new(InFlightPageTable::new());
        let physical_reads = Arc::new(AtomicUsize::new(0));
        let leader_entered = Arc::new(Barrier::new(2));
        let waiters_joined = Arc::new(Barrier::new(9));

        let t_lead = Arc::clone(&table);
        let pr_lead = Arc::clone(&physical_reads);
        let b_entered = Arc::clone(&leader_entered);
        let b_joined = Arc::clone(&waiters_joined);

        let leader = std::thread::spawn(move || {
            let mut guard = match t_lead.acquire_single(42) {
                SingleFlightAcquire::Lead(g) => g,
                SingleFlightAcquire::Wait(_) | SingleFlightAcquire::Bypass => {
                    panic!("first caller must lead")
                }
            };
            b_entered.wait();
            b_joined.wait();
            pr_lead.fetch_add(1, Ordering::SeqCst);
            let mut p = AlignedPage::zeroed();
            p.0[0..8].copy_from_slice(&42u64.to_le_bytes());
            let arc = Arc::new(p);
            let out = Ok(Arc::clone(&arc));
            guard.resolve(&out);
            arc
        });

        leader_entered.wait();
        let mut handles = Vec::new();
        for _ in 0..8 {
            let t = Arc::clone(&table);
            let b = Arc::clone(&waiters_joined);
            handles.push(std::thread::spawn(move || {
                let slot = match t.acquire_single(42) {
                    SingleFlightAcquire::Wait(s) => s,
                    SingleFlightAcquire::Lead(_) | SingleFlightAcquire::Bypass => {
                        panic!("concurrent caller must coalesce")
                    }
                };
                b.wait();
                slot.wait().unwrap()
            }));
        }

        let leader_arc = leader.join().unwrap();
        assert_eq!(physical_reads.load(Ordering::SeqCst), 1);
        for h in handles {
            let waiter_arc = h.join().unwrap();
            assert!(Arc::ptr_eq(&leader_arc, &waiter_arc));
        }
    }

    #[test]
    fn singleflight_leader_error_and_panic_always_wake_waiters_and_cleanup() {
        // 1. Leader returns IoError -> all waiters receive exact cloned error kind.
        {
            let table = Arc::new(InFlightPageTable::new());
            let entered = Arc::new(Barrier::new(2));
            let joined = Arc::new(Barrier::new(5));

            let t = Arc::clone(&table);
            let b1 = Arc::clone(&entered);
            let b2 = Arc::clone(&joined);
            let lead = std::thread::spawn(move || {
                let mut g = match t.acquire_single(7) {
                    SingleFlightAcquire::Lead(g) => g,
                    SingleFlightAcquire::Wait(_) | SingleFlightAcquire::Bypass => {
                        panic!("must lead")
                    }
                };
                b1.wait();
                b2.wait();
                g.resolve(&Err(IoError::UnexpectedEof {
                    page_id: 7,
                    got: 128,
                }));
            });

            entered.wait();
            let mut ws = Vec::new();
            for _ in 0..4 {
                let t = Arc::clone(&table);
                let b2 = Arc::clone(&joined);
                ws.push(std::thread::spawn(move || {
                    let s = match t.acquire_single(7) {
                        SingleFlightAcquire::Wait(s) => s,
                        SingleFlightAcquire::Lead(_) | SingleFlightAcquire::Bypass => {
                            panic!("must wait")
                        }
                    };
                    b2.wait();
                    s.wait()
                }));
            }
            lead.join().unwrap();
            for w in ws {
                assert!(matches!(
                    w.join().unwrap(),
                    Err(IoError::UnexpectedEof {
                        page_id: 7,
                        got: 128
                    })
                ));
            }
        }

        // 2. Leader panics mid-flight -> Drop guard wakes all waiters with IoError & cleans shard.
        {
            let table = Arc::new(InFlightPageTable::new());
            let entered = Arc::new(Barrier::new(2));
            let joined = Arc::new(Barrier::new(5));

            let t = Arc::clone(&table);
            let b1 = Arc::clone(&entered);
            let b2 = Arc::clone(&joined);
            let lead = std::thread::spawn(move || {
                let _plan = t.acquire_batch(&[99, 100], true);
                b1.wait();
                b2.wait();
                panic!("simulated leader panic before resolving batch");
            });

            entered.wait();
            let mut ws = Vec::new();
            for pid in [99u64, 100, 99, 100] {
                let t = Arc::clone(&table);
                let b2 = Arc::clone(&joined);
                ws.push(std::thread::spawn(move || {
                    let plan = t.acquire_batch(&[pid], true);
                    assert!(plan.leaders.is_empty());
                    assert_eq!(plan.waiters.len(), 1);
                    b2.wait();
                    plan.waiters[0].1.wait()
                }));
            }
            assert!(lead.join().is_err(), "leader intentionally panicked");
            for w in ws {
                let res = w.join().unwrap();
                assert!(
                    matches!(res, Err(IoError::Os(ref e)) if e.kind() == io::ErrorKind::Interrupted),
                    "waiter must be woken with Interrupted error on leader panic, got {res:?}"
                );
            }

            // Subsequent reader on the same PageIds must acquire leadership cleanly (no leaked entries).
            let post = table.acquire_batch(&[99, 100], true);
            assert_eq!(post.leaders.len(), 2);
            assert!(post.waiters.is_empty());
        }
    }

    #[test]
    fn singleflight_write_epoch_prevents_stale_coalescing_and_cross_batches_never_deadlock() {
        let table = Arc::new(InFlightPageTable::new());
        // Pre-write leader on page 5.
        let mut pre_lead = match table.acquire_single(5) {
            SingleFlightAcquire::Lead(g) => g,
            SingleFlightAcquire::Wait(_) | SingleFlightAcquire::Bypass => panic!("must lead"),
        };
        // While a mutation is actively underway, concurrent reads MUST bypass singleflight!
        {
            let _mut_guard = table.begin_mutation();
            assert!(matches!(
                table.acquire_single(5),
                SingleFlightAcquire::Bypass
            ));
            let mid_batch = table.acquire_batch(&[5, 6], true);
            assert_eq!(mid_batch.leaders.len(), 2);
            assert!(mid_batch.waiters.is_empty());
        }
        // Post-write reader MUST NOT coalesce onto pre-write leader!
        let mut post_lead = match table.acquire_single(5) {
            SingleFlightAcquire::Lead(g) => g,
            SingleFlightAcquire::Wait(_) | SingleFlightAcquire::Bypass => {
                panic!("post-write reader must not see pre-write flight")
            }
        };
        let p_old = Arc::new(AlignedPage::zeroed());
        let mut p_new_raw = AlignedPage::zeroed();
        p_new_raw.0[0] = 0xAA;
        let p_new = Arc::new(p_new_raw);
        pre_lead.resolve(&Ok(p_old));
        post_lead.resolve(&Ok(p_new));

        // Overlapping opposite-order batches [10, 11] vs [11, 10] across 16 threads: zero deadlocks!
        let b = Arc::new(Barrier::new(16));
        let mut handles = Vec::new();
        for tid in 0..16u64 {
            let t = Arc::clone(&table);
            let barrier = Arc::clone(&b);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for iter in 0..100u64 {
                    let base = (iter % 4) * 2 + 10;
                    let ids = if tid % 2 == 0 {
                        [base, base + 1, base]
                    } else {
                        [base + 1, base, base + 1]
                    };
                    let mut plan = t.acquire_batch(&ids, true);
                    // Phase 2: resolve ALL own leaders BEFORE awaiting any waiters!
                    for (lidx, &(pid, _)) in plan.leaders.iter().enumerate() {
                        let mut p = AlignedPage::zeroed();
                        p.0[0..8].copy_from_slice(&pid.to_le_bytes());
                        plan.leader_guard.resolve(lidx, &Ok(Arc::new(p)));
                    }
                    // Phase 3: await waiters.
                    for (orig_idx, slot) in plan.waiters {
                        let page = slot.wait().unwrap();
                        assert_eq!(&page.0[0..8], &ids[orig_idx].to_le_bytes());
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn singleflight_bypass_tracks_delivery_independently_and_dedups_intra_batch() {
        let table = InFlightPageTable::new();
        // Large non-progressive batch owns page 42 with fast_wakeup = false.
        let large_ids: Vec<PageId> = (40..60).collect();
        let mut large_plan = table.acquire_batch(&large_ids, false);
        assert_eq!(large_plan.leaders.len(), 20);

        // Small batch requests [42, 42, 99, 99]:
        // - 42 must bypass (without removing large_plan's registration!), deduped to 1 leader + 1 dup.
        // - 99 must register as owned leader, deduped to 1 leader + 1 dup.
        let mut small_plan = table.acquire_batch(&[42, 42, 99, 99], true);
        assert_eq!(small_plan.leaders, vec![(42, 0), (99, 2)]);
        assert_eq!(small_plan.intra_dups, vec![(0, 1), (1, 3)]);
        assert!(small_plan.waiters.is_empty());

        // CRITICAL: bypassed leader 0 MUST report `is_delivered(0) == false` so fatal-error paths
        // deliver its outcome instead of skipping it!
        assert!(!small_plan.leader_guard.is_delivered(0));
        assert!(!small_plan.leader_guard.is_delivered(1));

        // Resolving bypassed leader 0 marks it delivered WITHOUT removing large_plan's map entry!
        small_plan
            .leader_guard
            .resolve(0, &Err(IoError::Injected("fatal".into())));
        assert!(small_plan.leader_guard.is_delivered(0));

        // Another large batch requesting page 42 MUST still coalesce onto large_plan!
        let peer_large: Vec<PageId> = (42..58).collect();
        let peer_plan = table.acquire_batch(&peer_large, false);
        assert!(peer_plan.leaders.is_empty());
        assert_eq!(peer_plan.waiters.len(), 16);

        // Dropping small_plan cleanly cleans up page 99 without disturbing large_plan's page 42.
        drop(small_plan);

        // Resolving large_plan wakes peer_plan cleanly.
        let p = Arc::new(AlignedPage::zeroed());
        for i in 0..large_plan.leaders.len() {
            large_plan.leader_guard.resolve(i, &Ok(Arc::clone(&p)));
        }
        for (_, slot) in peer_plan.waiters {
            assert!(Arc::ptr_eq(&slot.wait().unwrap(), &p));
        }
    }
}
