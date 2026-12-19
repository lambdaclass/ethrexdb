use std::cell::{Cell, RefCell};
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};
use std::thread::{self, ThreadId};
use std::time::Instant;

use arc_swap::ArcSwapOption;
use io_uring::{IoUring, opcode, squeue, types};
use rustix::fs::{AtFlags, OFlags, StatxFlags, statx};

use crate::cache::PageFramePool;
use crate::io::posix::{ensure_file_len_preallocated, lock_exclusive, lock_shared, sync_parent_dir};
use crate::io::{
    InFlightPageTable, IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch,
    SingleFlightAcquire, WritePage, next_instance_id, page_offset,
};
use crate::page::{AlignedPage, PAGE_SIZE, PageId};

/// Minimum queue/pool depth so 256-slot lookups with distinct owners fit in 1 enter.
pub const DEFAULT_URING_QUEUE_DEPTH: usize = 512;

/// Recommended `io_uring` queue depth for `ethrex` (~60 worker threads): saves ~120–248 MiB Peak
/// RSS in per-thread fixed-buffer pools with zero throughput loss on `stabileo-ci1`.
pub const RECOMMENDED_ETHREX_QUEUE_DEPTH: usize = 64;

/// Recommended high-concurrency `io_uring` queue depth (`QD = 256`, `1 MiB` registered `ReadFixed`
/// slab per active I/O thread) so 256-page coalesced `multi_get_mixed_direct` / `v4_wave` batches
/// complete in ONE single `io_uring_enter` round trip!
pub const RECOMMENDED_ETHREX_BATCH_QUEUE_DEPTH: usize = 256;

/// Recommended fallback `io_uring` worker count for `ethrex`.
pub const RECOMMENDED_ETHREX_WORKERS: usize = 4;

/// Maximum number of threads that get dedicated zero-contention `SINGLE_ISSUER` rings per store.
const MAX_FAST_THREAD_SLOTS: usize = 64;

/// Maximum contiguous ascending pages merged into a single `ReadFixed` SQE (128 KiB).
const MAX_READ_COALESCE_PAGES: usize = 32;

/// Default maximum contiguous ascending pages merged into a single `WriteFixed` SQE (256 KiB).
const DEFAULT_WRITE_COALESCE_PAGES: usize = 64;

/// Minimum ordinary-page write batch size to enable advisory buffered writeback overlap.
const BUFFERED_WRITEBACK_MIN_PAGES: usize = 1024;

/// Default accumulated buffered write payload (16 MiB) before issuing an advisory
/// `sync_file_range(SYNC_FILE_RANGE_WRITE)` kick to overlap NVMe writeback with page copies.
const DEFAULT_BUFFERED_WRITEBACK_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum byte gap between ascending completed runs before splitting the writeback span.
const BUFFERED_WRITEBACK_MAX_GAP_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum contiguous span covered by one advisory `sync_file_range` kick (64 MiB).
const BUFFERED_WRITEBACK_MAX_SPAN_BYTES: u64 = 64 * 1024 * 1024;

#[inline]
fn write_coalesce_pages() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("ETHREXDB_WRITE_COALESCE_PAGES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 256))
            .unwrap_or(DEFAULT_WRITE_COALESCE_PAGES)
    })
}

#[inline]
fn buffered_writeback_threshold_bytes() -> u64 {
    static CACHED: OnceLock<u64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("ETHREXDB_BUFFERED_WRITEBACK_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .unwrap_or(DEFAULT_BUFFERED_WRITEBACK_BYTES)
    })
}

/// Accumulates completed ascending byte spans in buffered `write_pages()` batches and issues
/// advisory `sync_file_range(SYNC_FILE_RANGE_WRITE)` writeback kicks to overlap NVMe flushing
/// with subsequent page copies. Never replaces the mandatory `sync_data()` durability barriers.
struct BufferedWriteback {
    start_offset: u64,
    end_offset: u64,
    dirty_bytes: u64,
    threshold_bytes: u64,
    enabled: bool,
}

impl BufferedWriteback {
    #[inline]
    fn new(enabled: bool, threshold_bytes: u64) -> Self {
        Self {
            start_offset: 0,
            end_offset: 0,
            dirty_bytes: 0,
            threshold_bytes,
            enabled: enabled && threshold_bytes > 0,
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    fn kick(&mut self, raw_fd: i32, telemetry: &IoTelemetry) -> Result<(), IoError> {
        if !self.enabled || self.dirty_bytes == 0 || self.end_offset <= self.start_offset {
            self.dirty_bytes = 0;
            return Ok(());
        }
        let len = self.end_offset - self.start_offset;
        let dirty = self.dirty_bytes;
        let start_off = self.start_offset;
        self.start_offset = 0;
        self.end_offset = 0;
        self.dirty_bytes = 0;

        let t0 = Instant::now();
        // SAFETY: `raw_fd` is an open file descriptor owned by `self.file` for the duration of
        // `write_pages`; `SYNC_FILE_RANGE_WRITE` is a non-blocking/advisory writeback initiation
        // over already-completed buffered page ranges and never weakens Barrier 1 / Barrier 2.
        let rc = unsafe {
            libc::sync_file_range(
                raw_fd,
                start_off as libc::off64_t,
                len as libc::off64_t,
                libc::SYNC_FILE_RANGE_WRITE,
            )
        };
        if rc == 0 {
            telemetry.writeback_kicks.fetch_add(1, Ordering::Relaxed);
            telemetry
                .writeback_bytes
                .fetch_add(dirty, Ordering::Relaxed);
            telemetry
                .writeback_total_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(());
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(
                libc::ENOSYS
                | libc::EOPNOTSUPP
                | libc::EINVAL
                | libc::ESPIPE
                | libc::EPERM
                | libc::EACCES,
            ) => {
                // Filesystem, kernel, or seccomp policy does not permit advisory sync_file_range:
                // disable advisory kicks cleanly and rely solely on mandatory Barrier 1 / Barrier 2 `sync_data()`.
                self.enabled = false;
                Ok(())
            }
            Some(libc::ENOSPC) => Err(IoError::NoSpace),
            _ => Err(IoError::Os(err)),
        }
    }

    #[inline]
    fn record_completed_run(
        &mut self,
        raw_fd: i32,
        offset: u64,
        bytes: u64,
        telemetry: &IoTelemetry,
    ) -> Result<(), IoError> {
        if !self.enabled || bytes == 0 {
            return Ok(());
        }
        let run_end = offset.saturating_add(bytes);
        if self.dirty_bytes == 0 {
            self.start_offset = offset;
            self.end_offset = run_end;
            self.dirty_bytes = bytes;
        } else {
            let backwards = offset < self.end_offset;
            let gap = offset.saturating_sub(self.end_offset);
            let new_span = run_end.saturating_sub(self.start_offset);
            if backwards
                || gap > BUFFERED_WRITEBACK_MAX_GAP_BYTES
                || new_span > BUFFERED_WRITEBACK_MAX_SPAN_BYTES
            {
                if self.dirty_bytes >= self.threshold_bytes / 4 {
                    self.kick(raw_fd, telemetry)?;
                }
                self.start_offset = offset;
                self.end_offset = run_end;
                self.dirty_bytes = bytes;
            } else {
                self.end_offset = self.end_offset.max(run_end);
                self.dirty_bytes = self.dirty_bytes.saturating_add(bytes);
            }
        }
        if self.dirty_bytes >= self.threshold_bytes {
            self.kick(raw_fd, telemetry)?;
        }
        Ok(())
    }

    #[inline]
    fn finish(&mut self, raw_fd: i32, telemetry: &IoTelemetry) -> Result<(), IoError> {
        if self.enabled && self.dirty_bytes >= self.threshold_bytes / 4 {
            self.kick(raw_fd, telemetry)?;
        }
        Ok(())
    }
}

/// Maximum bounded attempts when cancelling/reaping kernel-accepted SQEs after a fatal enter error.
const MAX_DRAIN_ATTEMPTS: usize = 16;

// ============================================================================
// Dense per-thread slot allocator (recycled cleanly on thread exit)
// ============================================================================

struct SlotAllocator {
    next: usize,
    free: Vec<usize>,
}

static THREAD_SLOT_ALLOC: OnceLock<Mutex<SlotAllocator>> = OnceLock::new();

fn slot_alloc() -> &'static Mutex<SlotAllocator> {
    THREAD_SLOT_ALLOC.get_or_init(|| {
        Mutex::new(SlotAllocator {
            next: 0,
            free: Vec::new(),
        })
    })
}

struct ThreadSlot(Option<usize>);

impl ThreadSlot {
    fn acquire() -> Self {
        let mut alloc = slot_alloc().lock().unwrap();
        if let Some(id) = alloc.free.pop() {
            Self(Some(id))
        } else if alloc.next < MAX_FAST_THREAD_SLOTS {
            let id = alloc.next;
            alloc.next += 1;
            Self(Some(id))
        } else {
            Self(None)
        }
    }
}

impl Drop for ThreadSlot {
    fn drop(&mut self) {
        if let Some(id) = self.0
            && let Ok(mut alloc) = slot_alloc().lock()
        {
            alloc.free.push(id);
        }
    }
}

thread_local! {
    static CURRENT_THREAD_SLOT: RefCell<ThreadSlot> = RefCell::new(ThreadSlot::acquire());
    static STREAMING_CALLBACK_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn current_thread_slot() -> Option<usize> {
    CURRENT_THREAD_SLOT.with(|cell| cell.borrow().0)
}

#[inline]
fn in_streaming_callback() -> bool {
    STREAMING_CALLBACK_DEPTH.with(|depth| depth.get() > 0)
}

struct CallbackDepthGuard;

impl CallbackDepthGuard {
    #[inline]
    fn enter() -> Self {
        STREAMING_CALLBACK_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for CallbackDepthGuard {
    fn drop(&mut self) {
        STREAMING_CALLBACK_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

// ============================================================================
// Per-thread UringWorker with registered fixed file + registered fixed buffer
// ============================================================================

/// Active kernel `io_uring` optimization features negotiated on the current store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UringCapabilities {
    pub direct_io: bool,
    pub queue_depth: usize,
    pub use_fixed_fd: bool,
    pub use_fixed_buf: bool,
    pub use_coop_taskrun: bool,
    pub use_hugepage_advise: bool,
}

/// Strictly 4,096-byte-aligned page slot reserved exclusively for heap-allocated `O_DIRECT` DMA
/// slabs (`Box::new_zeroed_slice`, never placed on the stack).
#[repr(C, align(4096))]
struct DmaPage([u8; PAGE_SIZE]);

/// Copy one 4 KiB page directly from the registered `io_uring` fixed read slab into a freshly
/// allocated `Arc<AlignedPage>` WITHOUT an extra 4 KiB zero-fill memset beforehand.
#[inline]
#[allow(unsafe_code)]
fn clone_page_from_slab(src: &DmaPage) -> Arc<AlignedPage> {
    let mut uninit = Arc::<AlignedPage>::new_uninit();
    // SAFETY: `uninit` is uniquely owned (`Arc::get_mut` succeeds), properly aligned for
    // `AlignedPage`, and disjoint from `src` (in the worker's 4,096-byte-aligned fixed DMA slab).
    // `AlignedPage` is plain `[u8; 4096]` POD; `copy_nonoverlapping` fully initializes all 4,096
    // bytes prior to `assume_init()`.
    let dst = Arc::get_mut(&mut uninit).expect("fresh Arc is unique");
    unsafe {
        std::ptr::copy_nonoverlapping(src.0.as_ptr(), dst.as_mut_ptr().cast::<u8>(), PAGE_SIZE);
        uninit.assume_init()
    }
}

struct UringWorker {
    /// Declared FIRST so `ring` drops and unregisters kernel DMA refs BEFORE `pool` frees!
    ring: IoUring,
    /// Fixed heap-allocated pool of 4,096-byte aligned `DmaPage` buffers whose addresses remain
    /// stable for the lifetime of the worker. Wrapped in `Option` so if the kernel fails to
    /// quiesce accepted in-flight ops on fatal error, we can leak the pool rather than freeing
    /// memory still referenced by kernel DMA.
    pool: Option<Box<[DmaPage]>>,
    capacity: usize,
    /// Thread that owns this `SINGLE_ISSUER` ring (`None` for shared overflow workers).
    owner: Option<ThreadId>,
    /// True if `register_files(&[raw_fd])` succeeded (SQEs use `types::Fixed(0)`).
    use_fixed_fd: bool,
    /// True if `register_buffers(&[pool_iov])` succeeded (SQEs use `ReadFixed`/`WriteFixed`).
    use_fixed_buf: bool,
    /// True if `IORING_SETUP_COOP_TASKRUN` was accepted by the kernel (Linux >= 5.19).
    use_coop_taskrun: bool,
    /// True if `madvise(MADV_HUGEPAGE)` succeeded on the pre-registered `ReadFixed` page slab.
    use_hugepage_advise: bool,
    /// Reusable per-call scratch vectors avoiding heap alloc/free churn on every `read_pages` /
    /// `write_pages` batch.
    runs: Vec<IoRun>,
    resubs: Vec<usize>,
    split_runs: Vec<IoRun>,
    /// Set if the worker hit an unrecoverable submission error and must be replaced before reuse.
    retired: bool,
    /// Number of kernel-accepted ops that could not be reaped before retirement.
    unreaped_inflight: usize,
}

impl UringWorker {
    #[allow(unsafe_code)]
    fn new(
        queue_depth: usize,
        raw_fd: std::os::fd::RawFd,
        owner: Option<ThreadId>,
    ) -> Result<Self, IoError> {
        let depth = queue_depth.max(64).next_power_of_two().min(4096) as u32;
        let single_issuer = owner.is_some();

        // Try modern unprivileged low-overhead flags first (Linux 6.1+ -> 6.0+ -> 5.19+ -> legacy),
        // keeping `IORING_SETUP_COOP_TASKRUN` active on Linux 5.19+ even if `SINGLE_ISSUER` is
        // unavailable.
        let (ring, use_coop_taskrun) = if single_issuer {
            IoUring::builder()
                .setup_single_issuer()
                .setup_coop_taskrun()
                .setup_defer_taskrun()
                .setup_cqsize(depth * 2)
                .build(depth)
                .map(|r| (r, true))
                .or_else(|_| {
                    IoUring::builder()
                        .setup_single_issuer()
                        .setup_coop_taskrun()
                        .setup_cqsize(depth * 2)
                        .build(depth)
                        .map(|r| (r, true))
                })
                .or_else(|_| {
                    IoUring::builder()
                        .setup_coop_taskrun()
                        .setup_cqsize(depth * 2)
                        .build(depth)
                        .map(|r| (r, true))
                })
                .or_else(|_| {
                    IoUring::builder()
                        .setup_cqsize(depth * 2)
                        .build(depth)
                        .map(|r| (r, false))
                })
        } else {
            IoUring::builder()
                .setup_coop_taskrun()
                .setup_cqsize(depth * 2)
                .build(depth)
                .map(|r| (r, true))
                .or_else(|_| {
                    IoUring::builder()
                        .setup_cqsize(depth * 2)
                        .build(depth)
                        .map(|r| (r, false))
                })
        }
        .map_err(|e| IoError::DirectIoUnsupported(format!("io_uring setup failed: {e}")))?;

        // Allocate the 4,096-byte-aligned DMA slab directly on the heap (zero over-aligned stack
        // locals!). SAFETY: `DmaPage([u8; PAGE_SIZE])` is plain POD bytes; all-zeros is valid.
        let mut pool: Box<[DmaPage]> =
            unsafe { Box::<[DmaPage]>::new_zeroed_slice(depth as usize).assume_init() };
        assert_eq!(
            pool.as_ptr() as usize % PAGE_SIZE,
            0,
            "O_DIRECT DMA pool must be 4,096-byte aligned"
        );
        let pool_bytes = (depth as usize) * PAGE_SIZE;
        // Milestone 21: Best-effort `MADV_HUGEPAGE` on the contiguous 4 KiB-aligned `ReadFixed`
        // DMA slab (`>= 256 KiB`) to reduce dTLB misses during coalesced `O_DIRECT` I/O. Ignores
        // `EINVAL`/unsupported cleanly on kernels with THP disabled.
        let use_hugepage_advise = if pool_bytes >= 256 * 1024 {
            // SAFETY: `pool` is a valid, 4,096-byte-aligned heap allocation of exact byte length
            // `pool_bytes`; `MADV_HUGEPAGE` is an advisory hint that never invalidates contents
            // or pointers.
            unsafe { libc::madvise(pool.as_mut_ptr().cast(), pool_bytes, libc::MADV_HUGEPAGE) == 0 }
        } else {
            false
        };
        let use_fixed_fd = ring.submitter().register_files(&[raw_fd]).is_ok();

        // Register the entire contiguous aligned page pool as fixed buffer index 0.
        // Gracefully fall back if unprivileged RLIMIT_MEMLOCK is tight.
        let iov = libc::iovec {
            iov_base: pool.as_mut_ptr().cast(),
            iov_len: pool_bytes,
        };
        // SAFETY: `pool` is heap-allocated, stable for the worker's lifetime, and declared
        // after `ring` so `ring` is dropped (unregistering kernel pins) before `pool` frees;
        // on non-quiesced retirement `pool` is intentionally leaked via `mem::forget`.
        let use_fixed_buf = unsafe { ring.submitter().register_buffers(&[iov]) }.is_ok();

        Ok(Self {
            ring,
            pool: Some(pool),
            capacity: depth as usize,
            owner,
            use_fixed_fd,
            use_fixed_buf,
            use_coop_taskrun,
            use_hugepage_advise,
            runs: Vec::with_capacity(depth as usize),
            resubs: Vec::new(),
            split_runs: Vec::new(),
            retired: false,
            unreaped_inflight: 0,
        })
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn pool_mut(&mut self) -> &mut [DmaPage] {
        self.pool.as_mut().expect("active worker owns pool")
    }

    /// Retire this worker on a fatal `io_uring_enter` error or streaming callback unwind.
    ///
    /// Tracks BOTH already-accepted in-flight ops (`accepted_in_flight`) AND any still-queued
    /// data SQEs (`queued_data_sqes`) that `submit_and_wait` submits ahead of `AsyncCancel2`!
    /// If `accepted_in_flight == 0`, returns immediately without submitting queued data SQEs.
    /// If quiescence cannot be proven within `MAX_DRAIN_ATTEMPTS`, intentionally leaks `pool`
    /// so kernel DMA can never write into freed memory.
    #[allow(unsafe_code)]
    fn retire_and_drain(&mut self, mut accepted_in_flight: usize, mut queued_data_sqes: usize) {
        self.retired = true;
        if accepted_in_flight == 0 {
            return;
        }
        // Best-effort cancel-all + bounded reap of ALL accepted and newly-submitted data SQEs.
        {
            let cancel_sqe = opcode::AsyncCancel2::new(types::CancelBuilder::any())
                .build()
                .user_data(u64::MAX);
            // SAFETY: AsyncCancel2 holds no user buffer pointers.
            let mut sq = self.ring.submission();
            let _ = unsafe { sq.push(&cancel_sqe) };
        }
        let mut attempts = 0usize;
        while (accepted_in_flight + queued_data_sqes) > 0 && attempts < MAX_DRAIN_ATTEMPTS {
            attempts += 1;
            match self.ring.submit_and_wait(1) {
                Ok(submitted) => {
                    // Any previously queued data SQEs preceded `cancel_sqe` in the FIFO SQ, so
                    // `submitted.min(queued_data_sqes)` upper-bounds newly accepted data ops.
                    let newly_accepted_data = submitted.min(queued_data_sqes);
                    queued_data_sqes -= newly_accepted_data;
                    accepted_in_flight += newly_accepted_data;

                    let mut cq = self.ring.completion();
                    let mut reaped_any = false;
                    for cqe in &mut cq {
                        if cqe.user_data() != u64::MAX {
                            accepted_in_flight = accepted_in_flight.saturating_sub(1);
                            reaped_any = true;
                        }
                    }
                    if !reaped_any && attempts >= 4 {
                        break;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        self.unreaped_inflight = accepted_in_flight + queued_data_sqes;
        if self.unreaped_inflight > 0 {
            // Retain DMA buffers forever rather than freeing memory that the kernel might still
            // write into asynchronously.
            if let Some(pool) = self.pool.take() {
                std::mem::forget(pool);
            }
        }
    }
}

impl Drop for UringWorker {
    fn drop(&mut self) {
        if self.unreaped_inflight > 0 {
            if let Some(pool) = self.pool.take() {
                std::mem::forget(pool);
            }
            return;
        }
        // Synchronously unregister fixed buffers and fixed file so kernel `struct file`
        // refcounts (and any exclusive `flock`) are released immediately before `close(fd)`,
        // rather than waiting on asynchronous kernel `io_uring` teardown.
        if self.use_fixed_buf {
            let _ = self.ring.submitter().unregister_buffers();
        }
        if self.use_fixed_fd {
            let _ = self.ring.submitter().unregister_files();
        }
    }
}

#[inline]
fn build_read_sqe(
    use_fixed_fd: bool,
    use_fixed_buf: bool,
    raw_fd: std::os::fd::RawFd,
    ptr: *mut u8,
    len: u32,
    offset: u64,
    user_data: u64,
) -> squeue::Entry {
    match (use_fixed_fd, use_fixed_buf) {
        (true, true) => opcode::ReadFixed::new(types::Fixed(0), ptr, len, 0)
            .offset(offset)
            .build()
            .user_data(user_data),
        (false, true) => opcode::ReadFixed::new(types::Fd(raw_fd), ptr, len, 0)
            .offset(offset)
            .build()
            .user_data(user_data),
        (true, false) => opcode::Read::new(types::Fixed(0), ptr, len)
            .offset(offset)
            .build()
            .user_data(user_data),
        (false, false) => opcode::Read::new(types::Fd(raw_fd), ptr, len)
            .offset(offset)
            .build()
            .user_data(user_data),
    }
}

#[inline]
fn build_write_sqe(
    use_fixed_fd: bool,
    use_fixed_buf: bool,
    raw_fd: std::os::fd::RawFd,
    ptr: *const u8,
    len: u32,
    offset: u64,
    user_data: u64,
) -> squeue::Entry {
    match (use_fixed_fd, use_fixed_buf) {
        (true, true) => opcode::WriteFixed::new(types::Fixed(0), ptr, len, 0)
            .offset(offset)
            .build()
            .user_data(user_data),
        (false, true) => opcode::WriteFixed::new(types::Fd(raw_fd), ptr, len, 0)
            .offset(offset)
            .build()
            .user_data(user_data),
        (true, false) => opcode::Write::new(types::Fixed(0), ptr, len)
            .offset(offset)
            .build()
            .user_data(user_data),
        (false, false) => opcode::Write::new(types::Fd(raw_fd), ptr, len)
            .offset(offset)
            .build()
            .user_data(user_data),
    }
}

/// Guard abstracting over dedicated per-thread fast slots, overflow workers, or an ephemeral
/// fallback worker for re-entrant nested reads invoked from a streaming callback.
enum WorkerLease<'a> {
    Fast(MutexGuard<'a, Option<UringWorker>>),
    Overflow(MutexGuard<'a, UringWorker>),
    Ephemeral(Box<UringWorker>),
}

impl WorkerLease<'_> {
    #[inline]
    fn get_mut(&mut self) -> &mut UringWorker {
        match self {
            Self::Fast(g) => g.as_mut().expect("initialized fast worker"),
            Self::Overflow(g) => g,
            Self::Ephemeral(w) => w,
        }
    }
}

/// Linux `O_DIRECT` + `io_uring` batched cross-page `PageStore` per ARCHITECTURE.md §4.
///
/// Uses dedicated per-thread `SINGLE_ISSUER | COOP_TASKRUN | DEFER_TASKRUN` rings with
/// registered fixed files (`types::Fixed(0)`), registered fixed page buffers (`ReadFixed` /
/// `WriteFixed`), ascending contiguous run coalescing (up to 64 KiB), and adaptive `fallocate`
/// extent preallocation — all 100% unprivileged on standard `ext4`/`xfs`/`btrfs` files.
pub struct IoUringDirectStore {
    /// Declared BEFORE `file` so every worker unregisters `raw_fd` and closes its ring
    /// before `file` (and its exclusive `flock`) is closed on drop!
    fast_slots: Box<[Mutex<Option<UringWorker>>]>,
    overflow_workers: Vec<Mutex<UringWorker>>,
    next_overflow: AtomicUsize,
    file: File,
    path: PathBuf,
    has_exclusive_lock: bool,
    direct_io: bool,
    dio_align: usize,
    queue_depth: usize,
    logical_len: AtomicU64,
    prealloc_len: AtomicU64,
    len_lock: Mutex<()>,
    metadata_dirty: AtomicBool,
    instance_id: u64,
    telemetry: IoTelemetry,
    frame_pool: ArcSwapOption<PageFramePool>,
    relocated_path: ArcSwapOption<PathBuf>,
    inflight: InFlightPageTable,
}

impl IoUringDirectStore {
    /// Open an existing database file with `O_DIRECT`, exclusive `flock`, and verify
    /// 4 KiB direct-I/O support.
    pub fn open(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        Self::open_with_options(path, queue_depth, worker_count, true)
    }

    /// Create a brand-new database file with `O_DIRECT`, exclusive `flock`, and parent dir fsync.
    pub fn create_new(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        Self::create_new_with_options(path, queue_depth, worker_count, true)
    }

    /// Open an existing database file with buffered `io_uring` (`direct_io = false`), combining
    /// Linux OS page-cache hits & readahead with batched 1-syscall `io_uring` `ReadFixed` I/O.
    pub fn open_buffered(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        Self::open_with_options(path, queue_depth, worker_count, false)
    }

    /// Create a brand-new database file with buffered `io_uring` (`direct_io = false`).
    pub fn create_new_buffered(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        Self::create_new_with_options(path, queue_depth, worker_count, false)
    }

    /// Create a brand-new buffered `io_uring` database file at `staging_path` under exclusive
    /// `flock`, recording `final_path` as its logical backing path so the caller can atomically
    /// publish `staging_path -> final_path` without ever releasing the exclusive file lock.
    pub(crate) fn create_new_staged_buffered(
        staging_path: &Path,
        final_path: PathBuf,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        let staging_path = crate::delta_run::anchor_sidecar_base_path(staging_path);
        let final_path = crate::delta_run::anchor_sidecar_base_path(&final_path);
        let file = open_uring_file(&staging_path, true, false)?;
        // Never unlink before acquiring the exclusive lock.
        lock_exclusive(&file)?;
        let res = (|| -> Result<usize, IoError> {
            let dio_align = verify_buffered_alignment(&file)?;
            sync_parent_dir(&staging_path)?;
            Ok(dio_align)
        })();
        let dio_align = match res {
            Ok(a) => a,
            Err(err) => {
                drop(file);
                let _ = std::fs::remove_file(&staging_path);
                return Err(err);
            }
        };
        match Self::from_file(
            file,
            final_path,
            true,
            false,
            dio_align,
            queue_depth,
            worker_count,
        ) {
            Ok(store) => Ok(store),
            Err(err) => {
                let _ = std::fs::remove_file(&staging_path);
                Err(err)
            }
        }
    }

    /// Open an existing database file using Linux `io_uring` with explicit `direct_io` control.
    ///
    /// - `direct_io = true`: opens with `O_DIRECT` (bypasses OS page cache, deterministic RSS).
    /// - `direct_io = false`: buffered `io_uring` (uses OS page cache + readahead AND batched
    ///   coalesced `io_uring` `ReadFixed`/`WriteFixed` multi-page submission in 1 syscall).
    pub fn open_with_options(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
        direct_io: bool,
    ) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = open_uring_file(&path, false, direct_io)?;
        lock_exclusive(&file)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        Self::from_file(
            file,
            path,
            true,
            direct_io,
            dio_align,
            queue_depth,
            worker_count,
        )
    }

    /// Open an existing database file strictly read-only with Linux `io_uring` under a non-blocking
    /// shared `flock(LOCK_SH | LOCK_NB)`. Multiple concurrent readers can share the file safely while
    /// failing closed with `IoError::FileLocked` if a live writer holds `LOCK_EX`.
    pub fn open_read_only_shared_lock(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
        direct_io: bool,
    ) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = open_uring_file_readonly(&path, direct_io)?;
        lock_shared(&file)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        Self::from_file(
            file,
            path,
            true,
            direct_io,
            dio_align,
            queue_depth,
            worker_count,
        )
    }

    /// Open an existing database file strictly read-only with Linux `io_uring` (zero writes, no
    /// exclusive flock), suitable for offline read-only sidecar builders like `ethrexdb-lidx`.
    pub fn open_read_only_with_options(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
        direct_io: bool,
    ) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = open_uring_file_readonly(&path, direct_io)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        Self::from_file(
            file,
            path,
            false,
            direct_io,
            dio_align,
            queue_depth,
            worker_count,
        )
    }

    /// Create a brand-new database file using Linux `io_uring` with explicit `direct_io` control.
    pub fn create_new_with_options(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
        direct_io: bool,
    ) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = open_uring_file(&path, true, direct_io)?;
        lock_exclusive(&file)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        sync_parent_dir(&path)?;
        Self::from_file(
            file,
            path,
            true,
            direct_io,
            dio_align,
            queue_depth,
            worker_count,
        )
    }

    /// Returns `true` when this store uses `O_DIRECT`, or `false` in buffered `io_uring` mode.
    #[inline]
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    /// Inspect negotiated `io_uring` features (`COOP_TASKRUN`, fixed file, registered `ReadFixed`
    /// slab, queue depth) on the current thread's worker ring.
    pub fn capabilities(&self) -> Result<UringCapabilities, IoError> {
        let mut lease = self.acquire_worker()?;
        let w = lease.get_mut();
        Ok(UringCapabilities {
            direct_io: self.direct_io,
            queue_depth: w.capacity,
            use_fixed_fd: w.use_fixed_fd,
            use_fixed_buf: w.use_fixed_buf,
            use_coop_taskrun: w.use_coop_taskrun,
            use_hugepage_advise: w.use_hugepage_advise,
        })
    }

    fn from_file(
        file: File,
        path: PathBuf,
        has_exclusive_lock: bool,
        direct_io: bool,
        dio_align: usize,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        let depth = queue_depth.max(64);
        let raw_fd = file.as_raw_fd();
        let cur_len = file.metadata()?.len();

        // Validate that io_uring is supported immediately at construction time by initializing
        // the overflow worker pool (at least 1 non-SINGLE_ISSUER worker).
        let overflow_count = worker_count.clamp(1, 8);
        let mut overflow_workers = Vec::with_capacity(overflow_count);
        for _ in 0..overflow_count {
            overflow_workers.push(Mutex::new(UringWorker::new(depth, raw_fd, None)?));
        }

        let fast_slots: Box<[Mutex<Option<UringWorker>>]> = (0..MAX_FAST_THREAD_SLOTS)
            .map(|_| Mutex::new(None))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            fast_slots,
            overflow_workers,
            next_overflow: AtomicUsize::new(0),
            file,
            path,
            has_exclusive_lock,
            direct_io,
            dio_align,
            queue_depth: depth,
            logical_len: AtomicU64::new(cur_len),
            prealloc_len: AtomicU64::new(cur_len),
            len_lock: Mutex::new(()),
            metadata_dirty: AtomicBool::new(true),
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
            inflight: InFlightPageTable::new(),
        })
    }

    fn acquire_worker(&self) -> Result<WorkerLease<'_>, IoError> {
        let raw_fd = self.file.as_raw_fd();
        let reentrant = in_streaming_callback();
        if let Some(slot) = current_thread_slot() {
            let tid = thread::current().id();
            let maybe_guard = if reentrant {
                match self.fast_slots[slot].try_lock() {
                    Ok(g) => Some(g),
                    Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
                    Err(TryLockError::WouldBlock) => None,
                }
            } else {
                Some(
                    self.fast_slots[slot]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                )
            };
            if let Some(mut guard) = maybe_guard {
                let needs_init = match guard.as_ref() {
                    Some(w) => w.retired || w.owner != Some(tid),
                    None => true,
                };
                if needs_init {
                    *guard = Some(UringWorker::new(self.queue_depth, raw_fd, Some(tid))?);
                }
                return Ok(WorkerLease::Fast(guard));
            }
        }

        if reentrant {
            for overflow in &self.overflow_workers {
                let maybe_guard = match overflow.try_lock() {
                    Ok(g) => Some(g),
                    Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
                    Err(TryLockError::WouldBlock) => None,
                };
                if let Some(mut guard) = maybe_guard {
                    if guard.retired {
                        *guard = UringWorker::new(self.queue_depth, raw_fd, None)?;
                    }
                    return Ok(WorkerLease::Overflow(guard));
                }
            }
            // All pooled workers are currently held by outer frames on this thread (or peers);
            // spawn an ephemeral worker so nested reads from public callbacks NEVER deadlock!
            return Ok(WorkerLease::Ephemeral(Box::new(UringWorker::new(
                self.queue_depth.min(64),
                raw_fd,
                None,
            )?)));
        }

        let idx = self.next_overflow.fetch_add(1, Ordering::Relaxed) % self.overflow_workers.len();
        let mut guard = self.overflow_workers[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.retired {
            *guard = UringWorker::new(self.queue_depth, raw_fd, None)?;
        }
        Ok(WorkerLease::Overflow(guard))
    }
}

impl Drop for IoUringDirectStore {
    fn drop(&mut self) {
        // Drop all workers first so fixed files/buffers unregister cleanly before unlocking `file`.
        for slot in self.fast_slots.iter_mut() {
            if let Ok(guard) = slot.get_mut() {
                *guard = None;
            }
        }
        self.overflow_workers.clear();
        if self.has_exclusive_lock {
            let _ = rustix::fs::flock(&self.file, rustix::fs::FlockOperation::Unlock);
        }
    }
}

fn open_uring_file_readonly(path: &Path, direct_io: bool) -> Result<File, IoError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    if direct_io {
        opts.custom_flags(OFlags::DIRECT.bits() as i32);
    }
    opts.open(path).map_err(|e| {
        if direct_io && e.raw_os_error() == Some(22) {
            IoError::DirectIoUnsupported(format!(
                "filesystem at {} rejected O_DIRECT (EINVAL)",
                path.display()
            ))
        } else {
            IoError::Os(e)
        }
    })
}

fn open_uring_file(path: &Path, create_new: bool, direct_io: bool) -> Result<File, IoError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create_new {
        opts.create_new(true);
    }
    if direct_io {
        opts.custom_flags(OFlags::DIRECT.bits() as i32);
    }
    opts.open(path).map_err(|e| {
        if direct_io && e.raw_os_error() == Some(22) {
            IoError::DirectIoUnsupported(format!(
                "filesystem at {} rejected O_DIRECT (EINVAL)",
                path.display()
            ))
        } else {
            IoError::Os(e)
        }
    })
}

fn verify_buffered_alignment(file: &File) -> Result<usize, IoError> {
    let meta = file.metadata()?;
    if !meta.len().is_multiple_of(PAGE_SIZE as u64) {
        return Err(IoError::DirectIoUnsupported(format!(
            "file length {} is not a multiple of {PAGE_SIZE}",
            meta.len()
        )));
    }
    Ok(1)
}

fn verify_direct_alignment(file: &File) -> Result<usize, IoError> {
    if std::mem::align_of::<DmaPage>() < PAGE_SIZE {
        return Err(IoError::DirectIoUnsupported(
            "DmaPage alignment < 4096".into(),
        ));
    }
    let meta = file.metadata()?;
    if !meta.len().is_multiple_of(PAGE_SIZE as u64) {
        return Err(IoError::DirectIoUnsupported(format!(
            "file length {} is not a multiple of {PAGE_SIZE}",
            meta.len()
        )));
    }

    // Query kernel STATX_DIOALIGN when supported (Linux >= 6.1) to validate that both memory
    // and file-offset/length alignment requirements permit 4 KiB direct I/O.
    let mut dio_align = 512usize;
    if let Ok(stx) = statx(file, "", AtFlags::EMPTY_PATH, StatxFlags::DIOALIGN)
        && (stx.stx_mask & StatxFlags::DIOALIGN.bits()) != 0
    {
        let mem_align = stx.stx_dio_mem_align as usize;
        let off_align = stx.stx_dio_offset_align as usize;
        if mem_align == 0 || off_align == 0 {
            return Err(IoError::DirectIoUnsupported(
                "filesystem reports STATX_DIOALIGN = 0 (O_DIRECT unsupported)".into(),
            ));
        }
        if mem_align > PAGE_SIZE || off_align > PAGE_SIZE {
            return Err(IoError::DirectIoUnsupported(format!(
                "O_DIRECT alignment (mem={mem_align}, offset={off_align}) exceeds {PAGE_SIZE}"
            )));
        }
        if !PAGE_SIZE.is_multiple_of(mem_align) || !PAGE_SIZE.is_multiple_of(off_align) {
            return Err(IoError::DirectIoUnsupported(format!(
                "{PAGE_SIZE} is not a multiple of O_DIRECT alignment (mem={mem_align}, offset={off_align})"
            )));
        }
        dio_align = mem_align.max(off_align);
    }

    Ok(dio_align)
}

/// Submit queued SQEs and wait for at least `want` completions, retrying `EINTR` safely.
/// Returns the number of newly kernel-accepted SQEs from `io_uring_enter`.
fn submit_and_wait_retry(
    ring: &mut IoUring,
    want: usize,
    telemetry: &IoTelemetry,
    is_extra: bool,
) -> Result<usize, IoError> {
    let mut extra = is_extra;
    loop {
        if extra {
            telemetry.uring_extra_enters.fetch_add(1, Ordering::Relaxed);
        }
        telemetry.uring_enters.fetch_add(1, Ordering::Relaxed);
        match ring.submit_and_wait(want) {
            Ok(submitted) => return Ok(submitted),
            Err(e) if e.kind() == ErrorKind::Interrupted => {
                extra = true;
                continue;
            }
            Err(e) => return Err(IoError::Os(e)),
        }
    }
}

#[derive(Clone, Copy)]
struct IoRun {
    start_slot: usize,
    count: usize,
    start_offset: u64,
    done_bytes: usize,
    unaligned_retries: u8,
}

#[inline]
fn materialize_page_from_slab(
    src: &DmaPage,
    frame_pool: Option<&PageFramePool>,
) -> Arc<AlignedPage> {
    if let Some(pool) = frame_pool
        && let Some(mut page) = pool.pop()
    {
        Arc::get_mut(&mut page)
            .expect("pooled frame has sole ownership")
            .0
            .copy_from_slice(&src.0);
        return page;
    }
    clone_page_from_slab(src)
}

/// RAII guard ensuring any kernel-accepted in-flight DMA ops or unsubmitted SQEs on `worker`
/// are retired/drained (or the DMA slab intentionally leaked) if a streaming `on_page` callback
/// panics.
struct ReapGuard<'a> {
    worker: &'a mut UringWorker,
    queued_sqes: usize,
    accepted_in_flight: usize,
}

impl ReapGuard<'_> {
    #[inline]
    fn retire_now(&mut self) {
        let inflight = self.accepted_in_flight;
        let queued = self.queued_sqes;
        self.queued_sqes = 0;
        self.accepted_in_flight = 0;
        self.worker.retire_and_drain(inflight, queued);
    }
}

impl Drop for ReapGuard<'_> {
    fn drop(&mut self) {
        if self.accepted_in_flight > 0 || self.queued_sqes > 0 {
            let inflight = self.accepted_in_flight;
            let queued = self.queued_sqes;
            self.queued_sqes = 0;
            self.accepted_in_flight = 0;
            self.worker.retire_and_drain(inflight, queued);
        }
    }
}

#[inline]
fn deliver_leader_outcome(
    leader_idx: usize,
    orig_idx: usize,
    base_idx: usize,
    outcome: Result<Arc<AlignedPage>, IoError>,
    intra_dups: &[(usize, usize)],
    on_page: &mut impl FnMut(usize, Result<Arc<AlignedPage>, IoError>),
) {
    if !intra_dups.is_empty() {
        let start = intra_dups.partition_point(|&(l, _)| l < leader_idx);
        let mut i = start;
        while i < intra_dups.len() && intra_dups[i].0 == leader_idx {
            let dup_orig_idx = intra_dups[i].1;
            let cloned = match &outcome {
                Ok(p) => Ok(Arc::clone(p)),
                Err(e) => Err(e.clone_kind()),
            };
            on_page(base_idx + dup_orig_idx, cloned);
            i += 1;
        }
    }
    on_page(base_idx + orig_idx, outcome);
}

impl IoUringDirectStore {
    fn read_single_buffered_page(
        &self,
        pid: PageId,
        frame_pool: Option<&PageFramePool>,
    ) -> Result<Arc<AlignedPage>, IoError> {
        let off = page_offset(pid)?;
        let mut buf = frame_pool
            .and_then(|p| p.pop())
            .unwrap_or_else(|| Arc::new(AlignedPage::zeroed()));
        let slice = Arc::get_mut(&mut buf).expect("unique page buffer");
        let mut done = 0usize;
        let mut err_out: Option<IoError> = None;
        while done < PAGE_SIZE {
            match self.file.read_at(&mut slice.0[done..], off + done as u64) {
                Ok(0) => {
                    err_out = Some(IoError::UnexpectedEof {
                        page_id: pid,
                        got: done,
                    });
                    break;
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    err_out = Some(IoError::Os(e));
                    break;
                }
            }
        }
        match err_out {
            Some(e) => {
                if let Some(pool) = frame_pool {
                    pool.push(buf);
                }
                Err(e)
            }
            None => {
                self.telemetry.read_pages_completed.inc();
                self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                Ok(buf)
            }
        }
    }

    #[allow(unsafe_code)]
    fn read_single_direct_page(
        &self,
        pid: PageId,
        frame_pool: Option<&PageFramePool>,
    ) -> Result<Result<Arc<AlignedPage>, IoError>, IoError> {
        let start_offset = match page_offset(pid) {
            Ok(off) => off,
            Err(e) => return Ok(Err(e)),
        };

        let mut flight_guard = if in_streaming_callback() {
            None
        } else {
            match self.inflight.acquire_single(pid) {
                SingleFlightAcquire::Wait(slot) => {
                    self.telemetry.singleflight_coalesced_reads.inc();
                    return Ok(slot.wait());
                }
                SingleFlightAcquire::Lead(guard) => Some(guard),
                SingleFlightAcquire::Bypass => None,
            }
        };

        let raw_fd = self.file.as_raw_fd();
        let mut lease = self.acquire_worker()?;
        let worker = lease.get_mut();
        let dio_align = self.dio_align;
        let use_fixed_fd = worker.use_fixed_fd;
        let use_fixed_buf = worker.use_fixed_buf;
        let (pool_base, pool_len): (*mut DmaPage, usize) = {
            let pool_box = worker.pool.as_mut().expect("active worker owns pool");
            (pool_box.as_mut_ptr(), pool_box.len())
        };
        assert!(
            pool_len >= 1,
            "io_uring 1-page direct read needs >= 1 DMA slot"
        );

        let mut done_bytes = 0usize;
        let mut unaligned_retries = 0u8;
        let mut first_submit = true;
        let outcome: Result<Arc<AlignedPage>, IoError> = loop {
            {
                assert!(
                    done_bytes < PAGE_SIZE,
                    "io_uring 1-page direct read out of fixed pool bounds"
                );
                // SAFETY: `pool_base` was derived from the heap-allocated `Box<[DmaPage]>` slab
                // (within registered buffer 0) before any DMA was submitted; `done_bytes < PAGE_SIZE`
                // and length `PAGE_SIZE - done_bytes` stay strictly within slot 0 until its CQE is
                // reaped or leaked via `worker.retire_and_drain` on fatal error.
                let ptr = unsafe { pool_base.cast::<u8>().add(done_bytes) };
                let sqe = build_read_sqe(
                    use_fixed_fd,
                    use_fixed_buf,
                    raw_fd,
                    ptr,
                    (PAGE_SIZE - done_bytes) as u32,
                    start_offset + done_bytes as u64,
                    0,
                );
                let mut sq = worker.ring.submission();
                unsafe {
                    sq.push(&sqe).expect("SQ capacity >= 1");
                }
            }
            self.telemetry
                .uring_sqes_submitted
                .fetch_add(1, Ordering::Relaxed);
            if use_fixed_buf {
                self.telemetry
                    .uring_fixed_sqes
                    .fetch_add(1, Ordering::Relaxed);
            }

            let mut queued_sqes = 1usize;
            let mut accepted_in_flight = 0usize;
            let mut cqe_res: Option<i32> = None;
            while queued_sqes + accepted_in_flight > 0 {
                match submit_and_wait_retry(&mut worker.ring, 1, &self.telemetry, !first_submit) {
                    Ok(submitted) => {
                        let newly_accepted = submitted.min(queued_sqes);
                        queued_sqes -= newly_accepted;
                        accepted_in_flight += newly_accepted;
                    }
                    Err(e) => {
                        worker.retire_and_drain(accepted_in_flight, queued_sqes);
                        return Err(e);
                    }
                }
                first_submit = false;
                let mut cq = worker.ring.completion();
                if let Some(cqe) = cq.next() {
                    accepted_in_flight = accepted_in_flight.saturating_sub(1);
                    cqe_res = Some(cqe.result());
                }
            }

            let res = cqe_res.expect("1-page io_uring submission produced 1 CQE");
            if res < 0 {
                let errno = -res;
                if errno == 4 || errno == 11 {
                    continue;
                }
                break Err(IoError::Os(io::Error::from_raw_os_error(errno)));
            } else if res == 0 {
                break Err(IoError::UnexpectedEof {
                    page_id: pid,
                    got: done_bytes,
                });
            } else {
                done_bytes += res as usize;
                if done_bytes >= PAGE_SIZE {
                    // SAFETY: The single-page CQE has been reaped (`accepted_in_flight == 0`) so
                    // kernel DMA into slot 0 has completed; `pool_base` points to valid slot 0.
                    let slot0 = unsafe { &*pool_base };
                    let page = materialize_page_from_slab(slot0, frame_pool);
                    self.telemetry.read_pages_completed.inc();
                    self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                    break Ok(page);
                }
                if !done_bytes.is_multiple_of(dio_align) {
                    if unaligned_retries >= 1 {
                        break Err(IoError::UnexpectedEof {
                            page_id: pid,
                            got: done_bytes,
                        });
                    }
                    unaligned_retries += 1;
                    done_bytes = 0;
                }
            }
        };

        if let Some(ref mut guard) = flight_guard {
            guard.resolve(&outcome);
        }
        Ok(outcome)
    }

    #[allow(unsafe_code)]
    fn read_pages_impl<const PROGRESSIVE: bool>(
        &self,
        ids: &[PageId],
        mut on_page: impl FnMut(usize, Result<Arc<AlignedPage>, IoError>),
    ) -> Result<(), IoError> {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::batch(ids.len());
        self.telemetry.read_calls.inc();
        self.telemetry.read_pages_requested.add(ids.len() as u64);

        if ids.is_empty() {
            return Ok(());
        }

        let frame_pool_guard = self.frame_pool.load();
        let frame_pool = frame_pool_guard.as_deref();

        // Warm 1-page buffered fast path: direct `pread` skips `io_uring_enter`, fixed-buffer
        // memcpy, and lazy per-thread ring setup while keeping batched `io_uring` `ReadFixed`
        // for all multi-page (`len >= 2`) and `O_DIRECT` reads.
        if !self.direct_io && ids.len() == 1 {
            let start = std::time::Instant::now();
            let outcome = self.read_single_buffered_page(ids[0], frame_pool);
            self.telemetry.record_buffered_point(start, outcome.is_ok());
            on_page(0, outcome);
            return Ok(());
        }

        // Milestone 58-C4: Zero-intermediate-`Vec`-alloc single-page `O_DIRECT` fast path with
        // zero-alloc uncontended singleflight coalescing!
        if self.direct_io && ids.len() == 1 {
            let outcome = self.read_single_direct_page(ids[0], frame_pool)?;
            on_page(0, outcome);
            return Ok(());
        }

        // Partition into ring-capacity-bounded chunks so multi-chunk streaming batches NEVER
        // register chunk `k+1` leaders in `InFlightPageTable` before chunk `k`'s callbacks finish.
        let max_chunk = self.queue_depth.max(64).next_power_of_two().min(4096);
        let mut base_idx = 0usize;
        for id_chunk in ids.chunks(max_chunk) {
            self.read_pages_chunk::<PROGRESSIVE>(id_chunk, base_idx, frame_pool, &mut on_page)?;
            base_idx += id_chunk.len();
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    fn read_pages_chunk<const PROGRESSIVE: bool>(
        &self,
        ids: &[PageId],
        base_idx: usize,
        frame_pool: Option<&PageFramePool>,
        on_page: &mut impl FnMut(usize, Result<Arc<AlignedPage>, IoError>),
    ) -> Result<(), IoError> {
        // Phase 1: Partition `ids` via sharded singleflight table (zero `WaiterSlot` alloc on
        // uncontended reads; deduplicates intra-batch duplicates and coalesces cross-caller
        // in-flight reads while respecting `write_epoch`). If invoked re-entrantly from inside a
        // streaming `on_page` callback on the same thread, bypass singleflight to avoid self-wait.
        let fast_wakeup = PROGRESSIVE || ids.len() <= 8;
        let mut plan = if in_streaming_callback() {
            self.inflight.acquire_batch_bypass(ids)
        } else {
            self.inflight.acquire_batch(ids, fast_wakeup)
        };
        if !plan.waiters.is_empty() {
            self.telemetry
                .singleflight_coalesced_reads
                .add(plan.waiters.len() as u64);
        }
        if !plan.intra_dups.is_empty() {
            plan.intra_dups.sort_unstable_by_key(|&(l, _)| l);
        }

        // Phase 2: Execute ALL owned leader pages BEFORE dropping `WorkerLease` and BEFORE
        // awaiting any external `waiters` (strict deadlock-freedom invariant!).
        if !plan.leaders.is_empty() {
            let raw_fd = self.file.as_raw_fd();
            let mut lease = self.acquire_worker()?;
            let worker = lease.get_mut();
            let cap = worker.capacity();
            let dio_align = self.dio_align;
            let use_fixed_fd = worker.use_fixed_fd;
            let use_fixed_buf = worker.use_fixed_buf;
            let chunk_cap = plan.leaders.len().min(cap);
            let mut ready: Vec<(usize, Result<Arc<AlignedPage>, IoError>)> =
                Vec::with_capacity(chunk_cap);
            let mut chunk_resolved: Vec<bool> = Vec::with_capacity(chunk_cap);

            let mut leader_base = 0usize;
            'chunks: while leader_base < plan.leaders.len() {
                let leader_end = (leader_base + cap).min(plan.leaders.len());
                let chunk = &plan.leaders[leader_base..leader_end];
                let n = chunk.len();
                chunk_resolved.clear();
                chunk_resolved.resize(n, false);

                // Coalesce strictly ascending contiguous page runs (up to 128 KiB) into single
                // SQEs. Reverse or scattered runs remain 1 page per SQE, preserving exact order.
                worker.runs.clear();
                let mut slot = 0usize;
                while slot < n {
                    let start_offset =
                        page_offset(chunk[slot].0).expect("validated during acquire_batch");
                    let mut count = 1usize;
                    while slot + count < n && count < MAX_READ_COALESCE_PAGES {
                        let prev = chunk[slot + count - 1].0;
                        let next = chunk[slot + count].0;
                        if next == prev.wrapping_add(1) {
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    if count > 1 {
                        self.telemetry
                            .uring_coalesced_pages
                            .fetch_add((count - 1) as u64, Ordering::Relaxed);
                    }
                    worker.runs.push(IoRun {
                        start_slot: slot,
                        count,
                        start_offset,
                        done_bytes: 0,
                        unaligned_retries: 0,
                    });
                    slot += count;
                }

                let mut queued_sqes = 0usize;

                // Derive ONE raw base pointer to the worker's heap-allocated DMA slab BEFORE
                // submitting any SQEs so subsequent CQE reads and progressive retry submissions
                // NEVER construct a whole-slice `&[DmaPage]`/`&mut [DmaPage]` borrow overlapping
                // still-in-flight kernel DMA slots!
                let (pool_base, pool_len): (*mut DmaPage, usize) = {
                    let pool_box = worker.pool.as_mut().expect("active worker owns pool");
                    (pool_box.as_mut_ptr(), pool_box.len())
                };
                let pool_bytes = pool_len * PAGE_SIZE;

                // 1. Enqueue all READ / ReadFixed SQEs for this chunk.
                if !worker.runs.is_empty() {
                    let UringWorker { ring, runs, .. } = worker;
                    let mut sq = ring.submission();
                    for (run_idx, run) in runs.iter().enumerate() {
                        let byte_off = run.start_slot * PAGE_SIZE;
                        let len = run.count * PAGE_SIZE;
                        assert!(
                            byte_off + len <= pool_bytes,
                            "io_uring read run out of fixed pool bounds"
                        );
                        // SAFETY: `pool_base` is derived from the full contiguous `Box<[DmaPage]>`
                        // slab before any DMA starts (`byte_off + len <= pool_bytes`), and stays
                        // pinned in registered buffer 0 until all CQEs are reaped or leaked via
                        // `ReapGuard` / `retire_and_drain`.
                        let ptr = unsafe { pool_base.cast::<u8>().add(byte_off) };
                        let sqe = build_read_sqe(
                            use_fixed_fd,
                            use_fixed_buf,
                            raw_fd,
                            ptr,
                            len as u32,
                            run.start_offset,
                            run_idx as u64,
                        );
                        unsafe {
                            sq.push(&sqe).expect("SQ capacity >= runs len");
                        }
                        queued_sqes += 1;
                    }
                }

                if queued_sqes > 0 {
                    self.telemetry
                        .uring_sqes_submitted
                        .fetch_add(queued_sqes as u64, Ordering::Relaxed);
                    if use_fixed_buf {
                        self.telemetry
                            .uring_fixed_sqes
                            .fetch_add(queued_sqes as u64, Ordering::Relaxed);
                    }

                    let mut reap_guard = ReapGuard {
                        worker,
                        queued_sqes,
                        accepted_in_flight: 0,
                    };
                    let initial_runs = reap_guard.queued_sqes;
                    // Progressive reaping pays off when a chunk has enough concurrent runs to
                    // overlap CPU verification/decoding with NVMe tail latency AND wake
                    // singleflight waiters immediately; tiny batches (< 4 runs) complete in 1
                    // `io_uring_enter` with zero extra syscalls.
                    let progressive_chunk = PROGRESSIVE && initial_runs >= 4;
                    let mut first_submit = true;
                    let mut fatal_err: Option<IoError> = None;

                    // 2. Submit & reap:
                    // - `progressive_chunk = false`: 1 `io_uring_enter` waiting for all runs.
                    // - `progressive_chunk = true`: submit all SQEs and wake as soon as `>= 1`
                    //   CQE completes, draining ALL ready CQEs to immediately wake singleflight
                    //   waiters and overlap CPU CRC32C/decode/admission with NVMe tail latency!
                    while reap_guard.queued_sqes + reap_guard.accepted_in_flight > 0 {
                        let remaining = reap_guard.queued_sqes + reap_guard.accepted_in_flight;
                        let need_enter = if reap_guard.queued_sqes > 0 || !progressive_chunk {
                            true
                        } else {
                            let mut cq = reap_guard.worker.ring.completion();
                            cq.sync();
                            cq.is_empty()
                        };
                        if need_enter {
                            let want = if progressive_chunk { 1 } else { remaining };
                            match submit_and_wait_retry(
                                &mut reap_guard.worker.ring,
                                want,
                                &self.telemetry,
                                !first_submit,
                            ) {
                                Ok(submitted) => {
                                    let newly_accepted = submitted.min(reap_guard.queued_sqes);
                                    reap_guard.queued_sqes -= newly_accepted;
                                    reap_guard.accepted_in_flight += newly_accepted;
                                }
                                Err(e) => {
                                    reap_guard.retire_now();
                                    fatal_err = Some(e);
                                    break;
                                }
                            }
                            first_submit = false;
                        }

                        ready.clear();
                        reap_guard.worker.resubs.clear();
                        reap_guard.worker.split_runs.clear();
                        {
                            let UringWorker {
                                ring,
                                runs,
                                resubs,
                                split_runs,
                                ..
                            } = reap_guard.worker;
                            let mut cq = ring.completion();
                            for cqe in &mut cq {
                                let run_idx = cqe.user_data() as usize;
                                let res = cqe.result();
                                reap_guard.accepted_in_flight =
                                    reap_guard.accepted_in_flight.saturating_sub(1);

                                let run = &mut runs[run_idx];
                                let target_bytes = run.count * PAGE_SIZE;

                                if res < 0 {
                                    let errno = -res;
                                    if errno == 4 || errno == 11 {
                                        resubs.push(run_idx);
                                    } else if run.count > 1 {
                                        // Split failed multi-page run into 1-page runs for exact
                                        // per-page error isolation.
                                        for k in 0..run.count {
                                            let s = run.start_slot + k;
                                            if !chunk_resolved[s] {
                                                split_runs.push(IoRun {
                                                    start_slot: s,
                                                    count: 1,
                                                    start_offset: run.start_offset
                                                        + (k * PAGE_SIZE) as u64,
                                                    done_bytes: 0,
                                                    unaligned_retries: 0,
                                                });
                                            }
                                        }
                                    } else if !chunk_resolved[run.start_slot] {
                                        chunk_resolved[run.start_slot] = true;
                                        ready.push((
                                            run.start_slot,
                                            Err(IoError::Os(io::Error::from_raw_os_error(errno))),
                                        ));
                                    }
                                } else if res == 0 {
                                    if run.count > 1 {
                                        let full_pages = run.done_bytes / PAGE_SIZE;
                                        for k in 0..full_pages {
                                            let s = run.start_slot + k;
                                            if !chunk_resolved[s] {
                                                chunk_resolved[s] = true;
                                                debug_assert!(s < pool_len);
                                                // SAFETY: CQE for this run has been reaped so slot
                                                // `s` is quiescent and disjoint from all remaining
                                                // in-flight DMA slots; accessing via `pool_base`
                                                // avoids constructing a whole-slab reference.
                                                let slot_ref = unsafe { &*pool_base.add(s) };
                                                ready.push((
                                                    s,
                                                    Ok(materialize_page_from_slab(
                                                        slot_ref, frame_pool,
                                                    )),
                                                ));
                                                self.telemetry.read_pages_completed.inc();
                                                self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                                            }
                                        }
                                        for k in full_pages..run.count {
                                            let s = run.start_slot + k;
                                            if !chunk_resolved[s] {
                                                let got = if k == full_pages {
                                                    run.done_bytes % PAGE_SIZE
                                                } else {
                                                    0
                                                };
                                                chunk_resolved[s] = true;
                                                ready.push((
                                                    s,
                                                    Err(IoError::UnexpectedEof {
                                                        page_id: chunk[s].0,
                                                        got,
                                                    }),
                                                ));
                                            }
                                        }
                                    } else if !chunk_resolved[run.start_slot] {
                                        chunk_resolved[run.start_slot] = true;
                                        ready.push((
                                            run.start_slot,
                                            Err(IoError::UnexpectedEof {
                                                page_id: chunk[run.start_slot].0,
                                                got: run.done_bytes,
                                            }),
                                        ));
                                    }
                                } else {
                                    run.done_bytes += res as usize;
                                    if run.done_bytes >= target_bytes {
                                        let mut newly_completed = 0u64;
                                        for k in 0..run.count {
                                            let s = run.start_slot + k;
                                            if !chunk_resolved[s] {
                                                chunk_resolved[s] = true;
                                                debug_assert!(s < pool_len);
                                                // SAFETY: CQE for this run has been reaped so slot
                                                // `s` is quiescent and disjoint from all remaining
                                                // in-flight DMA slots.
                                                let slot_ref = unsafe { &*pool_base.add(s) };
                                                ready.push((
                                                    s,
                                                    Ok(materialize_page_from_slab(
                                                        slot_ref, frame_pool,
                                                    )),
                                                ));
                                                newly_completed += 1;
                                            }
                                        }
                                        if newly_completed > 0 {
                                            self.telemetry
                                                .read_pages_completed
                                                .add(newly_completed);
                                            self.telemetry
                                                .read_bytes
                                                .add(newly_completed * PAGE_SIZE as u64);
                                        }
                                    } else if !run.done_bytes.is_multiple_of(dio_align) {
                                        if run.unaligned_retries >= 1 {
                                            let full_pages = run.done_bytes / PAGE_SIZE;
                                            for k in 0..full_pages {
                                                let s = run.start_slot + k;
                                                if !chunk_resolved[s] {
                                                    chunk_resolved[s] = true;
                                                    debug_assert!(s < pool_len);
                                                    // SAFETY: CQE for this run has been reaped so
                                                    // slot `s` is quiescent and disjoint from all
                                                    // remaining in-flight DMA slots.
                                                    let slot_ref = unsafe { &*pool_base.add(s) };
                                                    ready.push((
                                                        s,
                                                        Ok(materialize_page_from_slab(
                                                            slot_ref, frame_pool,
                                                        )),
                                                    ));
                                                    self.telemetry.read_pages_completed.inc();
                                                    self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                                                }
                                            }
                                            for k in full_pages..run.count {
                                                let s = run.start_slot + k;
                                                if !chunk_resolved[s] {
                                                    let got = if k == full_pages {
                                                        run.done_bytes % PAGE_SIZE
                                                    } else {
                                                        0
                                                    };
                                                    chunk_resolved[s] = true;
                                                    ready.push((
                                                        s,
                                                        Err(IoError::UnexpectedEof {
                                                            page_id: chunk[s].0,
                                                            got,
                                                        }),
                                                    ));
                                                }
                                            }
                                        } else {
                                            run.unaligned_retries += 1;
                                            run.done_bytes = 0;
                                            resubs.push(run_idx);
                                        }
                                    } else {
                                        resubs.push(run_idx);
                                    }
                                }
                            }
                        }

                        // Append any split runs to `worker.runs` and enqueue alongside `resubs`.
                        if !reap_guard.worker.split_runs.is_empty() {
                            let UringWorker {
                                runs,
                                resubs,
                                split_runs,
                                ..
                            } = reap_guard.worker;
                            for sr in split_runs.drain(..) {
                                let idx = runs.len();
                                runs.push(sr);
                                resubs.push(idx);
                            }
                        }

                        if !reap_guard.worker.resubs.is_empty() {
                            let added = reap_guard.worker.resubs.len();
                            let mut resub_pos = 0usize;
                            while resub_pos < added {
                                let pushed_now = {
                                    let UringWorker {
                                        ring, runs, resubs, ..
                                    } = reap_guard.worker;
                                    let mut sq = ring.submission();
                                    let mut count = 0usize;
                                    while resub_pos < added && !sq.is_full() {
                                        let run_idx = resubs[resub_pos];
                                        resub_pos += 1;
                                        let run = &runs[run_idx];
                                        let done = run.done_bytes;
                                        let rem = run.count * PAGE_SIZE - done;
                                        let byte_off = run.start_slot * PAGE_SIZE + done;
                                        assert!(
                                            byte_off + rem <= pool_bytes,
                                            "io_uring read resubmission out of fixed pool bounds"
                                        );
                                        // SAFETY: derived from the single pre-submission
                                        // `pool_base` raw pointer (`byte_off + rem <= pool_bytes`),
                                        // aligned to `dio_align`, disjoint from all other in-flight
                                        // slots, and never reborrowing the whole slab!
                                        let ptr = unsafe { pool_base.cast::<u8>().add(byte_off) };
                                        let sqe = build_read_sqe(
                                            use_fixed_fd,
                                            use_fixed_buf,
                                            raw_fd,
                                            ptr,
                                            rem as u32,
                                            run.start_offset + done as u64,
                                            run_idx as u64,
                                        );
                                        unsafe {
                                            sq.push(&sqe).expect("SQ not full");
                                        }
                                        count += 1;
                                    }
                                    count
                                };
                                reap_guard.queued_sqes += pushed_now;
                                if resub_pos < added {
                                    // Flush full SQ cleanly before enqueueing remaining split runs.
                                    match submit_and_wait_retry(
                                        &mut reap_guard.worker.ring,
                                        0,
                                        &self.telemetry,
                                        true,
                                    ) {
                                        Ok(submitted) => {
                                            let newly_accepted =
                                                submitted.min(reap_guard.queued_sqes);
                                            reap_guard.queued_sqes -= newly_accepted;
                                            reap_guard.accepted_in_flight += newly_accepted;
                                        }
                                        Err(e) => {
                                            reap_guard.retire_now();
                                            fatal_err = Some(e);
                                            break;
                                        }
                                    }
                                }
                            }
                            self.telemetry
                                .uring_sqes_submitted
                                .fetch_add(added as u64, Ordering::Relaxed);
                            if use_fixed_buf {
                                self.telemetry
                                    .uring_fixed_sqes
                                    .fetch_add(added as u64, Ordering::Relaxed);
                            }
                            // In streaming mode, kick any queued retries to NVMe immediately
                            // BEFORE running CPU-side `on_page` work so retries overlap too!
                            if PROGRESSIVE
                                && fatal_err.is_none()
                                && reap_guard.queued_sqes > 0
                                && !ready.is_empty()
                            {
                                match submit_and_wait_retry(
                                    &mut reap_guard.worker.ring,
                                    0,
                                    &self.telemetry,
                                    true,
                                ) {
                                    Ok(submitted) => {
                                        let newly_accepted = submitted.min(reap_guard.queued_sqes);
                                        reap_guard.queued_sqes -= newly_accepted;
                                        reap_guard.accepted_in_flight += newly_accepted;
                                    }
                                    Err(e) => {
                                        reap_guard.retire_now();
                                        fatal_err = Some(e);
                                    }
                                }
                            }
                        }

                        // Wake any external singleflight waiters IMMEDIATELY for completed pages
                        // BEFORE running our own `on_page` verification/decoding!
                        for &(s, ref outcome) in &ready {
                            plan.leader_guard.resolve(leader_base + s, outcome);
                        }

                        // Deliver ready pages to caller's `on_page` while remaining NVMe I/Os
                        // remain in-flight! (`ReapGuard` + `BatchLeaderGuard` guarantee safety
                        // even if `on_page` panics mid-batch; `CallbackDepthGuard` ensures any
                        // re-entrant store read invoked by a public callback never deadlocks.)
                        {
                            let _cb_depth = CallbackDepthGuard::enter();
                            for (s, outcome) in ready.drain(..) {
                                let leader_idx = leader_base + s;
                                let orig_idx = chunk[s].1;
                                deliver_leader_outcome(
                                    leader_idx,
                                    orig_idx,
                                    base_idx,
                                    outcome,
                                    &plan.intra_dups,
                                    on_page,
                                );
                            }
                        }

                        if fatal_err.is_some() {
                            break;
                        }
                    }
                    drop(reap_guard);

                    if let Some(err) = fatal_err {
                        let _cb_depth = CallbackDepthGuard::enter();
                        for k in leader_base..plan.leaders.len() {
                            if !plan.leader_guard.is_delivered(k) {
                                let res: Result<Arc<AlignedPage>, IoError> = Err(err.clone_kind());
                                plan.leader_guard.resolve(k, &res);
                                let orig_idx = plan.leaders[k].1;
                                deliver_leader_outcome(
                                    k,
                                    orig_idx,
                                    base_idx,
                                    res,
                                    &plan.intra_dups,
                                    on_page,
                                );
                            }
                        }
                        break 'chunks;
                    }
                }

                leader_base = leader_end;
            }
        } // `WorkerLease` dropped here; ALL owned leaders resolved & removed from `inflight`.

        // Phase 3: Deliver immediate offset-overflow errors and await coalesced external waiters
        // while holding NO `WorkerLease` and NO unresolved leader registrations!
        for (orig_idx, err) in plan.immediate_errs {
            on_page(base_idx + orig_idx, Err(err));
        }
        for (orig_idx, slot) in plan.waiters {
            let outcome = slot.wait();
            on_page(base_idx + orig_idx, outcome);
        }

        Ok(())
    }
}

impl PageStore for IoUringDirectStore {
    fn read_page_into(&self, id: PageId, dst: &mut AlignedPage) -> Result<(), IoError> {
        if !self.direct_io {
            #[cfg(feature = "storage-read-trace")]
            crate::db::read_trace::batch(1);
            self.telemetry.read_calls.inc();
            self.telemetry.read_pages_requested.inc();
            let start = std::time::Instant::now();
            let res = (|| -> Result<(), IoError> {
                let off = page_offset(id)?;
                let mut done = 0usize;
                while done < PAGE_SIZE {
                    match self.file.read_at(&mut dst.0[done..], off + done as u64) {
                        Ok(0) => {
                            return Err(IoError::UnexpectedEof {
                                page_id: id,
                                got: done,
                            });
                        }
                        Ok(n) => done += n,
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => return Err(IoError::Os(e)),
                    }
                }
                Ok(())
            })();
            self.telemetry.record_buffered_point(start, res.is_ok());
            if res.is_ok() {
                self.telemetry.read_pages_completed.inc();
                self.telemetry.read_bytes.add(PAGE_SIZE as u64);
            }
            return res;
        }
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::batch(1);
        self.telemetry.read_calls.inc();
        self.telemetry.read_pages_requested.inc();
        let frame_pool_guard = self.frame_pool.load();
        let frame_pool = frame_pool_guard.as_deref();
        let page = self.read_single_direct_page(id, frame_pool)??;
        dst.0.copy_from_slice(&page.0);
        if let Some(pool) = frame_pool {
            pool.push(page);
        }
        Ok(())
    }

    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        if ids.is_empty() {
            self.telemetry.read_calls.inc();
            return Ok(ReadBatch {
                outcomes: Vec::new(),
            });
        }
        if ids.len() == 1 {
            let mut single: Option<Result<Arc<AlignedPage>, IoError>> = None;
            self.read_pages_impl::<false>(ids, |_, res| {
                single = Some(res);
            })?;
            return Ok(ReadBatch {
                outcomes: vec![single.expect("single-page read resolved")],
            });
        }
        let mut slots: Vec<Option<Result<Arc<AlignedPage>, IoError>>> =
            (0..ids.len()).map(|_| None).collect();
        self.read_pages_impl::<false>(ids, |idx, res| {
            slots[idx] = Some(res);
        })?;
        Ok(ReadBatch {
            outcomes: slots
                .into_iter()
                .map(|o| o.expect("every slot resolved"))
                .collect(),
        })
    }

    fn read_pages_streaming(
        &self,
        ids: &[PageId],
        on_page: &mut dyn FnMut(usize, Result<Arc<AlignedPage>, IoError>),
    ) -> Result<(), IoError> {
        self.read_pages_impl::<true>(ids, on_page)
    }

    #[allow(unsafe_code)]
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        if pages.is_empty() {
            return Ok(());
        }
        let _mut_guard = self.inflight.begin_mutation();
        self.telemetry.write_calls.fetch_add(1, Ordering::Relaxed);

        let raw_fd = self.file.as_raw_fd();
        let mut lease = self.acquire_worker()?;
        let worker = lease.get_mut();
        let cap = worker.capacity();
        let dio_align = self.dio_align;
        let use_fixed_fd = worker.use_fixed_fd;
        let use_fixed_buf = worker.use_fixed_buf;
        let write_coalesce = write_coalesce_pages().min(cap);
        let mut writeback = BufferedWriteback::new(
            !self.direct_io && pages.len() >= BUFFERED_WRITEBACK_MIN_PAGES,
            buffered_writeback_threshold_bytes(),
        );

        for chunk in pages.chunks(cap) {
            let n = chunk.len();
            worker.runs.clear();
            let mut queued_sqes = 0usize;
            let mut accepted_in_flight = 0usize;
            let mut first_err: Option<IoError> = None;

            {
                let pool_slice = worker.pool_mut();
                for (slot, wp) in chunk.iter().enumerate() {
                    let _ = page_offset(wp.id)?;
                    pool_slice[slot].0.copy_from_slice(&wp.data.0);
                }
            }

            // Coalesce ascending contiguous runs (default up to 256 KiB) — turns bulk/checkpoint
            // writes of sequential pages into fewer `WriteFixed` SQEs per `io_uring_enter`.
            let mut slot = 0usize;
            while slot < n {
                let start_offset = page_offset(chunk[slot].id)?;
                let mut count = 1usize;
                while slot + count < n && count < write_coalesce {
                    let prev = chunk[slot + count - 1].id;
                    let next = chunk[slot + count].id;
                    if next == prev.wrapping_add(1) && page_offset(next).is_ok() {
                        count += 1;
                    } else {
                        break;
                    }
                }
                if count > 1 {
                    self.telemetry
                        .uring_coalesced_pages
                        .fetch_add((count - 1) as u64, Ordering::Relaxed);
                }
                worker.runs.push(IoRun {
                    start_slot: slot,
                    count,
                    start_offset,
                    done_bytes: 0,
                    unaligned_retries: 0,
                });
                slot += count;
            }

            let (pool_base, pool_len): (*const DmaPage, usize) = {
                let pool_box = worker.pool.as_ref().expect("active worker owns pool");
                (pool_box.as_ptr(), pool_box.len())
            };
            let pool_bytes = pool_len * PAGE_SIZE;

            {
                let UringWorker { ring, runs, .. } = worker;
                let mut sq = ring.submission();
                for (run_idx, run) in runs.iter().enumerate() {
                    let byte_off = run.start_slot * PAGE_SIZE;
                    let len = run.count * PAGE_SIZE;
                    assert!(
                        byte_off + len <= pool_bytes,
                        "io_uring write run out of fixed pool bounds"
                    );
                    // SAFETY: `pool_base` is derived from the full contiguous `Box<[DmaPage]>`
                    // slab before any write DMA starts (`byte_off + len <= pool_bytes`) and stays
                    // pinned within registered buffer 0 until reaped or leaked.
                    let ptr = unsafe { pool_base.cast::<u8>().add(byte_off) };
                    let sqe = build_write_sqe(
                        use_fixed_fd,
                        use_fixed_buf,
                        raw_fd,
                        ptr,
                        len as u32,
                        run.start_offset,
                        run_idx as u64,
                    );
                    unsafe {
                        sq.push(&sqe).expect("SQ capacity >= runs len");
                    }
                    queued_sqes += 1;
                }
            }

            self.telemetry
                .uring_sqes_submitted
                .fetch_add(queued_sqes as u64, Ordering::Relaxed);
            if use_fixed_buf {
                self.telemetry
                    .uring_fixed_sqes
                    .fetch_add(queued_sqes as u64, Ordering::Relaxed);
            }

            let mut first_submit = true;
            while queued_sqes + accepted_in_flight > 0 {
                let want = queued_sqes + accepted_in_flight;
                match submit_and_wait_retry(&mut worker.ring, want, &self.telemetry, !first_submit)
                {
                    Ok(submitted) => {
                        let newly_accepted = submitted.min(queued_sqes);
                        queued_sqes -= newly_accepted;
                        accepted_in_flight += newly_accepted;
                    }
                    Err(e) => {
                        worker.retire_and_drain(accepted_in_flight, queued_sqes);
                        return Err(e);
                    }
                }
                first_submit = false;

                worker.resubs.clear();
                {
                    let UringWorker {
                        ring, runs, resubs, ..
                    } = worker;
                    let mut cq = ring.completion();
                    for cqe in &mut cq {
                        let run_idx = cqe.user_data() as usize;
                        let res = cqe.result();
                        accepted_in_flight = accepted_in_flight.saturating_sub(1);
                        let run = &mut runs[run_idx];
                        let target_bytes = run.count * PAGE_SIZE;

                        if res < 0 {
                            let errno = -res;
                            if errno == 4 || errno == 11 {
                                resubs.push(run_idx);
                            } else if first_err.is_none() {
                                first_err = Some(if errno == 28 {
                                    IoError::NoSpace
                                } else {
                                    IoError::Os(io::Error::from_raw_os_error(errno))
                                });
                            }
                        } else if res == 0 {
                            if first_err.is_none() {
                                let failing_slot = run.start_slot + (run.done_bytes / PAGE_SIZE);
                                first_err = Some(IoError::ShortWrite {
                                    page_id: chunk[failing_slot.min(n - 1)].id,
                                    wrote: run.done_bytes % PAGE_SIZE,
                                });
                            }
                        } else {
                            run.done_bytes += res as usize;
                            if run.done_bytes >= target_bytes {
                                self.telemetry
                                    .write_pages
                                    .fetch_add(run.count as u64, Ordering::Relaxed);
                                self.telemetry
                                    .write_bytes
                                    .fetch_add(target_bytes as u64, Ordering::Relaxed);
                            } else if run.done_bytes.is_multiple_of(dio_align) {
                                resubs.push(run_idx);
                            } else if first_err.is_none() {
                                let failing_slot = run.start_slot + (run.done_bytes / PAGE_SIZE);
                                first_err = Some(IoError::ShortWrite {
                                    page_id: chunk[failing_slot.min(n - 1)].id,
                                    wrote: run.done_bytes % PAGE_SIZE,
                                });
                            }
                        }
                    }
                }

                if first_err.is_none() && !worker.resubs.is_empty() {
                    let added = worker.resubs.len();
                    let mut resub_pos = 0usize;
                    while resub_pos < added {
                        let pushed_now = {
                            let UringWorker {
                                ring, runs, resubs, ..
                            } = worker;
                            let mut sq = ring.submission();
                            let mut count = 0usize;
                            while resub_pos < added && !sq.is_full() {
                                let run_idx = resubs[resub_pos];
                                resub_pos += 1;
                                let run = &runs[run_idx];
                                let done = run.done_bytes;
                                let rem = run.count * PAGE_SIZE - done;
                                let byte_off = run.start_slot * PAGE_SIZE + done;
                                assert!(
                                    byte_off + rem <= pool_bytes,
                                    "io_uring write resubmission out of fixed pool bounds"
                                );
                                // SAFETY: derived from the single pre-submission `pool_base` raw
                                // pointer (`byte_off + rem <= pool_bytes`), aligned to `dio_align`,
                                // without reborrowing `worker.pool` while writes are in flight.
                                let ptr = unsafe { pool_base.cast::<u8>().add(byte_off) };
                                let sqe = build_write_sqe(
                                    use_fixed_fd,
                                    use_fixed_buf,
                                    raw_fd,
                                    ptr,
                                    rem as u32,
                                    run.start_offset + done as u64,
                                    run_idx as u64,
                                );
                                unsafe {
                                    sq.push(&sqe).expect("SQ not full");
                                }
                                count += 1;
                            }
                            count
                        };
                        queued_sqes += pushed_now;
                        if resub_pos < added {
                            match submit_and_wait_retry(&mut worker.ring, 0, &self.telemetry, true)
                            {
                                Ok(submitted) => {
                                    let newly_accepted = submitted.min(queued_sqes);
                                    queued_sqes -= newly_accepted;
                                    accepted_in_flight += newly_accepted;
                                }
                                Err(e) => {
                                    worker.retire_and_drain(accepted_in_flight, queued_sqes);
                                    return Err(e);
                                }
                            }
                        }
                    }
                    self.telemetry
                        .uring_sqes_submitted
                        .fetch_add(added as u64, Ordering::Relaxed);
                    if use_fixed_buf {
                        self.telemetry
                            .uring_fixed_sqes
                            .fetch_add(added as u64, Ordering::Relaxed);
                    }
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }

            // Advisory buffered writeback initiation over completed ordinary runs so NVMe
            // flushing overlaps with subsequent page copies; Barrier 1 `sync_data()` remains
            // mandatory before any RootPage write.
            if writeback.enabled {
                for run in &worker.runs {
                    writeback.record_completed_run(
                        raw_fd,
                        run.start_offset,
                        (run.count * PAGE_SIZE) as u64,
                        &self.telemetry,
                    )?;
                }
            }
        }
        writeback.finish(raw_fd, &self.telemetry)?;
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        let start = Instant::now();
        if self.metadata_dirty.swap(false, Ordering::AcqRel) {
            if let Err(err) = self.file.sync_all() {
                self.metadata_dirty.store(true, Ordering::Release);
                return Err(err.into());
            }
        } else {
            self.file.sync_data()?;
        }
        let elapsed = start.elapsed().as_nanos() as u64;
        self.telemetry.sync_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .sync_total_ns
            .fetch_add(elapsed, Ordering::Relaxed);
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        if target <= self.logical_len.load(Ordering::Acquire) {
            return Ok(());
        }
        let _mut_guard = self.inflight.begin_mutation();
        let prev = self.logical_len.load(Ordering::Acquire);
        ensure_file_len_preallocated(
            &self.file,
            target,
            &self.logical_len,
            &self.prealloc_len,
            &self.len_lock,
        )?;
        if target > prev {
            self.metadata_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let _guard = self.len_lock.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.file.metadata()?.len();
        if cur > target {
            let _mut_guard = self.inflight.begin_mutation();
            self.file.set_len(target)?;
            self.logical_len.store(target, Ordering::Release);
            self.prealloc_len.store(target, Ordering::Relaxed);
            self.metadata_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        Ok(self.file.metadata()?.len())
    }

    #[inline]
    fn instance_id(&self) -> u64 {
        self.instance_id
    }

    fn uses_direct_io(&self) -> bool {
        self.direct_io
    }

    fn buffered_point_reads(&self) -> Option<(u64, u64)> {
        (!self.direct_io).then(|| self.telemetry.buffered_points())
    }

    fn stats(&self) -> IoStatsSnapshot {
        self.telemetry.snapshot()
    }

    fn reset_stats(&self) {
        self.telemetry.reset();
    }

    fn attach_frame_pool(&self, pool: Arc<PageFramePool>) {
        self.frame_pool.store(Some(pool));
    }

    fn detach_frame_pool(&self) {
        self.frame_pool.store(None);
    }

    fn backing_path(&self) -> Option<&Path> {
        Some(&self.path)
    }

    fn current_backing_path(&self) -> Option<PathBuf> {
        Some(
            self.relocated_path
                .load()
                .as_deref()
                .cloned()
                .unwrap_or_else(|| self.path.clone()),
        )
    }

    fn supports_backing_path_update(&self) -> bool {
        true
    }

    fn set_backing_path(&self, path: PathBuf) {
        self.relocated_path.store(Some(Arc::new(path)));
    }

    fn backing_file_id(&self) -> Option<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        self.file.metadata().ok().map(|m| (m.dev(), m.ino()))
    }
}

/// Clear only the single lowest CPU ID present in `set` when at least 2 CPUs are set.
/// Returns `Some(cleared_cpu)` if a CPU was cleared, or `None` if `< 2` CPUs are set.
#[allow(unsafe_code)]
fn clear_lowest_cpu_in_mask(set: &mut libc::cpu_set_t) -> Option<usize> {
    // SAFETY: `set` is a valid initialized `libc::cpu_set_t`.
    if unsafe { libc::CPU_COUNT(set) } < 2 {
        return None;
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    for cpu in 0..max_cpus {
        // SAFETY: `cpu < size_of::<cpu_set_t>() * 8`, strictly within `cpuset.bits`.
        if unsafe { libc::CPU_ISSET(cpu, set) } {
            // SAFETY: `cpu < size_of::<cpu_set_t>() * 8`; `CPU_COUNT(set) >= 2` guarantees
            // at least 1 runnable CPU remains set.
            unsafe { libc::CPU_CLR(cpu, set) };
            return Some(cpu);
        }
    }
    None
}

#[allow(unsafe_code)]
fn lower_background_thread_priority_and_yield_core0_inner() -> (bool, Option<usize>, bool) {
    // SAFETY: On Linux, `setpriority(PRIO_PROCESS, 0, 19)` sets the calling thread's nice value
    // to +19 (lowest normal-class priority). No pointers or memory safety invariants are involved.
    let prio_ok = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) } == 0;

    // SAFETY: `libc::cpu_set_t` is plain POD bitmask storage; all-zero initialization is valid
    // before passing its exact byte size to `sched_getaffinity(0, ...)`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::cpu_set_t>();
    // SAFETY: `set` is a valid aligned `cpu_set_t` with exact byte length `size`; `pid == 0`
    // targets only the calling thread.
    if unsafe { libc::sched_getaffinity(0, size, &mut set) } == 0
        && let Some(cleared) = clear_lowest_cpu_in_mask(&mut set)
    {
        // SAFETY: `set` is a valid non-empty `cpu_set_t` of byte length `size`.
        let aff_ok = unsafe { libc::sched_setaffinity(0, size, &set) } == 0;
        return (prio_ok, Some(cleared), aff_ok);
    }
    (prio_ok, None, false)
}

/// Milestone 55: Best-effort lowering of the calling background worker thread's CPU scheduling
/// priority (`nice +19`, matching RocksDB's `LowerThreadPoolCPUPriority`) and removal of ONLY the
/// lowest CPU ID from its affinity mask when at least 2 CPUs are available, so background
/// checkpointing (`ethrexdb-ckpt`) never preempts Core-0 block execution.
///
/// Silently ignores `EPERM`/`EINVAL` in restricted containers, sandboxes, or >1024-CPU hosts.
pub(crate) fn lower_background_thread_priority_and_yield_core0() {
    let _ = lower_background_thread_priority_and_yield_core0_inner();
}

#[cfg(test)]
mod priority_tests {
    use super::{clear_lowest_cpu_in_mask, lower_background_thread_priority_and_yield_core0_inner};

    #[test]
    #[allow(unsafe_code)]
    fn mask_selection_handles_single_sparse_and_high_cpu_ids() {
        // Single CPU: untouched.
        let mut single: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe { libc::CPU_SET(7, &mut single) };
        assert_eq!(clear_lowest_cpu_in_mask(&mut single), None);
        assert!(unsafe { libc::CPU_ISSET(7, &single) });

        // High CPU IDs (> 128, catching musl CPU_SETSIZE=128 vs 1024-bit cpu_set_t).
        let mut high: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_SET(130, &mut high);
            libc::CPU_SET(200, &mut high);
        }
        assert_eq!(clear_lowest_cpu_in_mask(&mut high), Some(130));
        assert!(!unsafe { libc::CPU_ISSET(130, &high) });
        assert!(unsafe { libc::CPU_ISSET(200, &high) });
        assert_eq!(unsafe { libc::CPU_COUNT(&high) }, 1);
    }

    #[test]
    #[allow(unsafe_code)]
    fn background_thread_lowers_nice_and_yields_lowest_cpu() {
        let handle = std::thread::spawn(|| {
            let mut before: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of::<libc::cpu_set_t>();
            let max_cpus = size * 8;
            let got_before = unsafe { libc::sched_getaffinity(0, size, &mut before) } == 0;
            let before_count = if got_before {
                unsafe { libc::CPU_COUNT(&before) }
            } else {
                0
            };
            let lowest_before = if got_before && before_count >= 2 {
                (0..max_cpus).find(|&cpu| unsafe { libc::CPU_ISSET(cpu, &before) })
            } else {
                None
            };

            let (prio_ok, cleared, aff_ok) =
                lower_background_thread_priority_and_yield_core0_inner();

            if prio_ok {
                let prio = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
                assert_eq!(prio, 19, "expected background thread nice value == 19");
            }

            if let Some(low_cpu) = lowest_before {
                assert_eq!(cleared, Some(low_cpu));
                if aff_ok {
                    let mut after: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                    assert_eq!(unsafe { libc::sched_getaffinity(0, size, &mut after) }, 0);
                    assert!(
                        !unsafe { libc::CPU_ISSET(low_cpu, &after) },
                        "lowest CPU {low_cpu} should be cleared from background thread affinity"
                    );
                    assert_eq!(
                        unsafe { libc::CPU_COUNT(&after) },
                        before_count - 1,
                        "only the single lowest CPU should be removed"
                    );
                }
            }
        });
        handle.join().unwrap();
    }

    #[test]
    #[allow(unsafe_code)]
    fn retire_and_drain_accounts_for_both_accepted_and_queued_data_sqes() {
        use super::{UringWorker, build_read_sqe};
        use crate::page::PAGE_SIZE;
        use std::os::fd::AsRawFd;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("retire_drain.dat");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.set_len((4 * PAGE_SIZE) as u64).unwrap();
        let raw_fd = file.as_raw_fd();

        // 1. accepted == 0, queued == 1: must mark retired without submitting the queued SQE.
        {
            let mut w = UringWorker::new(64, raw_fd, None).unwrap();
            let base = w.pool.as_mut().unwrap().as_mut_ptr();
            let sqe = build_read_sqe(
                w.use_fixed_fd,
                w.use_fixed_buf,
                raw_fd,
                base.cast::<u8>(),
                PAGE_SIZE as u32,
                0,
                0,
            );
            unsafe {
                w.ring.submission().push(&sqe).unwrap();
            }
            w.retire_and_drain(0, 1);
            assert!(w.retired);
            assert_eq!(w.unreaped_inflight, 0);
            assert!(w.pool.is_some());
            assert_eq!(
                w.ring.submission().len(),
                1,
                "queued SQE must remain unsubmitted when accepted_in_flight == 0"
            );
        }

        // 2. accepted == 1, queued == 1: submit 1 SQE without waiting, push a 2nd unsubmitted
        //    SQE, then call `retire_and_drain(1, 1)` — BOTH must be accounted for and reaped!
        {
            let mut w = UringWorker::new(64, raw_fd, None).unwrap();
            let base = w.pool.as_mut().unwrap().as_mut_ptr();
            let sqe0 = build_read_sqe(
                w.use_fixed_fd,
                w.use_fixed_buf,
                raw_fd,
                base.cast::<u8>(),
                PAGE_SIZE as u32,
                0,
                0,
            );
            unsafe {
                w.ring.submission().push(&sqe0).unwrap();
            }
            let submitted = w.ring.submit().unwrap();
            assert_eq!(submitted, 1);

            let sqe1 = build_read_sqe(
                w.use_fixed_fd,
                w.use_fixed_buf,
                raw_fd,
                unsafe { base.cast::<u8>().add(PAGE_SIZE) },
                PAGE_SIZE as u32,
                PAGE_SIZE as u64,
                1,
            );
            unsafe {
                w.ring.submission().push(&sqe1).unwrap();
            }

            w.retire_and_drain(1, 1);
            assert!(w.retired);
            assert_eq!(
                w.unreaped_inflight, 0,
                "both accepted and newly-submitted queued data SQEs must be drained"
            );
            assert!(w.pool.is_some());
            // Verify zero unconsumed data CQEs remain on the ring.
            let mut cq = w.ring.completion();
            cq.sync();
            let leftover_data = cq.filter(|cqe| cqe.user_data() != u64::MAX).count();
            assert_eq!(leftover_data, 0, "no unreaped data CQEs may remain");
        }
    }
}
