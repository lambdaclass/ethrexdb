use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{self, ThreadId};
use std::time::Instant;

use arc_swap::ArcSwapOption;
use io_uring::{IoUring, opcode, squeue, types};
use rustix::fs::{AtFlags, OFlags, StatxFlags, statx};

use crate::cache::PageFramePool;
use crate::io::posix::{ensure_file_len_preallocated, lock_exclusive, sync_parent_dir};
use crate::io::{
    IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch, WritePage, next_instance_id,
    page_offset,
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

/// Maximum contiguous ascending pages merged into a single `ReadFixed`/`WriteFixed` SQE (128 KiB).
const MAX_COALESCE_PAGES: usize = 32;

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
}

#[inline]
fn current_thread_slot() -> Option<usize> {
    CURRENT_THREAD_SLOT.with(|cell| cell.borrow().0)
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
        let mut pool: Box<[DmaPage]> = unsafe {
            Box::<[DmaPage]>::new_zeroed_slice(depth as usize).assume_init()
        };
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

    /// Retire this worker on a fatal `io_uring_enter` error, draining ONLY ops already accepted
    /// by the kernel (`accepted_in_flight`). Never spins infinitely on unaccepted SQEs.
    #[allow(unsafe_code)]
    fn retire_and_drain(&mut self, mut accepted_in_flight: usize) {
        self.retired = true;
        if accepted_in_flight == 0 {
            return;
        }
        // Best-effort cancel-all + bounded reap of accepted requests.
        {
            let cancel_sqe = opcode::AsyncCancel2::new(types::CancelBuilder::any())
                .build()
                .user_data(u64::MAX);
            // SAFETY: AsyncCancel2 holds no user buffer pointers.
            let mut sq = self.ring.submission();
            let _ = unsafe { sq.push(&cancel_sqe) };
        }
        let mut attempts = 0usize;
        while accepted_in_flight > 0 && attempts < MAX_DRAIN_ATTEMPTS {
            attempts += 1;
            match self.ring.submit_and_wait(1) {
                Ok(_) => {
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
        self.unreaped_inflight = accepted_in_flight;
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

/// Guard abstracting over dedicated per-thread fast slots vs overflow workers.
enum WorkerLease<'a> {
    Fast(MutexGuard<'a, Option<UringWorker>>),
    Overflow(MutexGuard<'a, UringWorker>),
}

impl WorkerLease<'_> {
    #[inline]
    fn get_mut(&mut self) -> &mut UringWorker {
        match self {
            Self::Fast(g) => g.as_mut().expect("initialized fast worker"),
            Self::Overflow(g) => g,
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
    metadata_dirty: AtomicBool,
    instance_id: u64,
    telemetry: IoTelemetry,
    frame_pool: ArcSwapOption<PageFramePool>,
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
        let path = path.as_ref();
        let file = open_uring_file(path, false, direct_io)?;
        lock_exclusive(&file)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        Self::from_file(
            file,
            path.to_path_buf(),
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
        let path = path.as_ref();
        let file = open_uring_file_readonly(path, direct_io)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        Self::from_file(
            file,
            path.to_path_buf(),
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
        let path = path.as_ref();
        let file = open_uring_file(path, true, direct_io)?;
        lock_exclusive(&file)?;
        let dio_align = if direct_io {
            verify_direct_alignment(&file)?
        } else {
            verify_buffered_alignment(&file)?
        };
        sync_parent_dir(path)?;
        Self::from_file(
            file,
            path.to_path_buf(),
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
            metadata_dirty: AtomicBool::new(true),
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
        })
    }

    fn acquire_worker(&self) -> Result<WorkerLease<'_>, IoError> {
        let raw_fd = self.file.as_raw_fd();
        if let Some(slot) = current_thread_slot() {
            let tid = thread::current().id();
            let mut guard = self.fast_slots[slot].lock().unwrap();
            let needs_init = match guard.as_ref() {
                Some(w) => w.retired || w.owner != Some(tid),
                None => true,
            };
            if needs_init {
                *guard = Some(UringWorker::new(self.queue_depth, raw_fd, Some(tid))?);
            }
            return Ok(WorkerLease::Fast(guard));
        }

        let idx = self.next_overflow.fetch_add(1, Ordering::Relaxed) % self.overflow_workers.len();
        let mut guard = self.overflow_workers[idx].lock().unwrap();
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

impl PageStore for IoUringDirectStore {
    #[allow(unsafe_code)]
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.telemetry.read_calls.inc();
        self.telemetry.read_pages_requested.add(ids.len() as u64);

        if ids.is_empty() {
            return Ok(ReadBatch {
                outcomes: Vec::new(),
            });
        }

        let frame_pool_guard = self.frame_pool.load();
        let frame_pool = frame_pool_guard.as_deref();

        // Warm 1-page buffered fast path: direct `pread` skips `io_uring_enter`, fixed-buffer
        // memcpy, and lazy per-thread ring setup while keeping batched `io_uring` `ReadFixed`
        // for all multi-page (`len >= 2`) and `O_DIRECT` reads.
        if !self.direct_io && ids.len() == 1 {
            let pid = ids[0];
            let outcome = match page_offset(pid) {
                Err(e) => Err(e),
                Ok(off) => {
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
            };
            return Ok(ReadBatch {
                outcomes: vec![outcome],
            });
        }

        // Milestone 58-C4: Zero-intermediate-`Vec`-alloc single-page `O_DIRECT` fast path!
        // Uses slot 0 of the worker's registered DMA slab directly without allocating
        // `chunk_outcomes`, `all_outcomes`, or populating `runs`/`resubs`/`split_runs`.
        if self.direct_io && ids.len() == 1 {
            let pid = ids[0];
            let start_offset = match page_offset(pid) {
                Ok(off) => off,
                Err(e) => {
                    return Ok(ReadBatch {
                        outcomes: vec![Err(e)],
                    });
                }
            };
            let raw_fd = self.file.as_raw_fd();
            let mut lease = self.acquire_worker()?;
            let worker = lease.get_mut();
            let dio_align = self.dio_align;
            let use_fixed_fd = worker.use_fixed_fd;
            let use_fixed_buf = worker.use_fixed_buf;

            let mut done_bytes = 0usize;
            let mut unaligned_retries = 0u8;
            let mut first_submit = true;
            let outcome: Result<Arc<AlignedPage>, IoError> = loop {
                {
                    let UringWorker { ring, pool, .. } = worker;
                    let pool_slice = pool.as_mut().expect("active worker owns pool");
                    assert!(
                        !pool_slice.is_empty() && done_bytes < PAGE_SIZE,
                        "io_uring 1-page direct read out of fixed pool bounds"
                    );
                    // SAFETY: pointer is derived from slot 0 of `pool_slice` (within registered
                    // buffer 0) with `done_bytes < PAGE_SIZE` and remaining length
                    // `PAGE_SIZE - done_bytes`, staying pinned until its CQE is reaped or leaked
                    // via `worker.retire_and_drain` on fatal error.
                    let ptr = unsafe { pool_slice.as_mut_ptr().cast::<u8>().add(done_bytes) };
                    let sqe = build_read_sqe(
                        use_fixed_fd,
                        use_fixed_buf,
                        raw_fd,
                        ptr,
                        (PAGE_SIZE - done_bytes) as u32,
                        start_offset + done_bytes as u64,
                        0,
                    );
                    let mut sq = ring.submission();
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
                    match submit_and_wait_retry(
                        &mut worker.ring,
                        1,
                        &self.telemetry,
                        !first_submit,
                    ) {
                        Ok(submitted) => {
                            let newly_accepted = submitted.min(queued_sqes);
                            queued_sqes -= newly_accepted;
                            accepted_in_flight += newly_accepted;
                        }
                        Err(e) => {
                            worker.retire_and_drain(accepted_in_flight);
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
                        let pool_slice = worker.pool.as_ref().expect("active worker owns pool");
                        let page = materialize_page_from_slab(&pool_slice[0], frame_pool);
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
            return Ok(ReadBatch {
                outcomes: vec![outcome],
            });
        }

        let raw_fd = self.file.as_raw_fd();
        let mut lease = self.acquire_worker()?;
        let worker = lease.get_mut();
        let cap = worker.capacity();
        let dio_align = self.dio_align;
        let use_fixed_fd = worker.use_fixed_fd;
        let use_fixed_buf = worker.use_fixed_buf;
        let mut all_outcomes: Vec<Result<Arc<AlignedPage>, IoError>> =
            Vec::with_capacity(ids.len());

        for chunk in ids.chunks(cap) {
            let n = chunk.len();
            let mut chunk_outcomes: Vec<Option<Result<Arc<AlignedPage>, IoError>>> =
                (0..n).map(|_| None).collect();

            // Coalesce strictly ascending contiguous page runs (up to 128 KiB) into single SQEs.
            // Reverse or scattered runs remain 1 page per SQE, preserving exact per-page order.
            worker.runs.clear();
            let mut slot = 0usize;
            while slot < n {
                match page_offset(chunk[slot]) {
                    Err(e) => {
                        chunk_outcomes[slot] = Some(Err(e));
                        slot += 1;
                    }
                    Ok(start_offset) => {
                        let mut count = 1usize;
                        while slot + count < n && count < MAX_COALESCE_PAGES {
                            let prev = chunk[slot + count - 1];
                            let next = chunk[slot + count];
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
                }
            }

            let mut queued_sqes = 0usize;
            let mut accepted_in_flight = 0usize;

            // 1. Enqueue all READ / ReadFixed SQEs for this chunk.
            if !worker.runs.is_empty() {
                let UringWorker {
                    ring, pool, runs, ..
                } = worker;
                let pool_slice = pool.as_mut().expect("active worker owns pool");
                let mut sq = ring.submission();
                for (run_idx, run) in runs.iter().enumerate() {
                    let byte_off = run.start_slot * PAGE_SIZE;
                    let len = run.count * PAGE_SIZE;
                    assert!(
                        byte_off + len <= pool_slice.len() * PAGE_SIZE,
                        "io_uring read run out of fixed pool bounds"
                    );
                    // SAFETY: pointer is derived from the full contiguous `pool_slice` allocation
                    // (preserving full-pool provenance across coalesced multi-page runs!) and stays
                    // pinned within registered buffer 0 until its CQE is reaped or leaked.
                    let ptr = unsafe { pool_slice.as_mut_ptr().cast::<u8>().add(byte_off) };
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

                // 2. Single `io_uring_enter` to submit and wait for all pending reads.
                let mut first_submit = true;
                let mut fatal_err: Option<IoError> = None;
                while queued_sqes + accepted_in_flight > 0 {
                    let want = queued_sqes + accepted_in_flight;
                    match submit_and_wait_retry(
                        &mut worker.ring,
                        want,
                        &self.telemetry,
                        !first_submit,
                    ) {
                        Ok(submitted) => {
                            let newly_accepted = submitted.min(queued_sqes);
                            queued_sqes -= newly_accepted;
                            accepted_in_flight += newly_accepted;
                        }
                        Err(e) => {
                            worker.retire_and_drain(accepted_in_flight);
                            fatal_err = Some(e);
                            break;
                        }
                    }
                    first_submit = false;

                    worker.resubs.clear();
                    worker.split_runs.clear();
                    {
                        let UringWorker {
                            ring,
                            pool,
                            runs,
                            resubs,
                            split_runs,
                            ..
                        } = worker;
                        let pool_slice = pool.as_mut().expect("active worker owns pool");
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
                                } else if run.count > 1 {
                                    // Split failed multi-page run into 1-page runs for exact
                                    // per-page error isolation.
                                    for k in 0..run.count {
                                        let s = run.start_slot + k;
                                        if chunk_outcomes[s].is_none() {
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
                                } else {
                                    chunk_outcomes[run.start_slot] =
                                        Some(Err(IoError::Os(io::Error::from_raw_os_error(errno))));
                                }
                            } else if res == 0 {
                                if run.count > 1 {
                                    let full_pages = run.done_bytes / PAGE_SIZE;
                                    for k in 0..full_pages {
                                        let s = run.start_slot + k;
                                        if chunk_outcomes[s].is_none() {
                                            chunk_outcomes[s] = Some(Ok(
                                                materialize_page_from_slab(
                                                    &pool_slice[s],
                                                    frame_pool,
                                                ),
                                            ));
                                            self.telemetry.read_pages_completed.inc();
                                            self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                                        }
                                    }
                                    for k in full_pages..run.count {
                                        let s = run.start_slot + k;
                                        if chunk_outcomes[s].is_none() {
                                            let got = if k == full_pages {
                                                run.done_bytes % PAGE_SIZE
                                            } else {
                                                0
                                            };
                                            chunk_outcomes[s] =
                                                Some(Err(IoError::UnexpectedEof {
                                                    page_id: chunk[s],
                                                    got,
                                                }));
                                        }
                                    }
                                } else {
                                    chunk_outcomes[run.start_slot] =
                                        Some(Err(IoError::UnexpectedEof {
                                            page_id: chunk[run.start_slot],
                                            got: run.done_bytes,
                                        }));
                                }
                            } else {
                                run.done_bytes += res as usize;
                                if run.done_bytes >= target_bytes {
                                    for k in 0..run.count {
                                        let s = run.start_slot + k;
                                        if chunk_outcomes[s].is_none() {
                                            chunk_outcomes[s] = Some(Ok(
                                                materialize_page_from_slab(
                                                    &pool_slice[s],
                                                    frame_pool,
                                                ),
                                            ));
                                        }
                                    }
                                    self.telemetry
                                        .read_pages_completed
                                        .add(run.count as u64);
                                    self.telemetry.read_bytes.add(target_bytes as u64);
                                } else if !run.done_bytes.is_multiple_of(dio_align) {
                                    if run.unaligned_retries >= 1 {
                                        let full_pages = run.done_bytes / PAGE_SIZE;
                                        for k in 0..full_pages {
                                            let s = run.start_slot + k;
                                            if chunk_outcomes[s].is_none() {
                                                chunk_outcomes[s] = Some(Ok(
                                                    materialize_page_from_slab(
                                                        &pool_slice[s],
                                                        frame_pool,
                                                    ),
                                                ));
                                                self.telemetry.read_pages_completed.inc();
                                                self.telemetry.read_bytes.add(PAGE_SIZE as u64);
                                            }
                                        }
                                        for k in full_pages..run.count {
                                            let s = run.start_slot + k;
                                            if chunk_outcomes[s].is_none() {
                                                let got = if k == full_pages {
                                                    run.done_bytes % PAGE_SIZE
                                                } else {
                                                    0
                                                };
                                                chunk_outcomes[s] =
                                                    Some(Err(IoError::UnexpectedEof {
                                                        page_id: chunk[s],
                                                        got,
                                                    }));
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

                    // Append any split runs to `worker.runs` and enqueue them alongside `resubs`.
                    if !worker.split_runs.is_empty() {
                        let UringWorker {
                            runs,
                            resubs,
                            split_runs,
                            ..
                        } = worker;
                        for sr in split_runs.drain(..) {
                            let idx = runs.len();
                            runs.push(sr);
                            resubs.push(idx);
                        }
                    }

                    if !worker.resubs.is_empty() {
                        let added = worker.resubs.len();
                        let mut resub_pos = 0usize;
                        while resub_pos < added {
                            let pushed_now = {
                                let UringWorker {
                                    ring,
                                    pool,
                                    runs,
                                    resubs,
                                    ..
                                } = worker;
                                let pool_slice = pool.as_mut().expect("active worker owns pool");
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
                                        byte_off + rem <= pool_slice.len() * PAGE_SIZE,
                                        "io_uring read resubmission out of fixed pool bounds"
                                    );
                                    // SAFETY: pointer is derived from the full contiguous
                                    // `pool_slice` allocation (`byte_off + rem <= pool bytes`),
                                    // aligned to `dio_align`, and stays pinned in buffer 0.
                                    let ptr =
                                        unsafe { pool_slice.as_mut_ptr().cast::<u8>().add(byte_off) };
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
                            queued_sqes += pushed_now;
                            if resub_pos < added {
                                // Flush full SQ cleanly before enqueueing remaining split runs.
                                match submit_and_wait_retry(
                                    &mut worker.ring,
                                    0,
                                    &self.telemetry,
                                    true,
                                ) {
                                    Ok(submitted) => {
                                        let newly_accepted = submitted.min(queued_sqes);
                                        queued_sqes -= newly_accepted;
                                        accepted_in_flight += newly_accepted;
                                    }
                                    Err(e) => {
                                        worker.retire_and_drain(accepted_in_flight);
                                        fatal_err = Some(e);
                                        break;
                                    }
                                }
                            }
                        }
                        if fatal_err.is_some() {
                            break;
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

                if let Some(err) = fatal_err {
                    for out in chunk_outcomes {
                        all_outcomes.push(out.unwrap_or_else(|| Err(err.clone_kind())));
                    }
                    while all_outcomes.len() < ids.len() {
                        all_outcomes.push(Err(err.clone_kind()));
                    }
                    return Ok(ReadBatch {
                        outcomes: all_outcomes,
                    });
                }
            }

            for out in chunk_outcomes {
                all_outcomes.push(out.expect("every slot resolved"));
            }
        }

        Ok(ReadBatch {
            outcomes: all_outcomes,
        })
    }

    #[allow(unsafe_code)]
    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        if pages.is_empty() {
            return Ok(());
        }
        self.telemetry.write_calls.fetch_add(1, Ordering::Relaxed);

        let raw_fd = self.file.as_raw_fd();
        let mut lease = self.acquire_worker()?;
        let worker = lease.get_mut();
        let cap = worker.capacity();
        let dio_align = self.dio_align;
        let use_fixed_fd = worker.use_fixed_fd;
        let use_fixed_buf = worker.use_fixed_buf;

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

            // Coalesce ascending contiguous runs (up to 128 KiB) — turns bulk/checkpoint writes
            // of 512 sequential pages into just 16 `WriteFixed` SQEs in 1 enter!
            let mut slot = 0usize;
            while slot < n {
                let start_offset = page_offset(chunk[slot].id)?;
                let mut count = 1usize;
                while slot + count < n && count < MAX_COALESCE_PAGES {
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

            {
                let UringWorker {
                    ring, pool, runs, ..
                } = worker;
                let pool_slice = pool.as_mut().expect("active worker owns pool");
                let mut sq = ring.submission();
                for (run_idx, run) in runs.iter().enumerate() {
                    let byte_off = run.start_slot * PAGE_SIZE;
                    let len = run.count * PAGE_SIZE;
                    assert!(
                        byte_off + len <= pool_slice.len() * PAGE_SIZE,
                        "io_uring write run out of fixed pool bounds"
                    );
                    // SAFETY: pointer is derived from the full contiguous `pool_slice` allocation
                    // (preserving full-pool provenance across coalesced multi-page runs!) and stays
                    // pinned within registered buffer 0 until reaped or leaked.
                    let ptr = unsafe { pool_slice.as_ptr().cast::<u8>().add(byte_off) };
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
                match submit_and_wait_retry(
                    &mut worker.ring,
                    want,
                    &self.telemetry,
                    !first_submit,
                ) {
                    Ok(submitted) => {
                        let newly_accepted = submitted.min(queued_sqes);
                        queued_sqes -= newly_accepted;
                        accepted_in_flight += newly_accepted;
                    }
                    Err(e) => {
                        worker.retire_and_drain(accepted_in_flight);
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
                                ring,
                                pool,
                                runs,
                                resubs,
                                ..
                            } = worker;
                            let pool_slice = pool.as_mut().expect("active worker owns pool");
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
                                    byte_off + rem <= pool_slice.len() * PAGE_SIZE,
                                    "io_uring write resubmission out of fixed pool bounds"
                                );
                                // SAFETY: pointer is derived from full contiguous `pool_slice`
                                // (`byte_off + rem <= pool bytes`), aligned to `dio_align`, pinned.
                                let ptr =
                                    unsafe { pool_slice.as_ptr().cast::<u8>().add(byte_off) };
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
                            match submit_and_wait_retry(
                                &mut worker.ring,
                                0,
                                &self.telemetry,
                                true,
                            ) {
                                Ok(submitted) => {
                                    let newly_accepted = submitted.min(queued_sqes);
                                    queued_sqes -= newly_accepted;
                                    accepted_in_flight += newly_accepted;
                                }
                                Err(e) => {
                                    worker.retire_and_drain(accepted_in_flight);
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
        }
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
        let prev = self.logical_len.load(Ordering::Acquire);
        ensure_file_len_preallocated(&self.file, target, &self.logical_len, &self.prealloc_len)?;
        if target > prev {
            self.metadata_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let cur = self.file.metadata()?.len();
        if cur > target {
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
    use super::{
        clear_lowest_cpu_in_mask, lower_background_thread_priority_and_yield_core0_inner,
    };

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
}
