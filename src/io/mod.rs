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

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use crate::cache::{PageFramePool, StripedCounter};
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
    pub(crate) read_calls: StripedCounter,
    pub(crate) read_pages_requested: StripedCounter,
    pub(crate) read_pages_completed: StripedCounter,
    pub(crate) read_bytes: StripedCounter,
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
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStatsSnapshot {
    pub read_calls: u64,
    pub read_pages_requested: u64,
    pub read_pages_completed: u64,
    pub read_bytes: u64,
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
}

impl IoTelemetry {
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
        }
    }

    pub fn reset(&self) {
        self.read_calls.reset();
        self.read_pages_requested.reset();
        self.read_pages_completed.reset();
        self.read_bytes.reset();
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
    }
}

/// Storage backend contract per ARCHITECTURE.md §4.
pub trait PageStore: Send + Sync {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError>;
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
}
