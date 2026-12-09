use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use io_uring::{IoUring, opcode, types};
use rustix::fs::OFlags;

use crate::io::posix::{lock_exclusive, sync_parent_dir};
use crate::io::{
    IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch, WritePage, next_instance_id,
    page_offset,
};
use crate::page::{AlignedPage, PAGE_SIZE, PageId};

/// Minimum queue/pool depth so 256-slot lookups with distinct owners fit in 1 enter.
pub const DEFAULT_URING_QUEUE_DEPTH: usize = 512;

struct UringWorker {
    ring: IoUring,
    /// Fixed heap-allocated pool of 4,096-byte aligned page buffers whose addresses remain
    /// stable for the lifetime of the worker.
    pool: Box<[AlignedPage]>,
}

impl UringWorker {
    fn new(queue_depth: usize) -> Result<Self, IoError> {
        let depth = queue_depth.max(64).next_power_of_two().min(4096) as u32;
        let ring = IoUring::builder()
            .setup_cqsize(depth * 2)
            .build(depth)
            .map_err(|e| IoError::DirectIoUnsupported(format!("io_uring setup failed: {e}")))?;
        let pool = vec![AlignedPage::zeroed(); depth as usize].into_boxed_slice();
        Ok(Self { ring, pool })
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.pool.len()
    }
}

/// Linux `O_DIRECT` + `io_uring` batched cross-page `PageStore` per ARCHITECTURE.md §4.
///
/// Submits all `n` independent 4 KiB `READ` (or `WRITE`) SQEs in a chunk (up to queue depth)
/// in a single `io_uring_enter` (`submit_and_wait(n)`), eliminating per-page syscalls and
/// bypassing the OS page cache.
pub struct IoUringDirectStore {
    file: File,
    workers: Vec<Mutex<UringWorker>>,
    next_worker: AtomicUsize,
    instance_id: u64,
    telemetry: IoTelemetry,
}

impl IoUringDirectStore {
    /// Open an existing database file with `O_DIRECT`, exclusive `flock`, and verify
    /// 4 KiB direct-I/O support.
    pub fn open(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        let path = path.as_ref();
        let file = open_direct(path, false)?;
        lock_exclusive(&file)?;
        verify_direct_alignment(&file)?;
        Self::from_file(file, queue_depth, worker_count)
    }

    /// Create a brand-new database file with `O_DIRECT`, exclusive `flock`, and parent dir fsync.
    pub fn create_new(
        path: impl AsRef<Path>,
        queue_depth: usize,
        worker_count: usize,
    ) -> Result<Self, IoError> {
        let path = path.as_ref();
        let file = open_direct(path, true)?;
        lock_exclusive(&file)?;
        verify_direct_alignment(&file)?;
        sync_parent_dir(path)?;
        Self::from_file(file, queue_depth, worker_count)
    }

    fn from_file(file: File, queue_depth: usize, worker_count: usize) -> Result<Self, IoError> {
        let count = worker_count.max(1);
        let depth = queue_depth.max(64);
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            workers.push(Mutex::new(UringWorker::new(depth)?));
        }
        Ok(Self {
            file,
            workers,
            next_worker: AtomicUsize::new(0),
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        })
    }

    #[inline]
    fn acquire_worker(&self) -> std::sync::MutexGuard<'_, UringWorker> {
        let idx = self.next_worker.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        self.workers[idx].lock().unwrap()
    }
}

fn open_direct(path: &Path, create_new: bool) -> Result<File, IoError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create_new {
        opts.create_new(true);
    }
    opts.custom_flags(OFlags::DIRECT.bits() as i32);
    opts.open(path).map_err(|e| {
        if e.raw_os_error() == Some(22) {
            IoError::DirectIoUnsupported(format!(
                "filesystem at {} rejected O_DIRECT (EINVAL)",
                path.display()
            ))
        } else {
            IoError::Os(e)
        }
    })
}

fn verify_direct_alignment(file: &File) -> Result<(), IoError> {
    // Verify file length is a multiple of 4096 when already populated, and verify
    // AlignedPage alignment satisfies 4096-byte O_DIRECT buffer requirements.
    if std::mem::align_of::<AlignedPage>() < PAGE_SIZE {
        return Err(IoError::DirectIoUnsupported(
            "AlignedPage alignment < 4096".into(),
        ));
    }
    let meta = file.metadata()?;
    if meta.len() % (PAGE_SIZE as u64) != 0 {
        return Err(IoError::DirectIoUnsupported(format!(
            "file length {} is not a multiple of {PAGE_SIZE}",
            meta.len()
        )));
    }
    Ok(())
}

/// Submit `n` SQEs and wait for at least `want` completions, retrying `EINTR` safely.
fn submit_and_wait_retry(
    ring: &mut IoUring,
    want: usize,
    telemetry: &IoTelemetry,
    is_extra: bool,
) -> Result<(), IoError> {
    let mut extra = is_extra;
    loop {
        if extra {
            telemetry.uring_extra_enters.fetch_add(1, Ordering::Relaxed);
        }
        telemetry.uring_enters.fetch_add(1, Ordering::Relaxed);
        match ring.submit_and_wait(want) {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == ErrorKind::Interrupted => {
                extra = true;
                continue;
            }
            Err(e) => return Err(IoError::Os(e)),
        }
    }
}

impl PageStore for IoUringDirectStore {
    #[allow(unsafe_code)]
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.telemetry.read_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .read_pages_requested
            .fetch_add(ids.len() as u64, Ordering::Relaxed);

        if ids.is_empty() {
            return Ok(ReadBatch {
                outcomes: Vec::new(),
            });
        }

        let fd = types::Fd(self.file.as_raw_fd());
        let mut worker = self.acquire_worker();
        let cap = worker.capacity();
        let mut all_outcomes: Vec<Result<Box<AlignedPage>, IoError>> =
            Vec::with_capacity(ids.len());

        for chunk in ids.chunks(cap) {
            let n = chunk.len();
            let mut done_bytes = vec![0usize; n];
            let mut offsets = vec![0u64; n];
            let mut chunk_outcomes: Vec<Option<Result<Box<AlignedPage>, IoError>>> =
                (0..n).map(|_| None).collect();
            let mut in_flight = 0usize;

            // 1. Enqueue all valid independent READ SQEs for this chunk.
            {
                let UringWorker { ring, pool } = &mut *worker;
                let mut sq = ring.submission();
                for (slot, &page_id) in chunk.iter().enumerate() {
                    match page_offset(page_id) {
                        Ok(off) => {
                            offsets[slot] = off;
                            let ptr = pool[slot].0.as_mut_ptr();
                            let sqe = opcode::Read::new(fd, ptr, PAGE_SIZE as u32)
                                .offset(off)
                                .build()
                                .user_data(slot as u64);
                            // SAFETY: `pool[slot]` is a heap-pinned 4096-byte aligned buffer
                            // inside `worker.pool` that remains untouched and alive until
                            // its corresponding CQE is reaped below before returning.
                            unsafe {
                                sq.push(&sqe).expect("SQ capacity >= chunk len");
                            }
                            in_flight += 1;
                        }
                        Err(e) => {
                            chunk_outcomes[slot] = Some(Err(e));
                        }
                    }
                }
            }

            if in_flight > 0 {
                self.telemetry
                    .uring_sqes_submitted
                    .fetch_add(in_flight as u64, Ordering::Relaxed);

                // 2. Single `io_uring_enter` to submit and wait for all `in_flight` reads.
                let mut first_submit = true;
                while in_flight > 0 {
                    if let Err(e) = submit_and_wait_retry(
                        &mut worker.ring,
                        in_flight,
                        &self.telemetry,
                        !first_submit,
                    ) {
                        // Must reap any already-submitted ops before releasing buffers!
                        drain_remaining_cqes(&mut worker.ring, &mut in_flight);
                        return Err(e);
                    }
                    first_submit = false;

                    let mut resubs: Vec<usize> = Vec::new();
                    {
                        let UringWorker { ring, pool } = &mut *worker;
                        let mut cq = ring.completion();
                        for cqe in &mut cq {
                            let slot = cqe.user_data() as usize;
                            let res = cqe.result();
                            in_flight -= 1;

                            if res < 0 {
                                let errno = -res;
                                if errno == 4 || errno == 11 {
                                    // EINTR or EAGAIN: resubmit remaining read for this slot.
                                    resubs.push(slot);
                                } else {
                                    chunk_outcomes[slot] =
                                        Some(Err(IoError::Os(io::Error::from_raw_os_error(errno))));
                                }
                            } else if res == 0 {
                                chunk_outcomes[slot] = Some(Err(IoError::UnexpectedEof {
                                    page_id: chunk[slot],
                                    got: done_bytes[slot],
                                }));
                            } else {
                                done_bytes[slot] += res as usize;
                                if done_bytes[slot] >= PAGE_SIZE {
                                    let mut page = Box::new(AlignedPage::zeroed());
                                    page.0.copy_from_slice(&pool[slot].0);
                                    chunk_outcomes[slot] = Some(Ok(page));
                                    self.telemetry
                                        .read_pages_completed
                                        .fetch_add(1, Ordering::Relaxed);
                                    self.telemetry
                                        .read_bytes
                                        .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
                                } else {
                                    resubs.push(slot);
                                }
                            }
                        }
                    }

                    if !resubs.is_empty() {
                        let UringWorker { ring, pool } = &mut *worker;
                        let mut sq = ring.submission();
                        for slot in resubs {
                            let done = done_bytes[slot];
                            let rem = PAGE_SIZE - done;
                            // SAFETY: `done < PAGE_SIZE`, `pool[slot]` stays pinned until reaped.
                            let ptr = unsafe { pool[slot].0.as_mut_ptr().add(done) };
                            let sqe = opcode::Read::new(fd, ptr, rem as u32)
                                .offset(offsets[slot] + done as u64)
                                .build()
                                .user_data(slot as u64);
                            unsafe {
                                sq.push(&sqe).expect("SQ has room for resubmission");
                            }
                            in_flight += 1;
                        }
                        self.telemetry
                            .uring_sqes_submitted
                            .fetch_add(in_flight as u64, Ordering::Relaxed);
                    }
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

        let fd = types::Fd(self.file.as_raw_fd());
        let mut worker = self.acquire_worker();
        let cap = worker.capacity();

        for chunk in pages.chunks(cap) {
            let n = chunk.len();
            let mut offsets = vec![0u64; n];
            let mut done_bytes = vec![0usize; n];
            let mut in_flight = 0usize;
            let mut first_err: Option<IoError> = None;

            for (slot, wp) in chunk.iter().enumerate() {
                offsets[slot] = page_offset(wp.id)?;
                worker.pool[slot].0.copy_from_slice(&wp.data.0);
            }

            {
                let UringWorker { ring, pool } = &mut *worker;
                let mut sq = ring.submission();
                for (slot, &off) in offsets.iter().enumerate() {
                    let ptr = pool[slot].0.as_ptr();
                    let sqe = opcode::Write::new(fd, ptr, PAGE_SIZE as u32)
                        .offset(off)
                        .build()
                        .user_data(slot as u64);
                    // SAFETY: `pool[slot]` is 4096-aligned and pinned until reaped below.
                    unsafe {
                        sq.push(&sqe).expect("SQ capacity >= chunk len");
                    }
                    in_flight += 1;
                }
            }

            self.telemetry
                .uring_sqes_submitted
                .fetch_add(in_flight as u64, Ordering::Relaxed);

            let mut first_submit = true;
            while in_flight > 0 {
                if let Err(e) = submit_and_wait_retry(
                    &mut worker.ring,
                    in_flight,
                    &self.telemetry,
                    !first_submit,
                ) {
                    drain_remaining_cqes(&mut worker.ring, &mut in_flight);
                    return Err(e);
                }
                first_submit = false;

                let mut resubs: Vec<usize> = Vec::new();
                {
                    let mut cq = worker.ring.completion();
                    for cqe in &mut cq {
                        let slot = cqe.user_data() as usize;
                        let res = cqe.result();
                        in_flight -= 1;

                        if res < 0 {
                            let errno = -res;
                            if errno == 4 || errno == 11 {
                                resubs.push(slot);
                            } else if first_err.is_none() {
                                first_err = Some(if errno == 28 {
                                    IoError::NoSpace
                                } else {
                                    IoError::Os(io::Error::from_raw_os_error(errno))
                                });
                            }
                        } else if res == 0 {
                            if first_err.is_none() {
                                first_err = Some(IoError::ShortWrite {
                                    page_id: chunk[slot].id,
                                    wrote: done_bytes[slot],
                                });
                            }
                        } else {
                            done_bytes[slot] += res as usize;
                            if done_bytes[slot] >= PAGE_SIZE {
                                self.telemetry.write_pages.fetch_add(1, Ordering::Relaxed);
                                self.telemetry
                                    .write_bytes
                                    .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
                            } else {
                                resubs.push(slot);
                            }
                        }
                    }
                }

                if first_err.is_none() && !resubs.is_empty() {
                    let UringWorker { ring, pool } = &mut *worker;
                    let mut sq = ring.submission();
                    for slot in resubs {
                        let done = done_bytes[slot];
                        let rem = PAGE_SIZE - done;
                        // SAFETY: `done < PAGE_SIZE`, `pool[slot]` stays pinned until reaped.
                        let ptr = unsafe { pool[slot].0.as_ptr().add(done) };
                        let sqe = opcode::Write::new(fd, ptr, rem as u32)
                            .offset(offsets[slot] + done as u64)
                            .build()
                            .user_data(slot as u64);
                        unsafe {
                            sq.push(&sqe).expect("SQ has room for write resubmission");
                        }
                        in_flight += 1;
                    }
                    self.telemetry
                        .uring_sqes_submitted
                        .fetch_add(in_flight as u64, Ordering::Relaxed);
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
        self.file.sync_data()?;
        let elapsed = start.elapsed().as_nanos() as u64;
        self.telemetry.sync_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .sync_total_ns
            .fetch_add(elapsed, Ordering::Relaxed);
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let cur = self.file.metadata()?.len();
        if cur < target {
            self.file.set_len(target)?;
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
}

/// Reap all remaining in-flight CQEs on error so kernel never accesses freed buffers.
fn drain_remaining_cqes(ring: &mut IoUring, in_flight: &mut usize) {
    while *in_flight > 0 {
        let _ = ring.submit_and_wait(*in_flight);
        let mut cq = ring.completion();
        for _ in &mut cq {
            *in_flight = in_flight.saturating_sub(1);
        }
    }
}
