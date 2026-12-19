#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, mpsc};
use std::time::Instant;

use arc_swap::ArcSwapOption;
#[cfg(target_os = "linux")]
use rustix::fs::{FallocateFlags, fallocate};
use rustix::fs::{FlockOperation, flock};

use crate::cache::PageFramePool;

use crate::io::{
    IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch, WritePage, next_instance_id,
    page_offset,
};
use crate::page::{AlignedPage, PAGE_SIZE, PageId};

/// Portable POSIX positional-I/O backend using `pread`/`pwrite` and exclusive `flock`.
pub struct PosixFileStore {
    file: Arc<File>,
    path: PathBuf,
    relocated_path: ArcSwapOption<PathBuf>,
    instance_id: u64,
    logical_len: AtomicU64,
    prealloc_len: AtomicU64,
    len_lock: Mutex<()>,
    telemetry: IoTelemetry,
    frame_pool: ArcSwapOption<PageFramePool>,
}

impl PosixFileStore {
    /// Create a brand-new database file exclusively (fails if it already exists)
    /// and synchronize the parent directory.
    pub fn create_new(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        lock_exclusive(&file)?;
        sync_parent_dir(&path)?;
        Ok(Self {
            file: Arc::new(file),
            path,
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(0),
            prealloc_len: AtomicU64::new(0),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        })
    }

    /// Create a brand-new database file at a private `staging_path` under exclusive `flock`,
    /// recording `final_path` as its logical backing path so the caller can atomically publish
    /// `staging_path -> final_path` without ever releasing the exclusive file lock.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    pub(crate) fn create_new_staged(
        staging_path: &Path,
        final_path: PathBuf,
    ) -> Result<Self, IoError> {
        let staging_path = crate::delta_run::anchor_sidecar_base_path(staging_path);
        let final_path = crate::delta_run::anchor_sidecar_base_path(&final_path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&staging_path)?;
        // Never unlink before acquiring the exclusive lock.
        lock_exclusive(&file)?;
        if let Err(err) = sync_parent_dir(&staging_path) {
            drop(file);
            let _ = std::fs::remove_file(&staging_path);
            return Err(err);
        }
        Ok(Self {
            file: Arc::new(file),
            path: final_path,
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(0),
            prealloc_len: AtomicU64::new(0),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        })
    }

    /// Create a database file via same-directory temporary file + atomic rename + dir fsync.
    pub fn create_atomic<F>(path: impl AsRef<Path>, init: F) -> Result<Self, IoError>
    where
        F: FnOnce(&Self) -> Result<(), IoError>,
    {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ethrexdb");
        let tmp_name = format!(".{file_name}.tmp.{}", uuid::Uuid::new_v4());
        let tmp_path = parent.join(tmp_name);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        lock_exclusive(&file)?;
        let store = Self {
            file: Arc::new(file),
            path: path.clone(),
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(0),
            prealloc_len: AtomicU64::new(0),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        };
        if let Err(err) = init(&store) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        store.sync_data()?;
        std::fs::rename(&tmp_path, &path)?;
        sync_parent_dir(&path)?;
        Ok(store)
    }

    /// Open an existing database file (never creates or truncates) under exclusive `flock`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        lock_exclusive(&file)?;
        let cur_len = file.metadata()?.len();
        Ok(Self {
            file: Arc::new(file),
            path,
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(cur_len),
            prealloc_len: AtomicU64::new(cur_len),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        })
    }

    /// Open an existing database file strictly read-only (`O_RDONLY`) under a non-blocking shared
    /// `flock(LOCK_SH | LOCK_NB)`. Multiple readers can mount the same file concurrently with zero
    /// copies, while any live writer holding `LOCK_EX` fails closed immediately with
    /// `IoError::FileLocked`.
    pub fn open_read_only_shared_lock(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = OpenOptions::new().read(true).open(&path)?;
        lock_shared(&file)?;
        let cur_len = file.metadata()?.len();
        Ok(Self {
            file: Arc::new(file),
            path,
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(cur_len),
            prealloc_len: AtomicU64::new(cur_len),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        })
    }

    /// Open an existing database file strictly read-only (zero writes, no exclusive flock),
    /// suitable for offline read-only sidecar builders like `ethrexdb-lidx`.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = crate::delta_run::anchor_sidecar_base_path(path.as_ref());
        let file = OpenOptions::new().read(true).open(&path)?;
        let cur_len = file.metadata()?.len();
        Ok(Self {
            file: Arc::new(file),
            path,
            instance_id: next_instance_id(),
            logical_len: AtomicU64::new(cur_len),
            prealloc_len: AtomicU64::new(cur_len),
            len_lock: Mutex::new(()),
            telemetry: IoTelemetry::default(),
            frame_pool: ArcSwapOption::empty(),
            relocated_path: ArcSwapOption::empty(),
        })
    }
}

/// Extend `file` to at least `target` bytes using contiguous extent preallocation (`fallocate`)
/// on Linux to avoid `ext4`/`xfs` sparse-hole allocation stalls and metadata journal flushes
/// during `O_DIRECT` writes and `fdatasync`.
pub(crate) fn ensure_file_len_preallocated(
    file: &File,
    target: u64,
    logical_len: &AtomicU64,
    prealloc_len: &AtomicU64,
    len_lock: &Mutex<()>,
) -> Result<(), IoError> {
    if target <= logical_len.load(Ordering::Acquire) {
        return Ok(());
    }
    let _guard = len_lock.lock().unwrap_or_else(|e| e.into_inner());
    if target <= logical_len.load(Ordering::Acquire) {
        return Ok(());
    }
    let cur = file.metadata()?.len();
    if cur < target {
        #[cfg(target_os = "linux")]
        {
            match fallocate(file, FallocateFlags::empty(), cur, target - cur) {
                Ok(()) => {}
                Err(rustix::io::Errno::NOSPC) => return Err(IoError::NoSpace),
                Err(_) => {
                    // Graceful fallback for filesystems that reject fallocate (e.g. tmpfs/older FS).
                    file.set_len(target)?;
                }
            }

            // Adaptive contiguous lookahead using KEEP_SIZE so `len_bytes()` stays exact
            // while avoiding extent fragmentation on larger live databases.
            const ONE_MIB: u64 = 1024 * 1024;
            const FOUR_MIB: u64 = 4 * ONE_MIB;
            const THIRTY_TWO_MIB: u64 = 32 * ONE_MIB;
            const SIXTY_FOUR_MIB: u64 = 64 * ONE_MIB;

            if target >= ONE_MIB {
                let chunk = if target < SIXTY_FOUR_MIB {
                    FOUR_MIB
                } else {
                    THIRTY_TWO_MIB
                };
                let want = target.div_ceil(chunk).saturating_mul(chunk);
                if want > target
                    && want > prealloc_len.load(Ordering::Relaxed)
                    && fallocate(file, FallocateFlags::KEEP_SIZE, target, want - target).is_ok()
                {
                    prealloc_len.fetch_max(want, Ordering::Relaxed);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            file.set_len(target)?;
        }
    }
    let new_len = cur.max(target);
    logical_len.fetch_max(new_len, Ordering::Release);
    prealloc_len.fetch_max(new_len, Ordering::Relaxed);
    Ok(())
}

pub(crate) fn lock_exclusive(file: &File) -> Result<(), IoError> {
    flock(file, FlockOperation::NonBlockingLockExclusive).map_err(|err| {
        let io_err = std::io::Error::from(err);
        if io_err.kind() == ErrorKind::WouldBlock {
            IoError::FileLocked
        } else {
            IoError::Os(io_err)
        }
    })
}

pub(crate) fn lock_shared(file: &File) -> Result<(), IoError> {
    flock(file, FlockOperation::NonBlockingLockShared).map_err(|err| {
        let io_err = std::io::Error::from(err);
        if io_err.kind() == ErrorKind::WouldBlock {
            IoError::FileLocked
        } else {
            IoError::Os(io_err)
        }
    })
}

pub(crate) fn sync_parent_dir(path: &Path) -> Result<(), IoError> {
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let d = File::open(dir)?;
        d.sync_all()?;
    }
    Ok(())
}

thread_local! {
    static INLINE_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Only for dedicated, short-lived background scan threads.
pub(crate) fn use_inline_reads_for_background_worker() {
    INLINE_READS.set(true);
}

type PageResult = Result<Arc<AlignedPage>, IoError>;
const READ_WORKERS: usize = 12;
const READ_WINDOW: usize = 2 * READ_WORKERS;

struct ReadJob {
    file: Arc<File>,
    pool: Option<Arc<PageFramePool>>,
    id: PageId,
    index: usize,
    reply: mpsc::Sender<(usize, PageResult)>,
}

// Share one bounded pool across concurrent callers and stores. Workers never run
// callbacks or wait for the caller to consume a completion. Each caller keeps at
// most READ_WINDOW requests outstanding, including unread completions.
static READ_QUEUE: LazyLock<Option<mpsc::SyncSender<ReadJob>>> = LazyLock::new(|| {
    let (tx, rx) = mpsc::sync_channel::<ReadJob>(READ_WINDOW);
    let rx = Arc::new(Mutex::new(rx));
    for i in 0..READ_WORKERS {
        let rx = Arc::clone(&rx);
        let worker = std::thread::Builder::new()
            .name(format!("edb-pread-{i}"))
            .spawn(move || {
                loop {
                    let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(ReadJob {
                        file,
                        pool,
                        id,
                        index,
                        reply,
                    }) = job
                    else {
                        return;
                    };
                    let result = read_page(&file, pool.as_deref(), id);
                    // A caller may close and immediately reopen this flock'ed store.
                    drop(file);
                    let _ = reply.send((index, result));
                }
            });
        if worker.is_err() {
            return (i > 0).then_some(tx);
        }
    }
    Some(tx)
});

fn read_page(file: &File, pool: Option<&PageFramePool>, id: PageId) -> PageResult {
    let offset = page_offset(id)?;
    let mut buf = pool
        .and_then(PageFramePool::pop)
        .unwrap_or_else(|| Arc::new(AlignedPage::zeroed()));
    let slice = Arc::get_mut(&mut buf).expect("unique newly allocated page");
    let mut done = 0;
    while done < PAGE_SIZE {
        let error = match file.read_at(&mut slice.0[done..], offset + done as u64) {
            Ok(0) => IoError::UnexpectedEof {
                page_id: id,
                got: done,
            },
            Ok(n) => {
                done += n;
                continue;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => IoError::Os(e),
        };
        if let Some(pool) = pool {
            pool.push(buf);
        }
        return Err(error);
    }
    Ok(buf)
}

// Consume a warm prefix without paying a worker handoff on every cache hit.
// Unsupported filesystems, short reads and all errors go through normal pread.
#[cfg(target_os = "linux")]
fn cached_page(file: &File, pool: Option<&PageFramePool>, id: PageId) -> Option<Arc<AlignedPage>> {
    use rustix::io::{ReadWriteFlags, preadv2};
    let offset = page_offset(id).ok()?;
    let mut buf = pool
        .and_then(PageFramePool::pop)
        .unwrap_or_else(|| Arc::new(AlignedPage::zeroed()));
    let slice = Arc::get_mut(&mut buf).expect("unique newly allocated page");
    let mut iov = [std::io::IoSliceMut::new(&mut slice.0)];
    if matches!(
        preadv2(file, &mut iov, offset, ReadWriteFlags::NOWAIT),
        Ok(PAGE_SIZE)
    ) {
        Some(buf)
    } else {
        if let Some(pool) = pool {
            pool.push(buf);
        }
        None
    }
}

impl PosixFileStore {
    fn read_batch(
        &self,
        ids: &[PageId],
        mut deliver: impl FnMut(usize, PageResult),
    ) -> Result<(), IoError> {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::batch(ids.len());
        self.telemetry.read_calls.inc();
        self.telemetry.read_pages_requested.add(ids.len() as u64);
        let pool = self.frame_pool.load();
        let point_start = (ids.len() == 1).then(std::time::Instant::now);
        let mut complete = |i, result: PageResult| {
            if let Some(start) = point_start {
                self.telemetry.record_buffered_point(start, result.is_ok());
            }
            if result.is_ok() {
                self.telemetry.read_pages_completed.inc();
                self.telemetry.read_bytes.add(PAGE_SIZE as u64);
            }
            deliver(i, result);
        };
        #[cfg(target_os = "linux")]
        let start = if ids.len() >= 4 && !INLINE_READS.get() {
            let mut i = 0;
            while i < ids.len()
                && let Some(page) = cached_page(&self.file, pool.as_deref(), ids[i])
            {
                complete(i, Ok(page));
                i += 1;
            }
            i
        } else {
            0
        };
        #[cfg(not(target_os = "linux"))]
        let start = 0;

        if ids.len() - start >= 4
            && !INLINE_READS.get()
            && let Some(queue) = READ_QUEUE.as_ref()
        {
            let (reply, results) = mpsc::channel();
            let mut next = start;
            for received in start..ids.len() {
                while next < ids.len() && next - received < READ_WINDOW {
                    let job = ReadJob {
                        file: Arc::clone(&self.file),
                        pool: pool.as_ref().cloned(),
                        id: ids[next],
                        index: next,
                        reply: reply.clone(),
                    };
                    queue
                        .send(job)
                        .map_err(|_| std::io::Error::other("POSIX read pool stopped"))?;
                    next += 1;
                }
                let (index, result) = results
                    .recv()
                    .map_err(|_| std::io::Error::other("POSIX read worker stopped"))?;
                complete(index, result);
            }
        } else {
            for (index, &id) in ids.iter().enumerate().skip(start) {
                complete(index, read_page(&self.file, pool.as_deref(), id));
            }
        }
        Ok(())
    }
}

impl PageStore for PosixFileStore {
    fn read_page_into(&self, id: PageId, dst: &mut AlignedPage) -> Result<(), IoError> {
        #[cfg(feature = "storage-read-trace")]
        crate::db::read_trace::batch(1);
        self.telemetry.read_calls.inc();
        self.telemetry.read_pages_requested.inc();
        let start = Instant::now();
        let res = (|| -> Result<(), IoError> {
            let offset = page_offset(id)?;
            let mut done = 0usize;
            while done < PAGE_SIZE {
                match self.file.read_at(&mut dst.0[done..], offset + done as u64) {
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
        res
    }

    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        let mut outcomes = Vec::with_capacity(ids.len());
        if ids.len() < 4 {
            self.read_batch(ids, |_, result| outcomes.push(result))?;
        } else {
            outcomes.resize_with(ids.len(), || {
                Err(IoError::UnexpectedEof { page_id: 0, got: 0 })
            });
            self.read_batch(ids, |index, result| outcomes[index] = result)?;
        }
        Ok(ReadBatch { outcomes })
    }

    fn read_pages_streaming(
        &self,
        ids: &[PageId],
        on_page: &mut dyn FnMut(usize, PageResult),
    ) -> Result<(), IoError> {
        self.read_batch(ids, on_page)
    }

    fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
        if pages.is_empty() {
            return Ok(());
        }
        self.telemetry.write_calls.fetch_add(1, Ordering::Relaxed);
        for wp in pages {
            let offset = page_offset(wp.id)?;
            let mut done = 0usize;
            while done < PAGE_SIZE {
                match self.file.write_at(&wp.data.0[done..], offset + done as u64) {
                    Ok(0) => {
                        return Err(IoError::ShortWrite {
                            page_id: wp.id,
                            wrote: done,
                        });
                    }
                    Ok(n) => done += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::Os(e)),
                }
            }
            self.telemetry.write_pages.fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .write_bytes
                .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        let start = Instant::now();
        #[cfg(target_os = "macos")]
        {
            self.file.sync_all()?;
        }
        #[cfg(not(target_os = "macos"))]
        {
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
        ensure_file_len_preallocated(
            &self.file,
            target,
            &self.logical_len,
            &self.prealloc_len,
            &self.len_lock,
        )
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let _guard = self.len_lock.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.file.metadata()?.len();
        if cur > target {
            self.file.set_len(target)?;
            self.logical_len.store(target, Ordering::Release);
            self.prealloc_len.store(target, Ordering::Relaxed);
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

    fn buffered_point_reads(&self) -> Option<(u64, u64)> {
        Some(self.telemetry.buffered_points())
    }

    fn stats(&self) -> IoStatsSnapshot {
        self.telemetry.snapshot()
    }

    fn reset_stats(&self) {
        self.telemetry.reset();
    }

    #[cfg(target_os = "linux")]
    fn advise_dontneed(&self) -> Result<(), IoError> {
        rustix::fs::fadvise(self.file.as_ref(), 0, None, rustix::fs::Advice::DontNeed)
            .map_err(|e| IoError::Os(std::io::Error::from(e)))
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
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().ok().map(|m| (m.dev(), m.ino()))
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
}
