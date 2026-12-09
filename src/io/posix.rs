#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use rustix::fs::{FlockOperation, flock};

use crate::io::{
    IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch, WritePage, next_instance_id,
    page_offset,
};
use crate::page::{AlignedPage, PAGE_SIZE, PageId};

/// Portable POSIX positional-I/O backend using `pread`/`pwrite` and exclusive `flock`.
pub struct PosixFileStore {
    file: File,
    instance_id: u64,
    telemetry: IoTelemetry,
}

impl PosixFileStore {
    /// Create a brand-new database file exclusively (fails if it already exists)
    /// and synchronize the parent directory.
    pub fn create_new(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = path.as_ref();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        lock_exclusive(&file)?;
        sync_parent_dir(path)?;
        Ok(Self {
            file,
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        })
    }

    /// Create a database file via same-directory temporary file + atomic rename + dir fsync.
    pub fn create_atomic<F>(path: impl AsRef<Path>, init: F) -> Result<Self, IoError>
    where
        F: FnOnce(&Self) -> Result<(), IoError>,
    {
        let path = path.as_ref();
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
            file,
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        };
        if let Err(err) = init(&store) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        store.sync_data()?;
        std::fs::rename(&tmp_path, path)?;
        sync_parent_dir(path)?;
        Ok(store)
    }

    /// Open an existing database file (never creates or truncates) under exclusive `flock`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        lock_exclusive(&file)?;
        Ok(Self {
            file,
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        })
    }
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

impl PageStore for PosixFileStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.telemetry.read_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .read_pages_requested
            .fetch_add(ids.len() as u64, Ordering::Relaxed);

        let mut outcomes = Vec::with_capacity(ids.len());
        for &id in ids {
            let offset = match page_offset(id) {
                Ok(off) => off,
                Err(e) => {
                    outcomes.push(Err(e));
                    continue;
                }
            };
            let mut buf = Box::new(AlignedPage::zeroed());
            let mut done = 0usize;
            let mut outcome = Ok(());
            while done < PAGE_SIZE {
                match self.file.read_at(&mut buf.0[done..], offset + done as u64) {
                    Ok(0) => {
                        outcome = Err(IoError::UnexpectedEof {
                            page_id: id,
                            got: done,
                        });
                        break;
                    }
                    Ok(n) => done += n,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => {
                        outcome = Err(IoError::Os(e));
                        break;
                    }
                }
            }
            match outcome {
                Ok(()) => {
                    self.telemetry
                        .read_pages_completed
                        .fetch_add(1, Ordering::Relaxed);
                    self.telemetry
                        .read_bytes
                        .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
                    outcomes.push(Ok(buf));
                }
                Err(e) => outcomes.push(Err(e)),
            }
        }
        Ok(ReadBatch { outcomes })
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
                match self
                    .file
                    .write_at(&wp.data.0[done..], offset + done as u64)
                {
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

    #[cfg(target_os = "linux")]
    fn advise_dontneed(&self) -> Result<(), IoError> {
        rustix::fs::fadvise(&self.file, 0, None, rustix::fs::Advice::DontNeed)
            .map_err(|e| IoError::Os(std::io::Error::from(e)))
    }
}
