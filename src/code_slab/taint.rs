#![forbid(unsafe_code)]

//! Record of data files that may be missing writes the kernel accepted.
//!
//! When writeback fails, Linux reports the error once and can keep the affected pages in memory,
//! marked clean. A later open on the same boot then reads records the disk does not hold, and a
//! later sync succeeds without writing them. `POSIX_FADV_DONTNEED` only asks for such pages to be
//! dropped, so a marked file stays closed until the caller confirms that they are gone.
//!
//! The record is kept twice: in memory for this process, and as `<data file>.taint` for every
//! other one. The marker is written to storage that just failed, so it is best effort: a failure
//! to write it is counted and reported on stderr.

use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::os_error;
use crate::db::{DbError, Result};
use crate::io::posix::sync_parent_dir;

const MARKER_TEXT: &[u8] = b"A write to this code slab may not have reached the disk.\n\
    Reboot or remount the file system, check the storage, then call\n\
    CodeSlab::acknowledge_writeback_recovery.\n";

/// Marked data files, by [`resolve`]d path.
static MARKED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// Failures to write or sync a marker since the process started.
static TAINT_MARKER_WRITE_ERRORS: AtomicU64 = AtomicU64::new(0);

pub(super) fn marker_write_errors() -> u64 {
    TAINT_MARKER_WRITE_ERRORS.load(Ordering::Relaxed)
}

fn report_marker_error(marker: &Path, err: &dyn std::fmt::Display) {
    TAINT_MARKER_WRITE_ERRORS.fetch_add(1, Ordering::Relaxed);
    // `eprintln!` panics if stderr cannot be written, and this can run while unwinding.
    let _ = writeln!(
        std::io::stderr(),
        "ethrexdb: CRITICAL: failed to persist code slab taint marker {}: {err}",
        marker.display()
    );
}

pub(super) fn marker_path(data_path: &Path) -> PathBuf {
    let mut os = data_path.as_os_str().to_os_string();
    os.push(".taint");
    PathBuf::from(os)
}

/// Absolute path of a data file with symlinks resolved, so that all its names share one record.
/// The file itself may be missing.
pub(super) fn resolve(data_path: &Path) -> Result<PathBuf> {
    match std::fs::canonicalize(data_path) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let (Some(parent), Some(name)) = (data_path.parent(), data_path.file_name()) else {
                return Err(os_error(e));
            };
            let parent = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            Ok(std::fs::canonicalize(parent).map_err(os_error)?.join(name))
        }
        resolved => resolved.map_err(os_error),
    }
}

/// Record that `data_path` may be missing writes.
pub(super) fn mark(data_path: &Path) {
    MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(data_path.to_path_buf());
    let marker = marker_path(data_path);
    // The marker counts as soon as it exists, whatever becomes of its text or its sync, so
    // anything already there does as well and is left alone.
    let written = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&marker)
        .and_then(|mut file| {
            file.write_all(MARKER_TEXT)?;
            file.sync_all()
        });
    if let Err(e) = written
        && e.kind() != ErrorKind::AlreadyExists
    {
        report_marker_error(&marker, &e);
    }
    if let Err(e) = sync_parent_dir(&marker) {
        report_marker_error(&marker, &e);
    }
}

/// Fails with [`DbError::WriterTainted`] while `data_path` is marked. Anything at the marker's
/// path counts, and a path that cannot be checked is an error.
pub(super) fn ensure_unmarked(data_path: &Path) -> Result<()> {
    let in_process = MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(data_path);
    if in_process {
        return Err(DbError::WriterTainted);
    }
    match std::fs::symlink_metadata(marker_path(data_path)) {
        Ok(_) => Err(DbError::WriterTainted),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(os_error(e)),
    }
}

/// Forget the mark on `data_path`. On an error the file stays marked in this process.
pub(super) fn clear(data_path: &Path) -> Result<()> {
    let marker = marker_path(data_path);
    match std::fs::remove_file(&marker) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(os_error(e)),
    }
    sync_parent_dir(&marker).map_err(DbError::Io)?;
    MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(data_path);
    Ok(())
}

/// Drop the in-memory record alone, as when another process opens the file. Returns whether
/// there was one.
#[cfg(test)]
pub(super) fn forget_in_process(data_path: &Path) -> bool {
    MARKED.lock().unwrap().remove(data_path)
}
