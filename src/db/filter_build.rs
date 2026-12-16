//! Catch up a pinned Ribbon build without retaining sealed overlays or locking
//! out checkpoints during tree traversal, solving, or delta replay.

use super::*;
use std::sync::TryLockError;

const MAX_DELTA_SLOTS: usize = 262_144; // 16 MiB of (owner, slot) pairs.

#[derive(Default)]
pub(super) struct FilterDelta {
    slots: Vec<(AccountHash, SlotHash)>,
    overflow: bool,
}

impl FilterDelta {
    pub(super) fn record(&mut self, writes: impl Iterator<Item = (AccountHash, SlotHash)>) {
        for pair in writes {
            if self.slots.len() == MAX_DELTA_SLOTS {
                self.overflow = true;
                break;
            }
            self.slots.push(pair);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FilterBuild<'a> {
    cancel: Option<&'a AtomicBool>,
    max_workers: usize,
}

impl FilterBuild<'_> {
    pub(super) const OFFLINE: Self = Self {
        cancel: None,
        max_workers: 12,
    };

    pub(super) fn check(self) -> Result<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(DbError::StorageFilterCancelled);
        }
        Ok(())
    }

    // The initiating off-thread worker participates, including on the serial path.
    // Never lower the priority of a caller's thread or lend the foreground POSIX
    // pool to the scan. On Linux new threads inherit the initiating worker's nice.
    pub(super) fn run(self, count: usize, work: impl Fn() + Sync) {
        std::thread::scope(|scope| {
            for _ in 1..count.min(self.max_workers) {
                scope.spawn(|| {
                    if self.cancel.is_some() {
                        crate::io::posix::use_inline_reads_for_background_worker();
                    }
                    work();
                });
            }
            work();
        });
    }

    fn lock<'a>(self, db: &'a Database) -> Result<MutexGuard<'a, CheckpointState>> {
        loop {
            self.check()?;
            match db.inner.checkpoint_lock.try_lock() {
                Ok(ckpt) => {
                    if ckpt.tainted {
                        return Err(DbError::WriterTainted);
                    }
                    if db.inner.lock_coord()?.is_closing() {
                        return Err(DbError::Shutdown);
                    }
                    return Ok(ckpt);
                }
                Err(TryLockError::Poisoned(_)) => return Err(DbError::WriterTainted),
                Err(TryLockError::WouldBlock) => {
                    std::thread::sleep(std::time::Duration::from_millis(2))
                }
            }
        }
    }
}

impl Database {
    /// Build a hot-contract Ribbon filter from the current durable generation
    /// while commits and checkpoints continue. Call from a background task.
    /// This synchronous call joins all workers before returning. Worker count
    /// is clamped to 1..=2. Set `cancel` to stop at a cooperative checkpoint.
    ///
    /// Only one snapshot build may run at once. A cancellation, failed scan,
    /// concurrent filter replacement/clear, or overflow of the 262,144-write
    /// catch-up buffer leaves the active filter untouched by this builder.
    /// Save the sidecar separately after successful publication.
    pub fn build_storage_filter_l3_hot_from_snapshot(
        &self,
        max_budget_bytes: usize,
        fingerprint_bits: u8,
        max_workers: usize,
        cancel: &AtomicBool,
    ) -> Result<StorageFilterStats> {
        let control = FilterBuild {
            max_workers: max_workers.clamp(1, 2),
            cancel: Some(cancel),
        };
        let delta = Arc::new(Mutex::new(FilterDelta::default()));
        let (disk, previous) = {
            let mut ckpt = control.lock(self)?;
            if ckpt.filter_build.upgrade().is_some() {
                return Err(DbError::StorageFilter(
                    "snapshot build already running".into(),
                ));
            }
            // DiskVersion is the allocator's MVCC pin. Registration and pinning
            // share the checkpoint lock, so there is no unobserved generation.
            let disk = Arc::clone(&self.inner.ring.load().disk);
            ckpt.filter_build = Arc::downgrade(&delta);
            (disk, self.inner.storage_filter.load_full())
        };
        let filter = std::thread::scope(|scope| {
            let worker = std::thread::Builder::new()
                .name("edb-sflt".into())
                .spawn_scoped(scope, || {
                    crate::io::uring::lower_background_thread_priority_and_yield_core0();
                    crate::io::posix::use_inline_reads_for_background_worker();
                    self.build_hot_ribbon(&disk, max_budget_bytes, fingerprint_bits, control)
                })
                .map_err(IoError::Os)?;
            worker
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
        })?;
        drop(disk);
        let filter = Arc::new(filter);
        loop {
            let ckpt = control.lock(self)?;
            let generation = self.inner.ring.load().disk.generation;
            let pending = {
                let mut journal = delta.lock().unwrap();
                if journal.overflow {
                    return Err(DbError::StorageFilter(
                        "snapshot delta capacity exceeded".into(),
                    ));
                }
                std::mem::take(&mut journal.slots)
            };
            if pending.is_empty() {
                // Compaction and deletion-only checkpoints advance generation too.
                filter.insert_batch_and_advance(generation, std::iter::empty());
                control.check()?;
                let actual = self
                    .inner
                    .storage_filter
                    .compare_and_swap(&previous, Arc::new(Some(Arc::clone(&filter))));
                if !Arc::ptr_eq(&previous, &actual) {
                    return Err(DbError::StorageFilter(
                        "active filter changed during build".into(),
                    ));
                }
                drop(ckpt);
                return Ok(filter.stats());
            }
            drop(ckpt);
            for chunk in pending.chunks(4096) {
                control.check()?;
                filter.insert_batch_and_advance(generation, chunk.iter().copied());
            }
        }
    }
}
