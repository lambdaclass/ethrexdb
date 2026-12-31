//! Catch up a pinned Ribbon build without retaining sealed overlays or locking
//! out checkpoints during tree traversal, solving, or delta replay.

use super::*;
use std::sync::TryLockError;

const MAX_DELTA_SLOTS: usize = 262_144; // 16 MiB of (owner, slot) pairs.

#[derive(Default)]
pub(super) struct FilterDelta {
    slots: Mutex<Vec<(AccountHash, SlotHash)>>,
    // Scanners poll this without acquiring the journal or checkpoint lock.
    overflow: AtomicBool,
}

impl FilterDelta {
    pub(super) fn record(&self, writes: impl Iterator<Item = (AccountHash, SlotHash)>) {
        if self.overflow.load(Ordering::Acquire) {
            return;
        }
        let mut slots = self.slots.lock().unwrap();
        for pair in writes {
            if slots.len() == MAX_DELTA_SLOTS {
                self.overflow.store(true, Ordering::Release);
                break;
            }
            slots.push(pair);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FilterBuild<'a> {
    cancel: Option<&'a AtomicBool>,
    overflow: Option<&'a AtomicBool>,
    max_workers: usize,
}

impl FilterBuild<'_> {
    pub(super) const OFFLINE: Self = Self {
        cancel: None,
        overflow: None,
        max_workers: 12,
    };

    pub(super) fn check(self) -> Result<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(DbError::StorageFilterCancelled);
        }
        if self.overflow.is_some_and(|o| o.load(Ordering::Acquire)) {
            return Err(DbError::StorageFilter(
                "snapshot delta capacity exceeded".into(),
            ));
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
        let delta = Arc::new(FilterDelta::default());
        let control = FilterBuild {
            overflow: Some(&delta.overflow),
            max_workers: max_workers.clamp(1, 2),
            cancel: Some(cancel),
        };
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
                    self.build_hot_ribbon(&disk, max_budget_bytes, fingerprint_bits, &[], control)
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
            // A checkpoint can fill the journal while we wait for its lock.
            control.check()?;
            let pending = std::mem::take(&mut *delta.slots.lock().unwrap());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EMPTY_KECCAK_HASH, FaultInjectingMemoryStore, keccak256};

    #[test]
    fn overflow_interrupts_the_scan_even_before_delta_replay() {
        let delta = FilterDelta::default();
        let control = FilterBuild {
            overflow: Some(&delta.overflow),
            ..FilterBuild::OFFLINE
        };
        let key = (AccountHash::default(), SlotHash::default());
        delta.record(std::iter::repeat_n(key, MAX_DELTA_SLOTS));
        control.check().unwrap();
        delta.record(std::iter::once(key));
        assert_eq!(delta.slots.lock().unwrap().len(), MAX_DELTA_SLOTS);
        assert!(matches!(control.check(), Err(DbError::StorageFilter(_))));
        assert!(FilterBuild::OFFLINE.check().is_ok());
    }

    #[test]
    fn sidecar_save_can_overlap_a_checkpoint_without_rebinding_its_contents() {
        let owner = AccountHash(keccak256(b"owner"));
        let slot = |n: u64| SlotHash(keccak256(&n.to_be_bytes()));
        let state = AccountState {
            nonce: 1,
            balance: U256::from_u64(1),
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        };
        for ribbon in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("state.sflt");
            let (db, _, _) = Database::bulk_load_v6(
                Arc::new(FaultInjectingMemoryStore::new()),
                Config::default()
                    .auto_checkpoint(false)
                    .async_checkpoint(false),
                1,
                keccak256(b"seed"),
                BulkConfig::default(),
                vec![(owner, state, vec![(slot(1), U256::from_u64(1))])],
            )
            .unwrap();
            assert!(!db.save_storage_filter(&path).unwrap());
            if ribbon {
                db.build_storage_filter_l3_hot(1 << 20, 7).unwrap();
            } else {
                db.build_storage_filter(1 << 20, 0).unwrap();
            }
            let advance = |n: u64| {
                let hash = keccak256(&n.to_be_bytes());
                db.commit_flat_v2(FlatBlockUpdate {
                    parent: db.head_block(),
                    block_number: n,
                    block_hash: hash,
                    accounts: vec![],
                    storage: vec![(owner, vec![(slot(n), Some(U256::from_u64(n)))])],
                    wiped_storages: vec![],
                })
                .unwrap();
                db.checkpoint_through(hash).unwrap();
            };
            advance(2);
            let saved = db
                .with_filter_for_save(|filter, generation, root, state_root| {
                    // Simulate a checkpoint between capture and sidecar serialization.
                    assert!(db.inner.checkpoint_lock.try_lock().is_ok());
                    advance(3);
                    filter.save_to_file_bound(&path, generation, root, Some(state_root))?;
                    let old = StorageSlotFilter::load_from_file_bound(
                        &path,
                        filter.db_uuid(),
                        generation,
                        root,
                        Some(state_root),
                    )?
                    .unwrap();
                    for n in 1..=2 {
                        assert!(old.may_contain(owner, slot(n)));
                    }
                    Ok(())
                })
                .unwrap();
            assert!(saved);
            assert!(db.load_storage_filter(&path).unwrap().is_none());
            assert!(db.save_storage_filter(&path).unwrap());
            db.clear_storage_filter();
            assert!(db.load_storage_filter(&path).unwrap().is_some());
            let snap = db.begin_read(At::Head).unwrap();
            for n in 1..=3 {
                assert_eq!(
                    snap.storage(owner, slot(n)).unwrap(),
                    Some(U256::from_u64(n))
                );
            }
            // A failed final rename must remove only the writer's own temporary file.
            let invalid = dir.path().join("directory");
            std::fs::create_dir(&invalid).unwrap();
            assert!(db.save_storage_filter(&invalid).is_err());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        }
    }
}
