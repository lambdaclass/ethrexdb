#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::sync::atomic::Ordering;

use crate::io::{
    IoError, IoStatsSnapshot, IoTelemetry, PageStore, ReadBatch, WritePage, next_instance_id,
    page_offset,
};
use crate::page::{AlignedPage, PAGE_SIZE, PageId};

pub const SECTOR_SIZE: usize = 512;
pub const SECTORS_PER_PAGE: usize = PAGE_SIZE / SECTOR_SIZE; // 8

/// Recorded unsynced 512-byte sector write.
#[derive(Clone, Debug)]
pub struct PendingSectorWrite {
    pub page_id: PageId,
    pub sector_idx: usize,
    pub data: [u8; SECTOR_SIZE],
    pub write_seq: u64,
}

/// Fault injection rules for deterministic error & crash testing.
#[derive(Clone, Debug)]
pub enum InjectedFault {
    NoSpace,
    IoError(String),
    ShortWrite { bytes: usize },
}

impl InjectedFault {
    fn to_io_error(&self, page_id: PageId) -> IoError {
        match self {
            Self::NoSpace => IoError::NoSpace,
            Self::IoError(msg) => IoError::Injected(msg.clone()),
            Self::ShortWrite { bytes } => IoError::ShortWrite {
                page_id,
                wrote: *bytes,
            },
        }
    }
}

/// Snapshot of a crash-consistent trace event (for boundary replay tests).
#[derive(Clone, Debug)]
pub enum TraceEvent {
    WritePage {
        page_id: PageId,
        seq: u64,
    },
    Sync {
        sync_seq: u64,
    },
    EnsureLen {
        pages: u64,
    },
}

#[derive(Clone, Debug)]
struct HistorySnapshot {
    event: TraceEvent,
    stable_media: Vec<u8>,
    stable_len: u64,
    pending_sectors: Vec<PendingSectorWrite>,
    pending_len: u64,
}

#[derive(Clone, Debug)]
struct MemoryState {
    stable_media: Vec<u8>,
    stable_len: u64,
    pending_sectors: Vec<PendingSectorWrite>,
    pending_len: u64,
    write_seq: u64,
    sync_seq: u64,
    write_faults: VecDeque<Option<InjectedFault>>,
    sync_faults: VecDeque<Option<InjectedFault>>,
    read_page_faults: HashMap<PageId, InjectedFault>,
    trace: Vec<TraceEvent>,
    /// Optional hook triggered after every write/sync to capture crash points.
    history_snapshots: Vec<HistorySnapshot>,
    record_history: bool,
    /// When true, simulates the underlying storage device / node going completely offline.
    offline: bool,
}

impl MemoryState {
    fn new() -> Self {
        Self {
            stable_media: Vec::new(),
            stable_len: 0,
            pending_sectors: Vec::new(),
            pending_len: 0,
            write_seq: 0,
            sync_seq: 0,
            write_faults: VecDeque::new(),
            sync_faults: VecDeque::new(),
            read_page_faults: HashMap::new(),
            trace: Vec::new(),
            history_snapshots: Vec::new(),
            record_history: false,
            offline: false,
        }
    }

    fn live_len(&self) -> u64 {
        self.stable_len.max(self.pending_len)
    }

    fn read_live_page(&self, page_id: PageId) -> Result<Box<AlignedPage>, IoError> {
        let offset = page_offset(page_id)? as usize;
        let len = self.live_len() as usize;
        if offset >= len {
            return Err(IoError::UnexpectedEof { page_id, got: 0 });
        }
        if offset + PAGE_SIZE > len {
            return Err(IoError::UnexpectedEof {
                page_id,
                got: len - offset,
            });
        }
        let mut page = Box::new(AlignedPage::zeroed());
        let avail_stable = self.stable_media.len().saturating_sub(offset).min(PAGE_SIZE);
        if avail_stable > 0 {
            page.0[..avail_stable].copy_from_slice(&self.stable_media[offset..offset + avail_stable]);
        }
        // Apply pending sector writes in submission order so live reads see completed writes.
        for sec in &self.pending_sectors {
            if sec.page_id == page_id {
                let s = sec.sector_idx * SECTOR_SIZE;
                page.0[s..s + SECTOR_SIZE].copy_from_slice(&sec.data);
            }
        }
        Ok(page)
    }

    fn record_event(&mut self, ev: TraceEvent) {
        self.trace.push(ev.clone());
        if self.record_history {
            self.history_snapshots.push(HistorySnapshot {
                event: ev,
                stable_media: self.stable_media.clone(),
                stable_len: self.stable_len,
                pending_sectors: self.pending_sectors.clone(),
                pending_len: self.pending_len,
            });
        }
    }
}

/// Deterministic in-memory `PageStore` separating durable media from unsynced writes
/// for power-loss sector-tear simulation and I/O fault injection.
pub struct FaultInjectingMemoryStore {
    state: Mutex<MemoryState>,
    instance_id: u64,
    telemetry: IoTelemetry,
}

impl Default for FaultInjectingMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl FaultInjectingMemoryStore {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(MemoryState::new()),
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        }
    }

    /// Construct a fresh recovered store from durable media bytes (empty pending queue, new instance ID).
    pub fn from_stable_media(media: Vec<u8>, stable_len: u64) -> Self {
        let mut state = MemoryState::new();
        state.stable_media = media;
        state.stable_len = stable_len;
        state.pending_len = stable_len;
        Self {
            state: Mutex::new(state),
            instance_id: next_instance_id(),
            telemetry: IoTelemetry::default(),
        }
    }

    /// Enable capturing a full crash-state snapshot after every write and sync.
    pub fn set_record_history(&self, enabled: bool) {
        let mut st = self.state.lock().unwrap();
        st.record_history = enabled;
        if !enabled {
            st.history_snapshots.clear();
        }
    }

    pub fn clear_history(&self) {
        let mut st = self.state.lock().unwrap();
        st.history_snapshots.clear();
        st.trace.clear();
    }

    pub fn history_len(&self) -> usize {
        self.state.lock().unwrap().history_snapshots.len()
    }

    /// Queue write fault schedule (`None` = succeed, `Some(fault)` = fail that write call).
    pub fn push_write_fault(&self, fault: Option<InjectedFault>) {
        self.state.lock().unwrap().write_faults.push_back(fault);
    }

    /// Queue sync fault schedule (`None` = succeed, `Some(fault)` = fail that sync call).
    pub fn push_sync_fault(&self, fault: Option<InjectedFault>) {
        self.state.lock().unwrap().sync_faults.push_back(fault);
    }

    /// Inject a persistent read error for a specific page ID.
    pub fn set_read_fault(&self, page_id: PageId, fault: Option<InjectedFault>) {
        let mut st = self.state.lock().unwrap();
        match fault {
            Some(f) => {
                st.read_page_faults.insert(page_id, f);
            }
            None => {
                st.read_page_faults.remove(&page_id);
            }
        }
    }

    /// Simulate the storage device / node going offline (`true`) or coming back online (`false`).
    /// While offline, all reads, writes, syncs, and length mutations fail cleanly without
    /// mutating durable media.
    pub fn set_offline(&self, offline: bool) {
        self.state.lock().unwrap().offline = offline;
    }

    /// Returns whether the store is currently simulating an offline outage.
    pub fn is_offline(&self) -> bool {
        self.state.lock().unwrap().offline
    }

    /// Clear any queued one-shot write/sync faults and per-page read faults.
    pub fn clear_faults(&self) {
        let mut st = self.state.lock().unwrap();
        st.write_faults.clear();
        st.sync_faults.clear();
        st.read_page_faults.clear();
        st.offline = false;
    }

    /// Current durable media size in bytes (excluding unsynced tail extensions).
    pub fn stable_media_len(&self) -> usize {
        self.state.lock().unwrap().stable_media.len()
    }

    /// Current durable page count.
    pub fn stable_page_count(&self) -> u64 {
        (self.state.lock().unwrap().stable_media.len() / PAGE_SIZE) as u64
    }

    /// Corrupt a raw byte directly in durable media (for CRC/corruption detection tests).
    pub fn corrupt_stable_byte(&self, byte_offset: usize, xor_mask: u8) {
        let mut st = self.state.lock().unwrap();
        if byte_offset < st.stable_media.len() {
            st.stable_media[byte_offset] ^= xor_mask;
        }
    }

    /// Flip a single bit in durable media on `page_id` at `byte_in_page` (silent bit-rot).
    pub fn flip_stable_bit(&self, page_id: PageId, byte_in_page: usize, bit: u8) -> bool {
        if byte_in_page >= PAGE_SIZE {
            return false;
        }
        let off = (page_id as usize)
            .saturating_mul(PAGE_SIZE)
            .saturating_add(byte_in_page);
        let mut st = self.state.lock().unwrap();
        if off < st.stable_media.len() {
            st.stable_media[off] ^= 1u8 << (bit & 7);
            true
        } else {
            false
        }
    }

    /// TigerBeetle storage fault #1 — **Misdirected Write**: copy the valid 4 KiB contents of
    /// `src_page` directly over `dst_page` in durable media! Because `src_page` has a VALID CRC32C,
    /// checksum-only databases silently corrupt; `ethrexdb` MUST catch this via `PageRef`
    /// `(page_id, birth_generation)` validation!
    pub fn inject_misdirected_write(&self, src_page: PageId, dst_page: PageId) -> bool {
        let src_off = (src_page as usize).saturating_mul(PAGE_SIZE);
        let dst_off = (dst_page as usize).saturating_mul(PAGE_SIZE);
        let mut st = self.state.lock().unwrap();
        if src_off + PAGE_SIZE <= st.stable_media.len()
            && dst_off + PAGE_SIZE <= st.stable_media.len()
        {
            let copy = st.stable_media[src_off..src_off + PAGE_SIZE].to_vec();
            st.stable_media[dst_off..dst_off + PAGE_SIZE].copy_from_slice(&copy);
            true
        } else {
            false
        }
    }

    /// TigerBeetle storage fault #2 — **Phantom / Lost Write**: overwrite `page_id` in durable
    /// media with an older valid-CRC 4 KiB page image (e.g., from an earlier generation!).
    /// `ethrexdb` MUST catch this via `PageRef.birth_generation` validation!
    pub fn inject_phantom_old_page(&self, page_id: PageId, old_page: &[u8; PAGE_SIZE]) -> bool {
        let off = (page_id as usize).saturating_mul(PAGE_SIZE);
        let mut st = self.state.lock().unwrap();
        if off + PAGE_SIZE <= st.stable_media.len() {
            st.stable_media[off..off + PAGE_SIZE].copy_from_slice(old_page);
            true
        } else {
            false
        }
    }

    /// TigerBeetle storage fault #3 — **Zeroed / Firmware-Trimmed Page**: overwrite `page_id`
    /// with 4,096 zero bytes (`0x00`), proving `ethrexdb` never treats zeroed pages as valid!
    pub fn zero_stable_page(&self, page_id: PageId) -> bool {
        let off = (page_id as usize).saturating_mul(PAGE_SIZE);
        let mut st = self.state.lock().unwrap();
        if off + PAGE_SIZE <= st.stable_media.len() {
            st.stable_media[off..off + PAGE_SIZE].fill(0);
            true
        } else {
            false
        }
    }

    /// Read raw 4 KiB bytes of `page_id` from durable media (for phantom-write capture).
    pub fn copy_stable_page(&self, page_id: PageId) -> Option<[u8; PAGE_SIZE]> {
        let off = (page_id as usize).saturating_mul(PAGE_SIZE);
        let st = self.state.lock().unwrap();
        if off + PAGE_SIZE <= st.stable_media.len() {
            let mut out = [0u8; PAGE_SIZE];
            out.copy_from_slice(&st.stable_media[off..off + PAGE_SIZE]);
            Some(out)
        } else {
            None
        }
    }

    /// Snapshot current durable media only (dropping ALL unsynced writes).
    pub fn crash_drop_all_unsynced(&self) -> Self {
        let st = self.state.lock().unwrap();
        Self::from_stable_media(st.stable_media.clone(), st.stable_len)
    }

    /// Simulate an immediate seeded power cut on the live store right now:
    /// persists an arbitrary reordered subset of unsynced 512-byte sectors (simulating NVMe
    /// out-of-order volatile write caches) and optionally injects a sub-512-byte partial tear
    /// on any pending root-page write.
    pub fn crash_random_power_loss(&self, seed: u64, allow_partial_root_tear: bool) -> Self {
        let st = self.state.lock().unwrap();
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let persist_len = (next_u64() & 1) == 1;
        let new_len = if persist_len {
            st.live_len()
        } else {
            st.stable_len
        };
        let mut media = st.stable_media.clone();
        if media.len() < new_len as usize {
            media.resize(new_len as usize, 0);
        }

        // Permute unsynced sector indices to model out-of-order NVMe cache flushes.
        let mut order: Vec<usize> = (0..st.pending_sectors.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }

        for idx in order {
            if (next_u64() & 1) == 0 {
                continue;
            }
            let sec = &st.pending_sectors[idx];
            let off = (sec.page_id as usize) * PAGE_SIZE + sec.sector_idx * SECTOR_SIZE;
            if off + SECTOR_SIZE <= media.len() {
                if allow_partial_root_tear && sec.page_id <= 1 && sec.sector_idx == 0 && (next_u64() % 3) == 0 {
                    // Tear inside the 208-byte Format v4 (192-byte v1–v3) RootPage header.
                    let tear_len = 1 + ((next_u64() as usize) % 207);
                    media[off..off + tear_len].copy_from_slice(&sec.data[..tear_len]);
                } else if sec.page_id >= 2 && (next_u64() % 11) == 0 {
                    // TigerBeetle sub-sector tear on non-root CoW pages (bytes 1..511):
                    // safe because CoW pages are unreachable until the synced double-root flip!
                    let tear_len = 1 + ((next_u64() as usize) % (SECTOR_SIZE - 1));
                    media[off..off + tear_len].copy_from_slice(&sec.data[..tear_len]);
                } else {
                    media[off..off + SECTOR_SIZE].copy_from_slice(&sec.data);
                }
            }
        }
        Self::from_stable_media(media, new_len)
    }

    /// Simulate power loss persisting an arbitrary subset of unsynced sectors selected by `keep`.
    pub fn crash_with_filter<F>(&self, mut keep: F, persist_pending_len: bool) -> Self
    where
        F: FnMut(&PendingSectorWrite) -> bool,
    {
        let st = self.state.lock().unwrap();
        let new_len = if persist_pending_len {
            st.live_len()
        } else {
            st.stable_len
        };
        let mut media = st.stable_media.clone();
        if media.len() < new_len as usize {
            media.resize(new_len as usize, 0);
        }
        for sec in &st.pending_sectors {
            if keep(sec) {
                let off = (sec.page_id as usize) * PAGE_SIZE + sec.sector_idx * SECTOR_SIZE;
                if off + SECTOR_SIZE <= media.len() {
                    media[off..off + SECTOR_SIZE].copy_from_slice(&sec.data);
                } else if persist_pending_len {
                    media.resize(off + SECTOR_SIZE, 0);
                    media[off..off + SECTOR_SIZE].copy_from_slice(&sec.data);
                }
            }
        }
        let final_len = media.len() as u64;
        Self::from_stable_media(media, final_len.max(st.stable_len))
    }

    /// Deterministically simulate power loss at a recorded history index with a seeded
    /// random subset (and permutation) of unsynced sectors persisted.
    pub fn crash_at_history(&self, index: usize, seed: u64, root_sector_mask: Option<u8>) -> Self {
        self.crash_at_history_with_header_tear(index, seed, root_sector_mask, None)
    }

    /// Like [`Self::crash_at_history`], additionally allowing a sub-512-byte partial tear inside
    /// any pending `RootPage` header (`root_header_tear_bytes` in `1..=207`).
    pub fn crash_at_history_with_header_tear(
        &self,
        index: usize,
        seed: u64,
        root_sector_mask: Option<u8>,
        root_header_tear_bytes: Option<usize>,
    ) -> Self {
        let st = self.state.lock().unwrap();
        let snap = &st.history_snapshots[index];
        let stable_media = &snap.stable_media;
        let stable_len = &snap.stable_len;
        let pending_sectors = &snap.pending_sectors;
        let pending_len = &snap.pending_len;

        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let persist_len =
            (next_u64() & 1) == 1 || root_sector_mask.is_some() || root_header_tear_bytes.is_some();
        let new_len = if persist_len {
            (*stable_len).max(*pending_len)
        } else {
            *stable_len
        };
        let mut media = stable_media.clone();
        if media.len() < new_len as usize {
            media.resize(new_len as usize, 0);
        }

        for sec in pending_sectors {
            if sec.page_id <= 1
                && sec.sector_idx == 0
                && let Some(tear_len) = root_header_tear_bytes
            {
                let off = (sec.page_id as usize) * PAGE_SIZE;
                let n = tear_len.min(SECTOR_SIZE);
                if off + n <= media.len() {
                    media[off..off + n].copy_from_slice(&sec.data[..n]);
                }
                continue;
            }
            let keep = if let Some(mask) = root_sector_mask {
                if sec.page_id <= 1 {
                    ((mask >> sec.sector_idx) & 1) == 1
                } else {
                    (next_u64() & 1) == 1
                }
            } else {
                (next_u64() & 1) == 1
            };
            if keep {
                let off = (sec.page_id as usize) * PAGE_SIZE + sec.sector_idx * SECTOR_SIZE;
                if off + SECTOR_SIZE <= media.len() {
                    media[off..off + SECTOR_SIZE].copy_from_slice(&sec.data);
                }
            }
        }
        Self::from_stable_media(media, new_len)
    }

    /// Return the trace event recorded at `index`.
    pub fn history_event(&self, index: usize) -> TraceEvent {
        self.state.lock().unwrap().history_snapshots[index]
            .event
            .clone()
    }
}

impl PageStore for FaultInjectingMemoryStore {
    fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
        self.telemetry.read_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .read_pages_requested
            .fetch_add(ids.len() as u64, Ordering::Relaxed);

        let st = self.state.lock().unwrap();
        let mut outcomes = Vec::with_capacity(ids.len());
        if st.offline {
            for _ in ids {
                outcomes.push(Err(IoError::Injected("storage offline".into())));
            }
            return Ok(ReadBatch { outcomes });
        }
        for &id in ids {
            if let Some(fault) = st.read_page_faults.get(&id) {
                outcomes.push(Err(fault.to_io_error(id)));
                continue;
            }
            match st.read_live_page(id) {
                Ok(page) => {
                    self.telemetry
                        .read_pages_completed
                        .fetch_add(1, Ordering::Relaxed);
                    self.telemetry
                        .read_bytes
                        .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
                    outcomes.push(Ok(Arc::from(page)));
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
        let mut st = self.state.lock().unwrap();
        if st.offline {
            return Err(IoError::Injected("storage offline".into()));
        }
        if let Some(Some(fault)) = st.write_faults.pop_front() {
            let pid = pages[0].id;
            // For ShortWrite, persist partial prefix (supporting both sub-sector and multi-sector tears) before failing!
            if let InjectedFault::ShortWrite { bytes } = &fault {
                let capped = (*bytes).min(PAGE_SIZE);
                let live_before = st.read_live_page(pid).unwrap_or_else(|_| Box::new(AlignedPage::zeroed()));
                let mut torn = live_before.0;
                torn[..capped].copy_from_slice(&pages[0].data.0[..capped]);
                st.write_seq += 1;
                let seq = st.write_seq;
                let affected_sectors = capped.div_ceil(SECTOR_SIZE).min(SECTORS_PER_PAGE);
                for s in 0..affected_sectors {
                    let mut data = [0u8; SECTOR_SIZE];
                    data.copy_from_slice(&torn[s * SECTOR_SIZE..(s + 1) * SECTOR_SIZE]);
                    st.pending_sectors.push(PendingSectorWrite {
                        page_id: pid,
                        sector_idx: s,
                        data,
                        write_seq: seq,
                    });
                }
            }
            return Err(fault.to_io_error(pid));
        }
        for wp in pages {
            let end_byte = page_offset(wp.id + 1)?;
            if end_byte > st.pending_len {
                st.pending_len = end_byte;
            }
            st.write_seq += 1;
            let seq = st.write_seq;
            for s in 0..SECTORS_PER_PAGE {
                let mut data = [0u8; SECTOR_SIZE];
                data.copy_from_slice(&wp.data.0[s * SECTOR_SIZE..(s + 1) * SECTOR_SIZE]);
                st.pending_sectors.push(PendingSectorWrite {
                    page_id: wp.id,
                    sector_idx: s,
                    data,
                    write_seq: seq,
                });
            }
            st.record_event(TraceEvent::WritePage {
                page_id: wp.id,
                seq,
            });
            self.telemetry.write_pages.fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .write_bytes
                .fetch_add(PAGE_SIZE as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        let mut st = self.state.lock().unwrap();
        if st.offline {
            return Err(IoError::Injected("storage offline".into()));
        }
        if let Some(Some(fault)) = st.sync_faults.pop_front() {
            return Err(fault.to_io_error(0));
        }
        let target_len = st.live_len() as usize;
        if st.stable_media.len() < target_len {
            st.stable_media.resize(target_len, 0);
        }
        let pending = std::mem::take(&mut st.pending_sectors);
        for sec in pending {
            let off = (sec.page_id as usize) * PAGE_SIZE + sec.sector_idx * SECTOR_SIZE;
            if off + SECTOR_SIZE > st.stable_media.len() {
                st.stable_media.resize(off + SECTOR_SIZE, 0);
            }
            st.stable_media[off..off + SECTOR_SIZE].copy_from_slice(&sec.data);
        }
        st.stable_len = st.stable_media.len() as u64;
        st.pending_len = st.stable_len;
        st.sync_seq += 1;
        let sync_seq = st.sync_seq;
        st.record_event(TraceEvent::Sync { sync_seq });
        self.telemetry.sync_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn ensure_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let mut st = self.state.lock().unwrap();
        if st.offline {
            return Err(IoError::Injected("storage offline".into()));
        }
        if target > st.pending_len {
            st.pending_len = target;
        }
        st.record_event(TraceEvent::EnsureLen { pages });
        Ok(())
    }

    fn truncate_len(&self, pages: u64) -> Result<(), IoError> {
        let target = page_offset(pages)?;
        let mut st = self.state.lock().unwrap();
        if st.offline {
            return Err(IoError::Injected("storage offline".into()));
        }
        if target < st.stable_len {
            st.stable_len = target;
            if st.stable_media.len() > target as usize {
                st.stable_media.truncate(target as usize);
            }
        }
        if target < st.pending_len {
            st.pending_len = target;
        }
        st.pending_sectors
            .retain(|s| (s.page_id + 1).saturating_mul(PAGE_SIZE as u64) <= target);
        Ok(())
    }

    fn len_bytes(&self) -> Result<u64, IoError> {
        Ok(self.state.lock().unwrap().live_len())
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
