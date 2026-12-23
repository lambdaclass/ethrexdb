#![forbid(unsafe_code)]

//! Crash-atomic durable folded delta runs (`<db_path>.drun.<seq>.seg` + `<db_path>.drun.manifest`)
//! for high-throughput historical FullSync ingestion on Format v6 `ethrexdb`.
//!
//! Instead of rewriting ~450k–500k random 4 KiB CoW B+tree pages (~1.8–2.0 GiB + `fdatasync`) on
//! every 768-block checkpoint during historical sync, each sealed 768-block prefix is folded into
//! one compact `CommitOverlay` super-chunk and persisted sequentially as a CRC32C-verified `.seg`
//! file (~45–75 MiB), then committed atomically via a CRC32C-verified manifest.
//!
//! ## Crash & Recovery Contract
//! - Every `.seg` file is written to an exclusively created `.tmp.<pid>.<nonce>`, `sync_data()`'d,
//!   and atomically renamed before any manifest references it.
//! - The manifest binds `(db_uuid, base_generation, base_physical_root, base_merkle_root)` and
//!   every referenced segment's `(seq, file_len, crc32c, last_block)`.
//! - First-run (`0 -> 1`) activation uses a 4-step crash-atomic protocol:
//!   1. Write & sync `.drun.<seq>.seg`.
//!   2. Write & sync `.drun.manifest.pending` (leaving `.drun.manifest` absent).
//!   3. Write & sync `RootPage` (`base_generation = prev_gen + 1`, `ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE`).
//!   4. Atomically rename `.drun.manifest.pending -> .drun.manifest` and sync the parent directory.
//! - On reopen:
//!   - If `ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE` is set on the winning root, either `.drun.manifest`
//!     or (after a crash between steps 3 and 4) `.drun.manifest.pending` MUST exist, match
//!     `(db_uuid, base_generation, base_physical_root, base_merkle_root)`, and every segment must
//!     pass length, header, CRC32C, and exact block-chain continuity validation (RW promotes
//!     `.pending -> .manifest`).
//!   - If `ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE` is NOT set:
//!     - If `.drun.manifest` exists, `db_uuid` must match and `winner.generation > manifest.base_generation`
//!       (strictly superseded by a later physical materialization). Any `.drun.manifest` at
//!       `>= winner.generation` (including after a zeroed or corrupt activation root slot) fails
//!       closed without deleting any files.
//!     - If `.drun.manifest` is absent and `.drun.manifest.pending` exists (interrupted activation
//!       before step 3), `db_uuid` must match; RW cleans up the uncommitted sidecars and RO ignores
//!       them, opening cleanly at `winner`.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cache::FastBuildHasher;
use crate::codec::{FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
use crate::db::{DbError, Result};
use crate::io::IoError;
use crate::key::{AccountHash, CompactAnchorPrefix, H256, SlotHash};
use crate::merkle_v2::{StorageAnchorKey, StorageAnchorVal, SubtreeSummary};
use crate::page::PageRef;
use crate::ring::{BlockId, CommitOverlay, OverlayBloom};

const SEG_MAGIC: [u8; 8] = *b"EDBDRUN1";
const SEG_VERSION: u32 = 1;
const MANIFEST_MAGIC: [u8; 8] = *b"EDBDMAN1";
const MANIFEST_VERSION: u32 = 1;

/// Maximum sanity cap on run entries per manifest shared across dispatch, encoder, and decoder.
pub const MAX_MANIFEST_RUNS: usize = 1_024;
/// Maximum sanity cap on individual map entries per segment shared across encoder and decoder.
pub(crate) const MAX_SEG_ENTRIES: usize = 64_000_000;
/// Maximum segment file size accepted before allocating a read buffer (`2 GiB`).
const MAX_SEG_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum manifest file size accepted before allocating a read buffer (`4 MiB`).
const MAX_MANIFEST_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Distinguishes pre-publication manifest write errors (prior manifest untouched, retryable) from
/// post-rename directory-sync errors (publication state ambiguous on disk, writer must taint).
#[derive(Debug)]
pub(crate) enum ManifestWriteError {
    PreRename(DbError),
    PostRenameSync(DbError),
}

#[derive(Debug)]
pub(crate) enum SegmentWriteError {
    TooLarge,
    Other(DbError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeltaRunEntry {
    pub seq: u64,
    pub file_len: u64,
    pub crc32c: u32,
    pub last_block: BlockId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeltaRunManifest {
    pub db_uuid: [u8; 16],
    pub base_generation: u64,
    pub base_physical_root: PageRef,
    pub base_merkle_root: PageRef,
    pub durable_block: BlockId,
    pub next_seq: u64,
    pub runs: Vec<DeltaRunEntry>,
}

pub(crate) fn manifest_path(db_path: &Path) -> PathBuf {
    let mut os = OsString::from(db_path.as_os_str());
    os.push(".drun.manifest");
    PathBuf::from(os)
}

pub(crate) fn pending_manifest_path(db_path: &Path) -> PathBuf {
    let mut os = OsString::from(db_path.as_os_str());
    os.push(".drun.manifest.pending");
    PathBuf::from(os)
}

pub(crate) fn segment_path(db_path: &Path, seq: u64) -> PathBuf {
    let mut os = OsString::from(db_path.as_os_str());
    os.push(format!(".drun.{seq:08}.seg"));
    PathBuf::from(os)
}

/// A temporary path beside `target` that no earlier process used: the process id repeats across
/// container restarts (it is always 1 there), so the nonce is random, written in decimal digits
/// as [`is_owned_delta_sidecar_name`] expects.
fn unique_temp_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let nonce = uuid::Uuid::new_v4().as_u128();
    let mut os = OsString::from(target.as_os_str());
    os.push(format!(".tmp.{pid}.{nonce}"));
    PathBuf::from(os)
}

fn resolve_parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn io_err(e: std::io::Error) -> DbError {
    DbError::Io(IoError::Os(e))
}

fn corrupt(msg: impl Into<String>) -> DbError {
    DbError::Io(IoError::Os(std::io::Error::new(
        ErrorKind::InvalidData,
        msg.into(),
    )))
}

pub(crate) fn sync_parent_dir(path: &Path) -> Result<()> {
    let parent = resolve_parent_dir(path);
    let dir = File::open(parent).map_err(io_err)?;
    dir.sync_all().map_err(io_err)?;
    Ok(())
}

/// Returns `true` iff `name` is an exact EthrexDB delta-run sidecar filename belonging to
/// `base_name` (`.drun.manifest`, `.drun.<8+ digits>.seg`, or a `.tmp.<pid>.<nonce>` of either).
/// Uses OS-native byte comparisons where possible and never matches unrelated backup names.
pub fn is_owned_delta_sidecar_name(base_name: &OsStr, candidate_name: &OsStr) -> bool {
    let base_bytes = base_name.as_encoded_bytes();
    let cand_bytes = candidate_name.as_encoded_bytes();
    let Some(rest) = cand_bytes.strip_prefix(base_bytes) else {
        return false;
    };
    let Some(suffix) = rest.strip_prefix(b".drun.") else {
        return false;
    };
    let suffix = if let Some(pos) = suffix.windows(5).position(|w| w == b".tmp.") {
        let tail = &suffix[pos + 5..];
        let mut parts = tail.split(|&b| b == b'.');
        let (Some(p1), Some(p2), None) = (parts.next(), parts.next(), parts.next()) else {
            return false;
        };
        if p1.is_empty()
            || p2.is_empty()
            || !p1.iter().all(u8::is_ascii_digit)
            || !p2.iter().all(u8::is_ascii_digit)
        {
            return false;
        }
        &suffix[..pos]
    } else {
        suffix
    };
    if suffix == b"manifest" || suffix == b"manifest.pending" {
        return true;
    }
    if let Some(digits) = suffix.strip_suffix(b".seg") {
        return digits.len() >= 8 && digits.iter().all(u8::is_ascii_digit);
    }
    false
}

/// Returns `Ok(true)` if any directory entry exists at `path` (including dangling symlinks),
/// `Ok(false)` only on `ErrorKind::NotFound`, and propagates all other OS errors.
pub(crate) fn path_entry_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io_err(e)),
    }
}

/// Strictly anchor an output file path to its canonicalized parent directory, rejecting paths
/// with trailing directory separators (e.g. `"state.dat/"`), missing filenames, or unresolvable
/// parent directories (never silently returning a relative path).
pub(crate) fn anchor_strict_output_path(path: &Path) -> Result<PathBuf> {
    let raw = path.as_os_str().as_encoded_bytes();
    let ends_with_sep_or_dot = raw.is_empty()
        || raw == b"."
        || raw == b".."
        || raw.ends_with(b"/")
        || raw.ends_with(b"/.")
        || raw.ends_with(b"/..")
        || (cfg!(windows)
            && (raw.ends_with(b"\\") || raw.ends_with(b"\\.") || raw.ends_with(b"\\..")));
    if ends_with_sep_or_dot {
        return Err(DbError::Io(IoError::Os(std::io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "output path must name a file, not a directory: {}",
                path.display()
            ),
        ))));
    }
    let name = path.file_name().ok_or_else(|| {
        DbError::Io(IoError::Os(std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("output path missing file name: {}", path.display()),
        )))
    })?;
    let abs_parent = fs::canonicalize(resolve_parent_dir(path)).map_err(io_err)?;
    Ok(abs_parent.join(name))
}

/// Resolve `path` to an absolute path anchored to its canonicalized parent directory so later
/// `std::env::set_current_dir` calls can never detach sidecar I/O from the open backing file.
pub(crate) fn anchor_sidecar_base_path(path: &Path) -> PathBuf {
    let parent = resolve_parent_dir(path);
    match (fs::canonicalize(parent), path.file_name()) {
        (Ok(abs_parent), Some(name)) => abs_parent.join(name),
        _ => {
            if path.is_absolute() {
                path.to_path_buf()
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(path))
                    .unwrap_or_else(|_| path.to_path_buf())
            }
        }
    }
}

/// Returns `true` iff `candidate` resolves inside the same parent directory and matches an owned
/// delta-run sidecar name for `db_path` (including case-insensitive matches on case-insensitive
/// filesystems and existing inode aliases on Unix).
pub fn is_delta_sidecar_destination(db_path: &Path, candidate: &Path) -> bool {
    let (Some(base_name), Some(cand_name)) = (db_path.file_name(), candidate.file_name()) else {
        return false;
    };
    let db_parent = resolve_parent_dir(db_path);
    let cand_parent = resolve_parent_dir(candidate);
    let same_dir = if db_parent == cand_parent {
        true
    } else {
        match (fs::canonicalize(db_parent), fs::canonicalize(cand_parent)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    };
    if same_dir {
        if is_owned_delta_sidecar_name(base_name, cand_name) {
            return true;
        }
        // Also catch case-folded ASCII variants (e.g. `.DRUN.MANIFEST`) on case-insensitive FS.
        if let (Some(base_str), Some(cand_str)) = (base_name.to_str(), cand_name.to_str()) {
            let base_low = OsString::from(base_str.to_ascii_lowercase());
            let cand_low = OsString::from(cand_str.to_ascii_lowercase());
            if is_owned_delta_sidecar_name(&base_low, &cand_low) {
                return true;
            }
        }
    }
    // Check live inode aliasing against existing owned sidecars (catches symlinks/hardlinks/case).
    #[cfg(unix)]
    if let Ok(cand_meta) = fs::metadata(candidate) {
        use std::os::unix::fs::MetadataExt;
        let cand_id = (cand_meta.dev(), cand_meta.ino());
        if let Ok(entries) = fs::read_dir(db_parent) {
            for entry in entries.flatten() {
                if is_owned_delta_sidecar_name(base_name, &entry.file_name())
                    && let Ok(em) = fs::metadata(entry.path())
                    && (em.dev(), em.ino()) == cand_id
                {
                    return true;
                }
            }
        }
    }
    false
}

fn checked_map_with_capacity<K: Eq + std::hash::Hash, V>(
    count: usize,
    remaining_bytes: usize,
    min_entry_bytes: usize,
    label: &str,
) -> Result<HashMap<K, V, FastBuildHasher>> {
    if count > MAX_SEG_ENTRIES {
        return Err(corrupt(format!("delta run {label} exceeds cap")));
    }
    let min_needed = count
        .checked_mul(min_entry_bytes)
        .ok_or_else(|| corrupt(format!("delta run {label} byte-size overflow")))?;
    if min_needed > remaining_bytes {
        return Err(corrupt(format!(
            "delta run {label} count {count} exceeds remaining payload bytes ({remaining_bytes})"
        )));
    }
    let mut map = HashMap::with_hasher(FastBuildHasher);
    map.try_reserve(count).map_err(|_| {
        corrupt(format!(
            "delta run {label} allocation failed for {count} entries"
        ))
    })?;
    Ok(map)
}

fn write_block_id(out: &mut Vec<u8>, b: BlockId) {
    out.extend_from_slice(&b.number.to_le_bytes());
    out.extend_from_slice(b.hash.as_bytes());
    out.extend_from_slice(b.state_root.as_bytes());
}

fn read_bytes<'a>(cur: &mut &'a [u8], len: usize, label: &str) -> Result<&'a [u8]> {
    if cur.len() < len {
        return Err(corrupt(format!(
            "delta run truncated while reading {label}: need {len}, have {}",
            cur.len()
        )));
    }
    let (head, tail) = cur.split_at(len);
    *cur = tail;
    Ok(head)
}

fn read_u8(cur: &mut &[u8], label: &str) -> Result<u8> {
    Ok(read_bytes(cur, 1, label)?[0])
}

fn read_u16(cur: &mut &[u8], label: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(
        read_bytes(cur, 2, label)?.try_into().unwrap(),
    ))
}

fn read_u32(cur: &mut &[u8], label: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(
        read_bytes(cur, 4, label)?.try_into().unwrap(),
    ))
}

fn read_u64(cur: &mut &[u8], label: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(
        read_bytes(cur, 8, label)?.try_into().unwrap(),
    ))
}

fn read_h256(cur: &mut &[u8], label: &str) -> Result<H256> {
    let mut buf = [0u8; 32];
    buf.copy_from_slice(read_bytes(cur, 32, label)?);
    Ok(H256(buf))
}

fn read_block_id(cur: &mut &[u8], label: &str) -> Result<BlockId> {
    let number = read_u64(cur, label)?;
    let hash = read_h256(cur, label)?;
    let state_root = read_h256(cur, label)?;
    Ok(BlockId {
        number,
        hash,
        state_root,
    })
}

fn read_page_ref(cur: &mut &[u8], label: &str) -> Result<PageRef> {
    let id = read_u64(cur, label)?;
    let birth_generation = read_u64(cur, label)?;
    Ok(PageRef {
        id,
        birth_generation,
    })
}

fn write_page_ref(out: &mut Vec<u8>, r: PageRef) {
    out.extend_from_slice(&r.id.to_le_bytes());
    out.extend_from_slice(&r.birth_generation.to_le_bytes());
}

fn encode_summary(out: &mut Vec<u8>, summary: &SubtreeSummary) -> Result<()> {
    let enc = summary.encode_v4_staging();
    let len = u32::try_from(enc.len())
        .map_err(|_| corrupt("delta run summary length exceeds u32::MAX"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&enc);
    Ok(())
}

fn decode_summary(cur: &mut &[u8], label: &str) -> Result<SubtreeSummary> {
    let len = read_u32(cur, label)? as usize;
    let bytes = read_bytes(cur, len, label)?;
    SubtreeSummary::decode_v6_staging(bytes)
        .map_err(|e| corrupt(format!("delta run invalid summary in {label}: {e}")))
}

fn check_encode_count(len: usize, label: &str) -> Result<u32> {
    if len > MAX_SEG_ENTRIES {
        return Err(corrupt(format!(
            "delta run {label} count {len} exceeds MAX_SEG_ENTRIES ({MAX_SEG_ENTRIES})"
        )));
    }
    u32::try_from(len).map_err(|_| corrupt(format!("{label} count overflow")))
}

/// Encode a Format v6 folded `CommitOverlay` into a self-verifying CRC32C segment buffer.
pub(crate) fn encode_segment(
    db_uuid: [u8; 16],
    base_generation: u64,
    seq: u64,
    overlay: &CommitOverlay,
) -> Result<(Vec<u8>, u32)> {
    let est = 256
        + overlay.wiped_owners.len() * 40
        + overlay.accounts.len() * 112
        + overlay.account_anchor_locs.len() * 33
        + overlay.storage_slots.len() * 96
        + (overlay.state_anchors.len() + overlay.state_anchors_colocated.len()) * 96
        + (overlay.storage_anchors.len() + overlay.storage_anchors_colocated.len()) * 136
        + overlay.state_anchors_l3.len() * 96;
    let mut out = Vec::with_capacity(est);

    out.extend_from_slice(&SEG_MAGIC);
    out.extend_from_slice(&SEG_VERSION.to_le_bytes());
    out.extend_from_slice(&db_uuid);
    out.extend_from_slice(&base_generation.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    write_block_id(&mut out, overlay.block);
    write_block_id(&mut out, overlay.parent);

    // 1. wiped_owners
    let n_wiped = check_encode_count(overlay.wiped_owners.len(), "wiped_owners")?;
    out.extend_from_slice(&n_wiped.to_le_bytes());
    for (&acct, &sgen) in &overlay.wiped_owners {
        out.extend_from_slice(acct.0.as_bytes());
        out.extend_from_slice(&sgen.to_le_bytes());
    }

    // 2. accounts
    let n_accts = check_encode_count(overlay.accounts.len(), "accounts")?;
    out.extend_from_slice(&n_accts.to_le_bytes());
    for (&acct, row_opt) in &overlay.accounts {
        out.extend_from_slice(acct.0.as_bytes());
        match row_opt {
            None => out.push(0),
            Some(row) => {
                out.push(1);
                let loc = overlay
                    .account_anchor_locs
                    .get(&acct)
                    .copied()
                    .unwrap_or(StorageAnchorLoc::Unknown);
                let enc = row.encode_v6(loc);
                let len = u16::try_from(enc.len())
                    .map_err(|_| corrupt("encoded FlatAccountRow exceeds u16::MAX"))?;
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&enc);
            }
        }
    }

    // 3. account_anchor_locs (including entries whose account wasn't modified in `accounts`)
    let n_locs = check_encode_count(overlay.account_anchor_locs.len(), "account_anchor_locs")?;
    out.extend_from_slice(&n_locs.to_le_bytes());
    for (&acct, &loc) in &overlay.account_anchor_locs {
        out.extend_from_slice(acct.0.as_bytes());
        out.push(loc.to_flag_bits());
    }

    // 4. storage_slots
    let n_slots = check_encode_count(overlay.storage_slots.len(), "storage_slots")?;
    out.extend_from_slice(&n_slots.to_le_bytes());
    for (&(acct, slot), row_opt) in &overlay.storage_slots {
        out.extend_from_slice(acct.0.as_bytes());
        out.extend_from_slice(slot.0.as_bytes());
        match row_opt {
            None => out.push(0),
            Some(row) => {
                out.push(1);
                let enc = row.encode()?;
                let len = u16::try_from(enc.len())
                    .map_err(|_| corrupt("encoded FlatStorageRow exceeds u16::MAX"))?;
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&enc);
            }
        }
    }

    // 5. state_anchors & state_anchors_colocated
    for map in [&overlay.state_anchors, &overlay.state_anchors_colocated] {
        let n = check_encode_count(map.len(), "state_anchors")?;
        out.extend_from_slice(&n.to_le_bytes());
        for (&prefix, val_opt) in map {
            out.extend_from_slice(&prefix.raw_u32().to_le_bytes());
            match val_opt {
                None => out.push(0),
                Some(summary) => {
                    out.push(1);
                    encode_summary(&mut out, summary)?;
                }
            }
        }
    }

    // 6. storage_anchors & storage_anchors_colocated
    for map in [&overlay.storage_anchors, &overlay.storage_anchors_colocated] {
        let n = check_encode_count(map.len(), "storage_anchors")?;
        out.extend_from_slice(&n.to_le_bytes());
        for (&(acct, prefix), val_opt) in map {
            out.extend_from_slice(acct.0.as_bytes());
            out.extend_from_slice(&prefix.raw_u32().to_le_bytes());
            match val_opt {
                None => out.push(0),
                Some((sgen, summary)) => {
                    out.push(1);
                    out.extend_from_slice(&sgen.to_le_bytes());
                    encode_summary(&mut out, summary)?;
                }
            }
        }
    }

    // 7. state_anchors_l3
    let n_l3 = u32::try_from(overlay.state_anchors_l3.len())
        .map_err(|_| corrupt("state_anchors_l3 count overflow"))?;
    out.extend_from_slice(&n_l3.to_le_bytes());
    for (bucket_idx, summary) in &overlay.state_anchors_l3 {
        let b = u16::try_from(*bucket_idx).map_err(|_| corrupt("l3 bucket_idx overflow"))?;
        out.extend_from_slice(&b.to_le_bytes());
        encode_summary(&mut out, summary)?;
    }

    // 8. state_level1
    match &overlay.state_level1 {
        None => out.push(0),
        Some(level1) => {
            out.push(1);
            for summary in level1.iter() {
                encode_summary(&mut out, summary)?;
            }
        }
    }

    let crc = crc32c::crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok((out, crc))
}

/// Decode and strictly validate a Format v6 folded `CommitOverlay` segment buffer.
pub(crate) fn decode_segment(
    bytes: &[u8],
    expected_uuid: [u8; 16],
    expected_base_gen: u64,
    expected_seq: u64,
    expected_crc: Option<u32>,
) -> Result<CommitOverlay> {
    if bytes.len() < 8 + 4 + 16 + 8 + 8 + 4 {
        return Err(corrupt("delta run segment too short"));
    }
    let (payload, crc_tail) = bytes.split_at(bytes.len() - 4);
    let stored_crc = u32::from_le_bytes(crc_tail.try_into().unwrap());
    let actual_crc = crc32c::crc32c(payload);
    if stored_crc != actual_crc {
        return Err(corrupt(format!(
            "delta run segment CRC mismatch: stored {stored_crc:#010x}, actual {actual_crc:#010x}"
        )));
    }
    if let Some(exp) = expected_crc
        && exp != stored_crc
    {
        return Err(corrupt(format!(
            "delta run segment manifest CRC mismatch: manifest {exp:#010x}, file {stored_crc:#010x}"
        )));
    }

    let mut cur = payload;
    let magic = read_bytes(&mut cur, 8, "magic")?;
    if magic != SEG_MAGIC {
        return Err(corrupt("delta run segment bad magic"));
    }
    let version = read_u32(&mut cur, "version")?;
    if version != SEG_VERSION {
        return Err(corrupt(format!(
            "delta run segment unsupported version {version}"
        )));
    }
    let uuid = read_bytes(&mut cur, 16, "db_uuid")?;
    if uuid != expected_uuid {
        return Err(corrupt("delta run segment db_uuid mismatch"));
    }
    let base_gen = read_u64(&mut cur, "base_generation")?;
    if base_gen != expected_base_gen {
        return Err(corrupt(format!(
            "delta run segment base_generation mismatch: expected {expected_base_gen}, got {base_gen}"
        )));
    }
    let seq = read_u64(&mut cur, "seq")?;
    if seq != expected_seq {
        return Err(corrupt(format!(
            "delta run segment seq mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    let block = read_block_id(&mut cur, "block")?;
    let parent = read_block_id(&mut cur, "parent")?;

    // 1. wiped_owners
    let n_wiped = read_u32(&mut cur, "n_wiped")? as usize;
    let mut wiped_owners = checked_map_with_capacity(n_wiped, cur.len(), 40, "wiped_owners")?;
    for _ in 0..n_wiped {
        let acct = AccountHash(read_h256(&mut cur, "wiped acct")?);
        let sgen = read_u64(&mut cur, "wiped gen")?;
        wiped_owners.insert(acct, sgen);
    }

    // 2. accounts
    let n_accts = read_u32(&mut cur, "n_accts")? as usize;
    let mut accounts = checked_map_with_capacity(n_accts, cur.len(), 33, "accounts")?;
    for _ in 0..n_accts {
        let acct = AccountHash(read_h256(&mut cur, "acct")?);
        match read_u8(&mut cur, "acct present")? {
            0 => {
                accounts.insert(acct, None);
            }
            1 => {
                let len = read_u16(&mut cur, "acct len")? as usize;
                let raw = read_bytes(&mut cur, len, "acct bytes")?;
                let (row, _) = FlatAccountRow::decode_v6(raw)
                    .map_err(|e| corrupt(format!("delta run invalid account row: {e}")))?;
                accounts.insert(acct, Some(row));
            }
            tag => return Err(corrupt(format!("delta run invalid acct tag {tag}"))),
        }
    }

    // 3. account_anchor_locs
    let n_locs = read_u32(&mut cur, "n_locs")? as usize;
    let mut account_anchor_locs =
        checked_map_with_capacity(n_locs, cur.len(), 33, "account_anchor_locs")?;
    for _ in 0..n_locs {
        let acct = AccountHash(read_h256(&mut cur, "loc acct")?);
        let bits = read_u8(&mut cur, "loc bits")?;
        account_anchor_locs.insert(acct, StorageAnchorLoc::from_flags(bits));
    }

    // 4. storage_slots
    let n_slots = read_u32(&mut cur, "n_slots")? as usize;
    let mut storage_slots = checked_map_with_capacity(n_slots, cur.len(), 65, "storage_slots")?;
    for _ in 0..n_slots {
        let acct = AccountHash(read_h256(&mut cur, "slot acct")?);
        let slot = SlotHash(read_h256(&mut cur, "slot hash")?);
        match read_u8(&mut cur, "slot present")? {
            0 => {
                storage_slots.insert((acct, slot), None);
            }
            1 => {
                let len = read_u16(&mut cur, "slot len")? as usize;
                let raw = read_bytes(&mut cur, len, "slot bytes")?;
                let row = FlatStorageRow::decode(raw)
                    .map_err(|e| corrupt(format!("delta run invalid storage row: {e}")))?;
                storage_slots.insert((acct, slot), Some(row));
            }
            tag => return Err(corrupt(format!("delta run invalid slot tag {tag}"))),
        }
    }

    // 5. state_anchors & state_anchors_colocated
    let mut decode_state_anc = |label: &str| -> Result<
        HashMap<CompactAnchorPrefix, Option<SubtreeSummary>, FastBuildHasher>,
    > {
        let n = read_u32(&mut cur, label)? as usize;
        let mut map = checked_map_with_capacity(n, cur.len(), 5, label)?;
        for _ in 0..n {
            let raw = read_u32(&mut cur, label)?;
            let prefix = CompactAnchorPrefix::from_raw_u32(raw)
                .ok_or_else(|| corrupt(format!("delta run invalid prefix in {label}")))?;
            match read_u8(&mut cur, label)? {
                0 => {
                    map.insert(prefix, None);
                }
                1 => {
                    let s = decode_summary(&mut cur, label)?;
                    map.insert(prefix, Some(s));
                }
                tag => return Err(corrupt(format!("delta run invalid tag {tag} in {label}"))),
            }
        }
        Ok(map)
    };
    let state_anchors = decode_state_anc("state_anchors")?;
    let state_anchors_colocated = decode_state_anc("state_anchors_colocated")?;

    // 6. storage_anchors & storage_anchors_colocated
    let mut decode_stor_anc =
        |label: &str| -> Result<HashMap<StorageAnchorKey, StorageAnchorVal, FastBuildHasher>> {
            let n = read_u32(&mut cur, label)? as usize;
            let mut map = checked_map_with_capacity(n, cur.len(), 37, label)?;
            for _ in 0..n {
                let acct = AccountHash(read_h256(&mut cur, label)?);
                let raw = read_u32(&mut cur, label)?;
                let prefix = CompactAnchorPrefix::from_raw_u32(raw)
                    .ok_or_else(|| corrupt(format!("delta run invalid prefix in {label}")))?;
                match read_u8(&mut cur, label)? {
                    0 => {
                        map.insert((acct, prefix), None);
                    }
                    1 => {
                        let sgen = read_u64(&mut cur, label)?;
                        let s = decode_summary(&mut cur, label)?;
                        map.insert((acct, prefix), Some((sgen, s)));
                    }
                    tag => return Err(corrupt(format!("delta run invalid tag {tag} in {label}"))),
                }
            }
            Ok(map)
        };
    let storage_anchors = decode_stor_anc("storage_anchors")?;
    let storage_anchors_colocated = decode_stor_anc("storage_anchors_colocated")?;

    // 7. state_anchors_l3
    let n_l3 = read_u32(&mut cur, "n_l3")? as usize;
    if n_l3 > 4096 {
        return Err(corrupt("delta run state_anchors_l3 exceeds 4096"));
    }
    let mut state_anchors_l3 = Vec::with_capacity(n_l3);
    for _ in 0..n_l3 {
        let idx = read_u16(&mut cur, "l3 idx")? as usize;
        if idx >= 4096 {
            return Err(corrupt("delta run l3 bucket index out of range"));
        }
        let s = decode_summary(&mut cur, "l3 summary")?;
        state_anchors_l3.push((idx, s));
    }

    // 8. state_level1
    let state_level1 = match read_u8(&mut cur, "state_level1 present")? {
        0 => None,
        1 => {
            let mut items = Vec::with_capacity(16);
            for _ in 0..16 {
                items.push(decode_summary(&mut cur, "state_level1")?);
            }
            let arr: [SubtreeSummary; 16] = items
                .try_into()
                .map_err(|_| corrupt("delta run state_level1 length mismatch"))?;
            Some(Arc::new(arr))
        }
        tag => return Err(corrupt(format!("delta run invalid state_level1 tag {tag}"))),
    };

    if !cur.is_empty() {
        return Err(corrupt(format!(
            "delta run segment has {} trailing bytes",
            cur.len()
        )));
    }

    let mut overlay = CommitOverlay {
        block,
        parent,
        state_nodes: HashMap::with_hasher(FastBuildHasher),
        accounts,
        wiped_owners,
        storage_nodes: HashMap::with_hasher(FastBuildHasher),
        storage_slots,
        state_anchors,
        state_anchors_colocated,
        storage_anchors,
        storage_anchors_colocated,
        account_anchor_locs,
        accounts_sorted: Vec::new(),
        accounts_prefix_u64: Vec::new(),
        accounts_d2_offsets: None,
        storage_by_account: HashMap::with_hasher(FastBuildHasher),
        state_anchors_l3,
        state_level1,
        bloom: Box::new(OverlayBloom::default()),
        approx_bytes: 0,
        chunk_lease: None,
    };
    overlay.build_range_indexes();
    overlay.approx_bytes = overlay.estimate_bytes();
    Ok(overlay)
}

/// Durably write one delta run segment file atomically and return its manifest metadata entry.
pub(crate) fn write_segment_atomic(
    db_path: &Path,
    db_uuid: [u8; 16],
    base_generation: u64,
    seq: u64,
    overlay: &CommitOverlay,
) -> std::result::Result<DeltaRunEntry, SegmentWriteError> {
    let (buf, crc) =
        encode_segment(db_uuid, base_generation, seq, overlay).map_err(SegmentWriteError::Other)?;
    if buf.len() as u64 > MAX_SEG_FILE_BYTES {
        return Err(SegmentWriteError::TooLarge);
    }
    let target = segment_path(db_path, seq);
    let tmp = unique_temp_path(&target);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| SegmentWriteError::Other(io_err(e)))?;
    let write_res = (|| -> Result<()> {
        file.write_all(&buf).map_err(io_err)?;
        file.sync_data().map_err(io_err)?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(SegmentWriteError::Other(err));
    }
    if let Err(err) = fs::rename(&tmp, &target).map_err(io_err) {
        let _ = fs::remove_file(&tmp);
        return Err(SegmentWriteError::Other(err));
    }
    sync_parent_dir(&target).map_err(SegmentWriteError::Other)?;
    Ok(DeltaRunEntry {
        seq,
        file_len: buf.len() as u64,
        crc32c: crc,
        last_block: overlay.block,
    })
}

pub(crate) fn encode_manifest(m: &DeltaRunManifest) -> Result<Vec<u8>> {
    if m.runs.is_empty() || m.runs.len() > MAX_MANIFEST_RUNS {
        return Err(corrupt(format!(
            "delta run manifest run count {} outside 1..={MAX_MANIFEST_RUNS}",
            m.runs.len()
        )));
    }
    let n = u32::try_from(m.runs.len()).map_err(|_| corrupt("manifest run count overflow"))?;
    let mut out = Vec::with_capacity(256 + m.runs.len() * 96);
    out.extend_from_slice(&MANIFEST_MAGIC);
    out.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
    out.extend_from_slice(&m.db_uuid);
    out.extend_from_slice(&m.base_generation.to_le_bytes());
    write_page_ref(&mut out, m.base_physical_root);
    write_page_ref(&mut out, m.base_merkle_root);
    write_block_id(&mut out, m.durable_block);
    out.extend_from_slice(&m.next_seq.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    for r in &m.runs {
        out.extend_from_slice(&r.seq.to_le_bytes());
        out.extend_from_slice(&r.file_len.to_le_bytes());
        out.extend_from_slice(&r.crc32c.to_le_bytes());
        write_block_id(&mut out, r.last_block);
    }
    let crc = crc32c::crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

pub(crate) fn decode_manifest(bytes: &[u8]) -> Result<DeltaRunManifest> {
    if bytes.len() < 8 + 4 + 16 + 8 + 16 + 16 + 72 + 8 + 4 + 4 {
        return Err(corrupt("delta run manifest too short"));
    }
    let (payload, crc_tail) = bytes.split_at(bytes.len() - 4);
    let stored_crc = u32::from_le_bytes(crc_tail.try_into().unwrap());
    let actual_crc = crc32c::crc32c(payload);
    if stored_crc != actual_crc {
        return Err(corrupt(format!(
            "delta run manifest CRC mismatch: stored {stored_crc:#010x}, actual {actual_crc:#010x}"
        )));
    }
    let mut cur = payload;
    if read_bytes(&mut cur, 8, "manifest magic")? != MANIFEST_MAGIC {
        return Err(corrupt("delta run manifest bad magic"));
    }
    let ver = read_u32(&mut cur, "manifest version")?;
    if ver != MANIFEST_VERSION {
        return Err(corrupt(format!(
            "delta run manifest unsupported version {ver}"
        )));
    }
    let mut db_uuid = [0u8; 16];
    db_uuid.copy_from_slice(read_bytes(&mut cur, 16, "manifest db_uuid")?);
    let base_generation = read_u64(&mut cur, "manifest base_generation")?;
    let base_physical_root = read_page_ref(&mut cur, "manifest base_physical_root")?;
    let base_merkle_root = read_page_ref(&mut cur, "manifest base_merkle_root")?;
    let durable_block = read_block_id(&mut cur, "manifest durable_block")?;
    let next_seq = read_u64(&mut cur, "manifest next_seq")?;
    let n = read_u32(&mut cur, "manifest run_count")? as usize;
    if n == 0 || n > MAX_MANIFEST_RUNS {
        return Err(corrupt(format!(
            "delta run manifest run count {n} outside 1..={MAX_MANIFEST_RUNS}"
        )));
    }
    let min_bytes = n
        .checked_mul(92)
        .ok_or_else(|| corrupt("manifest size overflow"))?;
    if cur.len() != min_bytes {
        return Err(corrupt(
            "delta run manifest length disagrees with run count",
        ));
    }
    let mut runs: Vec<DeltaRunEntry> = Vec::new();
    runs.try_reserve(n)
        .map_err(|_| corrupt("delta run manifest allocation failed"))?;
    for idx in 0..n {
        let seq = read_u64(&mut cur, "run seq")?;
        let file_len = read_u64(&mut cur, "run file_len")?;
        if file_len == 0 || file_len > MAX_SEG_FILE_BYTES {
            return Err(corrupt("delta run manifest entry file_len out of range"));
        }
        let crc32c = read_u32(&mut cur, "run crc32c")?;
        let last_block = read_block_id(&mut cur, "run last_block")?;
        if let Some(prev) = runs.last() {
            let expected_seq = prev
                .seq
                .checked_add(1)
                .ok_or_else(|| corrupt("delta run manifest seq overflow"))?;
            if seq != expected_seq {
                return Err(corrupt(format!(
                    "delta run manifest non-consecutive seq at index {idx}: expected {expected_seq}, got {seq}"
                )));
            }
            if last_block.number <= prev.last_block.number {
                return Err(corrupt(format!(
                    "delta run manifest non-advancing block height at index {idx}: {} <= {}",
                    last_block.number, prev.last_block.number
                )));
            }
        }
        runs.push(DeltaRunEntry {
            seq,
            file_len,
            crc32c,
            last_block,
        });
    }
    let last = runs.last().expect("runs verified non-empty");
    if last.last_block != durable_block {
        return Err(corrupt(
            "delta run manifest durable_block disagrees with final run",
        ));
    }
    let expected_next_seq = last
        .seq
        .checked_add(1)
        .ok_or_else(|| corrupt("delta run manifest next_seq overflow"))?;
    if next_seq != expected_next_seq {
        return Err(corrupt(format!(
            "delta run manifest next_seq mismatch: expected {expected_next_seq}, got {next_seq}"
        )));
    }
    Ok(DeltaRunManifest {
        db_uuid,
        base_generation,
        base_physical_root,
        base_merkle_root,
        durable_block,
        next_seq,
        runs,
    })
}

fn write_manifest_to_target(
    target: &Path,
    manifest: &DeltaRunManifest,
) -> std::result::Result<(), ManifestWriteError> {
    let buf = encode_manifest(manifest).map_err(ManifestWriteError::PreRename)?;
    let tmp = unique_temp_path(target);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| ManifestWriteError::PreRename(io_err(e)))?;
    let write_res = (|| -> Result<()> {
        file.write_all(&buf).map_err(io_err)?;
        file.sync_all().map_err(io_err)?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(ManifestWriteError::PreRename(err));
    }
    if let Err(err) = fs::rename(&tmp, target).map_err(io_err) {
        let _ = fs::remove_file(&tmp);
        return Err(ManifestWriteError::PreRename(err));
    }
    if let Err(err) = sync_parent_dir(target) {
        return Err(ManifestWriteError::PostRenameSync(err));
    }
    Ok(())
}

pub(crate) fn write_manifest_atomic(
    db_path: &Path,
    manifest: &DeltaRunManifest,
) -> std::result::Result<(), ManifestWriteError> {
    write_manifest_to_target(&manifest_path(db_path), manifest)
}

pub(crate) fn write_pending_manifest_atomic(
    db_path: &Path,
    manifest: &DeltaRunManifest,
) -> std::result::Result<(), ManifestWriteError> {
    write_manifest_to_target(&pending_manifest_path(db_path), manifest)
}

pub(crate) fn promote_pending_manifest(db_path: &Path) -> Result<()> {
    let pending = pending_manifest_path(db_path);
    let target = manifest_path(db_path);
    fs::rename(&pending, &target).map_err(io_err)?;
    sync_parent_dir(&target)?;
    Ok(())
}

fn read_manifest_file_if_present(path: &Path) -> Result<Option<DeltaRunManifest>> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(e)),
    };
    let len = file.metadata().map_err(io_err)?.len();
    if len > MAX_MANIFEST_FILE_BYTES {
        return Err(corrupt(format!(
            "delta run manifest {} exceeds MAX_MANIFEST_FILE_BYTES ({len} B)",
            path.display()
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len as usize)
        .map_err(|_| corrupt("delta run manifest read allocation failed"))?;
    file.read_to_end(&mut buf).map_err(io_err)?;
    decode_manifest(&buf).map(Some)
}

pub(crate) fn read_manifest_if_present(db_path: &Path) -> Result<Option<DeltaRunManifest>> {
    read_manifest_file_if_present(&manifest_path(db_path))
}

pub(crate) fn read_pending_manifest_if_present(db_path: &Path) -> Result<Option<DeltaRunManifest>> {
    read_manifest_file_if_present(&pending_manifest_path(db_path))
}

pub(crate) fn load_segment(
    db_path: &Path,
    db_uuid: [u8; 16],
    base_generation: u64,
    entry: &DeltaRunEntry,
) -> Result<CommitOverlay> {
    if entry.file_len == 0 || entry.file_len > MAX_SEG_FILE_BYTES {
        return Err(corrupt(format!(
            "delta run segment seq {} file_len {} out of bounds",
            entry.seq, entry.file_len
        )));
    }
    let path = segment_path(db_path, entry.seq);
    let mut file = File::open(&path).map_err(io_err)?;
    let meta_len = file.metadata().map_err(io_err)?.len();
    if meta_len != entry.file_len {
        return Err(corrupt(format!(
            "delta run segment {} size mismatch: manifest {}, disk {}",
            path.display(),
            entry.file_len,
            meta_len
        )));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(meta_len as usize)
        .map_err(|_| corrupt("delta run segment read allocation failed"))?;
    file.read_to_end(&mut bytes).map_err(io_err)?;
    if bytes.len() as u64 != entry.file_len {
        return Err(corrupt(format!(
            "delta run segment {} read length mismatch: manifest {}, read {}",
            path.display(),
            entry.file_len,
            bytes.len()
        )));
    }
    let ov = decode_segment(
        &bytes,
        db_uuid,
        base_generation,
        entry.seq,
        Some(entry.crc32c),
    )?;
    if ov.block != entry.last_block {
        return Err(corrupt(format!(
            "delta run segment {} last_block mismatch",
            path.display()
        )));
    }
    Ok(ov)
}

/// Remove the manifest and all exact owned `.drun.<seq>.seg` / `.tmp.<pid>.<nonce>` files for
/// `db_path` (never matching unrelated filenames that merely share a prefix).
///
/// Propagates removal errors on the authoritative manifest and parent-directory sync errors so
/// callers cannot proceed with a generation change while an authoritative manifest still exists.
pub fn cleanup_all_files(db_path: &Path) -> Result<()> {
    let mpath = manifest_path(db_path);
    let ppath = pending_manifest_path(db_path);
    let mut removed_any = false;
    for path in [&mpath, &ppath] {
        match fs::remove_file(path) {
            Ok(()) => removed_any = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(e)),
        }
    }
    removed_any |= remove_owned_sidecars(db_path, |_| true)?;
    if removed_any {
        sync_parent_dir(&mpath)?;
    }
    Ok(())
}

/// Removes the temporary files a crash left while writing a segment or a manifest, and nothing
/// else. No manifest references one, so they only take space.
///
/// Only for a writable open, which holds the exclusive lock on the database file: nobody else
/// can be writing one of them.
pub(crate) fn cleanup_stale_temp_files(db_path: &Path) -> Result<()> {
    let is_temp = |suffix: &[u8]| suffix.windows(5).any(|window| window == b".tmp.");
    if remove_owned_sidecars(db_path, is_temp)? {
        sync_parent_dir(db_path)?;
    }
    Ok(())
}

/// Removes the sidecar files of `db_path` that `select` picks by what follows the database's
/// file name in theirs, and returns whether there was any.
fn remove_owned_sidecars(db_path: &Path, select: impl Fn(&[u8]) -> bool) -> Result<bool> {
    let Some(base_name) = db_path.file_name() else {
        return Ok(false);
    };
    let entries = match fs::read_dir(resolve_parent_dir(db_path)) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(io_err(e)),
    };
    let mut removed_any = false;
    for entry in entries {
        let entry = entry.map_err(io_err)?;
        let name = entry.file_name();
        let suffix = name.as_encoded_bytes().get(base_name.len()..);
        if is_owned_delta_sidecar_name(base_name, &name) && suffix.is_some_and(&select) {
            match fs::remove_file(entry.path()) {
                Ok(()) => removed_any = true,
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(e)),
            }
        }
    }
    Ok(removed_any)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::AccountState;
    use crate::key::U256;

    fn sample_overlay() -> CommitOverlay {
        let acct = AccountHash(H256([0x11; 32]));
        let wiped = AccountHash(H256([0x22; 32]));
        let slot = SlotHash(H256([0x33; 32]));
        let mut accounts = HashMap::with_hasher(FastBuildHasher);
        accounts.insert(
            acct,
            Some(FlatAccountRow {
                account: AccountState {
                    nonce: 7,
                    balance: U256::from(123_456u64),
                    storage_root: H256([0x44; 32]),
                    code_hash: H256([0x55; 32]),
                },
                storage_generation: 3,
            }),
        );
        accounts.insert(wiped, None);
        let mut wiped_owners = HashMap::with_hasher(FastBuildHasher);
        wiped_owners.insert(wiped, 0);
        let mut account_anchor_locs = HashMap::with_hasher(FastBuildHasher);
        account_anchor_locs.insert(acct, StorageAnchorLoc::CoLocated);
        let mut storage_slots = HashMap::with_hasher(FastBuildHasher);
        storage_slots.insert(
            (acct, slot),
            Some(FlatStorageRow {
                storage_generation: 3,
                value: U256::from(0xdead_beefu64),
            }),
        );
        let mut ov = CommitOverlay {
            block: BlockId {
                number: 768,
                hash: H256([0xAA; 32]),
                state_root: H256([0xBB; 32]),
            },
            parent: BlockId {
                number: 0,
                hash: H256([0x01; 32]),
                state_root: H256([0x02; 32]),
            },
            state_nodes: HashMap::with_hasher(FastBuildHasher),
            accounts,
            wiped_owners,
            storage_nodes: HashMap::with_hasher(FastBuildHasher),
            storage_slots,
            state_anchors: HashMap::with_hasher(FastBuildHasher),
            state_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            storage_anchors: HashMap::with_hasher(FastBuildHasher),
            storage_anchors_colocated: HashMap::with_hasher(FastBuildHasher),
            account_anchor_locs,
            accounts_sorted: Vec::new(),
            accounts_prefix_u64: Vec::new(),
            accounts_d2_offsets: None,
            storage_by_account: HashMap::with_hasher(FastBuildHasher),
            state_anchors_l3: Vec::new(),
            state_level1: None,
            bloom: Box::new(OverlayBloom::default()),
            approx_bytes: 0,
            chunk_lease: None,
        };
        ov.build_range_indexes();
        ov.approx_bytes = ov.estimate_bytes();
        ov
    }

    #[test]
    fn temp_paths_never_repeat_across_processes_with_the_same_pid() {
        let target = Path::new("/data/ethrexdb.dat.drun.00000001.seg");
        let name = unique_temp_path(target);
        let nonce = |path: &Path| {
            let name = path.to_str().expect("utf-8").to_string();
            name.rsplit_once('.')
                .expect("nonce")
                .1
                .parse::<u128>()
                .expect("decimal")
        };
        // A counter starts over with the process, so its first values collide with the files an
        // earlier process with the same id left. A random nonce is far outside that range.
        assert!(nonce(&name) > u128::from(u64::MAX));
        assert_ne!(nonce(&name), nonce(&unique_temp_path(target)));
        assert!(is_owned_delta_sidecar_name(
            OsStr::new("ethrexdb.dat"),
            name.file_name().expect("name")
        ));
    }

    #[test]
    fn stale_temp_cleanup_removes_only_the_temp_files_of_this_database() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("ethrexdb.dat");
        let stale = [
            "ethrexdb.dat.drun.00000003.seg.tmp.1.0",
            "ethrexdb.dat.drun.manifest.tmp.1.1",
            "ethrexdb.dat.drun.manifest.pending.tmp.7.340282366920938463463374607431768211455",
        ];
        let kept = [
            "ethrexdb.dat",
            "ethrexdb.dat.drun.00000003.seg",
            "ethrexdb.dat.drun.manifest",
            "ethrexdb.dat.drun.manifest.pending",
            "ethrexdb.dat.drun.manifest.tmp.backup",
            "other.dat.drun.00000003.seg.tmp.1.0",
            "operator.tmp.1.0",
        ];
        for name in stale.iter().chain(&kept) {
            fs::write(dir.path().join(name), b"x").expect("write");
        }
        cleanup_stale_temp_files(&db_path).expect("cleanup");
        for name in stale {
            assert!(!dir.path().join(name).exists(), "{name} was left behind");
        }
        for name in kept {
            assert!(dir.path().join(name).exists(), "{name} was removed");
        }
    }

    #[test]
    fn segment_and_manifest_roundtrip_and_tamper_detection() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("ethrexdb.dat");
        let uuid = [0x99; 16];
        let ov = sample_overlay();

        let entry = write_segment_atomic(&db_path, uuid, 42, 0, &ov).unwrap();
        let manifest = DeltaRunManifest {
            db_uuid: uuid,
            base_generation: 42,
            base_physical_root: PageRef {
                id: 10,
                birth_generation: 42,
            },
            base_merkle_root: PageRef {
                id: 11,
                birth_generation: 42,
            },
            durable_block: ov.block,
            next_seq: 1,
            runs: vec![entry],
        };
        write_manifest_atomic(&db_path, &manifest).unwrap();

        let loaded_m = read_manifest_if_present(&db_path).unwrap().unwrap();
        assert_eq!(loaded_m, manifest);

        let loaded_ov = load_segment(&db_path, uuid, 42, &loaded_m.runs[0]).unwrap();
        assert_eq!(loaded_ov.block, ov.block);
        assert_eq!(loaded_ov.accounts, ov.accounts);
        assert_eq!(loaded_ov.wiped_owners, ov.wiped_owners);
        assert_eq!(loaded_ov.storage_slots, ov.storage_slots);
        assert_eq!(loaded_ov.account_anchor_locs, ov.account_anchor_locs);
        assert_eq!(loaded_ov.accounts_sorted.len(), ov.accounts_sorted.len());

        // Flip 1 bit in segment -> must fail closed on CRC.
        let sp = segment_path(&db_path, 0);
        let mut raw = fs::read(&sp).unwrap();
        raw[20] ^= 0x01;
        fs::write(&sp, &raw).unwrap();
        assert!(load_segment(&db_path, uuid, 42, &loaded_m.runs[0]).is_err());

        // Flip 1 bit in manifest -> must fail closed on CRC.
        let mp = manifest_path(&db_path);
        let mut mraw = fs::read(&mp).unwrap();
        mraw[12] ^= 0x80;
        fs::write(&mp, &mraw).unwrap();
        assert!(read_manifest_if_present(&db_path).is_err());

        cleanup_all_files(&db_path).unwrap();
        assert!(!sp.exists());
        assert!(!mp.exists());
    }
}
