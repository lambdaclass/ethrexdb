#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

use thiserror::Error;

use crate::codec::{CodecError, FlatAccountRow, FlatStorageRow};
use crate::keccak_simd::keccak256_batch;
use crate::key::{CompactPath, DbKey, H256, KeyError, KeyTag, MAX_NIBBLES, NibblePath, U256};
use crate::merkle_v2::{
    SPLIT16_CTAG_LOCAL_SINGLETON, SPLIT16_CTAG_STAGING_SINGLETON, SubtreeSummary,
    encode_leaf_rlp_from_packed_key, leaf_rlp_encoded_len,
};

pub const PAGE_SIZE: usize = 4096;
pub const PAGE_SHIFT: u8 = 12;
/// Number of alternating double-buffered superblock root slots (`Page 0` and `Page 1`).
pub const MAX_ROOT_SLOTS: u64 = 2;
pub const ROOT_MAGIC: &[u8; 8] = b"ETHRXDB\0";
pub const PAGE_MAGIC: &[u8; 4] = b"EDP1";
pub const FORMAT_MAJOR: u16 = 1;
pub const FORMAT_MAJOR_V2: u16 = 2;
pub const FORMAT_MAJOR_V3: u16 = 3;
pub const FORMAT_MAJOR_V4: u16 = 4;
/// Format v5 (`FORMAT_MAJOR_V5 = 5`): dual-tree pure flat `physical_root` + pure anchor
/// `merkle_root` + 256-way `FanOutPage` + compact `BranchV3` + LeanStore-inspired prefix-compressed
/// `DataV5` 4 KiB leaf pages (in-page Owner Dictionary deduplicating `AccountHash` across mixed
/// contracts, `4 B` compact directory slots, 0-byte `storage_generation == 1` elision / LEB128
/// varint gen, and trailing-zero `U256` trimming).
pub const FORMAT_MAJOR_V5: u16 = 5;
/// Format v6 (`FORMAT_MAJOR_V6 = 6`): True Co-Located Leaf-Merkle Architecture.
/// Combines Format v5's `DataV5` compression + `FanOutPage`/`BranchV3` + tiny hyper-dense upper
/// `merkle_root` (`~10x` smaller) with leaf-level `SplitBranch16` anchors (`State D = 6` and
/// leaf-split `Storage Tag 5`) co-located directly inside `physical_root` `DataV5` leaf pages
/// alongside their flat rows via nibble-boundary-aware splits + 2-bit `StorageAnchorLoc` hints
/// on `FlatAccountRow` (zero negative `merkle_root` probes on small contracts!).
pub const FORMAT_MAJOR_V6: u16 = 6;
/// Highest on-disk format major version supported by this build.
pub const MAX_FORMAT_MAJOR: u16 = FORMAT_MAJOR_V6;
/// Format v6 `RootPage` `required_features` bit 0 indicating `DataV5` leaves may contain 35-byte
/// page-local singleton references (`DATA_V5_FLAG_ANCHOR_LOCAL_REFS = 0x40` + `ctag = 5`).
/// Older Format v6 binaries (which require `required_features == 0`) fail closed at `Database::open`
/// with `PageError::UnsupportedFeatures(1)` instead of failing mid-read on compressed leaves, while
/// new binaries seamlessly accept both legacy v6 (`required_features == 0`) and feature-flagged v6!
pub const ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS: u32 = 1 << 0;
/// Format v6 `RootPage` `required_features` bit 1 indicating `DataV5` leaves may use the
/// **Columnar Fixed-Stride Single-Owner Storage Leaf** sub-layout (`owner_count == 0xFF`) for
/// homogeneous single-owner uniform-generation `FlatStorage` leaves (`>= 2` entries): stores the
/// 32-byte `owner_hash`, byte-aligned common slot prefix, and `storage_generation` ONCE in the
/// header, followed by a contiguous fixed-stride sorted key-suffix array and compact value column
/// (fixed-stride `0 B/entry` metadata or variable-stride `1 B/entry` + 32-entry `u16` checkpoints).
pub const ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF: u32 = 1 << 1;
/// All baseline Format v6 `RootPage` `required_features` bits emitted on physical CoW checkpoints.
pub const ROOT_FEATURES_V6_ALL: u32 =
    ROOT_FEATURE_V6_LOCAL_SINGLETON_REFS | ROOT_FEATURE_V6_COLUMNAR_STORAGE_LEAF;
/// Format v6 `RootPage` `required_features` bit 2 indicating that durable folded delta-run
/// sidecars (`.drun.manifest` + `.drun.<seq>.seg`) are authoritative above this `RootPage`.
/// Older binaries reject this bit fail-closed with `PageError::UnsupportedFeatures`, and current
/// openers fail closed if the matching `.drun.manifest` is missing or mismatched. Cleared on
/// physical CoW materialization.
pub const ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE: u32 = 1 << 2;
/// All Format v6 `RootPage` `required_features` bits accepted by this build.
pub const ROOT_FEATURES_V6_SUPPORTED: u32 =
    ROOT_FEATURES_V6_ALL | ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE;
/// Exhaustive canonical list of supported on-disk format major versions.
pub const SUPPORTED_FORMAT_MAJORS: &[u16] = &[
    FORMAT_MAJOR,
    FORMAT_MAJOR_V2,
    FORMAT_MAJOR_V3,
    FORMAT_MAJOR_V4,
    FORMAT_MAJOR_V5,
    FORMAT_MAJOR_V6,
];
pub const FORMAT_MINOR: u16 = 0;
pub const ROOT_HEADER_LEN: u16 = 192;
/// Format v4/v5 superblock header length: adds `merkle_root: PageRef` (`16 B`) at bytes `192..208`
/// for the dedicated pure-anchor CoW Merkle subtree.
pub const ROOT_HEADER_LEN_V4: u16 = 208;
pub const ORDINARY_HEADER_LEN: usize = 64;
pub const DIR_SLOT_BYTES: usize = 6;
/// Format v3 compact `BranchV3` directory slot: `[cell_off: u16, suffix_nibbles: u8, tag: u8]`.
pub const BRANCH_V3_SLOT_BYTES: usize = 4;
/// Format v5 compact `DataV5` directory slot: `[cell_off: u16, aux_byte: u8, meta: u8]`.
/// Cell length is derived in O(1) from tight downward packing (`prev_cell_off - cell_off`).
pub const DATA_V5_SLOT_BYTES: usize = 4;
const DATA_V5_FLAG_OWNER_DICT: u8 = 0x08;
const DATA_V5_FLAG_GEN_DEFAULT_1: u8 = 0x10;
const DATA_V5_FLAG_GEN_VARINT: u8 = 0x20;
const DATA_V5_FLAG_VAL_TZ: u8 = 0x40;
/// Format v6 `DataV5` slot flag for co-located `StateMerkleAnchor` (`wire tag 5` `SplitBranch16`)
/// containing at least one 35-byte page-local singleton reference (`ctag = 5`).
/// Disjoint from `DATA_V5_FLAG_VAL_TZ` (`0x40`), which is ONLY valid on `FlatStorage` with
/// `DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT` set (`StateMerkleAnchor` never sets
/// `GEN_*` or `OWNER_DICT`).
const DATA_V5_FLAG_ANCHOR_LOCAL_REFS: u8 = 0x40;
const DATA_V5_RESERVED_MASK: u8 = 0x80;
/// Format v6 sentinel in `DataV5`'s `owner_count` byte (`[prefix_end]`) identifying a
/// Columnar Fixed-Stride Single-Owner Storage Leaf (disjoint from standard `DataV5`, where
/// `owner_count` is always `0..=254` and strictly `0` whenever `prefix_nibbles > 60`).
const DATA_V5_OWNER_COUNT_COLUMNAR: u8 = 0xFF;
/// Columnar `col_flags` bit 6: uniform `storage_generation != 1` follows as a canonical LEB128 varint.
const COL_FLAG_GEN_VARINT: u8 = 0x40;
/// Columnar `col_flags` bit 7: reserved (MUST be `0`).
const COL_FLAG_RESERVED: u8 = 0x80;
/// Columnar variable-width value offset checkpoint stride (`1 << 5 == 32` entries per `u16` checkpoint).
const COL_VAL_CKPT_SHIFT: usize = 5;
/// Columnar `val_meta` bit 7: trailing-zero trimmed payload (`[tz: u8][body: body_len B]`).
const COL_VAL_META_TZ_FLAG: u8 = 0x80;
/// Columnar `val_meta` bit 6: reserved (MUST be `0`).
const COL_VAL_META_RESERVED: u8 = 0x40;
/// Format v3 compact 48-bit `(id, birth_generation)` `PageRef` (`1.0 Exabyte` address space,
/// `2.8e14` checkpoints — full TigerBeetle misdirected & phantom write protection in 12 bytes!).
pub const PAGE_REF_48_BYTES: usize = 12;
pub const MAX_PAGE_REF_48_VAL: u64 = (1u64 << 48) - 1;
/// Paprika-inspired 256-way fixed 1-byte radix upper `FanOutPage` constants.
pub const FANOUT_CHILDREN: usize = 256;
pub const FANOUT_REFS_OFFSET: usize = ORDINARY_HEADER_LEN;
pub const FANOUT_LEVELS_OFFSET: usize = FANOUT_REFS_OFFSET + FANOUT_CHILDREN * PAGE_REF_48_BYTES; // 3136
pub const FANOUT_USED_BYTES: usize = FANOUT_LEVELS_OFFSET + FANOUT_CHILDREN; // 3392
pub const EXTENT_BYTES: usize = 24;
pub const MAX_EXTENTS_PER_PAGE: usize = (PAGE_SIZE - ORDINARY_HEADER_LEN) / EXTENT_BYTES; // 168

pub type PageId = u64;

/// 16-byte-aligned 4 KiB page buffer (zero `unsafe`).
///
/// Kept at `align(16)` (matching x86-64 / AArch64 System V ABI natural stack alignment) so:
/// 1. Returning `Result<AlignedPage, PageError>` by value never emits dynamic `>= 4096`-byte stack
///    realignment + inline stack-probe prologues (avoiding the LLVM 21 / `rustc 1.93` x86-64
///    `movaps` SIGSEGV miscompilation on over-aligned stack frames).
/// 2. `Arc<AlignedPage>` allocates `4,112 B` (`16 B` `ArcInner` header + `4,096 B` payload) instead
///    of `8,192 B` (`4,080 B` wasted alignment padding), cutting `S3FifoPageCache` heap RSS in half!
///
/// Strict 4,096-byte `O_DIRECT` DMA alignment is enforced directly on `IoUringDirectStore`'s
/// heap-allocated `DmaPage` fixed buffer slab inside audited `src/io/uring.rs`.
#[repr(C, align(16))]
#[derive(Clone, PartialEq, Eq)]
pub struct AlignedPage(pub [u8; PAGE_SIZE]);

// Compile-time guard against 2x Arc<AlignedPage> RSS bloat (8,192 B vs 4,112 B) and LLVM 21 /
// rustc 1.93 over-aligned stack-probe `movaps` SIGSEGV: never raise AlignedPage alignment above 16.
const _: () = {
    assert!(std::mem::size_of::<AlignedPage>() == PAGE_SIZE);
    assert!(std::mem::align_of::<AlignedPage>() <= 16);
    // ArcInner<AlignedPage> has two AtomicUsize refcounts (16 B on 64-bit) followed by AlignedPage.
    assert!(std::mem::size_of::<([usize; 2], AlignedPage)>() <= PAGE_SIZE + 32);
};

impl AlignedPage {
    #[inline]
    pub const fn zeroed() -> Self {
        Self([0u8; PAGE_SIZE])
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Default for AlignedPage {
    #[inline]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl Deref for AlignedPage {
    type Target = [u8; PAGE_SIZE];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for AlignedPage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl std::fmt::Debug for AlignedPage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedPage(4096B, magic={:?})", &self.0[..4])
    }
}

/// 16-byte durable reference to an ordinary page `(id, birth_generation)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageRef {
    pub id: PageId,
    pub birth_generation: u64,
}

impl PageRef {
    pub const NULL: Self = Self {
        id: 0,
        birth_generation: 0,
    };

    #[inline]
    pub const fn new(id: PageId, birth_generation: u64) -> Self {
        Self {
            id,
            birth_generation,
        }
    }

    #[inline]
    pub const fn is_null(&self) -> bool {
        self.id == 0 && self.birth_generation == 0
    }

    #[inline]
    pub fn encode(&self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.id.to_le_bytes());
        dst[8..16].copy_from_slice(&self.birth_generation.to_le_bytes());
    }

    #[inline]
    pub fn decode(src: &[u8]) -> Self {
        let id = u64::from_le_bytes(src[0..8].try_into().unwrap());
        let birth_generation = u64::from_le_bytes(src[8..16].try_into().unwrap());
        Self {
            id,
            birth_generation,
        }
    }

    /// Encode into 12 bytes (48-bit little-endian `id` + 48-bit little-endian `birth_generation`)
    /// for Format v3 `FanOutPage` and compact `BranchV3` pages.
    #[inline]
    pub fn encode_48(&self, dst: &mut [u8]) -> Result<(), PageError> {
        if self.id > MAX_PAGE_REF_48_VAL || self.birth_generation > MAX_PAGE_REF_48_VAL {
            return Err(PageError::InvalidPageRef(*self));
        }
        let id_bytes = self.id.to_le_bytes();
        let gen_bytes = self.birth_generation.to_le_bytes();
        dst[0..6].copy_from_slice(&id_bytes[0..6]);
        dst[6..12].copy_from_slice(&gen_bytes[0..6]);
        Ok(())
    }

    /// Decode a 12-byte compact 48-bit `(id, birth_generation)` reference.
    #[inline]
    pub fn decode_48(src: &[u8]) -> Self {
        let mut id_bytes = [0u8; 8];
        let mut gen_bytes = [0u8; 8];
        id_bytes[0..6].copy_from_slice(&src[0..6]);
        gen_bytes[0..6].copy_from_slice(&src[6..12]);
        Self {
            id: u64::from_le_bytes(id_bytes),
            birth_generation: u64::from_le_bytes(gen_bytes),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PageKind {
    Root = 0,
    Data = 1,
    Branch = 2,
    FreeList = 3,
    /// Format v3 Paprika-inspired 256-way fixed 1-byte radix upper page (`O(1)` 1-byte routing).
    FanOut = 4,
    /// Format v3 compact B+ branch page (`4 B` slot directory + `12 B` `PageRef48`, `+30–45%` fanout).
    BranchV3 = 5,
    /// Format v5 prefix-compressed 4 KiB leaf page (in-page Owner Dictionary + `4 B` directory
    /// slots + `gen == 1` 0-byte elision / LEB128 varint + trailing-zero `U256` trimming).
    DataV5 = 6,
}

impl PageKind {
    #[inline]
    pub const fn is_data(self) -> bool {
        matches!(self, Self::Data | Self::DataV5)
    }

    #[inline]
    pub const fn is_branch(self) -> bool {
        matches!(self, Self::Branch | Self::BranchV3)
    }
}

impl TryFrom<u8> for PageKind {
    type Error = PageError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Root),
            1 => Ok(Self::Data),
            2 => Ok(Self::Branch),
            3 => Ok(Self::FreeList),
            4 => Ok(Self::FanOut),
            5 => Ok(Self::BranchV3),
            6 => Ok(Self::DataV5),
            other => Err(PageError::InvalidKind(other)),
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PageError {
    #[error("invalid magic bytes")]
    InvalidMagic,
    #[error("unsupported format version {major}.{minor}")]
    UnsupportedVersion { major: u16, minor: u16 },
    #[error("invalid page kind: {0}")]
    InvalidKind(u8),
    #[error("unexpected page kind: expected {expected:?}, got {actual:?}")]
    UnexpectedKind {
        expected: PageKind,
        actual: PageKind,
    },
    #[error("invalid page shift: {0}")]
    InvalidPageShift(u8),
    #[error("invalid header length: {0}")]
    InvalidHeaderLen(u16),
    #[error("CRC32C mismatch: stored 0x{stored:08x}, computed 0x{computed:08x}")]
    CrcMismatch { stored: u32, computed: u32 },
    #[error("unsupported required features bitmask: 0x{0:08x}")]
    UnsupportedFeatures(u32),
    #[error("root slot parity mismatch: slot {slot}, generation {generation}")]
    RootSlotParity { slot: u64, generation: u64 },
    #[error("non-zero reserved or padding bytes")]
    NonZeroPadding,
    #[error("invalid layout version: {0}")]
    InvalidLayoutVersion(u8),
    #[error("invalid tree level: {0}")]
    InvalidTreeLevel(u8),
    #[error("page reference mismatch: expected {expected:?}, got {actual:?}")]
    PageRefMismatch { expected: PageRef, actual: PageRef },
    #[error("invalid page reference {0:?}")]
    InvalidPageRef(PageRef),
    #[error("page reference out of bounds: {page_ref:?} (next_id={next_id})")]
    PageRefOutOfBounds { page_ref: PageRef, next_id: PageId },
    #[error("invalid directory bounds: lo={lo}, hi={hi}, expected_lo={expected_lo}")]
    InvalidDirectoryBounds {
        lo: u16,
        hi: u16,
        expected_lo: usize,
    },
    #[error("invalid cell layout at slot {index}: offset={offset}, len={len}")]
    InvalidCellLayout { index: usize, offset: u16, len: u16 },
    #[error("keys not strictly increasing at slot {0}")]
    KeysOutOfOrder(usize),
    #[error("branch cell value must be 16-byte PageRef, got {0} bytes")]
    InvalidBranchValueLen(usize),
    #[error("page overflow: {needed} bytes exceeds {PAGE_SIZE}")]
    PageOverflow { needed: usize },
    #[error("invalid free extent at index {0}")]
    InvalidFreeExtent(usize),
    #[error("free extents out of order or overlapping at index {0}")]
    FreeExtentsOutOfOrder(usize),
    #[error("non-zero prefix nibbles ({0}) on empty or free-list page")]
    InvalidPrefixLen(u8),
    #[error("invalid next_id: {0}")]
    InvalidNextId(u64),
    #[error("key error: {0}")]
    Key(#[from] KeyError),
}

/// Fast word-wide all-zero check for unused page padding (`lo..hi`).
/// Uses an OR-accumulator over 32-byte (`4 x u64`) chunks so LLVM auto-vectorizes the scan
/// without per-word conditional branches on valid zero-filled pages.
#[inline]
fn is_all_zero_fast(bytes: &[u8]) -> bool {
    let (chunks32, rem32) = bytes.as_chunks::<32>();
    let mut acc = 0u64;
    for c in chunks32 {
        acc |= u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
            | u64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]])
            | u64::from_ne_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]])
            | u64::from_ne_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
    }
    let (chunks8, rem8) = rem32.as_chunks::<8>();
    for c in chunks8 {
        acc |= u64::from_ne_bytes(*c);
    }
    let mut rem_acc = 0u8;
    for &b in rem8 {
        rem_acc |= b;
    }
    (acc | rem_acc as u64) == 0
}

/// Compute CRC32C over a 4,096-byte page with bytes `[crc_offset..crc_offset+4]` treated as zero.
#[inline]
pub fn page_crc32c(buf: &[u8; PAGE_SIZE], crc_offset: usize) -> u32 {
    if crc_offset == 8 {
        // OrdinaryHeader fast path: combine `[0..8] || [0;4] || [12..16]` into one 16-byte prefix
        // so the remaining 4,080 bytes start on a 16-byte aligned boundary (2 calls instead of 3,
        // avoiding the unaligned 4-byte `crc32b` prologue on `&buf[12..4096]`).
        let mut head = [0u8; 16];
        head[..8].copy_from_slice(&buf[..8]);
        head[12..16].copy_from_slice(&buf[12..16]);
        let crc = crc32c::crc32c(&head);
        return crc32c::crc32c_append(crc, &buf[16..]);
    }
    let mut crc = crc32c::crc32c(&buf[..crc_offset]);
    crc = crc32c::crc32c_append(crc, &[0u8; 4]);
    crc32c::crc32c_append(crc, &buf[crc_offset + 4..])
}

/// Decoded superblock (`Page 0` or `Page 1`) per ARCHITECTURE.md §2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootPage {
    pub generation: u64,
    pub db_uuid: [u8; 16],
    pub genesis_hash: H256,
    pub block_number: u64,
    pub block_hash: H256,
    pub state_root: H256,
    pub physical_root: PageRef,
    pub free_list_head: PageRef,
    pub next_id: PageId,
    /// Format v4 (`FORMAT_MAJOR_V4 = 4`) dedicated pure-anchor CoW Merkle subtree root (`Tag 4` &
    /// `Tag 5` only, 256-way `FanOutPage` + compact `BranchV3`). Must be `PageRef::NULL` for v1–v3.
    pub merkle_root: PageRef,
}

impl RootPage {
    /// Encode as Format v1 (`FORMAT_MAJOR = 1`) superblock.
    pub fn encode(&self) -> Result<AlignedPage, PageError> {
        self.encode_with_major(FORMAT_MAJOR)
    }

    /// Encode with an explicit supported format major version (`FORMAT_MAJOR` = v1,
    /// `FORMAT_MAJOR_V2` = v2 unified inline-Merkle, `FORMAT_MAJOR_V3` = v3 Paprika `FanOut` +
    /// compact `BranchV3`, `FORMAT_MAJOR_V4` = v4 dual-tree pure flat + pure compact Merkle).
    pub fn encode_with_major(&self, format_major: u16) -> Result<AlignedPage, PageError> {
        self.encode_with_major_and_features(format_major, 0)
    }

    /// Encode with an explicit supported format major version and optional Format v6 extra
    /// `required_features` bits (such as [`ROOT_FEATURE_V6_DELTA_RUNS_ACTIVE`]).
    pub fn encode_with_major_and_features(
        &self,
        format_major: u16,
        extra_features: u32,
    ) -> Result<AlignedPage, PageError> {
        if !SUPPORTED_FORMAT_MAJORS.contains(&format_major) {
            return Err(PageError::UnsupportedVersion {
                major: format_major,
                minor: FORMAT_MINOR,
            });
        }
        if format_major < FORMAT_MAJOR_V6 && extra_features != 0 {
            return Err(PageError::UnsupportedFeatures(extra_features));
        }
        if (extra_features & !ROOT_FEATURES_V6_SUPPORTED) != 0 {
            return Err(PageError::UnsupportedFeatures(extra_features));
        }
        if self.next_id < 3 {
            return Err(PageError::InvalidNextId(self.next_id));
        }
        validate_ordinary_ref(self.physical_root, self.next_id, self.generation)?;
        if !self.free_list_head.is_null() {
            validate_ordinary_ref(self.free_list_head, self.next_id, self.generation)?;
        }
        let header_len = if format_major >= FORMAT_MAJOR_V4 {
            validate_ordinary_ref(self.merkle_root, self.next_id, self.generation)?;
            ROOT_HEADER_LEN_V4
        } else {
            if !self.merkle_root.is_null() {
                return Err(PageError::InvalidPageRef(self.merkle_root));
            }
            ROOT_HEADER_LEN
        };

        let mut page = AlignedPage::zeroed();
        let b = &mut page.0;
        b[0..8].copy_from_slice(ROOT_MAGIC);
        b[8..10].copy_from_slice(&format_major.to_le_bytes());
        b[10..12].copy_from_slice(&FORMAT_MINOR.to_le_bytes());
        b[12] = PageKind::Root as u8;
        b[13] = PAGE_SHIFT;
        b[14..16].copy_from_slice(&header_len.to_le_bytes());
        // 16..20 CRC filled below
        // 20..24 required_features: Format v6 sets `ROOT_FEATURES_V6_ALL` so older v6 binaries
        // fail closed cleanly at open with `UnsupportedFeatures` rather than failing mid-read on
        // page-local singleton refs (`bit 0`) or columnar single-owner storage leaves (`bit 1`).
        let req_features: u32 = if format_major >= FORMAT_MAJOR_V6 {
            ROOT_FEATURES_V6_ALL | extra_features
        } else {
            0
        };
        b[20..24].copy_from_slice(&req_features.to_le_bytes());
        b[24..32].copy_from_slice(&self.generation.to_le_bytes());
        b[32..48].copy_from_slice(&self.db_uuid);
        b[48..80].copy_from_slice(self.genesis_hash.as_bytes());
        b[80..88].copy_from_slice(&self.block_number.to_le_bytes());
        b[88..120].copy_from_slice(self.block_hash.as_bytes());
        b[120..152].copy_from_slice(self.state_root.as_bytes());
        self.physical_root.encode(&mut b[152..168]);
        self.free_list_head.encode(&mut b[168..184]);
        b[184..192].copy_from_slice(&self.next_id.to_le_bytes());
        if format_major >= FORMAT_MAJOR_V4 {
            self.merkle_root.encode(&mut b[192..208]);
        }

        let crc = page_crc32c(b, 16);
        b[16..20].copy_from_slice(&crc.to_le_bytes());
        Ok(page)
    }

    pub fn decode(page: &AlignedPage, expected_slot: u64) -> Result<Self, PageError> {
        Self::decode_with_major(page, expected_slot).map(|(root, _)| root)
    }

    /// Decode and return `(RootPage, format_major)` supporting Format v1 (`1.0`), v2 (`2.0`),
    /// v3 (`3.0`), and v4 (`4.0`) while rejecting unknown versions and unknown required feature bits.
    pub fn decode_with_major(
        page: &AlignedPage,
        expected_slot: u64,
    ) -> Result<(Self, u16), PageError> {
        Self::decode_with_major_and_features(page, expected_slot).map(|(r, m, _)| (r, m))
    }

    /// Decode and return `(RootPage, format_major, required_features)` supporting Format v1–v6
    /// while rejecting unknown versions and unknown required feature bits.
    pub fn decode_with_major_and_features(
        page: &AlignedPage,
        expected_slot: u64,
    ) -> Result<(Self, u16, u32), PageError> {
        let b = &page.0;
        if &b[0..8] != ROOT_MAGIC {
            return Err(PageError::InvalidMagic);
        }
        // Check CRC32C before version/feature checks so a torn/corrupt slot always reports
        // `CrcMismatch` (safe fallback) while a CRC-valid newer format reports
        // `UnsupportedVersion` / `UnsupportedFeatures` (hard open error).
        let stored_crc = u32::from_le_bytes(b[16..20].try_into().unwrap());
        let computed_crc = page_crc32c(b, 16);
        if stored_crc != computed_crc {
            return Err(PageError::CrcMismatch {
                stored: stored_crc,
                computed: computed_crc,
            });
        }
        let major = u16::from_le_bytes([b[8], b[9]]);
        let minor = u16::from_le_bytes([b[10], b[11]]);
        if !SUPPORTED_FORMAT_MAJORS.contains(&major) || minor != FORMAT_MINOR {
            return Err(PageError::UnsupportedVersion { major, minor });
        }
        // Check required features immediately after CRC and version so a future feature that
        // extends `header_len` or other header fields reports `UnsupportedFeatures` rather than
        // looking like a corrupt fallback slot.
        let req_features = u32::from_le_bytes(b[20..24].try_into().unwrap());
        let supported_features = if major >= FORMAT_MAJOR_V6 {
            ROOT_FEATURES_V6_SUPPORTED
        } else {
            0
        };
        if (req_features & !supported_features) != 0 {
            return Err(PageError::UnsupportedFeatures(req_features));
        }
        let kind = PageKind::try_from(b[12])?;
        if kind != PageKind::Root {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::Root,
                actual: kind,
            });
        }
        if b[13] != PAGE_SHIFT {
            return Err(PageError::InvalidPageShift(b[13]));
        }
        let expected_header_len = if major >= FORMAT_MAJOR_V4 {
            ROOT_HEADER_LEN_V4
        } else {
            ROOT_HEADER_LEN
        };
        let header_len = u16::from_le_bytes([b[14], b[15]]);
        if header_len != expected_header_len {
            return Err(PageError::InvalidHeaderLen(header_len));
        }
        if expected_header_len == ROOT_HEADER_LEN
            && !is_all_zero_fast(&b[ROOT_HEADER_LEN as usize..ROOT_HEADER_LEN_V4 as usize])
        {
            return Err(PageError::NonZeroPadding);
        }
        if !is_all_zero_fast(&b[ROOT_HEADER_LEN_V4 as usize..PAGE_SIZE]) {
            return Err(PageError::NonZeroPadding);
        }

        let generation = u64::from_le_bytes(b[24..32].try_into().unwrap());
        if generation % 2 != expected_slot {
            return Err(PageError::RootSlotParity {
                slot: expected_slot,
                generation,
            });
        }
        let mut db_uuid = [0u8; 16];
        db_uuid.copy_from_slice(&b[32..48]);
        let genesis_hash = H256(b[48..80].try_into().unwrap());
        let block_number = u64::from_le_bytes(b[80..88].try_into().unwrap());
        let block_hash = H256(b[88..120].try_into().unwrap());
        let state_root = H256(b[120..152].try_into().unwrap());
        let physical_root = PageRef::decode(&b[152..168]);
        let free_list_head = PageRef::decode(&b[168..184]);
        let next_id = u64::from_le_bytes(b[184..192].try_into().unwrap());
        let merkle_root = if major >= FORMAT_MAJOR_V4 {
            PageRef::decode(&b[192..208])
        } else {
            PageRef::NULL
        };

        if next_id < 3 {
            return Err(PageError::InvalidNextId(next_id));
        }
        validate_ordinary_ref(physical_root, next_id, generation)?;
        if !free_list_head.is_null() {
            validate_ordinary_ref(free_list_head, next_id, generation)?;
        }
        if major >= FORMAT_MAJOR_V4 {
            validate_ordinary_ref(merkle_root, next_id, generation)?;
        }

        Ok((
            Self {
                generation,
                db_uuid,
                genesis_hash,
                block_number,
                block_hash,
                state_root,
                physical_root,
                free_list_head,
                next_id,
                merkle_root,
            },
            major,
            req_features,
        ))
    }
}

fn validate_ordinary_ref(
    page_ref: PageRef,
    next_id: PageId,
    max_birth_gen: u64,
) -> Result<(), PageError> {
    if page_ref.id < 2 {
        return Err(PageError::InvalidPageRef(page_ref));
    }
    if page_ref.id >= next_id {
        return Err(PageError::PageRefOutOfBounds { page_ref, next_id });
    }
    if page_ref.birth_generation > max_birth_gen {
        return Err(PageError::InvalidPageRef(page_ref));
    }
    Ok(())
}

/// Decoded common 64-byte ordinary page header (`EDP1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrdinaryHeader {
    pub kind: PageKind,
    pub tree_level: u8,
    pub prefix_nibbles: u8,
    pub entry_count: u16,
    pub lo: u16,
    pub hi: u16,
    pub own_ref: PageRef,
    pub aux_ref: PageRef,
}

impl OrdinaryHeader {
    /// Fast header decode for an immutable page that already passed full CRC32C and structural
    /// verification before admission into `S3FifoPageCache` (zero CRC recomputation).
    pub fn decode_cached(page: &AlignedPage) -> Result<Self, PageError> {
        let b = &page.0;
        let kind = PageKind::try_from(b[4])?;
        let tree_level = b[6];
        let prefix_nibbles = b[7];
        let entry_count = u16::from_le_bytes([b[12], b[13]]);
        let lo = u16::from_le_bytes([b[14], b[15]]);
        let hi = u16::from_le_bytes([b[16], b[17]]);
        let own_ref = PageRef::decode(&b[24..40]);
        let aux_ref = PageRef::decode(&b[40..56]);
        Ok(Self {
            kind,
            tree_level,
            prefix_nibbles,
            entry_count,
            lo,
            hi,
            own_ref,
            aux_ref,
        })
    }

    pub fn decode_and_verify(
        page: &AlignedPage,
        expected_ref: Option<PageRef>,
    ) -> Result<Self, PageError> {
        let b = &page.0;
        if &b[0..4] != PAGE_MAGIC {
            return Err(PageError::InvalidMagic);
        }
        let kind = PageKind::try_from(b[4])?;
        if kind == PageKind::Root {
            return Err(PageError::InvalidKind(0));
        }
        if b[5] != 1 {
            return Err(PageError::InvalidLayoutVersion(b[5]));
        }
        let tree_level = b[6];
        let prefix_nibbles = b[7];
        let stored_crc = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let computed_crc = page_crc32c(b, 8);
        if stored_crc != computed_crc {
            return Err(PageError::CrcMismatch {
                stored: stored_crc,
                computed: computed_crc,
            });
        }
        let entry_count = u16::from_le_bytes([b[12], b[13]]);
        let lo = u16::from_le_bytes([b[14], b[15]]);
        let hi = u16::from_le_bytes([b[16], b[17]]);
        let pad_nonzero = (u16::from_ne_bytes([b[18], b[19]]) as u64)
            | (u32::from_ne_bytes([b[20], b[21], b[22], b[23]]) as u64)
            | u64::from_ne_bytes(b[56..64].try_into().unwrap());
        if pad_nonzero != 0 {
            return Err(PageError::NonZeroPadding);
        }
        let own_id = u64::from_le_bytes(b[24..32].try_into().unwrap());
        let birth_generation = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let own_ref = PageRef::new(own_id, birth_generation);
        if own_ref.id < 2 {
            return Err(PageError::InvalidPageRef(own_ref));
        }
        if let Some(exp) = expected_ref
            && own_ref != exp
        {
            return Err(PageError::PageRefMismatch {
                expected: exp,
                actual: own_ref,
            });
        }
        let aux_ref = PageRef::decode(&b[40..56]);

        Ok(Self {
            kind,
            tree_level,
            prefix_nibbles,
            entry_count,
            lo,
            hi,
            own_ref,
            aux_ref,
        })
    }

    /// Fast O(1) header decode for an immutable page that already passed full
    /// `KvPageView::decode` (including CRC32C and cell-by-cell validation) on cache admission.
    #[inline]
    pub fn decode_verified_fast(
        page: &AlignedPage,
        expected_ref: Option<PageRef>,
    ) -> Result<Self, PageError> {
        let b = &page.0;
        let kind = PageKind::try_from(b[4])?;
        let tree_level = b[6];
        let prefix_nibbles = b[7];
        let entry_count = u16::from_le_bytes([b[12], b[13]]);
        let lo = u16::from_le_bytes([b[14], b[15]]);
        let hi = u16::from_le_bytes([b[16], b[17]]);
        let own_id = u64::from_le_bytes(b[24..32].try_into().unwrap());
        let birth_generation = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let own_ref = PageRef::new(own_id, birth_generation);
        if let Some(exp) = expected_ref
            && own_ref != exp
        {
            return Err(PageError::PageRefMismatch {
                expected: exp,
                actual: own_ref,
            });
        }
        let aux_ref = PageRef::decode(&b[40..56]);
        Ok(Self {
            kind,
            tree_level,
            prefix_nibbles,
            entry_count,
            lo,
            hi,
            own_ref,
            aux_ref,
        })
    }

    fn write_to(&self, page: &mut AlignedPage) {
        let b = &mut page.0;
        b[0..4].copy_from_slice(PAGE_MAGIC);
        b[4] = self.kind as u8;
        b[5] = 1;
        b[6] = self.tree_level;
        b[7] = self.prefix_nibbles;
        b[12..14].copy_from_slice(&self.entry_count.to_le_bytes());
        b[14..16].copy_from_slice(&self.lo.to_le_bytes());
        b[16..18].copy_from_slice(&self.hi.to_le_bytes());
        b[24..32].copy_from_slice(&self.own_ref.id.to_le_bytes());
        b[32..40].copy_from_slice(&self.own_ref.birth_generation.to_le_bytes());
        self.aux_ref.encode(&mut b[40..56]);
        let crc = page_crc32c(b, 8);
        b[8..12].copy_from_slice(&crc.to_le_bytes());
    }
}

/// Update `own_ref` (`id` and `birth_generation`) and recompute the CRC32C checksum on an
/// already-encoded ordinary page (`Data`, `DataV5`, `Branch`, `BranchV3`, etc.).
#[inline]
pub(crate) fn patch_ordinary_page_ref(page: &mut AlignedPage, own_ref: PageRef) {
    let b = &mut page.0;
    b[24..32].copy_from_slice(&own_ref.id.to_le_bytes());
    b[32..40].copy_from_slice(&own_ref.birth_generation.to_le_bytes());
    let crc = page_crc32c(b, 8);
    b[8..12].copy_from_slice(&crc.to_le_bytes());
}

/// Pack up to the first 8 bytes of a packed high-nibble-first slice into a big-endian `u64`
/// (right-padded with zeroes).
///
/// Soundness theorem: because packed nibbles are unsigned and odd trailing nibbles are zero,
/// `pack_first_u64_be(a) < pack_first_u64_be(b)` strictly implies `a < b` lexicographically
/// (and `>` implies `>`), regardless of nibble lengths; only exact `u64` ties need full compare.
#[inline]
fn pack_first_u64_be(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let take = bytes.len().min(8);
    buf[..take].copy_from_slice(&bytes[..take]);
    u64::from_be_bytes(buf)
}

const BRANCH_HINT_COUNT: usize = 16;

/// Compact L1-cache-resident routing index materialized when a `BranchPage` enters
/// `S3FifoPageCache`, combining LeanStore-style 16-entry inline L1 hints (VLDB '23 *"B-Trees Are
/// Back"*) with dense 64-bit normalized key heads so upper-tree search narrows `~140` separators
/// to `<= 9` keys in a single branchless SIMD scan before binary-searching 1 cache line!
#[derive(Clone, Debug)]
pub struct ParsedBranch {
    pub own_ref: PageRef,
    pub tree_level: u8,
    pub leftmost: PageRef,
    pub prefix: NibblePath,
    dir_start: usize,
    compact_v3: bool,
    has_hints: bool,
    hints: [u64; BRANCH_HINT_COUNT],
    hint_idx: [u16; BRANCH_HINT_COUNT],
    fast_keys: Box<[u64]>,
    children: Box<[PageRef]>,
}

impl ParsedBranch {
    /// Route `target` through this pre-parsed branch returning child slot index `0..=n`
    /// (`0` = `leftmost`, `i + 1` = `children[i]`).
    #[inline]
    pub fn child_index(&self, page: &AlignedPage, target: &DbKey) -> usize {
        let n = self.fast_keys.len();
        if n == 0 {
            return 0;
        }
        let p = self.prefix.len();
        if p > 0 {
            let t_len = target.path.len();
            let min_n = p.min(t_len);
            let ord = cmp_packed_nibbles_common(
                self.prefix.packed_bytes(),
                target.path.packed_bytes(),
                min_n,
            );
            match ord {
                Ordering::Greater => return 0,
                Ordering::Less => return n,
                Ordering::Equal if t_len < p => return 0,
                Ordering::Equal => {}
            }
        }

        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };
        let target_u64 = pack_first_u64_be(target_suffix);

        // LeanStore 16-entry inline L1 hints: branchless vectorizable scan narrows `[0, n)` to
        // a single <= 9-key bracket (`<= 1` cache line in `fast_keys`) while strictly preserving
        // full tie ranges when `fast_keys` has identical 64-bit heads!
        let (mut lo, mut hi) = if self.has_hints {
            let mut lt = 0usize;
            let mut le = 0usize;
            for &h in &self.hints {
                lt += usize::from(h < target_u64);
                le += usize::from(h <= target_u64);
            }
            let lo_bound = if lt == 0 {
                0
            } else {
                self.hint_idx[lt - 1] as usize + 1
            };
            let hi_bound = if le == BRANCH_HINT_COUNT {
                n
            } else {
                self.hint_idx[le] as usize
            };
            (lo_bound, hi_bound)
        } else {
            (0usize, n)
        };

        // Branchless linear count over the narrowed `<= 16`-entry bracket (`<= 1..2` cache lines):
        // eliminates unpredictable binary-search branches on 99.9% of calls (distinct 64-bit
        // heads) and narrows exact 64-bit ties directly to `[lo + lt, lo + lt + eq)`.
        if hi - lo <= 16 {
            let mut lt = 0usize;
            let mut eq = 0usize;
            for &k in &self.fast_keys[lo..hi] {
                lt += usize::from(k < target_u64);
                eq += usize::from(k == target_u64);
            }
            if eq == 0 {
                return lo + lt;
            }
            lo += lt;
            hi = lo + eq;
        }

        let b = &page.0;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k_u64 = self.fast_keys[mid];
            let ord = if k_u64 < target_u64 {
                Ordering::Less
            } else if k_u64 > target_u64 {
                Ordering::Greater
            } else {
                // Exact 64-bit tie: compare full packed suffix + tag directly in `page`.
                let (cell_offset, entry_nibbles, entry_tag) = if self.compact_v3 {
                    let slot_off = self.dir_start + mid * BRANCH_V3_SLOT_BYTES;
                    (
                        u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize,
                        b[slot_off + 2] as usize,
                        b[slot_off + 3],
                    )
                } else {
                    let slot_off = self.dir_start + mid * DIR_SLOT_BYTES;
                    (
                        u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize,
                        b[slot_off + 4] as usize,
                        b[slot_off + 5],
                    )
                };
                let entry_bytes = entry_nibbles.div_ceil(2);
                cmp_packed_nibbles(
                    &b[cell_offset..cell_offset + entry_bytes],
                    entry_nibbles,
                    target_suffix,
                    target_nibbles,
                )
                .then_with(|| entry_tag.cmp(&target_tag))
            };
            if ord != Ordering::Greater {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Route `target` through this pre-parsed branch using L1-resident `u64` binary search,
    /// falling back to exact suffix comparison in `page` only on a 64-bit prefix tie.
    #[inline]
    pub fn child_for(&self, page: &AlignedPage, target: &DbKey) -> PageRef {
        let idx = self.child_index(page, target);
        if idx == 0 {
            self.leftmost
        } else {
            self.children[idx - 1]
        }
    }
}

/// Zero-allocation classification of `FlatAccount`-bearing children overlapping `[lo, hi]`.
#[derive(Debug, Clone, Copy)]
pub enum SingleAccountChild {
    /// Mathematically zero `KeyTag::FlatAccount` entries can exist in `[lo, hi]` beneath this branch.
    Empty,
    /// Exactly one child subtree `(PageRef, child_lo, child_hi)` overlaps `[lo, hi]`.
    One(PageRef, Option<DbKey>, Option<DbKey>),
    /// Two or more child subtrees overlap `[lo, hi]` (caller falls back to multi-child collector).
    Multi,
}

impl ParsedBranch {
    /// Visit all child `PageRef`s whose key range overlaps `[lo, hi]` in ascending order with
    /// ZERO heap allocation.
    #[inline]
    pub fn visit_overlapping_children(
        &self,
        page: &AlignedPage,
        lo: &DbKey,
        hi: &DbKey,
        mut f: impl FnMut(PageRef),
    ) {
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        for idx in i_lo..=i_hi {
            if idx == 0 {
                f(self.leftmost);
            } else {
                f(self.children[idx - 1]);
            }
        }
    }

    /// Zero-allocation fast path returning `Some(child)` when `[lo, hi]` falls entirely inside ONE
    /// child subtree (`95%+` of all leaf-bucket range scans!).
    #[inline]
    pub fn single_overlapping_child(
        &self,
        page: &AlignedPage,
        lo: &DbKey,
        hi: &DbKey,
    ) -> Option<PageRef> {
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        if i_lo == i_hi {
            Some(if i_lo == 0 {
                self.leftmost
            } else {
                self.children[i_lo - 1]
            })
        } else {
            None
        }
    }

    /// Zero-allocation fast path for `FlatAccount`-only `[lo, hi]` range routing.
    /// Prunes interior non-account subtrees BEFORE classifying `Multi`, so mega-contract ranges
    /// crossing pure-`FlatStorage` children stay zero-allocation `Empty` or `One`!
    #[inline]
    pub fn single_overlapping_account_child(
        &self,
        page: &AlignedPage,
        lo: &DbKey,
        hi: &DbKey,
        parent_lo: Option<&DbKey>,
        parent_hi: Option<&DbKey>,
    ) -> SingleAccountChild {
        let n = self.children.len();
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        let mut prev_sep = if i_lo == 0 {
            parent_lo.copied()
        } else {
            Some(self.sep_key(page, i_lo - 1))
        };
        let mut found = SingleAccountChild::Empty;
        for idx in i_lo..=i_hi {
            let next_sep = if idx < n {
                Some(self.sep_key(page, idx))
            } else {
                parent_hi.copied()
            };
            if interval_can_contain_flat_account(prev_sep.as_ref(), next_sep.as_ref()) {
                if !matches!(found, SingleAccountChild::Empty) {
                    return SingleAccountChild::Multi;
                }
                let child = if idx == 0 {
                    self.leftmost
                } else {
                    self.children[idx - 1]
                };
                found = SingleAccountChild::One(child, prev_sep, next_sep);
            }
            prev_sep = next_sep;
        }
        found
    }

    /// Visit ONLY child `(PageRef, child_lo, child_hi)` subtrees overlapping `[lo, hi]` that can
    /// mathematically contain at least one `KeyTag::FlatAccount` key, with ZERO heap allocation.
    #[inline]
    pub fn visit_overlapping_account_children(
        &self,
        page: &AlignedPage,
        lo: &DbKey,
        hi: &DbKey,
        parent_lo: Option<&DbKey>,
        parent_hi: Option<&DbKey>,
        mut f: impl FnMut(PageRef, Option<DbKey>, Option<DbKey>),
    ) {
        let n = self.children.len();
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        let mut prev_sep = if i_lo == 0 {
            parent_lo.copied()
        } else {
            Some(self.sep_key(page, i_lo - 1))
        };
        for idx in i_lo..=i_hi {
            let next_sep = if idx < n {
                Some(self.sep_key(page, idx))
            } else {
                parent_hi.copied()
            };
            if interval_can_contain_flat_account(prev_sep.as_ref(), next_sep.as_ref()) {
                let child = if idx == 0 {
                    self.leftmost
                } else {
                    self.children[idx - 1]
                };
                f(child, prev_sep, next_sep);
            }
            prev_sep = next_sep;
        }
    }

    /// Return all child `PageRef`s whose key interval overlaps `[lo, hi]` using two O(log n)
    /// L1-resident `u64` binary searches (zero linear key decoding!).
    #[inline]
    pub fn overlapping_children(&self, page: &AlignedPage, lo: &DbKey, hi: &DbKey) -> Vec<PageRef> {
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        let mut out = Vec::with_capacity(i_hi - i_lo + 1);
        for idx in i_lo..=i_hi {
            if idx == 0 {
                out.push(self.leftmost);
            } else {
                out.push(self.children[idx - 1]);
            }
        }
        out
    }

    /// Decode a single separator `DbKey` at slot `sep_idx` directly from `page`.
    #[inline]
    fn sep_key(&self, page: &AlignedPage, sep_idx: usize) -> DbKey {
        let b = &page.0;
        let (cell_offset, suffix_nibbles, tag_byte) = if self.compact_v3 {
            let slot_off = self.dir_start + sep_idx * BRANCH_V3_SLOT_BYTES;
            (
                u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize,
                b[slot_off + 2] as usize,
                b[slot_off + 3],
            )
        } else {
            let slot_off = self.dir_start + sep_idx * DIR_SLOT_BYTES;
            (
                u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize,
                b[slot_off + 4] as usize,
                b[slot_off + 5],
            )
        };
        let tag = KeyTag::try_from(tag_byte).expect("validated cached branch tag");
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        let suffix = NibblePath::from_packed_checked(
            &b[cell_offset..cell_offset + suffix_bytes],
            suffix_nibbles,
        )
        .expect("validated cached branch suffix");
        DbKey {
            path: self
                .prefix
                .concat(&suffix)
                .expect("validated cached branch path"),
            tag,
        }
    }

    /// Return ONLY child `(PageRef, child_lo, child_hi)` subtrees overlapping `[lo, hi]` that can
    /// mathematically contain at least one `KeyTag::FlatAccount` key — skipping 100% of interior
    /// mega-contract `FlatStorage` / `StorageMerkleAnchor` subtrees at the `BranchPage` level!
    pub fn overlapping_account_children(
        &self,
        page: &AlignedPage,
        lo: &DbKey,
        hi: &DbKey,
        parent_lo: Option<&DbKey>,
        parent_hi: Option<&DbKey>,
    ) -> Vec<(PageRef, Option<DbKey>, Option<DbKey>)> {
        let n = self.children.len();
        let i_lo = self.child_index(page, lo);
        let i_hi = self.child_index(page, hi);
        let mut out = Vec::with_capacity((i_hi - i_lo + 1).min(8));
        let mut prev_sep = if i_lo == 0 {
            parent_lo.copied()
        } else {
            Some(self.sep_key(page, i_lo - 1))
        };
        for idx in i_lo..=i_hi {
            let next_sep = if idx < n {
                Some(self.sep_key(page, idx))
            } else {
                parent_hi.copied()
            };
            if interval_can_contain_flat_account(prev_sep.as_ref(), next_sep.as_ref()) {
                let child = if idx == 0 {
                    self.leftmost
                } else {
                    self.children[idx - 1]
                };
                out.push((child, prev_sep, next_sep));
            }
            prev_sep = next_sep;
        }
        out
    }
}

/// Returns `false` iff the half-open B+ tree child interval `[lo_sep, hi_sep)` is strictly
/// confined within ONE contract's storage namespace (`FlatStorage`/`StorageMerkleAnchor`/
/// `StorageNode` after `FlatAccount(A)`), proving mathematically that ZERO `KeyTag::FlatAccount`
/// entries can exist anywhere inside that entire child subtree!
#[inline]
pub fn interval_can_contain_flat_account(lo_sep: Option<&DbKey>, hi_sep: Option<&DbKey>) -> bool {
    if let (Some(lo), Some(hi)) = (lo_sep, hi_sep)
        && lo.path.len() >= 64
        && hi.path.len() >= 64
        && lo.path.packed_bytes()[..32] == hi.path.packed_bytes()[..32]
        && (lo.path.len() > 64 || (lo.tag as u8) > (KeyTag::FlatAccount as u8))
    {
        return false;
    }
    true
}

/// Compare the first `common_nibbles` of two packed high-nibble-first byte slices using
/// word-wide slice comparison for full bytes plus a single masked high-nibble check if odd.
/// Load a big-endian `u64` from the first 8 bytes of `s` with a single slice check so LLVM
/// compiles it to a single `movq`+`bswap` (or `movbe`) instead of 8 per-byte bounds checks.
#[inline(always)]
fn load_be_u64(s: &[u8]) -> u64 {
    let arr: [u8; 8] = s[..8].try_into().unwrap();
    u64::from_be_bytes(arr)
}

/// Compare two equal-length byte slices using word-wide big-endian integer compares to avoid
/// `memcmp` function-call overhead on short, medium, and 32–64 byte key suffixes.
#[inline]
fn fast_cmp_equal_len_bytes(a: &[u8], b: &[u8]) -> Ordering {
    debug_assert_eq!(a.len(), b.len());
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (aw_bytes, bw_bytes) in ac.iter().zip(bc.iter()) {
        let aw = u64::from_be_bytes(*aw_bytes);
        let bw = u64::from_be_bytes(*bw_bytes);
        if aw != bw {
            return aw.cmp(&bw);
        }
    }
    let rem = ar.len();
    if rem >= 4 {
        let aw = u32::from_be_bytes(ar[..4].try_into().unwrap());
        let bw = u32::from_be_bytes(br[..4].try_into().unwrap());
        if aw != bw {
            return aw.cmp(&bw);
        }
        return ar[4..].cmp(&br[4..]);
    }
    match rem {
        0 => Ordering::Equal,
        1 => ar[0].cmp(&br[0]),
        2 => u16::from_be_bytes([ar[0], ar[1]]).cmp(&u16::from_be_bytes([br[0], br[1]])),
        3 => u16::from_be_bytes([ar[0], ar[1]])
            .cmp(&u16::from_be_bytes([br[0], br[1]]))
            .then_with(|| ar[2].cmp(&br[2])),
        _ => unreachable!(),
    }
}

#[inline]
fn cmp_packed_nibbles_common(a: &[u8], b: &[u8], common_nibbles: usize) -> Ordering {
    let full_bytes = common_nibbles >> 1;
    let ord = fast_cmp_equal_len_bytes(&a[..full_bytes], &b[..full_bytes]);
    if ord != Ordering::Equal {
        return ord;
    }
    if (common_nibbles & 1) == 1 {
        (a[full_bytes] & 0xf0).cmp(&(b[full_bytes] & 0xf0))
    } else {
        Ordering::Equal
    }
}

/// Lexicographically compare two packed high-nibble-first nibble paths without unpacking.
#[inline]
fn cmp_packed_nibbles(a: &[u8], a_nibbles: usize, b: &[u8], b_nibbles: usize) -> Ordering {
    let common = a_nibbles.min(b_nibbles);
    cmp_packed_nibbles_common(a, b, common).then_with(|| a_nibbles.cmp(&b_nibbles))
}

/// Compute the longest common nibble prefix of a non-empty sorted slice of keys.
pub fn common_prefix_of_sorted_keys<F>(count: usize, get_key: F) -> NibblePath
where
    F: Fn(usize) -> DbKey,
{
    if count == 0 {
        return NibblePath::empty();
    }
    let first = get_key(0);
    if count == 1 {
        return first.path;
    }
    let last = get_key(count - 1);
    let lcp = first.path.common_prefix_len(&last.path);
    first.path.slice(0, lcp)
}

/// Exact encoded byte size for a DataPage or BranchPage with sorted `(key, value_len)` entries.
pub fn encoded_directory_page_bytes<F>(count: usize, get_entry: F) -> usize
where
    F: Fn(usize) -> (DbKey, usize),
{
    if count == 0 {
        return ORDINARY_HEADER_LEN;
    }
    let first = get_entry(0).0;
    let last = get_entry(count - 1).0;
    let prefix_len = if count == 1 {
        first.path.len()
    } else {
        first.path.common_prefix_len(&last.path)
    };
    let prefix_bytes = prefix_len.div_ceil(2);
    let mut total = ORDINARY_HEADER_LEN + prefix_bytes + count * DIR_SLOT_BYTES;
    for i in 0..count {
        let (k, val_len) = get_entry(i);
        let suffix_nibbles = k.path.len() - prefix_len;
        total += suffix_nibbles.div_ceil(2) + val_len;
    }
    total
}

/// Exact encoded byte size for a `BranchPage` (v1/v2 `6 B` slot + `16 B` `PageRef`) or Format v3
/// compact `BranchV3` (`4 B` slot + `12 B` `PageRef48`, `+30–45%` higher fanout!).
pub fn encoded_branch_page_bytes_for_format<F>(compact_v3: bool, count: usize, get_key: F) -> usize
where
    F: Fn(usize) -> DbKey,
{
    if count == 0 {
        return ORDINARY_HEADER_LEN;
    }
    let first = get_key(0);
    let last = get_key(count - 1);
    let prefix_len = if count == 1 {
        first.path.len()
    } else {
        first.path.common_prefix_len(&last.path)
    };
    let prefix_bytes = prefix_len.div_ceil(2);
    let (slot_bytes, ref_bytes) = if compact_v3 {
        (BRANCH_V3_SLOT_BYTES, PAGE_REF_48_BYTES)
    } else {
        (DIR_SLOT_BYTES, 16)
    };
    let mut total = ORDINARY_HEADER_LEN + prefix_bytes + count * slot_bytes;
    for i in 0..count {
        let k = get_key(i);
        let suffix_nibbles = k.path.len() - prefix_len;
        total += suffix_nibbles.div_ceil(2) + ref_bytes;
    }
    total
}

/// Encode a sorted `BranchPage` (`level >= 1`) using either Format v1/v2 (`Branch`) or Format v3
/// compact (`BranchV3`: `4 B` slot + `12 B` `PageRef48`).
pub fn encode_branch_page_for_format(
    compact_v3: bool,
    level: u8,
    own_ref: PageRef,
    leftmost: PageRef,
    entries: &[(DbKey, PageRef)],
) -> Result<AlignedPage, PageError> {
    if compact_v3 {
        encode_branch_v3_page(level, own_ref, leftmost, entries)
    } else {
        encode_branch_page(level, own_ref, leftmost, entries)
    }
}

/// Encode a sorted Format v3 compact `BranchV3` page (`level >= 1`, `4 B` directory slot + `12 B`
/// `PageRef48` = `+30–45%` higher fanout than Format v1/v2 `BranchPage`).
pub fn encode_branch_v3_page(
    level: u8,
    own_ref: PageRef,
    leftmost: PageRef,
    entries: &[(DbKey, PageRef)],
) -> Result<AlignedPage, PageError> {
    if level == 0 {
        return Err(PageError::InvalidTreeLevel(0));
    }
    if own_ref.id < 2 {
        return Err(PageError::InvalidPageRef(own_ref));
    }
    if leftmost.id < 2 {
        return Err(PageError::InvalidPageRef(leftmost));
    }
    for i in 1..entries.len() {
        if entries[i - 1].0 >= entries[i].0 {
            return Err(PageError::KeysOutOfOrder(i));
        }
    }

    let prefix = common_prefix_of_sorted_keys(entries.len(), |i| entries[i].0);
    let prefix_bytes = prefix.packed_bytes();
    let dir_start = ORDINARY_HEADER_LEN + prefix_bytes.len();
    let lo = dir_start + entries.len() * BRANCH_V3_SLOT_BYTES;

    let mut total_cells = 0usize;
    for (k, child) in entries {
        if child.id < 2 {
            return Err(PageError::InvalidPageRef(*child));
        }
        let suffix_nibbles = k.path.len() - prefix.len();
        total_cells += suffix_nibbles.div_ceil(2) + PAGE_REF_48_BYTES;
    }
    if lo + total_cells > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells,
        });
    }

    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    b[ORDINARY_HEADER_LEN..dir_start].copy_from_slice(prefix_bytes);

    let mut cursor = PAGE_SIZE;
    for (i, (k, child)) in entries.iter().enumerate() {
        let suffix = k.path.slice(prefix.len(), k.path.len());
        let suffix_packed = suffix.packed_bytes();
        let cell_len = suffix_packed.len() + PAGE_REF_48_BYTES;
        cursor -= cell_len;

        b[cursor..cursor + suffix_packed.len()].copy_from_slice(suffix_packed);
        child.encode_48(&mut b[cursor + suffix_packed.len()..cursor + cell_len])?;

        let slot_off = dir_start + i * BRANCH_V3_SLOT_BYTES;
        b[slot_off..slot_off + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
        b[slot_off + 2] = suffix.len() as u8;
        b[slot_off + 3] = k.tag as u8;
    }

    let header = OrdinaryHeader {
        kind: PageKind::BranchV3,
        tree_level: level,
        prefix_nibbles: prefix.len() as u8,
        entry_count: entries.len() as u16,
        lo: lo as u16,
        hi: cursor as u16,
        own_ref,
        aux_ref: leftmost,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Encode a sorted `DataPage` (level 0) using either Format v1–v4 (`Data`) or Format v5
/// prefix-compressed (`DataV5`: in-page Owner Dictionary + `4 B` slots + `gen == 1` 0-byte elision
/// / LEB128 varint + trailing-zero `U256` trimming).
pub fn encode_data_page_for_format(
    compact_v5: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    encode_data_page_with_flags(compact_v5, false, false, own_ref, entries)
}

/// Encode a sorted Format v6 `DataV5` leaf page (`level 0`), automatically selecting the
/// **Columnar Fixed-Stride Single-Owner Storage Leaf** sub-layout (`owner_count == 0xFF`) for
/// homogeneous single-owner uniform-generation `FlatStorage` leaves (`>= 2` entries), and falling
/// back seamlessly to standard `DataV5` for all mixed-owner / account / anchor / mixed-gen pages.
pub fn encode_data_v6_page(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    encode_data_page_with_flags(true, true, false, own_ref, entries)
}

/// Reusable worker-local scratch buffers for [`encode_data_v5_page_inner_with_scratch`] so
/// checkpoint encoding workers avoid per-page `Vec` allocations across ~150k+ dirty pages.
#[derive(Default)]
pub(crate) struct EncodeDataV5Scratch {
    /// Index into `entries` for each distinct multi-entry owner in the page's Owner Dictionary.
    owner_entry_indices: Vec<usize>,
    entry_owner_idx: Vec<Option<u8>>,
    val_plans: Vec<(u8, usize, u16)>,
    anchor_plans: Vec<AnchorLocalPlan>,
}

/// Internal `CowTx` / `bulk.rs` leaf encoder with explicit Format v5 / Format v6 columnar /
/// internal staging flags. Public `encode_data_v5_page`, `encode_data_v6_page`, and
/// `encode_data_page_for_format` strictly reject untrusted `ctag = 6` staging inputs!
pub(crate) fn encode_data_page_with_flags(
    compact_v5: bool,
    columnar_v6: bool,
    allow_staging: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    if compact_v5 {
        encode_data_v5_page_inner(own_ref, entries, columnar_v6, allow_staging)
    } else {
        encode_data_page(own_ref, entries)
    }
}

/// Scratch-reusing variant of [`encode_data_page_with_flags`] for checkpoint encoding workers.
pub(crate) fn encode_data_page_with_flags_scratch(
    compact_v5: bool,
    columnar_v6: bool,
    allow_staging: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    scratch: &mut EncodeDataV5Scratch,
) -> Result<AlignedPage, PageError> {
    if compact_v5 {
        encode_data_v5_page_inner_with_scratch(
            own_ref,
            entries,
            columnar_v6,
            allow_staging,
            scratch,
        )
    } else {
        encode_data_page(own_ref, entries)
    }
}

/// Internal `CowTx` encoder allowing verified internal staging `ctag = 6` (`HashedSingleLeaf`)
/// references in co-located Format v6 `StateMerkleAnchor`s to convert directly to 35-byte
/// `ctag = 5` refs without re-hashing. Public `encode_data_v5_page` / `encode_data_page_for_format`
/// strictly reject untrusted `ctag = 6` inputs!
pub(crate) fn encode_data_page_for_format_cow(
    compact_v5: bool,
    columnar_v6: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    encode_data_page_with_flags(compact_v5, columnar_v6, true, own_ref, entries)
}

/// Scratch-reusing variant of [`encode_data_page_for_format_cow`] for checkpoint encoding workers.
pub(crate) fn encode_data_page_for_format_cow_scratch(
    compact_v5: bool,
    columnar_v6: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    scratch: &mut EncodeDataV5Scratch,
) -> Result<AlignedPage, PageError> {
    encode_data_page_with_flags_scratch(compact_v5, columnar_v6, true, own_ref, entries, scratch)
}

/// Checked exact encoded byte size for a Format v6 leaf page (`columnar_v6 = true`).
/// Validates strict ascending key ordering and canonical `DbKey` path lengths before sizing;
/// guaranteed 100% byte-identical to [`encode_data_v6_page`] on valid inputs!
pub fn encoded_data_v6_page_bytes<'a, F>(count: usize, get_entry: F) -> Result<usize, PageError>
where
    F: Fn(usize) -> (DbKey, &'a [u8]),
{
    let mut prev: Option<DbKey> = None;
    for i in 0..count {
        let (k, _) = get_entry(i);
        k.validate_data_key()?;
        if let Some(p) = prev
            && p >= k
        {
            return Err(PageError::KeysOutOfOrder(i));
        }
        prev = Some(k);
    }
    Ok(encoded_data_page_bytes_with_flags(
        true, true, count, get_entry,
    ))
}

/// Exact encoded byte size for a `DataPage` (`compact_v5 = false`) or Format v5 prefix-compressed
/// `DataV5` page (`compact_v5 = true`). Guaranteed 100% byte-identical to `encode_data_page_for_format`!
pub fn encoded_data_page_bytes_for_format<'a, F>(
    compact_v5: bool,
    count: usize,
    get_entry: F,
) -> usize
where
    F: Fn(usize) -> (DbKey, &'a [u8]),
{
    encoded_data_page_bytes_with_flags(compact_v5, false, count, get_entry)
}

/// Exact encoded byte size for Format v1–v4 (`Data`), Format v5 (`DataV5`), or Format v6
/// (`DataV5` + columnar single-owner storage leaves). Guaranteed 100% byte-identical to
/// [`encode_data_page_with_flags`]!
pub(crate) fn encoded_data_page_bytes_with_flags<'a, F>(
    compact_v5: bool,
    columnar_v6: bool,
    count: usize,
    get_entry: F,
) -> usize
where
    F: Fn(usize) -> (DbKey, &'a [u8]),
{
    if !compact_v5 {
        return encoded_directory_page_bytes(count, |i| {
            let (k, v) = get_entry(i);
            (k, v.len())
        });
    }
    if count == 0 {
        // Header + 1-byte `owner_count = 0`.
        return ORDINARY_HEADER_LEN + 1;
    }
    if columnar_v6 && let Some(plan) = columnar_storage_plan(count, &get_entry) {
        return plan.total_bytes;
    }
    let first = get_entry(0).0;
    let last = get_entry(count - 1).0;
    let prefix_len = if count == 1 {
        first.path.len()
    } else {
        first.path.common_prefix_len(&last.path)
    };
    let prefix_bytes = prefix_len.div_ceil(2);

    // O(n) single-pass owner-dictionary accounting over contiguous runs of `FlatAccount`/`FlatStorage`.
    let can_use_dict = prefix_len <= 60;
    let owner_suffix_bytes = if can_use_dict {
        (64 - prefix_len).div_ceil(2)
    } else {
        0
    };
    let mut owner_count = 0usize;
    let mut last_dict_acct: Option<[u8; 32]> = None;
    let mut cell_total = 0usize;

    let mut i = 0usize;
    while i < count {
        let (k, v) = get_entry(i);
        if can_use_dict && matches!(k.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
            let acct_bytes: [u8; 32] = k.path.packed_bytes()[0..32].try_into().unwrap();
            let mut j = i + 1;
            while j < count {
                let (kj, _) = get_entry(j);
                if matches!(kj.tag, KeyTag::FlatAccount | KeyTag::FlatStorage)
                    && kj.path.packed_bytes()[0..32] == acct_bytes
                {
                    j += 1;
                } else {
                    break;
                }
            }
            let run_len = j - i;
            let use_dict = run_len >= 2 && owner_count < 255 && last_dict_acct != Some(acct_bytes);
            if use_dict {
                owner_count += 1;
                last_dict_acct = Some(acct_bytes);
            }
            for idx in i..j {
                let (ke, ve) = get_entry(idx);
                let key_cell_bytes = if use_dict {
                    if ke.tag == KeyTag::FlatAccount { 0 } else { 32 }
                } else {
                    (ke.path.len() - prefix_len).div_ceil(2)
                };
                let (_, val_cell_bytes) = v5_encoded_value_meta(ke.tag, ve);
                cell_total += key_cell_bytes + val_cell_bytes;
            }
            i = j;
        } else {
            let key_cell_bytes = (k.path.len() - prefix_len).div_ceil(2);
            let val_cell_bytes = if k.tag == KeyTag::StateMerkleAnchor {
                if let Some(plan) = v5_plan_state_anchor_local_refs(i, k, v, count, &get_entry) {
                    plan.encoded_len
                } else {
                    v.len()
                }
            } else {
                v5_encoded_value_meta(k.tag, v).1
            };
            cell_total += key_cell_bytes + val_cell_bytes;
            i += 1;
        }
    }

    ORDINARY_HEADER_LEN
        + prefix_bytes
        + 1
        + owner_count * owner_suffix_bytes
        + count * DATA_V5_SLOT_BYTES
        + cell_total
}

#[inline]
pub(crate) fn varint_u64_len(mut v: u64) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        v >>= 7;
        len += 1;
    }
    len
}

#[inline]
fn encode_varint_u64(mut v: u64, dst: &mut [u8]) -> usize {
    let mut i = 0usize;
    while v >= 0x80 {
        dst[i] = ((v as u8) & 0x7F) | 0x80;
        v >>= 7;
        i += 1;
    }
    dst[i] = v as u8;
    i + 1
}

#[inline]
fn decode_varint_u64(src: &[u8]) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for (i, &b) in src.iter().enumerate().take(10) {
        if i == 9 && b > 1 {
            return None;
        }
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            // Reject non-canonical trailing 0x00 continuation byte.
            if i > 0 && b == 0 {
                return None;
            }
            return Some((val, i + 1));
        }
        shift += 7;
    }
    None
}

/// Compute `(meta_flags, encoded_val_len)` for a Format v5 `DataV5` entry value.
#[inline]
fn v5_encoded_value_meta(tag: KeyTag, val: &[u8]) -> (u8, usize) {
    match tag {
        KeyTag::FlatAccount if (11..=83).contains(&val.len()) => {
            let sgen = u64::from_le_bytes(val[0..8].try_into().unwrap());
            if sgen == 1 {
                (DATA_V5_FLAG_GEN_DEFAULT_1, val.len() - 8)
            } else {
                (
                    DATA_V5_FLAG_GEN_VARINT,
                    varint_u64_len(sgen) + (val.len() - 8),
                )
            }
        }
        KeyTag::FlatStorage if (9..=40).contains(&val.len()) => {
            let sgen = u64::from_le_bytes(val[0..8].try_into().unwrap());
            let (gen_flag, gen_bytes) = if sgen == 1 {
                (DATA_V5_FLAG_GEN_DEFAULT_1, 0usize)
            } else {
                (DATA_V5_FLAG_GEN_VARINT, varint_u64_len(sgen))
            };
            let payload = &val[8..];
            let mut tz = 0usize;
            while tz + 1 < payload.len() && payload[payload.len() - 1 - tz] == 0 {
                tz += 1;
            }
            if tz >= 2 && payload[payload.len() - 1 - tz] != 0 {
                (
                    gen_flag | DATA_V5_FLAG_VAL_TZ,
                    gen_bytes + 1 + (payload.len() - tz),
                )
            } else {
                (gen_flag, gen_bytes + payload.len())
            }
        }
        _ => (0u8, val.len()),
    }
}

/// Return the exact compressed payload byte length for a `(tag, val)` entry inside a `DataV5` page.
#[inline]
pub fn v5_encoded_value_len(tag: KeyTag, val: &[u8]) -> usize {
    v5_encoded_value_meta(tag, val).1
}

/// Parse a `wire tag 5` (`SplitBranch16`) anchor header, returning `(branch_path, children_off)`.
#[inline]
fn parse_split16_v4_header(raw: &[u8]) -> Option<(CompactPath, usize)> {
    if raw.len() < 4 || raw[0] != 5 {
        return None;
    }
    let plen = raw[1] as usize;
    if plen >= 64 {
        return None;
    }
    let pbytes = plen.div_ceil(2);
    let ref_off = 2 + pbytes;
    if raw.len() <= ref_off {
        return None;
    }
    let branch_path = CompactPath::from_packed_checked(&raw[2..ref_off], plen).ok()?;
    let rtag = raw[ref_off];
    let children_off = if rtag == 0 {
        ref_off + 33
    } else if rtag <= 31 {
        ref_off + 1 + rtag as usize
    } else {
        return None;
    };
    if children_off > raw.len() {
        return None;
    }
    Some((branch_path, children_off))
}

#[inline]
fn cmp_dbkey_to_flat_account(k: &DbKey, acct_bytes: &[u8; 32]) -> Ordering {
    let k_len = k.path.len();
    let k_bytes = k.path.packed_bytes();
    if k_len == 64 {
        k_bytes[..32]
            .cmp(acct_bytes.as_slice())
            .then_with(|| (k.tag as u8).cmp(&(KeyTag::FlatAccount as u8)))
    } else if k_len > 64 {
        // 64..=128 nibbles: compare first 32 bytes; if equal, `k_len > 64` is Greater!
        k_bytes[..32]
            .cmp(acct_bytes.as_slice())
            .then(Ordering::Greater)
    } else {
        // `< 64` nibbles (e.g. StateMerkleAnchor): compare common `k_len` nibbles; if equal, Less!
        cmp_packed_nibbles_common(k_bytes, acct_bytes, k_len).then(Ordering::Less)
    }
}

/// Reconstruct a `StateMerkleAnchor`'s `CompactPath` (`len <= 63`) on the stack from
/// `(page_prefix, suffix_bytes, suffix_nibbles)` with ZERO heap allocations.
#[inline]
fn reconstruct_anchor_compact_path(
    page_prefix: &NibblePath,
    suffix_bytes: &[u8],
    suffix_nibbles: usize,
) -> Option<CompactPath> {
    let pfx_len = page_prefix.len();
    let total = pfx_len + suffix_nibbles;
    if total > 63 {
        return None;
    }
    let mut cp = CompactPath::from_nibble_path(page_prefix).ok()?;
    for j in 0..suffix_nibbles {
        let byte = suffix_bytes[j >> 1];
        let nib = if (j & 1) == 0 { byte >> 4 } else { byte & 0x0f };
        cp.push(nib).ok()?;
    }
    Some(cp)
}

/// Zero-allocation admission guard for unflagged (`0x40` NOT set) `StateMerkleAnchor` cells on
/// `DataV5` pages: strictly validates `wire tag 5` (`SplitBranch16`) framing, child prefix bounds
/// against `anchor_path`, and exact byte length while rejecting local (`ctag = 5`) and staging
/// (`ctag = 6`) child tags. Non-`wire tag 5` legacy wire tags (`0, 1, 2, 3, 4, 6`) pass through.
#[inline]
fn validate_unflagged_v5_state_anchor(
    page_prefix: &NibblePath,
    suffix_bytes: &[u8],
    suffix_nibbles: usize,
    raw: &[u8],
) -> bool {
    if raw.first() != Some(&5u8) {
        return true;
    }
    let Some(anchor_path) =
        reconstruct_anchor_compact_path(page_prefix, suffix_bytes, suffix_nibbles)
    else {
        return false;
    };
    validate_split16_v5_wire_input(&anchor_path, raw, false)
}

/// Shared strict zero-allocation structural validator for `wire tag 5` (`SplitBranch16`)
/// `StateMerkleAnchor` payloads across BOTH page encoding and page decoding.
///
/// - Non-`wire tag 5` payloads return `true` (legitimate legacy wire tags `0, 1, 2, 3, 4, 6`).
/// - `wire tag 5` payloads MUST have a valid header whose `branch_path` extends `anchor_path`,
///   exact child framing for all 16 slots, context-checked `ctag = 3` children extending
///   `anchor_path || nib`, NO raw `ctag = 5`, NO `ctag = 6` unless `allow_staging`, and ZERO
///   trailing bytes.
#[inline]
fn validate_split16_v5_wire_input(
    anchor_path: &CompactPath,
    raw: &[u8],
    allow_staging: bool,
) -> bool {
    if raw.first() != Some(&5u8) {
        return true;
    }
    let Some((branch_path, mut pos)) = parse_split16_v4_header(raw) else {
        return false;
    };
    // `branch_path` MUST extend `anchor_path` (`branch_path == anchor_path` for multi-child
    // branches, or `branch_path > anchor_path` for single-child extensions).
    let alen = anchor_path.len();
    if branch_path.len() < alen
        || cmp_packed_nibbles_common(branch_path.packed_bytes(), anchor_path.packed_bytes(), alen)
            != Ordering::Equal
    {
        return false;
    }
    // Single-child extension (`branch_path.len() > alen`) can NEVER carry `ctag = 6` staging refs
    // and can have at most 1 non-empty child; for multi-child branches, children are indexed at
    // `anchor_path || nib == branch_path || nib`.
    let is_ext = branch_path.len() > alen;
    let mut non_empty_count = 0u8;
    for nib in 0..16u8 {
        if pos >= raw.len() {
            return false;
        }
        match raw[pos] {
            0 => pos += 1,
            1 | 2 | 4 => {
                if pos + 33 > raw.len() {
                    return false;
                }
                if is_ext {
                    // Compact ctag 1/2/4 implies `child_path == branch_path || nib`, which is
                    // impossible for a single-child extension where `branch_path.len() > alen`.
                    return false;
                }
                non_empty_count += 1;
                pos += 33;
            }
            3 => {
                if pos + 3 > raw.len() {
                    return false;
                }
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                let end = pos + 3 + clen;
                if end > raw.len() {
                    return false;
                }
                let child_slice = &raw[pos + 3..end];
                if !validate_compact_child_wire(child_slice, anchor_path, nib) {
                    return false;
                }
                if child_slice.first() != Some(&0u8) {
                    non_empty_count += 1;
                }
                pos = end;
            }
            SPLIT16_CTAG_STAGING_SINGLETON if allow_staging && !is_ext => {
                if pos + 65 > raw.len() {
                    return false;
                }
                let key_bytes: [u8; 32] = raw[pos + 1..pos + 33].try_into().unwrap();
                if !packed_key_matches_child_prefix(&key_bytes, anchor_path, nib) {
                    return false;
                }
                non_empty_count += 1;
                pos += 65;
            }
            _ => return false,
        }
    }
    if is_ext && non_empty_count > 1 {
        return false;
    }
    pos == raw.len()
}

/// Zero-allocation context-aware structural validator for a `ctag = 3` child slice inside
/// `wire tag 5` (`SplitBranch16`): validates wire tags `0, 1, 2, 3, 6`, enforces child prefix &
/// depth invariants against `(parent_branch_path, nib)`, and strictly rejects nested `4 | 5` or
/// unknown/truncated/trailing bytes with ZERO heap allocations.
#[inline]
fn validate_compact_child_wire(child: &[u8], parent_branch_path: &CompactPath, nib: u8) -> bool {
    let parent_len = parent_branch_path.len();
    if parent_len >= 64 {
        return false;
    }
    let child_depth = parent_len + 1;
    let Some(&tag) = child.first() else {
        return false;
    };
    match tag {
        0 => child.len() == 1,
        1 => {
            if child.len() < 35 {
                return false;
            }
            let rlp_len = u16::from_le_bytes([child[33], child[34]]) as usize;
            if 35 + rlp_len != child.len() {
                return false;
            }
            let key_bytes: [u8; 32] = child[1..33].try_into().unwrap();
            packed_key_matches_child_prefix(&key_bytes, parent_branch_path, nib)
        }
        2 | 3 | 6 => {
            if child.len() < 3 {
                return false;
            }
            let plen = child[1] as usize;
            if plen < child_depth || plen > 64 {
                return false;
            }
            let pbytes = plen.div_ceil(2);
            let ref_off = 2 + pbytes;
            if child.len() < ref_off + 1 {
                return false;
            }
            if (plen & 1) == 1 && (child[ref_off - 1] & 0x0f) != 0 {
                return false;
            }
            if !packed_prefix_matches_child_prefix(&child[2..ref_off], parent_branch_path, nib) {
                return false;
            }
            let rtag = child[ref_off];
            let end = if rtag == 0 {
                ref_off + 33
            } else if rtag <= 31 {
                ref_off + 1 + rtag as usize
            } else {
                return false;
            };
            end == child.len()
        }
        _ => false,
    }
}

#[inline]
fn packed_prefix_matches_child_prefix(
    child_packed: &[u8],
    branch_path: &CompactPath,
    nib: u8,
) -> bool {
    let plen = branch_path.len();
    let full_bytes = plen / 2;
    let bp = branch_path.packed_bytes();
    if child_packed.len() <= full_bytes || child_packed[..full_bytes] != bp[..full_bytes] {
        return false;
    }
    if (plen & 1) == 1 {
        let expected_byte = (bp[full_bytes] & 0xf0) | (nib & 0x0f);
        child_packed[full_bytes] == expected_byte
    } else {
        (child_packed[full_bytes] >> 4) == nib
    }
}

#[inline]
fn packed_key_matches_child_prefix(
    key_bytes: &[u8; 32],
    branch_path: &CompactPath,
    nib: u8,
) -> bool {
    let plen = branch_path.len();
    let full_bytes = plen / 2;
    let bp = branch_path.packed_bytes();
    if key_bytes[..full_bytes] != bp[..full_bytes] {
        return false;
    }
    if (plen & 1) == 1 {
        // High nibble of byte `full_bytes` is the last nibble of `branch_path`; low nibble is `nib`.
        let expected_byte = (bp[full_bytes] & 0xf0) | (nib & 0x0f);
        key_bytes[full_bytes] == expected_byte
    } else {
        // High nibble of byte `full_bytes` is `nib`.
        (key_bytes[full_bytes] >> 4) == nib
    }
}

#[inline]
pub(crate) fn flat_account_rlp_matches(flat_acct_val: &[u8], expected_rlp: &[u8]) -> bool {
    let Ok((row, _)) = FlatAccountRow::decode_for_format(flat_acct_val, true) else {
        return false;
    };
    let mut rlp_buf = [0u8; 112];
    row.account.encode_rlp_stack(&mut rlp_buf) == expected_rlp
}

/// Extract qualifying canonical `ctag = 3` `SingleLeaf` children from a `wire tag 5`
/// `StateMerkleAnchor` for O(1) incremental `DataV5` size tracking in `bulk.rs::LeafBuffer`.
/// Returns `true` iff all qualifying `SingleLeaf` RLPs fit in the `112`-byte stack buffer.
pub(crate) fn extract_state_anchor_single_leaves(
    anchor_key: DbKey,
    raw: &[u8],
    out: &mut Vec<([u8; 32], usize, [u8; 112], u8)>,
) -> bool {
    out.clear();
    let Some((branch_path, mut pos)) = parse_split16_v4_header(raw) else {
        return true;
    };
    // Exact structural agreement with `v5_plan_state_anchor_local_refs` & `validate_v5_local_ref_anchor`:
    // require `branch_path == anchor_key.path` and valid compact child wire encoding!
    if branch_path.len() != anchor_key.path.len()
        || cmp_packed_nibbles_common(
            branch_path.packed_bytes(),
            anchor_key.path.packed_bytes(),
            branch_path.len(),
        ) != Ordering::Equal
    {
        return true;
    }
    let child_depth = branch_path.len() + 1;
    for nib in 0..16u8 {
        if pos >= raw.len() {
            out.clear();
            return true;
        }
        match raw[pos] {
            0 => pos += 1,
            1 | 2 | 4 => {
                if pos + 33 > raw.len() {
                    out.clear();
                    return true;
                }
                pos += 33;
            }
            3 => {
                if pos + 3 > raw.len() {
                    out.clear();
                    return true;
                }
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                let end = pos + 3 + clen;
                if end > raw.len() {
                    out.clear();
                    return true;
                }
                let child_slice = &raw[pos + 3..end];
                if !validate_compact_child_wire(child_slice, &branch_path, nib) {
                    out.clear();
                    return true;
                }
                if child_slice.len() >= 35 && child_slice[0] == 1 && clen + 3 > 35 {
                    let rlp_len = u16::from_le_bytes([child_slice[33], child_slice[34]]) as usize;
                    if 35 + rlp_len == child_slice.len()
                        && leaf_rlp_encoded_len(child_depth, rlp_len) >= 32
                    {
                        let key_bytes: [u8; 32] = child_slice[1..33].try_into().unwrap();
                        if packed_key_matches_child_prefix(&key_bytes, &branch_path, nib) {
                            if rlp_len > 112 {
                                out.clear();
                                return false;
                            }
                            let mut rlp_buf = [0u8; 112];
                            rlp_buf[..rlp_len].copy_from_slice(&child_slice[35..]);
                            out.push((key_bytes, (clen + 3) - 35, rlp_buf, rlp_len as u8));
                        }
                    }
                }
                pos = end;
            }
            _ => {
                out.clear();
                return false;
            }
        }
    }
    if pos != raw.len() {
        out.clear();
    }
    true
}

#[derive(Clone, Copy)]
enum AnchorChildPlan {
    Copy {
        src_start: usize,
        src_end: usize,
    },
    CompressFromSingleLeaf {
        target_slot_idx: u16,
        key_off: usize,
        rlp_off: usize,
        rlp_len: usize,
    },
    CompressFromStaging {
        target_slot_idx: u16,
        key_off: usize,
        hash_off: usize,
    },
    UnresolvedStaging,
}

struct AnchorLocalPlan {
    header_len: usize,
    child_depth: usize,
    encoded_len: usize,
    any_local: bool,
    has_unresolved_staging: bool,
    children: [AnchorChildPlan; 16],
}

/// Analyze a `KeyTag::StateMerkleAnchor` (`wire tag 5` `SplitBranch16`) at `anchor_idx` against
/// subsequent entries on the same `DataV5` page, planning 35-byte page-local singleton references
/// (`ctag = 5`) for every `SingleLeaf` (`ctag = 3`) or staging `HashedSingleLeaf` (`ctag = 6`)
/// whose matching `FlatAccount` row resides on the exact same page!
fn v5_plan_state_anchor_local_refs<'a, F>(
    anchor_idx: usize,
    anchor_key: DbKey,
    raw: &[u8],
    count: usize,
    get_entry: &F,
) -> Option<AnchorLocalPlan>
where
    F: Fn(usize) -> (DbKey, &'a [u8]),
{
    if anchor_key.tag != KeyTag::StateMerkleAnchor {
        return None;
    }
    let (branch_path, children_off) = parse_split16_v4_header(raw)?;
    let plen = branch_path.len();
    // Exact structural agreement with `validate_v5_local_ref_anchor`: `branch_path` MUST equal
    // `anchor_key.path` so child nibbles are unambiguously indexed at `anchor_key.path.len()`.
    if plen != anchor_key.path.len()
        || cmp_packed_nibbles_common(
            branch_path.packed_bytes(),
            anchor_key.path.packed_bytes(),
            plen,
        ) != Ordering::Equal
    {
        return None;
    }
    let child_depth = plen + 1;
    let mut pos = children_off;
    let mut scan_idx = anchor_idx + 1;
    let mut encoded_len = children_off;
    let mut any_local = false;
    let mut has_unresolved_staging = false;
    let mut children = [AnchorChildPlan::Copy {
        src_start: 0,
        src_end: 0,
    }; 16];

    for (nib_usize, slot_plan) in children.iter_mut().enumerate() {
        if pos >= raw.len() {
            return None;
        }
        let nib = nib_usize as u8;
        let ctag = raw[pos];
        match ctag {
            0 => {
                *slot_plan = AnchorChildPlan::Copy {
                    src_start: pos,
                    src_end: pos + 1,
                };
                pos += 1;
                encoded_len += 1;
            }
            1 | 2 | 4 => {
                if pos + 33 > raw.len() {
                    return None;
                }
                *slot_plan = AnchorChildPlan::Copy {
                    src_start: pos,
                    src_end: pos + 33,
                };
                pos += 33;
                encoded_len += 33;
            }
            3 => {
                if pos + 3 > raw.len() {
                    return None;
                }
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                let end = pos + 3 + clen;
                if end > raw.len() {
                    return None;
                }
                let child_slice = &raw[pos + 3..end];
                if !validate_compact_child_wire(child_slice, &branch_path, nib) {
                    return None;
                }
                let mut compressed = false;
                if child_slice.len() >= 35 && child_slice[0] == 1 && clen + 3 > 35 {
                    let rlp_len = u16::from_le_bytes([child_slice[33], child_slice[34]]) as usize;
                    if 35 + rlp_len == child_slice.len()
                        && leaf_rlp_encoded_len(child_depth, rlp_len) >= 32
                    {
                        let key_bytes: [u8; 32] = child_slice[1..33].try_into().unwrap();
                        if packed_key_matches_child_prefix(&key_bytes, &branch_path, nib) {
                            while scan_idx < count {
                                let (sk, _) = get_entry(scan_idx);
                                if cmp_dbkey_to_flat_account(&sk, &key_bytes) == Ordering::Less {
                                    scan_idx += 1;
                                } else {
                                    break;
                                }
                            }
                            if scan_idx < count && scan_idx <= u16::MAX as usize {
                                let (sk, sv) = get_entry(scan_idx);
                                if sk.tag == KeyTag::FlatAccount
                                    && sk.path.packed_bytes()[..32] == key_bytes
                                    && flat_account_rlp_matches(sv, &child_slice[35..])
                                {
                                    *slot_plan = AnchorChildPlan::CompressFromSingleLeaf {
                                        target_slot_idx: scan_idx as u16,
                                        key_off: pos + 4,
                                        rlp_off: pos + 38,
                                        rlp_len,
                                    };
                                    encoded_len += 35;
                                    any_local = true;
                                    compressed = true;
                                    scan_idx += 1;
                                }
                            }
                        }
                    }
                }
                if !compressed {
                    *slot_plan = AnchorChildPlan::Copy {
                        src_start: pos,
                        src_end: end,
                    };
                    encoded_len += 3 + clen;
                }
                pos = end;
            }
            SPLIT16_CTAG_STAGING_SINGLETON => {
                if pos + 65 > raw.len() {
                    return None;
                }
                let key_bytes: [u8; 32] = raw[pos + 1..pos + 33].try_into().unwrap();
                let mut matched_slot: Option<u16> = None;
                if packed_key_matches_child_prefix(&key_bytes, &branch_path, nib) {
                    while scan_idx < count {
                        let (sk, _) = get_entry(scan_idx);
                        if cmp_dbkey_to_flat_account(&sk, &key_bytes) == Ordering::Less {
                            scan_idx += 1;
                        } else {
                            break;
                        }
                    }
                    if scan_idx < count && scan_idx <= u16::MAX as usize {
                        let (sk, sv) = get_entry(scan_idx);
                        if sk.tag == KeyTag::FlatAccount
                            && sk.path.packed_bytes()[..32] == key_bytes
                            && FlatAccountRow::decode_for_format(sv, true).is_ok()
                        {
                            matched_slot = Some(scan_idx as u16);
                            scan_idx += 1;
                        }
                    }
                }
                if let Some(slot_idx) = matched_slot {
                    *slot_plan = AnchorChildPlan::CompressFromStaging {
                        target_slot_idx: slot_idx,
                        key_off: pos + 1,
                        hash_off: pos + 33,
                    };
                    encoded_len += 35;
                    any_local = true;
                } else {
                    *slot_plan = AnchorChildPlan::UnresolvedStaging;
                    // Conservative worst-case account `SingleLeaf` (`3 + 35 + 110 = 148 B`) so
                    // split sizing never underestimates before `materialize_offpage_staging_anchor`.
                    encoded_len += 148;
                    has_unresolved_staging = true;
                }
                pos += 65;
            }
            _ => return None,
        }
    }
    if pos != raw.len() {
        return None;
    }
    Some(AnchorLocalPlan {
        header_len: children_off,
        child_depth,
        encoded_len,
        any_local,
        has_unresolved_staging,
        children,
    })
}

/// Fast O(1) check whether an encoded `StateMerkleAnchor` buffer contains any internal staging
/// `ctag = 6` (`HashedSingleLeaf`) children.
#[inline]
pub(crate) fn anchor_has_staging_refs(raw: &[u8]) -> bool {
    let Some((_, mut pos)) = parse_split16_v4_header(raw) else {
        return false;
    };
    for _ in 0..16 {
        if pos >= raw.len() {
            return false;
        }
        match raw[pos] {
            0 => pos += 1,
            1 | 2 | 4 => pos += 33,
            3 => {
                if pos + 3 > raw.len() {
                    return false;
                }
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                pos += 3 + clen;
            }
            SPLIT16_CTAG_STAGING_SINGLETON => return true,
            _ => return false,
        }
    }
    false
}

/// Materialize ONLY off-page `ctag = 6` (`HashedSingleLeaf`) children in a staged
/// `StateMerkleAnchor` buffer into canonical `ctag = 3` (`SingleLeaf`), leaving on-page `ctag = 6`
/// children untouched so `encode_data_v5_page` writes 35-byte `ctag = 5` refs with ZERO Keccak!
///
/// Returns `Ok(None)` with ZERO allocations when all `ctag = 6` children are already on-page.
pub(crate) fn materialize_offpage_staging_anchor<H, R, E>(
    raw: &[u8],
    mut has_on_page: H,
    mut resolve_acct_bytes: R,
) -> Result<Option<Vec<u8>>, E>
where
    H: FnMut(&[u8; 32]) -> bool,
    R: FnMut(&[u8; 32]) -> Result<Option<Vec<u8>>, E>,
{
    let Some((_, children_off)) = parse_split16_v4_header(raw) else {
        return Ok(None);
    };
    // First pass: check if ANY `ctag = 6` child is off-page (0 allocs in the ~99.5% common case!).
    let mut pos = children_off;
    let mut any_offpage = false;
    for _ in 0..16 {
        if pos >= raw.len() {
            return Ok(None);
        }
        match raw[pos] {
            0 => pos += 1,
            1 | 2 | 4 => pos += 33,
            3 => {
                if pos + 3 > raw.len() {
                    return Ok(None);
                }
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                pos += 3 + clen;
            }
            SPLIT16_CTAG_STAGING_SINGLETON => {
                if pos + 65 > raw.len() {
                    return Ok(None);
                }
                let key_bytes: [u8; 32] = raw[pos + 1..pos + 33].try_into().unwrap();
                if !has_on_page(&key_bytes) {
                    any_offpage = true;
                }
                pos += 65;
            }
            _ => return Ok(None),
        }
    }
    if !any_offpage || pos != raw.len() {
        return Ok(None);
    }

    // Second pass: rebuild buffer materializing ONLY off-page `ctag = 6` children to `ctag = 3`.
    let mut out = Vec::with_capacity(raw.len() + 256);
    out.extend_from_slice(&raw[..children_off]);
    let mut pos = children_off;
    for _ in 0..16 {
        match raw[pos] {
            0 => {
                out.push(0);
                pos += 1;
            }
            1 | 2 | 4 => {
                out.extend_from_slice(&raw[pos..pos + 33]);
                pos += 33;
            }
            3 => {
                let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                let end = pos + 3 + clen;
                out.extend_from_slice(&raw[pos..end]);
                pos = end;
            }
            SPLIT16_CTAG_STAGING_SINGLETON => {
                let key_bytes: [u8; 32] = raw[pos + 1..pos + 33].try_into().unwrap();
                if has_on_page(&key_bytes) {
                    out.extend_from_slice(&raw[pos..pos + 65]);
                } else if let Some(acct_bytes) = resolve_acct_bytes(&key_bytes)?
                    && let Ok((row, _)) = FlatAccountRow::decode_for_format(&acct_bytes, true)
                {
                    let mut rlp_buf = [0u8; 112];
                    let rlp = row.account.encode_rlp_stack(&mut rlp_buf);
                    let enc_len = 35 + rlp.len();
                    out.push(3u8);
                    out.extend_from_slice(&(enc_len as u16).to_le_bytes());
                    out.push(1u8);
                    out.extend_from_slice(&key_bytes);
                    out.extend_from_slice(&(rlp.len() as u16).to_le_bytes());
                    out.extend_from_slice(rlp);
                } else {
                    // Preserve staging bytes so `encode_data_v5_page` fails closed if still missing.
                    out.extend_from_slice(&raw[pos..pos + 65]);
                }
                pos += 65;
            }
            _ => unreachable!(),
        }
    }
    Ok(Some(out))
}

/// Encode a `StateMerkleAnchor` using an [`AnchorLocalPlan`] into `dst` (must have exact length
/// `plan.encoded_len`), using ONE SIMD `keccak256_batch` call for all `CompressFromSingleLeaf`
/// children and ZERO Keccak for `CompressFromStaging` children!
fn encode_v5_state_anchor_with_plan(
    raw: &[u8],
    plan: &AnchorLocalPlan,
    entries: &[(DbKey, &[u8])],
    dst: &mut [u8],
) {
    debug_assert!(!plan.has_unresolved_staging);
    debug_assert_eq!(dst.len(), plan.encoded_len);

    // Batch-hash all `CompressFromSingleLeaf` children in one SIMD `keccak256_batch` call.
    let mut slabs = [[0u8; 160]; 16];
    let mut heap_slabs: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut pending_meta: [(usize, usize, usize); 16] = [(0, 0, 0); 16];
    let mut pending_len = 0usize;
    let mut computed_hashes = [H256::ZERO; 16];

    for (i, ch) in plan.children.iter().enumerate() {
        if let AnchorChildPlan::CompressFromSingleLeaf {
            key_off,
            rlp_off,
            rlp_len,
            ..
        } = *ch
        {
            let key_bytes: [u8; 32] = raw[key_off..key_off + 32].try_into().unwrap();
            let val_rlp = &raw[rlp_off..rlp_off + rlp_len];
            if rlp_len <= 112 {
                let (start, end) = encode_leaf_rlp_from_packed_key(
                    &key_bytes,
                    plan.child_depth,
                    val_rlp,
                    &mut slabs[pending_len],
                );
                pending_meta[pending_len] = (i, start, end);
                pending_len += 1;
            } else {
                let mut big = vec![0u8; rlp_len + 64];
                let (start, end) = encode_leaf_rlp_from_packed_key(
                    &key_bytes,
                    plan.child_depth,
                    val_rlp,
                    &mut big,
                );
                heap_slabs.push((i, big[start..end].to_vec()));
            }
        }
    }
    if pending_len > 0 {
        let mut refs: [&[u8]; 16] = [&[]; 16];
        let mut hashes = [H256::ZERO; 16];
        for idx in 0..pending_len {
            let (_, start, end) = pending_meta[idx];
            refs[idx] = &slabs[idx][start..end];
        }
        keccak256_batch(&refs[..pending_len], &mut hashes[..pending_len]);
        for idx in 0..pending_len {
            let (child_i, _, _) = pending_meta[idx];
            computed_hashes[child_i] = hashes[idx];
        }
    }
    for (child_i, rlp) in heap_slabs {
        computed_hashes[child_i] = crate::key::keccak256(&rlp);
    }

    dst[..plan.header_len].copy_from_slice(&raw[..plan.header_len]);
    let mut out_pos = plan.header_len;
    for (i, ch) in plan.children.iter().enumerate() {
        match *ch {
            AnchorChildPlan::Copy { src_start, src_end } => {
                let len = src_end - src_start;
                dst[out_pos..out_pos + len].copy_from_slice(&raw[src_start..src_end]);
                out_pos += len;
            }
            AnchorChildPlan::CompressFromSingleLeaf {
                target_slot_idx, ..
            } => {
                dst[out_pos] = SPLIT16_CTAG_LOCAL_SINGLETON;
                dst[out_pos + 1..out_pos + 3].copy_from_slice(&target_slot_idx.to_le_bytes());
                dst[out_pos + 3..out_pos + 35].copy_from_slice(computed_hashes[i].as_bytes());
                out_pos += 35;
            }
            AnchorChildPlan::CompressFromStaging {
                target_slot_idx,
                key_off,
                hash_off,
            } => {
                #[cfg(debug_assertions)]
                {
                    let key_bytes: [u8; 32] = raw[key_off..key_off + 32].try_into().unwrap();
                    let (row, _) = FlatAccountRow::decode_for_format(
                        entries[target_slot_idx as usize].1,
                        true,
                    )
                    .expect("debug check staging FlatAccountRow");
                    let mut rlp_buf = [0u8; 112];
                    let rlp = row.account.encode_rlp_stack(&mut rlp_buf);
                    let mut leaf_buf = [0u8; 160];
                    let (s, e) = encode_leaf_rlp_from_packed_key(
                        &key_bytes,
                        plan.child_depth,
                        rlp,
                        &mut leaf_buf,
                    );
                    let expected_h = crate::key::keccak256(&leaf_buf[s..e]);
                    debug_assert_eq!(
                        &raw[hash_off..hash_off + 32],
                        expected_h.as_bytes(),
                        "staging HashedSingleLeaf hash MUST match co-located FlatAccount RLP"
                    );
                }
                let _ = (key_off, entries);
                dst[out_pos] = SPLIT16_CTAG_LOCAL_SINGLETON;
                dst[out_pos + 1..out_pos + 3].copy_from_slice(&target_slot_idx.to_le_bytes());
                dst[out_pos + 3..out_pos + 35].copy_from_slice(&raw[hash_off..hash_off + 32]);
                out_pos += 35;
            }
            AnchorChildPlan::UnresolvedStaging => {
                unreachable!("unresolved staging ref rejected before encode")
            }
        }
    }
    debug_assert_eq!(out_pos, dst.len());
}

/// Write a `DataV5` value into `dst` (must have exact length `v5_encoded_value_meta(tag, val).1`).
#[inline]
fn encode_v5_value_into(tag: KeyTag, val: &[u8], flags: u8, dst: &mut [u8]) {
    if (flags & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) == 0 {
        dst.copy_from_slice(val);
        return;
    }
    let mut pos = 0usize;
    if (flags & DATA_V5_FLAG_GEN_VARINT) != 0 {
        let sgen = u64::from_le_bytes(val[0..8].try_into().unwrap());
        pos += encode_varint_u64(sgen, &mut dst[pos..]);
    }
    let payload = &val[8..];
    if (flags & DATA_V5_FLAG_VAL_TZ) != 0 {
        debug_assert_eq!(tag, KeyTag::FlatStorage);
        let mut tz = 0usize;
        while tz + 1 < payload.len() && payload[payload.len() - 1 - tz] == 0 {
            tz += 1;
        }
        dst[pos] = tz as u8;
        pos += 1;
        let body = &payload[..payload.len() - tz];
        dst[pos..pos + body.len()].copy_from_slice(body);
    } else {
        dst[pos..pos + payload.len()].copy_from_slice(payload);
    }
}

/// Zero-copy structural validator for compressed `DataV5` values — verifies the exact same
/// canonical invariants as [`decode_v5_value_into`] with zero scratch-buffer writes.
#[inline]
fn validate_v5_value(tag: KeyTag, meta: u8, raw: &[u8]) -> bool {
    let gen_default = (meta & DATA_V5_FLAG_GEN_DEFAULT_1) != 0;
    let gen_varint = (meta & DATA_V5_FLAG_GEN_VARINT) != 0;
    let has_tz = (meta & DATA_V5_FLAG_VAL_TZ) != 0;
    if gen_default == gen_varint {
        return false;
    }
    let rest = if gen_default {
        raw
    } else {
        let Some((g, consumed)) = decode_varint_u64(raw) else {
            return false;
        };
        if g == 1 {
            return false;
        }
        &raw[consumed..]
    };
    if has_tz {
        if tag != KeyTag::FlatStorage || rest.len() < 2 {
            return false;
        }
        let tz = rest[0] as usize;
        let body = &rest[1..];
        tz >= 2 && !body.is_empty() && body.len() + tz <= 32 && body[body.len() - 1] != 0
    } else {
        match tag {
            KeyTag::FlatAccount => (3..=75).contains(&rest.len()),
            KeyTag::FlatStorage => !rest.is_empty() && rest.len() <= 32,
            _ => false,
        }
    }
}

/// Zero-copy `DbKey::validate_data_key` check directly from `(tag, total_nibbles)`.
#[inline]
fn validate_data_key_len(tag: KeyTag, len: usize) -> Result<(), PageError> {
    if len > MAX_NIBBLES {
        return Err(PageError::Key(crate::key::KeyError::PathTooLong(len)));
    }
    let valid = match tag {
        KeyTag::StateNode => len <= 64,
        KeyTag::FlatAccount => len == 64,
        KeyTag::StorageNode => (64..=128).contains(&len),
        KeyTag::FlatStorage => len == 128,
        KeyTag::StateMerkleAnchor => len <= 63,
        KeyTag::StorageMerkleAnchor => (64..=127).contains(&len),
    };
    if !valid {
        return Err(PageError::Key(crate::key::KeyError::InvalidTagPathLen {
            tag,
            len,
        }));
    }
    Ok(())
}

/// Verify packed nibble-slice odd-length zero-padding without copying into a `NibblePath`.
#[inline]
fn check_packed_nibbles_zero_pad(packed: &[u8], nibbles: usize) -> Result<(), PageError> {
    if nibbles > MAX_NIBBLES {
        return Err(PageError::Key(crate::key::KeyError::PathTooLong(nibbles)));
    }
    if (nibbles & 1) == 1 && (packed[packed.len() - 1] & 0x0f) != 0 {
        return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
    }
    Ok(())
}

/// Reconstruct a compressed `DataV5` value into `buf[..len]` with ZERO heap allocations!
#[inline]
fn decode_v5_value_into(tag: KeyTag, meta: u8, raw: &[u8], buf: &mut [u8; 96]) -> Option<usize> {
    let gen_default = (meta & DATA_V5_FLAG_GEN_DEFAULT_1) != 0;
    let gen_varint = (meta & DATA_V5_FLAG_GEN_VARINT) != 0;
    let has_tz = (meta & DATA_V5_FLAG_VAL_TZ) != 0;
    if gen_default && gen_varint {
        return None;
    }
    if !gen_default && !gen_varint {
        return None;
    }
    let (sgen, rest) = if gen_default {
        (1u64, raw)
    } else {
        let (g, consumed) = decode_varint_u64(raw)?;
        if g == 1 {
            return None; // non-canonical: gen == 1 must use FLAG_GEN_DEFAULT_1
        }
        (g, &raw[consumed..])
    };
    buf[0..8].copy_from_slice(&sgen.to_le_bytes());
    if has_tz {
        if tag != KeyTag::FlatStorage || rest.len() < 2 {
            return None;
        }
        let tz = rest[0] as usize;
        let body = &rest[1..];
        if tz < 2 || body.is_empty() || body.len() + tz > 32 {
            return None;
        }
        // Canonical check: trailing zero trimming must stop at the last non-zero byte.
        if body[body.len() - 1] == 0 {
            return None;
        }
        buf[8..8 + body.len()].copy_from_slice(body);
        buf[8 + body.len()..8 + body.len() + tz].fill(0);
        Some(8 + body.len() + tz)
    } else {
        let max_payload = match tag {
            KeyTag::FlatAccount => {
                if rest.len() < 3 || rest.len() > 75 {
                    return None;
                }
                75
            }
            KeyTag::FlatStorage => {
                if rest.is_empty() || rest.len() > 32 {
                    return None;
                }
                32
            }
            _ => return None,
        };
        if rest.len() > max_payload {
            return None;
        }
        buf[8..8 + rest.len()].copy_from_slice(rest);
        Some(8 + rest.len())
    }
}

/// Compute `(val_meta_byte, tz_count, encoded_val_col_bytes)` for a canonical `FlatStorageRow`
/// big-endian U256 payload (`1..=32` bytes, `payload[0] != 0`) inside a Format v6 Columnar
/// Single-Owner Storage Leaf (`Mode 1: VarVal`).
#[inline]
pub(crate) fn columnar_var_val_meta_and_len(payload: &[u8]) -> (u8, usize, usize) {
    let plen = payload.len();
    let mut tz = 0usize;
    while tz + 1 < plen && payload[plen - 1 - tz] == 0 {
        tz += 1;
    }
    if tz >= 2 && payload[plen - 1 - tz] != 0 {
        let body_len = plen - tz;
        (COL_VAL_META_TZ_FLAG | (body_len as u8), tz, 1 + body_len)
    } else {
        (plen as u8, 0, plen)
    }
}

/// Exact columnar variable-width value column byte count for a canonical `FlatStorageRow` payload
/// (used by `bulk.rs::LeafBuffer` O(1) incremental sizing).
#[inline]
pub(crate) fn columnar_var_val_encoded_len(payload: &[u8]) -> usize {
    columnar_var_val_meta_and_len(payload).2
}

#[derive(Clone, Copy, Debug)]
struct ColumnarPlan {
    prefix_bytes: usize,
    key_stride: usize,
    storage_gen: u64,
    gen_hdr_bytes: usize,
    val_stride: u8,
    keys_start: usize,
    lo: usize,
    val_bytes: usize,
    total_bytes: usize,
}

/// Returns `true` iff `entries` qualifies for Format v6's Columnar Fixed-Stride Single-Owner
/// Storage Leaf encoding (guarantees strict monotonicity of `l_sz(split)` for `split >= 2` and
/// `r_sz(split)` for `split <= n - 2` in `tree.rs::find_best_data_split`).
#[inline]
pub(crate) fn is_columnar_storage_eligible(entries: &[(DbKey, Vec<u8>)]) -> bool {
    let get_entry = |i: usize| (entries[i].0, entries[i].1.as_slice());
    columnar_storage_plan(entries.len(), &get_entry).is_some()
}

/// Analyze whether a sorted leaf entry sequence qualifies for Format v6's **Columnar Fixed-Stride
/// Single-Owner Storage Leaf** sub-layout (`n >= 2`, all `KeyTag::FlatStorage`, identical 32-byte
/// `owner_hash`, uniform `storage_generation`, all canonical `FlatStorageRow` payloads), choosing
/// the strictly tighter of Mode 0 (`FixedVal`, `0 B/entry` meta) vs Mode 1 (`VarVal`, `1 B/entry`
/// meta + 32-entry `u16` checkpoints).
///
/// Rejects non-storage / mixed-owner / `n < 2` pages in O(1) (~3 instructions).
fn columnar_storage_plan<'a, F>(count: usize, get_entry: &F) -> Option<ColumnarPlan>
where
    F: Fn(usize) -> (DbKey, &'a [u8]),
{
    if count < 2 {
        return None;
    }
    let (first_k, first_v) = get_entry(0);
    if first_k.tag != KeyTag::FlatStorage
        || first_k.path.len() != 128
        || !(9..=40).contains(&first_v.len())
        || first_v[8] == 0
    {
        return None;
    }
    let (last_k, _) = get_entry(count - 1);
    if last_k.tag != KeyTag::FlatStorage || last_k.path.len() != 128 {
        return None;
    }
    let first_bytes = first_k.path.packed_bytes();
    let last_bytes = last_k.path.packed_bytes();
    if first_bytes[0..32] != last_bytes[0..32] {
        return None;
    }
    let mut prefix_bytes = 32usize;
    while prefix_bytes < 64 && first_bytes[prefix_bytes] == last_bytes[prefix_bytes] {
        prefix_bytes += 1;
    }
    if prefix_bytes == 64 {
        return None;
    }
    let key_stride = 64 - prefix_bytes;
    let storage_gen = u64::from_le_bytes(first_v[0..8].try_into().unwrap());
    let mut fixed_len: Option<u8> = Some((first_v.len() - 8) as u8);
    let mut raw_val_total = 0usize;
    let mut var_val_total = 0usize;

    for i in 0..count {
        let (k, v) = get_entry(i);
        if k.tag != KeyTag::FlatStorage
            || k.path.len() != 128
            || !(9..=40).contains(&v.len())
            || v[8] == 0
        {
            return None;
        }
        if i > 0 && k.path.packed_bytes()[0..32] != first_bytes[0..32] {
            return None;
        }
        let sgen = u64::from_le_bytes(v[0..8].try_into().unwrap());
        if sgen != storage_gen {
            return None;
        }
        let payload = &v[8..];
        let plen = payload.len();
        raw_val_total += plen;
        if fixed_len != Some(plen as u8) {
            fixed_len = None;
        }
        var_val_total += columnar_var_val_encoded_len(payload);
    }

    let gen_hdr_bytes = if storage_gen == 1 {
        0
    } else {
        varint_u64_len(storage_gen)
    };
    let keys_start = ORDINARY_HEADER_LEN + prefix_bytes + 2 + gen_hdr_bytes;
    let keys_end = keys_start + count * key_stride;
    let mode0_total = if fixed_len.is_some() {
        keys_end + raw_val_total
    } else {
        usize::MAX
    };
    let num_ckpts = (count - 1) >> COL_VAL_CKPT_SHIFT;
    let mode1_lo = keys_end + count + num_ckpts * 2;
    let mode1_total = mode1_lo + var_val_total;

    let (val_stride, lo, val_bytes, total_bytes) = if let Some(fl) = fixed_len
        && mode0_total <= mode1_total
    {
        (fl, keys_end, raw_val_total, mode0_total)
    } else {
        (0u8, mode1_lo, var_val_total, mode1_total)
    };

    Some(ColumnarPlan {
        prefix_bytes,
        key_stride,
        storage_gen,
        gen_hdr_bytes,
        val_stride,
        keys_start,
        lo,
        val_bytes,
        total_bytes,
    })
}

/// Zero-allocation encoder for a Format v6 Columnar Fixed-Stride Single-Owner Storage Leaf.
///
/// Layout (`PageKind::DataV5`, `layout_version == 1`, `owner_count == 0xFF`):
/// - `[0..64)`: `OrdinaryHeader` (`prefix_nibbles` even in `64..=126`, `entry_count >= 2`)
/// - `[64..prefix_end)`: byte-aligned `[owner_hash: 32B][common_slot_prefix: 0..=31B]`
/// - `[prefix_end]`: `0xFF` (`DATA_V5_OWNER_COUNT_COLUMNAR`)
/// - `[prefix_end + 1]`: `col_flags` (`bits 0..=5`: `val_stride` `0`=VarVal / `1..=32`=FixedVal; `bit 6`: `gen_varint`; `bit 7`: `0`)
/// - `[prefix_end + 2..keys_start)`: optional canonical LEB128 `storage_generation` (`!= 1`)
/// - `[keys_start..keys_end)`: `n * key_stride` contiguous sorted slot suffixes
/// - `[keys_end..lo)`: empty (`Mode 0`), or `[val_meta: n B][val_ckpts: ((n-1)/32) * 2 B]` (`Mode 1`)
/// - `[lo..hi)`: zero-padded free space
/// - `[hi..4096)`: contiguous value column (`Mode 0`: `n * val_stride` B; `Mode 1`: packed values)
fn encode_columnar_storage_page(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    plan: ColumnarPlan,
) -> Result<AlignedPage, PageError> {
    if plan.total_bytes > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: plan.total_bytes,
        });
    }
    let n = entries.len();
    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    let prefix_end = ORDINARY_HEADER_LEN + plan.prefix_bytes;
    b[ORDINARY_HEADER_LEN..prefix_end]
        .copy_from_slice(&entries[0].0.path.packed_bytes()[..plan.prefix_bytes]);
    b[prefix_end] = DATA_V5_OWNER_COUNT_COLUMNAR;
    let mut col_flags = plan.val_stride;
    if plan.storage_gen != 1 {
        col_flags |= COL_FLAG_GEN_VARINT;
    }
    b[prefix_end + 1] = col_flags;
    if plan.storage_gen != 1 {
        let written = encode_varint_u64(plan.storage_gen, &mut b[prefix_end + 2..]);
        debug_assert_eq!(written, plan.gen_hdr_bytes);
    }

    let mut k_pos = plan.keys_start;
    for (k, _) in entries {
        b[k_pos..k_pos + plan.key_stride]
            .copy_from_slice(&k.path.packed_bytes()[plan.prefix_bytes..64]);
        k_pos += plan.key_stride;
    }
    let keys_end = k_pos;

    let hi = PAGE_SIZE - plan.val_bytes;
    let mut v_pos = hi;
    if plan.val_stride > 0 {
        let vs = plan.val_stride as usize;
        for (_, v) in entries {
            b[v_pos..v_pos + vs].copy_from_slice(&v[8..]);
            v_pos += vs;
        }
    } else {
        let meta_start = keys_end;
        let ckpt_start = meta_start + n;
        for (i, (_, v)) in entries.iter().enumerate() {
            if i > 0 && (i & ((1usize << COL_VAL_CKPT_SHIFT) - 1)) == 0 {
                let ckpt_idx = (i >> COL_VAL_CKPT_SHIFT) - 1;
                let rel_off = (v_pos - hi) as u16;
                let co = ckpt_start + ckpt_idx * 2;
                b[co..co + 2].copy_from_slice(&rel_off.to_le_bytes());
            }
            let payload = &v[8..];
            let (meta_byte, tz, enc_len) = columnar_var_val_meta_and_len(payload);
            b[meta_start + i] = meta_byte;
            if tz > 0 {
                let body_len = payload.len() - tz;
                b[v_pos] = tz as u8;
                b[v_pos + 1..v_pos + 1 + body_len].copy_from_slice(&payload[..body_len]);
            } else {
                b[v_pos..v_pos + enc_len].copy_from_slice(payload);
            }
            v_pos += enc_len;
        }
    }
    debug_assert_eq!(v_pos, PAGE_SIZE);

    let header = OrdinaryHeader {
        kind: PageKind::DataV5,
        tree_level: 0,
        prefix_nibbles: (plan.prefix_bytes * 2) as u8,
        entry_count: n as u16,
        lo: plan.lo as u16,
        hi: hi as u16,
        own_ref,
        aux_ref: PageRef::NULL,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Encode a sorted Format v5 prefix-compressed `DataV5` leaf page (`level 0`).
///
/// Layout:
/// - `[0..64)`: standard `OrdinaryHeader` (`kind = PageKind::DataV5`)
/// - `[64..prefix_end)`: page-global common nibble prefix (`prefix_nibbles.div_ceil(2)` B)
/// - `[prefix_end]`: `owner_count: u8` (`0` when `prefix_nibbles > 60` or no repeated owners)
/// - `[prefix_end + 1 .. dir_start)`: `owner_count` sorted `AccountHash` suffixes (`(64 - p).div_ceil(2)` B each)
/// - `[dir_start .. lo)`: `entry_count` compact `4 B` directory slots `[cell_off: u16, aux: u8, meta: u8]`
/// - `[lo .. hi)`: zero-padded free space
/// - `[hi .. 4096)`: tightly packed downward cells (`cell_end(i) = if i == 0 { 4096 } else { slot[i-1].cell_off }`)
pub fn encode_data_v5_page(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    encode_data_v5_page_inner(own_ref, entries, false, false)
}

fn encode_data_v5_page_inner(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    columnar_v6: bool,
    allow_staging: bool,
) -> Result<AlignedPage, PageError> {
    let mut scratch = EncodeDataV5Scratch::default();
    encode_data_v5_page_inner_with_scratch(
        own_ref,
        entries,
        columnar_v6,
        allow_staging,
        &mut scratch,
    )
}

fn encode_data_v5_page_inner_with_scratch(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    columnar_v6: bool,
    allow_staging: bool,
    scratch: &mut EncodeDataV5Scratch,
) -> Result<AlignedPage, PageError> {
    if own_ref.id < 2 {
        return Err(PageError::InvalidPageRef(own_ref));
    }
    for i in 1..entries.len() {
        if entries[i - 1].0 >= entries[i].0 {
            return Err(PageError::KeysOutOfOrder(i));
        }
    }
    for (k, _) in entries {
        k.validate_data_key()?;
    }

    if columnar_v6 {
        let get_entry = |idx: usize| entries[idx];
        if let Some(plan) = columnar_storage_plan(entries.len(), &get_entry) {
            return encode_columnar_storage_page(own_ref, entries, plan);
        }
    }

    let n = entries.len();
    let prefix = common_prefix_of_sorted_keys(n, |i| entries[i].0);
    let prefix_len = prefix.len();
    let prefix_bytes = prefix.packed_bytes();
    let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes.len();

    // Build sorted Owner Dictionary for contiguous multi-entry account runs when `prefix_len <= 60`.
    let can_use_dict = prefix_len <= 60;
    let owner_suffix_bytes = if can_use_dict {
        (64 - prefix_len).div_ceil(2)
    } else {
        0
    };
    scratch.owner_entry_indices.clear();
    scratch.entry_owner_idx.clear();
    scratch.entry_owner_idx.resize(n, None);
    scratch.val_plans.clear();
    scratch
        .val_plans
        .reserve(n.saturating_sub(scratch.val_plans.capacity()));
    scratch.anchor_plans.clear();
    if can_use_dict {
        let mut last_dict_acct: Option<[u8; 32]> = None;
        let mut i = 0usize;
        while i < n {
            let k = entries[i].0;
            if matches!(k.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                let acct_bytes: [u8; 32] = k.path.packed_bytes()[0..32].try_into().unwrap();
                let mut j = i + 1;
                while j < n {
                    let kj = entries[j].0;
                    if matches!(kj.tag, KeyTag::FlatAccount | KeyTag::FlatStorage)
                        && kj.path.packed_bytes()[0..32] == acct_bytes
                    {
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j - i >= 2
                    && scratch.owner_entry_indices.len() < 255
                    && last_dict_acct != Some(acct_bytes)
                {
                    let oidx = scratch.owner_entry_indices.len() as u8;
                    scratch.owner_entry_indices.push(i);
                    last_dict_acct = Some(acct_bytes);
                    for slot in &mut scratch.entry_owner_idx[i..j] {
                        *slot = Some(oidx);
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    let owner_dict_start = prefix_end + 1;
    let dir_start = owner_dict_start + scratch.owner_entry_indices.len() * owner_suffix_bytes;
    let lo = dir_start + n * DATA_V5_SLOT_BYTES;

    let mut total_cells = 0usize;
    // Compact per-entry plan (`16 B`/entry vs `560 B`/entry inline `Option<AnchorLocalPlan>`):
    // `plan_idx == u16::MAX` means no local-ref plan; `anchor_plans` stays empty (0 B alloc!) on
    // pure flat pages and holds only 1–2 entries on co-located state pages.
    let get_entry = |idx: usize| entries[idx];
    for (idx, (k, v)) in entries.iter().enumerate() {
        let key_cell_bytes = if scratch.entry_owner_idx[idx].is_some() {
            if k.tag == KeyTag::FlatAccount { 0 } else { 32 }
        } else {
            (k.path.len() - prefix_len).div_ceil(2)
        };
        if k.tag == KeyTag::StateMerkleAnchor {
            let valid_w5 = CompactPath::from_nibble_path(&k.path)
                .is_ok_and(|ap| validate_split16_v5_wire_input(&ap, v, allow_staging));
            if !valid_w5 {
                return Err(PageError::InvalidCellLayout {
                    index: idx,
                    offset: 0,
                    len: v.len().min(u16::MAX as usize) as u16,
                });
            }
            if let Some(plan) = v5_plan_state_anchor_local_refs(idx, *k, v, n, &get_entry) {
                if plan.has_unresolved_staging {
                    return Err(PageError::InvalidCellLayout {
                        index: idx,
                        offset: 0,
                        len: v.len().min(u16::MAX as usize) as u16,
                    });
                }
                if plan.any_local {
                    let vlen = plan.encoded_len;
                    let plan_idx = scratch.anchor_plans.len() as u16;
                    scratch.anchor_plans.push(plan);
                    scratch
                        .val_plans
                        .push((DATA_V5_FLAG_ANCHOR_LOCAL_REFS, vlen, plan_idx));
                    total_cells += key_cell_bytes + vlen;
                    continue;
                }
            }
            if anchor_has_staging_refs(v) {
                return Err(PageError::InvalidCellLayout {
                    index: idx,
                    offset: 0,
                    len: v.len().min(u16::MAX as usize) as u16,
                });
            }
            scratch.val_plans.push((0u8, v.len(), u16::MAX));
            total_cells += key_cell_bytes + v.len();
        } else {
            let (vflags, vlen) = v5_encoded_value_meta(k.tag, v);
            scratch.val_plans.push((vflags, vlen, u16::MAX));
            total_cells += key_cell_bytes + vlen;
        }
    }
    if lo + total_cells > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells,
        });
    }

    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    b[ORDINARY_HEADER_LEN..prefix_end].copy_from_slice(prefix_bytes);
    b[prefix_end] = scratch.owner_entry_indices.len() as u8;
    for (oidx, &entry_idx) in scratch.owner_entry_indices.iter().enumerate() {
        let dst_off = owner_dict_start + oidx * owner_suffix_bytes;
        entries[entry_idx].0.path.write_packed_slice(
            prefix_len,
            64,
            &mut b[dst_off..dst_off + owner_suffix_bytes],
        );
    }

    let mut cursor = PAGE_SIZE;
    for (i, ((k, v), &(vflags, vlen, plan_idx))) in
        entries.iter().zip(scratch.val_plans.iter()).enumerate()
    {
        let (aux_byte, owner_flag, key_cell_bytes) = if let Some(oidx) = scratch.entry_owner_idx[i]
        {
            let kbytes = if k.tag == KeyTag::FlatAccount { 0 } else { 32 };
            (oidx, DATA_V5_FLAG_OWNER_DICT, kbytes)
        } else {
            let sn = k.path.len() - prefix_len;
            let aux = if matches!(k.tag, KeyTag::FlatAccount | KeyTag::FlatStorage) {
                0u8
            } else {
                sn as u8
            };
            (aux, 0u8, sn.div_ceil(2))
        };

        let cell_len = key_cell_bytes + vlen;
        cursor -= cell_len;

        if owner_flag != 0 {
            if k.tag == KeyTag::FlatStorage {
                b[cursor..cursor + 32].copy_from_slice(&k.path.packed_bytes()[32..64]);
            }
        } else if key_cell_bytes > 0 {
            k.path.write_packed_slice(
                prefix_len,
                k.path.len(),
                &mut b[cursor..cursor + key_cell_bytes],
            );
        }
        if plan_idx != u16::MAX {
            encode_v5_state_anchor_with_plan(
                v,
                &scratch.anchor_plans[plan_idx as usize],
                entries,
                &mut b[cursor + key_cell_bytes..cursor + cell_len],
            );
        } else {
            encode_v5_value_into(
                k.tag,
                v,
                vflags,
                &mut b[cursor + key_cell_bytes..cursor + cell_len],
            );
        }

        let slot_off = dir_start + i * DATA_V5_SLOT_BYTES;
        b[slot_off..slot_off + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
        b[slot_off + 2] = aux_byte;
        b[slot_off + 3] = (k.tag as u8) | owner_flag | vflags;
    }

    let header = OrdinaryHeader {
        kind: PageKind::DataV5,
        tree_level: 0,
        prefix_nibbles: prefix_len as u8,
        entry_count: n as u16,
        lo: lo as u16,
        hi: cursor as u16,
        own_ref,
        aux_ref: PageRef::NULL,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Encode a sorted `DataPage` (level 0) into a 4 KiB `AlignedPage`.
pub fn encode_data_page(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    encode_kv_page(PageKind::Data, 0, own_ref, PageRef::NULL, entries)
}

/// Encode a sorted `BranchPage` (`level >= 1`) into a 4 KiB `AlignedPage`.
pub fn encode_branch_page(
    level: u8,
    own_ref: PageRef,
    leftmost: PageRef,
    entries: &[(DbKey, PageRef)],
) -> Result<AlignedPage, PageError> {
    if level == 0 {
        return Err(PageError::InvalidTreeLevel(0));
    }
    if leftmost.id < 2 {
        return Err(PageError::InvalidPageRef(leftmost));
    }
    let mut encoded_refs = Vec::with_capacity(entries.len());
    for (_, child) in entries {
        if child.id < 2 {
            return Err(PageError::InvalidPageRef(*child));
        }
        let mut buf = [0u8; 16];
        child.encode(&mut buf);
        encoded_refs.push(buf);
    }
    let slice_entries: Vec<(DbKey, &[u8])> = entries
        .iter()
        .zip(encoded_refs.iter())
        .map(|((k, _), r)| (*k, r.as_slice()))
        .collect();
    encode_kv_page(PageKind::Branch, level, own_ref, leftmost, &slice_entries)
}

fn encode_kv_page(
    kind: PageKind,
    tree_level: u8,
    own_ref: PageRef,
    aux_ref: PageRef,
    entries: &[(DbKey, &[u8])],
) -> Result<AlignedPage, PageError> {
    if own_ref.id < 2 {
        return Err(PageError::InvalidPageRef(own_ref));
    }
    for i in 1..entries.len() {
        if entries[i - 1].0 >= entries[i].0 {
            return Err(PageError::KeysOutOfOrder(i));
        }
    }
    if kind == PageKind::Data {
        for (k, _) in entries {
            k.validate_data_key()?;
        }
    }

    let prefix = common_prefix_of_sorted_keys(entries.len(), |i| entries[i].0);
    let prefix_bytes = prefix.packed_bytes();
    let dir_start = ORDINARY_HEADER_LEN + prefix_bytes.len();
    let lo = dir_start + entries.len() * DIR_SLOT_BYTES;

    let mut total_cells = 0usize;
    for (k, v) in entries {
        let suffix_nibbles = k.path.len() - prefix.len();
        total_cells += suffix_nibbles.div_ceil(2) + v.len();
    }
    if lo + total_cells > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells,
        });
    }

    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    b[ORDINARY_HEADER_LEN..dir_start].copy_from_slice(prefix_bytes);

    let mut cursor = PAGE_SIZE;
    for (i, (k, v)) in entries.iter().enumerate() {
        let suffix = k.path.slice(prefix.len(), k.path.len());
        let suffix_packed = suffix.packed_bytes();
        let cell_len = suffix_packed.len() + v.len();
        cursor -= cell_len;

        b[cursor..cursor + suffix_packed.len()].copy_from_slice(suffix_packed);
        b[cursor + suffix_packed.len()..cursor + cell_len].copy_from_slice(v);

        let slot_off = dir_start + i * DIR_SLOT_BYTES;
        b[slot_off..slot_off + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
        b[slot_off + 2..slot_off + 4].copy_from_slice(&(cell_len as u16).to_le_bytes());
        b[slot_off + 4] = suffix.len() as u8;
        b[slot_off + 5] = k.tag as u8;
    }

    let header = OrdinaryHeader {
        kind,
        tree_level,
        prefix_nibbles: prefix.len() as u8,
        entry_count: entries.len() as u16,
        lo: lo as u16,
        hi: cursor as u16,
        own_ref,
        aux_ref,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Compact collector for `DATA_V5_FLAG_ANCHOR_LOCAL_REFS` cell indices discovered during
/// `DataV5` validation (zero heap allocation for the common `<= 8` case).
struct LocalAnchorIndices {
    stack: [u16; 8],
    len: usize,
    overflow: Vec<u16>,
}

impl LocalAnchorIndices {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [0; 8],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, idx: u16) {
        if self.len < self.stack.len() {
            self.stack[self.len] = idx;
            self.len += 1;
        } else {
            self.overflow.push(idx);
        }
    }
}

/// Cold tail comparison for the rare case where a `Dict(FlatStorage)` key and a `Raw` key on the
/// same `DataV5` owner-dictionary page share the exact same owner prefix (`os_nibbles`) AND the
/// `Raw` key extends past nibble 64 (`raw_nibbles > os_nibbles`).
#[cold]
#[inline(never)]
fn cmp_slot_vs_raw_tail(
    slot: &[u8],
    raw: &[u8],
    os_nibbles: usize,
    raw_nibbles: usize,
    raw_tag: u8,
) -> Ordering {
    let rem_nib = raw_nibbles - os_nibbles;
    let common2 = rem_nib.min(64);
    if (os_nibbles & 1) == 0 {
        let byte_off = os_nibbles >> 1;
        let ord = cmp_packed_nibbles_common(slot, &raw[byte_off..], common2);
        if ord != Ordering::Equal {
            return ord;
        }
    } else {
        for k in 0..common2 {
            let sb = slot[k >> 1];
            let sn = if (k & 1) == 0 { sb >> 4 } else { sb & 0x0f };
            let ridx = os_nibbles + k;
            let rb = raw[ridx >> 1];
            let rn = if (ridx & 1) == 0 { rb >> 4 } else { rb & 0x0f };
            if sn != rn {
                return sn.cmp(&rn);
            }
        }
    }
    64usize
        .cmp(&rem_nib)
        .then_with(|| (KeyTag::FlatStorage as u8).cmp(&raw_tag))
}

#[cold]
#[inline(never)]
fn check_equal_len_tie_same_tag(
    b: &[u8; PAGE_SIZE],
    ps: usize,
    start: usize,
    sb: usize,
    cur_w0: u64,
    prev_w0: u64,
    index: usize,
) -> Result<(), PageError> {
    if cur_w0 < prev_w0 || b[ps + 8..ps + sb] >= b[start + 8..start + sb] {
        return Err(PageError::KeysOutOfOrder(index));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn validate_flat_storage_tz_val(
    val_bytes: &[u8],
    index: usize,
    cell_offset: u16,
    cell_len: usize,
) -> Result<(), PageError> {
    let val_len = val_bytes.len();
    if val_len < 2 {
        return Err(PageError::InvalidCellLayout {
            index,
            offset: cell_offset,
            len: cell_len as u16,
        });
    }
    let tz = val_bytes[0] as usize;
    let body_len = val_len - 1;
    if tz < 2 || body_len + tz > 32 || val_bytes[val_len - 1] == 0 {
        return Err(PageError::InvalidCellLayout {
            index,
            offset: cell_offset,
            len: cell_len as u16,
        });
    }
    Ok(())
}

/// Zero-copy, zero-`prefix.concat` lexicographical comparison between a `DataV5` owner-dictionary
/// key (`Dict`) and a `Raw` key sharing the same page `prefix` (`prefix_len <= 60`).
///
/// Semantically identical to reconstructing both full `DbKey`s with `prefix.concat(...)` and
/// calling `DbKey::cmp`, because both keys share the identical `prefix`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn cmp_dict_vs_raw(
    b: &[u8; PAGE_SIZE],
    owner_dict_start: usize,
    os_nibbles: usize,
    os_bytes: usize,
    dict_owner_idx: u8,
    dict_is_storage: bool,
    dict_slot_start: usize,
    raw_start: usize,
    raw_nibbles: usize,
    raw_bytes: usize,
    raw_tag: u8,
) -> Ordering {
    let ow_off = owner_dict_start + (dict_owner_idx as usize) * os_bytes;
    let common1 = os_nibbles.min(raw_nibbles);
    if common1 >= 16 {
        let ow_w0 = load_be_u64(&b[ow_off..ow_off + 8]);
        let raw_w0 = load_be_u64(&b[raw_start..raw_start + 8]);
        if ow_w0 != raw_w0 {
            return ow_w0.cmp(&raw_w0);
        }
    }
    let ow_slice = &b[ow_off..ow_off + os_bytes];
    let raw_slice = &b[raw_start..raw_start + raw_bytes];
    let ord1 = cmp_packed_nibbles_common(ow_slice, raw_slice, common1);
    if ord1 != Ordering::Equal {
        return ord1;
    }
    if !dict_is_storage {
        os_nibbles
            .cmp(&raw_nibbles)
            .then_with(|| (KeyTag::FlatAccount as u8).cmp(&raw_tag))
    } else if raw_nibbles <= os_nibbles {
        // `Dict(FlatStorage)` has suffix length `os_nibbles + 64 > os_nibbles >= raw_nibbles`.
        Ordering::Greater
    } else {
        cmp_slot_vs_raw_tail(
            &b[dict_slot_start..dict_slot_start + 32],
            raw_slice,
            os_nibbles,
            raw_nibbles,
            raw_tag,
        )
    }
}

enum PureLoopOutcome {
    Finished(usize),
    ResumeAt {
        index: usize,
        expected_end: usize,
        ps: usize,
        pn: usize,
        pb: usize,
        pt: u8,
        prev_w0: u64,
    },
}

/// Ultra-tight, zero-spill validator for homogeneous `DataV5` `owner_count == 0` `FlatStorage`
/// (`gen == 1`, optional `VAL_TZ`) leaves (~53.5% of Mainnet). Returns `ResumeAt` on any
/// non-matching cell so mixed pages fall through seamlessly to `validate_data_v5_oc0_general`.
#[inline(never)]
fn validate_pure_flat_storage_gen1<const ODD: bool>(
    b: &[u8; PAGE_SIZE],
    hi: usize,
    dir: &[u8],
    sn: usize,
    sb: usize,
) -> Result<PureLoopOutcome, PageError> {
    const META_FLAT_STOR_GEN1: u8 = (KeyTag::FlatStorage as u8) | DATA_V5_FLAG_GEN_DEFAULT_1;

    let mut expected_end = PAGE_SIZE;
    let mut ps = 0usize;
    let mut prev_w0 = 0u64;

    for (i, slot) in dir.as_chunks::<DATA_V5_SLOT_BYTES>().0.iter().enumerate() {
        let aux = slot[2];
        let meta = slot[3];
        if aux != 0 || (meta & !DATA_V5_FLAG_VAL_TZ) != META_FLAT_STOR_GEN1 {
            return Ok(PureLoopOutcome::ResumeAt {
                index: i,
                expected_end,
                ps,
                pn: sn,
                pb: sb,
                pt: KeyTag::FlatStorage as u8,
                prev_w0,
            });
        }
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let start = cell_offset as usize;
        if start > expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: 0,
            });
        }
        let cell = &b[start..expected_end];
        let len = cell.len();
        expected_end = start;
        let Some((key_bytes, val_bytes)) = cell.split_at_checked(sb) else {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        };
        if ODD && (key_bytes[sb - 1] & 0x0f) != 0 {
            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
        }
        let cur_w0 = load_be_u64(key_bytes);
        if i > 0 && cur_w0 <= prev_w0 {
            check_equal_len_tie_same_tag(b, ps, start, sb, cur_w0, prev_w0, i)?;
        }
        if (meta & DATA_V5_FLAG_VAL_TZ) == 0 {
            if val_bytes.len().wrapping_sub(1) >= 32 {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
        } else {
            validate_flat_storage_tz_val(val_bytes, i, cell_offset, len)?;
        }
        ps = start;
        prev_w0 = cur_w0;
    }
    Ok(PureLoopOutcome::Finished(expected_end))
}

/// Ultra-tight, zero-spill validator for homogeneous `DataV5` `owner_count == 0` `FlatAccount`
/// (`gen == 1`) leaves.
#[inline(never)]
fn validate_pure_flat_account_gen1(
    b: &[u8; PAGE_SIZE],
    hi: usize,
    dir: &[u8],
    sn: usize,
    sb: usize,
    odd: bool,
) -> Result<PureLoopOutcome, PageError> {
    const META_FLAT_ACCT_GEN1: u8 = (KeyTag::FlatAccount as u8) | DATA_V5_FLAG_GEN_DEFAULT_1;
    const EXPECT_ACCT_GEN1: u16 = (META_FLAT_ACCT_GEN1 as u16) << 8;

    let mut expected_end = PAGE_SIZE;
    let mut ps = 0usize;
    let mut prev_w0 = 0u64;

    for (i, slot) in dir.as_chunks::<DATA_V5_SLOT_BYTES>().0.iter().enumerate() {
        let aux_meta = u16::from_le_bytes([slot[2], slot[3]]);
        if aux_meta != EXPECT_ACCT_GEN1 {
            return Ok(PureLoopOutcome::ResumeAt {
                index: i,
                expected_end,
                ps,
                pn: sn,
                pb: sb,
                pt: KeyTag::FlatAccount as u8,
                prev_w0,
            });
        }
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let start = cell_offset as usize;
        if start > expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: 0,
            });
        }
        let cell = &b[start..expected_end];
        let len = cell.len();
        expected_end = start;
        let Some((key_bytes, val_bytes)) = cell.split_at_checked(sb) else {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        };
        if odd && (key_bytes[sb - 1] & 0x0f) != 0 {
            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
        }
        let cur_w0 = load_be_u64(key_bytes);
        if i > 0 && cur_w0 <= prev_w0 {
            check_equal_len_tie_same_tag(b, ps, start, sb, cur_w0, prev_w0, i)?;
        }
        let val_len = val_bytes.len();
        if val_len.wrapping_sub(3) > 72 {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        ps = start;
        prev_w0 = cur_w0;
    }
    Ok(PureLoopOutcome::Finished(expected_end))
}

/// Ultra-tight, zero-spill validator for homogeneous `DataV5` `owner_count == 0`
/// `StorageMerkleAnchor` (`meta == 0x05`) leaves (~11.8% of Mainnet).
#[inline(never)]
fn validate_pure_storage_anchor(
    b: &[u8; PAGE_SIZE],
    hi: usize,
    dir: &[u8],
    prefix_len: usize,
) -> Result<PureLoopOutcome, PageError> {
    const META_STOR_ANCHOR: u8 = KeyTag::StorageMerkleAnchor as u8;

    let mut expected_end = PAGE_SIZE;
    let mut ps = 0usize;
    let mut pn = 0usize;
    let mut pb = 0usize;
    let mut prev_w0 = 0u64;

    for (i, slot) in dir.as_chunks::<DATA_V5_SLOT_BYTES>().0.iter().enumerate() {
        if slot[3] != META_STOR_ANCHOR {
            return Ok(PureLoopOutcome::ResumeAt {
                index: i,
                expected_end,
                ps,
                pn,
                pb,
                pt: META_STOR_ANCHOR,
                prev_w0,
            });
        }
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let suffix_nibbles = slot[2] as usize;
        let start = cell_offset as usize;
        if start > expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: 0,
            });
        }
        let len = expected_end - start;
        expected_end = start;
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        if suffix_bytes > len {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        if (suffix_nibbles & 1) == 1 && (b[start + suffix_bytes - 1] & 0x0f) != 0 {
            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
        }
        let total = prefix_len + suffix_nibbles;
        if !(64..=127).contains(&total) {
            validate_data_key_len(KeyTag::StorageMerkleAnchor, total)?;
        }
        let cur_w0 = if suffix_bytes >= 8 {
            load_be_u64(&b[start..start + 8])
        } else {
            0
        };
        if i > 0 {
            if pn == suffix_nibbles {
                if suffix_bytes >= 8 {
                    if cur_w0 <= prev_w0 {
                        check_equal_len_tie_same_tag(
                            b,
                            ps,
                            start,
                            suffix_bytes,
                            cur_w0,
                            prev_w0,
                            i,
                        )?;
                    }
                } else if fast_cmp_equal_len_bytes(&b[ps..ps + pb], &b[start..start + suffix_bytes])
                    != Ordering::Less
                {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if cmp_packed_nibbles(
                &b[ps..ps + pb],
                pn,
                &b[start..start + suffix_bytes],
                suffix_nibbles,
            ) != Ordering::Less
            {
                return Err(PageError::KeysOutOfOrder(i));
            }
        }
        ps = start;
        pn = suffix_nibbles;
        pb = suffix_bytes;
        prev_w0 = cur_w0;
    }
    Ok(PureLoopOutcome::Finished(expected_end))
}

/// General fallback validator for mixed or rare-tag `DataV5` `owner_count == 0` pages.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn validate_data_v5_oc0_general(
    b: &[u8; PAGE_SIZE],
    hi: usize,
    prefix: &NibblePath,
    prefix_len: usize,
    dir: &[u8],
    start_idx: usize,
    mut expected_end: usize,
    mut has_prev: bool,
    mut ps: usize,
    mut pn: usize,
    mut pb: usize,
    mut pt: u8,
    mut prev_w0: u64,
    local_anchors: &mut LocalAnchorIndices,
) -> Result<usize, PageError> {
    for (rel_i, slot) in dir[start_idx * DATA_V5_SLOT_BYTES..]
        .as_chunks::<DATA_V5_SLOT_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let i = start_idx + rel_i;
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let aux_byte = slot[2];
        let meta = slot[3];
        let start = cell_offset as usize;
        if start > expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: 0,
            });
        }
        let len = expected_end - start;
        expected_end = start;

        if (meta & DATA_V5_RESERVED_MASK) != 0 {
            return Err(PageError::NonZeroPadding);
        }
        let tag = KeyTag::try_from(meta & 0x07)?;
        if (meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        let suffix_nibbles = match tag {
            KeyTag::FlatAccount => {
                if aux_byte != 0 || prefix_len > 64 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
                64 - prefix_len
            }
            KeyTag::FlatStorage => {
                if aux_byte != 0 || prefix_len > 128 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
                128 - prefix_len
            }
            _ => aux_byte as usize,
        };
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        if suffix_bytes > len {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        check_packed_nibbles_zero_pad(&b[start..start + suffix_bytes], suffix_nibbles)?;
        validate_data_key_len(tag, prefix_len + suffix_nibbles)?;
        let tag_u8 = tag as u8;
        let cur_w0 = if suffix_bytes >= 8 {
            load_be_u64(&b[start..start + 8])
        } else {
            0
        };
        if has_prev {
            if pn == suffix_nibbles {
                if suffix_bytes >= 8 {
                    if cur_w0 <= prev_w0 {
                        if cur_w0 < prev_w0 {
                            return Err(PageError::KeysOutOfOrder(i));
                        }
                        let ord = fast_cmp_equal_len_bytes(
                            &b[ps + 8..ps + pb],
                            &b[start + 8..start + suffix_bytes],
                        )
                        .then_with(|| pt.cmp(&tag_u8));
                        if ord != Ordering::Less {
                            return Err(PageError::KeysOutOfOrder(i));
                        }
                    }
                } else {
                    let ord = fast_cmp_equal_len_bytes(
                        &b[ps..ps + pb],
                        &b[start..start + suffix_bytes],
                    )
                    .then_with(|| pt.cmp(&tag_u8));
                    if ord != Ordering::Less {
                        return Err(PageError::KeysOutOfOrder(i));
                    }
                }
            } else {
                let ord = cmp_packed_nibbles(
                    &b[ps..ps + pb],
                    pn,
                    &b[start..start + suffix_bytes],
                    suffix_nibbles,
                )
                .then_with(|| pt.cmp(&tag_u8));
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
        }
        has_prev = true;
        ps = start;
        pn = suffix_nibbles;
        pb = suffix_bytes;
        pt = tag_u8;
        prev_w0 = cur_w0;

        let raw_val = &b[start + suffix_bytes..start + len];
        let has_gen_flag = (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
        if has_gen_flag {
            if !validate_v5_value(tag, meta, raw_val) {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
        } else if (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
            if tag != KeyTag::StateMerkleAnchor {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            local_anchors.push(i as u16);
        } else if tag == KeyTag::StateMerkleAnchor
            && !validate_unflagged_v5_state_anchor(
                prefix,
                &b[start..start + suffix_bytes],
                suffix_nibbles,
                raw_val,
            )
        {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
    }
    Ok(expected_end)
}

/// Fast dispatcher for `DataV5` `owner_count == 0` pages (~68% of Mainnet).
#[inline]
fn validate_data_v5_oc0(
    b: &[u8; PAGE_SIZE],
    header: &OrdinaryHeader,
    prefix: &NibblePath,
    prefix_len: usize,
    dir_start: usize,
    n: usize,
    local_anchors: &mut LocalAnchorIndices,
) -> Result<usize, PageError> {
    if n == 0 {
        return Ok(PAGE_SIZE);
    }
    const META_FLAT_ACCT_GEN1: u8 = (KeyTag::FlatAccount as u8) | DATA_V5_FLAG_GEN_DEFAULT_1;
    const META_FLAT_STOR_GEN1: u8 = (KeyTag::FlatStorage as u8) | DATA_V5_FLAG_GEN_DEFAULT_1;
    const META_STOR_ANCHOR: u8 = KeyTag::StorageMerkleAnchor as u8;

    let hi = header.hi as usize;
    let dir = &b[dir_start..dir_start + n * DATA_V5_SLOT_BYTES];
    let aux0 = dir[2];
    let meta0 = dir[3];

    let outcome = if (meta0 & !DATA_V5_FLAG_VAL_TZ) == META_FLAT_STOR_GEN1
        && aux0 == 0
        && prefix_len <= 112
    {
        let sn = 128 - prefix_len;
        let sb = sn.div_ceil(2);
        if (sn & 1) == 0 {
            validate_pure_flat_storage_gen1::<false>(b, hi, dir, sn, sb)?
        } else {
            validate_pure_flat_storage_gen1::<true>(b, hi, dir, sn, sb)?
        }
    } else if meta0 == META_STOR_ANCHOR {
        validate_pure_storage_anchor(b, hi, dir, prefix_len)?
    } else if meta0 == META_FLAT_ACCT_GEN1 && aux0 == 0 && prefix_len <= 48 {
        let sn = 64 - prefix_len;
        validate_pure_flat_account_gen1(b, hi, dir, sn, sn.div_ceil(2), (sn & 1) == 1)?
    } else {
        return validate_data_v5_oc0_general(
            b,
            hi,
            prefix,
            prefix_len,
            dir,
            0,
            PAGE_SIZE,
            false,
            0,
            0,
            0,
            0,
            0,
            local_anchors,
        );
    };

    match outcome {
        PureLoopOutcome::Finished(end) => Ok(end),
        PureLoopOutcome::ResumeAt {
            index,
            expected_end,
            ps,
            pn,
            pb,
            pt,
            prev_w0,
        } => validate_data_v5_oc0_general(
            b,
            hi,
            prefix,
            prefix_len,
            dir,
            index,
            expected_end,
            index > 0,
            ps,
            pn,
            pb,
            pt,
            prev_w0,
            local_anchors,
        ),
    }
}

struct OwnerDictPrevState {
    kind: u8,
    o_or_n: usize,
    start: usize,
    bytes: usize,
    tag: u8,
    w0: u64,
}

const OD_PREV_NONE: u8 = 0;
const OD_PREV_DICT_ACCT: u8 = 1;
const OD_PREV_DICT_STOR: u8 = 2;
const OD_PREV_RAW: u8 = 3;

/// Cold handler for rare (~3%) non-fast-path cells on `DataV5` owner-dictionary pages
/// (`StateMerkleAnchor`, `StorageMerkleAnchor`, varint generations, etc.). Outlined so the hot
/// `validate_data_v5_owner_dict` loop stays minimal and register-resident.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn validate_owner_dict_slow_cell(
    b: &[u8; PAGE_SIZE],
    prefix: &NibblePath,
    prefix_len: usize,
    owner_count: u8,
    owner_dict_start: usize,
    os_nibbles: usize,
    os_bytes: usize,
    i: usize,
    cell_offset: u16,
    aux_byte: u8,
    meta: u8,
    start: usize,
    len: usize,
    prev: &mut OwnerDictPrevState,
    local_anchors: &mut LocalAnchorIndices,
) -> Result<(), PageError> {
    if (meta & DATA_V5_RESERVED_MASK) != 0 {
        return Err(PageError::NonZeroPadding);
    }
    let tag = KeyTag::try_from(meta & 0x07)?;
    let uses_owner_dict = (meta & DATA_V5_FLAG_OWNER_DICT) != 0;
    let key_cell_bytes = if uses_owner_dict {
        if !matches!(tag, KeyTag::FlatAccount | KeyTag::FlatStorage) || aux_byte >= owner_count {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        let co = aux_byte as usize;
        if tag == KeyTag::FlatAccount {
            if prev.kind == OD_PREV_DICT_ACCT || prev.kind == OD_PREV_DICT_STOR {
                if prev.o_or_n >= co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_RAW {
                let ord = cmp_dict_vs_raw(
                    b,
                    owner_dict_start,
                    os_nibbles,
                    os_bytes,
                    aux_byte,
                    false,
                    start,
                    prev.start,
                    prev.o_or_n,
                    prev.bytes,
                    prev.tag,
                )
                .reverse();
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
            prev.kind = OD_PREV_DICT_ACCT;
            prev.o_or_n = co;
            prev.start = start;
            0usize
        } else {
            if len < 32 {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            let cur_w0 = load_be_u64(&b[start..start + 8]);
            if prev.kind == OD_PREV_DICT_STOR {
                if prev.o_or_n == co {
                    if cur_w0 <= prev.w0 {
                        check_equal_len_tie_same_tag(b, prev.start, start, 32, cur_w0, prev.w0, i)?;
                    }
                } else if prev.o_or_n > co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_DICT_ACCT {
                if prev.o_or_n > co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_RAW {
                let ord = cmp_dict_vs_raw(
                    b,
                    owner_dict_start,
                    os_nibbles,
                    os_bytes,
                    aux_byte,
                    true,
                    start,
                    prev.start,
                    prev.o_or_n,
                    prev.bytes,
                    prev.tag,
                )
                .reverse();
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
            prev.kind = OD_PREV_DICT_STOR;
            prev.o_or_n = co;
            prev.start = start;
            prev.w0 = cur_w0;
            32usize
        }
    } else {
        let suffix_nibbles = match tag {
            KeyTag::FlatAccount => {
                if aux_byte != 0 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
                os_nibbles
            }
            KeyTag::FlatStorage => {
                if aux_byte != 0 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
                128 - prefix_len
            }
            _ => aux_byte as usize,
        };
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        if suffix_bytes > len {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        check_packed_nibbles_zero_pad(&b[start..start + suffix_bytes], suffix_nibbles)?;
        validate_data_key_len(tag, prefix_len + suffix_nibbles)?;
        let tag_u8 = tag as u8;
        let cur_w0 = if suffix_bytes >= 8 {
            load_be_u64(&b[start..start + 8])
        } else {
            0
        };
        if prev.kind == OD_PREV_RAW {
            let ord = if prev.o_or_n == suffix_nibbles {
                if suffix_bytes >= 8 {
                    if cur_w0 > prev.w0 {
                        Ordering::Less
                    } else if cur_w0 < prev.w0 {
                        Ordering::Greater
                    } else {
                        b[prev.start + 8..prev.start + prev.bytes]
                            .cmp(&b[start + 8..start + suffix_bytes])
                            .then_with(|| prev.tag.cmp(&tag_u8))
                    }
                } else {
                    fast_cmp_equal_len_bytes(
                        &b[prev.start..prev.start + prev.bytes],
                        &b[start..start + suffix_bytes],
                    )
                    .then_with(|| prev.tag.cmp(&tag_u8))
                }
            } else {
                cmp_packed_nibbles(
                    &b[prev.start..prev.start + prev.bytes],
                    prev.o_or_n,
                    &b[start..start + suffix_bytes],
                    suffix_nibbles,
                )
                .then_with(|| prev.tag.cmp(&tag_u8))
            };
            if ord != Ordering::Less {
                return Err(PageError::KeysOutOfOrder(i));
            }
        } else if prev.kind != OD_PREV_NONE {
            let ord = cmp_dict_vs_raw(
                b,
                owner_dict_start,
                os_nibbles,
                os_bytes,
                prev.o_or_n as u8,
                prev.kind == OD_PREV_DICT_STOR,
                prev.start,
                start,
                suffix_nibbles,
                suffix_bytes,
                tag_u8,
            );
            if ord != Ordering::Less {
                return Err(PageError::KeysOutOfOrder(i));
            }
        }
        prev.kind = OD_PREV_RAW;
        prev.o_or_n = suffix_nibbles;
        prev.start = start;
        prev.bytes = suffix_bytes;
        prev.tag = tag_u8;
        prev.w0 = cur_w0;
        suffix_bytes
    };

    let raw_val = &b[start + key_cell_bytes..start + len];
    let has_gen_flag = (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
    if has_gen_flag {
        if !validate_v5_value(tag, meta, raw_val) {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
    } else if (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
        if tag != KeyTag::StateMerkleAnchor || uses_owner_dict {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        local_anchors.push(i as u16);
    } else if tag == KeyTag::StateMerkleAnchor
        && !validate_unflagged_v5_state_anchor(
            prefix,
            &b[start..start + key_cell_bytes],
            aux_byte as usize,
            raw_val,
        )
    {
        return Err(PageError::InvalidCellLayout {
            index: i,
            offset: cell_offset,
            len: len as u16,
        });
    }
    Ok(())
}

/// Fast register-only `DataV5` cell validator for `owner_count > 0` owner-dictionary pages (~31%
/// of Mainnet). Outlines rare cells into `validate_owner_dict_slow_cell` so the hot loop for
/// `0x11` (Raw FlatAccount), `0x1b`/`0x5b` (Dict FlatStorage), and `0x19` (Dict FlatAccount)
/// stays compact and spill-free.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn validate_data_v5_owner_dict(
    b: &[u8; PAGE_SIZE],
    header: &OrdinaryHeader,
    prefix: &NibblePath,
    prefix_len: usize,
    owner_count: u8,
    owner_dict_start: usize,
    os_bytes: usize,
    dir_start: usize,
    n: usize,
    local_anchors: &mut LocalAnchorIndices,
) -> Result<usize, PageError> {
    const META_RAW_ACCT_GEN1: u8 = (KeyTag::FlatAccount as u8) | DATA_V5_FLAG_GEN_DEFAULT_1;
    const META_DICT_ACCT_GEN1: u8 =
        (KeyTag::FlatAccount as u8) | DATA_V5_FLAG_OWNER_DICT | DATA_V5_FLAG_GEN_DEFAULT_1;
    const META_DICT_STOR_GEN1: u8 =
        (KeyTag::FlatStorage as u8) | DATA_V5_FLAG_OWNER_DICT | DATA_V5_FLAG_GEN_DEFAULT_1;

    let hi = header.hi as usize;
    // Caller guaranteed `owner_count > 0 && prefix_len <= 60`, so `os_nibbles` is in `4..=64`.
    let os_nibbles = 64 - prefix_len;
    let os_odd = (os_nibbles & 1) == 1;
    let os_ge8 = os_bytes >= 8;

    let mut expected_end = PAGE_SIZE;
    let mut prev = OwnerDictPrevState {
        kind: OD_PREV_NONE,
        o_or_n: 0,
        start: 0,
        bytes: 0,
        tag: 0,
        w0: 0,
    };

    let dir = &b[dir_start..dir_start + n * DATA_V5_SLOT_BYTES];
    for (i, slot) in dir.as_chunks::<DATA_V5_SLOT_BYTES>().0.iter().enumerate() {
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let aux_byte = slot[2];
        let meta = slot[3];
        let start = cell_offset as usize;
        if start > expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: 0,
            });
        }
        let len = expected_end - start;
        expected_end = start;

        // Fast path A (~69% of owner-dict cells): Raw `FlatAccount` with `gen == 1`.
        if meta == META_RAW_ACCT_GEN1 && aux_byte == 0 {
            if os_bytes > len {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            if os_odd && (b[start + os_bytes - 1] & 0x0f) != 0 {
                return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
            }
            let cur_w0 = if os_ge8 {
                load_be_u64(&b[start..start + 8])
            } else {
                0
            };
            if prev.kind == OD_PREV_RAW {
                if prev.o_or_n == os_nibbles {
                    if os_ge8 {
                        if cur_w0 <= prev.w0 {
                            if cur_w0 < prev.w0 {
                                return Err(PageError::KeysOutOfOrder(i));
                            }
                            let ord = b[prev.start + 8..prev.start + prev.bytes]
                                .cmp(&b[start + 8..start + os_bytes])
                                .then_with(|| prev.tag.cmp(&(KeyTag::FlatAccount as u8)));
                            if ord != Ordering::Less {
                                return Err(PageError::KeysOutOfOrder(i));
                            }
                        }
                    } else {
                        let ord = fast_cmp_equal_len_bytes(
                            &b[prev.start..prev.start + prev.bytes],
                            &b[start..start + os_bytes],
                        )
                        .then_with(|| prev.tag.cmp(&(KeyTag::FlatAccount as u8)));
                        if ord != Ordering::Less {
                            return Err(PageError::KeysOutOfOrder(i));
                        }
                    }
                } else {
                    let ord = cmp_packed_nibbles(
                        &b[prev.start..prev.start + prev.bytes],
                        prev.o_or_n,
                        &b[start..start + os_bytes],
                        os_nibbles,
                    )
                    .then_with(|| prev.tag.cmp(&(KeyTag::FlatAccount as u8)));
                    if ord != Ordering::Less {
                        return Err(PageError::KeysOutOfOrder(i));
                    }
                }
            } else if prev.kind != OD_PREV_NONE {
                let ord = cmp_dict_vs_raw(
                    b,
                    owner_dict_start,
                    os_nibbles,
                    os_bytes,
                    prev.o_or_n as u8,
                    prev.kind == OD_PREV_DICT_STOR,
                    prev.start,
                    start,
                    os_nibbles,
                    os_bytes,
                    KeyTag::FlatAccount as u8,
                );
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
            let val_len = len - os_bytes;
            if val_len.wrapping_sub(3) > 72 {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            prev.kind = OD_PREV_RAW;
            prev.o_or_n = os_nibbles;
            prev.start = start;
            prev.bytes = os_bytes;
            prev.tag = KeyTag::FlatAccount as u8;
            prev.w0 = cur_w0;
            continue;
        }

        // Fast path B (~23% of owner-dict cells): Dict `FlatStorage` with `gen == 1` (+ optional TZ).
        if (meta & !DATA_V5_FLAG_VAL_TZ) == META_DICT_STOR_GEN1 {
            if aux_byte >= owner_count || len < 32 {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            let cur_w0 = load_be_u64(&b[start..start + 8]);
            let co = aux_byte as usize;
            if prev.kind == OD_PREV_DICT_STOR {
                if prev.o_or_n == co {
                    if cur_w0 <= prev.w0 {
                        check_equal_len_tie_same_tag(b, prev.start, start, 32, cur_w0, prev.w0, i)?;
                    }
                } else if prev.o_or_n > co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_DICT_ACCT {
                if prev.o_or_n > co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_RAW {
                let ord = cmp_dict_vs_raw(
                    b,
                    owner_dict_start,
                    os_nibbles,
                    os_bytes,
                    aux_byte,
                    true,
                    start,
                    prev.start,
                    prev.o_or_n,
                    prev.bytes,
                    prev.tag,
                )
                .reverse();
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
            let val_len = len - 32;
            if (meta & DATA_V5_FLAG_VAL_TZ) == 0 {
                if val_len.wrapping_sub(1) >= 32 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
            } else {
                validate_flat_storage_tz_val(&b[start + 32..start + len], i, cell_offset, len)?;
            }
            prev.kind = OD_PREV_DICT_STOR;
            prev.o_or_n = co;
            prev.start = start;
            prev.w0 = cur_w0;
            continue;
        }

        // Fast path C (~5% of owner-dict cells): Dict `FlatAccount` with `gen == 1`.
        if meta == META_DICT_ACCT_GEN1 {
            if aux_byte >= owner_count {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            let co = aux_byte as usize;
            if prev.kind == OD_PREV_DICT_ACCT || prev.kind == OD_PREV_DICT_STOR {
                if prev.o_or_n >= co {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            } else if prev.kind == OD_PREV_RAW {
                let ord = cmp_dict_vs_raw(
                    b,
                    owner_dict_start,
                    os_nibbles,
                    os_bytes,
                    aux_byte,
                    false,
                    start,
                    prev.start,
                    prev.o_or_n,
                    prev.bytes,
                    prev.tag,
                )
                .reverse();
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
            if len.wrapping_sub(3) > 72 {
                return Err(PageError::InvalidCellLayout {
                    index: i,
                    offset: cell_offset,
                    len: len as u16,
                });
            }
            prev.kind = OD_PREV_DICT_ACCT;
            prev.o_or_n = co;
            prev.start = start;
            continue;
        }

        validate_owner_dict_slow_cell(
            b,
            prefix,
            prefix_len,
            owner_count,
            owner_dict_start,
            os_nibbles,
            os_bytes,
            i,
            cell_offset,
            aux_byte,
            meta,
            start,
            len,
            &mut prev,
            local_anchors,
        )?;
    }
    Ok(expected_end)
}

/// Fast dedicated validator for compact `BranchV3` pages (`BRANCH_V3_SLOT_BYTES = 4`,
/// `PAGE_REF_48_BYTES = 12`).
#[inline(never)]
fn validate_branch_v3(
    b: &[u8; PAGE_SIZE],
    header: &OrdinaryHeader,
    prefix_len: usize,
    dir_start: usize,
    n: usize,
    max_next_id: Option<PageId>,
) -> Result<usize, PageError> {
    let hi = header.hi as usize;
    let own_gen = header.own_ref.birth_generation;
    let max_id = max_next_id.unwrap_or(u64::MAX);
    let mut expected_end = PAGE_SIZE;
    let mut has_prev = false;
    let mut ps = 0usize;
    let mut pn = 0usize;
    let mut pb = 0usize;
    let mut pt = 0u8;
    let mut prev_w0 = 0u64;

    let dir = &b[dir_start..dir_start + n * BRANCH_V3_SLOT_BYTES];
    for (i, slot) in dir.as_chunks::<BRANCH_V3_SLOT_BYTES>().0.iter().enumerate() {
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let suffix_nibbles = slot[2] as usize;
        let tag = KeyTag::try_from(slot[3])?;
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        let len = suffix_bytes + PAGE_REF_48_BYTES;
        let start = cell_offset as usize;
        if start + len != expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: len as u16,
            });
        }
        expected_end = start;
        let total_nibbles = prefix_len + suffix_nibbles;
        if total_nibbles > MAX_NIBBLES {
            return Err(PageError::Key(crate::key::KeyError::PathTooLong(
                total_nibbles,
            )));
        }
        if (suffix_nibbles & 1) == 1 && (b[start + suffix_bytes - 1] & 0x0f) != 0 {
            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
        }
        let tag_u8 = tag as u8;
        let cur_w0 = if suffix_bytes >= 8 {
            load_be_u64(&b[start..start + 8])
        } else {
            0
        };
        if has_prev {
            if pn == suffix_nibbles {
                if suffix_bytes >= 8 {
                    if cur_w0 <= prev_w0 {
                        if cur_w0 < prev_w0 {
                            return Err(PageError::KeysOutOfOrder(i));
                        }
                        let ord = fast_cmp_equal_len_bytes(
                            &b[ps + 8..ps + pb],
                            &b[start + 8..start + suffix_bytes],
                        )
                        .then_with(|| pt.cmp(&tag_u8));
                        if ord != Ordering::Less {
                            return Err(PageError::KeysOutOfOrder(i));
                        }
                    }
                } else {
                    let ord = fast_cmp_equal_len_bytes(
                        &b[ps..ps + pb],
                        &b[start..start + suffix_bytes],
                    )
                    .then_with(|| pt.cmp(&tag_u8));
                    if ord != Ordering::Less {
                        return Err(PageError::KeysOutOfOrder(i));
                    }
                }
            } else {
                let ord = cmp_packed_nibbles(
                    &b[ps..ps + pb],
                    pn,
                    &b[start..start + suffix_bytes],
                    suffix_nibbles,
                )
                .then_with(|| pt.cmp(&tag_u8));
                if ord != Ordering::Less {
                    return Err(PageError::KeysOutOfOrder(i));
                }
            }
        }
        has_prev = true;
        ps = start;
        pn = suffix_nibbles;
        pb = suffix_bytes;
        pt = tag_u8;
        prev_w0 = cur_w0;

        let child = PageRef::decode_48(&b[start + suffix_bytes..start + len]);
        if child.id < 2 || child.birth_generation > own_gen {
            return Err(PageError::InvalidPageRef(child));
        }
        if child.id >= max_id {
            return Err(PageError::PageRefOutOfBounds {
                page_ref: child,
                next_id: max_id,
            });
        }
    }
    Ok(expected_end)
}

/// Validator for legacy Format v1–v4 `Data` and `Branch` pages (`DIR_SLOT_BYTES = 6`).
#[inline(never)]
fn validate_legacy_kv(
    b: &[u8; PAGE_SIZE],
    header: &OrdinaryHeader,
    prefix_len: usize,
    dir_start: usize,
    n: usize,
    max_next_id: Option<PageId>,
) -> Result<usize, PageError> {
    let hi = header.hi as usize;
    let is_branch = header.kind == PageKind::Branch;
    let mut expected_end = PAGE_SIZE;
    let mut prev_raw: Option<(usize, usize, usize, u8)> = None;

    let dir = &b[dir_start..dir_start + n * DIR_SLOT_BYTES];
    for (i, slot) in dir.as_chunks::<DIR_SLOT_BYTES>().0.iter().enumerate() {
        let cell_offset = u16::from_le_bytes([slot[0], slot[1]]);
        let cell_bytes = u16::from_le_bytes([slot[2], slot[3]]);
        let suffix_nibbles = slot[4] as usize;
        let tag = KeyTag::try_from(slot[5])?;

        let start = cell_offset as usize;
        let len = cell_bytes as usize;
        if start + len != expected_end || start < hi {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: cell_bytes,
            });
        }
        expected_end = start;

        let suffix_bytes = suffix_nibbles.div_ceil(2);
        if suffix_bytes > len {
            return Err(PageError::InvalidCellLayout {
                index: i,
                offset: cell_offset,
                len: cell_bytes,
            });
        }
        check_packed_nibbles_zero_pad(&b[start..start + suffix_bytes], suffix_nibbles)?;
        let total_nibbles = prefix_len + suffix_nibbles;
        if !is_branch {
            validate_data_key_len(tag, total_nibbles)?;
        } else if total_nibbles > MAX_NIBBLES {
            return Err(PageError::Key(crate::key::KeyError::PathTooLong(
                total_nibbles,
            )));
        }
        let tag_u8 = tag as u8;
        if let Some((ps, pn, pb, pt)) = prev_raw {
            let ord = if pn == suffix_nibbles {
                fast_cmp_equal_len_bytes(&b[ps..ps + pb], &b[start..start + suffix_bytes])
                    .then_with(|| pt.cmp(&tag_u8))
            } else {
                cmp_packed_nibbles(
                    &b[ps..ps + pb],
                    pn,
                    &b[start..start + suffix_bytes],
                    suffix_nibbles,
                )
                .then_with(|| pt.cmp(&tag_u8))
            };
            if ord != Ordering::Less {
                return Err(PageError::KeysOutOfOrder(i));
            }
        }
        prev_raw = Some((start, suffix_nibbles, suffix_bytes, tag_u8));

        if is_branch {
            let val_len = len - suffix_bytes;
            if val_len != 16 {
                return Err(PageError::InvalidBranchValueLen(val_len));
            }
            let child = PageRef::decode(&b[start + suffix_bytes..start + len]);
            if child.id < 2 || child.birth_generation > header.own_ref.birth_generation {
                return Err(PageError::InvalidPageRef(child));
            }
            if let Some(next_id) = max_next_id
                && child.id >= next_id
            {
                return Err(PageError::PageRefOutOfBounds {
                    page_ref: child,
                    next_id,
                });
            }
        }
    }
    Ok(expected_end)
}

/// Compact metadata cached in [`KvPageView`] for Format v6 Columnar Fixed-Stride Single-Owner
/// Storage Leaves (`PageKind::DataV5` with `owner_count == 0xFF`).
#[derive(Clone, Copy, Debug)]
struct ColumnarMeta {
    keys_start: u16,
    key_stride: u8,
    val_stride: u8,
    storage_gen: u64,
}

/// Result of a single-pass binary search on a verified leaf page for `.lidx` point queries.
pub enum LeafLookup<R> {
    /// Exact key match found; callback ran on the decoded value bytes.
    Found(R),
    /// Key is absent AND strictly interior (`key_at(0) < target < key_at(n - 1)`), proving
    /// authoritative non-existence without constructing `key_at(0)` or `key_at(n - 1)`.
    InteriorMiss,
    /// Key is absent and at or outside the page's boundary keys (`<= key_at(0)` or `>= key_at(n-1)`).
    BoundaryMiss,
}

/// Verified borrowed view over a `DataPage`, `DataV5` (standard or v6 columnar storage),
/// `BranchPage`, or `BranchV3`.
#[derive(Clone, Debug)]
pub struct KvPageView<'a> {
    pub header: OrdinaryHeader,
    pub prefix: NibblePath,
    page: &'a AlignedPage,
    dir_start: usize,
    owner_count: u8,
    owner_dict_start: usize,
    owner_suffix_bytes: usize,
    columnar: Option<ColumnarMeta>,
}

struct V5Layout {
    prefix: NibblePath,
    dir_start: usize,
    owner_count: u8,
    owner_dict_start: usize,
    owner_suffix_bytes: usize,
    columnar: Option<ColumnarMeta>,
}

impl<'a> KvPageView<'a> {
    #[inline]
    fn compute_v5_layout(
        page: &'a AlignedPage,
        header: &OrdinaryHeader,
    ) -> Result<V5Layout, PageError> {
        let prefix_len = header.prefix_nibbles as usize;
        let prefix_bytes_len = prefix_len.div_ceil(2);
        let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes_len;
        let prefix =
            NibblePath::from_packed_checked(&page.0[ORDINARY_HEADER_LEN..prefix_end], prefix_len)?;
        if header.kind == PageKind::DataV5 {
            let owner_count = page.0[prefix_end];
            if owner_count == DATA_V5_OWNER_COUNT_COLUMNAR && prefix_len > 60 {
                if !(64..=126).contains(&prefix_len) || (prefix_len & 1) != 0 {
                    return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
                }
                let col_flags = page.0[prefix_end + 1];
                let val_stride = col_flags & 0x3f;
                let (storage_gen, keys_start) = if (col_flags & COL_FLAG_GEN_VARINT) == 0 {
                    (1u64, prefix_end + 2)
                } else {
                    let (g, consumed) = decode_varint_u64(&page.0[prefix_end + 2..]).ok_or(
                        PageError::InvalidCellLayout {
                            index: 0,
                            offset: (prefix_end + 2) as u16,
                            len: 0,
                        },
                    )?;
                    (g, prefix_end + 2 + consumed)
                };
                let col = ColumnarMeta {
                    keys_start: keys_start as u16,
                    key_stride: (64 - prefix_bytes_len) as u8,
                    val_stride,
                    storage_gen,
                };
                return Ok(V5Layout {
                    prefix,
                    dir_start: keys_start,
                    owner_count: 0,
                    owner_dict_start: 0,
                    owner_suffix_bytes: 0,
                    columnar: Some(col),
                });
            }
            if owner_count > 0 && prefix_len > 60 {
                return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
            }
            let owner_dict_start = prefix_end + 1;
            let owner_suffix_bytes = if owner_count > 0 {
                (64 - prefix_len).div_ceil(2)
            } else {
                0
            };
            let dir_start = owner_dict_start + (owner_count as usize) * owner_suffix_bytes;
            Ok(V5Layout {
                prefix,
                dir_start,
                owner_count,
                owner_dict_start,
                owner_suffix_bytes,
                columnar: None,
            })
        } else {
            Ok(V5Layout {
                prefix,
                dir_start: prefix_end,
                owner_count: 0,
                owner_dict_start: 0,
                owner_suffix_bytes: 0,
                columnar: None,
            })
        }
    }

    /// Construct a `KvPageView` over an immutable page already admitted to `S3FifoPageCache`
    /// after passing full [`KvPageView::decode`] CRC32C + structural verification.
    /// Avoids recomputing CRC32C and rescanning all `n` directory cells on every cache hit!
    pub fn from_verified_cached(page: &'a AlignedPage) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_cached(page)?;
        let layout = Self::compute_v5_layout(page, &header)?;
        Ok(Self {
            header,
            prefix: layout.prefix,
            page,
            dir_start: layout.dir_start,
            owner_count: layout.owner_count,
            owner_dict_start: layout.owner_dict_start,
            owner_suffix_bytes: layout.owner_suffix_bytes,
            columnar: layout.columnar,
        })
    }

    /// Strict fail-closed validator & decoder for a Format v6 Columnar Fixed-Stride Single-Owner
    /// Storage Leaf (`PageKind::DataV5`, `owner_count == 0xFF`).
    fn decode_columnar_v6(
        page: &'a AlignedPage,
        header: OrdinaryHeader,
        prefix: NibblePath,
        prefix_len: usize,
        prefix_end: usize,
    ) -> Result<Self, PageError> {
        let n = header.entry_count as usize;
        if n < 2 {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: prefix_end + 2,
            });
        }
        if !(64..=126).contains(&prefix_len) || (prefix_len & 1) != 0 {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }
        let prefix_bytes = prefix_len >> 1; // 32..=63
        let key_stride = 64 - prefix_bytes; // 1..=32
        let b = &page.0;
        let col_flags = b[prefix_end + 1];
        if (col_flags & COL_FLAG_RESERVED) != 0 {
            return Err(PageError::NonZeroPadding);
        }
        let val_stride = col_flags & 0x3f;
        if val_stride > 32 {
            return Err(PageError::InvalidCellLayout {
                index: 0,
                offset: (prefix_end + 1) as u16,
                len: 1,
            });
        }
        let (storage_gen, keys_start) = if (col_flags & COL_FLAG_GEN_VARINT) == 0 {
            (1u64, prefix_end + 2)
        } else {
            let Some((g, consumed)) = decode_varint_u64(&b[prefix_end + 2..]) else {
                return Err(PageError::InvalidCellLayout {
                    index: 0,
                    offset: (prefix_end + 2) as u16,
                    len: 0,
                });
            };
            if g == 1 {
                return Err(PageError::InvalidCellLayout {
                    index: 0,
                    offset: (prefix_end + 2) as u16,
                    len: consumed as u16,
                });
            }
            (g, prefix_end + 2 + consumed)
        };

        let Some(keys_bytes) = n.checked_mul(key_stride) else {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: PAGE_SIZE + 1,
            });
        };
        let Some(keys_end) = keys_start.checked_add(keys_bytes) else {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: PAGE_SIZE + 1,
            });
        };
        let expected_lo = if val_stride > 0 {
            keys_end
        } else {
            let num_ckpts = (n - 1) >> COL_VAL_CKPT_SHIFT;
            let Some(lo_val) = keys_end
                .checked_add(n)
                .and_then(|x| x.checked_add(num_ckpts.saturating_mul(2)))
            else {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo: PAGE_SIZE + 1,
                });
            };
            lo_val
        };
        if expected_lo > PAGE_SIZE
            || header.lo as usize != expected_lo
            || header.hi < header.lo
            || header.hi as usize > PAGE_SIZE
        {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo,
            });
        }
        if !is_all_zero_fast(&b[header.lo as usize..header.hi as usize]) {
            return Err(PageError::NonZeroPadding);
        }

        if key_stride >= 8 {
            let mut prev_off = keys_start;
            let mut prev_w0 = u64::from_be_bytes(b[prev_off..prev_off + 8].try_into().unwrap());
            for i in 1..n {
                let cur_off = prev_off + key_stride;
                let cur_w0 = u64::from_be_bytes(b[cur_off..cur_off + 8].try_into().unwrap());
                if prev_w0 > cur_w0
                    || (prev_w0 == cur_w0
                        && b[prev_off + 8..prev_off + key_stride]
                            >= b[cur_off + 8..cur_off + key_stride])
                {
                    return Err(PageError::KeysOutOfOrder(i));
                }
                prev_off = cur_off;
                prev_w0 = cur_w0;
            }
        } else {
            let mut prev_off = keys_start;
            for i in 1..n {
                let cur_off = prev_off + key_stride;
                if b[prev_off..prev_off + key_stride] >= b[cur_off..cur_off + key_stride] {
                    return Err(PageError::KeysOutOfOrder(i));
                }
                prev_off = cur_off;
            }
        }
        // Canonical maximal even byte prefix: first and last key suffixes MUST differ at byte 0.
        if b[keys_start] == b[keys_start + (n - 1) * key_stride] {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }

        let hi = header.hi as usize;
        let val_total = PAGE_SIZE - hi;
        if val_stride > 0 {
            let vs = val_stride as usize;
            if n.checked_mul(vs) != Some(val_total) {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo,
                });
            }
            for i in 0..n {
                let v_off = hi + i * vs;
                if b[v_off] == 0 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: v_off as u16,
                        len: vs as u16,
                    });
                }
            }
        } else {
            let meta_start = keys_end;
            let ckpt_start = meta_start + n;
            let meta_slice = &b[meta_start..meta_start + n];
            let vals = &b[hi..PAGE_SIZE];
            let block_size = 1usize << COL_VAL_CKPT_SHIFT;
            let mut rel_off = 0usize;
            let mut block_start = 0usize;
            let mut ckpt_idx = 0usize;
            while block_start < n {
                if block_start > 0 {
                    let co = ckpt_start + ckpt_idx * 2;
                    let stored = u16::from_le_bytes([b[co], b[co + 1]]) as usize;
                    if stored != rel_off {
                        return Err(PageError::InvalidCellLayout {
                            index: block_start,
                            offset: co as u16,
                            len: 2,
                        });
                    }
                    ckpt_idx += 1;
                }
                let block_end = (block_start + block_size).min(n);
                for (offset_in_block, &m) in meta_slice[block_start..block_end].iter().enumerate() {
                    let i = block_start + offset_in_block;
                    if (m & COL_VAL_META_RESERVED) != 0 {
                        return Err(PageError::NonZeroPadding);
                    }
                    if (m & COL_VAL_META_TZ_FLAG) == 0 {
                        let vlen = m as usize;
                        if vlen == 0
                            || vlen > 32
                            || rel_off + vlen > val_total
                            || vals[rel_off] == 0
                            || (vlen >= 3
                                && vals[rel_off + vlen - 1] == 0
                                && vals[rel_off + vlen - 2] == 0)
                        {
                            return Err(PageError::InvalidCellLayout {
                                index: i,
                                offset: (hi + rel_off) as u16,
                                len: vlen as u16,
                            });
                        }
                        rel_off += vlen;
                    } else {
                        let body_len = (m & 0x3f) as usize;
                        let enc_len = 1 + body_len;
                        if body_len == 0 || body_len > 30 || rel_off + enc_len > val_total {
                            return Err(PageError::InvalidCellLayout {
                                index: i,
                                offset: (hi + rel_off) as u16,
                                len: enc_len as u16,
                            });
                        }
                        let tz = vals[rel_off] as usize;
                        let body_start = rel_off + 1;
                        if tz < 2
                            || body_len + tz > 32
                            || vals[body_start] == 0
                            || vals[body_start + body_len - 1] == 0
                        {
                            return Err(PageError::InvalidCellLayout {
                                index: i,
                                offset: (hi + rel_off) as u16,
                                len: enc_len as u16,
                            });
                        }
                        rel_off += enc_len;
                    }
                }
                block_start = block_end;
            }
            if rel_off != val_total {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo,
                });
            }
        }

        Ok(Self {
            header,
            prefix,
            page,
            dir_start: keys_start,
            owner_count: 0,
            owner_dict_start: 0,
            owner_suffix_bytes: 0,
            columnar: Some(ColumnarMeta {
                keys_start: keys_start as u16,
                key_stride: key_stride as u8,
                val_stride,
                storage_gen,
            }),
        })
    }

    /// Decode and fully validate a `DataPage`, `DataV5`, `BranchPage`, or `BranchV3` before any access.
    pub fn decode(
        page: &'a AlignedPage,
        expected_ref: Option<PageRef>,
        expected_kind: Option<PageKind>,
        max_next_id: Option<PageId>,
    ) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_and_verify(page, expected_ref)?;
        if let Some(exp_kind) = expected_kind
            && header.kind != exp_kind
        {
            return Err(PageError::UnexpectedKind {
                expected: exp_kind,
                actual: header.kind,
            });
        }
        match header.kind {
            PageKind::Data | PageKind::DataV5 => {
                if header.tree_level != 0 {
                    return Err(PageError::InvalidTreeLevel(header.tree_level));
                }
                if !header.aux_ref.is_null() {
                    return Err(PageError::InvalidPageRef(header.aux_ref));
                }
            }
            PageKind::Branch | PageKind::BranchV3 => {
                if header.tree_level == 0 {
                    return Err(PageError::InvalidTreeLevel(0));
                }
                if header.aux_ref.id < 2
                    || header.aux_ref.birth_generation > header.own_ref.birth_generation
                {
                    return Err(PageError::InvalidPageRef(header.aux_ref));
                }
                if let Some(next_id) = max_next_id
                    && header.aux_ref.id >= next_id
                {
                    return Err(PageError::PageRefOutOfBounds {
                        page_ref: header.aux_ref,
                        next_id,
                    });
                }
            }
            other => {
                return Err(PageError::UnexpectedKind {
                    expected: PageKind::Data,
                    actual: other,
                });
            }
        }

        let compact_branch = header.kind == PageKind::BranchV3;
        let is_data_v5 = header.kind == PageKind::DataV5;
        let slot_bytes = if compact_branch {
            BRANCH_V3_SLOT_BYTES
        } else if is_data_v5 {
            DATA_V5_SLOT_BYTES
        } else {
            DIR_SLOT_BYTES
        };

        let n = header.entry_count as usize;
        if n == 0 && header.prefix_nibbles != 0 {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }
        if header.prefix_nibbles as usize > MAX_NIBBLES {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }
        let prefix_len = header.prefix_nibbles as usize;
        let prefix_bytes_len = prefix_len.div_ceil(2);
        let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes_len;

        let b = &page.0;
        let prefix =
            NibblePath::from_packed_checked(&b[ORDINARY_HEADER_LEN..prefix_end], prefix_len)?;

        let (dir_start, owner_count, owner_dict_start, owner_suffix_bytes) = if is_data_v5 {
            if prefix_end >= PAGE_SIZE {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo: prefix_end + 1,
                });
            }
            let oc = b[prefix_end];
            if oc == DATA_V5_OWNER_COUNT_COLUMNAR && prefix_len > 60 {
                return Self::decode_columnar_v6(page, header, prefix, prefix_len, prefix_end);
            }
            if oc > 0 && (n == 0 || prefix_len > 60) {
                return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
            }
            let od_start = prefix_end + 1;
            let os_nibbles = if oc > 0 { 64 - prefix_len } else { 0 };
            let os_bytes = if oc > 0 { os_nibbles.div_ceil(2) } else { 0 };
            let ds = od_start + (oc as usize) * os_bytes;
            if ds > PAGE_SIZE {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo: ds,
                });
            }
            // Validate strictly increasing canonical owner dictionary entries in-place (zero copies!).
            if oc > 0 {
                let os_odd = (os_nibbles & 1) == 1;
                let od_slice = &b[od_start..ds];
                if os_bytes >= 8 {
                    let mut prev_w0 = 0u64;
                    let mut prev_off = 0usize;
                    for (oi, cur) in od_slice.chunks_exact(os_bytes).enumerate() {
                        if os_odd && (cur[os_bytes - 1] & 0x0f) != 0 {
                            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
                        }
                        let cur_w0 = load_be_u64(cur);
                        if oi > 0
                            && (cur_w0 < prev_w0
                                || (cur_w0 == prev_w0
                                    && od_slice[prev_off + 8..prev_off + os_bytes] >= cur[8..]))
                        {
                            return Err(PageError::KeysOutOfOrder(oi));
                        }
                        prev_w0 = cur_w0;
                        prev_off = oi * os_bytes;
                    }
                } else {
                    let mut prev_off = 0usize;
                    for (oi, cur) in od_slice.chunks_exact(os_bytes).enumerate() {
                        if os_odd && (cur[os_bytes - 1] & 0x0f) != 0 {
                            return Err(PageError::Key(crate::key::KeyError::NonZeroOddPadding));
                        }
                        if oi > 0 && &od_slice[prev_off..prev_off + os_bytes] >= cur {
                            return Err(PageError::KeysOutOfOrder(oi));
                        }
                        prev_off = oi * os_bytes;
                    }
                }
            }
            (ds, oc, od_start, os_bytes)
        } else {
            (prefix_end, 0, 0, 0)
        };

        let expected_lo = dir_start + n * slot_bytes;
        if expected_lo > PAGE_SIZE
            || header.lo as usize != expected_lo
            || header.hi < header.lo
            || header.hi as usize > PAGE_SIZE
        {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo,
            });
        }

        if !is_all_zero_fast(&b[header.lo as usize..header.hi as usize]) {
            return Err(PageError::NonZeroPadding);
        }

        // Verify tight downward cell packing, suffix validity, strict ordering, and child refs
        // completely in-place in dedicated per-format loops so each hot loop keeps all live
        // induction state in registers with minimal stack frame overhead.
        let mut local_anchors = LocalAnchorIndices::new();
        let expected_end = if is_data_v5 {
            if owner_count == 0 {
                validate_data_v5_oc0(
                    b,
                    &header,
                    &prefix,
                    prefix_len,
                    dir_start,
                    n,
                    &mut local_anchors,
                )?
            } else {
                validate_data_v5_owner_dict(
                    b,
                    &header,
                    &prefix,
                    prefix_len,
                    owner_count,
                    owner_dict_start,
                    owner_suffix_bytes,
                    dir_start,
                    n,
                    &mut local_anchors,
                )?
            }
        } else if compact_branch {
            validate_branch_v3(b, &header, prefix_len, dir_start, n, max_next_id)?
        } else {
            validate_legacy_kv(b, &header, prefix_len, dir_start, n, max_next_id)?
        };
        if expected_end != header.hi as usize {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo,
            });
        }

        let view = Self {
            header,
            prefix,
            page,
            dir_start,
            owner_count,
            owner_dict_start,
            owner_suffix_bytes,
            columnar: None,
        };
        if local_anchors.len > 0 {
            view.validate_local_ref_anchors(
                &local_anchors.stack[..local_anchors.len],
                &local_anchors.overflow,
            )?;
        }
        Ok(view)
    }

    #[cold]
    #[inline(never)]
    fn validate_local_ref_anchors(
        &self,
        stack_indices: &[u16],
        overflow_indices: &[u16],
    ) -> Result<(), PageError> {
        let b = &self.page.0;
        for &anchor_idx_u16 in stack_indices.iter().chain(overflow_indices.iter()) {
            let anchor_idx = anchor_idx_u16 as usize;
            let (cell_offset, cell_bytes, aux_byte, _) = self.slot_v5_raw(anchor_idx);
            let key_cell_bytes = (aux_byte as usize).div_ceil(2);
            let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
            if !self.validate_v5_local_ref_anchor(anchor_idx, raw_val) {
                return Err(PageError::InvalidCellLayout {
                    index: anchor_idx,
                    offset: cell_offset as u16,
                    len: cell_bytes as u16,
                });
            }
        }
        Ok(())
    }

    /// O(1) view over an immutable cached page that already passed full `KvPageView::decode`
    /// upon disk admission, additionally verifying `header.own_ref == expected_ref`.
    #[inline]
    pub fn from_verified_cached_checked(
        page: &'a AlignedPage,
        expected_ref: PageRef,
    ) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_verified_fast(page, Some(expected_ref))?;
        if !matches!(
            header.kind,
            PageKind::Data | PageKind::DataV5 | PageKind::Branch | PageKind::BranchV3
        ) {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: header.kind,
            });
        }
        let layout = Self::compute_v5_layout(page, &header)?;
        Ok(Self {
            header,
            prefix: layout.prefix,
            page,
            dir_start: layout.dir_start,
            owner_count: layout.owner_count,
            owner_dict_start: layout.owner_dict_start,
            owner_suffix_bytes: layout.owner_suffix_bytes,
            columnar: layout.columnar,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.entry_count as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.header.entry_count == 0
    }

    #[inline]
    pub fn is_data(&self) -> bool {
        self.header.kind.is_data()
    }

    /// Number of entries in this page's `DataV5` in-page Owner Dictionary (`0` on v1–v4 or when unused).
    #[inline]
    pub fn owner_dict_len(&self) -> usize {
        self.owner_count as usize
    }

    /// Returns `true` iff this `DataV5` leaf uses Format v6's Columnar Fixed-Stride Single-Owner
    /// Storage Leaf sub-layout (`owner_count == 0xFF`).
    #[inline]
    pub fn is_columnar_storage(&self) -> bool {
        self.columnar.is_some()
    }

    #[inline]
    fn col_var_val_offset_and_meta(&self, col: ColumnarMeta, idx: usize) -> (usize, u8) {
        let b = &self.page.0;
        let n = self.header.entry_count as usize;
        let meta_start = col.keys_start as usize + n * (col.key_stride as usize);
        let chunk = idx >> COL_VAL_CKPT_SHIFT;
        let mut rel = if chunk == 0 {
            0usize
        } else {
            let co = meta_start + n + (chunk - 1) * 2;
            u16::from_le_bytes([b[co], b[co + 1]]) as usize
        };
        for &m in &b[meta_start + (chunk << COL_VAL_CKPT_SHIFT)..meta_start + idx] {
            rel += ((m & 0x3f) + (m >> 7)) as usize;
        }
        (self.header.hi as usize + rel, b[meta_start + idx])
    }

    #[inline]
    fn decode_col_value_into(&self, col: ColumnarMeta, idx: usize, buf: &mut [u8; 40]) -> usize {
        let b = &self.page.0;
        buf[0..8].copy_from_slice(&col.storage_gen.to_le_bytes());
        if col.val_stride > 0 {
            let vs = col.val_stride as usize;
            let v_off = self.header.hi as usize + idx * vs;
            buf[8..8 + vs].copy_from_slice(&b[v_off..v_off + vs]);
            return 8 + vs;
        }
        let (v_off, m) = self.col_var_val_offset_and_meta(col, idx);
        if (m & COL_VAL_META_TZ_FLAG) == 0 {
            let vlen = m as usize;
            buf[8..8 + vlen].copy_from_slice(&b[v_off..v_off + vlen]);
            8 + vlen
        } else {
            let body_len = (m & 0x3f) as usize;
            let tz = b[v_off] as usize;
            buf[8..8 + body_len].copy_from_slice(&b[v_off + 1..v_off + 1 + body_len]);
            buf[8 + body_len..8 + body_len + tz].fill(0);
            8 + body_len + tz
        }
    }

    #[inline]
    fn col_key_at(&self, col: ColumnarMeta, idx: usize) -> DbKey {
        let b = &self.page.0;
        let p_bytes = (self.header.prefix_nibbles as usize) >> 1;
        let k_off = col.keys_start as usize + idx * (col.key_stride as usize);
        let mut full_bytes = [0u8; 64];
        full_bytes[..p_bytes]
            .copy_from_slice(&b[ORDINARY_HEADER_LEN..ORDINARY_HEADER_LEN + p_bytes]);
        full_bytes[p_bytes..64].copy_from_slice(&b[k_off..k_off + col.key_stride as usize]);
        DbKey {
            path: NibblePath::from_bytes_64(full_bytes),
            tag: KeyTag::FlatStorage,
        }
    }

    #[inline]
    pub fn is_branch(&self) -> bool {
        self.header.kind.is_branch()
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        matches!(self.header.kind, PageKind::Data | PageKind::DataV5)
    }

    #[inline]
    fn slot_v5_meta_fast(&self, idx: usize) -> (usize, u8, u8) {
        let b = &self.page.0;
        let slot_off = self.dir_start + idx * DATA_V5_SLOT_BYTES;
        let cell_offset = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize;
        (cell_offset, b[slot_off + 2], b[slot_off + 3])
    }

    #[inline]
    fn slot_v5_raw(&self, idx: usize) -> (usize, usize, u8, u8) {
        let b = &self.page.0;
        let slot_off = self.dir_start + idx * DATA_V5_SLOT_BYTES;
        let cell_offset = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize;
        let cell_end = if idx == 0 {
            PAGE_SIZE
        } else {
            let prev_off = slot_off - DATA_V5_SLOT_BYTES;
            u16::from_le_bytes([b[prev_off], b[prev_off + 1]]) as usize
        };
        let aux_byte = b[slot_off + 2];
        let meta = b[slot_off + 3];
        (cell_offset, cell_end - cell_offset, aux_byte, meta)
    }

    #[inline]
    fn slot_raw(&self, idx: usize) -> (usize, usize, usize, u8) {
        let b = &self.page.0;
        if self.header.kind == PageKind::BranchV3 {
            let slot_off = self.dir_start + idx * BRANCH_V3_SLOT_BYTES;
            let cell_offset = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize;
            let suffix_nibbles = b[slot_off + 2] as usize;
            let tag = b[slot_off + 3];
            let cell_bytes = suffix_nibbles.div_ceil(2) + PAGE_REF_48_BYTES;
            (cell_offset, cell_bytes, suffix_nibbles, tag)
        } else {
            let slot_off = self.dir_start + idx * DIR_SLOT_BYTES;
            let cell_offset = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]) as usize;
            let cell_bytes = u16::from_le_bytes([b[slot_off + 2], b[slot_off + 3]]) as usize;
            let suffix_nibbles = b[slot_off + 4] as usize;
            let tag = b[slot_off + 5];
            (cell_offset, cell_bytes, suffix_nibbles, tag)
        }
    }

    /// Decode child `PageRef` at directory index `idx` for both `Branch` (16 B) and `BranchV3` (12 B).
    #[inline]
    pub fn child_ref_at(&self, idx: usize) -> PageRef {
        let val = self.value_at(idx);
        if self.header.kind == PageKind::BranchV3 {
            PageRef::decode_48(val)
        } else {
            PageRef::decode(val)
        }
    }

    /// Reconstruct key and value slice at directory index `idx` (v1–v4 `Data`/`Branch`/`BranchV3`).
    pub fn entry(&self, idx: usize) -> (DbKey, &'a [u8]) {
        debug_assert!(idx < self.len());
        debug_assert_ne!(self.header.kind, PageKind::DataV5);
        let b = &self.page.0;
        let (cell_offset, cell_bytes, suffix_nibbles, tag_byte) = self.slot_raw(idx);
        let tag = KeyTag::try_from(tag_byte).unwrap();
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        let suffix = NibblePath::from_packed_checked(
            &b[cell_offset..cell_offset + suffix_bytes],
            suffix_nibbles,
        )
        .unwrap();
        let path = self.prefix.concat(&suffix).unwrap();
        let value = &b[cell_offset + suffix_bytes..cell_offset + cell_bytes];
        (DbKey { path, tag }, value)
    }

    /// Reconstruct key at directory index `idx` (supports `Data`, `DataV5`, `Branch`, `BranchV3`).
    #[inline]
    pub fn key_at(&self, idx: usize) -> DbKey {
        if let Some(col) = self.columnar {
            debug_assert!(idx < self.len());
            return self.col_key_at(col, idx);
        }
        if self.header.kind != PageKind::DataV5 {
            return self.entry(idx).0;
        }
        debug_assert!(idx < self.len());
        let b = &self.page.0;
        let (cell_offset, aux_byte, meta) = self.slot_v5_meta_fast(idx);
        let tag = KeyTag::try_from(meta & 0x07).unwrap();
        let prefix_len = self.prefix.len();
        if (meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
            let ow_off = self.owner_dict_start + (aux_byte as usize) * self.owner_suffix_bytes;
            if (prefix_len & 1) == 0 {
                let p_bytes = prefix_len >> 1;
                let mut full_bytes = [0u8; 64];
                full_bytes[..p_bytes].copy_from_slice(&self.prefix.packed_bytes()[..p_bytes]);
                full_bytes[p_bytes..32]
                    .copy_from_slice(&b[ow_off..ow_off + self.owner_suffix_bytes]);
                let path = if tag == KeyTag::FlatAccount {
                    NibblePath::from_packed_in_buf(full_bytes, 64).unwrap()
                } else {
                    full_bytes[32..64].copy_from_slice(&b[cell_offset..cell_offset + 32]);
                    NibblePath::from_bytes_64(full_bytes)
                };
                DbKey { path, tag }
            } else {
                let ow_suffix = NibblePath::from_packed_checked(
                    &b[ow_off..ow_off + self.owner_suffix_bytes],
                    64 - prefix_len,
                )
                .unwrap();
                let acct_path = self.prefix.concat(&ow_suffix).unwrap();
                if tag == KeyTag::FlatAccount {
                    DbKey {
                        path: acct_path,
                        tag,
                    }
                } else {
                    let mut full_bytes = [0u8; 64];
                    full_bytes[..32].copy_from_slice(&acct_path.packed_bytes()[..32]);
                    full_bytes[32..64].copy_from_slice(&b[cell_offset..cell_offset + 32]);
                    DbKey {
                        path: NibblePath::from_bytes_64(full_bytes),
                        tag,
                    }
                }
            }
        } else {
            let suffix_nibbles = match tag {
                KeyTag::FlatAccount => 64 - prefix_len,
                KeyTag::FlatStorage => 128 - prefix_len,
                _ => aux_byte as usize,
            };
            let suffix_bytes = suffix_nibbles.div_ceil(2);
            if (prefix_len & 1) == 0 {
                let p_bytes = prefix_len >> 1;
                let total_nibbles = prefix_len + suffix_nibbles;
                let total_bytes = p_bytes + suffix_bytes;
                let mut full_bytes = [0u8; 64];
                full_bytes[..p_bytes].copy_from_slice(&self.prefix.packed_bytes()[..p_bytes]);
                full_bytes[p_bytes..total_bytes]
                    .copy_from_slice(&b[cell_offset..cell_offset + suffix_bytes]);
                let path = if total_nibbles == 128 {
                    NibblePath::from_bytes_64(full_bytes)
                } else {
                    NibblePath::from_packed_in_buf(full_bytes, total_nibbles).unwrap()
                };
                DbKey { path, tag }
            } else {
                let suffix = NibblePath::from_packed_checked(
                    &b[cell_offset..cell_offset + suffix_bytes],
                    suffix_nibbles,
                )
                .unwrap();
                let path = self.prefix.concat(&suffix).unwrap();
                DbKey { path, tag }
            }
        }
    }

    /// Read raw value slice at directory index `idx` in O(1) without decoding its key (v1–v4 pages).
    #[inline]
    pub fn value_at(&self, idx: usize) -> &'a [u8] {
        debug_assert!(idx < self.len());
        debug_assert_ne!(self.header.kind, PageKind::DataV5);
        let b = &self.page.0;
        let (cell_offset, cell_bytes, suffix_nibbles, _) = self.slot_raw(idx);
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        &b[cell_offset + suffix_bytes..cell_offset + cell_bytes]
    }

    /// Zero-allocation value accessor at directory index `idx` for BOTH `Data` and `DataV5`:
    /// reconstructs compressed `DataV5` `FlatAccount`/`FlatStorage` values in a `[u8; 96]` stack
    /// buffer (~3 ns, 0 heap allocs!) and passes `&[u8]` straight to `f`.
    #[inline]
    pub fn with_value_at<R>(&self, idx: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        if let Some(col) = self.columnar {
            debug_assert!(idx < self.len());
            let mut buf = [0u8; 40];
            let len = self.decode_col_value_into(col, idx, &mut buf);
            return f(&buf[..len]);
        }
        if self.header.kind != PageKind::DataV5 {
            return f(self.value_at(idx));
        }
        debug_assert!(idx < self.len());
        let b = &self.page.0;
        let (cell_offset, cell_bytes, aux_byte, meta) = self.slot_v5_raw(idx);
        let tag = KeyTag::try_from(meta & 0x07).unwrap();
        let key_cell_bytes = if (meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
            if tag == KeyTag::FlatAccount { 0 } else { 32 }
        } else {
            let sn = match tag {
                KeyTag::FlatAccount => 64 - self.prefix.len(),
                KeyTag::FlatStorage => 128 - self.prefix.len(),
                _ => aux_byte as usize,
            };
            sn.div_ceil(2)
        };
        let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
        if (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0 {
            let mut stack_buf = [0u8; 96];
            let len = decode_v5_value_into(tag, meta, raw_val, &mut stack_buf)
                .expect("validated DataV5 value");
            f(&stack_buf[..len])
        } else if (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
            let expanded = self.expand_v5_local_ref_anchor(raw_val);
            f(&expanded)
        } else {
            f(raw_val)
        }
    }

    /// Read canonical value bytes at directory index `idx` as `Cow<'a, [u8]>` (supports `Data` & `DataV5`).
    #[inline]
    pub fn value_cow(&self, idx: usize) -> Cow<'a, [u8]> {
        if let Some(col) = self.columnar {
            debug_assert!(idx < self.len());
            let mut buf = [0u8; 40];
            let len = self.decode_col_value_into(col, idx, &mut buf);
            return Cow::Owned(buf[..len].to_vec());
        }
        if self.header.kind != PageKind::DataV5 {
            return Cow::Borrowed(self.value_at(idx));
        }
        let b = &self.page.0;
        let (cell_offset, cell_bytes, aux_byte, meta) = self.slot_v5_raw(idx);
        let tag = KeyTag::try_from(meta & 0x07).unwrap();
        let key_cell_bytes = if (meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
            if tag == KeyTag::FlatAccount { 0 } else { 32 }
        } else {
            let sn = match tag {
                KeyTag::FlatAccount => 64 - self.prefix.len(),
                KeyTag::FlatStorage => 128 - self.prefix.len(),
                _ => aux_byte as usize,
            };
            sn.div_ceil(2)
        };
        let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
        if (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0 {
            let mut stack_buf = [0u8; 96];
            let len = decode_v5_value_into(tag, meta, raw_val, &mut stack_buf)
                .expect("validated DataV5 value");
            Cow::Owned(stack_buf[..len].to_vec())
        } else if (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
            Cow::Owned(self.expand_v5_local_ref_anchor(raw_val))
        } else {
            Cow::Borrowed(raw_val)
        }
    }

    /// Zero-copy, zero-allocation structural + bounds validator for a `DataV5` `StateMerkleAnchor`
    /// carrying `DATA_V5_FLAG_ANCHOR_LOCAL_REFS` (called during `KvPageView::decode` after all
    /// directory slots and `FlatAccount` cell framings have passed validation).
    fn validate_v5_local_ref_anchor(&self, anchor_idx: usize, raw: &[u8]) -> bool {
        let Some((branch_path, mut pos)) = parse_split16_v4_header(raw) else {
            return false;
        };
        let plen = branch_path.len();
        let page_pfx_len = self.prefix.len();
        // Verify `branch_path` starts with `anchor_key.path` in-place (zero `NibblePath` copies!).
        let b = &self.page.0;
        let (a_cell_off, a_aux, a_meta) = self.slot_v5_meta_fast(anchor_idx);
        if (a_meta & 0x07) != KeyTag::StateMerkleAnchor as u8
            || (a_meta & DATA_V5_FLAG_OWNER_DICT) != 0
        {
            return false;
        }
        let a_suffix_nibbles = a_aux as usize;
        let a_total_nibbles = page_pfx_len + a_suffix_nibbles;
        // Exact structural agreement with encoder & update path: `branch_path` MUST equal
        // `anchor_key.path` so child nibbles are unambiguously indexed at `anchor_key.path.len()`.
        if plen != a_total_nibbles || page_pfx_len > plen {
            return false;
        }
        // Check `self.prefix[0..page_pfx_len] == branch_path[0..page_pfx_len]`.
        if page_pfx_len > 0
            && cmp_packed_nibbles_common(
                self.prefix.packed_bytes(),
                branch_path.packed_bytes(),
                page_pfx_len,
            ) != Ordering::Equal
        {
            return false;
        }
        // Check anchor's own suffix matches `branch_path[page_pfx_len..a_total_nibbles]`.
        for j in 0..a_suffix_nibbles {
            let byte = b[a_cell_off + (j >> 1)];
            let a_nib = if (j & 1) == 0 { byte >> 4 } else { byte & 0x0f };
            if a_nib != branch_path.get(page_pfx_len + j) {
                return false;
            }
        }

        let extra_branch_nibbles = plen - page_pfx_len;
        let n = self.len();
        let mut any_local = false;
        for idx in 0..16u8 {
            if pos >= raw.len() {
                return false;
            }
            let ctag = raw[pos];
            pos += 1;
            match ctag {
                0 => {}
                1 | 2 | 4 => {
                    if pos + 32 > raw.len() {
                        return false;
                    }
                    pos += 32;
                }
                3 => {
                    if pos + 2 > raw.len() {
                        return false;
                    }
                    let clen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                    pos += 2;
                    if pos + clen > raw.len() {
                        return false;
                    }
                    let child_slice = &raw[pos..pos + clen];
                    if !validate_compact_child_wire(child_slice, &branch_path, idx) {
                        return false;
                    }
                    pos += clen;
                }
                SPLIT16_CTAG_LOCAL_SINGLETON => {
                    if pos + 34 > raw.len() {
                        return false;
                    }
                    let slot_idx = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                    pos += 34;
                    if slot_idx <= anchor_idx || slot_idx >= n {
                        return false;
                    }
                    let (t_cell_off, t_aux, t_meta) = self.slot_v5_meta_fast(slot_idx);
                    if (t_meta & 0x07) != KeyTag::FlatAccount as u8 {
                        return false;
                    }
                    let suffix_start = if (t_meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
                        self.owner_dict_start + (t_aux as usize) * self.owner_suffix_bytes
                    } else {
                        t_cell_off
                    };
                    // Fast path: `page_pfx_len == plen` -> child nibble is literally high nibble of byte 0!
                    if extra_branch_nibbles == 0 {
                        if (b[suffix_start] >> 4) != idx {
                            return false;
                        }
                    } else {
                        for j in 0..extra_branch_nibbles {
                            let byte = b[suffix_start + (j >> 1)];
                            let tn = if (j & 1) == 0 { byte >> 4 } else { byte & 0x0f };
                            if tn != branch_path.get(page_pfx_len + j) {
                                return false;
                            }
                        }
                        let c_byte = b[suffix_start + (extra_branch_nibbles >> 1)];
                        let c_nib = if (extra_branch_nibbles & 1) == 0 {
                            c_byte >> 4
                        } else {
                            c_byte & 0x0f
                        };
                        if c_nib != idx {
                            return false;
                        }
                    }
                    any_local = true;
                }
                _ => return false,
            }
        }
        any_local && pos == raw.len()
    }

    /// Reconstruct canonical `wire tag 5` bytes (expanding `ctag = 5` page-local refs back into
    /// canonical `ctag = 3` `SingleLeaf` entries) for generic callers (`to_data_entries`, `value_cow`,
    /// `with_value_at`, compaction, splits). Never panics even on a forged-CRC corrupt account cell!
    fn expand_v5_local_ref_anchor(&self, raw: &[u8]) -> Vec<u8> {
        let (_, children_off) =
            parse_split16_v4_header(raw).expect("validated DataV5 local-ref anchor header");
        let mut out = Vec::with_capacity(raw.len() + 512);
        out.extend_from_slice(&raw[..children_off]);
        let mut pos = children_off;
        for _ in 0..16 {
            let ctag = raw[pos];
            match ctag {
                0 => {
                    out.push(0);
                    pos += 1;
                }
                1 | 2 | 4 => {
                    out.extend_from_slice(&raw[pos..pos + 33]);
                    pos += 33;
                }
                3 => {
                    let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    let end = pos + 3 + clen;
                    out.extend_from_slice(&raw[pos..end]);
                    pos = end;
                }
                SPLIT16_CTAG_LOCAL_SINGLETON => {
                    let slot_idx = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    pos += 35;
                    let target_key = self.key_at(slot_idx);
                    let mut rlp_buf = [0u8; 112];
                    let rlp_len_opt = self.with_value_at(slot_idx, |v| {
                        FlatAccountRow::decode_for_format(v, true)
                            .ok()
                            .map(|(row, _)| row.account.encode_rlp_stack(&mut rlp_buf).len())
                    });
                    if let Some(rlp_len) = rlp_len_opt {
                        let enc_len = 35 + rlp_len;
                        out.push(3u8);
                        out.extend_from_slice(&(enc_len as u16).to_le_bytes());
                        out.push(1u8);
                        out.extend_from_slice(&target_key.path.packed_bytes()[..32]);
                        out.extend_from_slice(&(rlp_len as u16).to_le_bytes());
                        out.extend_from_slice(&rlp_buf[..rlp_len]);
                    } else {
                        // Fail-closed sentinel (invalid inner wire tag 0xff) on forged-CRC corrupt
                        // FlatAccountRow so downstream decoders return `Err(CodecError)` without panicking.
                        out.extend_from_slice(&[3u8, 1u8, 0u8, 0xffu8]);
                    }
                }
                _ => unreachable!("validated DataV5 local-ref anchor ctag"),
            }
        }
        out
    }

    /// Verify every 35-byte `ctag = 5` singleton `leaf_hash` inside a single flagged
    /// `StateMerkleAnchor` cell against the exact Keccak-256 MPT leaf hash of its co-located
    /// `FlatAccountRow` at `slot_idx` using ONE stack-allocated SIMD `keccak256_batch` call.
    fn verify_local_singleton_hashes_at(
        &self,
        anchor_idx: usize,
        cell_offset: usize,
        cell_bytes: usize,
        raw: &[u8],
    ) -> Result<(), PageError> {
        let Some((branch_path, mut pos)) = parse_split16_v4_header(raw) else {
            return Err(PageError::InvalidCellLayout {
                index: anchor_idx,
                offset: cell_offset as u16,
                len: cell_bytes as u16,
            });
        };
        let child_depth = branch_path.len() + 1;
        let mut slabs = [[0u8; 160]; 16];
        let mut expected_hashes = [[0u8; 32]; 16];
        let mut bounds = [(0usize, 0usize); 16];
        let mut count = 0usize;
        for _ in 0..16 {
            if pos >= raw.len() {
                return Err(PageError::InvalidCellLayout {
                    index: anchor_idx,
                    offset: cell_offset as u16,
                    len: cell_bytes as u16,
                });
            }
            match raw[pos] {
                0 => pos += 1,
                1 | 2 | 4 => pos += 33,
                3 => {
                    let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    pos += 3 + clen;
                }
                SPLIT16_CTAG_LOCAL_SINGLETON => {
                    let slot_idx = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    let stored_h: [u8; 32] = raw[pos + 3..pos + 35].try_into().unwrap();
                    pos += 35;
                    let target_key = self.key_at(slot_idx);
                    let key_bytes: [u8; 32] =
                        target_key.path.packed_bytes()[..32].try_into().unwrap();
                    let mut rlp_buf = [0u8; 112];
                    let rlp_len = self
                        .with_value_at(slot_idx, |v| {
                            FlatAccountRow::decode_for_format(v, true)
                                .map(|(row, _)| row.account.encode_rlp_stack(&mut rlp_buf).len())
                        })
                        .map_err(|_| PageError::InvalidCellLayout {
                            index: anchor_idx,
                            offset: cell_offset as u16,
                            len: cell_bytes as u16,
                        })?;
                    let (s, e) = encode_leaf_rlp_from_packed_key(
                        &key_bytes,
                        child_depth,
                        &rlp_buf[..rlp_len],
                        &mut slabs[count],
                    );
                    if e - s < 32 {
                        return Err(PageError::InvalidCellLayout {
                            index: anchor_idx,
                            offset: cell_offset as u16,
                            len: cell_bytes as u16,
                        });
                    }
                    bounds[count] = (s, e);
                    expected_hashes[count] = stored_h;
                    count += 1;
                }
                _ => {
                    return Err(PageError::InvalidCellLayout {
                        index: anchor_idx,
                        offset: cell_offset as u16,
                        len: cell_bytes as u16,
                    });
                }
            }
        }
        if count > 0 {
            let mut refs: [&[u8]; 16] = [&[]; 16];
            let mut actual = [H256::ZERO; 16];
            for idx in 0..count {
                let (s, e) = bounds[idx];
                refs[idx] = &slabs[idx][s..e];
            }
            keccak256_batch(&refs[..count], &mut actual[..count]);
            for idx in 0..count {
                if actual[idx].as_bytes() != &expected_hashes[idx] {
                    return Err(PageError::InvalidCellLayout {
                        index: anchor_idx,
                        offset: cell_offset as u16,
                        len: cell_bytes as u16,
                    });
                }
            }
        }
        Ok(())
    }

    /// Cryptographic scrub verifier for `DataV5` pages carrying `DATA_V5_FLAG_ANCHOR_LOCAL_REFS`:
    /// verifies that EVERY 35-byte `ctag = 5` singleton `leaf_hash` matches the exact Keccak-256
    /// MPT leaf hash computed from its co-located `FlatAccountRow` at `slot_idx` (fail closed on
    /// ANY hash mismatch or malformed `FlatAccountRow`, even on a CRC-valid page!).
    pub fn verify_local_singleton_hashes(&self) -> Result<(), PageError> {
        if self.header.kind != PageKind::DataV5 || self.columnar.is_some() {
            return Ok(());
        }
        let b = &self.page.0;
        let n = self.len();
        for i in 0..n {
            let (cell_offset, cell_bytes, aux_byte, meta) = self.slot_v5_raw(i);
            let has_gen_flag = (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
            if has_gen_flag || (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) == 0 {
                continue;
            }
            let key_cell_bytes = (aux_byte as usize).div_ceil(2);
            let raw = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
            self.verify_local_singleton_hashes_at(i, cell_offset, cell_bytes, raw)?;
        }
        Ok(())
    }

    /// Internal fast Format v6 co-located `StateMerkleAnchor` decoder directly from a verified
    /// `KvPageView`.
    ///
    /// When the anchor uses `DataV5` 35-byte page-local singleton refs (`ctag = 5`), cryptographically
    /// verifies EVERY `ctag = 5` `leaf_hash` against its co-located `FlatAccountRow` in one
    /// stack-allocated SIMD `keccak256_batch` call (fail closed on CRC-valid hash corruption BEFORE
    /// entering incremental MPT computation!), then decodes every `ctag = 5` child directly into
    /// zero-heap-alloc [`SubtreeSummary::HashedSingleLeaf`] so all subsequent cached commits skip
    /// Keccak-256 AND heap allocations, returning `[Option<u16>; 16]` slot indices for O(1) dirty
    /// account preloading without binary search.
    pub(crate) fn decode_state_anchor_at(
        &self,
        idx: usize,
    ) -> Result<(SubtreeSummary, [Option<u16>; 16]), CodecError> {
        if self.header.kind == PageKind::DataV5 && self.columnar.is_none() {
            let b = &self.page.0;
            let (cell_offset, cell_bytes, aux_byte, meta) = self.slot_v5_raw(idx);
            let has_gen_flag = (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
            if !has_gen_flag && (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
                let key_cell_bytes = (aux_byte as usize).div_ceil(2);
                let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
                self.verify_local_singleton_hashes_at(idx, cell_offset, cell_bytes, raw_val)
                    .map_err(|_| {
                        CodecError::MalformedRlp(
                            "page-local singleton leaf_hash mismatch against co-located FlatAccount",
                        )
                    })?;
                return SubtreeSummary::decode_split16_with_local_refs(raw_val, |slot_idx| {
                    let k = self.key_at(slot_idx as usize);
                    CompactPath::from_packed_checked(&k.path.packed_bytes()[..32], 64)
                        .map_err(|_| CodecError::MalformedRlp("invalid local singleton key"))
                });
            }
        }
        let s = self.with_value_at(idx, |bytes| SubtreeSummary::decode_for_format(bytes, true))?;
        if let Ok(ap) = CompactPath::from_nibble_path(&self.key_at(idx).path) {
            s.validate_split16_for_anchor(&ap)?;
        }
        Ok((s, [None; 16]))
    }

    /// Fast `DataV5` suffix comparison for pages with `owner_count == 0` (>85% of Mainnet storage
    /// leaves and pure-account pages: zero owner-dict branches, zero `cell_end` loads!).
    #[inline]
    fn cmp_entry_suffix_v5_no_dict(
        &self,
        idx: usize,
        prefix_len: usize,
        target_suffix: &[u8],
        target_nibbles: usize,
        target_tag: u8,
    ) -> Ordering {
        let b = &self.page.0;
        let (cell_offset, aux_byte, meta) = self.slot_v5_meta_fast(idx);
        let entry_tag = meta & 0x07;
        let entry_nibbles = match entry_tag {
            x if x == KeyTag::FlatAccount as u8 => 64 - prefix_len,
            x if x == KeyTag::FlatStorage as u8 => 128 - prefix_len,
            _ => aux_byte as usize,
        };
        let entry_bytes_len = entry_nibbles.div_ceil(2);
        let entry_suffix = &b[cell_offset..cell_offset + entry_bytes_len];
        cmp_packed_nibbles(entry_suffix, entry_nibbles, target_suffix, target_nibbles)
            .then_with(|| entry_tag.cmp(&target_tag))
    }

    /// `DataV5` suffix comparison for pages with an active in-page Owner Dictionary (`owner_count > 0`).
    #[inline]
    fn cmp_entry_suffix_v5_with_dict(
        &self,
        idx: usize,
        prefix_len: usize,
        target: &DbKey,
        target_suffix: &[u8],
        target_nibbles: usize,
        target_tag: u8,
    ) -> Ordering {
        let b = &self.page.0;
        let (cell_offset, aux_byte, meta) = self.slot_v5_meta_fast(idx);
        let entry_tag = meta & 0x07;
        if (meta & DATA_V5_FLAG_OWNER_DICT) != 0 {
            let ow_nibbles = 64 - prefix_len;
            let ow_off = self.owner_dict_start + (aux_byte as usize) * self.owner_suffix_bytes;
            let ow_slice = &b[ow_off..ow_off + self.owner_suffix_bytes];
            let common = ow_nibbles.min(target_nibbles);
            let ord = cmp_packed_nibbles_common(ow_slice, target_suffix, common);
            if ord != Ordering::Equal {
                return ord;
            }
            if target_nibbles < ow_nibbles {
                return Ordering::Greater;
            }
            if entry_tag == KeyTag::FlatAccount as u8 {
                return ow_nibbles
                    .cmp(&target_nibbles)
                    .then_with(|| entry_tag.cmp(&target_tag));
            }
            if target_nibbles == ow_nibbles {
                return Ordering::Greater;
            }
            let entry_slot = &b[cell_offset..cell_offset + 32];
            let target_tail_nibbles = target.path.len() - 64;
            let target_tail_bytes = &target.path.packed_bytes()[32..];
            return cmp_packed_nibbles(entry_slot, 64, target_tail_bytes, target_tail_nibbles)
                .then_with(|| entry_tag.cmp(&target_tag));
        }
        let entry_nibbles = match entry_tag {
            x if x == KeyTag::FlatAccount as u8 => 64 - prefix_len,
            x if x == KeyTag::FlatStorage as u8 => 128 - prefix_len,
            _ => aux_byte as usize,
        };
        let entry_bytes_len = entry_nibbles.div_ceil(2);
        let entry_suffix = &b[cell_offset..cell_offset + entry_bytes_len];
        cmp_packed_nibbles(entry_suffix, entry_nibbles, target_suffix, target_nibbles)
            .then_with(|| entry_tag.cmp(&target_tag))
    }

    /// Compare a v1–v4 page entry's stored suffix + tag directly against a pre-sliced target suffix
    /// + tag using raw packed-byte comparison (zero nibble unpacking, zero `prefix.concat`).
    #[inline]
    fn cmp_entry_suffix(
        &self,
        idx: usize,
        target: &DbKey,
        target_suffix: &[u8],
        target_nibbles: usize,
        target_tag: u8,
    ) -> Ordering {
        if self.header.kind == PageKind::DataV5 {
            let prefix_len = self.prefix.len();
            if self.owner_count == 0 {
                return self.cmp_entry_suffix_v5_no_dict(
                    idx,
                    prefix_len,
                    target_suffix,
                    target_nibbles,
                    target_tag,
                );
            }
            return self.cmp_entry_suffix_v5_with_dict(
                idx,
                prefix_len,
                target,
                target_suffix,
                target_nibbles,
                target_tag,
            );
        }
        let b = &self.page.0;
        let (cell_offset, _, entry_nibbles, entry_tag) = self.slot_raw(idx);
        let entry_bytes_len = entry_nibbles.div_ceil(2);
        let entry_suffix = &b[cell_offset..cell_offset + entry_bytes_len];
        cmp_packed_nibbles(entry_suffix, entry_nibbles, target_suffix, target_nibbles)
            .then_with(|| entry_tag.cmp(&target_tag))
    }

    /// Compare `self.prefix` against `target.path` in O(prefix_len/2) bytes.
    /// Returns `Equal` if `target.path` starts with `self.prefix`, `Less` if every entry in this
    /// page is strictly `< target`, or `Greater` if every entry in this page is strictly `> target`.
    #[inline]
    fn cmp_prefix_against_target(&self, target: &DbKey) -> Ordering {
        let p = self.prefix.len();
        if p == 0 {
            return Ordering::Equal;
        }
        let t_len = target.path.len();
        let min_n = p.min(t_len);
        let ord = cmp_packed_nibbles_common(
            self.prefix.packed_bytes(),
            target.path.packed_bytes(),
            min_n,
        );
        if ord != Ordering::Equal {
            return ord;
        }
        if t_len < p {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    /// Zero-allocation binary search for exact key in BOTH `Data` and `DataV5` (standard & v6
    /// columnar) leaf pages!
    /// Hoists `PageKind` & `owner_count` dispatch outside the binary-search loop so single-contract
    /// pages execute a tight register loop with zero per-step kind/dict checks!
    #[inline]
    pub fn get_with<R>(&self, target: &DbKey, f: impl FnOnce(Option<&[u8]>) -> R) -> R {
        debug_assert!(self.is_data());
        if let Some(col) = self.columnar {
            if target.tag != KeyTag::FlatStorage || target.path.len() != 128 {
                return f(None);
            }
            let p_bytes = (self.header.prefix_nibbles as usize) >> 1;
            let b = &self.page.0;
            let target_bytes = target.path.packed_bytes();
            if b[ORDINARY_HEADER_LEN..ORDINARY_HEADER_LEN + p_bytes] != target_bytes[..p_bytes] {
                return f(None);
            }
            let target_suffix = &target_bytes[p_bytes..64];
            let ks = col.keys_start as usize;
            let stride = col.key_stride as usize;
            let mut lo = 0usize;
            let mut hi = self.header.entry_count as usize;
            if stride >= 8 {
                let target_w0 = u64::from_be_bytes(target_suffix[0..8].try_into().unwrap());
                let target_tail = &target_suffix[8..];
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    let kw0 = u64::from_be_bytes(b[k_off..k_off + 8].try_into().unwrap());
                    if kw0 < target_w0 {
                        lo = mid + 1;
                    } else if kw0 > target_w0 {
                        hi = mid;
                    } else {
                        match b[k_off + 8..k_off + stride].cmp(target_tail) {
                            Ordering::Less => lo = mid + 1,
                            Ordering::Greater => hi = mid,
                            Ordering::Equal => {
                                let mut buf = [0u8; 40];
                                let len = self.decode_col_value_into(col, mid, &mut buf);
                                return f(Some(&buf[..len]));
                            }
                        }
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    match b[k_off..k_off + stride].cmp(target_suffix) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => {
                            let mut buf = [0u8; 40];
                            let len = self.decode_col_value_into(col, mid, &mut buf);
                            return f(Some(&buf[..len]));
                        }
                    }
                }
            }
            return f(None);
        }
        let n = self.len();
        if n == 0 || self.cmp_prefix_against_target(target) != Ordering::Equal {
            return f(None);
        }

        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        if self.header.kind == PageKind::DataV5 {
            if self.owner_count == 0 {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    match self.cmp_entry_suffix_v5_no_dict(
                        mid,
                        p,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => return self.with_value_at(mid, |v| f(Some(v))),
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    match self.cmp_entry_suffix_v5_with_dict(
                        mid,
                        p,
                        target,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => return self.with_value_at(mid, |v| f(Some(v))),
                    }
                }
            }
            return f(None);
        }

        let b = &self.page.0;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (cell_offset, _, entry_nibbles, entry_tag) = self.slot_raw(mid);
            let entry_bytes_len = entry_nibbles.div_ceil(2);
            let entry_suffix = &b[cell_offset..cell_offset + entry_bytes_len];
            match cmp_packed_nibbles(entry_suffix, entry_nibbles, target_suffix, target_nibbles)
                .then_with(|| entry_tag.cmp(&target_tag))
            {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return f(Some(self.value_at(mid))),
            }
        }
        f(None)
    }

    /// Zero-allocation lexicographical comparison of `self.key_at(idx)` against `target`.
    #[inline]
    pub fn cmp_key_at(&self, idx: usize, target: &DbKey) -> Ordering {
        debug_assert!(idx < self.len());
        if let Some(col) = self.columnar {
            let p_len = self.header.prefix_nibbles as usize;
            let p_bytes = p_len >> 1;
            let b = &self.page.0;
            let target_len = target.path.len();
            let common_p = p_len.min(target_len);
            let ord_p = cmp_packed_nibbles_common(
                &b[ORDINARY_HEADER_LEN..ORDINARY_HEADER_LEN + p_bytes],
                target.path.packed_bytes(),
                common_p,
            );
            if ord_p != Ordering::Equal {
                return ord_p;
            }
            if target_len < p_len {
                return Ordering::Greater;
            }
            let ks = col.keys_start as usize;
            let stride = col.key_stride as usize;
            let k_off = ks + idx * stride;
            let entry_suffix = &b[k_off..k_off + stride];
            let target_suffix_nibbles = target_len - p_len;
            let target_suffix = &target.path.packed_bytes()[p_bytes..];
            return cmp_packed_nibbles(entry_suffix, 128 - p_len, target_suffix, target_suffix_nibbles)
                .then_with(|| (KeyTag::FlatStorage as u8).cmp(&(target.tag as u8)));
        }
        let ord_p = self.cmp_prefix_against_target(target);
        if ord_p != Ordering::Equal {
            return ord_p;
        }
        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };
        self.cmp_entry_suffix(idx, target, target_suffix, target_nibbles, target_tag)
    }

    /// Single-pass binary search for `.lidx` point lookups (zero-allocation search and ordinary
    /// compressed value decoding) that proves strict interior absence
    /// (`key_at(0) < target < key_at(n - 1)`) directly from the binary-search insertion point
    /// `0 < lo < n` without reconstructing `key_at(0)` or `key_at(n - 1)`.
    #[inline]
    pub fn lookup_lidx_with<R>(&self, target: &DbKey, f: impl FnOnce(&[u8]) -> R) -> LeafLookup<R> {
        debug_assert!(self.is_data());
        let n = self.len();
        if n == 0 {
            return LeafLookup::BoundaryMiss;
        }
        if let Some(col) = self.columnar {
            if target.tag != KeyTag::FlatStorage || target.path.len() != 128 {
                if n >= 2
                    && self.cmp_key_at(0, target) == Ordering::Less
                    && self.cmp_key_at(n - 1, target) == Ordering::Greater
                {
                    return LeafLookup::InteriorMiss;
                }
                return LeafLookup::BoundaryMiss;
            }
            let p_bytes = (self.header.prefix_nibbles as usize) >> 1;
            let b = &self.page.0;
            let target_bytes = target.path.packed_bytes();
            if b[ORDINARY_HEADER_LEN..ORDINARY_HEADER_LEN + p_bytes] != target_bytes[..p_bytes] {
                return LeafLookup::BoundaryMiss;
            }
            let target_suffix = &target_bytes[p_bytes..64];
            let ks = col.keys_start as usize;
            let stride = col.key_stride as usize;
            let mut lo = 0usize;
            let mut hi = n;
            if stride >= 8 {
                let target_w0 = load_be_u64(target_suffix);
                let target_tail = &target_suffix[8..];
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    let kw0 = load_be_u64(&b[k_off..k_off + 8]);
                    if kw0 < target_w0 {
                        lo = mid + 1;
                    } else if kw0 > target_w0 {
                        hi = mid;
                    } else {
                        match b[k_off + 8..k_off + stride].cmp(target_tail) {
                            Ordering::Less => lo = mid + 1,
                            Ordering::Greater => hi = mid,
                            Ordering::Equal => {
                                let mut buf = [0u8; 40];
                                let len = self.decode_col_value_into(col, mid, &mut buf);
                                return LeafLookup::Found(f(&buf[..len]));
                            }
                        }
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    match fast_cmp_equal_len_bytes(&b[k_off..k_off + stride], target_suffix) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => {
                            let mut buf = [0u8; 40];
                            let len = self.decode_col_value_into(col, mid, &mut buf);
                            return LeafLookup::Found(f(&buf[..len]));
                        }
                    }
                }
            }
            return if lo > 0 && lo < n {
                LeafLookup::InteriorMiss
            } else {
                LeafLookup::BoundaryMiss
            };
        }
        if self.cmp_prefix_against_target(target) != Ordering::Equal {
            return LeafLookup::BoundaryMiss;
        }
        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        if self.header.kind == PageKind::DataV5 {
            if self.owner_count == 0 {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    match self.cmp_entry_suffix_v5_no_dict(
                        mid,
                        p,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => {
                            return LeafLookup::Found(self.with_value_at(mid, f));
                        }
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    match self.cmp_entry_suffix_v5_with_dict(
                        mid,
                        p,
                        target,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) {
                        Ordering::Less => lo = mid + 1,
                        Ordering::Greater => hi = mid,
                        Ordering::Equal => {
                            return LeafLookup::Found(self.with_value_at(mid, f));
                        }
                    }
                }
            }
            return if lo > 0 && lo < n {
                LeafLookup::InteriorMiss
            } else {
                LeafLookup::BoundaryMiss
            };
        }

        let b = &self.page.0;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (cell_offset, _, entry_nibbles, entry_tag) = self.slot_raw(mid);
            let entry_bytes_len = entry_nibbles.div_ceil(2);
            let entry_suffix = &b[cell_offset..cell_offset + entry_bytes_len];
            match cmp_packed_nibbles(entry_suffix, entry_nibbles, target_suffix, target_nibbles)
                .then_with(|| entry_tag.cmp(&target_tag))
            {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return LeafLookup::Found(f(self.value_at(mid))),
            }
        }
        if lo > 0 && lo < n {
            LeafLookup::InteriorMiss
        } else {
            LeafLookup::BoundaryMiss
        }
    }
    /// Binary search for exact key in a v1–v4 `DataPage` using raw packed-byte suffix comparisons.
    pub fn get(&self, target: &DbKey) -> Option<&'a [u8]> {
        debug_assert_eq!(self.header.kind, PageKind::Data);
        let n = self.len();
        if n == 0 {
            return None;
        }
        if self.cmp_prefix_against_target(target) != Ordering::Equal {
            return None;
        }

        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.cmp_entry_suffix(mid, target, target_suffix, target_nibbles, target_tag) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(self.value_at(mid)),
            }
        }
        None
    }

    /// Contiguous fixed-stride binary search on a Format v6 Columnar Single-Owner Storage Leaf
    /// over `[start, n)` for `lower_bound` (`is_upper = false`) or `upper_bound_from` (`is_upper = true`).
    #[inline]
    fn col_bound_from(
        &self,
        col: ColumnarMeta,
        start: usize,
        target: &DbKey,
        is_upper: bool,
    ) -> usize {
        let n = self.header.entry_count as usize;
        let start = start.min(n);
        if start >= n {
            return n;
        }
        match self.cmp_prefix_against_target(target) {
            Ordering::Greater => return start,
            Ordering::Less => return n,
            Ordering::Equal => {}
        }
        let p_nibbles = self.header.prefix_nibbles as usize;
        let p_bytes = p_nibbles >> 1;
        let ks = col.keys_start as usize;
        let stride = col.key_stride as usize;
        let b = &self.page.0;
        let mut lo = start;
        let mut hi = n;

        if target.path.len() == 128 {
            let target_suffix = &target.path.packed_bytes()[p_bytes..64];
            let advance_on_eq = if is_upper {
                (target.tag as u8) >= (KeyTag::FlatStorage as u8)
            } else {
                (target.tag as u8) > (KeyTag::FlatStorage as u8)
            };
            if stride >= 8 {
                let target_w0 = u64::from_be_bytes(target_suffix[0..8].try_into().unwrap());
                let target_tail = &target_suffix[8..];
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    let kw0 = u64::from_be_bytes(b[k_off..k_off + 8].try_into().unwrap());
                    let ord = if kw0 != target_w0 {
                        kw0.cmp(&target_w0)
                    } else {
                        b[k_off + 8..k_off + stride].cmp(target_tail)
                    };
                    if ord == Ordering::Less || (advance_on_eq && ord == Ordering::Equal) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let k_off = ks + mid * stride;
                    let ord = b[k_off..k_off + stride].cmp(target_suffix);
                    if ord == Ordering::Less || (advance_on_eq && ord == Ordering::Equal) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            return lo;
        }

        // `target.path.len() < 128`: every entry has 128 nibbles, so equal common prefix implies
        // `entry > target` for BOTH `lower_bound` and `upper_bound_from`.
        let rem_nibbles = target.path.len() - p_nibbles;
        if rem_nibbles == 0 {
            return start;
        }
        let target_suffix = &target.path.packed_bytes()[p_bytes..];
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let k_off = ks + mid * stride;
            if cmp_packed_nibbles_common(&b[k_off..k_off + stride], target_suffix, rem_nibbles)
                == Ordering::Less
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Raw packed-byte binary search returning the smallest directory index `0..=len()` whose
    /// key is `>= target` (zero `NibblePath` allocations during range scans; supports `Data` & `DataV5`!).
    pub fn lower_bound(&self, target: &DbKey) -> usize {
        if let Some(col) = self.columnar {
            return self.col_bound_from(col, 0, target, false);
        }
        let n = self.len();
        if n == 0 {
            return 0;
        }
        match self.cmp_prefix_against_target(target) {
            Ordering::Greater => return 0,
            Ordering::Less => return n,
            Ordering::Equal => {}
        }

        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        if self.header.kind == PageKind::DataV5 {
            if self.owner_count == 0 {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if self.cmp_entry_suffix_v5_no_dict(
                        mid,
                        p,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) == Ordering::Less
                    {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if self.cmp_entry_suffix_v5_with_dict(
                        mid,
                        p,
                        target,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) == Ordering::Less
                    {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            return lo;
        }

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_entry_suffix(mid, target, target_suffix, target_nibbles, target_tag)
                == Ordering::Less
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Raw packed-byte binary search over `start..len()` returning the smallest directory index
    /// whose key is strictly `> target` (exclusive upper bound for inclusive `[lo, hi]` scans).
    /// Eliminates per-row `key_at(i)` + `k > hi` comparisons across range scans!
    pub fn upper_bound_from(&self, start: usize, target: &DbKey) -> usize {
        if let Some(col) = self.columnar {
            return self.col_bound_from(col, start, target, true);
        }
        let n = self.len();
        let start = start.min(n);
        if start >= n {
            return n;
        }
        match self.cmp_prefix_against_target(target) {
            Ordering::Greater => return start,
            Ordering::Less => return n,
            Ordering::Equal => {}
        }

        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = start;
        let mut hi = n;
        if self.header.kind == PageKind::DataV5 {
            if self.owner_count == 0 {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if self.cmp_entry_suffix_v5_no_dict(
                        mid,
                        p,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) != Ordering::Greater
                    {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if self.cmp_entry_suffix_v5_with_dict(
                        mid,
                        p,
                        target,
                        target_suffix,
                        target_nibbles,
                        target_tag,
                    ) != Ordering::Greater
                    {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            return lo;
        }

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_entry_suffix(mid, target, target_suffix, target_nibbles, target_tag)
                != Ordering::Greater
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Milestone 47: Zero-staging-buffer `FlatStorage` row decoder at directory index `idx`.
    ///
    /// - Returns `Ok(None)` immediately for non-`FlatStorage` entries (zero key/value decode).
    /// - Validates canonical `FlatStorageRow` encoding even when `storage_generation != expected_gen`
    ///   (preserving strict Byzantine corruption detection), then skips slot-key extraction on
    ///   generation mismatch.
    /// - On `DataV5`, decodes `(storage_generation, U256)` straight from the compressed cell (zero
    ///   `[u8; 96]` stack staging buffer) and extracts only the 32-byte `SlotHash` directly into a
    ///   64-nibble `NibblePath` (zero 64-byte full `DbKey` reconstruction or `.slice(64, 128)`!).
    #[inline]
    pub fn decode_flat_storage_at(
        &self,
        idx: usize,
        expected_gen: u64,
    ) -> Result<Option<(NibblePath, U256)>, CodecError> {
        debug_assert!(idx < self.len());
        if let Some(col) = self.columnar {
            if col.storage_gen != expected_gen {
                return Ok(None);
            }
            let b = &self.page.0;
            let mut u = [0u8; 32];
            if col.val_stride > 0 {
                let vs = col.val_stride as usize;
                let v_off = self.header.hi as usize + idx * vs;
                u[32 - vs..].copy_from_slice(&b[v_off..v_off + vs]);
            } else {
                let (v_off, m) = self.col_var_val_offset_and_meta(col, idx);
                if (m & COL_VAL_META_TZ_FLAG) == 0 {
                    let vlen = m as usize;
                    u[32 - vlen..].copy_from_slice(&b[v_off..v_off + vlen]);
                } else {
                    let body_len = (m & 0x3f) as usize;
                    let tz = b[v_off] as usize;
                    let total = body_len + tz;
                    u[32 - total..32 - tz].copy_from_slice(&b[v_off + 1..v_off + 1 + body_len]);
                }
            }
            let slot_p_bytes = ((self.header.prefix_nibbles as usize) >> 1) - 32;
            let k_off = col.keys_start as usize + idx * (col.key_stride as usize);
            let mut slot_bytes = [0u8; 32];
            if slot_p_bytes > 0 {
                slot_bytes[..slot_p_bytes].copy_from_slice(
                    &b[ORDINARY_HEADER_LEN + 32..ORDINARY_HEADER_LEN + 32 + slot_p_bytes],
                );
            }
            slot_bytes[slot_p_bytes..].copy_from_slice(&b[k_off..k_off + col.key_stride as usize]);
            return Ok(Some((NibblePath::from_h256(&H256(slot_bytes)), U256(u))));
        }
        if self.header.kind == PageKind::Data {
            if self.entry_tag(idx) != KeyTag::FlatStorage {
                return Ok(None);
            }
            let row = FlatStorageRow::decode(self.value_at(idx))?;
            if row.storage_generation != expected_gen {
                return Ok(None);
            }
            let k = self.key_at(idx);
            return Ok(Some((k.path.slice(64, 128), row.value)));
        }
        if self.header.kind != PageKind::DataV5 {
            return Ok(None);
        }

        let b = &self.page.0;
        let (cell_offset, cell_bytes, _aux_byte, meta) = self.slot_v5_raw(idx);
        let Ok(tag) = KeyTag::try_from(meta & 0x07) else {
            return Ok(None);
        };
        if tag != KeyTag::FlatStorage {
            return Ok(None);
        }

        let has_owner_dict = (meta & DATA_V5_FLAG_OWNER_DICT) != 0;
        let prefix_len = self.prefix.len();
        let key_cell_bytes = if has_owner_dict {
            32
        } else {
            (128 - prefix_len).div_ceil(2)
        };
        if key_cell_bytes > cell_bytes {
            return Err(CodecError::Truncated {
                expected: key_cell_bytes,
                actual: cell_bytes,
            });
        }
        let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];

        let val_u256 = if (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0 {
            let gen_default = (meta & DATA_V5_FLAG_GEN_DEFAULT_1) != 0;
            let gen_varint = (meta & DATA_V5_FLAG_GEN_VARINT) != 0;
            if gen_default && gen_varint {
                return Err(CodecError::Truncated {
                    expected: 8,
                    actual: raw_val.len(),
                });
            }
            let (sgen, rest) = if gen_default {
                (1u64, raw_val)
            } else {
                let (g, consumed) = decode_varint_u64(raw_val).ok_or(CodecError::Truncated {
                    expected: 1,
                    actual: raw_val.len(),
                })?;
                if g == 1 {
                    return Err(CodecError::Truncated {
                        expected: 8,
                        actual: 0,
                    });
                }
                (g, &raw_val[consumed..])
            };

            if (meta & DATA_V5_FLAG_VAL_TZ) != 0 {
                if rest.len() < 2 {
                    return Err(CodecError::Truncated {
                        expected: 2,
                        actual: rest.len(),
                    });
                }
                let tz = rest[0] as usize;
                let body = &rest[1..];
                if tz < 2 || body.is_empty() || body[body.len() - 1] == 0 {
                    return Err(CodecError::ZeroStorageValue);
                }
                let total_len = body.len() + tz;
                if total_len > 32 {
                    return Err(CodecError::StorageValueTooLong(total_len));
                }
                if body[0] == 0 {
                    return Err(CodecError::LeadingZero);
                }
                if sgen != expected_gen {
                    return Ok(None);
                }
                let mut u = [0u8; 32];
                u[32 - total_len..32 - tz].copy_from_slice(body);
                U256(u)
            } else {
                if rest.is_empty() {
                    return Err(CodecError::ZeroStorageValue);
                }
                if rest.len() > 32 {
                    return Err(CodecError::StorageValueTooLong(rest.len()));
                }
                if rest[0] == 0 {
                    return Err(CodecError::LeadingZero);
                }
                if sgen != expected_gen {
                    return Ok(None);
                }
                let mut u = [0u8; 32];
                u[32 - rest.len()..].copy_from_slice(rest);
                U256(u)
            }
        } else {
            let row = FlatStorageRow::decode(raw_val)?;
            if row.storage_generation != expected_gen {
                return Ok(None);
            }
            row.value
        };

        let slot_path = if has_owner_dict {
            let mut slot_bytes = [0u8; 32];
            slot_bytes.copy_from_slice(&b[cell_offset..cell_offset + 32]);
            NibblePath::from_h256(&H256(slot_bytes))
        } else if (prefix_len & 1) == 0 {
            if prefix_len == 64 {
                let mut slot_bytes = [0u8; 32];
                slot_bytes.copy_from_slice(&b[cell_offset..cell_offset + 32]);
                NibblePath::from_h256(&H256(slot_bytes))
            } else if prefix_len > 64 {
                let slot_p_bytes = (prefix_len - 64) >> 1;
                let mut slot_bytes = [0u8; 32];
                slot_bytes[..slot_p_bytes]
                    .copy_from_slice(&self.prefix.packed_bytes()[32..32 + slot_p_bytes]);
                slot_bytes[slot_p_bytes..]
                    .copy_from_slice(&b[cell_offset..cell_offset + (32 - slot_p_bytes)]);
                NibblePath::from_h256(&H256(slot_bytes))
            } else {
                let acct_rem_bytes = 32 - (prefix_len >> 1);
                let mut slot_bytes = [0u8; 32];
                slot_bytes.copy_from_slice(
                    &b[cell_offset + acct_rem_bytes..cell_offset + acct_rem_bytes + 32],
                );
                NibblePath::from_h256(&H256(slot_bytes))
            }
        } else {
            self.key_at(idx).path.slice(64, 128)
        };

        Ok(Some((slot_path, val_u256)))
    }

    /// Zero-staging sequential `FlatStorage` range decoder over `[start_idx, end_idx)` matching
    /// `expected_gen`. On Format v6 columnar variable-width leaves, initializes the value offset
    /// ONCE at `start_idx` and advances sequentially in O(1)/entry (eliminating repeated checkpoint
    /// rescans across sequential bucket scans and prewarming!). Return `false` from `on_slot` to
    /// stop early.
    #[inline]
    pub fn for_each_flat_storage_in_range(
        &self,
        start_idx: usize,
        end_idx: usize,
        expected_gen: u64,
        mut on_slot: impl FnMut(NibblePath, U256) -> bool,
    ) -> Result<(), CodecError> {
        let end = end_idx.min(self.len());
        if start_idx >= end {
            return Ok(());
        }
        if let Some(col) = self.columnar {
            if col.storage_gen != expected_gen {
                return Ok(());
            }
            let b = &self.page.0;
            let n = self.header.entry_count as usize;
            let ks = col.keys_start as usize;
            let stride = col.key_stride as usize;
            let slot_p_bytes = ((self.header.prefix_nibbles as usize) >> 1) - 32;
            let mut slot_bytes = [0u8; 32];
            if slot_p_bytes > 0 {
                slot_bytes[..slot_p_bytes].copy_from_slice(
                    &b[ORDINARY_HEADER_LEN + 32..ORDINARY_HEADER_LEN + 32 + slot_p_bytes],
                );
            }
            if col.val_stride > 0 {
                let vs = col.val_stride as usize;
                let mut v_off = self.header.hi as usize + start_idx * vs;
                let mut k_off = ks + start_idx * stride;
                for _ in start_idx..end {
                    let mut u = [0u8; 32];
                    u[32 - vs..].copy_from_slice(&b[v_off..v_off + vs]);
                    slot_bytes[slot_p_bytes..].copy_from_slice(&b[k_off..k_off + stride]);
                    v_off += vs;
                    k_off += stride;
                    if !on_slot(NibblePath::from_h256(&H256(slot_bytes)), U256(u)) {
                        break;
                    }
                }
            } else {
                let meta_start = ks + n * stride;
                let (mut v_off, _) = self.col_var_val_offset_and_meta(col, start_idx);
                let mut k_off = ks + start_idx * stride;
                for i in start_idx..end {
                    let m = b[meta_start + i];
                    let mut u = [0u8; 32];
                    if (m & COL_VAL_META_TZ_FLAG) == 0 {
                        let vlen = m as usize;
                        u[32 - vlen..].copy_from_slice(&b[v_off..v_off + vlen]);
                        v_off += vlen;
                    } else {
                        let body_len = (m & 0x3f) as usize;
                        let tz = b[v_off] as usize;
                        let total = body_len + tz;
                        u[32 - total..32 - tz].copy_from_slice(&b[v_off + 1..v_off + 1 + body_len]);
                        v_off += 1 + body_len;
                    }
                    slot_bytes[slot_p_bytes..].copy_from_slice(&b[k_off..k_off + stride]);
                    k_off += stride;
                    if !on_slot(NibblePath::from_h256(&H256(slot_bytes)), U256(u)) {
                        break;
                    }
                }
            }
            return Ok(());
        }
        for i in start_idx..end {
            if let Some((slot_path, val)) = self.decode_flat_storage_at(i, expected_gen)?
                && !on_slot(slot_path, val)
            {
                break;
            }
        }
        Ok(())
    }

    /// Route a key through a `BranchPage` / `BranchV3`, returning child slot index `0..=len()`.
    pub fn child_index(&self, target: &DbKey) -> usize {
        debug_assert!(self.is_branch());
        let n = self.len();
        if n == 0 {
            return 0;
        }
        match self.cmp_prefix_against_target(target) {
            Ordering::Greater => return 0,
            Ordering::Less => return n,
            Ordering::Equal => {}
        }
        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_entry_suffix(mid, target, target_suffix, target_nibbles, target_tag)
                != Ordering::Greater
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Fast 1-byte `KeyTag` lookup for directory slot `idx` without decoding `NibblePath`.
    #[inline]
    pub fn entry_tag(&self, idx: usize) -> KeyTag {
        if self.columnar.is_some() {
            return KeyTag::FlatStorage;
        }
        if self.header.kind == PageKind::DataV5 {
            let meta = self.page.0[self.dir_start + idx * DATA_V5_SLOT_BYTES + 3];
            return KeyTag::try_from(meta & 0x07).expect("validated DataV5 tag");
        }
        let (_, _, _, tag_byte) = self.slot_raw(idx);
        KeyTag::try_from(tag_byte).expect("validated page tag")
    }

    /// Return all child `PageRef`s of a `BranchPage` whose key interval overlaps `[lo, hi]` using
    /// O(log n) packed-byte binary search.
    pub fn overlapping_children(&self, lo: &DbKey, hi: &DbKey) -> Vec<PageRef> {
        let i_lo = self.child_index(lo);
        let i_hi = self.child_index(hi);
        let mut out = Vec::with_capacity(i_hi - i_lo + 1);
        for idx in i_lo..=i_hi {
            if idx == 0 {
                out.push(self.header.aux_ref);
            } else {
                out.push(self.child_ref_at(idx - 1));
            }
        }
        out
    }

    /// Return ONLY child `(PageRef, child_lo, child_hi)` subtrees overlapping `[lo, hi]` that can
    /// mathematically contain at least one `KeyTag::FlatAccount` key.
    pub fn overlapping_account_children(
        &self,
        lo: &DbKey,
        hi: &DbKey,
        parent_lo: Option<&DbKey>,
        parent_hi: Option<&DbKey>,
    ) -> Vec<(PageRef, Option<DbKey>, Option<DbKey>)> {
        let n = self.len();
        let i_lo = self.child_index(lo);
        let i_hi = self.child_index(hi);
        let mut out = Vec::with_capacity((i_hi - i_lo + 1).min(8));
        let mut prev_sep = if i_lo == 0 {
            parent_lo.copied()
        } else {
            Some(self.entry(i_lo - 1).0)
        };
        for idx in i_lo..=i_hi {
            let next_sep = if idx < n {
                Some(self.entry(idx).0)
            } else {
                parent_hi.copied()
            };
            if interval_can_contain_flat_account(prev_sep.as_ref(), next_sep.as_ref()) {
                let child = if idx == 0 {
                    self.header.aux_ref
                } else {
                    self.child_ref_at(idx - 1)
                };
                out.push((child, prev_sep, next_sep));
            }
            prev_sep = next_sep;
        }
        out
    }

    /// Route a key through a `BranchPage` / `BranchV3`: descend through last fence `<= key`, else `aux_ref`.
    /// Binary search for the child slot index `0..=len` and `PageRef` routing `target` in a branch page.
    #[inline]
    pub fn child_index_and_ref_for(&self, target: &DbKey) -> (usize, PageRef) {
        debug_assert!(self.is_branch());
        let n = self.len();
        if n == 0 {
            return (0, self.header.aux_ref);
        }
        match self.cmp_prefix_against_target(target) {
            Ordering::Greater => return (0, self.header.aux_ref),
            Ordering::Less => return (n, self.child_ref_at(n - 1)),
            Ordering::Equal => {}
        }

        let p = self.prefix.len();
        let target_nibbles = target.path.len() - p;
        let target_tag = target.tag as u8;
        let sliced_buf: NibblePath;
        let target_suffix: &[u8] = if (p & 1) == 0 {
            &target.path.packed_bytes()[p / 2..]
        } else {
            sliced_buf = target.path.slice(p, target.path.len());
            sliced_buf.packed_bytes()
        };

        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_entry_suffix(mid, target, target_suffix, target_nibbles, target_tag)
                != Ordering::Greater
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            (0, self.header.aux_ref)
        } else {
            (lo, self.child_ref_at(lo - 1))
        }
    }

    pub fn child_for(&self, target: &DbKey) -> PageRef {
        self.child_index_and_ref_for(target).1
    }

    /// Build a compact L1-cache-resident `ParsedBranch` index for pinned upper-tree routing
    /// (supports BOTH Format v1/v2 `Branch` and Format v3 compact `BranchV3`!).
    pub fn to_parsed_branch(&self) -> Option<ParsedBranch> {
        if !self.is_branch() {
            return None;
        }
        let compact_v3 = self.header.kind == PageKind::BranchV3;
        let n = self.len();
        let b = &self.page.0;
        let mut fast_keys = Vec::with_capacity(n);
        let mut children = Vec::with_capacity(n);
        for idx in 0..n {
            let (cell_offset, cell_bytes, suffix_nibbles, _) = self.slot_raw(idx);
            let suffix_bytes = suffix_nibbles.div_ceil(2);
            fast_keys.push(pack_first_u64_be(
                &b[cell_offset..cell_offset + suffix_bytes],
            ));
            let raw_ref = &b[cell_offset + suffix_bytes..cell_offset + cell_bytes];
            children.push(if compact_v3 {
                PageRef::decode_48(raw_ref)
            } else {
                PageRef::decode(raw_ref)
            });
        }
        let has_hints = n >= BRANCH_HINT_COUNT * 2;
        let mut hints = [0u64; BRANCH_HINT_COUNT];
        let mut hint_idx = [0u16; BRANCH_HINT_COUNT];
        if has_hints {
            for i in 0..BRANCH_HINT_COUNT {
                let pos = ((i + 1) * n) / (BRANCH_HINT_COUNT + 1);
                hint_idx[i] = pos as u16;
                hints[i] = fast_keys[pos];
            }
        }
        Some(ParsedBranch {
            own_ref: self.header.own_ref,
            tree_level: self.header.tree_level,
            leftmost: self.header.aux_ref,
            prefix: self.prefix,
            dir_start: self.dir_start,
            compact_v3,
            has_hints,
            hints,
            hint_idx,
            fast_keys: fast_keys.into_boxed_slice(),
            children: children.into_boxed_slice(),
        })
    }

    /// Convert a `DataV5` `StateMerkleAnchor` carrying `DATA_V5_FLAG_ANCHOR_LOCAL_REFS` (`ctag = 5`)
    /// into internal `CowTx` staging format (`ctag = 6`: `[6][key: 32B][leaf_hash: 32B]`) with
    /// ZERO `FlatAccountRow` decodes, ZERO RLP encodes, and ZERO Keccak-256!
    fn stage_v5_local_ref_anchor(&self, raw: &[u8]) -> Vec<u8> {
        let (_, children_off) =
            parse_split16_v4_header(raw).expect("validated DataV5 local-ref anchor header");
        let mut out = Vec::with_capacity(raw.len() + 256);
        out.extend_from_slice(&raw[..children_off]);
        let mut pos = children_off;
        for _ in 0..16 {
            let ctag = raw[pos];
            match ctag {
                0 => {
                    out.push(0);
                    pos += 1;
                }
                1 | 2 | 4 => {
                    out.extend_from_slice(&raw[pos..pos + 33]);
                    pos += 33;
                }
                3 => {
                    let clen = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    let end = pos + 3 + clen;
                    out.extend_from_slice(&raw[pos..end]);
                    pos = end;
                }
                SPLIT16_CTAG_LOCAL_SINGLETON => {
                    let slot_idx = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
                    let hash_slice = &raw[pos + 3..pos + 35];
                    pos += 35;
                    let target_key = self.key_at(slot_idx);
                    out.push(SPLIT16_CTAG_STAGING_SINGLETON);
                    out.extend_from_slice(&target_key.path.packed_bytes()[..32]);
                    out.extend_from_slice(hash_slice);
                }
                _ => unreachable!("validated DataV5 local-ref anchor ctag"),
            }
        }
        out
    }

    /// Return all `(DbKey, Vec<u8>)` entries for `CowTx::ensure_dirty`, preserving unmodified
    /// `DataV5` `ctag = 5` page-local singleton refs as internal `ctag = 6` staging refs (so
    /// untouched co-located anchors on a dirty page re-encode with ZERO `FlatAccountRow` decode,
    /// ZERO RLP encode, and ZERO Keccak-256!). Returns `(entries, has_staging_refs)`.
    pub(crate) fn to_data_entries_cow(&self) -> (Vec<(DbKey, Vec<u8>)>, bool) {
        debug_assert!(self.is_data());
        if self.columnar.is_some() || self.header.kind != PageKind::DataV5 {
            return (self.to_data_entries(), false);
        }
        let n = self.len();
        let b = &self.page.0;
        let mut out = Vec::with_capacity(n);
        let mut any_staged = false;
        for i in 0..n {
            let (cell_offset, cell_bytes, aux_byte, meta) = self.slot_v5_raw(i);
            let has_gen_flag = (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
            if !has_gen_flag && (meta & DATA_V5_FLAG_ANCHOR_LOCAL_REFS) != 0 {
                let key_cell_bytes = (aux_byte as usize).div_ceil(2);
                let raw_val = &b[cell_offset + key_cell_bytes..cell_offset + cell_bytes];
                out.push((self.key_at(i), self.stage_v5_local_ref_anchor(raw_val)));
                any_staged = true;
            } else {
                out.push((self.key_at(i), self.value_cow(i).into_owned()));
            }
        }
        (out, any_staged)
    }

    /// Return all `(DbKey, Vec<u8>)` entries (for CoW scratch loading; supports `Data` & `DataV5`).
    pub fn to_data_entries(&self) -> Vec<(DbKey, Vec<u8>)> {
        debug_assert!(self.is_data());
        if let Some(col) = self.columnar {
            // Single sequential forward pass over keys + values (zero per-entry checkpoint scans!).
            let n = self.header.entry_count as usize;
            let b = &self.page.0;
            let p_bytes = (self.header.prefix_nibbles as usize) >> 1;
            let stride = col.key_stride as usize;
            let ks = col.keys_start as usize;
            let sgen_bytes = col.storage_gen.to_le_bytes();
            let mut key_buf = [0u8; 64];
            key_buf[..p_bytes]
                .copy_from_slice(&b[ORDINARY_HEADER_LEN..ORDINARY_HEADER_LEN + p_bytes]);
            let mut out = Vec::with_capacity(n);
            let mut v_pos = self.header.hi as usize;
            if col.val_stride > 0 {
                let vs = col.val_stride as usize;
                for i in 0..n {
                    let k_off = ks + i * stride;
                    key_buf[p_bytes..64].copy_from_slice(&b[k_off..k_off + stride]);
                    let mut val = Vec::with_capacity(8 + vs);
                    val.extend_from_slice(&sgen_bytes);
                    val.extend_from_slice(&b[v_pos..v_pos + vs]);
                    v_pos += vs;
                    out.push((
                        DbKey {
                            path: NibblePath::from_bytes_64(key_buf),
                            tag: KeyTag::FlatStorage,
                        },
                        val,
                    ));
                }
            } else {
                let meta_start = ks + n * stride;
                for i in 0..n {
                    let k_off = ks + i * stride;
                    key_buf[p_bytes..64].copy_from_slice(&b[k_off..k_off + stride]);
                    let m = b[meta_start + i];
                    let val = if (m & COL_VAL_META_TZ_FLAG) == 0 {
                        let vlen = m as usize;
                        let mut v = Vec::with_capacity(8 + vlen);
                        v.extend_from_slice(&sgen_bytes);
                        v.extend_from_slice(&b[v_pos..v_pos + vlen]);
                        v_pos += vlen;
                        v
                    } else {
                        let body_len = (m & 0x3f) as usize;
                        let tz = b[v_pos] as usize;
                        let mut v = Vec::with_capacity(8 + body_len + tz);
                        v.extend_from_slice(&sgen_bytes);
                        v.extend_from_slice(&b[v_pos + 1..v_pos + 1 + body_len]);
                        v.resize(8 + body_len + tz, 0);
                        v_pos += 1 + body_len;
                        v
                    };
                    out.push((
                        DbKey {
                            path: NibblePath::from_bytes_64(key_buf),
                            tag: KeyTag::FlatStorage,
                        },
                        val,
                    ));
                }
            }
            return out;
        }
        (0..self.len())
            .map(|i| (self.key_at(i), self.value_cow(i).into_owned()))
            .collect()
    }

    /// Return all `(DbKey, PageRef)` entries (for CoW scratch loading; supports `Branch` & `BranchV3`).
    pub fn to_branch_entries(&self) -> Vec<(DbKey, PageRef)> {
        debug_assert!(self.is_branch());
        (0..self.len())
            .map(|i| (self.entry(i).0, self.child_ref_at(i)))
            .collect()
    }

    /// Occupied bytes (header + prefix + directory + cells) for fill-factor reporting.
    pub fn occupied_bytes(&self) -> usize {
        self.header.lo as usize + (PAGE_SIZE - self.header.hi as usize)
    }
}

/// 24-byte free/quarantined extent stored in `FreeListPage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeExtent {
    pub first_id: PageId,
    pub page_count: u64,
    pub death_generation: u64,
}

impl FreeExtent {
    #[inline]
    pub fn end_id(&self) -> Option<PageId> {
        self.first_id.checked_add(self.page_count)
    }
}

/// Decoded `FreeListPage` per ARCHITECTURE.md §2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FreeListPage {
    pub own_ref: PageRef,
    pub next_page: PageRef,
    pub extents: Vec<FreeExtent>,
}

impl FreeListPage {
    pub fn encode(&self) -> Result<AlignedPage, PageError> {
        if self.own_ref.id < 2 {
            return Err(PageError::InvalidPageRef(self.own_ref));
        }
        if self.extents.len() > MAX_EXTENTS_PER_PAGE {
            return Err(PageError::PageOverflow {
                needed: ORDINARY_HEADER_LEN + self.extents.len() * EXTENT_BYTES,
            });
        }
        let mut prev_end = 0u64;
        for (i, ext) in self.extents.iter().enumerate() {
            let end = ext.end_id().ok_or(PageError::InvalidFreeExtent(i))?;
            if ext.first_id < 2 || ext.page_count == 0 {
                return Err(PageError::InvalidFreeExtent(i));
            }
            if i > 0 && ext.first_id < prev_end {
                return Err(PageError::FreeExtentsOutOfOrder(i));
            }
            prev_end = end;
        }

        let mut page = AlignedPage::zeroed();
        let b = &mut page.0;
        for (i, ext) in self.extents.iter().enumerate() {
            let off = ORDINARY_HEADER_LEN + i * EXTENT_BYTES;
            b[off..off + 8].copy_from_slice(&ext.first_id.to_le_bytes());
            b[off + 8..off + 16].copy_from_slice(&ext.page_count.to_le_bytes());
            b[off + 16..off + 24].copy_from_slice(&ext.death_generation.to_le_bytes());
        }
        let lo = (ORDINARY_HEADER_LEN + self.extents.len() * EXTENT_BYTES) as u16;
        let header = OrdinaryHeader {
            kind: PageKind::FreeList,
            tree_level: 0,
            prefix_nibbles: 0,
            entry_count: self.extents.len() as u16,
            lo,
            hi: PAGE_SIZE as u16,
            own_ref: self.own_ref,
            aux_ref: self.next_page,
        };
        header.write_to(&mut page);
        Ok(page)
    }

    pub fn decode(
        page: &AlignedPage,
        expected_ref: Option<PageRef>,
        next_id: PageId,
    ) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_and_verify(page, expected_ref)?;
        if header.kind != PageKind::FreeList {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::FreeList,
                actual: header.kind,
            });
        }
        if header.tree_level != 0 {
            return Err(PageError::InvalidTreeLevel(header.tree_level));
        }
        if header.prefix_nibbles != 0 {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }
        let n = header.entry_count as usize;
        if n > MAX_EXTENTS_PER_PAGE {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: ORDINARY_HEADER_LEN + n * EXTENT_BYTES,
            });
        }
        let expected_lo = ORDINARY_HEADER_LEN + n * EXTENT_BYTES;
        if header.lo as usize != expected_lo || header.hi as usize != PAGE_SIZE {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo,
            });
        }
        if !header.aux_ref.is_null() {
            validate_ordinary_ref(header.aux_ref, next_id, header.own_ref.birth_generation)?;
        }

        let b = &page.0;
        if b[expected_lo..PAGE_SIZE].iter().any(|&x| x != 0) {
            return Err(PageError::NonZeroPadding);
        }

        let mut extents = Vec::with_capacity(n);
        let mut prev_end = 0u64;
        for i in 0..n {
            let off = ORDINARY_HEADER_LEN + i * EXTENT_BYTES;
            let first_id = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
            let page_count = u64::from_le_bytes(b[off + 8..off + 16].try_into().unwrap());
            let death_generation = u64::from_le_bytes(b[off + 16..off + 24].try_into().unwrap());
            let ext = FreeExtent {
                first_id,
                page_count,
                death_generation,
            };
            let end = ext.end_id().ok_or(PageError::InvalidFreeExtent(i))?;
            if first_id < 2 || page_count == 0 || end > next_id {
                return Err(PageError::InvalidFreeExtent(i));
            }
            if i > 0 && first_id < prev_end {
                return Err(PageError::FreeExtentsOutOfOrder(i));
            }
            prev_end = end;
            extents.push(ext);
        }

        Ok(Self {
            own_ref: header.own_ref,
            next_page: header.aux_ref,
            extents,
        })
    }
}

/// Fast 1-byte `PageKind` peek on an already-verified cached ordinary page.
#[inline]
pub fn page_kind_fast(page: &AlignedPage) -> Option<PageKind> {
    PageKind::try_from(page.0[4]).ok()
}

/// Extract the 1-byte (`0..=255`) Format v3 `FanOutPage` radix bucket for `key` (nibbles `0..2`).
/// Returns `None` iff `key.path.len() < 2`.
#[inline]
pub fn fanout_bucket_for_key(key: &DbKey) -> Option<u8> {
    if key.path.len() < 2 {
        None
    } else {
        Some(key.path.packed_bytes()[0])
    }
}

/// Compute the inclusive `[b_lo, b_hi]` `FanOutPage` bucket range overlapping `[lo, hi]` for
/// Format v3 range scans (handles short `path.len() < 2` bounds like `DbKey::min()` cleanly!).
#[inline]
pub fn fanout_bucket_bounds(lo: &DbKey, hi: &DbKey) -> (u8, u8) {
    let b_lo = match lo.path.len() {
        0 => 0u8,
        1 => lo.path.packed_bytes()[0] & 0xF0,
        _ => lo.path.packed_bytes()[0],
    };
    let b_hi = match hi.path.len() {
        0 => 255u8,
        1 => (hi.path.packed_bytes()[0] & 0xF0) | 0x0F,
        _ => hi.path.packed_bytes()[0],
    };
    (b_lo, b_hi)
}

/// Format v3 Paprika-inspired **256-way fixed 1-byte radix `FanOutPage`** (`PageKind::FanOut = 4`).
///
/// Layout (`4,096` bytes):
/// - `[0..64)`: `OrdinaryHeader` (`kind = FanOut`, `tree_level = max_child_level + 1` or `1`,
///   `prefix_nibbles = 0`, `entry_count = active_buckets`, `lo = 64`, `hi = 3392`, `crc32c`).
/// - `[64..3136)`: `256 × 12 B` packed `PageRef48` child table (`PageRef::NULL` = empty bucket).
/// - `[3136..3392)`: `256 × 1 B` `child_levels` table (`0` = `DataPage`, `k >= 1` = `BranchV3`).
/// - `[3392..4096)`: `704 B` reserved zeroed (strictly checked on decode).
///
/// Gives `O(1)` 1-byte root routing (zero binary search, zero separator comparisons) and partitions
/// Ethereum state into `256` independent CoW `BranchV3` subtrees!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FanOutPage {
    pub own_ref: PageRef,
    pub children: [PageRef; FANOUT_CHILDREN],
    pub child_levels: [u8; FANOUT_CHILDREN],
}

impl FanOutPage {
    /// Create an empty Format v3 root `FanOutPage` (`0` active buckets).
    pub fn empty(own_ref: PageRef) -> Self {
        Self {
            own_ref,
            children: [PageRef::NULL; FANOUT_CHILDREN],
            child_levels: [0u8; FANOUT_CHILDREN],
        }
    }

    #[inline]
    pub fn child(&self, bucket: u8) -> Option<(PageRef, u8)> {
        let r = self.children[bucket as usize];
        if r.is_null() {
            None
        } else {
            Some((r, self.child_levels[bucket as usize]))
        }
    }

    /// Computed `tree_level` (`max_active_child_level + 1`, or `1` when empty).
    #[inline]
    pub fn tree_level(&self) -> u8 {
        let mut max_child: Option<u8> = None;
        for i in 0..FANOUT_CHILDREN {
            if !self.children[i].is_null() {
                let lvl = self.child_levels[i];
                max_child = Some(max_child.map_or(lvl, |m| m.max(lvl)));
            }
        }
        max_child.map_or(1, |m| m.saturating_add(1))
    }

    /// Number of non-empty radix buckets (`0..=256`).
    #[inline]
    pub fn active_count(&self) -> u16 {
        let mut n = 0u16;
        for r in &self.children {
            if !r.is_null() {
                n += 1;
            }
        }
        n
    }

    pub fn encode(&self) -> Result<AlignedPage, PageError> {
        if self.own_ref.id < 2 {
            return Err(PageError::InvalidPageRef(self.own_ref));
        }
        let mut page = AlignedPage::zeroed();
        let b = &mut page.0;
        let mut active = 0u16;
        let mut max_child: Option<u8> = None;

        for i in 0..FANOUT_CHILDREN {
            let child = self.children[i];
            let lvl = self.child_levels[i];
            if child.is_null() {
                if lvl != 0 {
                    return Err(PageError::InvalidTreeLevel(lvl));
                }
                continue;
            }
            if child.id < 2 || child.birth_generation > self.own_ref.birth_generation {
                return Err(PageError::InvalidPageRef(child));
            }
            let off = FANOUT_REFS_OFFSET + i * PAGE_REF_48_BYTES;
            child.encode_48(&mut b[off..off + PAGE_REF_48_BYTES])?;
            b[FANOUT_LEVELS_OFFSET + i] = lvl;
            active += 1;
            max_child = Some(max_child.map_or(lvl, |m| m.max(lvl)));
        }

        let header = OrdinaryHeader {
            kind: PageKind::FanOut,
            tree_level: max_child.map_or(1, |m| m.saturating_add(1)),
            prefix_nibbles: 0,
            entry_count: active,
            lo: FANOUT_REFS_OFFSET as u16,
            hi: FANOUT_USED_BYTES as u16,
            own_ref: self.own_ref,
            aux_ref: PageRef::NULL,
        };
        header.write_to(&mut page);
        Ok(page)
    }

    pub fn decode(
        page: &AlignedPage,
        expected_ref: Option<PageRef>,
        max_next_id: Option<PageId>,
    ) -> Result<Self, PageError> {
        let view = FanOutPageView::decode(page, expected_ref, max_next_id)?;
        let mut children = [PageRef::NULL; FANOUT_CHILDREN];
        let mut child_levels = [0u8; FANOUT_CHILDREN];
        for (bucket, cref, lvl) in view.iter_non_null() {
            children[bucket as usize] = cref;
            child_levels[bucket as usize] = lvl;
        }
        Ok(Self {
            own_ref: view.header.own_ref,
            children,
            child_levels,
        })
    }
}

/// Zero-copy verified borrowed view over a Format v3 `FanOutPage`.
#[derive(Clone, Copy, Debug)]
pub struct FanOutPageView<'a> {
    pub header: OrdinaryHeader,
    page: &'a AlignedPage,
}

impl<'a> FanOutPageView<'a> {
    /// Decode and fully verify CRC32C, `own_ref`, reserved zero bytes, `entry_count`, and every
    /// non-null child `PageRef48` against `own_ref.birth_generation` & `max_next_id`.
    pub fn decode(
        page: &'a AlignedPage,
        expected_ref: Option<PageRef>,
        max_next_id: Option<PageId>,
    ) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_and_verify(page, expected_ref)?;
        if header.kind != PageKind::FanOut {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::FanOut,
                actual: header.kind,
            });
        }
        if header.tree_level == 0 {
            return Err(PageError::InvalidTreeLevel(0));
        }
        if header.prefix_nibbles != 0 {
            return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));
        }
        if !header.aux_ref.is_null() {
            return Err(PageError::InvalidPageRef(header.aux_ref));
        }
        if header.lo as usize != FANOUT_REFS_OFFSET || header.hi as usize != FANOUT_USED_BYTES {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: FANOUT_REFS_OFFSET,
            });
        }
        let b = &page.0;
        if b[FANOUT_USED_BYTES..PAGE_SIZE].iter().any(|&x| x != 0) {
            return Err(PageError::NonZeroPadding);
        }

        let mut active = 0u16;
        let mut max_child: Option<u8> = None;
        for i in 0..FANOUT_CHILDREN {
            let off = FANOUT_REFS_OFFSET + i * PAGE_REF_48_BYTES;
            let child = PageRef::decode_48(&b[off..off + PAGE_REF_48_BYTES]);
            let lvl = b[FANOUT_LEVELS_OFFSET + i];
            if child.is_null() {
                if lvl != 0 {
                    return Err(PageError::InvalidTreeLevel(lvl));
                }
                continue;
            }
            if child.id < 2 || child.birth_generation > header.own_ref.birth_generation {
                return Err(PageError::InvalidPageRef(child));
            }
            if let Some(next_id) = max_next_id
                && child.id >= next_id
            {
                return Err(PageError::PageRefOutOfBounds {
                    page_ref: child,
                    next_id,
                });
            }
            if lvl == u8::MAX {
                return Err(PageError::InvalidTreeLevel(lvl));
            }
            active += 1;
            max_child = Some(max_child.map_or(lvl, |m| m.max(lvl)));
        }
        if active != header.entry_count {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo: active as usize,
            });
        }
        let expected_tree_level = max_child.map_or(1, |m| m + 1);
        if header.tree_level != expected_tree_level {
            return Err(PageError::InvalidTreeLevel(header.tree_level));
        }
        Ok(Self { header, page })
    }

    /// O(1) view over an immutable cached `FanOutPage` already verified upon cache admission.
    #[inline]
    pub fn from_verified_cached_checked(
        page: &'a AlignedPage,
        expected_ref: PageRef,
    ) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_verified_fast(page, Some(expected_ref))?;
        if header.kind != PageKind::FanOut {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::FanOut,
                actual: header.kind,
            });
        }
        Ok(Self { header, page })
    }

    /// O(1) 1-byte radix lookup returning `Some((child_ref, child_tree_level))` for `first_byte`.
    #[inline]
    pub fn child(&self, first_byte: u8) -> Option<(PageRef, u8)> {
        let idx = first_byte as usize;
        let off = FANOUT_REFS_OFFSET + idx * PAGE_REF_48_BYTES;
        let child = PageRef::decode_48(&self.page.0[off..off + PAGE_REF_48_BYTES]);
        if child.is_null() {
            None
        } else {
            Some((child, self.page.0[FANOUT_LEVELS_OFFSET + idx]))
        }
    }

    /// Iterate all non-null `(bucket_byte, child_ref, child_tree_level)` entries in ascending order.
    pub fn iter_non_null(&self) -> impl Iterator<Item = (u8, PageRef, u8)> + '_ {
        (0..FANOUT_CHILDREN).filter_map(|i| {
            let b = i as u8;
            self.child(b).map(|(r, lvl)| (b, r, lvl))
        })
    }

    /// Clone into an owned mutable `FanOutPage` for CoW updates.
    pub fn to_owned_fanout(&self) -> FanOutPage {
        let mut children = [PageRef::NULL; FANOUT_CHILDREN];
        let mut child_levels = [0u8; FANOUT_CHILDREN];
        for (bucket, cref, lvl) in self.iter_non_null() {
            children[bucket as usize] = cref;
            child_levels[bucket as usize] = lvl;
        }
        FanOutPage {
            own_ref: self.header.own_ref,
            children,
            child_levels,
        }
    }
}

/// Pure-Rust bit-exact IEEE Castagnoli CRC32C (`0x82F63B78` reflected polynomial) used solely as
/// Kani's MIR stub for `crc32c::crc32c*` (which invokes x86 `__cpuid_count` inline asm / SSE4.2
/// intrinsics unsupported by CBMC). Uses pure GF(2) bit-level XORs (no 256-entry symbolic table
/// MUX) and is proven bit-for-bit identical to `crc32c` by unit test
/// `kani_crc32c_sw_matches_hardware_crc32c_bit_for_bit`.
#[cfg(any(kani, test))]
#[inline]
pub(crate) fn crc32c_append_sw(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    let mut i = 0usize;
    while i < data.len() {
        c ^= data[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0x82f6_3b78 & mask);
            bit += 1;
        }
        i += 1;
    }
    !c
}

#[cfg(any(kani, test))]
#[inline]
pub(crate) fn crc32c_sw(data: &[u8]) -> u32 {
    crc32c_append_sw(0, data)
}

#[cfg(test)]
mod local_singleton_unit_tests {
    use super::*;
    use crate::codec::{AccountState, FlatAccountRow, StorageAnchorLoc};
    use crate::key::{
        AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, NibblePath, U256, keccak256,
    };
    use crate::merkle_v2::{SubtreeSummary, combine_children};

    #[test]
    fn decode_state_anchor_at_zero_heap_verified_and_fail_closed() {
        let prefix = NibblePath::from_nibbles(&[0xa, 0xb, 0xc, 0xd, 0xe, 0xf]).unwrap();
        let anchor_key = DbKey::state_merkle_anchor(prefix).unwrap();
        let mut children: [SubtreeSummary; 16] = std::array::from_fn(|_| SubtreeSummary::Empty);
        let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        let mut acct_keys: Vec<AccountHash> = Vec::new();
        for nib in 0..10u8 {
            let mut key_bytes = [0u8; 32];
            key_bytes[0] = 0xab;
            key_bytes[1] = 0xcd;
            key_bytes[2] = 0xef;
            key_bytes[3] = (nib << 4) | 0x05;
            key_bytes[31] = nib + 1;
            let ah = AccountHash(H256(key_bytes));
            let acct = AccountState {
                nonce: 100 + nib as u64,
                balance: U256::from_u64(1_000_000 + nib as u64),
                storage_root: keccak256(&[nib, 0x77]),
                code_hash: EMPTY_KECCAK_HASH,
            };
            let row = FlatAccountRow {
                storage_generation: 1,
                account: acct,
            };
            children[nib as usize] = SubtreeSummary::SingleLeaf {
                key: CompactPath::from_packed_checked(&key_bytes, 64).unwrap(),
                value_rlp: crate::merkle_v2::SmallRlp::from_slice(&acct.encode_rlp()),
            };
            acct_keys.push(ah);
            entries.push((
                DbKey::flat_account(ah),
                row.encode_v6(StorageAnchorLoc::Inline),
            ));
        }
        let split16 = combine_children(prefix, &children).into_split16_v6_owned(children);
        let canonical = split16.encode_v4();
        entries.insert(0, (anchor_key, canonical.clone()));
        entries.sort_by_key(|(k, _)| *k);

        let pref = PageRef::new(42, 1);
        let refs: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let page = encode_data_v5_page(pref, &refs).unwrap();
        let view = KvPageView::decode(&page, Some(pref), None, Some(100)).unwrap();

        let (fast_sum, local_slots) = view
            .decode_state_anchor_at(0)
            .expect("verified fast decode");
        let ch = fast_sum.inline_children().expect("SplitBranch16");
        for nib in 0..10usize {
            assert!(matches!(
                ch[nib],
                crate::merkle_v2::InlineChild::HashedSingleLeaf { child_depth: 7, .. }
            ));
            let slot_idx = local_slots[nib].expect("slot_idx");
            assert_eq!(
                view.key_at(slot_idx as usize),
                DbKey::flat_account(acct_keys[nib])
            );
        }
        assert_eq!(
            fast_sum.heap_bytes(),
            16 + std::mem::size_of::<crate::merkle_v2::SplitChildren16>()
        );
        assert_eq!(
            crate::merkle_v2::combine_split_children16(prefix, ch).to_root_hash(),
            split16.to_root_hash()
        );
        // Fallible public encoder reports error instead of panicking on HashedSingleLeaf!
        assert!(fast_sum.try_encode_v4().is_err());

        // Legacy unflagged anchor decodes cleanly too.
        let legacy_only = [(anchor_key, canonical.as_slice())];
        let legacy_page = encode_data_v5_page(pref, &legacy_only).unwrap();
        let legacy_view = KvPageView::decode(&legacy_page, Some(pref), None, Some(100)).unwrap();
        let (legacy_sum, legacy_slots) = legacy_view.decode_state_anchor_at(0).unwrap();
        assert_eq!(legacy_sum, split16);
        assert!(legacy_slots.iter().all(Option::is_none));
        assert_eq!(legacy_sum.try_encode_v4().unwrap(), canonical);

        // Mismatched FlatAccount stays embedded ctag=3 while matching sibling compresses to ctag=5.
        let mut mismatched = entries.clone();
        let bad_row = FlatAccountRow {
            storage_generation: 1,
            account: AccountState {
                nonce: 999_999,
                balance: U256::from_u64(42),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        };
        mismatched[1].1 = bad_row.encode_v6(StorageAnchorLoc::Inline);
        let mis_refs: Vec<(DbKey, &[u8])> =
            mismatched.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let mis_page = encode_data_v5_page(pref, &mis_refs).unwrap();
        let mis_view = KvPageView::decode(&mis_page, Some(pref), None, Some(100)).unwrap();
        let (mis_sum, mis_slots) = mis_view.decode_state_anchor_at(0).unwrap();
        assert!(mis_slots[0].is_none());
        assert!(matches!(
            mis_sum.inline_children().unwrap()[0],
            crate::merkle_v2::InlineChild::SingleLeafInline { .. }
                | crate::merkle_v2::InlineChild::SingleLeafHeap { .. }
        ));
        assert!(mis_slots[1].is_some());

        // CRC-valid corrupted ctag=5 leaf_hash MUST fail closed inside `decode_state_anchor_at`!
        let mut bad_page = page.clone();
        let cell_off = u16::from_le_bytes([bad_page.0[60], bad_page.0[61]]) as usize;
        // Corrupt a byte inside child 9's 32-byte `leaf_hash` (children 10..15 are 6 bytes of `0u8`).
        let cell_end = PAGE_SIZE;
        bad_page.0[cell_end - 7] ^= 0x01;
        let crc = page_crc32c(&bad_page.0, 8);
        bad_page.0[8..12].copy_from_slice(&crc.to_le_bytes());
        let bad_view = KvPageView::decode(&bad_page, Some(pref), None, Some(100)).unwrap();
        assert!(
            bad_view.decode_state_anchor_at(0).is_err(),
            "decode_state_anchor_at MUST fail closed on CRC-valid corrupted singleton leaf_hash!"
        );
        let _ = cell_off;
    }

    #[test]
    fn encode_data_v5_scratch_reuse_matches_fresh_across_dict_columnar_and_errors() {
        use crate::codec::{FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
        use crate::key::{AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, SlotHash, U256};

        let pref = PageRef::new(77, 3);
        let mut scratch = EncodeDataV5Scratch::default();

        // 1. Dictionary-format mixed account + storage page (odd and even prefix lengths).
        let mut acct_a = [0x12u8; 32];
        acct_a[31] = 0x01;
        let mut acct_b = [0x12u8; 32];
        acct_b[31] = 0x02;
        let a_hash = AccountHash(H256(acct_a));
        let b_hash = AccountHash(H256(acct_b));
        let acct_row = FlatAccountRow {
            storage_generation: 5,
            account: AccountState {
                nonce: 7,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_TRIE_HASH,
                code_hash: EMPTY_KECCAK_HASH,
            },
        }
        .encode_v6(StorageAnchorLoc::Inline);
        let slot_val = FlatStorageRow {
            storage_generation: 5,
            value: U256::from_u64(0xdead_beef),
        }
        .encode()
        .unwrap();
        let mut dict_entries = vec![
            (DbKey::flat_account(a_hash), acct_row.clone()),
            (
                DbKey::flat_storage(a_hash, SlotHash(H256([0x01; 32]))),
                slot_val.clone(),
            ),
            (
                DbKey::flat_storage(a_hash, SlotHash(H256([0x02; 32]))),
                slot_val.clone(),
            ),
            (DbKey::flat_account(b_hash), acct_row.clone()),
            (
                DbKey::flat_storage(b_hash, SlotHash(H256([0x03; 32]))),
                slot_val.clone(),
            ),
        ];
        dict_entries.sort_by_key(|(k, _)| *k);
        let dict_refs: Vec<(DbKey, &[u8])> = dict_entries
            .iter()
            .map(|(k, v)| (*k, v.as_slice()))
            .collect();

        // 2. Columnar single-owner uniform-generation storage page.
        let mut col_entries = Vec::new();
        for i in 0u8..12 {
            let mut sh = [0u8; 32];
            sh[0] = i;
            sh[31] = i.wrapping_mul(3).wrapping_add(1);
            col_entries.push((
                DbKey::flat_storage(a_hash, SlotHash(H256(sh))),
                FlatStorageRow {
                    storage_generation: 1,
                    value: U256::from_u64(u64::from(i) + 100),
                }
                .encode()
                .unwrap(),
            ));
        }
        col_entries.sort_by_key(|(k, _)| *k);
        let col_refs: Vec<(DbKey, &[u8])> = col_entries
            .iter()
            .map(|(k, v)| (*k, v.as_slice()))
            .collect();

        // 3. Odd common-prefix page with single-entry owners (no owner dict).
        let mut odd_entries = Vec::new();
        for i in 0u8..4 {
            let mut ah = [0xABu8; 32];
            ah[1] = 0x50 | i;
            odd_entries.push((DbKey::flat_account(AccountHash(H256(ah))), acct_row.clone()));
        }
        odd_entries.sort_by_key(|(k, _)| *k);
        let odd_refs: Vec<(DbKey, &[u8])> = odd_entries
            .iter()
            .map(|(k, v)| (*k, v.as_slice()))
            .collect();

        // 4. Overflow case followed by valid reuse must leave no stale state.
        let mut overflow_entries = Vec::new();
        for i in 0u16..200 {
            let mut sh = [0u8; 32];
            sh[0] = (i >> 8) as u8;
            sh[1] = (i & 0xff) as u8;
            overflow_entries.push((
                DbKey::flat_storage(b_hash, SlotHash(H256(sh))),
                vec![0xCCu8; 40],
            ));
        }
        overflow_entries.sort_by_key(|(k, _)| *k);
        let overflow_refs: Vec<(DbKey, &[u8])> = overflow_entries
            .iter()
            .map(|(k, v)| (*k, v.as_slice()))
            .collect();

        for (case_idx, refs) in [
            (0, dict_refs.as_slice()),
            (1, col_refs.as_slice()),
            (2, odd_refs.as_slice()),
            (3, dict_refs.as_slice()),
        ] {
            let fresh = encode_data_v5_page_inner(pref, refs, true, false).unwrap();
            let reused =
                encode_data_v5_page_inner_with_scratch(pref, refs, true, false, &mut scratch)
                    .unwrap();
            assert_eq!(fresh.0, reused.0, "scratch mismatch on case {case_idx}");
        }

        // Trigger overflow error with shared scratch, then verify subsequent encodes stay byte-identical.
        let err_fresh = encode_data_v5_page_inner(pref, &overflow_refs, true, false);
        let err_reused =
            encode_data_v5_page_inner_with_scratch(pref, &overflow_refs, true, false, &mut scratch);
        assert!(matches!(err_fresh, Err(PageError::PageOverflow { .. })));
        assert_eq!(err_fresh.unwrap_err(), err_reused.unwrap_err());

        let after_err_fresh = encode_data_v5_page_inner(pref, &odd_refs, true, false).unwrap();
        let after_err_reused =
            encode_data_v5_page_inner_with_scratch(pref, &odd_refs, true, false, &mut scratch)
                .unwrap();
        assert_eq!(after_err_fresh.0, after_err_reused.0);
    }

    fn resign_ordinary_page(page: &mut AlignedPage) {
        let crc = page_crc32c(&page.0, 8);
        page.0[8..12].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn cmp_dict_vs_raw_matches_full_reconstructed_dbkey_all_prefixes() {
        use crate::key::{AccountHash, H256, SlotHash};

        for prefix_len in [0usize, 1, 2, 7, 8, 15, 16, 47, 48, 59, 60] {
            let os_nibbles = 64 - prefix_len;
            let os_bytes = os_nibbles.div_ceil(2);
            let mut prefix_raw = [0u8; 32];
            for (i, b) in prefix_raw.iter_mut().enumerate() {
                *b = 0xA0u8.wrapping_add((i as u8).wrapping_mul(7));
            }
            if (prefix_len & 1) == 1 {
                prefix_raw[prefix_len / 2] &= 0xf0;
            }
            let prefix =
                NibblePath::from_packed_checked(&prefix_raw[..prefix_len.div_ceil(2)], prefix_len)
                    .unwrap();

            // Build 3 sorted distinct owner suffixes after `prefix`.
            let make_owner = |tag: u8| -> (AccountHash, Vec<u8>) {
                let mut suf = vec![0u8; os_bytes];
                for (j, byte) in suf.iter_mut().enumerate() {
                    *byte = if j == 0 {
                        tag << 4
                    } else if j == os_bytes - 1 {
                        (tag.wrapping_mul(3) & 0x0f) << 4
                    } else {
                        tag.wrapping_mul(17).wrapping_add(j as u8)
                    };
                }
                if (os_nibbles & 1) == 1 {
                    *suf.last_mut().unwrap() &= 0xf0;
                }
                let ow_np = NibblePath::from_packed_checked(&suf, os_nibbles).unwrap();
                let acct_np = prefix.concat(&ow_np).unwrap();
                let mut ah = [0u8; 32];
                ah.copy_from_slice(&acct_np.packed_bytes()[..32]);
                (AccountHash(H256(ah)), suf)
            };

            let owners = [make_owner(0x2), make_owner(0x5), make_owner(0x9)];
            let slot_a = SlotHash(H256([0x11; 32]));
            let slot_b = SlotHash(H256([0x55; 32]));
            let mut slot_b_hi = [0x55; 32];
            slot_b_hi[8] = 0x56;
            let slot_b2 = SlotHash(H256(slot_b_hi));
            let slot_c = SlotHash(H256([0x99; 32]));

            // Place owner dict at offset 128, dict slot at offset 512, raw suffix at offset 1024.
            let mut buf = [0u8; PAGE_SIZE];
            let od_start = 128usize;
            for (idx, (_, suf)) in owners.iter().enumerate() {
                buf[od_start + idx * os_bytes..od_start + (idx + 1) * os_bytes]
                    .copy_from_slice(suf);
            }
            let dict_slot_start = 512usize;
            buf[dict_slot_start..dict_slot_start + 32].copy_from_slice(&slot_b.0.0);

            // Build diverse `Raw` keys sharing `prefix`.
            let mut raw_keys: Vec<DbKey> = Vec::new();
            for (acct, _) in &owners {
                raw_keys.push(DbKey::flat_account(*acct));
                for sl in [slot_a, slot_b, slot_b2, slot_c] {
                    raw_keys.push(DbKey::flat_storage(*acct, sl));
                }
                // StorageMerkleAnchors at depths 0, 1, 15, 16, 63.
                for d in [0usize, 1, 15, 16, 63] {
                    let s_np = NibblePath::from_h256(&slot_b.0).slice(0, d);
                    raw_keys.push(DbKey::storage_merkle_anchor(*acct, s_np).unwrap());
                }
                // StateMerkleAnchor at depth prefix_len + 1..min(63, prefix_len + 8).
                if prefix_len < 63 {
                    let anc_len = (prefix_len + 3).min(63);
                    let anc_np = NibblePath::from_account(*acct).slice(0, anc_len);
                    raw_keys.push(DbKey::state_merkle_anchor(anc_np).unwrap());
                }
            }

            let raw_start = 1024usize;
            for (dict_owner_idx, (dict_acct, _)) in owners.iter().enumerate() {
                for dict_is_storage in [false, true] {
                    let dict_key = if dict_is_storage {
                        DbKey::flat_storage(*dict_acct, slot_b)
                    } else {
                        DbKey::flat_account(*dict_acct)
                    };
                    for raw_key in &raw_keys {
                        let raw_suffix = raw_key.path.slice(prefix_len, raw_key.path.len());
                        let raw_nibbles = raw_suffix.len();
                        let raw_bytes = raw_nibbles.div_ceil(2);
                        buf[raw_start..raw_start + raw_bytes]
                            .copy_from_slice(raw_suffix.packed_bytes());
                        let got = cmp_dict_vs_raw(
                            &buf,
                            od_start,
                            os_nibbles,
                            os_bytes,
                            dict_owner_idx as u8,
                            dict_is_storage,
                            dict_slot_start,
                            raw_start,
                            raw_nibbles,
                            raw_bytes,
                            raw_key.tag as u8,
                        );
                        let expected = dict_key.cmp(raw_key);
                        assert_eq!(
                            got, expected,
                            "prefix_len={prefix_len} dict_owner={dict_owner_idx} dict_stor={dict_is_storage} raw_tag={:?} raw_len={}",
                            raw_key.tag,
                            raw_key.path.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fast_kv_page_decode_fail_closed_corruption_matrix() {
        use crate::codec::{AccountState, FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
        use crate::key::{AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, SlotHash, U256};

        let pref = PageRef::new(77, 5);
        let acct = AccountHash(H256([0x42; 32]));

        // 1. Pure `DataV5` `owner_count == 0` `FlatStorage` (mix of gen=1 & VAL_TZ, even & odd prefix).
        for odd_prefix in [false, true] {
            let mut entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
            for i in 0u8..24 {
                let mut sb = [0u8; 32];
                sb[0] = if odd_prefix { 0xA0 | (i >> 3) } else { 0xA0 };
                sb[1] = i.wrapping_mul(9).wrapping_add(1);
                sb[10] = i;
                let val = if i % 3 == 0 {
                    // Triggers trailing-zero compression (`VAL_TZ`).
                    let mut vb = [0u8; 32];
                    vb[10] = i + 1;
                    U256(vb)
                } else {
                    U256::from_u64(i as u64 + 1)
                };
                let row = FlatStorageRow {
                    storage_generation: 1,
                    value: val,
                };
                entries.push((DbKey::flat_storage(acct, SlotHash(H256(sb))), row.encode().unwrap()));
            }
            entries.sort_by_key(|(k, _)| *k);
            let refs: Vec<(DbKey, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
            let page = encode_data_v5_page(pref, &refs).unwrap();
            let view = KvPageView::decode(&page, Some(pref), None, Some(100)).unwrap();
            assert_eq!(view.len(), entries.len());

            // Corrupt 1: non-zero byte inside `lo..hi` gap (with forged CRC).
            let mut p_gap = page.clone();
            let lo = view.header.lo as usize;
            let hi = view.header.hi as usize;
            assert!(hi > lo);
            p_gap.0[lo + (hi - lo) / 2] = 0x01;
            resign_ordinary_page(&mut p_gap);
            assert!(matches!(
                KvPageView::decode(&p_gap, Some(pref), None, Some(100)),
                Err(PageError::NonZeroPadding)
            ));

            // Corrupt 2: duplicate adjacent key (copy slot 3 key bytes into slot 4, forged CRC).
            let mut p_dup = page.clone();
            let (off3, _, _, _) = view.slot_v5_raw(3);
            let (off4, _, _, _) = view.slot_v5_raw(4);
            let sb = (128 - view.prefix.len()).div_ceil(2);
            let copy_bytes: Vec<u8> = p_dup.0[off3..off3 + sb].to_vec();
            p_dup.0[off4..off4 + sb].copy_from_slice(&copy_bytes);
            resign_ordinary_page(&mut p_dup);
            assert!(matches!(
                KvPageView::decode(&p_dup, Some(pref), None, Some(100)),
                Err(PageError::KeysOutOfOrder(4))
            ));
        }

        // 2. `DataV5` `owner_count > 0` (mixed Raw FlatAccount + Dict FlatAccount + Dict FlatStorage + TZ).
        let mut od_entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for o in 1u8..=12 {
            let mut ab = [0u8; 32];
            ab[0] = 0x30;
            ab[1] = o.wrapping_mul(11);
            ab[15] = o;
            let a = AccountHash(H256(ab));
            let arow = FlatAccountRow {
                storage_generation: 1,
                account: AccountState {
                    nonce: o as u64,
                    balance: U256::from_u64(o as u64 * 100),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
            };
            od_entries.push((DbKey::flat_account(a), arow.encode_v6(StorageAnchorLoc::Inline)));
            if o % 3 == 0 {
                for s in 1u8..=4 {
                    let mut sb = [0u8; 32];
                    sb[0] = s * 20;
                    sb[12] = o;
                    let val = if s == 2 {
                        let mut vb = [0u8; 32];
                        vb[8] = s;
                        U256(vb)
                    } else {
                        U256::from_u64(s as u64)
                    };
                    let srow = FlatStorageRow {
                        storage_generation: 1,
                        value: val,
                    };
                    od_entries.push((DbKey::flat_storage(a, SlotHash(H256(sb))), srow.encode().unwrap()));
                }
            }
        }
        od_entries.sort_by_key(|(k, _)| *k);
        let od_refs: Vec<(DbKey, &[u8])> = od_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let od_page = encode_data_v5_page(pref, &od_refs).unwrap();
        let od_view = KvPageView::decode(&od_page, Some(pref), None, Some(100)).unwrap();
        assert!(od_view.owner_count > 0, "expected owner-dict page");
        assert_eq!(od_view.len(), od_entries.len());

        // Corrupt owner-dict out-of-order entry (forged CRC).
        let mut bad_od = od_page.clone();
        let os_b = od_view.owner_suffix_bytes;
        let d0 = od_view.owner_dict_start;
        let d1 = d0 + os_b;
        let first_ow = bad_od.0[d0..d1].to_vec();
        bad_od.0[d1..d1 + os_b].copy_from_slice(&first_ow);
        resign_ordinary_page(&mut bad_od);
        assert!(matches!(
            KvPageView::decode(&bad_od, Some(pref), None, Some(100)),
            Err(PageError::KeysOutOfOrder(1))
        ));

        // 3. Columnar v6 (`val_stride == 0`, 40 entries -> 1 checkpoint at entry 32) corrupt ckpt.
        let mut col_entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for i in 0u8..40 {
            let mut sb = [0u8; 32];
            sb[0] = i.wrapping_mul(5).wrapping_add(1);
            sb[9] = i;
            let val = if i % 4 == 0 {
                let mut vb = [0u8; 32];
                vb[6] = i + 1;
                U256(vb)
            } else {
                U256::from_u64((i as u64) * 300 + 1)
            };
            let srow = FlatStorageRow {
                storage_generation: 1,
                value: val,
            };
            col_entries.push((DbKey::flat_storage(acct, SlotHash(H256(sb))), srow.encode().unwrap()));
        }
        col_entries.sort_by_key(|(k, _)| *k);
        let col_refs: Vec<(DbKey, &[u8])> = col_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let col_page = encode_data_page_for_format_cow(true, true, pref, &col_refs).unwrap();
        let col_view = KvPageView::decode(&col_page, Some(pref), None, Some(100)).unwrap();
        assert!(col_view.columnar.is_some(), "expected columnar v6 leaf");
        // Corrupt checkpoint 0 (at `header.lo - 2`, since `COL_VAL_CKPT_SHIFT == 5` -> 1 ckpt for 40 entries).
        let mut bad_col = col_page.clone();
        let ckpt_off = col_view.header.lo as usize - 2;
        bad_col.0[ckpt_off] ^= 0x01;
        resign_ordinary_page(&mut bad_col);
        assert!(matches!(
            KvPageView::decode(&bad_col, Some(pref), None, Some(100)),
            Err(PageError::InvalidCellLayout { index: 32, .. })
        ));

        // 4. `BranchV3` fail-closed on child `id >= max_next_id` and out-of-order separator.
        let b_entries: Vec<(DbKey, PageRef)> = (1u8..=10)
            .map(|i| {
                let mut ab = [0u8; 32];
                ab[0] = i * 10;
                (DbKey::flat_account(AccountHash(H256(ab))), PageRef::new(20 + i as u64, 5))
            })
            .collect();
        let b_page = encode_branch_page_for_format(
            true,
            1,
            pref,
            PageRef::new(10, 5),
            &b_entries,
        )
        .unwrap();
        let b_view = KvPageView::decode(&b_page, Some(pref), None, Some(100)).unwrap();
        assert!(matches!(
            KvPageView::decode(&b_page, Some(pref), None, Some(25)),
            Err(PageError::PageRefOutOfBounds { .. })
        ));
        let mut bad_branch = b_page.clone();
        let (off2, _, sn2, _) = b_view.slot_raw(2);
        let (off3, _, sn3, _) = b_view.slot_raw(3);
        assert_eq!(sn2, sn3);
        let sb_b = sn2.div_ceil(2);
        let sep2: Vec<u8> = bad_branch.0[off2..off2 + sb_b].to_vec();
        bad_branch.0[off3..off3 + sb_b].copy_from_slice(&sep2);
        resign_ordinary_page(&mut bad_branch);
        assert!(matches!(
            KvPageView::decode(&bad_branch, Some(pref), None, Some(100)),
            Err(PageError::KeysOutOfOrder(3))
        ));

        // 5. `PureLoopOutcome::ResumeAt` handoff: mixed `FlatStorage` (`gen=1`) followed by
        //    `FlatStorage` (`gen=2` varint) must succeed when ordered and fail closed on dup across handoff.
        let mut mixed_entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for i in 1u8..=8 {
            let mut sb = [0u8; 32];
            sb[0] = i * 10;
            let row = FlatStorageRow {
                storage_generation: if i <= 4 { 1 } else { 2 },
                value: U256::from_u64(i as u64 * 13),
            };
            mixed_entries.push((DbKey::flat_storage(acct, SlotHash(H256(sb))), row.encode().unwrap()));
        }
        mixed_entries.sort_by_key(|(k, _)| *k);
        let m_refs: Vec<(DbKey, &[u8])> = mixed_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let m_page = encode_data_v5_page(pref, &m_refs).unwrap();
        let m_view = KvPageView::decode(&m_page, Some(pref), None, Some(100)).unwrap();
        assert_eq!(m_view.len(), 8);
        let mut bad_mixed = m_page.clone();
        let (off_prev, _, _, _) = m_view.slot_v5_raw(3);
        let (off_resume, _, _, _) = m_view.slot_v5_raw(4);
        let m_sb = (128 - m_view.prefix.len()).div_ceil(2);
        let prev_k: Vec<u8> = bad_mixed.0[off_prev..off_prev + m_sb].to_vec();
        bad_mixed.0[off_resume..off_resume + m_sb].copy_from_slice(&prev_k);
        resign_ordinary_page(&mut bad_mixed);
        assert!(matches!(
            KvPageView::decode(&bad_mixed, Some(pref), None, Some(100)),
            Err(PageError::KeysOutOfOrder(4))
        ));
    }

    #[test]
    fn lookup_lidx_with_and_cmp_key_at_match_get_with_and_key_at() {
        use crate::codec::{AccountState, FlatAccountRow, FlatStorageRow, StorageAnchorLoc};
        use crate::key::{AccountHash, EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, SlotHash, U256};

        let pref = PageRef::new(88, 3);
        let acct = AccountHash(H256([0x77; 32]));

        // Test across DataV5 oc==0, DataV5 owner_dict, and Columnar v6 pages.
        let mut col_entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for i in 1u8..=20 {
            let mut sb = [0u8; 32];
            sb[0] = i * 8;
            let row = FlatStorageRow {
                storage_generation: 1,
                value: U256::from_u64(i as u64 * 17),
            };
            col_entries.push((DbKey::flat_storage(acct, SlotHash(H256(sb))), row.encode().unwrap()));
        }
        col_entries.sort_by_key(|(k, _)| *k);
        let col_refs: Vec<(DbKey, &[u8])> = col_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();

        let mut od_entries: Vec<(DbKey, Vec<u8>)> = Vec::new();
        for o in 2u8..=10 {
            let mut ab = [0u8; 32];
            ab[0] = o * 16;
            let a = AccountHash(H256(ab));
            let arow = FlatAccountRow {
                storage_generation: 1,
                account: AccountState {
                    nonce: o as u64,
                    balance: U256::from_u64(o as u64),
                    storage_root: EMPTY_TRIE_HASH,
                    code_hash: EMPTY_KECCAK_HASH,
                },
            };
            od_entries.push((DbKey::flat_account(a), arow.encode_v6(StorageAnchorLoc::Inline)));
            if o % 2 == 0 {
                for s in 1u8..=3 {
                    let mut sb = [0u8; 32];
                    sb[0] = s * 32;
                    let srow = FlatStorageRow {
                        storage_generation: 1,
                        value: U256::from_u64(s as u64),
                    };
                    od_entries.push((DbKey::flat_storage(a, SlotHash(H256(sb))), srow.encode().unwrap()));
                }
            }
        }
        od_entries.sort_by_key(|(k, _)| *k);
        let od_refs: Vec<(DbKey, &[u8])> = od_entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();

        let pages = [
            (encode_data_page(pref, &col_refs).unwrap(), &col_entries),
            (encode_data_v5_page(pref, &col_refs).unwrap(), &col_entries),
            (
                encode_data_page_for_format_cow(true, true, pref, &col_refs).unwrap(),
                &col_entries,
            ),
            (encode_data_v5_page(pref, &od_refs).unwrap(), &od_entries),
        ];

        for (page, entries) in &pages {
            let view = KvPageView::decode(page, Some(pref), None, Some(100)).unwrap();
            let first = view.key_at(0);
            let last = view.key_at(view.len() - 1);

            // Present keys
            for (k, v) in *entries {
                assert_eq!(view.cmp_key_at(0, k), first.cmp(k));
                assert_eq!(view.cmp_key_at(view.len() - 1, k), last.cmp(k));
                match view.lookup_lidx_with(k, |b| b.to_vec()) {
                    LeafLookup::Found(got) => assert_eq!(&got, v),
                    _ => panic!("expected Found for present key"),
                }
            }

            // Probes: below first, strictly interior, above last, and non-FlatStorage anchor probe
            let mut probes = Vec::new();
            let below = DbKey::flat_account(AccountHash(H256([0x00; 32])));
            let above = DbKey::flat_storage(AccountHash(H256([0xff; 32])), SlotHash(H256([0xff; 32])));
            let mid_slot = DbKey::flat_storage(acct, SlotHash(H256([0x44; 32])));
            let mid_acct = DbKey::flat_account(AccountHash(H256([0x55; 32])));
            let mid_anchor = DbKey::storage_merkle_anchor(
                acct,
                NibblePath::from_h256(&H256([0x44; 32])).slice(0, 4),
            )
            .unwrap();
            probes.extend([below, above, mid_slot, mid_acct, mid_anchor]);

            for p in &probes {
                assert_eq!(view.cmp_key_at(0, p), first.cmp(p));
                assert_eq!(view.cmp_key_at(view.len() - 1, p), last.cmp(p));
                let expected_found = view.get_with(p, |o| o.map(|s| s.to_vec()));
                let expected_interior = first < *p && *p < last;
                match view.lookup_lidx_with(p, |b| b.to_vec()) {
                    LeafLookup::Found(got) => assert_eq!(Some(got), expected_found),
                    LeafLookup::InteriorMiss => {
                        assert!(expected_found.is_none());
                        assert!(expected_interior, "false InteriorMiss for {p:?}");
                    }
                    LeafLookup::BoundaryMiss => {
                        assert!(expected_found.is_none());
                        assert!(!expected_interior, "false BoundaryMiss for {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn parsed_branch_child_index_matches_linear_with_fast_key_ties() {
        // Construct branch pages with 3, 16, and 40 keys including identical 8-byte prefixes
        // (same `fast_key` u64, differing in trailing bytes) to stress both the <=16 branchless
        // scan and the >16 binary search + tie refinement!
        for count in [3usize, 16, 40] {
            let mut entries: Vec<(DbKey, PageRef)> = Vec::with_capacity(count);
            for i in 0..count {
                let mut h = [0u8; 32];
                // Group every 4 keys under the same 8-byte prefix to force fast_key ties!
                let grp = (i / 4) as u64;
                h[0..8].copy_from_slice(&(grp * 0x0100_0000_0000_0001).to_be_bytes());
                h[31] = ((i % 4) as u8) * 16 + 4;
                let k = DbKey::flat_account(AccountHash(H256(h)));
                entries.push((k, PageRef::new((i + 10) as u64, 1)));
            }
            let pref = PageRef::new(999, 1);
            let leftmost = PageRef::new(5, 1);
            let page = encode_branch_page(1, pref, leftmost, &entries).unwrap();
            let view = KvPageView::decode(&page, Some(pref), Some(PageKind::Branch), Some(1000)).unwrap();
            let parsed = view.to_parsed_branch().unwrap();

            for i in 0..count {
                let mut h = [0u8; 32];
                let grp = (i / 4) as u64;
                h[0..8].copy_from_slice(&(grp * 0x0100_0000_0000_0001).to_be_bytes());
                for delta in [-1i16, 0, 1, 7] {
                    h[31] = (((i % 4) as i16) * 16 + 4 + delta).clamp(0, 255) as u8;
                    let probe = DbKey::flat_account(AccountHash(H256(h)));
                    let got = parsed.child_index(&page, &probe);
                    let want = entries.partition_point(|(k, _)| k <= &probe);
                    assert_eq!(got, want, "count={count} i={i} delta={delta}");
                }
            }
        }
    }

    /// Regression test for the real integer-underflow bug discovered by Kani in
    /// `KvPageView::compute_v5_layout` (`64 - prefix_len` when `owner_count in 1..=254` and
    /// `prefix_nibbles > 64`).
    #[test]
    fn from_verified_cached_rejects_v5_owner_dict_with_prefix_gt_60_without_underflow() {
        let mut page = AlignedPage::zeroed();
        page.0[0..4].copy_from_slice(PAGE_MAGIC);
        page.0[4] = PageKind::DataV5 as u8;
        page.0[5] = 1;
        page.0[7] = 65; // prefix_nibbles = 65 > 64 (would underflow `64 - prefix_len`)
        page.0[12..14].copy_from_slice(&1u16.to_le_bytes());
        let prefix_end = ORDINARY_HEADER_LEN + 65usize.div_ceil(2);
        page.0[prefix_end] = 1; // owner_count = 1 (non-columnar, non-zero)
        let err = KvPageView::from_verified_cached(&page)
            .expect_err("DataV5 with owner_count > 0 and prefix_nibbles > 60 must fail closed");
        assert!(matches!(err, PageError::InvalidPrefixLen(65)));
    }

    /// Proves our pure-Rust Castagnoli CRC32C software reference used as Kani's `crc32c` stub
    /// matches `crc32c::crc32c` / `crc32c::crc32c_append` bit-for-bit across all sizes.
    #[test]
    fn kani_crc32c_sw_matches_hardware_crc32c_bit_for_bit() {
        for len in [0usize, 1, 7, 16, 60, 64, 208, 4096] {
            let data: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(37).wrapping_add(13)) as u8)
                .collect();
            assert_eq!(crc32c_sw(&data), crc32c::crc32c(&data), "len={len}");
            let seed = 0x1234_5678u32;
            assert_eq!(
                crc32c_append_sw(seed, &data),
                crc32c::crc32c_append(seed, &data),
                "append len={len}"
            );
        }
    }
}

/// Sound over-approximation stub for `crc32c::crc32c*` in structural panic-freedom proofs:
/// returning an unconstrained symbolic `u32` allows CBMC to explore BOTH `CrcMismatch` AND every
/// post-CRC structural validation path without unrolling 32,768 CRC bit iterations per 4 KiB page.
/// Exact Castagnoli single-bit-flip detection is proven separately in `kani_crc32c_sw_single_bit_flip`.
#[cfg(kani)]
#[allow(dead_code)]
#[inline]
pub(crate) fn crc32c_nondet_stub(_data: &[u8]) -> u32 {
    kani::any()
}

#[cfg(kani)]
#[allow(dead_code)]
#[inline]
pub(crate) fn crc32c_append_nondet_stub(_crc: u32, _data: &[u8]) -> u32 {
    kani::any()
}

/// Deterministic zero-loop checksum stub used solely for `RootPage` encode->decode structural
/// round-trip proofs (avoids 32,768-bit CRC unrolling over 4,096 bytes while keeping encode and
/// decode coupled; real Castagnoli CRC32C single-bit detection is proven directly on `crc32c_sw`).
#[cfg(kani)]
#[allow(dead_code)]
#[inline]
pub(crate) fn crc32c_det_stub(_data: &[u8]) -> u32 {
    0xA5A5_5A5A
}

#[cfg(kani)]
#[allow(dead_code)]
#[inline]
pub(crate) fn crc32c_append_det_stub(crc: u32, _data: &[u8]) -> u32 {
    crc ^ 0x5A5A_A5A5
}

#[cfg(kani)]
#[allow(dead_code)]
#[inline]
fn fast_cmp_equal_len_bytes_nondet_stub(a: &[u8], b: &[u8]) -> Ordering {
    assert_eq!(a.len(), b.len());
    match kani::any::<u8>() & 3 {
        0 => Ordering::Less,
        1 => Ordering::Equal,
        _ => Ordering::Greater,
    }
}

/// Sound compositional over-approximation stub for `cmp_packed_nibbles` inside 4 KiB page
/// structural validators: asserts the exact slice-length preconditions required by
/// `cmp_packed_nibbles` (proven panic-free and bit-exact separately in
/// `kani_fast_cmp_equal_len_bytes_and_packed_nibbles_equivalence`) and returns an unconstrained
/// symbolic `Ordering` so CBMC explores both `KeysOutOfOrder` and valid continuation paths.
#[cfg(kani)]
#[allow(dead_code)]
#[inline]
fn cmp_packed_nibbles_nondet_stub(
    a: &[u8],
    a_nibbles: usize,
    b: &[u8],
    b_nibbles: usize,
) -> Ordering {
    assert!(a.len() >= a_nibbles.div_ceil(2));
    assert!(b.len() >= b_nibbles.div_ceil(2));
    match kani::any::<u8>() & 3 {
        0 => Ordering::Less,
        1 => Ordering::Equal,
        _ => Ordering::Greater,
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `fast_cmp_equal_len_bytes` (8-byte `u64` + 4-byte `u32` + 2-byte `u16` word-chunked
    /// big-endian comparator) matches standard `a.cmp(b)` across ALL remainder classes (`0..=7`)
    /// plus single and multi-chunk lengths (`8, 16, 21`), and proves `cmp_packed_nibbles` matches
    /// exact nibble-by-nibble comparison for odd & even lengths up to 10 nibbles.
    #[kani::proof]
    #[kani::unwind(24)]
    fn kani_fast_cmp_equal_len_bytes_and_packed_nibbles_equivalence() {
        let a: [u8; 21] = kani::any();
        let b: [u8; 21] = kani::any();
        let mode: u8 = kani::any();
        kani::assume(mode < 11);
        let (sa, sb): (&[u8], &[u8]) = match mode {
            0 => (&a[..0], &b[..0]),
            1 => (&a[..1], &b[..1]),
            2 => (&a[..2], &b[..2]),
            3 => (&a[..3], &b[..3]),
            4 => (&a[..4], &b[..4]),
            5 => (&a[..5], &b[..5]),
            6 => (&a[..6], &b[..6]),
            7 => (&a[..7], &b[..7]),
            8 => (&a[..8], &b[..8]),
            9 => (&a[..16], &b[..16]),
            _ => (&a[..21], &b[..21]),
        };
        assert_eq!(fast_cmp_equal_len_bytes(sa, sb), sa.cmp(sb));

        let an: usize = kani::any();
        let bn: usize = kani::any();
        kani::assume(an <= 10 && bn <= 10);
        let got = cmp_packed_nibbles(&a[..5], an, &b[..5], bn);
        let common = an.min(bn);
        let mut want = Ordering::Equal;
        let mut i = 0usize;
        while i < common {
            let na = if (i & 1) == 0 {
                a[i >> 1] >> 4
            } else {
                a[i >> 1] & 0x0f
            };
            let nb = if (i & 1) == 0 {
                b[i >> 1] >> 4
            } else {
                b[i >> 1] & 0x0f
            };
            if na != nb {
                want = na.cmp(&nb);
                break;
            }
            i += 1;
        }
        if want == Ordering::Equal {
            want = an.cmp(&bn);
        }
        assert_eq!(got, want);
    }

    /// Proves `is_all_zero_fast` (32-byte + 8-byte word-chunked zero check) is bit-for-bit
    /// identical to byte-by-byte `.all(|&b| b == 0)` across ALL chunking regimes (`0`, `<8`,
    /// exact `8`, `8+rem`, exact `32`, `32+8`, and `32+8+rem` = `41`).
    #[kani::proof]
    #[kani::unwind(43)]
    fn kani_is_all_zero_fast_exact_equivalence() {
        let buf: [u8; 41] = kani::any();
        let mode: u8 = kani::any();
        kani::assume(mode < 7);
        let slice: &[u8] = match mode {
            0 => &buf[..0],
            1 => &buf[..7],
            2 => &buf[..8],
            3 => &buf[..15],
            4 => &buf[..32],
            5 => &buf[..40],
            _ => &buf[..41],
        };
        let mut naive = true;
        let mut i = 0usize;
        while i < slice.len() {
            if slice[i] != 0 {
                naive = false;
            }
            i += 1;
        }
        assert_eq!(is_all_zero_fast(slice), naive);
    }

    /// Proves our exact bit-level IEEE Castagnoli CRC32C (`crc32c_sw`, verified bit-identical to
    /// hardware `crc32c` via unit test) detects EVERY single-bit flip in an arbitrary symbolic
    /// message (Hamming distance >= 2 across all 2^64 messages & all 64 bit positions).
    #[kani::proof]
    fn kani_crc32c_sw_single_bit_flip() {
        let msg: [u8; 8] = kani::any();
        let orig_crc = crc32c_sw(&msg);
        let byte_idx: usize = kani::any();
        let bit_idx: u8 = kani::any();
        kani::assume(byte_idx < 8 && bit_idx < 8);
        let mut corrupted = msg;
        corrupted[byte_idx] ^= 1u8 << bit_idx;
        assert_ne!(crc32c_sw(&corrupted), orig_crc);
    }

    /// Proves 16-byte `PageRef::encode/decode` and 12-byte 48-bit `PageRef::encode_48/decode_48`
    /// have zero silent wraparound or truncation collisions across ALL 2^128 `(id, birth_generation)` pairs.
    #[kani::proof]
    fn kani_pageref_encode_decode_roundtrip() {
        let id: PageId = kani::any();
        let birth_generation: u64 = kani::any();
        let pref = PageRef::new(id, birth_generation);

        let mut buf16 = [0u8; 16];
        pref.encode(&mut buf16);
        assert_eq!(PageRef::decode(&buf16), pref);

        let mut buf12 = [0u8; PAGE_REF_48_BYTES];
        match pref.encode_48(&mut buf12) {
            Ok(()) => {
                assert!(id <= MAX_PAGE_REF_48_VAL);
                assert!(birth_generation <= MAX_PAGE_REF_48_VAL);
                assert_eq!(PageRef::decode_48(&buf12), pref);
            }
            Err(PageError::InvalidPageRef(err_ref)) => {
                assert_eq!(err_ref, pref);
                assert!(id > MAX_PAGE_REF_48_VAL || birth_generation > MAX_PAGE_REF_48_VAL);
            }
            Err(_) => panic!("unexpected error variant from PageRef::encode_48"),
        }
    }

    /// Proves `FreeExtent::end_id()` never wraps around silently and matches exact u128 arithmetic.
    #[kani::proof]
    fn kani_free_extent_end_id_no_silent_overflow() {
        let ext = FreeExtent {
            first_id: kani::any(),
            page_count: kani::any(),
            death_generation: kani::any(),
        };
        let exact = (ext.first_id as u128) + (ext.page_count as u128);
        match ext.end_id() {
            Some(end) => {
                assert_eq!(end as u128, exact);
                assert!(end >= ext.first_id);
                assert_eq!(end - ext.first_id, ext.page_count);
            }
            None => {
                assert!(exact > u64::MAX as u128);
            }
        }
    }

    /// Proves `RootPage::encode_with_major` -> `RootPage::decode_with_major` round-trips
    /// bit-for-bit across all supported formats (`v1..=v6`).
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crc32c_det_stub)]
    #[kani::stub(crc32c::crc32c_append, crc32c_append_det_stub)]
    fn kani_root_page_roundtrip_all_formats() {
        let major_idx: usize = kani::any();
        kani::assume(major_idx < SUPPORTED_FORMAT_MAJORS.len());
        let format_major = SUPPORTED_FORMAT_MAJORS[major_idx];

        let generation: u64 = kani::any();
        let next_id: PageId = kani::any();
        kani::assume(next_id >= 3);

        let phys_id: PageId = kani::any();
        let phys_gen: u64 = kani::any();
        kani::assume(phys_id >= 2 && phys_id < next_id && phys_gen <= generation);

        let has_free: bool = kani::any();
        let free_list_head = if has_free {
            let fid: PageId = kani::any();
            let fgen: u64 = kani::any();
            kani::assume(fid >= 2 && fid < next_id && fgen <= generation);
            PageRef::new(fid, fgen)
        } else {
            PageRef::NULL
        };

        let merkle_root = if format_major >= FORMAT_MAJOR_V4 {
            let mid: PageId = kani::any();
            let mgen: u64 = kani::any();
            kani::assume(mid >= 2 && mid < next_id && mgen <= generation);
            PageRef::new(mid, mgen)
        } else {
            PageRef::NULL
        };

        let root = RootPage {
            generation,
            db_uuid: kani::any(),
            genesis_hash: H256(kani::any()),
            block_number: kani::any(),
            block_hash: H256(kani::any()),
            state_root: H256(kani::any()),
            physical_root: PageRef::new(phys_id, phys_gen),
            free_list_head,
            next_id,
            merkle_root,
        };

        let page = root
            .encode_with_major(format_major)
            .expect("valid RootPage must encode");
        let slot = generation & 1;
        let (decoded, decoded_major) =
            RootPage::decode_with_major(&page, slot).expect("encoded RootPage must decode");
        assert_eq!(decoded, root);
        assert_eq!(decoded_major, format_major);
    }

    /// Proves `RootPage::decode_with_major` never panics or OOB-slices on arbitrary malformed
    /// header/padding bytes (sound non-deterministic CRC stub explores BOTH CRC-fail and ALL
    /// post-CRC structural validation branches).
    #[kani::proof]
    #[kani::stub(crc32c::crc32c, crc32c_nondet_stub)]
    #[kani::stub(crc32c::crc32c_append, crc32c_append_nondet_stub)]
    fn kani_root_page_decode_malformed_never_panics() {
        let mut page = AlignedPage::zeroed();
        let header: [u8; ROOT_HEADER_LEN_V4 as usize] = kani::any();
        page.0[..ROOT_HEADER_LEN_V4 as usize].copy_from_slice(&header);
        if kani::any::<bool>() {
            page.0[ROOT_HEADER_LEN_V4 as usize] = kani::any();
        }
        let expected_slot: u64 = kani::any();
        let _ = RootPage::decode_with_major(&page, expected_slot);
    }

    /// Proves `OrdinaryHeader::decode_cached`, `OrdinaryHeader::decode_verified_fast`, and
    /// `KvPageView::from_verified_cached` never panic or OOB-slice on malformed headers,
    /// prefix lengths, owner counts, directory bounds, or columnar flags.
    #[kani::proof]
    #[kani::unwind(12)]
    fn kani_ordinary_header_and_kv_view_malformed_never_panics() {
        let mut page = AlignedPage::zeroed();
        let front: [u8; 256] = kani::any();
        page.0[..256].copy_from_slice(&front);

        let entry_count: u16 = kani::any();
        kani::assume(entry_count <= 4);
        page.0[12..14].copy_from_slice(&entry_count.to_le_bytes());

        let _ = OrdinaryHeader::decode_cached(&page);
        let expected_ref = if kani::any::<bool>() {
            Some(PageRef::new(kani::any(), kani::any()))
        } else {
            None
        };
        let _ = OrdinaryHeader::decode_verified_fast(&page, expected_ref);
        let _ = KvPageView::from_verified_cached(&page);
    }

    /// Proves `validate_legacy_kv` (full cell-by-cell legacy `Data` / `Branch` disk-admission
    /// validator) never panics or OOB-slices on arbitrary symbolic malformed pages.
    #[kani::proof]
    #[kani::unwind(4)]
    #[kani::stub(cmp_packed_nibbles, cmp_packed_nibbles_nondet_stub)]
    #[kani::stub(fast_cmp_equal_len_bytes, fast_cmp_equal_len_bytes_nondet_stub)]
    fn kani_validate_legacy_kv_malformed_never_panics() {
        let mut page = AlignedPage::zeroed();
        let front: [u8; 160] = kani::any();
        page.0[..160].copy_from_slice(&front);
        let tail: [u8; 96] = kani::any();
        page.0[PAGE_SIZE - 96..PAGE_SIZE].copy_from_slice(&tail);

        let kind = if kani::any::<bool>() {
            PageKind::Data
        } else {
            PageKind::Branch
        };
        let prefix_len: usize = kani::any();
        kani::assume(prefix_len <= 128);
        let prefix_bytes = prefix_len.div_ceil(2);
        let dir_start = ORDINARY_HEADER_LEN + prefix_bytes;
        let max_next_id = if kani::any::<bool>() {
            Some(kani::any())
        } else {
            None
        };
        // Concrete `n = 2` (exercising both slot 0 and strict key ordering at slot 1) so
        // `as_chunks::<6>()` constant-folds without 64-bit symbolic division by 6.
        let n = 2usize;
        let lo = dir_start + n * DIR_SLOT_BYTES;
        let hi: u16 = kani::any();
        kani::assume((hi as usize) >= lo && (hi as usize) <= PAGE_SIZE);
        let header = OrdinaryHeader {
            kind,
            tree_level: kani::any(),
            prefix_nibbles: prefix_len as u8,
            entry_count: n as u16,
            lo: lo as u16,
            hi,
            own_ref: PageRef::new(kani::any(), kani::any()),
            aux_ref: PageRef::new(kani::any(), kani::any()),
        };
        let _ = validate_legacy_kv(&page.0, &header, prefix_len, dir_start, n, max_next_id);
    }

    /// Proves `validate_branch_v3` (compact 12-byte `PageRef` `BranchV3` disk-admission validator)
    /// never panics or OOB-slices on arbitrary symbolic malformed pages.
    #[kani::proof]
    #[kani::unwind(4)]
    #[kani::stub(cmp_packed_nibbles, cmp_packed_nibbles_nondet_stub)]
    #[kani::stub(fast_cmp_equal_len_bytes, fast_cmp_equal_len_bytes_nondet_stub)]
    fn kani_validate_branch_v3_malformed_never_panics() {
        let mut page = AlignedPage::zeroed();
        let front: [u8; 160] = kani::any();
        page.0[..160].copy_from_slice(&front);
        let tail: [u8; 96] = kani::any();
        page.0[PAGE_SIZE - 96..PAGE_SIZE].copy_from_slice(&tail);

        let n: usize = match kani::any::<u8>() & 3 {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        let prefix_len: usize = kani::any();
        kani::assume(prefix_len <= 128);
        let prefix_bytes = prefix_len.div_ceil(2);
        let dir_start = ORDINARY_HEADER_LEN + prefix_bytes;
        let lo = dir_start + n * 4;
        let hi: u16 = kani::any();
        kani::assume((hi as usize) >= lo && (hi as usize) <= PAGE_SIZE);
        let header = OrdinaryHeader {
            kind: PageKind::BranchV3,
            tree_level: kani::any(),
            prefix_nibbles: prefix_len as u8,
            entry_count: n as u16,
            lo: lo as u16,
            hi,
            own_ref: PageRef::new(kani::any(), kani::any()),
            aux_ref: PageRef::new(kani::any(), kani::any()),
        };
        let max_next_id = if kani::any::<bool>() {
            Some(kani::any())
        } else {
            None
        };
        let _ = validate_branch_v3(&page.0, &header, prefix_len, dir_start, n, max_next_id);
    }

    /// Proves Format v5/v6 LEB128 varint `encode_varint_u64` -> `decode_varint_u64` round-trips
    /// bit-for-bit across ALL `2^64` `u64` values with `1 <= len <= 10`, and proves malformed
    /// varint & `validate_v5_value` inputs never panic or shift-overflow.
    #[kani::proof]
    #[kani::unwind(14)]
    fn kani_varint_u64_roundtrip_and_v5_value_bounds() {
        let v: u64 = kani::any();
        let mut buf = [0u8; 10];
        let written = encode_varint_u64(v, &mut buf);
        assert!((1..=10).contains(&written));
        assert_eq!(decode_varint_u64(&buf[..written]), Some((v, written)));

        // Malformed / truncated / overlong varint bytes must never panic or shift-overflow.
        let mal_len: usize = kani::any();
        kani::assume(mal_len <= 12);
        let raw: [u8; 12] = kani::any();
        let _ = decode_varint_u64(&raw[..mal_len]);

        let tag_raw: u8 = kani::any();
        let meta: u8 = kani::any();
        if let Ok(tag) = KeyTag::try_from(tag_raw) {
            let _ = validate_v5_value(tag, meta, &raw[..mal_len]);
        }
    }
}
