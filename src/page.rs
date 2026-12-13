#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

use thiserror::Error;

use crate::codec::{AccountState, CodecError, FlatAccountRow, FlatStorageRow};
use crate::key::{AccountHash, DbKey, H256, KeyError, KeyTag, MAX_NIBBLES, NibblePath, SlotHash, U256};
use crate::merkle_v2::{
    DEFAULT_STATE_ANCHOR_DEPTH, MptChildRef, StorageBucketAuth, V6_STATE_MAX_ADAPTIVE_DEPTH,
    V6_STATE_SPLIT_THRESHOLD, V6_STORAGE_MAX_ADAPTIVE_DEPTH, V6_STORAGE_SPLIT_THRESHOLD,
    compute_state_bucket_auth, compute_storage_bucket_auth,
};

pub const PAGE_SIZE: usize = 4096;
pub const PAGE_SHIFT: u8 = 12;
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
/// Format v7 (`FORMAT_MAJOR_V7 = 7`): Embedded Sparse Merkle Subtree Summary Footer inside 4 KiB
/// `DataV7` leaf pages. Preserves 100% of Format v6's co-located leaf-Merkle architecture +
/// `DataV5` compression + `FanOutPage`/`BranchV3` while packing compact sparse `BucketAuthRecord`
/// (`[MptChildRef; 16]` for non-empty nibbles only) into `[footer_off..4096)` using the reserved
/// `OrdinaryHeader` bytes `[18..22)`. Every 4 KiB NVMe leaf read delivers authenticated sibling
/// hashes into `S3FifoPageCache` for FREE (`0` extra RAM, `0` cold/post-checkpoint re-hashing).
pub const FORMAT_MAJOR_V7: u16 = 7;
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
const DATA_V5_RESERVED_MASK: u8 = 0x80;
/// `DataV7` footer `ctrl` flags:
/// - bit 7 (`0x80`): `0 = State (FlatAccount)`, `1 = Storage (FlatStorage)`
/// - bit 6 (`0x40`): `1 = Sparse ChildAuth (popcount(non_empty_mask) children)`
/// - bits `0..6` (`0x3F`): `prefix_depth` (`0..=63`)
pub const DATA_V7_FOOTER_FLAG_STORAGE: u8 = 0x80;
pub const DATA_V7_FOOTER_FLAG_SPARSE: u8 = 0x40;
pub const DATA_V7_FOOTER_DEPTH_MASK: u8 = 0x3F;
/// Minimum entries in a strictly-contained unsplit bucket to emit a `DataV7` `BucketAuthRecord`.
pub const MIN_V7_FOOTER_BUCKET_ENTRIES: usize = 4;
/// Maximum entries supported by stack-only `StorageBucketAuth` (`u8` child offsets).
pub const MAX_V7_FOOTER_BUCKET_ENTRIES: usize = 64;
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
    /// Format v7 prefix-compressed 4 KiB leaf page with optional embedded sparse Merkle subtree
    /// summary footer (`BucketAuthRecord`s) in `[footer_off..4096)` (bytes `[18..22)` of header).
    DataV7 = 7,
}

impl PageKind {
    #[inline]
    pub const fn is_data(self) -> bool {
        matches!(self, Self::Data | Self::DataV5 | Self::DataV7)
    }

    /// `true` for prefix-compressed `4 B`-slot leaf pages (`DataV5` and `DataV7`).
    #[inline]
    pub const fn is_compact_data(self) -> bool {
        matches!(self, Self::DataV5 | Self::DataV7)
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
            7 => Ok(Self::DataV7),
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
    UnexpectedKind { expected: PageKind, actual: PageKind },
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
    InvalidDirectoryBounds { lo: u16, hi: u16, expected_lo: usize },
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
    #[error("unsupported DataV7 footer flags: 0x{0:04x}")]
    UnsupportedFooterFlags(u16),
    #[error("invalid DataV7 footer: {0}")]
    InvalidFooter(&'static str),
    #[error("key error: {0}")]
    Key(#[from] KeyError),
}

/// Compute CRC32C over a 4,096-byte page with bytes `[crc_offset..crc_offset+4]` treated as zero.
pub fn page_crc32c(buf: &[u8; PAGE_SIZE], crc_offset: usize) -> u32 {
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
        if format_major != FORMAT_MAJOR
            && format_major != FORMAT_MAJOR_V2
            && format_major != FORMAT_MAJOR_V3
            && format_major != FORMAT_MAJOR_V4
            && format_major != FORMAT_MAJOR_V5
            && format_major != FORMAT_MAJOR_V6
            && format_major != FORMAT_MAJOR_V7
        {
            return Err(PageError::UnsupportedVersion {
                major: format_major,
                minor: FORMAT_MINOR,
            });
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
        // 20..24 required_features = 0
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
        if (major != FORMAT_MAJOR
            && major != FORMAT_MAJOR_V2
            && major != FORMAT_MAJOR_V3
            && major != FORMAT_MAJOR_V4
            && major != FORMAT_MAJOR_V5
            && major != FORMAT_MAJOR_V6
            && major != FORMAT_MAJOR_V7)
            || minor != FORMAT_MINOR
        {
            return Err(PageError::UnsupportedVersion { major, minor });
        }
        // Check required features immediately after CRC and version so a future feature that
        // extends `header_len` or other header fields reports `UnsupportedFeatures` rather than
        // looking like a corrupt fallback slot.
        let req_features = u32::from_le_bytes(b[20..24].try_into().unwrap());
        if req_features != 0 {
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
        if b[header_len as usize..PAGE_SIZE].iter().any(|&x| x != 0) {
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
    /// `DataV7` embedded Merkle footer byte offset (`[18..20)`). Always `PAGE_SIZE as u16`
    /// (`4096`) when no footer is present or for non-`DataV7` page kinds.
    pub footer_off: u16,
    /// `DataV7` footer flags (`[20..22)`). Currently must be `0` (fail-closed on unknown bits).
    pub footer_flags: u16,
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
        let (footer_off, footer_flags) = if kind == PageKind::DataV7 {
            (
                u16::from_le_bytes([b[18], b[19]]),
                u16::from_le_bytes([b[20], b[21]]),
            )
        } else {
            (PAGE_SIZE as u16, 0u16)
        };
        let own_ref = PageRef::decode(&b[24..40]);
        let aux_ref = PageRef::decode(&b[40..56]);
        Ok(Self {
            kind,
            tree_level,
            prefix_nibbles,
            entry_count,
            lo,
            hi,
            footer_off,
            footer_flags,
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
        let (footer_off, footer_flags) = if kind == PageKind::DataV7 {
            let f_off = u16::from_le_bytes([b[18], b[19]]);
            let f_flags = u16::from_le_bytes([b[20], b[21]]);
            if f_flags != 0 {
                return Err(PageError::UnsupportedFooterFlags(f_flags));
            }
            if b[22..24].iter().any(|&x| x != 0) || b[56..64].iter().any(|&x| x != 0) {
                return Err(PageError::NonZeroPadding);
            }
            if f_off as usize > PAGE_SIZE {
                return Err(PageError::InvalidFooter("footer_off exceeds PAGE_SIZE"));
            }
            (f_off, f_flags)
        } else {
            if b[18..24].iter().any(|&x| x != 0) || b[56..64].iter().any(|&x| x != 0) {
                return Err(PageError::NonZeroPadding);
            }
            (PAGE_SIZE as u16, 0u16)
        };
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
            footer_off,
            footer_flags,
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
        let (footer_off, footer_flags) = if kind == PageKind::DataV7 {
            (
                u16::from_le_bytes([b[18], b[19]]),
                u16::from_le_bytes([b[20], b[21]]),
            )
        } else {
            (PAGE_SIZE as u16, 0u16)
        };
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
            footer_off,
            footer_flags,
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
        if self.kind == PageKind::DataV7 {
            b[18..20].copy_from_slice(&self.footer_off.to_le_bytes());
            b[20..22].copy_from_slice(&self.footer_flags.to_le_bytes());
        }
        b[24..32].copy_from_slice(&self.own_ref.id.to_le_bytes());
        b[32..40].copy_from_slice(&self.own_ref.birth_generation.to_le_bytes());
        self.aux_ref.encode(&mut b[40..56]);
        let crc = page_crc32c(b, 8);
        b[8..12].copy_from_slice(&crc.to_le_bytes());
    }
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
        let suffix =
            NibblePath::from_packed_checked(&b[cell_offset..cell_offset + suffix_bytes], suffix_nibbles)
                .expect("validated cached branch suffix");
        DbKey {
            path: self.prefix.concat(&suffix).expect("validated cached branch path"),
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
#[inline]
fn cmp_packed_nibbles_common(a: &[u8], b: &[u8], common_nibbles: usize) -> Ordering {
    let full_bytes = common_nibbles >> 1;
    let ord = a[..full_bytes].cmp(&b[..full_bytes]);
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
        footer_off: PAGE_SIZE as u16,
        footer_flags: 0,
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
    if compact_v5 {
        encode_data_v5_page(own_ref, entries)
    } else {
        encode_data_page(own_ref, entries)
    }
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
            let use_dict =
                run_len >= 2 && owner_count < 255 && last_dict_acct != Some(acct_bytes);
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
            let (_, val_cell_bytes) = v5_encoded_value_meta(k.tag, v);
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
fn varint_u64_len(mut v: u64) -> usize {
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
                (DATA_V5_FLAG_GEN_VARINT, varint_u64_len(sgen) + (val.len() - 8))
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
    let mut owners: Vec<NibblePath> = Vec::new();
    let mut entry_owner_idx: Vec<Option<u8>> = vec![None; n];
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
                if j - i >= 2 && owners.len() < 255 && last_dict_acct != Some(acct_bytes) {
                    let oidx = owners.len() as u8;
                    owners.push(k.path.slice(prefix_len, 64));
                    last_dict_acct = Some(acct_bytes);
                    for slot in &mut entry_owner_idx[i..j] {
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
    let dir_start = owner_dict_start + owners.len() * owner_suffix_bytes;
    let lo = dir_start + n * DATA_V5_SLOT_BYTES;

    let mut total_cells = 0usize;
    let mut val_plans: Vec<(u8, usize)> = Vec::with_capacity(n);
    for (idx, (k, v)) in entries.iter().enumerate() {
        let key_cell_bytes = if entry_owner_idx[idx].is_some() {
            if k.tag == KeyTag::FlatAccount { 0 } else { 32 }
        } else {
            (k.path.len() - prefix_len).div_ceil(2)
        };
        let plan = v5_encoded_value_meta(k.tag, v);
        val_plans.push(plan);
        total_cells += key_cell_bytes + plan.1;
    }
    if lo + total_cells > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells,
        });
    }

    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    b[ORDINARY_HEADER_LEN..prefix_end].copy_from_slice(prefix_bytes);
    b[prefix_end] = owners.len() as u8;
    for (oidx, ow) in owners.iter().enumerate() {
        let dst_off = owner_dict_start + oidx * owner_suffix_bytes;
        b[dst_off..dst_off + owner_suffix_bytes].copy_from_slice(ow.packed_bytes());
    }

    let mut cursor = PAGE_SIZE;
    for (i, ((k, v), (vflags, vlen))) in entries.iter().zip(val_plans).enumerate() {
        let (aux_byte, owner_flag, key_cell_bytes) = if let Some(oidx) = entry_owner_idx[i] {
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
            let suffix = k.path.slice(prefix_len, k.path.len());
            b[cursor..cursor + key_cell_bytes].copy_from_slice(suffix.packed_bytes());
        }
        encode_v5_value_into(
            k.tag,
            v,
            vflags,
            &mut b[cursor + key_cell_bytes..cursor + cell_len],
        );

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
        footer_off: PAGE_SIZE as u16,
        footer_flags: 0,
        own_ref,
        aux_ref: PageRef::NULL,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Optional adjacent-leaf boundary proof supplied to [`encode_data_v7_page`] so even the first
/// and last unsplit buckets on a 4 KiB `DataV7` leaf page can be mathematically proven strictly
/// single-page contained (zero stale or partial `BucketAuthRecord`s ever!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeafBoundaryProof {
    /// Largest key on the immediately preceding leaf page (`None` if unknown).
    pub prev_max_key: Option<DbKey>,
    /// Smallest key on the immediately following leaf page (`None` if unknown).
    pub next_min_key: Option<DbKey>,
    /// `true` iff this leaf is the globally leftmost leaf of the tree.
    pub is_leftmost: bool,
    /// `true` iff this leaf is the globally rightmost leaf of the tree.
    pub is_rightmost: bool,
}

impl LeafBoundaryProof {
    pub const INTERIOR_ONLY: Self = Self {
        prev_max_key: None,
        next_min_key: None,
        is_leftmost: false,
        is_rightmost: false,
    };

    pub const SINGLE_LEAF_TREE: Self = Self {
        prev_max_key: None,
        next_min_key: None,
        is_leftmost: true,
        is_rightmost: true,
    };
}

/// Decoded `DataV7` embedded sparse Merkle footer record for one strictly-contained unsplit bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketAuthRecord {
    pub is_storage: bool,
    pub prefix_depth: u8,
    pub first_slot_idx: u16,
    pub end_slot_idx: u16,
    pub storage_gen: u64,
    pub auth: StorageBucketAuth,
}

impl BucketAuthRecord {
    fn validate_for_encode(&self, entry_count: usize) -> Result<(), PageError> {
        if self.prefix_depth >= 64 {
            return Err(PageError::InvalidFooter("prefix_depth >= 64"));
        }
        let first = self.first_slot_idx as usize;
        let end = self.end_slot_idx as usize;
        if first >= end || end > entry_count {
            return Err(PageError::InvalidFooter("slot range out of bounds"));
        }
        if self.auth.non_empty_mask == 0 {
            return Err(PageError::InvalidFooter("empty non_empty_mask"));
        }
        for nib in 0..16usize {
            let start = self.auth.child_offsets[nib];
            let next = self.auth.child_offsets[nib + 1];
            if next < start {
                return Err(PageError::InvalidFooter("non-monotonic child_offsets"));
            }
            let cnt = next - start;
            if (self.auth.non_empty_mask & (1u16 << nib)) != 0 {
                if cnt == 0 {
                    return Err(PageError::InvalidFooter("zero child count for set nibble"));
                }
                match self.auth.child_refs[nib] {
                    MptChildRef::Hash(_) => {}
                    MptChildRef::Inline { len, .. } if (1..=31).contains(&len) => {}
                    _ => {
                        return Err(PageError::InvalidFooter(
                            "invalid child MptChildRef for set nibble",
                        ));
                    }
                }
            } else if cnt != 0 {
                return Err(PageError::InvalidFooter(
                    "non-zero child count for clear nibble",
                ));
            }
        }
        Ok(())
    }

    /// Exact serialized byte length of this record inside `[footer_off + 4 .. PAGE_SIZE)`.
    #[inline]
    pub fn encoded_len(&self) -> usize {
        let mut len = 8usize;
        if self.is_storage {
            len += varint_u64_len(self.storage_gen);
        }
        let mut mask = self.auth.non_empty_mask;
        while mask != 0 {
            let nib = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let ref_len = match self.auth.child_refs[nib] {
                MptChildRef::Hash(_) => 32usize,
                MptChildRef::Inline { len, .. } => len as usize,
                MptChildRef::Empty => 0usize,
            };
            len += 2 + ref_len;
        }
        len
    }

    fn encode_into(&self, dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        let ctrl = (if self.is_storage {
            DATA_V7_FOOTER_FLAG_STORAGE
        } else {
            0
        }) | DATA_V7_FOOTER_FLAG_SPARSE
            | (self.prefix_depth & DATA_V7_FOOTER_DEPTH_MASK);
        dst[pos] = ctrl;
        dst[pos + 1] = 0;
        dst[pos + 2..pos + 4].copy_from_slice(&self.first_slot_idx.to_le_bytes());
        dst[pos + 4..pos + 6].copy_from_slice(&self.end_slot_idx.to_le_bytes());
        dst[pos + 6..pos + 8].copy_from_slice(&self.auth.non_empty_mask.to_le_bytes());
        pos += 8;
        if self.is_storage {
            pos += encode_varint_u64(self.storage_gen, &mut dst[pos..]);
        }
        let mut mask = self.auth.non_empty_mask;
        while mask != 0 {
            let nib = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let cnt = self.auth.child_offsets[nib + 1] - self.auth.child_offsets[nib];
            dst[pos] = cnt;
            match self.auth.child_refs[nib] {
                MptChildRef::Hash(h) => {
                    dst[pos + 1] = 32;
                    dst[pos + 2..pos + 34].copy_from_slice(&h.0);
                    pos += 34;
                }
                MptChildRef::Inline { len, bytes } => {
                    let l = len as usize;
                    dst[pos + 1] = len;
                    dst[pos + 2..pos + 2 + l].copy_from_slice(&bytes[..l]);
                    pos += 2 + l;
                }
                MptChildRef::Empty => unreachable!("non_empty_mask bit set for Empty child"),
            }
        }
        pos
    }
}

#[inline]
fn v7_state_prefix_bounds(prefix: NibblePath) -> (DbKey, DbKey) {
    let mut lo_packed = [0u8; 32];
    let mut hi_packed = [0xffu8; 32];
    let p_len = prefix.len();
    for i in 0..p_len {
        let nib = prefix.get(i);
        if (i & 1) == 0 {
            lo_packed[i >> 1] = nib << 4;
            hi_packed[i >> 1] = (nib << 4) | 0x0f;
        } else {
            lo_packed[i >> 1] |= nib;
            hi_packed[i >> 1] = (hi_packed[i >> 1] & 0xf0) | nib;
        }
    }
    (
        DbKey {
            path: NibblePath::from_packed_checked(&lo_packed, 64).expect("64-nibble lo"),
            tag: KeyTag::FlatAccount,
        },
        DbKey {
            path: NibblePath::from_packed_checked(&hi_packed, 64).expect("64-nibble hi"),
            tag: KeyTag::FlatAccount,
        },
    )
}

#[inline]
fn v7_storage_prefix_bounds(acct: AccountHash, prefix: NibblePath) -> (DbKey, DbKey) {
    let mut lo_slot = [0u8; 32];
    let mut hi_slot = [0xffu8; 32];
    let p_len = prefix.len();
    for i in 0..p_len {
        let nib = prefix.get(i);
        if (i & 1) == 0 {
            lo_slot[i >> 1] = nib << 4;
            hi_slot[i >> 1] = (nib << 4) | 0x0f;
        } else {
            lo_slot[i >> 1] |= nib;
            hi_slot[i >> 1] = (hi_slot[i >> 1] & 0xf0) | nib;
        }
    }
    (
        DbKey::flat_storage(acct, SlotHash(H256(lo_slot))),
        DbKey::flat_storage(acct, SlotHash(H256(hi_slot))),
    )
}

#[inline]
fn v7_is_strictly_contained(
    entries: &[(DbKey, &[u8])],
    first: usize,
    end: usize,
    lo_key: &DbKey,
    hi_key: &DbKey,
    boundary: &LeafBoundaryProof,
) -> bool {
    let left_ok = if first > 0 {
        entries[first - 1].0 < *lo_key
    } else {
        boundary.is_leftmost || boundary.prev_max_key.is_some_and(|pk| pk < *lo_key)
    };
    if !left_ok {
        return false;
    }
    if end < entries.len() {
        entries[end].0 > *hi_key
    } else {
        boundary.is_rightmost || boundary.next_min_key.is_some_and(|nk| nk > *hi_key)
    }
}

#[derive(Clone, Copy)]
struct V7BucketCandidate {
    is_storage: bool,
    depth: u8,
    first: usize,
    end: usize,
    storage_gen: u64,
    est_bytes: usize,
}

fn discover_v7_storage_candidates(
    entries: &[(DbKey, &[u8])],
    mut slice_start: usize,
    slice_end: usize,
    acct: AccountHash,
    depth: usize,
    boundary: &LeafBoundaryProof,
    out: &mut Vec<V7BucketCandidate>,
) {
    if slice_start >= slice_end || depth > V6_STORAGE_MAX_ADAPTIVE_DEPTH {
        return;
    }
    // Check if an explicit co-located `StorageMerkleAnchor(acct, prefix)` sits at `slice_start`.
    let has_anchor_at_depth = entries[slice_start].0.tag == KeyTag::StorageMerkleAnchor
        && entries[slice_start].0.path.len() == 64 + depth;
    if has_anchor_at_depth {
        slice_start += 1;
        if slice_start >= slice_end {
            return;
        }
    }

    if !has_anchor_at_depth {
        let all_flat_storage = entries[slice_start..slice_end]
            .iter()
            .all(|(k, _)| k.tag == KeyTag::FlatStorage);
        let count = slice_end - slice_start;
        if all_flat_storage && count > 0 {
            let prefix = entries[slice_start].0.path.slice(64, 64 + depth);
            let (lo, hi) = v7_storage_prefix_bounds(acct, prefix);
            let contained =
                v7_is_strictly_contained(entries, slice_start, slice_end, &lo, &hi, boundary);
            if contained
                && (count <= V6_STORAGE_SPLIT_THRESHOLD || depth == V6_STORAGE_MAX_ADAPTIVE_DEPTH)
            {
                if (MIN_V7_FOOTER_BUCKET_ENTRIES..=MAX_V7_FOOTER_BUCKET_ENTRIES).contains(&count) {
                    // Verify uniform `storage_generation` across all slots in `[slice_start..slice_end)`.
                    let mut uniform_gen: Option<u64> = None;
                    let mut valid = true;
                    let mut mask = 0u16;
                    for (k, v) in &entries[slice_start..slice_end] {
                        let Ok(row) = FlatStorageRow::decode(v) else {
                            valid = false;
                            break;
                        };
                        match uniform_gen {
                            None => uniform_gen = Some(row.storage_generation),
                            Some(g) if g == row.storage_generation => {}
                            Some(_) => {
                                valid = false;
                                break;
                            }
                        }
                        mask |= 1u16 << (k.path.get(64 + depth) as usize);
                    }
                    if valid
                        && mask != 0
                        && let Some(sgen) = uniform_gen
                    {
                        let est_bytes =
                            8 + varint_u64_len(sgen) + (mask.count_ones() as usize) * 34;
                        out.push(V7BucketCandidate {
                            is_storage: true,
                            depth: depth as u8,
                            first: slice_start,
                            end: slice_end,
                            storage_gen: sgen,
                            est_bytes,
                        });
                    }
                }
                return;
            }
        }
    }

    if depth >= V6_STORAGE_MAX_ADAPTIVE_DEPTH {
        return;
    }

    let mut cur = slice_start;
    while cur < slice_end {
        if entries[cur].0.path.len() <= 64 + depth {
            cur += 1;
            continue;
        }
        let nib = entries[cur].0.path.get(64 + depth);
        let sub_start = cur;
        cur += 1;
        while cur < slice_end
            && entries[cur].0.path.len() > 64 + depth
            && entries[cur].0.path.get(64 + depth) == nib
        {
            cur += 1;
        }
        discover_v7_storage_candidates(entries, sub_start, cur, acct, depth + 1, boundary, out);
    }
}

fn discover_v7_state_candidates(
    entries: &[(DbKey, &[u8])],
    mut slice_start: usize,
    slice_end: usize,
    depth: usize,
    boundary: &LeafBoundaryProof,
    out: &mut Vec<V7BucketCandidate>,
) {
    if slice_start >= slice_end || depth > V6_STATE_MAX_ADAPTIVE_DEPTH {
        return;
    }
    let has_anchor_at_depth = entries[slice_start].0.tag == KeyTag::StateMerkleAnchor
        && entries[slice_start].0.path.len() == depth;
    if has_anchor_at_depth {
        slice_start += 1;
        if slice_start >= slice_end {
            return;
        }
    }

    if !has_anchor_at_depth {
        let mut all_flat_account = true;
        let mut acct_count = 0usize;
        for (k, _) in &entries[slice_start..slice_end] {
            if k.tag == KeyTag::FlatAccount {
                acct_count += 1;
            } else {
                all_flat_account = false;
            }
        }
        if acct_count > 0 {
            let prefix = entries[slice_start].0.path.slice(0, depth);
            let (lo, hi) = v7_state_prefix_bounds(prefix);
            let contained =
                v7_is_strictly_contained(entries, slice_start, slice_end, &lo, &hi, boundary);
            if contained
                && (acct_count <= V6_STATE_SPLIT_THRESHOLD || depth == V6_STATE_MAX_ADAPTIVE_DEPTH)
            {
                if all_flat_account
                    && (MIN_V7_FOOTER_BUCKET_ENTRIES..=MAX_V7_FOOTER_BUCKET_ENTRIES)
                        .contains(&acct_count)
                {
                    let mut mask = 0u16;
                    let mut valid = true;
                    for (k, v) in &entries[slice_start..slice_end] {
                        if FlatAccountRow::decode_for_format(v, true).is_err() {
                            valid = false;
                            break;
                        }
                        mask |= 1u16 << (k.path.get(depth) as usize);
                    }
                    if valid && mask != 0 {
                        let est_bytes = 8 + (mask.count_ones() as usize) * 34;
                        out.push(V7BucketCandidate {
                            is_storage: false,
                            depth: depth as u8,
                            first: slice_start,
                            end: slice_end,
                            storage_gen: 0,
                            est_bytes,
                        });
                    }
                }
                return;
            }
        }
    }

    if depth >= V6_STATE_MAX_ADAPTIVE_DEPTH {
        return;
    }

    let mut cur = slice_start;
    while cur < slice_end {
        if entries[cur].0.path.len() <= depth {
            cur += 1;
            continue;
        }
        let nib = entries[cur].0.path.get(depth);
        let sub_start = cur;
        cur += 1;
        while cur < slice_end
            && entries[cur].0.path.len() > depth
            && entries[cur].0.path.get(depth) == nib
        {
            cur += 1;
        }
        discover_v7_state_candidates(entries, sub_start, cur, depth + 1, boundary, out);
    }
}

fn collect_v7_footer_records(
    entries: &[(DbKey, &[u8])],
    free_bytes: usize,
    boundary: &LeafBoundaryProof,
) -> Vec<BucketAuthRecord> {
    if entries.len() < MIN_V7_FOOTER_BUCKET_ENTRIES || free_bytes < 4 + 8 + 4 * 3 {
        return Vec::new();
    }
    let mut candidates: Vec<V7BucketCandidate> = Vec::new();
    let n = entries.len();

    // 1. Storage candidates: group maximal runs of `(StorageMerkleAnchor | FlatStorage)` per account.
    let mut i = 0usize;
    while i < n {
        let k = entries[i].0;
        if matches!(k.tag, KeyTag::FlatStorage | KeyTag::StorageMerkleAnchor) {
            let acct_bytes: [u8; 32] = k.path.packed_bytes()[0..32].try_into().unwrap();
            let acct = AccountHash(H256(acct_bytes));
            let mut j = i + 1;
            while j < n {
                let kj = entries[j].0;
                if matches!(kj.tag, KeyTag::FlatStorage | KeyTag::StorageMerkleAnchor)
                    && kj.path.packed_bytes()[0..32] == acct_bytes
                {
                    j += 1;
                } else {
                    break;
                }
            }
            discover_v7_storage_candidates(entries, i, j, acct, 0, boundary, &mut candidates);
            i = j;
        } else {
            i += 1;
        }
    }

    // 2. State candidates: group entries by `DEFAULT_STATE_ANCHOR_DEPTH` (3-nibble) prefix.
    let mut s = 0usize;
    while s < n {
        if entries[s].0.path.len() < DEFAULT_STATE_ANCHOR_DEPTH {
            s += 1;
            continue;
        }
        let p3 = entries[s].0.path.slice(0, DEFAULT_STATE_ANCHOR_DEPTH);
        let mut e = s + 1;
        while e < n
            && entries[e].0.path.len() >= DEFAULT_STATE_ANCHOR_DEPTH
            && entries[e].0.path.slice(0, DEFAULT_STATE_ANCHOR_DEPTH) == p3
        {
            e += 1;
        }
        discover_v7_state_candidates(
            entries,
            s,
            e,
            DEFAULT_STATE_ANCHOR_DEPTH,
            boundary,
            &mut candidates,
        );
        s = e;
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Sort candidates by highest entry count descending (maximizing clean-sibling Keccak savings
    // per byte of free space) if total estimated footer size exceeds `free_bytes`.
    let total_est: usize = 4 + candidates.iter().map(|c| c.est_bytes).sum::<usize>();
    if total_est > free_bytes {
        candidates.sort_by(|a, b| {
            (b.end - b.first)
                .cmp(&(a.end - a.first))
                .then_with(|| a.est_bytes.cmp(&b.est_bytes))
                .then_with(|| a.first.cmp(&b.first))
        });
    }

    let mut budget = free_bytes.saturating_sub(4);
    let mut selected: Vec<BucketAuthRecord> = Vec::new();
    let mut slot_buf: Vec<(NibblePath, U256)> = Vec::new();
    let mut acct_buf: Vec<(NibblePath, AccountState)> = Vec::new();

    for cand in candidates {
        // Quick lower-bound check before spending Keccak CPU.
        if cand.est_bytes > budget && 8 + (if cand.is_storage { 1 } else { 0 }) + 3 > budget {
            continue;
        }
        let auth = if cand.is_storage {
            slot_buf.clear();
            for (k, v) in &entries[cand.first..cand.end] {
                let Ok(row) = FlatStorageRow::decode(v) else {
                    slot_buf.clear();
                    break;
                };
                slot_buf.push((k.path.slice(64, 128), row.value));
            }
            if slot_buf.len() != cand.end - cand.first {
                continue;
            }
            compute_storage_bucket_auth(cand.depth as usize, &slot_buf)
        } else {
            acct_buf.clear();
            for (k, v) in &entries[cand.first..cand.end] {
                let Ok((row, _)) = FlatAccountRow::decode_for_format(v, true) else {
                    acct_buf.clear();
                    break;
                };
                acct_buf.push((k.path, row.account));
            }
            if acct_buf.len() != cand.end - cand.first {
                continue;
            }
            compute_state_bucket_auth(cand.depth as usize, &acct_buf)
        };
        let rec = BucketAuthRecord {
            is_storage: cand.is_storage,
            prefix_depth: cand.depth,
            first_slot_idx: cand.first as u16,
            end_slot_idx: cand.end as u16,
            storage_gen: cand.storage_gen,
            auth,
        };
        let rec_bytes = rec.encoded_len();
        if rec_bytes <= budget {
            budget -= rec_bytes;
            selected.push(rec);
        }
    }

    // Enforce strictly ascending, disjoint directory-index order required by DataV7 wire format.
    selected.sort_by_key(|r| r.first_slot_idx);
    debug_assert!(selected.windows(2).all(|w| w[0].end_slot_idx <= w[1].first_slot_idx));
    selected
}

/// Encode a sorted Format v7 `DataV7` leaf page (`level 0`) with an embedded sparse Merkle subtree
/// summary footer packed strictly into the remaining free space `[lo..hi)` (never overflowing 4 KiB).
pub fn encode_data_v7_page(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    boundary: LeafBoundaryProof,
) -> Result<AlignedPage, PageError> {
    encode_data_v7_page_inner(own_ref, entries, Some(boundary), None)
}

/// Encode a sorted Format v7 `DataV7` leaf page with explicit caller-supplied footer records
/// (used for deterministic round-trip and negative/corruption tests).
pub fn encode_data_v7_page_with_records(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    explicit_records: &[BucketAuthRecord],
) -> Result<AlignedPage, PageError> {
    encode_data_v7_page_inner(own_ref, entries, None, Some(explicit_records))
}

fn encode_data_v7_page_inner(
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    auto_boundary: Option<LeafBoundaryProof>,
    explicit_records: Option<&[BucketAuthRecord]>,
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

    let n = entries.len();
    let prefix = common_prefix_of_sorted_keys(n, |i| entries[i].0);
    let prefix_len = prefix.len();
    let prefix_bytes = prefix.packed_bytes();
    let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes.len();

    let can_use_dict = prefix_len <= 60;
    let owner_suffix_bytes = if can_use_dict {
        (64 - prefix_len).div_ceil(2)
    } else {
        0
    };
    let mut owners: Vec<NibblePath> = Vec::new();
    let mut entry_owner_idx: Vec<Option<u8>> = vec![None; n];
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
                if j - i >= 2 && owners.len() < 255 && last_dict_acct != Some(acct_bytes) {
                    let oidx = owners.len() as u8;
                    owners.push(k.path.slice(prefix_len, 64));
                    last_dict_acct = Some(acct_bytes);
                    for slot in &mut entry_owner_idx[i..j] {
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
    let dir_start = owner_dict_start + owners.len() * owner_suffix_bytes;
    let lo = dir_start + n * DATA_V5_SLOT_BYTES;

    let mut total_cells = 0usize;
    let mut val_plans: Vec<(u8, usize)> = Vec::with_capacity(n);
    for (idx, (k, v)) in entries.iter().enumerate() {
        let key_cell_bytes = if entry_owner_idx[idx].is_some() {
            if k.tag == KeyTag::FlatAccount { 0 } else { 32 }
        } else {
            (k.path.len() - prefix_len).div_ceil(2)
        };
        let plan = v5_encoded_value_meta(k.tag, v);
        val_plans.push(plan);
        total_cells += key_cell_bytes + plan.1;
    }
    if lo + total_cells > PAGE_SIZE {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells,
        });
    }

    let free_bytes = PAGE_SIZE - lo - total_cells;
    let auto_recs: Vec<BucketAuthRecord>;
    let footer_records: &[BucketAuthRecord] = if let Some(recs) = explicit_records {
        for rec in recs {
            rec.validate_for_encode(n)?;
        }
        recs
    } else if let Some(boundary) = auto_boundary {
        auto_recs = collect_v7_footer_records(entries, free_bytes, &boundary);
        &auto_recs
    } else {
        &[]
    };

    let footer_len = if footer_records.is_empty() {
        0usize
    } else {
        4 + footer_records.iter().map(BucketAuthRecord::encoded_len).sum::<usize>()
    };
    let (actual_footer_records, footer_off) = if footer_len > 0 && footer_len <= free_bytes {
        (footer_records, PAGE_SIZE - footer_len)
    } else if explicit_records.is_some() && footer_len > free_bytes {
        return Err(PageError::PageOverflow {
            needed: lo + total_cells + footer_len,
        });
    } else {
        (&[][..], PAGE_SIZE)
    };

    let mut page = AlignedPage::zeroed();
    let b = &mut page.0;
    b[ORDINARY_HEADER_LEN..prefix_end].copy_from_slice(prefix_bytes);
    b[prefix_end] = owners.len() as u8;
    for (oidx, ow) in owners.iter().enumerate() {
        let dst_off = owner_dict_start + oidx * owner_suffix_bytes;
        b[dst_off..dst_off + owner_suffix_bytes].copy_from_slice(ow.packed_bytes());
    }

    // Write footer in `[footer_off..PAGE_SIZE)` if present.
    if !actual_footer_records.is_empty() {
        let mut fpos = footer_off;
        b[fpos..fpos + 2].copy_from_slice(&(actual_footer_records.len() as u16).to_le_bytes());
        b[fpos + 2..fpos + 4].copy_from_slice(&0u16.to_le_bytes());
        fpos += 4;
        for rec in actual_footer_records {
            fpos += rec.encode_into(&mut b[fpos..]);
        }
        debug_assert_eq!(fpos, PAGE_SIZE);
    }

    // Pack cells strictly downward starting from `footer_off` (`cell_end(0) == footer_off`).
    let mut cursor = footer_off;
    for (i, ((k, v), (vflags, vlen))) in entries.iter().zip(val_plans).enumerate() {
        let (aux_byte, owner_flag, key_cell_bytes) = if let Some(oidx) = entry_owner_idx[i] {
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
            let suffix = k.path.slice(prefix_len, k.path.len());
            b[cursor..cursor + key_cell_bytes].copy_from_slice(suffix.packed_bytes());
        }
        encode_v5_value_into(
            k.tag,
            v,
            vflags,
            &mut b[cursor + key_cell_bytes..cursor + cell_len],
        );

        let slot_off = dir_start + i * DATA_V5_SLOT_BYTES;
        b[slot_off..slot_off + 2].copy_from_slice(&(cursor as u16).to_le_bytes());
        b[slot_off + 2] = aux_byte;
        b[slot_off + 3] = (k.tag as u8) | owner_flag | vflags;
    }

    let header = OrdinaryHeader {
        kind: PageKind::DataV7,
        tree_level: 0,
        prefix_nibbles: prefix_len as u8,
        entry_count: n as u16,
        lo: lo as u16,
        hi: cursor as u16,
        footer_off: footer_off as u16,
        footer_flags: 0,
        own_ref,
        aux_ref: PageRef::NULL,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Format-aware data leaf page encoder supporting `Data` (`compact_v5 = false`), `DataV5`
/// (`compact_v5 = true, embed_v7 = false`), and `DataV7` (`compact_v5 = true, embed_v7 = true`).
pub fn encode_data_page_for_format_v7(
    compact_v5: bool,
    embed_v7: bool,
    own_ref: PageRef,
    entries: &[(DbKey, &[u8])],
    boundary: LeafBoundaryProof,
) -> Result<AlignedPage, PageError> {
    if embed_v7 {
        encode_data_v7_page(own_ref, entries, boundary)
    } else if compact_v5 {
        encode_data_v5_page(own_ref, entries)
    } else {
        encode_data_page(own_ref, entries)
    }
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
        footer_off: PAGE_SIZE as u16,
        footer_flags: 0,
        own_ref,
        aux_ref,
    };
    header.write_to(&mut page);
    Ok(page)
}

/// Verified borrowed view over a `DataPage`, `DataV5`, `BranchPage`, or `BranchV3`.
#[derive(Clone, Debug)]
pub struct KvPageView<'a> {
    pub header: OrdinaryHeader,
    pub prefix: NibblePath,
    page: &'a AlignedPage,
    dir_start: usize,
    owner_count: u8,
    owner_dict_start: usize,
    owner_suffix_bytes: usize,
}

impl<'a> KvPageView<'a> {
    #[inline]
    fn compute_v5_layout(
        page: &'a AlignedPage,
        header: &OrdinaryHeader,
    ) -> Result<(NibblePath, usize, u8, usize, usize), PageError> {
        let prefix_len = header.prefix_nibbles as usize;
        let prefix_bytes_len = prefix_len.div_ceil(2);
        let prefix_end = ORDINARY_HEADER_LEN + prefix_bytes_len;
        let prefix = NibblePath::from_packed_checked(&page.0[ORDINARY_HEADER_LEN..prefix_end], prefix_len)?;
        if header.kind.is_compact_data() {
            let owner_count = page.0[prefix_end];
            let owner_dict_start = prefix_end + 1;
            let owner_suffix_bytes = if owner_count > 0 {
                (64 - prefix_len).div_ceil(2)
            } else {
                0
            };
            let dir_start = owner_dict_start + (owner_count as usize) * owner_suffix_bytes;
            Ok((prefix, dir_start, owner_count, owner_dict_start, owner_suffix_bytes))
        } else {
            Ok((prefix, prefix_end, 0, 0, 0))
        }
    }

    /// Construct a `KvPageView` over an immutable page already admitted to `S3FifoPageCache`
    /// after passing full [`KvPageView::decode`] CRC32C + structural verification.
    /// Avoids recomputing CRC32C and rescanning all `n` directory cells on every cache hit!
    pub fn from_verified_cached(page: &'a AlignedPage) -> Result<Self, PageError> {
        let header = OrdinaryHeader::decode_cached(page)?;
        let (prefix, dir_start, owner_count, owner_dict_start, owner_suffix_bytes) =
            Self::compute_v5_layout(page, &header)?;
        Ok(Self {
            header,
            prefix,
            page,
            dir_start,
            owner_count,
            owner_dict_start,
            owner_suffix_bytes,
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
            PageKind::Data | PageKind::DataV5 | PageKind::DataV7 => {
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
        let is_data_v5 = header.kind.is_compact_data();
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
        let prefix = NibblePath::from_packed_checked(&b[ORDINARY_HEADER_LEN..prefix_end], prefix_len)?;

        let (dir_start, owner_count, owner_dict_start, owner_suffix_bytes) = if is_data_v5 {
            if prefix_end >= PAGE_SIZE {
                return Err(PageError::InvalidDirectoryBounds {
                    lo: header.lo,
                    hi: header.hi,
                    expected_lo: prefix_end + 1,
                });
            }
            let oc = b[prefix_end];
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
            for oi in 0..oc as usize {
                let off = od_start + oi * os_bytes;
                let cur = &b[off..off + os_bytes];
                check_packed_nibbles_zero_pad(cur, os_nibbles)?;
                if oi > 0 {
                    let prev_off = off - os_bytes;
                    if &b[prev_off..prev_off + os_bytes] >= cur {
                        return Err(PageError::KeysOutOfOrder(oi));
                    }
                }
            }
            (ds, oc, od_start, os_bytes)
        } else {
            (prefix_end, 0, 0, 0)
        };

        let cell_area_end = header.footer_off as usize;
        let expected_lo = dir_start + n * slot_bytes;
        if expected_lo > PAGE_SIZE
            || header.lo as usize != expected_lo
            || header.hi < header.lo
            || header.hi as usize > cell_area_end
            || cell_area_end > PAGE_SIZE
        {
            return Err(PageError::InvalidDirectoryBounds {
                lo: header.lo,
                hi: header.hi,
                expected_lo,
            });
        }

        if b[header.lo as usize..header.hi as usize]
            .iter()
            .any(|&x| x != 0)
        {
            return Err(PageError::NonZeroPadding);
        }

        // Verify tight downward cell packing, suffix validity, strict ordering, and child refs
        // completely in-place (zero `NibblePath` copies, zero `prefix.concat` shifts, zero
        // `DataV5` value scratch writes — 100% identical structural & error semantics!).
        let mut expected_end = cell_area_end;
        if is_data_v5 {
            #[derive(Clone, Copy)]
            enum PrevV5Key {
                Dict {
                    owner_idx: u8,
                    tag: KeyTag,
                    slot_start: usize,
                },
                Raw {
                    start: usize,
                    nibbles: usize,
                    bytes_len: usize,
                    tag: KeyTag,
                },
            }
            let os_nibbles = 64usize.saturating_sub(prefix_len);
            let reconstruct_v5_key = |entry: PrevV5Key| -> DbKey {
                match entry {
                    PrevV5Key::Dict {
                        owner_idx,
                        tag,
                        slot_start,
                    } => {
                        let ow_off =
                            owner_dict_start + (owner_idx as usize) * owner_suffix_bytes;
                        let ow_suffix = NibblePath::from_packed_checked(
                            &b[ow_off..ow_off + owner_suffix_bytes],
                            os_nibbles,
                        )
                        .expect("validated owner dict");
                        let acct_path = prefix.concat(&ow_suffix).expect("validated prefix+owner");
                        if tag == KeyTag::FlatAccount {
                            DbKey {
                                path: acct_path,
                                tag,
                            }
                        } else {
                            let mut full_bytes = [0u8; 64];
                            full_bytes[..32].copy_from_slice(&acct_path.packed_bytes()[..32]);
                            full_bytes[32..64].copy_from_slice(&b[slot_start..slot_start + 32]);
                            let full_path =
                                NibblePath::from_packed_checked(&full_bytes, 128).unwrap();
                            DbKey {
                                path: full_path,
                                tag,
                            }
                        }
                    }
                    PrevV5Key::Raw {
                        start,
                        nibbles,
                        bytes_len,
                        tag,
                    } => {
                        let suffix =
                            NibblePath::from_packed_checked(&b[start..start + bytes_len], nibbles)
                                .expect("validated suffix");
                        DbKey {
                            path: prefix.concat(&suffix).expect("validated prefix+suffix"),
                            tag,
                        }
                    }
                }
            };

            let mut prev_v5: Option<PrevV5Key> = None;
            for i in 0..n {
                let slot_off = dir_start + i * DATA_V5_SLOT_BYTES;
                let cell_offset = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]);
                let aux_byte = b[slot_off + 2];
                let meta = b[slot_off + 3];
                if (meta & DATA_V5_RESERVED_MASK) != 0 {
                    return Err(PageError::NonZeroPadding);
                }
                let tag = KeyTag::try_from(meta & 0x07)?;
                let start = cell_offset as usize;
                if start > expected_end || start < header.hi as usize {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: 0,
                    });
                }
                let len = expected_end - start;
                expected_end = start;

                let uses_owner_dict = (meta & DATA_V5_FLAG_OWNER_DICT) != 0;
                let (cur_key, key_cell_bytes) = if uses_owner_dict {
                    if !matches!(tag, KeyTag::FlatAccount | KeyTag::FlatStorage)
                        || aux_byte >= owner_count
                    {
                        return Err(PageError::InvalidCellLayout {
                            index: i,
                            offset: cell_offset,
                            len: len as u16,
                        });
                    }
                    if tag == KeyTag::FlatAccount {
                        (
                            PrevV5Key::Dict {
                                owner_idx: aux_byte,
                                tag,
                                slot_start: start,
                            },
                            0usize,
                        )
                    } else {
                        if len < 32 {
                            return Err(PageError::InvalidCellLayout {
                                index: i,
                                offset: cell_offset,
                                len: len as u16,
                            });
                        }
                        (
                            PrevV5Key::Dict {
                                owner_idx: aux_byte,
                                tag,
                                slot_start: start,
                            },
                            32usize,
                        )
                    }
                } else {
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
                    (
                        PrevV5Key::Raw {
                            start,
                            nibbles: suffix_nibbles,
                            bytes_len: suffix_bytes,
                            tag,
                        },
                        suffix_bytes,
                    )
                };

                if let Some(prev) = prev_v5 {
                    let ord = match (prev, cur_key) {
                        (
                            PrevV5Key::Raw {
                                start: ps,
                                nibbles: pn,
                                bytes_len: pb,
                                tag: pt,
                            },
                            PrevV5Key::Raw {
                                start: cs,
                                nibbles: cn,
                                bytes_len: cb,
                                tag: ct,
                            },
                        ) => {
                            if pn == cn {
                                b[ps..ps + pb]
                                    .cmp(&b[cs..cs + cb])
                                    .then_with(|| (pt as u8).cmp(&(ct as u8)))
                            } else {
                                cmp_packed_nibbles(&b[ps..ps + pb], pn, &b[cs..cs + cb], cn)
                                    .then_with(|| (pt as u8).cmp(&(ct as u8)))
                            }
                        }
                        (
                            PrevV5Key::Dict {
                                owner_idx: po,
                                tag: pt,
                                slot_start: ps,
                            },
                            PrevV5Key::Dict {
                                owner_idx: co,
                                tag: ct,
                                slot_start: cs,
                            },
                        ) => po.cmp(&co).then_with(|| match (pt, ct) {
                            (KeyTag::FlatAccount, KeyTag::FlatAccount) => Ordering::Equal,
                            (KeyTag::FlatAccount, KeyTag::FlatStorage) => Ordering::Less,
                            (KeyTag::FlatStorage, KeyTag::FlatAccount) => Ordering::Greater,
                            _ => b[ps..ps + 32].cmp(&b[cs..cs + 32]),
                        }),
                        (a, c) => reconstruct_v5_key(a).cmp(&reconstruct_v5_key(c)),
                    };
                    if ord != Ordering::Less {
                        return Err(PageError::KeysOutOfOrder(i));
                    }
                }
                prev_v5 = Some(cur_key);

                // Validate value compression metadata & payload bounds in-place (zero memcpy!).
                let raw_val = &b[start + key_cell_bytes..start + len];
                let has_gen_flag =
                    (meta & (DATA_V5_FLAG_GEN_DEFAULT_1 | DATA_V5_FLAG_GEN_VARINT)) != 0;
                if has_gen_flag {
                    if !validate_v5_value(tag, meta, raw_val) {
                        return Err(PageError::InvalidCellLayout {
                            index: i,
                            offset: cell_offset,
                            len: len as u16,
                        });
                    }
                } else if (meta & DATA_V5_FLAG_VAL_TZ) != 0 {
                    return Err(PageError::InvalidCellLayout {
                        index: i,
                        offset: cell_offset,
                        len: len as u16,
                    });
                }
            }
        } else {
            let mut prev_raw: Option<(usize, usize, usize, u8)> = None;
            let is_branch = matches!(header.kind, PageKind::Branch | PageKind::BranchV3);
            let expected_ref_len = if compact_branch {
                PAGE_REF_48_BYTES
            } else {
                16
            };
            for i in 0..n {
                let (cell_offset, cell_bytes, suffix_nibbles, tag) = if compact_branch {
                    let slot_off = dir_start + i * BRANCH_V3_SLOT_BYTES;
                    let off = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]);
                    let sn = b[slot_off + 2] as usize;
                    let tg = KeyTag::try_from(b[slot_off + 3])?;
                    let cb = (sn.div_ceil(2) + PAGE_REF_48_BYTES) as u16;
                    (off, cb, sn, tg)
                } else {
                    let slot_off = dir_start + i * DIR_SLOT_BYTES;
                    let off = u16::from_le_bytes([b[slot_off], b[slot_off + 1]]);
                    let cb = u16::from_le_bytes([b[slot_off + 2], b[slot_off + 3]]);
                    let sn = b[slot_off + 4] as usize;
                    let tg = KeyTag::try_from(b[slot_off + 5])?;
                    (off, cb, sn, tg)
                };

                let start = cell_offset as usize;
                let len = cell_bytes as usize;
                if start + len != expected_end || start < header.hi as usize {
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
                if header.kind == PageKind::Data {
                    validate_data_key_len(tag, total_nibbles)?;
                } else if total_nibbles > MAX_NIBBLES {
                    return Err(PageError::Key(crate::key::KeyError::PathTooLong(
                        total_nibbles,
                    )));
                }
                let tag_u8 = tag as u8;
                if let Some((ps, pn, pb, pt)) = prev_raw {
                    let ord = if pn == suffix_nibbles {
                        b[ps..ps + pb]
                            .cmp(&b[start..start + suffix_bytes])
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
                    if val_len != expected_ref_len {
                        return Err(PageError::InvalidBranchValueLen(val_len));
                    }
                    let child = if compact_branch {
                        PageRef::decode_48(&b[start + suffix_bytes..start + len])
                    } else {
                        PageRef::decode(&b[start + suffix_bytes..start + len])
                    };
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
        }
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
        };
        if view.header.kind == PageKind::DataV7 && (view.header.footer_off as usize) < PAGE_SIZE {
            view.validate_v7_footer()?;
        }
        Ok(view)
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
            PageKind::Data
                | PageKind::DataV5
                | PageKind::DataV7
                | PageKind::Branch
                | PageKind::BranchV3
        ) {
            return Err(PageError::UnexpectedKind {
                expected: PageKind::Data,
                actual: header.kind,
            });
        }
        let (prefix, dir_start, owner_count, owner_dict_start, owner_suffix_bytes) =
            Self::compute_v5_layout(page, &header)?;
        Ok(Self {
            header,
            prefix,
            page,
            dir_start,
            owner_count,
            owner_dict_start,
            owner_suffix_bytes,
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

    #[inline]
    pub fn is_branch(&self) -> bool {
        self.header.kind.is_branch()
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.header.kind.is_data()
    }

    /// `true` iff this page is a `DataV7` leaf with an embedded Merkle footer (`footer_off < 4096`).
    #[inline]
    pub fn has_footer(&self) -> bool {
        self.header.kind == PageKind::DataV7 && (self.header.footer_off as usize) < PAGE_SIZE
    }

    /// Number of bytes occupied by the `DataV7` embedded Merkle footer (`0` if absent).
    #[inline]
    pub fn footer_bytes(&self) -> usize {
        if self.has_footer() {
            PAGE_SIZE - self.header.footer_off as usize
        } else {
            0
        }
    }

    /// Number of `BucketAuthRecord` entries stored in the `DataV7` footer (`0` if absent).
    #[inline]
    pub fn footer_record_count(&self) -> usize {
        if !self.has_footer() {
            return 0;
        }
        let off = self.header.footer_off as usize;
        u16::from_le_bytes([self.page.0[off], self.page.0[off + 1]]) as usize
    }

    /// Strict structural validator for `[footer_off..PAGE_SIZE)` invoked on disk admission.
    fn validate_v7_footer(&self) -> Result<(), PageError> {
        let off = self.header.footer_off as usize;
        let f = &self.page.0[off..PAGE_SIZE];
        if f.len() < 4 {
            return Err(PageError::InvalidFooter("footer header truncated"));
        }
        let record_count = u16::from_le_bytes([f[0], f[1]]) as usize;
        let reserved = u16::from_le_bytes([f[2], f[3]]);
        if reserved != 0 {
            return Err(PageError::NonZeroPadding);
        }
        if record_count == 0 {
            return Err(PageError::InvalidFooter(
                "empty footer must use footer_off = 4096",
            ));
        }

        let n = self.len();
        let mut pos = 4usize;
        let mut prev_end_slot = 0usize;

        for _ in 0..record_count {
            if pos + 8 > f.len() {
                return Err(PageError::InvalidFooter("record header truncated"));
            }
            let ctrl = f[pos];
            let rec_reserved = f[pos + 1];
            if rec_reserved != 0 {
                return Err(PageError::NonZeroPadding);
            }
            if (ctrl & DATA_V7_FOOTER_FLAG_SPARSE) == 0 {
                return Err(PageError::InvalidFooter("missing sparse child-auth flag"));
            }
            let is_storage = (ctrl & DATA_V7_FOOTER_FLAG_STORAGE) != 0;
            let prefix_depth = (ctrl & DATA_V7_FOOTER_DEPTH_MASK) as usize;
            let first_slot = u16::from_le_bytes([f[pos + 2], f[pos + 3]]) as usize;
            let end_slot = u16::from_le_bytes([f[pos + 4], f[pos + 5]]) as usize;
            let non_empty_mask = u16::from_le_bytes([f[pos + 6], f[pos + 7]]);
            pos += 8;

            if first_slot >= end_slot || end_slot > n || first_slot < prev_end_slot {
                return Err(PageError::InvalidFooter(
                    "invalid or overlapping slot range",
                ));
            }
            let count = end_slot - first_slot;
            if !(2..=MAX_V7_FOOTER_BUCKET_ENTRIES).contains(&count) {
                return Err(PageError::InvalidFooter(
                    "bucket entry count out of [2, 64]",
                ));
            }
            if non_empty_mask == 0 {
                return Err(PageError::InvalidFooter("empty non_empty_mask"));
            }
            prev_end_slot = end_slot;

            let expected_sgen = if is_storage {
                let Some((g, consumed)) = decode_varint_u64(&f[pos..]) else {
                    return Err(PageError::InvalidFooter("invalid storage_gen varint"));
                };
                pos += consumed;
                Some(g)
            } else {
                None
            };

            let expected_tag = if is_storage {
                KeyTag::FlatStorage
            } else {
                KeyTag::FlatAccount
            };
            for slot in first_slot..end_slot {
                if self.entry_tag(slot) != expected_tag {
                    return Err(PageError::InvalidFooter("slot tag mismatch in record"));
                }
                if let Some(sgen) = expected_sgen {
                    match self.decode_flat_storage_at(slot, sgen) {
                        Ok(Some(_)) => {}
                        _ => {
                            return Err(PageError::InvalidFooter(
                                "storage_gen mismatch or corrupt slot in record",
                            ));
                        }
                    }
                }
            }
            let first_key = self.key_at(first_slot);
            let last_key = self.key_at(end_slot - 1);
            let req_shared = if is_storage {
                64 + prefix_depth
            } else {
                prefix_depth
            };
            if first_key.path.common_prefix_len(&last_key.path) < req_shared {
                return Err(PageError::InvalidFooter("slot prefix mismatch in record"));
            }
            // Enforce intra-page containment: the declared slot range must cover 100% of matching
            // keys on this page (zero partial/truncated local ranges!).
            let (lo_key, hi_key) = if is_storage {
                let acct = AccountHash(
                    first_key
                        .path
                        .prefix_h256()
                        .expect("validated FlatStorage owner"),
                );
                let pfx = first_key.path.slice(64, 64 + prefix_depth);
                v7_storage_prefix_bounds(acct, pfx)
            } else {
                let pfx = first_key.path.slice(0, prefix_depth);
                v7_state_prefix_bounds(pfx)
            };
            if first_slot > 0 && self.key_at(first_slot - 1) >= lo_key {
                return Err(PageError::InvalidFooter(
                    "record violates intra-page left containment",
                ));
            }
            if end_slot < n && self.key_at(end_slot) <= hi_key {
                return Err(PageError::InvalidFooter(
                    "record violates intra-page right containment",
                ));
            }

            let nib_idx = req_shared;
            let mut cursor = first_slot;
            let mut mask = non_empty_mask;
            while mask != 0 {
                let nib = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if pos + 2 > f.len() {
                    return Err(PageError::InvalidFooter("child entry header truncated"));
                }
                let child_cnt = f[pos] as usize;
                let ref_len = f[pos + 1] as usize;
                pos += 2;
                if child_cnt == 0 {
                    return Err(PageError::InvalidFooter("zero child_slot_count"));
                }
                if ref_len == 0 || ref_len > 32 {
                    return Err(PageError::InvalidFooter("invalid child ref_len"));
                }
                if pos + ref_len > f.len() {
                    return Err(PageError::InvalidFooter("child ref bytes truncated"));
                }
                pos += ref_len;

                if cursor + child_cnt > end_slot {
                    return Err(PageError::InvalidFooter("child_slot_count overflow"));
                }
                if self.key_at(cursor).path.get(nib_idx) as usize != nib
                    || (child_cnt > 1
                        && self.key_at(cursor + child_cnt - 1).path.get(nib_idx) as usize != nib)
                {
                    return Err(PageError::InvalidFooter(
                        "child_slot_count nibble partition mismatch",
                    ));
                }
                cursor += child_cnt;
            }
            if cursor != end_slot {
                return Err(PageError::InvalidFooter("child_slot_count sum mismatch"));
            }
        }

        if pos != f.len() {
            return Err(PageError::InvalidFooter("trailing bytes in footer"));
        }
        Ok(())
    }

    #[inline]
    fn decode_sparse_auth_at(
        f: &[u8],
        mut pos: usize,
        non_empty_mask: u16,
    ) -> (StorageBucketAuth, usize) {
        let mut child_refs = [MptChildRef::Empty; 16];
        let mut child_offsets = [0u8; 17];
        let mut cursor = 0u8;
        for nib in 0..16usize {
            child_offsets[nib] = cursor;
            if (non_empty_mask & (1u16 << nib)) != 0 {
                let cnt = f[pos];
                let ref_len = f[pos + 1] as usize;
                pos += 2;
                if ref_len == 32 {
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&f[pos..pos + 32]);
                    child_refs[nib] = MptChildRef::Hash(H256(h));
                } else {
                    let mut bytes = [0u8; 31];
                    bytes[..ref_len].copy_from_slice(&f[pos..pos + ref_len]);
                    child_refs[nib] = MptChildRef::Inline {
                        len: ref_len as u8,
                        bytes,
                    };
                }
                pos += ref_len;
                cursor += cnt;
            }
        }
        child_offsets[16] = cursor;
        (
            StorageBucketAuth {
                child_refs,
                child_offsets,
                non_empty_mask,
            },
            pos,
        )
    }

    #[inline]
    fn skip_sparse_auth_at(f: &[u8], mut pos: usize, non_empty_mask: u16) -> usize {
        let mut rem = non_empty_mask.count_ones();
        while rem > 0 {
            let ref_len = f[pos + 1] as usize;
            pos += 2 + ref_len;
            rem -= 1;
        }
        pos
    }

    /// Zero-allocation stack lookup of a verified `DataV7` embedded `StorageBucketAuth` for an
    /// unsplit storage bucket `(acct, prefix, expected_gen)`.
    ///
    /// Returns `Some((first_slot_idx, end_slot_idx, auth))` iff the page footer holds a strictly
    /// contained record matching `(acct, prefix, expected_gen)`.
    pub fn lookup_storage_bucket_auth(
        &self,
        acct: AccountHash,
        prefix: NibblePath,
        expected_gen: u64,
    ) -> Option<(usize, usize, StorageBucketAuth)> {
        if !self.has_footer() {
            return None;
        }
        let target_depth = prefix.len();
        if target_depth >= 64 {
            return None;
        }
        let (lo, hi) = v7_storage_prefix_bounds(acct, prefix);
        let target_first = self.lower_bound(&lo);
        if target_first >= self.len() {
            return None;
        }
        let target_end = self.upper_bound_from(target_first, &hi);
        if target_end <= target_first {
            return None;
        }
        let off = self.header.footer_off as usize;
        let f = &self.page.0[off..PAGE_SIZE];
        let record_count = u16::from_le_bytes([f[0], f[1]]) as usize;
        let mut pos = 4usize;

        for _ in 0..record_count {
            let ctrl = f[pos];
            let is_storage = (ctrl & DATA_V7_FOOTER_FLAG_STORAGE) != 0;
            let depth = (ctrl & DATA_V7_FOOTER_DEPTH_MASK) as usize;
            let first_slot = u16::from_le_bytes([f[pos + 2], f[pos + 3]]) as usize;
            let end_slot = u16::from_le_bytes([f[pos + 4], f[pos + 5]]) as usize;
            let non_empty_mask = u16::from_le_bytes([f[pos + 6], f[pos + 7]]);
            pos += 8;

            if first_slot > target_first {
                return None;
            }
            if end_slot <= target_first {
                if is_storage {
                    let (_, consumed) = decode_varint_u64(&f[pos..])?;
                    pos += consumed;
                }
                pos = Self::skip_sparse_auth_at(f, pos, non_empty_mask);
                continue;
            }
            if first_slot != target_first
                || end_slot != target_end
                || !is_storage
                || depth != target_depth
            {
                return None;
            }
            let (sgen, consumed) = decode_varint_u64(&f[pos..])?;
            pos += consumed;
            if sgen != expected_gen {
                return None;
            }
            let first_key = self.key_at(first_slot);
            if first_key.tag != KeyTag::FlatStorage
                || first_key.path.packed_bytes()[..32] != *acct.0.as_bytes()
                || (target_depth > 0 && first_key.path.slice(64, 64 + target_depth) != prefix)
            {
                return None;
            }
            let (auth, _) = Self::decode_sparse_auth_at(f, pos, non_empty_mask);
            return Some((first_slot, end_slot, auth));
        }
        None
    }

    /// Zero-allocation stack lookup of a verified `DataV7` embedded `StorageBucketAuth` for an
    /// unsplit state bucket `prefix`.
    ///
    /// Returns `Some((first_slot_idx, end_slot_idx, auth))` iff the page footer holds a strictly
    /// contained record matching `prefix`.
    pub fn lookup_state_bucket_auth(
        &self,
        prefix: NibblePath,
    ) -> Option<(usize, usize, StorageBucketAuth)> {
        if !self.has_footer() {
            return None;
        }
        let target_depth = prefix.len();
        if target_depth >= 64 {
            return None;
        }
        let (lo, hi) = v7_state_prefix_bounds(prefix);
        let target_first = self.lower_bound(&lo);
        if target_first >= self.len() {
            return None;
        }
        let target_end = self.upper_bound_from(target_first, &hi);
        if target_end <= target_first {
            return None;
        }
        let off = self.header.footer_off as usize;
        let f = &self.page.0[off..PAGE_SIZE];
        let record_count = u16::from_le_bytes([f[0], f[1]]) as usize;
        let mut pos = 4usize;

        for _ in 0..record_count {
            let ctrl = f[pos];
            let is_storage = (ctrl & DATA_V7_FOOTER_FLAG_STORAGE) != 0;
            let depth = (ctrl & DATA_V7_FOOTER_DEPTH_MASK) as usize;
            let first_slot = u16::from_le_bytes([f[pos + 2], f[pos + 3]]) as usize;
            let end_slot = u16::from_le_bytes([f[pos + 4], f[pos + 5]]) as usize;
            let non_empty_mask = u16::from_le_bytes([f[pos + 6], f[pos + 7]]);
            pos += 8;

            if first_slot > target_first {
                return None;
            }
            if end_slot <= target_first {
                if is_storage {
                    let (_, consumed) = decode_varint_u64(&f[pos..])?;
                    pos += consumed;
                }
                pos = Self::skip_sparse_auth_at(f, pos, non_empty_mask);
                continue;
            }
            if first_slot != target_first
                || end_slot != target_end
                || is_storage
                || depth != target_depth
            {
                return None;
            }
            let first_key = self.key_at(first_slot);
            if first_key.tag != KeyTag::FlatAccount
                || (target_depth > 0 && first_key.path.slice(0, target_depth) != prefix)
            {
                return None;
            }
            let (auth, _) = Self::decode_sparse_auth_at(f, pos, non_empty_mask);
            return Some((first_slot, end_slot, auth));
        }
        None
    }

    /// Decode all `BucketAuthRecord` entries from this `DataV7` footer (for verification & tests).
    pub fn decode_footer_records(&self) -> Vec<BucketAuthRecord> {
        if !self.has_footer() {
            return Vec::new();
        }
        let off = self.header.footer_off as usize;
        let f = &self.page.0[off..PAGE_SIZE];
        let record_count = u16::from_le_bytes([f[0], f[1]]) as usize;
        let mut out = Vec::with_capacity(record_count);
        let mut pos = 4usize;
        for _ in 0..record_count {
            let ctrl = f[pos];
            let is_storage = (ctrl & DATA_V7_FOOTER_FLAG_STORAGE) != 0;
            let prefix_depth = ctrl & DATA_V7_FOOTER_DEPTH_MASK;
            let first_slot_idx = u16::from_le_bytes([f[pos + 2], f[pos + 3]]);
            let end_slot_idx = u16::from_le_bytes([f[pos + 4], f[pos + 5]]);
            let non_empty_mask = u16::from_le_bytes([f[pos + 6], f[pos + 7]]);
            pos += 8;
            let storage_gen = if is_storage {
                let (g, consumed) = decode_varint_u64(&f[pos..]).expect("validated v7 varint");
                pos += consumed;
                g
            } else {
                0
            };
            let (auth, next_pos) = Self::decode_sparse_auth_at(f, pos, non_empty_mask);
            pos = next_pos;
            out.push(BucketAuthRecord {
                is_storage,
                prefix_depth,
                first_slot_idx,
                end_slot_idx,
                storage_gen,
                auth,
            });
        }
        out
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
            self.header.footer_off as usize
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
        debug_assert!(!self.header.kind.is_compact_data());
        let b = &self.page.0;
        let (cell_offset, cell_bytes, suffix_nibbles, tag_byte) = self.slot_raw(idx);
        let tag = KeyTag::try_from(tag_byte).unwrap();
        let suffix_bytes = suffix_nibbles.div_ceil(2);
        let suffix =
            NibblePath::from_packed_checked(&b[cell_offset..cell_offset + suffix_bytes], suffix_nibbles)
                .unwrap();
        let path = self.prefix.concat(&suffix).unwrap();
        let value = &b[cell_offset + suffix_bytes..cell_offset + cell_bytes];
        (DbKey { path, tag }, value)
    }

    /// Reconstruct key at directory index `idx` (supports `Data`, `DataV5`, `Branch`, `BranchV3`).
    #[inline]
    pub fn key_at(&self, idx: usize) -> DbKey {
        if !self.header.kind.is_compact_data() {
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
        debug_assert!(!self.header.kind.is_compact_data());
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
        if !self.header.kind.is_compact_data() {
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
        } else {
            f(raw_val)
        }
    }

    /// Read canonical value bytes at directory index `idx` as `Cow<'a, [u8]>` (supports `Data` & `DataV5`).
    #[inline]
    pub fn value_cow(&self, idx: usize) -> Cow<'a, [u8]> {
        if !self.header.kind.is_compact_data() {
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
        } else {
            Cow::Borrowed(raw_val)
        }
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
        if self.header.kind.is_compact_data() {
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

    /// Zero-allocation binary search for exact key in BOTH `Data` and `DataV5` leaf pages!
    /// Hoists `PageKind` & `owner_count` dispatch outside the binary-search loop so single-contract
    /// `DataV5` pages execute a tight register loop with zero per-step kind/dict checks!
    #[inline]
    pub fn get_with<R>(&self, target: &DbKey, f: impl FnOnce(Option<&[u8]>) -> R) -> R {
        debug_assert!(self.is_data());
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
        if self.header.kind.is_compact_data() {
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

    /// Raw packed-byte binary search returning the smallest directory index `0..=len()` whose
    /// key is `>= target` (zero `NibblePath` allocations during range scans; supports `Data` & `DataV5`!).
    pub fn lower_bound(&self, target: &DbKey) -> usize {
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
        if self.header.kind.is_compact_data() {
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
        if self.header.kind.is_compact_data() {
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
        if !self.header.kind.is_compact_data() {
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
        if self.header.kind.is_compact_data() {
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
            fast_keys.push(pack_first_u64_be(&b[cell_offset..cell_offset + suffix_bytes]));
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

    /// Return all `(DbKey, Vec<u8>)` entries (for CoW scratch loading; supports `Data` & `DataV5`).
    pub fn to_data_entries(&self) -> Vec<(DbKey, Vec<u8>)> {
        debug_assert!(self.is_data());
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
            footer_off: PAGE_SIZE as u16,
            footer_flags: 0,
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
            footer_off: PAGE_SIZE as u16,
            footer_flags: 0,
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
