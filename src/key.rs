#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::fmt;

use thiserror::Error;

/// 32-byte Ethereum hash / fixed-size digest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct H256(pub [u8; 32]);

impl H256 {
    pub const ZERO: Self = Self([0u8; 32]);

    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn from_slice(slice: &[u8]) -> Result<Self, KeyError> {
        if slice.len() != 32 {
            return Err(KeyError::InvalidHashLen(slice.len()));
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(slice);
        Ok(Self(out))
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub const fn is_zero(&self) -> bool {
        let mut i = 0;
        while i < 32 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl From<[u8; 32]> for H256 {
    #[inline]
    fn from(value: [u8; 32]) -> Self {
        Self(value)
    }
}

impl AsRef<[u8]> for H256 {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for H256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x")?;
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Display for H256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// 256-bit unsigned integer stored in canonical big-endian byte order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct U256(pub [u8; 32]);

impl U256 {
    pub const ZERO: Self = Self([0u8; 32]);
    pub const MAX: Self = Self([0xffu8; 32]);

    #[inline]
    pub const fn from_be_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        let mut out = [0u8; 32];
        out[24..32].copy_from_slice(&v.to_be_bytes());
        Self(out)
    }

    #[inline]
    pub fn from_u128(v: u128) -> Self {
        let mut out = [0u8; 32];
        out[16..32].copy_from_slice(&v.to_be_bytes());
        Self(out)
    }

    #[inline]
    pub fn from_be_slice(slice: &[u8]) -> Result<Self, KeyError> {
        if slice.len() > 32 {
            return Err(KeyError::InvalidU256Len(slice.len()));
        }
        let mut out = [0u8; 32];
        out[32 - slice.len()..].copy_from_slice(slice);
        Ok(Self(out))
    }

    #[inline]
    pub const fn as_be_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.0 == [0u8; 32]
    }

    /// Minimal big-endian slice with no leading zeroes. Zero returns `&[]`.
    #[inline]
    pub fn to_minimal_be_bytes(&self) -> &[u8] {
        let first_nz = self.0.iter().position(|&b| b != 0).unwrap_or(32);
        &self.0[first_nz..]
    }
}

impl From<u64> for U256 {
    #[inline]
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl From<u128> for U256 {
    #[inline]
    fn from(value: u128) -> Self {
        Self::from_u128(value)
    }
}

impl fmt::Debug for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let min = self.to_minimal_be_bytes();
        if min.is_empty() {
            write!(f, "0x0")
        } else {
            write!(f, "0x")?;
            for (i, &b) in min.iter().enumerate() {
                if i == 0 {
                    write!(f, "{b:x}")?;
                } else {
                    write!(f, "{b:02x}")?;
                }
            }
            Ok(())
        }
    }
}

impl fmt::Display for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Keccak-256 of an empty RLP string (`0x80`): empty Ethereum MPT root hash.
pub const EMPTY_TRIE_HASH: H256 = H256([
    0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6, 0xff, 0x83, 0x45, 0xe6, 0x92, 0xc0, 0xf8, 0x6e,
    0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0, 0x01, 0x62, 0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21,
]);

/// Keccak-256 of empty bytes (`""`): empty Ethereum contract code hash.
pub const EMPTY_KECCAK_HASH: H256 = H256([
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
]);

/// Compute Ethereum Keccak-256 digest (uses runtime-dispatched AVX-512VL XMM `vpternlogq` +
/// `vprolq` when available, falling back to scalar `tiny_keccak`).
#[inline]
pub fn keccak256(data: &[u8]) -> H256 {
    crate::keccak_simd::keccak256_fast(data)
}

#[inline]
pub fn hash_address(address: &[u8; 20]) -> AccountHash {
    AccountHash::from_address(address)
}

#[inline]
pub fn hash_slot(raw_slot: &[u8; 32]) -> SlotHash {
    SlotHash::from_raw_slot(raw_slot)
}

/// Hashed 20-byte Ethereum address (`keccak256(address20)`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct AccountHash(pub H256);

impl AccountHash {
    #[inline]
    pub const fn from_h256(h: H256) -> Self {
        Self(h)
    }

    #[inline]
    pub fn from_address(address: &[u8; 20]) -> Self {
        Self(keccak256(address))
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }
}

/// Hashed 32-byte Ethereum storage slot (`keccak256(raw_slot32)`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct SlotHash(pub H256);

impl SlotHash {
    #[inline]
    pub const fn from_h256(h: H256) -> Self {
        Self(h)
    }

    #[inline]
    pub fn from_raw_slot(raw_slot: &[u8; 32]) -> Self {
        Self(keccak256(raw_slot))
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KeyError {
    #[error("invalid H256 length: {0}")]
    InvalidHashLen(usize),
    #[error("invalid U256 length: {0}")]
    InvalidU256Len(usize),
    #[error("nibble path too long: {0} (max 128)")]
    PathTooLong(usize),
    #[error("invalid nibble value: {0}")]
    InvalidNibble(u8),
    #[error(
        "invalid packed nibble length: expected {expected} bytes for {nibbles} nibbles, got {actual}"
    )]
    InvalidPackedLen {
        nibbles: usize,
        expected: usize,
        actual: usize,
    },
    #[error("non-zero padding low nibble in odd-length packed path")]
    NonZeroOddPadding,
    #[error("invalid key tag: {0}")]
    InvalidKeyTag(u8),
    #[error("invalid path length {len} for key tag {tag:?}")]
    InvalidTagPathLen { tag: KeyTag, len: usize },
}

/// Maximum number of nibbles in a physical database key (`64` account + `64` slot).
pub const MAX_NIBBLES: usize = 128;

/// Packed nibble path (`0..=128` nibbles).
///
/// The first nibble occupies the high 4 bits of byte 0; for odd lengths the unused
/// low 4 bits of the final byte are always zero.
#[derive(Clone, Copy)]
pub struct NibblePath {
    len: u8,
    bytes: [u8; 64],
}

impl PartialEq for NibblePath {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let n = self.packed_len();
        self.bytes[..n] == other.bytes[..n]
    }
}

impl Eq for NibblePath {}

impl std::hash::Hash for NibblePath {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u8(self.len);
        state.write(&self.bytes[..self.packed_len()]);
    }
}

impl Default for NibblePath {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl NibblePath {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            len: 0,
            bytes: [0u8; 64],
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn packed_len(&self) -> usize {
        (self.len as usize).div_ceil(2)
    }

    #[inline]
    pub fn packed_bytes(&self) -> &[u8] {
        &self.bytes[..self.packed_len()]
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len as usize);
        let b = self.bytes[idx >> 1];
        if (idx & 1) == 0 { b >> 4 } else { b & 0x0f }
    }

    #[inline]
    pub fn push(&mut self, nibble: u8) -> Result<(), KeyError> {
        if nibble > 0x0f {
            return Err(KeyError::InvalidNibble(nibble));
        }
        let idx = self.len as usize;
        if idx >= MAX_NIBBLES {
            return Err(KeyError::PathTooLong(idx + 1));
        }
        if (idx & 1) == 0 {
            self.bytes[idx >> 1] = nibble << 4;
        } else {
            self.bytes[idx >> 1] |= nibble;
        }
        self.len += 1;
        Ok(())
    }

    pub fn from_nibbles(nibbles: &[u8]) -> Result<Self, KeyError> {
        if nibbles.len() > MAX_NIBBLES {
            return Err(KeyError::PathTooLong(nibbles.len()));
        }
        let mut out = Self::empty();
        for &n in nibbles {
            out.push(n)?;
        }
        Ok(out)
    }

    pub fn from_packed_checked(packed: &[u8], nibble_len: usize) -> Result<Self, KeyError> {
        if nibble_len > MAX_NIBBLES {
            return Err(KeyError::PathTooLong(nibble_len));
        }
        let expected = nibble_len.div_ceil(2);
        if packed.len() != expected {
            return Err(KeyError::InvalidPackedLen {
                nibbles: nibble_len,
                expected,
                actual: packed.len(),
            });
        }
        if (nibble_len & 1) == 1 && (packed[expected - 1] & 0x0f) != 0 {
            return Err(KeyError::NonZeroOddPadding);
        }
        let mut bytes = [0u8; 64];
        bytes[..expected].copy_from_slice(packed);
        Ok(Self {
            len: nibble_len as u8,
            bytes,
        })
    }

    #[inline]
    pub fn from_h256(h: &H256) -> Self {
        let mut bytes = [0u8; 64];
        bytes[..32].copy_from_slice(&h.0);
        Self { len: 64, bytes }
    }

    /// Infallible zero-copy constructor for a full 128-nibble (`64`-byte) storage key path.
    #[inline]
    pub const fn from_bytes_64(bytes: [u8; 64]) -> Self {
        Self { len: 128, bytes }
    }

    /// Zero-copy constructor moving a pre-zeroed `[u8; 64]` buffer directly into `NibblePath`.
    #[inline]
    pub fn from_packed_in_buf(bytes: [u8; 64], nibble_len: usize) -> Result<Self, KeyError> {
        if nibble_len > 128 {
            return Err(KeyError::PathTooLong(nibble_len));
        }
        let expected = nibble_len.div_ceil(2);
        if (nibble_len & 1) == 1 && (bytes[expected - 1] & 0x0f) != 0 {
            return Err(KeyError::NonZeroOddPadding);
        }
        debug_assert!(bytes[expected..].iter().all(|&x| x == 0));
        Ok(Self {
            len: nibble_len as u8,
            bytes,
        })
    }

    #[inline]
    pub fn from_account(a: AccountHash) -> Self {
        Self::from_h256(&a.0)
    }

    #[inline]
    pub fn from_account_and_slot(a: AccountHash, s: SlotHash) -> Self {
        let mut bytes = [0u8; 64];
        bytes[..32].copy_from_slice(a.as_bytes());
        bytes[32..64].copy_from_slice(s.as_bytes());
        Self { len: 128, bytes }
    }

    pub fn from_account_and_path(a: AccountHash, q: &NibblePath) -> Result<Self, KeyError> {
        if q.len() > 64 {
            return Err(KeyError::PathTooLong(64 + q.len()));
        }
        let mut bytes = [0u8; 64];
        bytes[..32].copy_from_slice(a.as_bytes());
        let q_bytes = q.packed_bytes();
        bytes[32..32 + q_bytes.len()].copy_from_slice(q_bytes);
        Ok(Self {
            len: 64 + q.len,
            bytes,
        })
    }

    pub fn slice(&self, start: usize, end: usize) -> Self {
        debug_assert!(start <= end && end <= self.len as usize);
        let new_len = end - start;
        if new_len == 0 {
            return Self::empty();
        }
        if (start & 1) == 0 {
            let byte_start = start >> 1;
            let byte_count = new_len.div_ceil(2);
            let mut bytes = [0u8; 64];
            bytes[..byte_count].copy_from_slice(&self.bytes[byte_start..byte_start + byte_count]);
            if (new_len & 1) == 1 {
                bytes[byte_count - 1] &= 0xf0;
            }
            Self {
                len: new_len as u8,
                bytes,
            }
        } else {
            let byte_start = start >> 1;
            let full_pairs = new_len >> 1;
            let mut bytes = [0u8; 64];
            let src = &self.bytes[byte_start..];
            for k in 0..full_pairs {
                bytes[k] = (src[k] << 4) | (src[k + 1] >> 4);
            }
            if (new_len & 1) == 1 {
                bytes[full_pairs] = src[full_pairs] << 4;
            }
            Self {
                len: new_len as u8,
                bytes,
            }
        }
    }

    /// Write the packed nibble representation of `self[start..end]` directly into `dst`
    /// without constructing a temporary zeroed 64-byte `NibblePath`.
    ///
    /// Caller must ensure `start <= end && end <= self.len()` and
    /// `dst.len() == (end - start).div_ceil(2)`.
    #[inline]
    pub fn write_packed_slice(&self, start: usize, end: usize, dst: &mut [u8]) {
        debug_assert!(start <= end && end <= self.len as usize);
        let new_len = end - start;
        let byte_count = new_len.div_ceil(2);
        debug_assert_eq!(dst.len(), byte_count);
        if new_len == 0 {
            return;
        }
        if (start & 1) == 0 {
            let byte_start = start >> 1;
            dst.copy_from_slice(&self.bytes[byte_start..byte_start + byte_count]);
            if (new_len & 1) == 1 {
                dst[byte_count - 1] &= 0xf0;
            }
        } else {
            let byte_start = start >> 1;
            let full_pairs = new_len >> 1;
            let src = &self.bytes[byte_start..];
            for k in 0..full_pairs {
                dst[k] = (src[k] << 4) | (src[k + 1] >> 4);
            }
            if (new_len & 1) == 1 {
                dst[full_pairs] = src[full_pairs] << 4;
            }
        }
    }

    /// Concatenate two independently packed nibble paths (handles odd prefix cleanly).
    pub fn concat(&self, suffix: &NibblePath) -> Result<Self, KeyError> {
        let total = self.len() + suffix.len();
        if total > MAX_NIBBLES {
            return Err(KeyError::PathTooLong(total));
        }
        if suffix.is_empty() {
            return Ok(*self);
        }
        if self.is_empty() {
            return Ok(*suffix);
        }
        let mut out = *self;
        if (self.len & 1) == 0 {
            let start_byte = self.len as usize >> 1;
            let s_bytes = suffix.packed_bytes();
            out.bytes[start_byte..start_byte + s_bytes.len()].copy_from_slice(s_bytes);
            out.len = total as u8;
            return Ok(out);
        }
        // `self.len` is odd: `out.bytes[start]` holds the high nibble (`xxx0`) and all subsequent
        // bytes in `out.bytes` are zero. Shift `suffix.packed_bytes()` by 4 bits in one packed pass.
        let start = self.len as usize >> 1;
        let s_bytes = suffix.packed_bytes();
        let mut carry = out.bytes[start] & 0xf0;
        for (j, &sb) in s_bytes.iter().enumerate() {
            out.bytes[start + j] = carry | (sb >> 4);
            carry = sb << 4;
        }
        if (total & 1) == 1 {
            out.bytes[start + s_bytes.len()] = carry;
        }
        out.len = total as u8;
        Ok(out)
    }

    pub fn common_prefix_len(&self, other: &NibblePath) -> usize {
        let min_len = self.len().min(other.len());
        let full_bytes = min_len >> 1;
        let mut i = 0;
        while i < full_bytes {
            let diff = self.bytes[i] ^ other.bytes[i];
            if diff != 0 {
                return if (diff & 0xf0) != 0 { i * 2 } else { i * 2 + 1 };
            }
            i += 1;
        }
        let checked = full_bytes * 2;
        if checked < min_len && self.get(checked) == other.get(checked) {
            min_len
        } else {
            checked
        }
    }

    #[inline]
    pub fn starts_with(&self, prefix: &NibblePath) -> bool {
        self.len() >= prefix.len() && self.common_prefix_len(prefix) == prefix.len()
    }

    pub fn to_nibbles(&self) -> Vec<u8> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }

    /// Extract first 64 nibbles as an `H256` if `self.len() >= 64`.
    pub fn prefix_h256(&self) -> Option<H256> {
        if self.len() < 64 {
            return None;
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&self.bytes[..32]);
        Some(H256(out))
    }

    /// Extract nibbles `64..128` as an `H256` if `self.len() == 128`.
    pub fn suffix_h256(&self) -> Option<H256> {
        if self.len() != 128 {
            return None;
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&self.bytes[32..64]);
        Some(H256(out))
    }
}

impl Ord for NibblePath {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let min_len = self.len().min(other.len());
        let full_bytes = min_len >> 1;
        match self.bytes[..full_bytes].cmp(&other.bytes[..full_bytes]) {
            Ordering::Equal => {}
            ord => return ord,
        }
        if (min_len & 1) == 1 {
            let a = self.get(min_len - 1);
            let b = other.get(min_len - 1);
            match a.cmp(&b) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        self.len.cmp(&other.len)
    }
}

impl PartialOrd for NibblePath {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for NibblePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NibblePath(")?;
        for i in 0..self.len() {
            write!(f, "{:x}", self.get(i))?;
        }
        write!(f, ")")
    }
}

/// Discriminator tag breaking exact-path ties in `(nibble_path, tag)` ordering.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum KeyTag {
    /// State MPT node (`p`, `0..=64` nibbles) — Format v1.
    StateNode = 0,
    /// Flat account (`A`, 64 nibbles) — Format v1 & v2.
    FlatAccount = 1,
    /// Storage MPT node (`A || q`, `q` in `0..=64` nibbles) — Format v1.
    StorageNode = 2,
    /// Flat storage slot (`A || S`, 128 nibbles) — Format v1 & v2.
    FlatStorage = 3,
    /// Compact Format v2 state inline-Merkle branch anchor (`p`, `0..=63` nibbles).
    StateMerkleAnchor = 4,
    /// Compact Format v2 storage inline-Merkle branch anchor (`A || q`, `q` in `0..=63` nibbles).
    StorageMerkleAnchor = 5,
}

impl TryFrom<u8> for KeyTag {
    type Error = KeyError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::StateNode),
            1 => Ok(Self::FlatAccount),
            2 => Ok(Self::StorageNode),
            3 => Ok(Self::FlatStorage),
            4 => Ok(Self::StateMerkleAnchor),
            5 => Ok(Self::StorageMerkleAnchor),
            other => Err(KeyError::InvalidKeyTag(other)),
        }
    }
}

/// Physical key in the unified CoW B+ tree: ordered by `(path, tag)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DbKey {
    pub path: NibblePath,
    pub tag: KeyTag,
}

impl Ord for DbKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.path
            .cmp(&other.path)
            .then_with(|| self.tag.cmp(&other.tag))
    }
}

impl PartialOrd for DbKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl DbKey {
    pub fn state_node(path: NibblePath) -> Result<Self, KeyError> {
        if path.len() > 64 {
            return Err(KeyError::InvalidTagPathLen {
                tag: KeyTag::StateNode,
                len: path.len(),
            });
        }
        Ok(Self {
            path,
            tag: KeyTag::StateNode,
        })
    }

    #[inline]
    pub fn flat_account(account: AccountHash) -> Self {
        Self {
            path: NibblePath::from_account(account),
            tag: KeyTag::FlatAccount,
        }
    }

    pub fn storage_node(account: AccountHash, path: NibblePath) -> Result<Self, KeyError> {
        if path.len() > 64 {
            return Err(KeyError::InvalidTagPathLen {
                tag: KeyTag::StorageNode,
                len: 64 + path.len(),
            });
        }
        Ok(Self {
            path: NibblePath::from_account_and_path(account, &path)?,
            tag: KeyTag::StorageNode,
        })
    }

    #[inline]
    pub fn flat_storage(account: AccountHash, slot: SlotHash) -> Self {
        Self {
            path: NibblePath::from_account_and_slot(account, slot),
            tag: KeyTag::FlatStorage,
        }
    }

    /// Format v2 compact state inline-Merkle branch anchor (`0..=63` nibbles).
    pub fn state_merkle_anchor(prefix: NibblePath) -> Result<Self, KeyError> {
        if prefix.len() > 63 {
            return Err(KeyError::InvalidTagPathLen {
                tag: KeyTag::StateMerkleAnchor,
                len: prefix.len(),
            });
        }
        Ok(Self {
            path: prefix,
            tag: KeyTag::StateMerkleAnchor,
        })
    }

    /// Format v2 compact storage inline-Merkle branch anchor (`A || prefix`, `prefix` in `0..=63` nibbles).
    pub fn storage_merkle_anchor(
        account: AccountHash,
        prefix: NibblePath,
    ) -> Result<Self, KeyError> {
        if prefix.len() > 63 {
            return Err(KeyError::InvalidTagPathLen {
                tag: KeyTag::StorageMerkleAnchor,
                len: 64 + prefix.len(),
            });
        }
        Ok(Self {
            path: NibblePath::from_account_and_path(account, &prefix)?,
            tag: KeyTag::StorageMerkleAnchor,
        })
    }

    /// Inclusive key bounds `(lo, hi)` covering strictly tags 2, 3, and 5 for `account`.
    #[inline]
    pub fn storage_range_bounds(account: AccountHash) -> (Self, Self) {
        let lo = Self {
            path: NibblePath::from_account(account),
            tag: KeyTag::StorageNode,
        };
        let hi = Self {
            path: NibblePath::from_account_and_slot(account, SlotHash(H256([0xffu8; 32]))),
            tag: KeyTag::FlatStorage,
        };
        (lo, hi)
    }

    /// Validate that a data key obeys the tag-specific path length constraints.
    pub fn validate_data_key(&self) -> Result<(), KeyError> {
        let len = self.path.len();
        let valid = match self.tag {
            KeyTag::StateNode => len <= 64,
            KeyTag::FlatAccount => len == 64,
            KeyTag::StorageNode => (64..=128).contains(&len),
            KeyTag::FlatStorage => len == 128,
            KeyTag::StateMerkleAnchor => len <= 63,
            KeyTag::StorageMerkleAnchor => (64..=127).contains(&len),
        };
        if !valid {
            return Err(KeyError::InvalidTagPathLen { tag: self.tag, len });
        }
        Ok(())
    }

    /// Shortest fence separating `left_last < right_first` per ARCHITECTURE.md §3.
    ///
    /// Uses the shortest prefix of `right_first.path` with tag `0` (`StateNode`) that is
    /// strictly greater than `left_last`. If none qualifies (exact path tie with higher tag),
    /// returns `right_first` verbatim.
    pub fn shortest_fence(left_last: &Self, right_first: &Self) -> Self {
        debug_assert!(left_last < right_first);
        let lcp = left_last.path.common_prefix_len(&right_first.path);
        if right_first.path.len() > lcp {
            let candidate = Self {
                path: right_first.path.slice(0, lcp + 1),
                tag: KeyTag::StateNode,
            };
            debug_assert!(left_last < &candidate && &candidate <= right_first);
            candidate
        } else {
            *right_first
        }
    }
}

/// Compact 33-byte (`<= 64`-nibble / `<= 32`-byte) nibble path for Ethereum account & storage
/// MPT summaries ([`crate::merkle_v2::SubtreeSummary`]).
///
/// Every Ethereum account hash or storage slot hash is strictly `<= 64` nibbles (`32` bytes), so
/// storing `[u8; 32]` instead of [`NibblePath`]'s `[u8; 64]` shrinks `SubtreeSummary` from
/// `112 B -> 80 B` (`-28.6%`) and `[SubtreeSummary; 16]` from `1,792 B -> 1,280 B` (`-512 B` /
/// `-8` cache lines per `SplitBranch16`!).
#[derive(Clone, Copy)]
pub struct CompactPath {
    len: u8,
    bytes: [u8; 32],
}

const _: () = assert!(std::mem::size_of::<CompactPath>() == 33);

impl PartialEq for CompactPath {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let n = self.packed_len();
        self.bytes[..n] == other.bytes[..n]
    }
}

impl Eq for CompactPath {}

impl std::hash::Hash for CompactPath {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u8(self.len);
        state.write(&self.bytes[..self.packed_len()]);
    }
}

impl Default for CompactPath {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialOrd for CompactPath {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CompactPath {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let min_len = self.len.min(other.len) as usize;
        let full_bytes = min_len >> 1;
        let ord = self.bytes[..full_bytes].cmp(&other.bytes[..full_bytes]);
        if ord != Ordering::Equal {
            return ord;
        }
        if (min_len & 1) == 1 {
            let a = self.bytes[full_bytes] & 0xf0;
            let b = other.bytes[full_bytes] & 0xf0;
            if a != b {
                return a.cmp(&b);
            }
        }
        self.len.cmp(&other.len)
    }
}

impl fmt::Debug for CompactPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CompactPath(len={}, ", self.len)?;
        for i in 0..self.len() {
            write!(f, "{:x}", self.get(i))?;
        }
        write!(f, ")")
    }
}

impl CompactPath {
    pub const MAX_NIBBLES: usize = 64;

    #[inline]
    pub const fn empty() -> Self {
        Self {
            len: 0,
            bytes: [0u8; 32],
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn packed_len(&self) -> usize {
        (self.len as usize).div_ceil(2)
    }

    #[inline]
    pub fn packed_bytes(&self) -> &[u8] {
        &self.bytes[..self.packed_len()]
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len as usize);
        let b = self.bytes[idx >> 1];
        if (idx & 1) == 0 { b >> 4 } else { b & 0x0f }
    }

    #[inline]
    pub fn push(&mut self, nibble: u8) -> Result<(), KeyError> {
        if nibble > 0x0f {
            return Err(KeyError::InvalidNibble(nibble));
        }
        let idx = self.len as usize;
        if idx >= Self::MAX_NIBBLES {
            return Err(KeyError::PathTooLong(idx + 1));
        }
        if (idx & 1) == 0 {
            self.bytes[idx >> 1] = nibble << 4;
        } else {
            self.bytes[idx >> 1] |= nibble;
        }
        self.len += 1;
        Ok(())
    }

    pub fn from_nibbles(nibbles: &[u8]) -> Result<Self, KeyError> {
        if nibbles.len() > Self::MAX_NIBBLES {
            return Err(KeyError::PathTooLong(nibbles.len()));
        }
        let mut out = Self::empty();
        for &n in nibbles {
            out.push(n)?;
        }
        Ok(out)
    }

    #[inline]
    pub fn from_packed_checked(packed: &[u8], nibble_len: usize) -> Result<Self, KeyError> {
        if nibble_len > Self::MAX_NIBBLES {
            return Err(KeyError::PathTooLong(nibble_len));
        }
        let expected = nibble_len.div_ceil(2);
        if packed.len() != expected {
            return Err(KeyError::InvalidPackedLen {
                nibbles: nibble_len,
                expected,
                actual: packed.len(),
            });
        }
        if (nibble_len & 1) == 1 && (packed[expected - 1] & 0x0f) != 0 {
            return Err(KeyError::NonZeroOddPadding);
        }
        let mut bytes = [0u8; 32];
        bytes[..expected].copy_from_slice(packed);
        Ok(Self {
            len: nibble_len as u8,
            bytes,
        })
    }

    #[inline]
    pub fn from_h256(h: &H256) -> Self {
        Self {
            len: 64,
            bytes: h.0,
        }
    }

    #[inline]
    pub fn from_account(a: AccountHash) -> Self {
        Self::from_h256(&a.0)
    }

    #[inline]
    pub fn from_nibble_path(p: &NibblePath) -> Result<Self, KeyError> {
        if p.len() > Self::MAX_NIBBLES {
            return Err(KeyError::PathTooLong(p.len()));
        }
        let mut bytes = [0u8; 32];
        let n = p.packed_len();
        bytes[..n].copy_from_slice(p.packed_bytes());
        Ok(Self { len: p.len, bytes })
    }

    /// Infallible conversion for validated `<= 64`-nibble Ethereum MPT paths.
    #[inline]
    pub fn from_mpt_path(p: NibblePath) -> Self {
        Self::from_nibble_path(&p).expect("Ethereum MPT path length must be <= 64 nibbles")
    }

    #[inline]
    pub fn to_nibble_path(self) -> NibblePath {
        let mut bytes = [0u8; 64];
        let n = self.packed_len();
        bytes[..n].copy_from_slice(&self.bytes[..n]);
        NibblePath {
            len: self.len,
            bytes,
        }
    }

    #[inline]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        assert!(
            start <= end && end <= self.len as usize,
            "CompactPath::slice out of bounds: {start}..{end} (len={})",
            self.len
        );
        let new_len = end - start;
        if new_len == 0 {
            return Self::empty();
        }
        if (start & 1) == 0 {
            let byte_start = start >> 1;
            let byte_count = new_len.div_ceil(2);
            let mut bytes = [0u8; 32];
            bytes[..byte_count].copy_from_slice(&self.bytes[byte_start..byte_start + byte_count]);
            if (new_len & 1) == 1 {
                bytes[byte_count - 1] &= 0xf0;
            }
            Self {
                len: new_len as u8,
                bytes,
            }
        } else {
            let byte_start = start >> 1;
            let full_pairs = new_len >> 1;
            let mut bytes = [0u8; 32];
            let src = &self.bytes[byte_start..];
            for k in 0..full_pairs {
                bytes[k] = (src[k] << 4) | (src[k + 1] >> 4);
            }
            if (new_len & 1) == 1 {
                bytes[full_pairs] = src[full_pairs] << 4;
            }
            Self {
                len: new_len as u8,
                bytes,
            }
        }
    }

    #[inline]
    pub fn common_prefix_len(&self, other: &Self) -> usize {
        let min_len = self.len.min(other.len) as usize;
        let full_bytes = min_len >> 1;
        for i in 0..full_bytes {
            let diff = self.bytes[i] ^ other.bytes[i];
            if diff != 0 {
                return (i << 1) + usize::from((diff & 0xf0) == 0);
            }
        }
        if (min_len & 1) == 1 && (self.bytes[full_bytes] & 0xf0) != (other.bytes[full_bytes] & 0xf0)
        {
            return full_bytes << 1;
        }
        min_len
    }
}

impl From<CompactPath> for NibblePath {
    #[inline]
    fn from(p: CompactPath) -> Self {
        p.to_nibble_path()
    }
}

impl TryFrom<NibblePath> for CompactPath {
    type Error = KeyError;

    #[inline]
    fn try_from(p: NibblePath) -> Result<Self, KeyError> {
        Self::from_nibble_path(&p)
    }
}

/// Milestone 51: 4-byte (`u32`) inline-Merkle anchor prefix (`len in 0..=7` nibbles).
///
/// Every Format v2–v6 state and storage adaptive anchor prefix has `len <= 6`
/// (`V6_*_MAX_ADAPTIVE_DEPTH = 7`), so packing `(len: 4 bits) | (nibbles[0..len]: 28 bits)` into a
/// single `u32` shrinks:
/// - State anchor HashMap keys from `65 B -> 4 B` (`16×` smaller, single-instruction `u32` Hash/Eq),
/// - Storage anchor HashMap keys `(AccountHash, prefix)` from `97 B -> 36 B` (`-63%`),
/// - `AnchorDelta` from `152 B -> 88 B` (`-42%`),
/// - `V2DeepAnchorCache` storage/pinned shards by `~17 MiB` of L3 working set,
/// - `from_path_prefix(path, d)` from a 65-byte `[u8; 64]` copy to 3 CPU instructions!
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct CompactAnchorPrefix(u32);

const _: () = assert!(std::mem::size_of::<CompactAnchorPrefix>() == 4);
const _: () = assert!(std::mem::size_of::<(AccountHash, CompactAnchorPrefix)>() == 36);

impl CompactAnchorPrefix {
    /// Maximum nibble length representable in 28 nibble bits (`0..=7`).
    pub const MAX_LEN: usize = 7;

    /// Empty 0-nibble root anchor prefix (`D = 0`).
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn raw_u32(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_raw_u32(raw: u32) -> Option<Self> {
        let depth = (raw >> 28) as usize;
        let idx = (raw & 0x0fff_ffff) as usize;
        if depth > Self::MAX_LEN || idx >= (1usize << (depth * 4)) {
            None
        } else {
            Some(Self(raw))
        }
    }

    #[inline]
    pub const fn len(self) -> usize {
        (self.0 >> 28) as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Exact integer bucket index (`0..(1 << (len * 4))`) in 1 CPU instruction!
    #[inline]
    pub const fn bucket_index(self) -> usize {
        (self.0 & 0x0fff_ffff) as usize
    }

    /// Construct from `(idx, depth)` where `depth <= 7` and `idx < (1 << (depth * 4))`.
    #[inline]
    pub const fn from_bucket_index(idx: usize, depth: usize) -> Self {
        assert!(
            depth <= Self::MAX_LEN,
            "CompactAnchorPrefix depth exceeds MAX_LEN (7)"
        );
        assert!(
            idx < (1usize << (depth * 4)),
            "CompactAnchorPrefix bucket_idx out of bounds for depth"
        );
        Self(((depth as u32) << 28) | ((idx as u32) & 0x0fff_ffff))
    }

    /// Extract the first `len` nibbles (`len <= 7`) of `path` in 3 CPU instructions (zero
    /// 65-byte `NibblePath::slice` copy!).
    #[inline]
    pub fn from_path_prefix(path: &NibblePath, len: usize) -> Self {
        assert!(
            len <= Self::MAX_LEN && len <= path.len(),
            "CompactAnchorPrefix::from_path_prefix len {len} out of bounds (path len {})",
            path.len()
        );
        if len == 0 {
            return Self::EMPTY;
        }
        let raw = u32::from_be_bytes([path.bytes[0], path.bytes[1], path.bytes[2], path.bytes[3]]);
        let nibs = raw >> (32 - len * 4);
        Self(((len as u32) << 28) | nibs)
    }

    /// Fallible conversion from an arbitrary [`NibblePath`] (`Some` iff `path.len() <= 7`).
    #[inline]
    pub fn from_nibble_path(path: &NibblePath) -> Option<Self> {
        let len = path.len();
        if len > Self::MAX_LEN {
            return None;
        }
        Some(Self::from_path_prefix(path, len))
    }

    /// Append a single nibble (`0..=15`), returning `None` if `len == 7` or `nib > 15`.
    #[inline]
    pub const fn push(self, nib: u8) -> Option<Self> {
        let len = self.len();
        if len >= Self::MAX_LEN || nib > 15 {
            return None;
        }
        Some(Self(
            (((len + 1) as u32) << 28) | ((self.0 & 0x0fff_ffff) << 4) | (nib as u32),
        ))
    }

    /// Return the nibble at `idx < self.len()`.
    #[inline]
    pub const fn get(self, idx: usize) -> u8 {
        let len = self.len();
        assert!(idx < len, "CompactAnchorPrefix::get out of bounds");
        ((self.0 >> ((len - 1 - idx) * 4)) & 0x0f) as u8
    }

    /// Expand back to a canonical [`NibblePath`] (4 instructions, zero loop!).
    #[inline]
    pub fn to_nibble_path(self) -> NibblePath {
        let len = self.len();
        if len == 0 {
            return NibblePath::empty();
        }
        let shifted = (self.0 & 0x0fff_ffff) << (32 - len * 4);
        let be = shifted.to_be_bytes();
        let mut bytes = [0u8; 64];
        bytes[0] = be[0];
        bytes[1] = be[1];
        bytes[2] = be[2];
        bytes[3] = be[3];
        NibblePath {
            len: len as u8,
            bytes,
        }
    }
}

impl From<CompactAnchorPrefix> for NibblePath {
    #[inline]
    fn from(p: CompactAnchorPrefix) -> Self {
        p.to_nibble_path()
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `NibblePath::from_packed_checked` enforces canonical length & odd-nibble padding
    /// without panicking, and `NibblePath::slice(start, end)` preserves exact nibble-by-nibble
    /// values with zero trailing odd-nibble garbage.
    #[kani::proof]
    #[kani::unwind(18)]
    fn kani_nibble_path_packed_and_slice_equivalence() {
        let nibble_len: usize = kani::any();
        kani::assume(nibble_len <= 16);
        let packed_len: usize = kani::any();
        kani::assume(packed_len <= 10);
        let raw: [u8; 10] = kani::any();

        match NibblePath::from_packed_checked(&raw[..packed_len], nibble_len) {
            Ok(path) => {
                assert_eq!(path.len(), nibble_len);
                assert_eq!(packed_len, nibble_len.div_ceil(2));
                if (nibble_len & 1) == 1 {
                    assert_eq!(raw[packed_len - 1] & 0x0f, 0);
                }

                // Verify `slice(start, end)` nibble-for-nibble for all valid subranges.
                let start: usize = kani::any();
                let end: usize = kani::any();
                kani::assume(start <= end && end <= nibble_len);
                let sliced = path.slice(start, end);
                assert_eq!(sliced.len(), end - start);
                for i in 0..(end - start) {
                    assert_eq!(sliced.get(i), path.get(start + i));
                }
                if (sliced.len() & 1) == 1 {
                    let last_byte = sliced.packed_bytes()[sliced.len().div_ceil(2) - 1];
                    assert_eq!(last_byte & 0x0f, 0);
                }
            }
            Err(_) => {}
        }
    }

    /// Proves `CompactAnchorPrefix` 32-bit packing/unpacking (`from_path_prefix`, `push`, `get`,
    /// `to_nibble_path`) is bit-for-bit identical to `NibblePath` for ALL prefixes of length 0..=7.
    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_compact_anchor_prefix_bijection() {
        let len: usize = kani::any();
        kani::assume(len <= CompactAnchorPrefix::MAX_LEN);
        let mut nibbles = [0u8; 7];
        for i in 0..len {
            let n: u8 = kani::any();
            kani::assume(n < 16);
            nibbles[i] = n;
        }
        let path = NibblePath::from_nibbles(&nibbles[..len]).unwrap();
        let compact = CompactAnchorPrefix::from_nibble_path(&path).unwrap();
        assert_eq!(compact.len(), len);
        for i in 0..len {
            assert_eq!(compact.get(i), nibbles[i]);
        }
        assert_eq!(compact.to_nibble_path(), path);

        let extra: u8 = kani::any();
        match compact.push(extra) {
            Some(pushed) => {
                assert!(len < CompactAnchorPrefix::MAX_LEN && extra < 16);
                assert_eq!(pushed.len(), len + 1);
                assert_eq!(pushed.get(len), extra);
            }
            None => {
                assert!(len >= CompactAnchorPrefix::MAX_LEN || extra > 15);
            }
        }
    }
}

#[cfg(test)]
mod concat_tests {
    use super::*;

    #[test]
    fn nibble_path_concat_matches_reference_for_all_lengths_and_zeroes_tail() {
        for a_len in 0..=MAX_NIBBLES {
            let a_nibs: Vec<u8> = (0..a_len).map(|i| ((i * 7 + 3) & 0x0f) as u8).collect();
            let a = NibblePath::from_nibbles(&a_nibs).unwrap();
            for b_len in 0..=(MAX_NIBBLES - a_len) {
                let b_nibs: Vec<u8> = (0..b_len).map(|i| ((i * 11 + 5) & 0x0f) as u8).collect();
                let b = NibblePath::from_nibbles(&b_nibs).unwrap();
                let got = a.concat(&b).unwrap();
                let mut expected_nibs = a_nibs.clone();
                expected_nibs.extend_from_slice(&b_nibs);
                let expected = NibblePath::from_nibbles(&expected_nibs).unwrap();
                assert_eq!(got, expected, "mismatch for a_len={a_len}, b_len={b_len}");
                assert_eq!(
                    got.bytes, expected.bytes,
                    "dirty tail bytes for a_len={a_len}, b_len={b_len}"
                );
            }
        }
        let full = NibblePath::from_nibbles(&vec![0xau8; MAX_NIBBLES]).unwrap();
        let one = NibblePath::from_nibbles(&[0x5]).unwrap();
        assert_eq!(
            full.concat(&one),
            Err(KeyError::PathTooLong(MAX_NIBBLES + 1))
        );
    }

    #[test]
    fn packed_slice_all_offsets_and_lengths() {
        for len in 0..=MAX_NIBBLES {
            let nibs: Vec<u8> = (0..len).map(|i| ((i * 13 + 7) & 0x0f) as u8).collect();
            let path = NibblePath::from_nibbles(&nibs).unwrap();
            let step = if len > 32 { 7 } else { 1 };
            let mut start = 0usize;
            while start <= len {
                let mut end = start;
                while end <= len {
                    let expected = path.slice(start, end);
                    let byte_count = (end - start).div_ceil(2);
                    let mut dst = vec![0xAAu8; byte_count];
                    path.write_packed_slice(start, end, &mut dst);
                    assert_eq!(
                        dst.as_slice(),
                        expected.packed_bytes(),
                        "write_packed_slice mismatch for len={len}, start={start}, end={end}"
                    );
                    if end == len {
                        break;
                    }
                    end = (end + step).min(len);
                }
                if start == len {
                    break;
                }
                start = (start + step).min(len);
            }
        }
    }
}
