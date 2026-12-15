#![forbid(unsafe_code)]

use bytes::Bytes;
use thiserror::Error;

use crate::key::{EMPTY_KECCAK_HASH, EMPTY_TRIE_HASH, H256, U256, keccak256};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CodecError {
    #[error("truncated input: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    #[error("trailing bytes: {0} unexpected byte(s)")]
    TrailingBytes(usize),
    #[error("unknown slim account flags: 0x{0:02x}")]
    UnknownSlimFlags(u8),
    #[error("invalid nonce length in slim account: {0}")]
    InvalidNonceLen(u8),
    #[error("invalid balance length in slim account: {0}")]
    InvalidBalanceLen(u8),
    #[error("non-canonical leading zero byte in big-endian integer")]
    LeadingZero,
    #[error("explicit default storage_root encoded with flag bit 0 set")]
    ExplicitDefaultStorageRoot,
    #[error("explicit default code_hash encoded with flag bit 1 set")]
    ExplicitDefaultCodeHash,
    #[error("zero storage value cannot be stored inline")]
    ZeroStorageValue,
    #[error("storage value exceeds 32 bytes: {0}")]
    StorageValueTooLong(usize),
    #[error("invalid node kind: {0}")]
    InvalidNodeKind(u8),
    #[error("non-zero child bitmap 0x{bitmap:04x} for non-branch node kind {kind:?}")]
    NonBranchBitmap { kind: NodeKind, bitmap: u16 },
    #[error("node hash mismatch: header {expected}, keccak256(rlp) {actual}")]
    NodeHashMismatch { expected: H256, actual: H256 },
    #[error("invalid empty root node RLP (expected single byte 0x80)")]
    InvalidEmptyRootRlp,
    #[error("malformed RLP: {0}")]
    MalformedRlp(&'static str),
}

/// Format v6 2-bit storage root-anchor placement hint stored inside `SlimAccount.flags` bits
/// `0x0c` (`0 B` disk overhead, strictly `0` in Formats v1–v5).
///
/// Eliminates all negative `merkle_root` probes on inline (`<= 8` slot) and leaf-split
/// co-located contracts (`9..~128` slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum StorageAnchorLoc {
    /// Legacy Format v1–v5 account or EOA (`storage_root == EMPTY_TRIE_HASH`).
    #[default]
    Unknown = 0,
    /// Format v6 small contract (`<= V6_STORAGE_SPLIT_THRESHOLD` live slots): no `Tag 5` anchor
    /// exists in either tree — scan flat slots directly on the `SLOAD` page!
    Inline = 1,
    /// Format v6 medium leaf-split contract: `D = 0` `Tag 5` anchor lives CO-LOCATED in
    /// `physical_root` immediately after `FlatAccount(acct)` on the same `DataV5` leaf page!
    CoLocated = 2,
    /// Format v6 large/mega interior-split contract: `D = 0` `Tag 5` anchor lives in `merkle_root`.
    MerkleTree = 3,
}

impl StorageAnchorLoc {
    #[inline]
    pub const fn from_flags(flags: u8) -> Self {
        match (flags >> 2) & 0x03 {
            0 => Self::Unknown,
            1 => Self::Inline,
            2 => Self::CoLocated,
            _ => Self::MerkleTree,
        }
    }

    #[inline]
    pub const fn to_flag_bits(self) -> u8 {
        (self as u8) << 2
    }
}

/// Canonical Ethereum account state matching `ethrex_common::types::AccountState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccountState {
    pub nonce: u64,
    pub balance: U256,
    pub storage_root: H256,
    pub code_hash: H256,
}

impl Default for AccountState {
    #[inline]
    fn default() -> Self {
        Self {
            nonce: 0,
            balance: U256::ZERO,
            storage_root: EMPTY_TRIE_HASH,
            code_hash: EMPTY_KECCAK_HASH,
        }
    }
}

impl AccountState {
    /// Encode as canonical full Ethereum `AccountState` RLP list into a fixed stack buffer
    /// with **zero heap allocations**: `[nonce, balance, storage_root, code_hash]`.
    ///
    /// Payload length is always in `68..=108` (`> 55` and `<= 255`), so the RLP list header
    /// is unconditionally 2 bytes (`[0xf8, payload_len]`).
    #[inline]
    pub fn encode_rlp_stack<'a>(&self, buf: &'a mut [u8; 112]) -> &'a [u8] {
        let mut pos = 2usize;

        // 1. nonce (u64)
        if self.nonce == 0 {
            buf[pos] = 0x80;
            pos += 1;
        } else {
            let be = self.nonce.to_be_bytes();
            let start = be.iter().position(|&b| b != 0).unwrap_or(8);
            let slice = &be[start..];
            if slice.len() == 1 && slice[0] < 0x80 {
                buf[pos] = slice[0];
                pos += 1;
            } else {
                buf[pos] = 0x80 + slice.len() as u8;
                pos += 1;
                buf[pos..pos + slice.len()].copy_from_slice(slice);
                pos += slice.len();
            }
        }

        // 2. balance (U256)
        let bal_min = self.balance.to_minimal_be_bytes();
        if bal_min.len() == 1 && bal_min[0] < 0x80 {
            buf[pos] = bal_min[0];
            pos += 1;
        } else {
            buf[pos] = 0x80 + bal_min.len() as u8;
            pos += 1;
            buf[pos..pos + bal_min.len()].copy_from_slice(bal_min);
            pos += bal_min.len();
        }

        // 3. storage_root (32 bytes -> 0xa0 || bytes)
        buf[pos] = 0xa0;
        pos += 1;
        buf[pos..pos + 32].copy_from_slice(self.storage_root.as_bytes());
        pos += 32;

        // 4. code_hash (32 bytes -> 0xa0 || bytes)
        buf[pos] = 0xa0;
        pos += 1;
        buf[pos..pos + 32].copy_from_slice(self.code_hash.as_bytes());
        pos += 32;

        let payload_len = pos - 2;
        debug_assert!((68..=108).contains(&payload_len));
        buf[0] = 0xf8;
        buf[1] = payload_len as u8;
        &buf[..pos]
    }

    /// Encode as canonical full Ethereum `AccountState` RLP list:
    /// `[nonce, balance, storage_root, code_hash]`.
    pub fn encode_rlp(&self) -> Vec<u8> {
        let mut buf = [0u8; 112];
        self.encode_rlp_stack(&mut buf).to_vec()
    }

    /// Decode canonical full Ethereum `AccountState` RLP list.
    pub fn decode_rlp(input: &[u8]) -> Result<Self, CodecError> {
        let items = rlp_decode_list(input)?;
        if items.len() != 4 {
            return Err(CodecError::MalformedRlp("AccountState must have 4 fields"));
        }
        let nonce = rlp_decode_u64(items[0])?;
        let balance = rlp_decode_u256(items[1])?;
        let storage_root = rlp_decode_h256(items[2])?;
        let code_hash = rlp_decode_h256(items[3])?;
        Ok(Self {
            nonce,
            balance,
            storage_root,
            code_hash,
        })
    }

    /// Encode into `ethrexdb` `SlimAccount` disk format per ARCHITECTURE.md §2.
    pub fn encode_slim(&self, out: &mut Vec<u8>) {
        self.encode_slim_with_loc(out, StorageAnchorLoc::Unknown);
    }

    /// Encode into `SlimAccount` with an optional Format v6 2-bit `StorageAnchorLoc` hint
    /// packed into `flags` bits `0x0c` (`0 B` overhead; forced to `Unknown` when storage is empty).
    pub fn encode_slim_with_loc(&self, out: &mut Vec<u8>, loc: StorageAnchorLoc) {
        let mut flags = 0u8;
        if self.storage_root != EMPTY_TRIE_HASH {
            flags |= 0x01;
            flags |= loc.to_flag_bits();
        }
        if self.code_hash != EMPTY_KECCAK_HASH {
            flags |= 0x02;
        }
        let nonce_be = self.nonce.to_be_bytes();
        let nonce_start = nonce_be.iter().position(|&b| b != 0).unwrap_or(8);
        let nonce_min = &nonce_be[nonce_start..];
        let balance_min = self.balance.to_minimal_be_bytes();

        out.push(flags);
        out.push(nonce_min.len() as u8);
        out.push(balance_min.len() as u8);
        out.extend_from_slice(nonce_min);
        out.extend_from_slice(balance_min);
        if (flags & 0x01) != 0 {
            out.extend_from_slice(self.storage_root.as_bytes());
        }
        if (flags & 0x02) != 0 {
            out.extend_from_slice(self.code_hash.as_bytes());
        }
    }

    pub fn encode_slim_to_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(75);
        self.encode_slim(&mut out);
        out
    }

    /// Decode and strictly validate `SlimAccount` disk format per ARCHITECTURE.md §2 (v1–v5 strict).
    pub fn decode_slim(input: &[u8]) -> Result<Self, CodecError> {
        Self::decode_slim_inner(input, false).map(|(acct, _)| acct)
    }

    /// Decode `SlimAccount` allowing Format v6 2-bit `StorageAnchorLoc` hints in `flags` bits `0x0c`.
    pub fn decode_slim_v6(input: &[u8]) -> Result<(Self, StorageAnchorLoc), CodecError> {
        Self::decode_slim_inner(input, true)
    }

    fn decode_slim_inner(
        input: &[u8],
        allow_v6_loc: bool,
    ) -> Result<(Self, StorageAnchorLoc), CodecError> {
        if input.len() < 3 {
            return Err(CodecError::Truncated {
                expected: 3,
                actual: input.len(),
            });
        }
        let flags = input[0];
        let allowed_mask = if allow_v6_loc { 0x0f } else { 0x03 };
        if (flags & !allowed_mask) != 0 {
            return Err(CodecError::UnknownSlimFlags(flags));
        }
        let loc = StorageAnchorLoc::from_flags(flags);
        if (flags & 0x01) == 0 && loc != StorageAnchorLoc::Unknown {
            return Err(CodecError::UnknownSlimFlags(flags));
        }
        let nonce_len = input[1] as usize;
        let balance_len = input[2] as usize;
        if nonce_len > 8 {
            return Err(CodecError::InvalidNonceLen(input[1]));
        }
        if balance_len > 32 {
            return Err(CodecError::InvalidBalanceLen(input[2]));
        }
        let has_storage_root = (flags & 0x01) != 0;
        let has_code_hash = (flags & 0x02) != 0;
        let expected_len = 3
            + nonce_len
            + balance_len
            + if has_storage_root { 32 } else { 0 }
            + if has_code_hash { 32 } else { 0 };
        if input.len() < expected_len {
            return Err(CodecError::Truncated {
                expected: expected_len,
                actual: input.len(),
            });
        }
        if input.len() > expected_len {
            return Err(CodecError::TrailingBytes(input.len() - expected_len));
        }

        let mut pos = 3;
        let nonce_slice = &input[pos..pos + nonce_len];
        pos += nonce_len;
        if !nonce_slice.is_empty() && nonce_slice[0] == 0 {
            return Err(CodecError::LeadingZero);
        }
        let mut nonce_buf = [0u8; 8];
        nonce_buf[8 - nonce_len..].copy_from_slice(nonce_slice);
        let nonce = u64::from_be_bytes(nonce_buf);

        let balance_slice = &input[pos..pos + balance_len];
        pos += balance_len;
        if !balance_slice.is_empty() && balance_slice[0] == 0 {
            return Err(CodecError::LeadingZero);
        }
        let mut balance_buf = [0u8; 32];
        balance_buf[32 - balance_len..].copy_from_slice(balance_slice);
        let balance = U256(balance_buf);

        let storage_root = if has_storage_root {
            let mut h = [0u8; 32];
            h.copy_from_slice(&input[pos..pos + 32]);
            pos += 32;
            let root = H256(h);
            if root == EMPTY_TRIE_HASH {
                return Err(CodecError::ExplicitDefaultStorageRoot);
            }
            root
        } else {
            EMPTY_TRIE_HASH
        };

        let code_hash = if has_code_hash {
            let mut h = [0u8; 32];
            h.copy_from_slice(&input[pos..pos + 32]);
            let hash = H256(h);
            if hash == EMPTY_KECCAK_HASH {
                return Err(CodecError::ExplicitDefaultCodeHash);
            }
            hash
        } else {
            EMPTY_KECCAK_HASH
        };

        Ok((
            Self {
                nonce,
                balance,
                storage_root,
                code_hash,
            },
            loc,
        ))
    }
}

/// Inline value for Tag 1 (flat account): `storage_generation:u64 || SlimAccount`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatAccountRow {
    pub storage_generation: u64,
    pub account: AccountState,
}

impl FlatAccountRow {
    pub fn encode(&self) -> Vec<u8> {
        self.encode_v6(StorageAnchorLoc::Unknown)
    }

    pub fn encode_v6(&self, loc: StorageAnchorLoc) -> Vec<u8> {
        let mut out = Vec::with_capacity(83);
        out.extend_from_slice(&self.storage_generation.to_le_bytes());
        self.account.encode_slim_with_loc(&mut out, loc);
        out
    }

    /// Strict Format v1–v5 decode (rejects reserved bits `0x0c` in `SlimAccount.flags`).
    pub fn decode(input: &[u8]) -> Result<Self, CodecError> {
        Self::decode_strict_legacy(input)
    }

    /// Format-aware decode: strictly rejects reserved bits `0x0c` on Formats v1–v5 and parses
    /// 2-bit `StorageAnchorLoc` hints on Format v6 (`is_v6 == true`).
    #[inline]
    pub fn decode_for_format(
        input: &[u8],
        is_v6: bool,
    ) -> Result<(Self, StorageAnchorLoc), CodecError> {
        if is_v6 {
            Self::decode_v6(input)
        } else {
            Self::decode_strict_legacy(input).map(|r| (r, StorageAnchorLoc::Unknown))
        }
    }

    /// Strict Format v1–v5 decode (rejects bits `0x0c` in `SlimAccount.flags`).
    pub fn decode_strict_legacy(input: &[u8]) -> Result<Self, CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let account = AccountState::decode_slim(&input[8..])?;
        Ok(Self {
            storage_generation,
            account,
        })
    }

    /// Decode `(FlatAccountRow, StorageAnchorLoc)` (handles both legacy v1–v5 and Format v6).
    pub fn decode_v6(input: &[u8]) -> Result<(Self, StorageAnchorLoc), CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let (account, loc) = AccountState::decode_slim_v6(&input[8..])?;
        Ok((
            Self {
                storage_generation,
                account,
            },
            loc,
        ))
    }
}

/// Inline value for Tag 3 (flat storage): `storage_generation:u64 || minimal_nonzero_U256_BE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatStorageRow {
    pub storage_generation: u64,
    pub value: U256,
}

impl FlatStorageRow {
    pub fn encode(&self) -> Result<Vec<u8>, CodecError> {
        if self.value.is_zero() {
            return Err(CodecError::ZeroStorageValue);
        }
        let min = self.value.to_minimal_be_bytes();
        let mut out = Vec::with_capacity(8 + min.len());
        out.extend_from_slice(&self.storage_generation.to_le_bytes());
        out.extend_from_slice(min);
        Ok(out)
    }

    pub fn decode(input: &[u8]) -> Result<Self, CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let val_bytes = &input[8..];
        if val_bytes.is_empty() {
            return Err(CodecError::ZeroStorageValue);
        }
        if val_bytes.len() > 32 {
            return Err(CodecError::StorageValueTooLong(val_bytes.len()));
        }
        if val_bytes[0] == 0 {
            return Err(CodecError::LeadingZero);
        }
        let mut buf = [0u8; 32];
        buf[32 - val_bytes.len()..].copy_from_slice(val_bytes);
        Ok(Self {
            storage_generation,
            value: U256(buf),
        })
    }
}

/// MPT node kind discriminator per ARCHITECTURE.md §2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeKind {
    EmptyRoot = 0,
    Branch = 1,
    Extension = 2,
    Leaf = 3,
}

impl TryFrom<u8> for NodeKind {
    type Error = CodecError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::EmptyRoot),
            1 => Ok(Self::Branch),
            2 => Ok(Self::Extension),
            3 => Ok(Self::Leaf),
            other => Err(CodecError::InvalidNodeKind(other)),
        }
    }
}

/// Inline `NodeValue` for Tag 0 (and payload of Tag 2):
/// `kind:u8 || child_bitmap:u16(LE) || keccak256(rlp):[u8;32] || canonical_rlp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeValue {
    pub kind: NodeKind,
    pub child_bitmap: u16,
    pub hash: H256,
    pub rlp: Bytes,
}

impl NodeValue {
    /// Canonical empty root marker (`[0x80]`).
    pub fn empty_root() -> Self {
        Self {
            kind: NodeKind::EmptyRoot,
            child_bitmap: 0,
            hash: EMPTY_TRIE_HASH,
            rlp: Bytes::from_static(&[0x80]),
        }
    }

    /// Construct a validated `NodeValue` from canonical Ethereum MPT node RLP bytes.
    pub fn from_rlp(rlp: Bytes) -> Result<Self, CodecError> {
        if rlp.as_ref() == [0x80] {
            return Ok(Self::empty_root());
        }
        let items = rlp_decode_list(&rlp)?;
        let (kind, child_bitmap) = match items.len() {
            17 => {
                let mut bitmap = 0u16;
                for (i, item) in items[..16].iter().enumerate() {
                    if *item != [0x80] {
                        bitmap |= 1u16 << i;
                    }
                }
                (NodeKind::Branch, bitmap)
            }
            2 => {
                let compact = rlp_decode_bytes(items[0])?;
                if compact.is_empty() {
                    return Err(CodecError::MalformedRlp("empty compact path in 2-item node"));
                }
                let flag = compact[0] >> 4;
                let kind = match flag {
                    0 | 1 => NodeKind::Extension,
                    2 | 3 => NodeKind::Leaf,
                    _ => return Err(CodecError::MalformedRlp("invalid HP compact prefix flag")),
                };
                (kind, 0u16)
            }
            _ => {
                return Err(CodecError::MalformedRlp(
                    "MPT node list must have 2 or 17 items",
                ));
            }
        };
        let hash = keccak256(&rlp);
        Ok(Self {
            kind,
            child_bitmap,
            hash,
            rlp,
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(35 + self.rlp.len());
        out.push(self.kind as u8);
        out.extend_from_slice(&self.child_bitmap.to_le_bytes());
        out.extend_from_slice(self.hash.as_bytes());
        out.extend_from_slice(&self.rlp);
        out
    }

    /// Zero-copy, zero-keccak fast path for extracting the canonical MPT node RLP slice from a
    /// hardware-CRC32C-verified 4 KiB page.
    ///
    /// Validates the 35-byte `NodeValue` framing header (`kind`, `child_bitmap`, and `[0x80]` for
    /// `EmptyRoot`) without recomputing `keccak256(rlp)` on every hot read (the hash was computed
    /// and checked at write time, and `NodeValue::decode` / `ethrexdb-verify` remain available for
    /// full deep scrubbing).
    #[inline]
    pub fn decode_rlp_fast(input: &[u8]) -> Result<&[u8], CodecError> {
        if input.len() < 35 {
            return Err(CodecError::Truncated {
                expected: 35,
                actual: input.len(),
            });
        }
        let kind = NodeKind::try_from(input[0])?;
        let child_bitmap = u16::from_le_bytes([input[1], input[2]]);
        if kind != NodeKind::Branch && child_bitmap != 0 {
            return Err(CodecError::NonBranchBitmap {
                kind,
                bitmap: child_bitmap,
            });
        }
        let rlp_slice = &input[35..];
        if kind == NodeKind::EmptyRoot && rlp_slice != [0x80] {
            return Err(CodecError::InvalidEmptyRootRlp);
        }
        Ok(rlp_slice)
    }

    pub fn decode(input: &[u8]) -> Result<Self, CodecError> {
        if input.len() < 35 {
            return Err(CodecError::Truncated {
                expected: 35,
                actual: input.len(),
            });
        }
        let kind = NodeKind::try_from(input[0])?;
        let child_bitmap = u16::from_le_bytes([input[1], input[2]]);
        if kind != NodeKind::Branch && child_bitmap != 0 {
            return Err(CodecError::NonBranchBitmap {
                kind,
                bitmap: child_bitmap,
            });
        }
        let mut hash_bytes = [0u8; 32];
        hash_bytes.copy_from_slice(&input[3..35]);
        let expected = H256(hash_bytes);
        let rlp_slice = &input[35..];
        if kind == NodeKind::EmptyRoot && rlp_slice != [0x80] {
            return Err(CodecError::InvalidEmptyRootRlp);
        }
        let actual = keccak256(rlp_slice);
        if actual != expected {
            return Err(CodecError::NodeHashMismatch { expected, actual });
        }
        Ok(Self {
            kind,
            child_bitmap,
            hash: expected,
            rlp: Bytes::copy_from_slice(rlp_slice),
        })
    }
}

/// Inline value for Tag 2 (storage MPT node): `storage_generation:u64 || NodeValue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageNodeRow {
    pub storage_generation: u64,
    pub node: NodeValue,
}

impl StorageNodeRow {
    pub fn encode(&self) -> Vec<u8> {
        let node_bytes = self.node.encode();
        let mut out = Vec::with_capacity(8 + node_bytes.len());
        out.extend_from_slice(&self.storage_generation.to_le_bytes());
        out.extend_from_slice(&node_bytes);
        out
    }

    /// Zero-copy, zero-keccak fast path decoding `(storage_generation, rlp_slice)` from a
    /// hardware-CRC32C-verified 4 KiB page.
    #[inline]
    pub fn decode_fast(input: &[u8]) -> Result<(u64, &[u8]), CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let rlp = NodeValue::decode_rlp_fast(&input[8..])?;
        Ok((storage_generation, rlp))
    }

    pub fn decode(input: &[u8]) -> Result<Self, CodecError> {
        if input.len() < 8 {
            return Err(CodecError::Truncated {
                expected: 8,
                actual: input.len(),
            });
        }
        let storage_generation = u64::from_le_bytes(input[0..8].try_into().unwrap());
        let node = NodeValue::decode(&input[8..])?;
        Ok(Self {
            storage_generation,
            node,
        })
    }
}

// ============================================================================
// Minimal, canonical Ethereum RLP helpers (zero external RLP crate overhead)
// ============================================================================

pub fn rlp_encode_bytes(data: &[u8], out: &mut Vec<u8>) {
    if data.len() == 1 && data[0] < 0x80 {
        out.push(data[0]);
    } else if data.len() <= 55 {
        out.push(0x80 + data.len() as u8);
        out.extend_from_slice(data);
    } else {
        let len_bytes = minimal_usize_be(data.len());
        out.push(0xb7 + len_bytes.len() as u8);
        out.extend_from_slice(&len_bytes);
        out.extend_from_slice(data);
    }
}

pub fn rlp_encode_u64(v: u64, out: &mut Vec<u8>) {
    if v == 0 {
        out.push(0x80);
        return;
    }
    let be = v.to_be_bytes();
    let start = be.iter().position(|&b| b != 0).unwrap_or(8);
    rlp_encode_bytes(&be[start..], out);
}

pub fn rlp_encode_u256(v: &U256, out: &mut Vec<u8>) {
    rlp_encode_bytes(v.to_minimal_be_bytes(), out);
}

/// Encode a canonical Ethereum `U256` RLP item into a 33-byte stack buffer with **zero heap
/// allocations**.
#[inline]
pub fn rlp_encode_u256_stack<'a>(v: &U256, buf: &'a mut [u8; 33]) -> &'a [u8] {
    let data = v.to_minimal_be_bytes();
    if data.len() == 1 && data[0] < 0x80 {
        buf[0] = data[0];
        &buf[..1]
    } else {
        buf[0] = 0x80 + data.len() as u8;
        buf[1..1 + data.len()].copy_from_slice(data);
        &buf[..1 + data.len()]
    }
}

pub fn rlp_encode_list_header(payload_len: usize, out: &mut Vec<u8>) {
    if payload_len <= 55 {
        out.push(0xc0 + payload_len as u8);
    } else {
        let len_bytes = minimal_usize_be(payload_len);
        out.push(0xf7 + len_bytes.len() as u8);
        out.extend_from_slice(&len_bytes);
    }
}

fn minimal_usize_be(v: usize) -> Vec<u8> {
    let be = (v as u64).to_be_bytes();
    let start = be.iter().position(|&b| b != 0).unwrap_or(8);
    be[start..].to_vec()
}

/// Split a single raw RLP item (including its header) from the start of `input`.
pub fn rlp_split_item(input: &[u8]) -> Result<(&[u8], &[u8]), CodecError> {
    if input.is_empty() {
        return Err(CodecError::MalformedRlp("unexpected empty RLP input"));
    }
    let b = input[0];
    let total_len = if b < 0x80 {
        1
    } else if b <= 0xb7 {
        let str_len = (b - 0x80) as usize;
        if str_len == 1 && input.len() >= 2 && input[1] < 0x80 {
            return Err(CodecError::MalformedRlp("non-canonical single byte string"));
        }
        1 + str_len
    } else if b <= 0xbf {
        let len_of_len = (b - 0xb7) as usize;
        let str_len = read_be_len(input, 1, len_of_len)?;
        if str_len <= 55 {
            return Err(CodecError::MalformedRlp("non-canonical long string length"));
        }
        1 + len_of_len + str_len
    } else if b <= 0xf7 {
        let list_len = (b - 0xc0) as usize;
        1 + list_len
    } else {
        let len_of_len = (b - 0xf7) as usize;
        let list_len = read_be_len(input, 1, len_of_len)?;
        if list_len <= 55 {
            return Err(CodecError::MalformedRlp("non-canonical long list length"));
        }
        1 + len_of_len + list_len
    };
    if input.len() < total_len {
        return Err(CodecError::MalformedRlp("truncated RLP item"));
    }
    Ok((&input[..total_len], &input[total_len..]))
}

fn read_be_len(input: &[u8], start: usize, len_of_len: usize) -> Result<usize, CodecError> {
    if len_of_len == 0 || len_of_len > 8 || input.len() < start + len_of_len {
        return Err(CodecError::MalformedRlp("invalid RLP length-of-length"));
    }
    let slice = &input[start..start + len_of_len];
    if slice[0] == 0 {
        return Err(CodecError::MalformedRlp("leading zero in RLP length"));
    }
    let mut val = 0usize;
    for &byte in slice {
        val = val
            .checked_shl(8)
            .and_then(|v| v.checked_add(byte as usize))
            .ok_or(CodecError::MalformedRlp("RLP length overflow"))?;
    }
    Ok(val)
}

/// Decode an RLP list into raw encoded element slices (each keeping its own RLP header).
pub fn rlp_decode_list(input: &[u8]) -> Result<Vec<&[u8]>, CodecError> {
    if input.is_empty() {
        return Err(CodecError::MalformedRlp("empty RLP list"));
    }
    let b = input[0];
    let (header_len, payload_len) = if (0xc0..=0xf7).contains(&b) {
        (1, (b - 0xc0) as usize)
    } else if b > 0xf7 {
        let len_of_len = (b - 0xf7) as usize;
        let payload_len = read_be_len(input, 1, len_of_len)?;
        if payload_len <= 55 {
            return Err(CodecError::MalformedRlp("non-canonical list length"));
        }
        (1 + len_of_len, payload_len)
    } else {
        return Err(CodecError::MalformedRlp("expected RLP list"));
    };
    if input.len() != header_len + payload_len {
        return Err(CodecError::MalformedRlp("RLP list length mismatch"));
    }
    let mut rem = &input[header_len..];
    let mut items = Vec::new();
    while !rem.is_empty() {
        let (item, rest) = rlp_split_item(rem)?;
        items.push(item);
        rem = rest;
    }
    Ok(items)
}

/// Decode an RLP byte string payload (must consume entire slice).
pub fn rlp_decode_bytes(input: &[u8]) -> Result<&[u8], CodecError> {
    if input.is_empty() {
        return Err(CodecError::MalformedRlp("empty RLP string"));
    }
    let b = input[0];
    let (start, len) = if b < 0x80 {
        (0, 1)
    } else if b <= 0xb7 {
        let l = (b - 0x80) as usize;
        if l == 1 && input.len() >= 2 && input[1] < 0x80 {
            return Err(CodecError::MalformedRlp("non-canonical single byte"));
        }
        (1, l)
    } else if b <= 0xbf {
        let lol = (b - 0xb7) as usize;
        let l = read_be_len(input, 1, lol)?;
        if l <= 55 {
            return Err(CodecError::MalformedRlp("non-canonical long string"));
        }
        (1 + lol, l)
    } else {
        return Err(CodecError::MalformedRlp("expected RLP byte string, got list"));
    };
    let Some(end) = start.checked_add(len) else {
        return Err(CodecError::MalformedRlp("RLP byte string length overflow"));
    };
    if input.len() != end {
        return Err(CodecError::MalformedRlp("RLP byte string length mismatch"));
    }
    Ok(&input[start..end])
}

pub fn rlp_decode_u64(input: &[u8]) -> Result<u64, CodecError> {
    let bytes = rlp_decode_bytes(input)?;
    if bytes.len() > 8 {
        return Err(CodecError::MalformedRlp("u64 overflow"));
    }
    if !bytes.is_empty() && bytes[0] == 0 {
        return Err(CodecError::LeadingZero);
    }
    let mut buf = [0u8; 8];
    buf[8 - bytes.len()..].copy_from_slice(bytes);
    Ok(u64::from_be_bytes(buf))
}

pub fn rlp_decode_u256(input: &[u8]) -> Result<U256, CodecError> {
    let bytes = rlp_decode_bytes(input)?;
    if bytes.len() > 32 {
        return Err(CodecError::MalformedRlp("U256 overflow"));
    }
    if !bytes.is_empty() && bytes[0] == 0 {
        return Err(CodecError::LeadingZero);
    }
    let mut buf = [0u8; 32];
    buf[32 - bytes.len()..].copy_from_slice(bytes);
    Ok(U256(buf))
}

pub fn rlp_decode_h256(input: &[u8]) -> Result<H256, CodecError> {
    let bytes = rlp_decode_bytes(input)?;
    if bytes.len() != 32 {
        return Err(CodecError::MalformedRlp("expected 32-byte H256"));
    }
    let mut buf = [0u8; 32];
    buf.copy_from_slice(bytes);
    Ok(H256(buf))
}

/// Decode Ethereum Hex-Prefix (HP) compact path into `(nibbles, is_leaf)`.
pub fn decode_hp_compact(compact: &[u8]) -> Result<(Vec<u8>, bool), CodecError> {
    if compact.is_empty() {
        return Err(CodecError::MalformedRlp("empty HP compact bytes"));
    }
    let first = compact[0];
    let flag = first >> 4;
    let is_leaf = match flag {
        0 | 1 => false,
        2 | 3 => true,
        _ => return Err(CodecError::MalformedRlp("invalid HP flag nibble")),
    };
    let odd = (flag & 1) == 1;
    let mut nibbles = Vec::with_capacity(compact.len() * 2);
    if odd {
        nibbles.push(first & 0x0f);
    } else if (first & 0x0f) != 0 {
        return Err(CodecError::MalformedRlp("non-zero even HP padding nibble"));
    }
    for &b in &compact[1..] {
        nibbles.push(b >> 4);
        nibbles.push(b & 0x0f);
    }
    Ok((nibbles, is_leaf))
}

/// Encode Ethereum Hex-Prefix (HP) compact path from nibbles and leaf flag.
pub fn encode_hp_compact(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
    let odd = (nibbles.len() & 1) == 1;
    let flag = (if is_leaf { 2u8 } else { 0u8 }) | (if odd { 1u8 } else { 0u8 });
    let mut out = Vec::with_capacity(1 + nibbles.len() / 2);
    let mut idx = 0;
    if odd {
        out.push((flag << 4) | (nibbles[0] & 0x0f));
        idx = 1;
    } else {
        out.push(flag << 4);
    }
    while idx < nibbles.len() {
        out.push(((nibbles[idx] & 0x0f) << 4) | (nibbles[idx + 1] & 0x0f));
        idx += 2;
    }
    out
}
