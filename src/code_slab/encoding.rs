//! How a record's payload holds its bytecode.
//!
//! Data files of version 1 store bytecode as it is. In version 3 every payload starts with a tag,
//! `bytecode length | COMPRESSED`, followed by the bytecode or by an LZ4 block made with the
//! dictionary below. Framing, checksum and recovery work on payloads and are the same for both.
//!
//! Version 2 had zstd frames instead and was in no release. They were a tenth smaller, but took more
//! than twice as long to decompress, which a block waits for when it calls a contract that is not
//! cached.
//!
//! The dictionary is part of the format: files written with it cannot be read without it. It is
//! built in, rather than trained per database, because a snap sync writes three million contracts
//! before it could train one. A better one needs a new data version.

use std::borrow::Cow;

use super::MAX_BYTECODE_LEN;
use super::lz4::Dictionary;

/// Common pieces of 7,478 Mainnet contracts, 64 KiB: as far as LZ4 can refer back.
static DICTIONARY: Dictionary = Dictionary::new(include_bytes!("evm-v3.dict"));
const TAG_LEN: usize = 4;
const COMPRESSED: u32 = 1 << 31;

/// How a data file stores bytecode. It is the same for all records of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Data version 1.
    Raw,
    /// Data version 3.
    Tagged,
}

impl Encoding {
    /// The encoding of a data file, or `.cidx`, with this version in its header.
    pub const fn from_version(version: u32) -> Option<Self> {
        match version {
            1 => Some(Self::Raw),
            3 => Some(Self::Tagged),
            _ => None,
        }
    }

    /// Version of the data file and of its `.cidx`.
    pub const fn version(self) -> u32 {
        match self {
            Self::Raw => 1,
            Self::Tagged => 3,
        }
    }

    /// Largest payload of a valid record: the longest bytecode, uncompressed, and its tag if any.
    pub const fn max_payload_len(self) -> usize {
        match self {
            Self::Raw => MAX_BYTECODE_LEN,
            Self::Tagged => MAX_BYTECODE_LEN + TAG_LEN,
        }
    }

    /// The payload that stores `code`.
    pub fn encode(self, code: &[u8]) -> Cow<'_, [u8]> {
        if self == Self::Raw {
            return Cow::Borrowed(code);
        }
        let len = code.len() as u32;
        let frame = DICTIONARY.compress(code).filter(|frame| frame.len() < code.len());
        let (tag, body) = match &frame {
            Some(frame) => (len | COMPRESSED, frame.as_slice()),
            None => (len, code),
        };
        Cow::Owned([&tag.to_le_bytes(), body].concat())
    }

    /// Length of the bytecode in `payload`, which is only worth trusting under a valid checksum.
    pub fn code_len(self, payload: &[u8]) -> Option<u32> {
        match self {
            Self::Raw => u32::try_from(payload.len()).ok(),
            // Uncompressed bytecode is all of the rest.
            Self::Tagged => {
                let (tag, body) = payload.split_first_chunk::<TAG_LEN>()?;
                let tag = u32::from_le_bytes(*tag);
                let len = tag & !COMPRESSED;
                let whole = tag & COMPRESSED != 0 || body.len() == len as usize;
                whole.then_some(len)
            }
        }
        // No empty bytecode is ever stored.
        .filter(|&len| len > 0 && len as usize <= MAX_BYTECODE_LEN)
    }

    /// The bytecode in `payload`, or `None` if it cannot be one. Damage can also give other bytes of the
    /// right length: the checksum of the record tells.
    pub fn decode(self, payload: &[u8]) -> Option<Cow<'_, [u8]>> {
        let len = self.code_len(payload)? as usize;
        if self == Self::Raw {
            return Some(Cow::Borrowed(payload));
        }
        let (tag, body) = payload.split_first_chunk::<TAG_LEN>()?;
        if u32::from_le_bytes(*tag) & COMPRESSED == 0 {
            return Some(Cow::Borrowed(body));
        }
        DICTIONARY.decompress(body, len).map(Cow::Owned)
    }

    /// Bytes before the bytecode if `payload` stores it uncompressed, so that a caller can slice it.
    pub(super) fn plain_offset(self, payload: &[u8]) -> Option<usize> {
        match self {
            Self::Raw => Some(0),
            Self::Tagged => {
                let tag = u32::from_le_bytes(*payload.first_chunk()?);
                (tag & COMPRESSED == 0).then_some(TAG_LEN)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_payload_gives_back_its_code() {
        let mut noise = Vec::new();
        for i in 0..800u32 {
            noise.extend(crate::key::keccak256(&i.to_le_bytes()).as_bytes());
        }
        let repetitive = [0x60, 0x80, 0x60, 0x40, 0x52].repeat(5000);
        for code in [&noise[..], &repetitive, &noise[..1], &[0x60; 45]] {
            for encoding in [Encoding::Raw, Encoding::Tagged] {
                let payload = encoding.encode(code);
                assert!(payload.len() <= code.len() + TAG_LEN);
                assert_eq!(encoding.code_len(&payload), Some(code.len() as u32));
                assert_eq!(encoding.decode(&payload).as_deref(), Some(code));
                if let Some(at) = encoding.plain_offset(&payload) {
                    assert_eq!(&payload[at..], code);
                }
            }
        }
        assert!(Encoding::Tagged.encode(&repetitive).len() < 200);
        assert_eq!(Encoding::Tagged.plain_offset(&Encoding::Tagged.encode(&noise)), Some(TAG_LEN));
    }

    #[test]
    fn long_bytecode_comes_back() {
        let piece = &DICTIONARY.bytes[1_000..9_000];
        for len in [24_576, 65_536, 200_000, MAX_BYTECODE_LEN] {
            let code: Vec<u8> = piece.iter().copied().cycle().take(len).collect();
            let payload = Encoding::Tagged.encode(&code);
            assert!(payload.len() < len / 20);
            assert_eq!(Encoding::Tagged.decode(&payload).as_deref(), Some(&code[..]));
        }
    }

    #[test]
    fn version_2_is_refused() {
        assert_eq!(Encoding::from_version(2), None);
    }

    #[test]
    fn damaged_payloads_are_refused() {
        let code = [0x60, 0x80, 0x60, 0x40, 0x52].repeat(300);
        let payload = Encoding::Tagged.encode(&code).into_owned();
        for cut in 0..payload.len() {
            assert_ne!(Encoding::Tagged.decode(&payload[..cut]).as_deref(), Some(&code[..]));
        }
        for len in [0, code.len() as u32 - 1, code.len() as u32 + 1, u32::MAX >> 1] {
            let mut wrong = payload.clone();
            wrong[..4].copy_from_slice(&(len | COMPRESSED).to_le_bytes());
            assert_eq!(Encoding::Tagged.decode(&wrong), None, "{len}");
        }
    }

    #[test]
    fn empty_and_mislabeled_payloads_are_refused() {
        for payload in [&[0u8, 0, 0, 0][..], &[0, 0, 0, 0x80], &[2, 0, 0, 0, 0x60], &[1, 0, 0, 0, 0x60, 0x60], &[]] {
            assert_eq!(Encoding::Tagged.code_len(payload), None, "{payload:?}");
            assert_eq!(Encoding::Tagged.decode(payload), None, "{payload:?}");
        }
        assert_eq!(Encoding::Raw.decode(&[]), None);
        assert_eq!(Encoding::Tagged.decode(&[1, 0, 0, 0, 0x60]).as_deref(), Some(&[0x60][..]));
    }

    /// Changing the dictionary would make existing files unreadable.
    #[test]
    fn the_dictionary_of_version_3_never_changes() {
        assert_eq!(DICTIONARY.bytes.len(), 64 * 1024);
        assert_eq!(crc32c::crc32c(DICTIONARY.bytes), DICTIONARY_CRC);
    }
    const DICTIONARY_CRC: u32 = 0x1f0784cb;
}
