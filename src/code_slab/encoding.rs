//! How a record's payload holds its bytecode.
//!
//! Data files of version 1 store bytecode as it is. In version 2 every payload starts with a tag,
//! `bytecode length | COMPRESSED`, followed by the bytecode or by a zstd frame made with the
//! dictionary below. Framing, checksum and recovery work on payloads and are the same for both.
//!
//! The dictionary is part of the format: files written with it cannot be read without it. It is
//! built in, rather than trained per database, because a snap sync writes three million contracts
//! before it could train one. A better one needs a new data version.

use std::borrow::Cow;
use std::sync::{Mutex, OnceLock};

use zstd::bulk::{Compressor, Decompressor};
use zstd::dict::{DecoderDictionary, EncoderDictionary};

use super::MAX_BYTECODE_LEN;

/// Trained on 7,478 Mainnet contracts, 112 KiB.
const DICTIONARY: &[u8] = include_bytes!("evm-v1.dict");
/// Held-out contracts shrink to 35%. Level 3 gives 37% at three times the speed, level 19 gives
/// 34% at a tenth of it. Decompression takes 2 µs for the median contract at any level.
const LEVEL: i32 = 6;
const TAG_LEN: usize = 4;
const COMPRESSED: u32 = 1 << 31;

/// How a data file stores bytecode. It is the same for all records of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Data version 1.
    Raw,
    /// Data version 2.
    Tagged,
}

impl Encoding {
    /// The encoding of a data file, or `.cidx`, with this version in its header.
    pub const fn from_version(version: u32) -> Option<Self> {
        match version {
            1 => Some(Self::Raw),
            2 => Some(Self::Tagged),
            _ => None,
        }
    }

    /// Version of the data file and of its `.cidx`.
    pub const fn version(self) -> u32 {
        match self {
            Self::Raw => 1,
            Self::Tagged => 2,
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
        let frame = compress(code).filter(|frame| frame.len() < code.len());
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

    /// The bytecode in `payload`, or `None` if it is not one [`Self::encode`] can produce.
    pub fn decode(self, payload: &[u8]) -> Option<Cow<'_, [u8]>> {
        let len = self.code_len(payload)? as usize;
        if self == Self::Raw {
            return Some(Cow::Borrowed(payload));
        }
        let (tag, body) = payload.split_first_chunk::<TAG_LEN>()?;
        if u32::from_le_bytes(*tag) & COMPRESSED == 0 {
            return Some(Cow::Borrowed(body));
        }
        decompress(body, len).map(Cow::Owned)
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

/// Contexts kept between calls. Batches run on short-lived threads, so these are not per thread.
struct Pool<T>(Mutex<Vec<T>>);

/// More than work at once.
const MAX_POOLED: usize = 32;

impl<T> Pool<T> {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// `f` with a context from the pool or a new one, which goes back unless `f` fails with it.
    fn with<R>(
        &self,
        new: impl FnOnce() -> Option<T>,
        f: impl FnOnce(&mut T) -> Option<R>,
    ) -> Option<R> {
        let pooled = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut context = match pooled {
            Some(context) => context,
            None => new()?,
        };
        let out = f(&mut context)?;
        let mut pool = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < MAX_POOLED {
            pool.push(context);
        }
        Some(out)
    }
}

/// `None` leaves the bytecode uncompressed, which is always valid.
fn compress(code: &[u8]) -> Option<Vec<u8>> {
    static PREPARED: OnceLock<EncoderDictionary<'static>> = OnceLock::new();
    static CONTEXTS: Pool<Compressor<'static>> = Pool::new();
    let new = || {
        let dictionary = PREPARED.get_or_init(|| EncoderDictionary::copy(DICTIONARY, LEVEL));
        let mut context = Compressor::with_prepared_dictionary(dictionary).ok()?;
        // The tag holds the length, the record the checksum, the file version the dictionary.
        context.include_contentsize(false).ok()?;
        context.include_checksum(false).ok()?;
        context.include_dictid(false).ok()?;
        Some(context)
    };
    CONTEXTS.with(new, |context| context.compress(code).ok())
}

fn decompress(frame: &[u8], len: usize) -> Option<Vec<u8>> {
    static PREPARED: OnceLock<DecoderDictionary<'static>> = OnceLock::new();
    static CONTEXTS: Pool<Decompressor<'static>> = Pool::new();
    let new = || {
        let dictionary = PREPARED.get_or_init(|| DecoderDictionary::copy(DICTIONARY));
        Decompressor::with_prepared_dictionary(dictionary).ok()
    };
    CONTEXTS.with(new, |context| {
        let code = context.decompress(frame, len).ok()?;
        (code.len() == len).then_some(code)
    })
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
    fn the_dictionary_of_version_2_never_changes() {
        assert_eq!(DICTIONARY.len(), 114_688);
        assert_eq!(crc32c::crc32c(DICTIONARY), DICTIONARY_CRC);
    }
    const DICTIONARY_CRC: u32 = 0x6ba3c38c;
}
