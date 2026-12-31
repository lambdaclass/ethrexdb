//! Compresses bytecode to LZ4 blocks that refer to a dictionary.
//!
//! The format leaves it to the compressor which matches it uses. The one of `lz4_flex` is made for speed,
//! and its blocks are a fifth longer than these: this one looks at several earlier places and then takes
//! the cheapest way through the input. Decompression is the same for both.

use std::sync::OnceLock;

/// How far back a match can be.
const MAX_OFFSET: usize = u16::MAX as usize;
const MIN_MATCH: usize = 4;
/// A block ends with this many bytes outside of matches, and no match starts in the last twelve.
const LAST_LITERALS: usize = 5;
const NO_MATCH_FROM_END: usize = 12;
/// Earlier places with the same four bytes to look at, in the input and in the dictionary.
///
/// More of them take longer in a sync and gain little: Mainnet's bytecode takes 7.98 GB with 8 and
/// 7.85 GB with 64, which take twice as long.
const MAX_TRIES: usize = 8;
/// A match of this length is taken whole.
const LONG_MATCH: usize = 64;
const HASH_BITS: u32 = 14;
const NOWHERE: u32 = u32::MAX;

/// For each four bytes, the places that have them, last first.
struct Places {
    last: Vec<u32>,
    before: Vec<u32>,
}

fn four_bytes(text: &[u8], at: usize) -> Option<[u8; 4]> {
    text.get(at..)?.first_chunk().copied()
}

fn slot(bytes: [u8; 4]) -> usize {
    (u32::from_le_bytes(bytes).wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

impl Places {
    fn new(len: usize) -> Self {
        Self { last: vec![NOWHERE; 1 << HASH_BITS], before: vec![NOWHERE; len] }
    }

    fn add(&mut self, bytes: [u8; 4], at: usize) {
        let last = &mut self.last[slot(bytes)];
        self.before[at] = std::mem::replace(last, at as u32);
    }

    fn of(&self, bytes: [u8; 4]) -> impl Iterator<Item = usize> + use<'_> {
        let first = self.last[slot(bytes)];
        let known = |at: &u32| *at != NOWHERE;
        std::iter::successors(Some(first).filter(known), move |&at| {
            Some(self.before[at as usize]).filter(known)
        })
        .map(|at| at as usize)
        .take(MAX_TRIES)
    }
}

/// How many bytes are the same at the start of both.
fn common(a: &[u8], b: &[u8]) -> usize {
    let (words_a, words_b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let words = words_a.iter().zip(words_b).take_while(|(a, b)| a == b).count() * 8;
    words + a[words..].iter().zip(&b[words..]).take_while(|(a, b)| a == b).count()
}

#[derive(Clone, Copy, Default)]
struct Match {
    len: u32,
    offset: u32,
}

impl Match {
    fn replace_if_longer(&mut self, len: usize, offset: usize) {
        if len >= MIN_MATCH && len > self.len as usize {
            *self = Self { len: len as u32, offset: offset as u32 };
        }
    }
}

/// The longest match found at each place of `input`. Shorter ones are the start of it.
fn find_matches(input: &[u8], dictionary: &[u8], in_dictionary: &Places) -> Vec<Match> {
    let mut found = vec![Match::default(); input.len()];
    let mut in_input = Places::new(input.len());
    let end = input.len() - LAST_LITERALS;
    for at in 0..=input.len() - NO_MATCH_FROM_END {
        let Some(bytes) = four_bytes(input, at) else { break };
        // Inside of a long match the rest of it is good enough.
        let rest = at.checked_sub(1).map_or(Match::default(), |before| found[before]);
        if rest.len as usize > LONG_MATCH {
            found[at] = Match { len: rest.len - 1, offset: rest.offset };
            in_input.add(bytes, at);
            continue;
        }
        let here = &input[at..end];
        // Inside of a match the rest of it is what others have to beat.
        let mut best = match rest.len.checked_sub(1) {
            Some(len) if len as usize >= MIN_MATCH => Match { len, offset: rest.offset },
            _ => Match::default(),
        };
        for place in in_input.of(bytes) {
            if at - place > MAX_OFFSET {
                break;
            }
            // Most places differ there, and are no longer then.
            let next = best.len as usize;
            if next >= here.len() {
                break;
            }
            if input[place + next] != here[next] {
                continue;
            }
            best.replace_if_longer(common(&input[place..], here), at - place);
        }
        for place in in_dictionary.of(bytes) {
            let left = dictionary.len() - place;
            if left + at > MAX_OFFSET {
                break;
            }
            let next = best.len as usize;
            if next >= here.len() {
                break;
            }
            if dictionary.get(place + next).is_some_and(|byte| *byte != here[next]) {
                continue;
            }
            let mut len = common(&dictionary[place..], here);
            if len == left {
                // It goes on at the start of the input.
                len += common(input, &here[len..]);
            }
            best.replace_if_longer(len, left + at);
        }
        found[at] = best;
        in_input.add(bytes, at);
    }
    found
}

/// Bytes that a length takes in addition to its four bits in the token.
fn extra_bytes(len: usize) -> u32 {
    len.checked_sub(15).map_or(0, |more| 1 + (more / 255) as u32)
}

/// The length of the match to use at each place, 0 for none. Goes backwards, so that the rest is known, and
/// takes what makes the block shortest. Only a long match is never shortened, which can cost a byte.
fn cheapest(input: &[u8], found: &[Match]) -> Vec<u32> {
    let mut cost = vec![0u32; input.len() + 1];
    let mut take = vec![0u32; input.len()];
    // How many come first on the way from the place after this one.
    let mut literals = 0;
    for at in (0..input.len()).rev() {
        let longer = extra_bytes(literals + 1) - extra_bytes(literals);
        let mut best = cost[at + 1] + 1 + longer;
        let longest = found[at].len as usize;
        let shortest = if longest > LONG_MATCH { longest } else { MIN_MATCH };
        for len in shortest..=longest {
            // The token and the offset.
            let with = cost[at + len] + 3 + extra_bytes(len - MIN_MATCH);
            if with <= best {
                (best, take[at]) = (with, len as u32);
            }
        }
        cost[at] = best;
        literals = if take[at] == 0 { literals + 1 } else { 0 };
    }
    take
}

fn put_length(block: &mut Vec<u8>, len: usize) {
    if let Some(mut more) = len.checked_sub(15) {
        while more >= 255 {
            block.push(255);
            more -= 255;
        }
        block.push(more as u8);
    }
}

fn put_sequence(block: &mut Vec<u8>, literals: &[u8], used: Option<(usize, u32)>) {
    let match_len = used.map_or(0, |(len, _)| len - MIN_MATCH);
    block.push(((literals.len().min(15) << 4) | match_len.min(15)) as u8);
    put_length(block, literals.len());
    block.extend_from_slice(literals);
    if let Some((_, offset)) = used {
        block.extend_from_slice(&(offset as u16).to_le_bytes());
        put_length(block, match_len);
    }
}

/// A dictionary, at most as long as a match can reach back.
pub(super) struct Dictionary {
    pub(super) bytes: &'static [u8],
    places: OnceLock<Places>,
}

impl Dictionary {
    pub(super) const fn new(bytes: &'static [u8]) -> Self {
        Self { bytes, places: OnceLock::new() }
    }

    /// The `len` bytes that `block` holds. `None` if it holds more or less, or is damaged. A damaged one
    /// may also give other bytes.
    pub(super) fn decompress(&self, block: &[u8], len: usize) -> Option<Vec<u8>> {
        // No byte of a block stands for more, so do not make room for what cannot come.
        if len > block.len().saturating_mul(255) {
            return None;
        }
        let mut out = vec![0; len];
        let written = lz4_flex::block::decompress_into_with_dict(block, &mut out, self.bytes);
        (written.ok()? == len).then_some(out)
    }

    /// A block that gives back `input`: this is tried, so that a mistake here cannot lose any.
    pub(super) fn compress(&self, input: &[u8]) -> Option<Vec<u8>> {
        let block = self.block(input);
        (self.decompress(&block, input.len())? == input).then_some(block)
    }

    fn block(&self, input: &[u8]) -> Vec<u8> {
        let mut block = Vec::with_capacity(input.len() / 2 + 16);
        let mut literals_from = 0;
        if input.len() > NO_MATCH_FROM_END {
            let places = self.places.get_or_init(|| {
                let mut places = Places::new(self.bytes.len());
                for at in 0..self.bytes.len() {
                    if let Some(bytes) = four_bytes(self.bytes, at) {
                        places.add(bytes, at);
                    }
                }
                places
            });
            let found = find_matches(input, self.bytes, places);
            let take = cheapest(input, &found);
            let mut at = 0;
            while at < input.len() {
                let len = take[at] as usize;
                if len == 0 {
                    at += 1;
                    continue;
                }
                put_sequence(&mut block, &input[literals_from..at], Some((len, found[at].offset)));
                at += len;
                literals_from = at;
            }
        }
        put_sequence(&mut block, &input[literals_from..], None);
        block
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const WORDS: &[u8] = b"a dictionary with words that the inputs have too, some words, other words";

    fn dictionary() -> &'static Dictionary {
        static DICTIONARY: Dictionary = Dictionary::new(WORDS);
        &DICTIONARY
    }

    fn check(input: &[u8]) -> usize {
        let dictionary = dictionary();
        let block = dictionary.compress(input).expect("a block that gives back the input");
        assert_eq!(dictionary.decompress(&block, input.len() + 1), None);
        if let Some(less) = input.len().checked_sub(1) {
            assert_eq!(dictionary.decompress(&block, less), None);
        }
        block.len()
    }

    #[test]
    fn the_dictionary_is_used() {
        assert!(check(&WORDS[10..60]) < 15);
        // Goes on from the end of the dictionary into the input.
        assert!(check(&WORDS[40..].repeat(9)) < 15);
    }

    #[test]
    fn lengths_at_the_limits_of_the_format() {
        for len in (0..40).chain(240..300).chain(500..560).chain([65_534, 65_535, 65_536, 70_000]) {
            check(&vec![7; len]);
            let noise: Vec<u8> = (0..len as u32)
                .flat_map(|i| i.wrapping_mul(0x9E37_79B1).rotate_left(i).to_le_bytes())
                .take(len)
                .collect();
            check(&noise);
            check(&[&noise[..], &WORDS[..30], &noise, WORDS].concat());
        }
    }

    /// Places further back than an offset can say.
    #[test]
    fn long_inputs() {
        let mut input: Vec<u8> = (0..40_000u32).flat_map(|i| (i * i).to_be_bytes()).collect();
        input.extend_from_within(..100_000);
        check(&input);
        check(&b"0123456789".repeat(1 << 20));
    }

    #[test]
    fn no_worse_than_the_fast_compressor() {
        let text: Vec<u8> = (0..3_000usize)
            .flat_map(|i| WORDS[i * 7 % 50..][..4 + i % 19].iter().copied())
            .collect();
        let fast = lz4_flex::block::compress_with_dict(&text, WORDS).len();
        assert!(check(&text) <= fast, "{fast}");
    }

    proptest! {
        #[test]
        fn what_goes_in_comes_out(
            words in prop::collection::vec((0usize..60, 0usize..14), 0..400),
            noise in prop::collection::vec(any::<u8>(), 0..300),
        ) {
            let words = words.iter().flat_map(|&(at, n)| WORDS[at..(at + n).min(WORDS.len())].to_vec());
            check(&words.chain(noise).collect::<Vec<_>>());
        }

        /// Any answer will do, but no panic.
        #[test]
        fn anything_can_be_decompressed(
            noise in prop::collection::vec(any::<u8>(), 0..200),
            len in 0usize..2_000,
            damage in prop::collection::vec((0usize..500, any::<u8>()), 0..4),
        ) {
            let _ = dictionary().decompress(&noise, len);
            let input = [&WORDS[5..40], &noise].concat();
            let mut block = dictionary().compress(&input).unwrap();
            for (at, byte) in damage {
                let at = at % block.len();
                block[at] = byte;
            }
            let _ = dictionary().decompress(&block, input.len());
        }
    }
}
