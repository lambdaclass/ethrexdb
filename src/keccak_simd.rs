#![forbid(unsafe_code)]

//! Safe Multi-Lane SIMD Keccak-256 (`AVX-512` 8-lane ZMM / `AVX2` 4-lane YMM runtime dispatch).
//!
//! Uses `pulp`'s safe, `#![forbid(unsafe_code)]` x86-64 capability tokens (`pulp::x86::V4` for
//! AVX-512F 512-bit ZMM `vpternlogq` + `vprolq`, `pulp::x86::V3` for AVX2 256-bit YMM) to execute
//! 8 or 4 independent Keccak-256 hashes simultaneously in vector registers with zero `unsafe` code.
//!
//! All 25 Keccak-f1600 state lanes (`__m512i`) fit simultaneously in the 32 AVX-512 ZMM registers
//! (`zmm0..zmm24`), with 3-input Theta XOR (`vpternlogq 0x96`), 1-instruction Chi (`vpternlogq 0xd2`),
//! and 1-instruction 64-bit rotations (`vprolq`).

use std::sync::OnceLock;

use crate::key::H256;

const RATE_BYTES: usize = 136;
const RATE_WORDS: usize = 17;

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum SimdBackend {
    Avx512(pulp::x86::V4),
    Avx2(pulp::x86::V3),
    Scalar,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn cached_backend() -> SimdBackend {
    static BACKEND: OnceLock<SimdBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        if let Some(v4) = pulp::x86::V4::try_new() {
            SimdBackend::Avx512(v4)
        } else if let Some(v3) = pulp::x86::V3::try_new() {
            SimdBackend::Avx2(v3)
        } else {
            SimdBackend::Scalar
        }
    })
}

/// Active SIMD lane width selected at runtime (`8` = AVX-512 ZMM, `4` = AVX2 YMM, `1` = scalar).
pub fn simd_keccak_lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        match cached_backend() {
            SimdBackend::Avx512(_) => 8,
            SimdBackend::Avx2(_) => 4,
            SimdBackend::Scalar => 1,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1
    }
}

/// Absorb block `block_idx` of message `msg` (padding with Ethereum Keccak `0x01 .. 0x80` on the
/// final block `block_idx == msg.len() / 136`) into transposed `RATE_WORDS × N` slab `block_words`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_block_lane<const N: usize>(
    block_words: &mut [[u64; N]; RATE_WORDS],
    lane: usize,
    msg: &[u8],
    block_idx: usize,
) {
    let off = block_idx * RATE_BYTES;
    if off + RATE_BYTES <= msg.len() {
        let blk = &msg[off..off + RATE_BYTES];
        for (w, row) in block_words.iter_mut().enumerate() {
            row[lane] = u64::from_le_bytes(blk[w * 8..w * 8 + 8].try_into().unwrap());
        }
    } else {
        let mut padded = [0u8; RATE_BYTES];
        let rem = msg.len().saturating_sub(off);
        if rem > 0 {
            padded[..rem].copy_from_slice(&msg[off..]);
        }
        padded[rem] ^= 0x01;
        padded[RATE_BYTES - 1] ^= 0x80;
        for (w, row) in block_words.iter_mut().enumerate() {
            row[lane] = u64::from_le_bytes(padded[w * 8..w * 8 + 8].try_into().unwrap());
        }
    }
}

// ============================================================================
// AVX-512F 8-Lane ZMM Keccak-f1600 (`vpternlogq` + `vprolq`, 0 `unsafe`!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::{__m128i, __m256i, __m512i};
    use pulp::x86::V4;
    use pulp::{NullaryFnOnce, cast};

    use super::{RATE_BYTES, RATE_WORDS, RC, pack_block_lane};
    use crate::key::H256;

    #[inline(always)]
    fn keccak_f1600_x8(v4: V4, a: &mut [__m512i; 25]) {
        let f = v4.avx512f;
        macro_rules! xor3 {
            ($x:expr, $y:expr, $z:expr) => {
                f._mm512_ternarylogic_epi64::<0x96>($x, $y, $z)
            };
        }
        macro_rules! chi {
            ($x:expr, $y:expr, $z:expr) => {
                f._mm512_ternarylogic_epi64::<0xd2>($x, $y, $z)
            };
        }
        macro_rules! rol {
            ($x:expr, $r:literal) => {
                f._mm512_rol_epi64::<$r>($x)
            };
        }
        macro_rules! xor2 {
            ($x:expr, $y:expr) => {
                f._mm512_xor_epi64($x, $y)
            };
        }

        // Unpack into 25 local ZMM register variables so LLVM keeps the entire state in zmm0..zmm24!
        let mut a0 = a[0];
        let mut a1 = a[1];
        let mut a2 = a[2];
        let mut a3 = a[3];
        let mut a4 = a[4];
        let mut a5 = a[5];
        let mut a6 = a[6];
        let mut a7 = a[7];
        let mut a8 = a[8];
        let mut a9 = a[9];
        let mut a10 = a[10];
        let mut a11 = a[11];
        let mut a12 = a[12];
        let mut a13 = a[13];
        let mut a14 = a[14];
        let mut a15 = a[15];
        let mut a16 = a[16];
        let mut a17 = a[17];
        let mut a18 = a[18];
        let mut a19 = a[19];
        let mut a20 = a[20];
        let mut a21 = a[21];
        let mut a22 = a[22];
        let mut a23 = a[23];
        let mut a24 = a[24];

        for &rc in &RC {
            // Theta (2 vpternlogq per column!)
            let c0 = xor3!(xor3!(a0, a5, a10), a15, a20);
            let c1 = xor3!(xor3!(a1, a6, a11), a16, a21);
            let c2 = xor3!(xor3!(a2, a7, a12), a17, a22);
            let c3 = xor3!(xor3!(a3, a8, a13), a18, a23);
            let c4 = xor3!(xor3!(a4, a9, a14), a19, a24);

            let d0 = xor2!(c4, rol!(c1, 1));
            let d1 = xor2!(c0, rol!(c2, 1));
            let d2 = xor2!(c1, rol!(c3, 1));
            let d3 = xor2!(c2, rol!(c4, 1));
            let d4 = xor2!(c3, rol!(c0, 1));

            // Theta XOR + Rho + Pi (fused directly into b0..b24!)
            let b0 = xor2!(a0, d0);
            let b10 = rol!(xor2!(a1, d1), 1);
            let b20 = rol!(xor2!(a2, d2), 62);
            let b5 = rol!(xor2!(a3, d3), 28);
            let b15 = rol!(xor2!(a4, d4), 27);

            let b16 = rol!(xor2!(a5, d0), 36);
            let b1 = rol!(xor2!(a6, d1), 44);
            let b11 = rol!(xor2!(a7, d2), 6);
            let b21 = rol!(xor2!(a8, d3), 55);
            let b6 = rol!(xor2!(a9, d4), 20);

            let b7 = rol!(xor2!(a10, d0), 3);
            let b17 = rol!(xor2!(a11, d1), 10);
            let b2 = rol!(xor2!(a12, d2), 43);
            let b12 = rol!(xor2!(a13, d3), 25);
            let b22 = rol!(xor2!(a14, d4), 39);

            let b23 = rol!(xor2!(a15, d0), 41);
            let b8 = rol!(xor2!(a16, d1), 45);
            let b18 = rol!(xor2!(a17, d2), 15);
            let b3 = rol!(xor2!(a18, d3), 21);
            let b13 = rol!(xor2!(a19, d4), 8);

            let b14 = rol!(xor2!(a20, d0), 18);
            let b24 = rol!(xor2!(a21, d1), 2);
            let b9 = rol!(xor2!(a22, d2), 61);
            let b19 = rol!(xor2!(a23, d3), 56);
            let b4 = rol!(xor2!(a24, d4), 14);

            // Chi (1 single vpternlogq::<0xd2> per lane!) + Iota
            a0 = xor2!(chi!(b0, b1, b2), f._mm512_set1_epi64(rc as i64));
            a1 = chi!(b1, b2, b3);
            a2 = chi!(b2, b3, b4);
            a3 = chi!(b3, b4, b0);
            a4 = chi!(b4, b0, b1);

            a5 = chi!(b5, b6, b7);
            a6 = chi!(b6, b7, b8);
            a7 = chi!(b7, b8, b9);
            a8 = chi!(b8, b9, b5);
            a9 = chi!(b9, b5, b6);

            a10 = chi!(b10, b11, b12);
            a11 = chi!(b11, b12, b13);
            a12 = chi!(b12, b13, b14);
            a13 = chi!(b13, b14, b10);
            a14 = chi!(b14, b10, b11);

            a15 = chi!(b15, b16, b17);
            a16 = chi!(b16, b17, b18);
            a17 = chi!(b17, b18, b19);
            a18 = chi!(b18, b19, b15);
            a19 = chi!(b19, b15, b16);

            a20 = chi!(b20, b21, b22);
            a21 = chi!(b21, b22, b23);
            a22 = chi!(b22, b23, b24);
            a23 = chi!(b23, b24, b20);
            a24 = chi!(b24, b20, b21);
        }

        a[0] = a0;
        a[1] = a1;
        a[2] = a2;
        a[3] = a3;
        a[4] = a4;
        a[5] = a5;
        a[6] = a6;
        a[7] = a7;
        a[8] = a8;
        a[9] = a9;
        a[10] = a10;
        a[11] = a11;
        a[12] = a12;
        a[13] = a13;
        a[14] = a14;
        a[15] = a15;
        a[16] = a16;
        a[17] = a17;
        a[18] = a18;
        a[19] = a19;
        a[20] = a20;
        a[21] = a21;
        a[22] = a22;
        a[23] = a23;
        a[24] = a24;
    }

    #[inline(always)]
    fn extract_x8(state: &[__m512i; 25], lane: usize) -> H256 {
        let w0: [u64; 8] = cast(state[0]);
        let w1: [u64; 8] = cast(state[1]);
        let w2: [u64; 8] = cast(state[2]);
        let w3: [u64; 8] = cast(state[3]);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0[lane].to_le_bytes());
        out[8..16].copy_from_slice(&w1[lane].to_le_bytes());
        out[16..24].copy_from_slice(&w2[lane].to_le_bytes());
        out[24..32].copy_from_slice(&w3[lane].to_le_bytes());
        H256(out)
    }

    #[inline(always)]
    fn hash_chunk_x8(v4: V4, inputs: &[&[u8]], out: &mut [H256]) {
        let active = inputs.len();
        let zero = v4.avx512f._mm512_setzero_si512();
        let mut state = [zero; 25];

        let mut block_counts = [0usize; 8];
        let mut max_blocks = 0usize;
        for l in 0..active {
            let bc = (inputs[l].len() / RATE_BYTES) + 1;
            block_counts[l] = bc;
            if bc > max_blocks {
                max_blocks = bc;
            }
        }

        if max_blocks == 1 {
            let mut blk = [[0u64; 8]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                pack_block_lane(&mut blk, l, msg, 0);
            }
            for w in 0..RATE_WORDS {
                state[w] = cast(blk[w]);
            }
            keccak_f1600_x8(v4, &mut state);
            let w0: [u64; 8] = cast(state[0]);
            let w1: [u64; 8] = cast(state[1]);
            let w2: [u64; 8] = cast(state[2]);
            let w3: [u64; 8] = cast(state[3]);
            for (l, dst) in out.iter_mut().enumerate() {
                let mut h = [0u8; 32];
                h[0..8].copy_from_slice(&w0[l].to_le_bytes());
                h[8..16].copy_from_slice(&w1[l].to_le_bytes());
                h[16..24].copy_from_slice(&w2[l].to_le_bytes());
                h[24..32].copy_from_slice(&w3[l].to_le_bytes());
                *dst = H256(h);
            }
            return;
        }

        for b in 0..max_blocks {
            let mut blk = [[0u64; 8]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                if b < block_counts[l] {
                    pack_block_lane(&mut blk, l, msg, b);
                }
            }
            for w in 0..RATE_WORDS {
                let v: __m512i = cast(blk[w]);
                state[w] = v4.avx512f._mm512_xor_epi64(state[w], v);
            }
            keccak_f1600_x8(v4, &mut state);
            for (l, dst) in out.iter_mut().enumerate() {
                if b + 1 == block_counts[l] {
                    *dst = extract_x8(&state, l);
                }
            }
        }
    }

    /// AVX-512VL 4-lane YMM Keccak-f1600 (`vpternlogq` + `vprolq`, 32 YMM registers).
    #[inline(always)]
    fn keccak_f1600_x4_v4(v4: V4, a: &mut [__m256i; 25]) {
        let vl = v4.avx512vl;
        macro_rules! xor3 {
            ($x:expr, $y:expr, $z:expr) => {
                vl._mm256_ternarylogic_epi64::<0x96>($x, $y, $z)
            };
        }
        macro_rules! chi {
            ($x:expr, $y:expr, $z:expr) => {
                vl._mm256_ternarylogic_epi64::<0xd2>($x, $y, $z)
            };
        }
        macro_rules! rol {
            ($x:expr, $r:literal) => {
                vl._mm256_rol_epi64::<$r>($x)
            };
        }
        macro_rules! xor2 {
            ($x:expr, $y:expr) => {
                vl._mm256_xor_epi64($x, $y)
            };
        }

        let mut a0 = a[0];
        let mut a1 = a[1];
        let mut a2 = a[2];
        let mut a3 = a[3];
        let mut a4 = a[4];
        let mut a5 = a[5];
        let mut a6 = a[6];
        let mut a7 = a[7];
        let mut a8 = a[8];
        let mut a9 = a[9];
        let mut a10 = a[10];
        let mut a11 = a[11];
        let mut a12 = a[12];
        let mut a13 = a[13];
        let mut a14 = a[14];
        let mut a15 = a[15];
        let mut a16 = a[16];
        let mut a17 = a[17];
        let mut a18 = a[18];
        let mut a19 = a[19];
        let mut a20 = a[20];
        let mut a21 = a[21];
        let mut a22 = a[22];
        let mut a23 = a[23];
        let mut a24 = a[24];

        for &rc in &RC {
            let c0 = xor3!(xor3!(a0, a5, a10), a15, a20);
            let c1 = xor3!(xor3!(a1, a6, a11), a16, a21);
            let c2 = xor3!(xor3!(a2, a7, a12), a17, a22);
            let c3 = xor3!(xor3!(a3, a8, a13), a18, a23);
            let c4 = xor3!(xor3!(a4, a9, a14), a19, a24);

            let d0 = xor2!(c4, rol!(c1, 1));
            let d1 = xor2!(c0, rol!(c2, 1));
            let d2 = xor2!(c1, rol!(c3, 1));
            let d3 = xor2!(c2, rol!(c4, 1));
            let d4 = xor2!(c3, rol!(c0, 1));

            let b0 = xor2!(a0, d0);
            let b10 = rol!(xor2!(a1, d1), 1);
            let b20 = rol!(xor2!(a2, d2), 62);
            let b5 = rol!(xor2!(a3, d3), 28);
            let b15 = rol!(xor2!(a4, d4), 27);

            let b16 = rol!(xor2!(a5, d0), 36);
            let b1 = rol!(xor2!(a6, d1), 44);
            let b11 = rol!(xor2!(a7, d2), 6);
            let b21 = rol!(xor2!(a8, d3), 55);
            let b6 = rol!(xor2!(a9, d4), 20);

            let b7 = rol!(xor2!(a10, d0), 3);
            let b17 = rol!(xor2!(a11, d1), 10);
            let b2 = rol!(xor2!(a12, d2), 43);
            let b12 = rol!(xor2!(a13, d3), 25);
            let b22 = rol!(xor2!(a14, d4), 39);

            let b23 = rol!(xor2!(a15, d0), 41);
            let b8 = rol!(xor2!(a16, d1), 45);
            let b18 = rol!(xor2!(a17, d2), 15);
            let b3 = rol!(xor2!(a18, d3), 21);
            let b13 = rol!(xor2!(a19, d4), 8);

            let b14 = rol!(xor2!(a20, d0), 18);
            let b24 = rol!(xor2!(a21, d1), 2);
            let b9 = rol!(xor2!(a22, d2), 61);
            let b19 = rol!(xor2!(a23, d3), 56);
            let b4 = rol!(xor2!(a24, d4), 14);

            a0 = xor2!(chi!(b0, b1, b2), v4.avx._mm256_set1_epi64x(rc as i64));
            a1 = chi!(b1, b2, b3);
            a2 = chi!(b2, b3, b4);
            a3 = chi!(b3, b4, b0);
            a4 = chi!(b4, b0, b1);

            a5 = chi!(b5, b6, b7);
            a6 = chi!(b6, b7, b8);
            a7 = chi!(b7, b8, b9);
            a8 = chi!(b8, b9, b5);
            a9 = chi!(b9, b5, b6);

            a10 = chi!(b10, b11, b12);
            a11 = chi!(b11, b12, b13);
            a12 = chi!(b12, b13, b14);
            a13 = chi!(b13, b14, b10);
            a14 = chi!(b14, b10, b11);

            a15 = chi!(b15, b16, b17);
            a16 = chi!(b16, b17, b18);
            a17 = chi!(b17, b18, b19);
            a18 = chi!(b18, b19, b15);
            a19 = chi!(b19, b15, b16);

            a20 = chi!(b20, b21, b22);
            a21 = chi!(b21, b22, b23);
            a22 = chi!(b22, b23, b24);
            a23 = chi!(b23, b24, b20);
            a24 = chi!(b24, b20, b21);
        }

        a[0] = a0;
        a[1] = a1;
        a[2] = a2;
        a[3] = a3;
        a[4] = a4;
        a[5] = a5;
        a[6] = a6;
        a[7] = a7;
        a[8] = a8;
        a[9] = a9;
        a[10] = a10;
        a[11] = a11;
        a[12] = a12;
        a[13] = a13;
        a[14] = a14;
        a[15] = a15;
        a[16] = a16;
        a[17] = a17;
        a[18] = a18;
        a[19] = a19;
        a[20] = a20;
        a[21] = a21;
        a[22] = a22;
        a[23] = a23;
        a[24] = a24;
    }

    #[inline(always)]
    fn extract_x4_v4(state: &[__m256i; 25], lane: usize) -> H256 {
        let w0: [u64; 4] = cast(state[0]);
        let w1: [u64; 4] = cast(state[1]);
        let w2: [u64; 4] = cast(state[2]);
        let w3: [u64; 4] = cast(state[3]);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0[lane].to_le_bytes());
        out[8..16].copy_from_slice(&w1[lane].to_le_bytes());
        out[16..24].copy_from_slice(&w2[lane].to_le_bytes());
        out[24..32].copy_from_slice(&w3[lane].to_le_bytes());
        H256(out)
    }

    #[inline(always)]
    pub(super) fn hash_chunk_x4_v4(v4: V4, inputs: &[&[u8]], out: &mut [H256]) {
        let active = inputs.len();
        let zero = v4.avx._mm256_setzero_si256();
        let mut state = [zero; 25];

        let mut block_counts = [0usize; 4];
        let mut max_blocks = 0usize;
        for l in 0..active {
            let bc = (inputs[l].len() / RATE_BYTES) + 1;
            block_counts[l] = bc;
            if bc > max_blocks {
                max_blocks = bc;
            }
        }

        if max_blocks == 1 {
            let mut blk = [[0u64; 4]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                pack_block_lane(&mut blk, l, msg, 0);
            }
            for w in 0..RATE_WORDS {
                state[w] = cast(blk[w]);
            }
            keccak_f1600_x4_v4(v4, &mut state);
            let w0: [u64; 4] = cast(state[0]);
            let w1: [u64; 4] = cast(state[1]);
            let w2: [u64; 4] = cast(state[2]);
            let w3: [u64; 4] = cast(state[3]);
            for (l, dst) in out.iter_mut().enumerate() {
                let mut h = [0u8; 32];
                h[0..8].copy_from_slice(&w0[l].to_le_bytes());
                h[8..16].copy_from_slice(&w1[l].to_le_bytes());
                h[16..24].copy_from_slice(&w2[l].to_le_bytes());
                h[24..32].copy_from_slice(&w3[l].to_le_bytes());
                *dst = H256(h);
            }
            return;
        }

        for b in 0..max_blocks {
            let mut blk = [[0u64; 4]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                if b < block_counts[l] {
                    pack_block_lane(&mut blk, l, msg, b);
                }
            }
            for w in 0..RATE_WORDS {
                let v: __m256i = cast(blk[w]);
                state[w] = v4.avx512vl._mm256_xor_epi64(state[w], v);
            }
            keccak_f1600_x4_v4(v4, &mut state);
            for (l, dst) in out.iter_mut().enumerate() {
                if b + 1 == block_counts[l] {
                    *dst = extract_x4_v4(&state, l);
                }
            }
        }
    }

    /// AVX-512VL 2-lane XMM Keccak-f1600 (`vpternlogq` + `vprolq`, 32 XMM registers and half the
    /// transpose slab of YMM).
    #[inline(always)]
    fn keccak_f1600_x2_v4(v4: V4, a: &mut [__m128i; 25]) {
        let vl = v4.avx512vl;
        macro_rules! xor3 {
            ($x:expr, $y:expr, $z:expr) => {
                vl._mm_ternarylogic_epi64::<0x96>($x, $y, $z)
            };
        }
        macro_rules! chi {
            ($x:expr, $y:expr, $z:expr) => {
                vl._mm_ternarylogic_epi64::<0xd2>($x, $y, $z)
            };
        }
        macro_rules! rol {
            ($x:expr, $r:literal) => {
                vl._mm_rol_epi64::<$r>($x)
            };
        }
        macro_rules! xor2 {
            ($x:expr, $y:expr) => {
                vl._mm_xor_epi64($x, $y)
            };
        }

        let mut a0 = a[0];
        let mut a1 = a[1];
        let mut a2 = a[2];
        let mut a3 = a[3];
        let mut a4 = a[4];
        let mut a5 = a[5];
        let mut a6 = a[6];
        let mut a7 = a[7];
        let mut a8 = a[8];
        let mut a9 = a[9];
        let mut a10 = a[10];
        let mut a11 = a[11];
        let mut a12 = a[12];
        let mut a13 = a[13];
        let mut a14 = a[14];
        let mut a15 = a[15];
        let mut a16 = a[16];
        let mut a17 = a[17];
        let mut a18 = a[18];
        let mut a19 = a[19];
        let mut a20 = a[20];
        let mut a21 = a[21];
        let mut a22 = a[22];
        let mut a23 = a[23];
        let mut a24 = a[24];

        for &rc in &RC {
            let c0 = xor3!(xor3!(a0, a5, a10), a15, a20);
            let c1 = xor3!(xor3!(a1, a6, a11), a16, a21);
            let c2 = xor3!(xor3!(a2, a7, a12), a17, a22);
            let c3 = xor3!(xor3!(a3, a8, a13), a18, a23);
            let c4 = xor3!(xor3!(a4, a9, a14), a19, a24);

            let d0 = xor2!(c4, rol!(c1, 1));
            let d1 = xor2!(c0, rol!(c2, 1));
            let d2 = xor2!(c1, rol!(c3, 1));
            let d3 = xor2!(c2, rol!(c4, 1));
            let d4 = xor2!(c3, rol!(c0, 1));

            let b0 = xor2!(a0, d0);
            let b10 = rol!(xor2!(a1, d1), 1);
            let b20 = rol!(xor2!(a2, d2), 62);
            let b5 = rol!(xor2!(a3, d3), 28);
            let b15 = rol!(xor2!(a4, d4), 27);

            let b16 = rol!(xor2!(a5, d0), 36);
            let b1 = rol!(xor2!(a6, d1), 44);
            let b11 = rol!(xor2!(a7, d2), 6);
            let b21 = rol!(xor2!(a8, d3), 55);
            let b6 = rol!(xor2!(a9, d4), 20);

            let b7 = rol!(xor2!(a10, d0), 3);
            let b17 = rol!(xor2!(a11, d1), 10);
            let b2 = rol!(xor2!(a12, d2), 43);
            let b12 = rol!(xor2!(a13, d3), 25);
            let b22 = rol!(xor2!(a14, d4), 39);

            let b23 = rol!(xor2!(a15, d0), 41);
            let b8 = rol!(xor2!(a16, d1), 45);
            let b18 = rol!(xor2!(a17, d2), 15);
            let b3 = rol!(xor2!(a18, d3), 21);
            let b13 = rol!(xor2!(a19, d4), 8);

            let b14 = rol!(xor2!(a20, d0), 18);
            let b24 = rol!(xor2!(a21, d1), 2);
            let b9 = rol!(xor2!(a22, d2), 61);
            let b19 = rol!(xor2!(a23, d3), 56);
            let b4 = rol!(xor2!(a24, d4), 14);

            a0 = xor2!(chi!(b0, b1, b2), v4.sse2._mm_set1_epi64x(rc as i64));
            a1 = chi!(b1, b2, b3);
            a2 = chi!(b2, b3, b4);
            a3 = chi!(b3, b4, b0);
            a4 = chi!(b4, b0, b1);

            a5 = chi!(b5, b6, b7);
            a6 = chi!(b6, b7, b8);
            a7 = chi!(b7, b8, b9);
            a8 = chi!(b8, b9, b5);
            a9 = chi!(b9, b5, b6);

            a10 = chi!(b10, b11, b12);
            a11 = chi!(b11, b12, b13);
            a12 = chi!(b12, b13, b14);
            a13 = chi!(b13, b14, b10);
            a14 = chi!(b14, b10, b11);

            a15 = chi!(b15, b16, b17);
            a16 = chi!(b16, b17, b18);
            a17 = chi!(b17, b18, b19);
            a18 = chi!(b18, b19, b15);
            a19 = chi!(b19, b15, b16);

            a20 = chi!(b20, b21, b22);
            a21 = chi!(b21, b22, b23);
            a22 = chi!(b22, b23, b24);
            a23 = chi!(b23, b24, b20);
            a24 = chi!(b24, b20, b21);
        }

        a[0] = a0;
        a[1] = a1;
        a[2] = a2;
        a[3] = a3;
        a[4] = a4;
        a[5] = a5;
        a[6] = a6;
        a[7] = a7;
        a[8] = a8;
        a[9] = a9;
        a[10] = a10;
        a[11] = a11;
        a[12] = a12;
        a[13] = a13;
        a[14] = a14;
        a[15] = a15;
        a[16] = a16;
        a[17] = a17;
        a[18] = a18;
        a[19] = a19;
        a[20] = a20;
        a[21] = a21;
        a[22] = a22;
        a[23] = a23;
        a[24] = a24;
    }

    #[inline(always)]
    fn extract_x2_v4(state: &[__m128i; 25], lane: usize) -> H256 {
        let w0: [u64; 2] = cast(state[0]);
        let w1: [u64; 2] = cast(state[1]);
        let w2: [u64; 2] = cast(state[2]);
        let w3: [u64; 2] = cast(state[3]);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0[lane].to_le_bytes());
        out[8..16].copy_from_slice(&w1[lane].to_le_bytes());
        out[16..24].copy_from_slice(&w2[lane].to_le_bytes());
        out[24..32].copy_from_slice(&w3[lane].to_le_bytes());
        H256(out)
    }

    #[inline(always)]
    pub(super) fn hash_chunk_x2_v4(v4: V4, inputs: &[&[u8]], out: &mut [H256]) {
        let active = inputs.len();
        let zero = v4.sse2._mm_setzero_si128();
        let mut state = [zero; 25];

        let mut block_counts = [0usize; 2];
        let mut max_blocks = 0usize;
        for l in 0..active {
            let bc = (inputs[l].len() / RATE_BYTES) + 1;
            block_counts[l] = bc;
            if bc > max_blocks {
                max_blocks = bc;
            }
        }

        if max_blocks == 1 {
            let mut blk = [[0u64; 2]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                pack_block_lane(&mut blk, l, msg, 0);
            }
            for w in 0..RATE_WORDS {
                state[w] = cast(blk[w]);
            }
            keccak_f1600_x2_v4(v4, &mut state);
            let w0: [u64; 2] = cast(state[0]);
            let w1: [u64; 2] = cast(state[1]);
            let w2: [u64; 2] = cast(state[2]);
            let w3: [u64; 2] = cast(state[3]);
            for (l, dst) in out.iter_mut().enumerate() {
                let mut h = [0u8; 32];
                h[0..8].copy_from_slice(&w0[l].to_le_bytes());
                h[8..16].copy_from_slice(&w1[l].to_le_bytes());
                h[16..24].copy_from_slice(&w2[l].to_le_bytes());
                h[24..32].copy_from_slice(&w3[l].to_le_bytes());
                *dst = H256(h);
            }
            return;
        }

        for b in 0..max_blocks {
            let mut blk = [[0u64; 2]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                if b < block_counts[l] {
                    pack_block_lane(&mut blk, l, msg, b);
                }
            }
            for w in 0..RATE_WORDS {
                let v: __m128i = cast(blk[w]);
                state[w] = v4.avx512vl._mm_xor_epi64(state[w], v);
            }
            keccak_f1600_x2_v4(v4, &mut state);
            for (l, dst) in out.iter_mut().enumerate() {
                if b + 1 == block_counts[l] {
                    *dst = extract_x2_v4(&state, l);
                }
            }
        }
    }

    /// Single-lane AVX-512VL XMM Keccak-256 (`vpternlogq` + `vprolq`, 32 XMM registers — faster
    /// than 16-GPR scalar `tiny_keccak` on Zen 4/5).
    pub fn hash_single_v4(v4: V4, msg: &[u8]) -> H256 {
        struct Run<'a> {
            v4: V4,
            msg: &'a [u8],
        }
        impl NullaryFnOnce for Run<'_> {
            type Output = H256;
            #[inline(always)]
            fn call(self) -> H256 {
                let zero = self.v4.sse2._mm_setzero_si128();
                let mut state = [zero; 25];
                let msg = self.msg;

                if msg.len() < RATE_BYTES {
                    let mut padded = [0u8; RATE_BYTES];
                    padded[..msg.len()].copy_from_slice(msg);
                    padded[msg.len()] ^= 0x01;
                    padded[RATE_BYTES - 1] ^= 0x80;
                    for w in 0..RATE_WORDS {
                        let word = u64::from_le_bytes(padded[w * 8..w * 8 + 8].try_into().unwrap());
                        state[w] = cast([word, 0u64]);
                    }
                    keccak_f1600_x2_v4(self.v4, &mut state);
                } else {
                    let mut off = 0usize;
                    while off + RATE_BYTES <= msg.len() {
                        let blk = &msg[off..off + RATE_BYTES];
                        for w in 0..RATE_WORDS {
                            let word = u64::from_le_bytes(blk[w * 8..w * 8 + 8].try_into().unwrap());
                            let v: __m128i = cast([word, 0u64]);
                            state[w] = self.v4.avx512vl._mm_xor_epi64(state[w], v);
                        }
                        keccak_f1600_x2_v4(self.v4, &mut state);
                        off += RATE_BYTES;
                    }
                    let mut padded = [0u8; RATE_BYTES];
                    let rem = msg.len() - off;
                    if rem > 0 {
                        padded[..rem].copy_from_slice(&msg[off..]);
                    }
                    padded[rem] ^= 0x01;
                    padded[RATE_BYTES - 1] ^= 0x80;
                    for w in 0..RATE_WORDS {
                        let word = u64::from_le_bytes(padded[w * 8..w * 8 + 8].try_into().unwrap());
                        let v: __m128i = cast([word, 0u64]);
                        state[w] = self.v4.avx512vl._mm_xor_epi64(state[w], v);
                    }
                    keccak_f1600_x2_v4(self.v4, &mut state);
                }

                extract_x2_v4(&state, 0)
            }
        }
        v4.vectorize(Run { v4, msg })
    }

    pub fn hash_batch_v4(v4: V4, inputs: &[&[u8]], out: &mut [H256]) {
        struct Run<'a> {
            v4: V4,
            inputs: &'a [&'a [u8]],
            out: &'a mut [H256],
        }
        impl NullaryFnOnce for Run<'_> {
            type Output = ();
            #[inline(always)]
            fn call(self) {
                let total = self.inputs.len();
                let mut pos = 0usize;
                while pos + 8 <= total {
                    hash_chunk_x8(self.v4, &self.inputs[pos..pos + 8], &mut self.out[pos..pos + 8]);
                    pos += 8;
                }
                let rem = total - pos;
                if rem >= 5 {
                    hash_chunk_x8(self.v4, &self.inputs[pos..total], &mut self.out[pos..total]);
                } else if rem >= 3 {
                    // Milestone 55: AVX-512VL 4-lane YMM (`vpternlogq` + `vprolq`, 32 YMM regs,
                    // 0 spills!) instead of legacy 16-reg AVX2!
                    hash_chunk_x4_v4(self.v4, &self.inputs[pos..total], &mut self.out[pos..total]);
                } else if rem == 2 {
                    // Milestone 55: AVX-512VL 2-lane XMM (`vpternlogq` + `vprolq`, 32 XMM regs,
                    // 0 spills!) beats 2 serial scalar `tiny_keccak` calls by ~2x!
                    hash_chunk_x2_v4(self.v4, &self.inputs[pos..total], &mut self.out[pos..total]);
                } else if rem == 1 {
                    self.out[pos] = hash_single_v4(self.v4, self.inputs[pos]);
                }
            }
        }
        v4.vectorize(Run { v4, inputs, out });
    }
}

// ============================================================================
// AVX2 4-Lane YMM Keccak-f1600 (0 `unsafe`!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::__m256i;
    use pulp::x86::V3;
    use pulp::{NullaryFnOnce, cast};

    use super::{RATE_BYTES, RATE_WORDS, RC, pack_block_lane};
    use crate::key::H256;

    #[inline(always)]
    fn keccak_f1600_x4(v3: V3, a: &mut [__m256i; 25]) {
        let f = v3.avx2;
        macro_rules! xor2 {
            ($x:expr, $y:expr) => {
                f._mm256_xor_si256($x, $y)
            };
        }
        macro_rules! rol {
            ($x:expr, $r:literal) => {{
                let v = $x;
                f._mm256_or_si256(
                    f._mm256_slli_epi64::<$r>(v),
                    f._mm256_srli_epi64::<{ 64 - $r }>(v),
                )
            }};
        }
        macro_rules! chi {
            ($x:expr, $y:expr, $z:expr) => {
                f._mm256_xor_si256($x, f._mm256_andnot_si256($y, $z))
            };
        }

        let mut a0 = a[0];
        let mut a1 = a[1];
        let mut a2 = a[2];
        let mut a3 = a[3];
        let mut a4 = a[4];
        let mut a5 = a[5];
        let mut a6 = a[6];
        let mut a7 = a[7];
        let mut a8 = a[8];
        let mut a9 = a[9];
        let mut a10 = a[10];
        let mut a11 = a[11];
        let mut a12 = a[12];
        let mut a13 = a[13];
        let mut a14 = a[14];
        let mut a15 = a[15];
        let mut a16 = a[16];
        let mut a17 = a[17];
        let mut a18 = a[18];
        let mut a19 = a[19];
        let mut a20 = a[20];
        let mut a21 = a[21];
        let mut a22 = a[22];
        let mut a23 = a[23];
        let mut a24 = a[24];

        for &rc in &RC {
            let c0 = xor2!(xor2!(xor2!(xor2!(a0, a5), a10), a15), a20);
            let c1 = xor2!(xor2!(xor2!(xor2!(a1, a6), a11), a16), a21);
            let c2 = xor2!(xor2!(xor2!(xor2!(a2, a7), a12), a17), a22);
            let c3 = xor2!(xor2!(xor2!(xor2!(a3, a8), a13), a18), a23);
            let c4 = xor2!(xor2!(xor2!(xor2!(a4, a9), a14), a19), a24);

            let d0 = xor2!(c4, rol!(c1, 1));
            let d1 = xor2!(c0, rol!(c2, 1));
            let d2 = xor2!(c1, rol!(c3, 1));
            let d3 = xor2!(c2, rol!(c4, 1));
            let d4 = xor2!(c3, rol!(c0, 1));

            let b0 = xor2!(a0, d0);
            let b10 = rol!(xor2!(a1, d1), 1);
            let b20 = rol!(xor2!(a2, d2), 62);
            let b5 = rol!(xor2!(a3, d3), 28);
            let b15 = rol!(xor2!(a4, d4), 27);

            let b16 = rol!(xor2!(a5, d0), 36);
            let b1 = rol!(xor2!(a6, d1), 44);
            let b11 = rol!(xor2!(a7, d2), 6);
            let b21 = rol!(xor2!(a8, d3), 55);
            let b6 = rol!(xor2!(a9, d4), 20);

            let b7 = rol!(xor2!(a10, d0), 3);
            let b17 = rol!(xor2!(a11, d1), 10);
            let b2 = rol!(xor2!(a12, d2), 43);
            let b12 = rol!(xor2!(a13, d3), 25);
            let b22 = rol!(xor2!(a14, d4), 39);

            let b23 = rol!(xor2!(a15, d0), 41);
            let b8 = rol!(xor2!(a16, d1), 45);
            let b18 = rol!(xor2!(a17, d2), 15);
            let b3 = rol!(xor2!(a18, d3), 21);
            let b13 = rol!(xor2!(a19, d4), 8);

            let b14 = rol!(xor2!(a20, d0), 18);
            let b24 = rol!(xor2!(a21, d1), 2);
            let b9 = rol!(xor2!(a22, d2), 61);
            let b19 = rol!(xor2!(a23, d3), 56);
            let b4 = rol!(xor2!(a24, d4), 14);

            a0 = xor2!(chi!(b0, b1, b2), v3.avx._mm256_set1_epi64x(rc as i64));
            a1 = chi!(b1, b2, b3);
            a2 = chi!(b2, b3, b4);
            a3 = chi!(b3, b4, b0);
            a4 = chi!(b4, b0, b1);

            a5 = chi!(b5, b6, b7);
            a6 = chi!(b6, b7, b8);
            a7 = chi!(b7, b8, b9);
            a8 = chi!(b8, b9, b5);
            a9 = chi!(b9, b5, b6);

            a10 = chi!(b10, b11, b12);
            a11 = chi!(b11, b12, b13);
            a12 = chi!(b12, b13, b14);
            a13 = chi!(b13, b14, b10);
            a14 = chi!(b14, b10, b11);

            a15 = chi!(b15, b16, b17);
            a16 = chi!(b16, b17, b18);
            a17 = chi!(b17, b18, b19);
            a18 = chi!(b18, b19, b15);
            a19 = chi!(b19, b15, b16);

            a20 = chi!(b20, b21, b22);
            a21 = chi!(b21, b22, b23);
            a22 = chi!(b22, b23, b24);
            a23 = chi!(b23, b24, b20);
            a24 = chi!(b24, b20, b21);
        }

        a[0] = a0;
        a[1] = a1;
        a[2] = a2;
        a[3] = a3;
        a[4] = a4;
        a[5] = a5;
        a[6] = a6;
        a[7] = a7;
        a[8] = a8;
        a[9] = a9;
        a[10] = a10;
        a[11] = a11;
        a[12] = a12;
        a[13] = a13;
        a[14] = a14;
        a[15] = a15;
        a[16] = a16;
        a[17] = a17;
        a[18] = a18;
        a[19] = a19;
        a[20] = a20;
        a[21] = a21;
        a[22] = a22;
        a[23] = a23;
        a[24] = a24;
    }

    #[inline(always)]
    fn extract_x4(state: &[__m256i; 25], lane: usize) -> H256 {
        let w0: [u64; 4] = cast(state[0]);
        let w1: [u64; 4] = cast(state[1]);
        let w2: [u64; 4] = cast(state[2]);
        let w3: [u64; 4] = cast(state[3]);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0[lane].to_le_bytes());
        out[8..16].copy_from_slice(&w1[lane].to_le_bytes());
        out[16..24].copy_from_slice(&w2[lane].to_le_bytes());
        out[24..32].copy_from_slice(&w3[lane].to_le_bytes());
        H256(out)
    }

    #[inline(always)]
    fn hash_chunk_x4_inline(v3: V3, inputs: &[&[u8]], out: &mut [H256]) {
        let active = inputs.len();
        let zero = v3.avx._mm256_setzero_si256();
        let mut state = [zero; 25];

        let mut block_counts = [0usize; 4];
        let mut max_blocks = 0usize;
        for l in 0..active {
            let bc = (inputs[l].len() / RATE_BYTES) + 1;
            block_counts[l] = bc;
            if bc > max_blocks {
                max_blocks = bc;
            }
        }

        if max_blocks == 1 {
            let mut blk = [[0u64; 4]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                pack_block_lane(&mut blk, l, msg, 0);
            }
            for w in 0..RATE_WORDS {
                state[w] = cast(blk[w]);
            }
            keccak_f1600_x4(v3, &mut state);
            let w0: [u64; 4] = cast(state[0]);
            let w1: [u64; 4] = cast(state[1]);
            let w2: [u64; 4] = cast(state[2]);
            let w3: [u64; 4] = cast(state[3]);
            for (l, dst) in out.iter_mut().enumerate() {
                let mut h = [0u8; 32];
                h[0..8].copy_from_slice(&w0[l].to_le_bytes());
                h[8..16].copy_from_slice(&w1[l].to_le_bytes());
                h[16..24].copy_from_slice(&w2[l].to_le_bytes());
                h[24..32].copy_from_slice(&w3[l].to_le_bytes());
                *dst = H256(h);
            }
            return;
        }

        for b in 0..max_blocks {
            let mut blk = [[0u64; 4]; RATE_WORDS];
            for (l, msg) in inputs.iter().enumerate() {
                if b < block_counts[l] {
                    pack_block_lane(&mut blk, l, msg, b);
                }
            }
            for w in 0..RATE_WORDS {
                let v: __m256i = cast(blk[w]);
                state[w] = v3.avx2._mm256_xor_si256(state[w], v);
            }
            keccak_f1600_x4(v3, &mut state);
            for (l, dst) in out.iter_mut().enumerate() {
                if b + 1 == block_counts[l] {
                    *dst = extract_x4(&state, l);
                }
            }
        }
    }

    pub fn hash_batch_v3(v3: V3, inputs: &[&[u8]], out: &mut [H256]) {
        struct Run<'a> {
            v3: V3,
            inputs: &'a [&'a [u8]],
            out: &'a mut [H256],
        }
        impl NullaryFnOnce for Run<'_> {
            type Output = ();
            #[inline(always)]
            fn call(self) {
                let total = self.inputs.len();
                let mut pos = 0usize;
                while pos + 4 <= total {
                    hash_chunk_x4_inline(
                        self.v3,
                        &self.inputs[pos..pos + 4],
                        &mut self.out[pos..pos + 4],
                    );
                    pos += 4;
                }
                if total - pos >= 3 {
                    hash_chunk_x4_inline(self.v3, &self.inputs[pos..total], &mut self.out[pos..total]);
                    return;
                }
                while pos < total {
                    self.out[pos] = super::keccak256_scalar(self.inputs[pos]);
                    pos += 1;
                }
            }
        }
        v3.vectorize(Run { v3, inputs, out });
    }
}

/// Fast single-input Keccak-256 using AVX-512VL XMM (`vpternlogq` + `vprolq`, 32 XMM registers)
/// when available, falling back to `tiny_keccak` otherwise.
///
/// 100% `#![forbid(unsafe_code)]` and guaranteed bit-identical to `tiny_keccak::Keccak::v256`.
#[inline]
pub(crate) fn keccak256_fast(data: &[u8]) -> H256 {
    #[cfg(target_arch = "x86_64")]
    if let SimdBackend::Avx512(v4) = cached_backend() {
        return avx512::hash_single_v4(v4, data);
    }
    keccak256_scalar(data)
}

#[inline]
pub(crate) fn keccak256_scalar(data: &[u8]) -> H256 {
    use tiny_keccak::{Hasher, Keccak};
    let mut hasher = Keccak::v256();
    hasher.update(data);
    let mut out = [0u8; 32];
    hasher.finalize(&mut out);
    H256(out)
}

/// Compute Ethereum Keccak-256 over a batch of arbitrary-length byte slices using runtime-dispatched
/// multi-lane SIMD (`AVX-512` 8-lane ZMM / 4-lane YMM / 2-lane XMM `vpternlogq`+`vprolq` on Zen 4/5,
/// `AVX2` 4-lane YMM for `>= 3` items on older x86-64, scalar fallback for `< 2` items or non-SIMD).
///
/// 100% `#![forbid(unsafe_code)]` and guaranteed bit-identical to `keccak256`.
#[inline]
pub fn keccak256_batch(inputs: &[&[u8]], out: &mut [H256]) {
    assert_eq!(inputs.len(), out.len());
    if inputs.is_empty() {
        return;
    }
    if inputs.len() == 1 {
        out[0] = keccak256_fast(inputs[0]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match cached_backend() {
        SimdBackend::Avx512(v4) => {
            avx512::hash_batch_v4(v4, inputs, out);
            return;
        }
        SimdBackend::Avx2(v3) => {
            if inputs.len() >= 3 {
                avx2::hash_batch_v3(v3, inputs, out);
                return;
            }
        }
        SimdBackend::Scalar => {}
    }
    for (inp, dst) in inputs.iter().zip(out.iter_mut()) {
        *dst = keccak256_scalar(inp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    // Exercise V3 even on V4 hosts, where runtime dispatch would skip it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn explicit_avx2_and_avx512_batches_match_scalar() {
        let inputs: Vec<_> = [0, 1, 31, 32, 55, 64, 135, 136, 137, 271, 272, 517]
            .into_iter()
            .enumerate()
            .map(|(i, n)| vec![i as u8; n])
            .collect();
        let inputs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let expected: Vec<_> = inputs.iter().map(|m| keccak256_scalar(m)).collect();
        let mut out = vec![H256([0; 32]); inputs.len()];
        if let Some(v3) = pulp::x86::V3::try_new() {
            avx2::hash_batch_v3(v3, &inputs, &mut out);
            assert_eq!(out, expected);
        }
        if let Some(v4) = pulp::x86::V4::try_new() {
            out.fill(H256([0; 32]));
            avx512::hash_batch_v4(v4, &inputs, &mut out);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn keccak256_batch_bit_identical_0_to_32_and_small_batch_speedup() {
        // 0. Exhaustive single-input bit-identity for every length 0..=600 against `tiny_keccak`.
        for len in 0..=600usize {
            let buf: Vec<u8> = (0..len)
                .map(|j| ((j * 37 + len * 13 + 7) & 0xff) as u8)
                .collect();
            assert_eq!(
                keccak256_fast(&buf),
                keccak256_scalar(&buf),
                "single-input mismatch at len={len}"
            );
        }

        // 1. Exhaustive bit-identity for batch sizes 0..=32 across single-block, boundary
        // (135/136/137), and multi-block (532B branch) inputs against `tiny_keccak`.
        for batch_sz in 0..=32 {
            for pattern in 0..4usize {
                let bufs: Vec<Vec<u8>> = (0..batch_sz)
                    .map(|i| {
                        let len = match pattern {
                            0 => 80, // pure 1-block leaf
                            1 => 532, // pure 4-block branch
                            2 => [0, 32, 80, 135, 136, 137, 272, 532][(i + batch_sz) % 8],
                            _ => (i * 41 + batch_sz * 7) % 600,
                        };
                        (0..len)
                            .map(|j| ((j * 29 + i * 53 + pattern * 11 + batch_sz) & 0xff) as u8)
                            .collect()
                    })
                    .collect();
                let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                let mut got = vec![H256::ZERO; batch_sz];
                keccak256_batch(&refs, &mut got);
                for (i, (inp, h)) in refs.iter().zip(got.iter()).enumerate() {
                    assert_eq!(
                        *h,
                        keccak256_scalar(inp),
                        "mismatch batch_sz={batch_sz} pattern={pattern} idx={i} len={}",
                        inp.len()
                    );
                }
            }
        }

        let iters = 25_000usize;
        // Single-input comparison: scalar tiny_keccak vs keccak256_fast (AVX-512VL XMM).
        for &sz in &[20usize, 32, 80, 136, 532] {
            let buf: Vec<u8> = (0..sz).map(|j| ((j * 37 + sz * 11) & 0xff) as u8).collect();
            assert_eq!(keccak256_fast(&buf), keccak256_scalar(&buf));
            let t0 = Instant::now();
            let mut acc_sc = 0u8;
            for _ in 0..iters {
                let h = keccak256_scalar(std::hint::black_box(&buf));
                acc_sc ^= std::hint::black_box(h.as_bytes()[0]);
            }
            let dt_sc = t0.elapsed();
            let t1 = Instant::now();
            let mut acc_fast = 0u8;
            for _ in 0..iters {
                let h = keccak256_fast(std::hint::black_box(&buf));
                acc_fast ^= std::hint::black_box(h.as_bytes()[0]);
            }
            let dt_fast = t1.elapsed();
            assert_eq!(acc_sc, acc_fast);
            eprintln!(
                "[keccak_simd len=1 sz={sz}B] scalar={:.1}ns fast_v4={:.1}ns ({:.2}x)",
                dt_sc.as_nanos() as f64 / iters as f64,
                dt_fast.as_nanos() as f64 / iters as f64,
                dt_sc.as_secs_f64() / dt_fast.as_secs_f64(),
            );
        }

        // Microbenchmark for len = 2, 3, 4, 8 on 80B leaves and 532B branches.
        let leaves: [[u8; 80]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|j| ((i * 31 + j * 17 + 3) & 0xff) as u8)
        });
        let branches: [[u8; 532]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|j| ((i * 13 + j * 29 + 5) & 0xff) as u8)
        });
        for &n in &[2usize, 3, 4, 8] {
            let lrefs: Vec<&[u8]> = leaves[..n].iter().map(|b| b.as_slice()).collect();
            let brefs: Vec<&[u8]> = branches[..n].iter().map(|b| b.as_slice()).collect();
            let mut out = vec![H256::ZERO; n];

            let t0 = Instant::now();
            let mut acc_sc = 0u8;
            for _ in 0..iters {
                for (i, inp) in lrefs.iter().enumerate() {
                    out[i] = keccak256_scalar(inp);
                }
                acc_sc ^= std::hint::black_box(out[0].as_bytes()[0]);
            }
            let dt_l_sc = t0.elapsed();

            let t1 = Instant::now();
            let mut acc_si = 0u8;
            for _ in 0..iters {
                keccak256_batch(std::hint::black_box(&lrefs), &mut out);
                acc_si ^= std::hint::black_box(out[0].as_bytes()[0]);
            }
            let dt_l_si = t1.elapsed();
            assert_eq!(acc_sc, acc_si);

            let t2 = Instant::now();
            let mut acc_bsc = 0u8;
            for _ in 0..iters {
                for (i, inp) in brefs.iter().enumerate() {
                    out[i] = keccak256_scalar(inp);
                }
                acc_bsc ^= std::hint::black_box(out[0].as_bytes()[0]);
            }
            let dt_b_sc = t2.elapsed();

            let t3 = Instant::now();
            let mut acc_bsi = 0u8;
            for _ in 0..iters {
                keccak256_batch(std::hint::black_box(&brefs), &mut out);
                acc_bsi ^= std::hint::black_box(out[0].as_bytes()[0]);
            }
            let dt_b_si = t3.elapsed();
            assert_eq!(acc_bsc, acc_bsi);

            eprintln!(
                "[keccak_simd len={n}] 80B leaf: scalar={:.1}ns simd={:.1}ns ({:.2}x) | 532B branch: scalar={:.1}ns simd={:.1}ns ({:.2}x)",
                dt_l_sc.as_nanos() as f64 / iters as f64,
                dt_l_si.as_nanos() as f64 / iters as f64,
                dt_l_sc.as_secs_f64() / dt_l_si.as_secs_f64(),
                dt_b_sc.as_nanos() as f64 / iters as f64,
                dt_b_si.as_nanos() as f64 / iters as f64,
                dt_b_sc.as_secs_f64() / dt_b_si.as_secs_f64(),
            );
        }
    }
}
