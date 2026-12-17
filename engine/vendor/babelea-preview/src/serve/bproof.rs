//! Phase 9 (`#39`): `.bsrc` 4,096-byte Page Hash Tree, 64-byte `BproofCertificate`,
//! and sub-100µs zero-LLM offline cryptographic knowledge verifier.
//!
//! Provides:
//! - Pure-`std` Rust 256-bit FIPS 180-4 compression & streaming hasher (zero external crates).
//! - Domain-separated 4,096-byte page binary Merkle tree ([`BsrcMerkleTree`]) with contiguous multi-page span inclusion proofs ([`MerkleInclusionProof`]) and zero-allocation streaming full-source root computation ([`compute_bsrc_merkle_root`]).
//! - Fixed 64-byte [`BproofHeader`] (`BPRF\x00\x01\x00\x00`), 16-byte [`BproofSpanDescriptor`], and 32-byte Merkle sibling hashes packaged in [`BproofCertificate`], plus domain-separated 256-bit envelope and `(fact_id, span_start, span_end)` commitment digests.
//! - Sub-100µs [`verify_bproof_offline`] (with whole-source `.bsrc` audit via [`verify_bproof_full_source`]) and $O(k \log N)$ light-client [`verify_bproof_excerpt_pages`] detecting 1-byte `.bsrc` tampering, fact-to-span substitution, `.btomb` / delta fact revocation, unauthenticated policy metadata, trust-tier mismatches, and bitemporal or generation drift with 100% accuracy.

use crate::bpack::BsrcStore;
use crate::fact::FactId;
use crate::overlay::OverlayEngine;
use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

/// Magic bytes at offset `0..8` of every 64-byte [`BproofHeader`].
pub const BPROOF_MAGIC: [u8; 8] = *b"BPRF\x00\x01\x00\x00";

/// Fixed byte size of [`BproofHeader`].
pub const BPROOF_HEADER_BYTES: usize = 64;

/// Fixed byte size of each [`BproofSpanDescriptor`].
pub const BPROOF_SPAN_BYTES: usize = 16;

/// Page granularity (4 KiB) of the `.bsrc` binary Merkle tree.
pub const BPROOF_PAGE_SIZE: usize = 4096;

/// Biba integrity trust-lattice tiers (`ColdArchive` < `L0` < `L1` < `L2` < `L3`).
pub const TRUST_TIER_COLD_ARCHIVE: u8 = 0;
pub const TRUST_TIER_L0_UNTRUSTED: u8 = 1;
pub const TRUST_TIER_L1_CORROBORATED: u8 = 2;
pub const TRUST_TIER_L2_VERIFIED: u8 = 3;
pub const TRUST_TIER_L3_SOVEREIGN: u8 = 4;

/// Domain-separation prefix for 4 KiB leaf pages (`0x00`).
const MERKLE_DOMAIN_LEAF: u8 = 0x00;

/// Domain-separation prefix for internal binary Merkle nodes (`0x01`).
const MERKLE_DOMAIN_INTERNAL: u8 = 0x01;

/// Domain-separation tag for cryptographic `(fact_id, span_start, span_end)` binding.
const BPROOF_SPAN_BIND_DOMAIN: &[u8] = b"BPRF-SPAN-BIND-V1\0";

/// Domain-separation tag for cryptographic full-envelope commitment (`header + spans + siblings`).
const BPROOF_ENVELOPE_DOMAIN: &[u8] = b"BPRF-ENVELOPE-V1\0";

// ---------------------------------------------------------------------------
// Pure-Rust 256-bit FIPS 180-4 cryptographic hash (zero external crates)
// ---------------------------------------------------------------------------

const H256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

macro_rules! r256 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr, $t1:ident) => {
        $t1 = (($h as u64)
            + ((($e >> 6 | $e << 26) ^ ($e >> 11 | $e << 21) ^ ($e >> 25 | $e << 7)) as u64)
            + ((($e & $f) ^ ((!$e) & $g)) as u64)
            + ($k as u64)
            + ($w as u64)) as u32;
        $d = (($d as u64) + ($t1 as u64)) as u32;
        $h = (($t1 as u64)
            + ((($a >> 2 | $a << 30) ^ ($a >> 13 | $a << 19) ^ ($a >> 22 | $a << 10)) as u64)
            + ((($a & $b) ^ ($a & $c) ^ ($b & $c)) as u64)) as u32;
    };
}

macro_rules! s256 {
    ($w0:ident, $w1:ident, $w9:ident, $w14:ident) => {{
        $w0 = (($w0 as u64)
            + ((($w1 >> 7 | $w1 << 25) ^ ($w1 >> 18 | $w1 << 14) ^ ($w1 >> 3)) as u64)
            + ($w9 as u64)
            + ((($w14 >> 17 | $w14 << 15) ^ ($w14 >> 19 | $w14 << 13) ^ ($w14 >> 10)) as u64))
            as u32;
        $w0
    }};
}

macro_rules! be32 {
    ($b:ident, $o:expr) => {
        (($b[$o] as u32) << 24)
            | (($b[$o + 1] as u32) << 16)
            | (($b[$o + 2] as u32) << 8)
            | ($b[$o + 3] as u32)
    };
}

#[allow(clippy::manual_rotate, clippy::identity_op)]
#[inline(always)]
fn compress256_scalar(state: &mut [u32; 8], b: &[u8; 64]) {
    let mut w0 = be32!(b, 0);
    let mut w1 = be32!(b, 4);
    let mut w2 = be32!(b, 8);
    let mut w3 = be32!(b, 12);
    let mut w4 = be32!(b, 16);
    let mut w5 = be32!(b, 20);
    let mut w6 = be32!(b, 24);
    let mut w7 = be32!(b, 28);
    let mut w8 = be32!(b, 32);
    let mut w9 = be32!(b, 36);
    let mut w10 = be32!(b, 40);
    let mut w11 = be32!(b, 44);
    let mut w12 = be32!(b, 48);
    let mut w13 = be32!(b, 52);
    let mut w14 = be32!(b, 56);
    let mut w15 = be32!(b, 60);

    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let mut t1: u32;

    r256!(a, b0, c, d, e, f, g, h, 0x428a2f98, w0, t1);
    r256!(h, a, b0, c, d, e, f, g, 0x71374491, w1, t1);
    r256!(g, h, a, b0, c, d, e, f, 0xb5c0fbcf, w2, t1);
    r256!(f, g, h, a, b0, c, d, e, 0xe9b5dba5, w3, t1);
    r256!(e, f, g, h, a, b0, c, d, 0x3956c25b, w4, t1);
    r256!(d, e, f, g, h, a, b0, c, 0x59f111f1, w5, t1);
    r256!(c, d, e, f, g, h, a, b0, 0x923f82a4, w6, t1);
    r256!(b0, c, d, e, f, g, h, a, 0xab1c5ed5, w7, t1);
    r256!(a, b0, c, d, e, f, g, h, 0xd807aa98, w8, t1);
    r256!(h, a, b0, c, d, e, f, g, 0x12835b01, w9, t1);
    r256!(g, h, a, b0, c, d, e, f, 0x243185be, w10, t1);
    r256!(f, g, h, a, b0, c, d, e, 0x550c7dc3, w11, t1);
    r256!(e, f, g, h, a, b0, c, d, 0x72be5d74, w12, t1);
    r256!(d, e, f, g, h, a, b0, c, 0x80deb1fe, w13, t1);
    r256!(c, d, e, f, g, h, a, b0, 0x9bdc06a7, w14, t1);
    r256!(b0, c, d, e, f, g, h, a, 0xc19bf174, w15, t1);

    r256!(a, b0, c, d, e, f, g, h, 0xe49b69c1, s256!(w0, w1, w9, w14), t1);
    r256!(h, a, b0, c, d, e, f, g, 0xefbe4786, s256!(w1, w2, w10, w15), t1);
    r256!(g, h, a, b0, c, d, e, f, 0x0fc19dc6, s256!(w2, w3, w11, w0), t1);
    r256!(f, g, h, a, b0, c, d, e, 0x240ca1cc, s256!(w3, w4, w12, w1), t1);
    r256!(e, f, g, h, a, b0, c, d, 0x2de92c6f, s256!(w4, w5, w13, w2), t1);
    r256!(d, e, f, g, h, a, b0, c, 0x4a7484aa, s256!(w5, w6, w14, w3), t1);
    r256!(c, d, e, f, g, h, a, b0, 0x5cb0a9dc, s256!(w6, w7, w15, w4), t1);
    r256!(b0, c, d, e, f, g, h, a, 0x76f988da, s256!(w7, w8, w0, w5), t1);
    r256!(a, b0, c, d, e, f, g, h, 0x983e5152, s256!(w8, w9, w1, w6), t1);
    r256!(h, a, b0, c, d, e, f, g, 0xa831c66d, s256!(w9, w10, w2, w7), t1);
    r256!(g, h, a, b0, c, d, e, f, 0xb00327c8, s256!(w10, w11, w3, w8), t1);
    r256!(f, g, h, a, b0, c, d, e, 0xbf597fc7, s256!(w11, w12, w4, w9), t1);
    r256!(e, f, g, h, a, b0, c, d, 0xc6e00bf3, s256!(w12, w13, w5, w10), t1);
    r256!(d, e, f, g, h, a, b0, c, 0xd5a79147, s256!(w13, w14, w6, w11), t1);
    r256!(c, d, e, f, g, h, a, b0, 0x06ca6351, s256!(w14, w15, w7, w12), t1);
    r256!(b0, c, d, e, f, g, h, a, 0x14292967, s256!(w15, w0, w8, w13), t1);

    r256!(a, b0, c, d, e, f, g, h, 0x27b70a85, s256!(w0, w1, w9, w14), t1);
    r256!(h, a, b0, c, d, e, f, g, 0x2e1b2138, s256!(w1, w2, w10, w15), t1);
    r256!(g, h, a, b0, c, d, e, f, 0x4d2c6dfc, s256!(w2, w3, w11, w0), t1);
    r256!(f, g, h, a, b0, c, d, e, 0x53380d13, s256!(w3, w4, w12, w1), t1);
    r256!(e, f, g, h, a, b0, c, d, 0x650a7354, s256!(w4, w5, w13, w2), t1);
    r256!(d, e, f, g, h, a, b0, c, 0x766a0abb, s256!(w5, w6, w14, w3), t1);
    r256!(c, d, e, f, g, h, a, b0, 0x81c2c92e, s256!(w6, w7, w15, w4), t1);
    r256!(b0, c, d, e, f, g, h, a, 0x92722c85, s256!(w7, w8, w0, w5), t1);
    r256!(a, b0, c, d, e, f, g, h, 0xa2bfe8a1, s256!(w8, w9, w1, w6), t1);
    r256!(h, a, b0, c, d, e, f, g, 0xa81a664b, s256!(w9, w10, w2, w7), t1);
    r256!(g, h, a, b0, c, d, e, f, 0xc24b8b70, s256!(w10, w11, w3, w8), t1);
    r256!(f, g, h, a, b0, c, d, e, 0xc76c51a3, s256!(w11, w12, w4, w9), t1);
    r256!(e, f, g, h, a, b0, c, d, 0xd192e819, s256!(w12, w13, w5, w10), t1);
    r256!(d, e, f, g, h, a, b0, c, 0xd6990624, s256!(w13, w14, w6, w11), t1);
    r256!(c, d, e, f, g, h, a, b0, 0xf40e3585, s256!(w14, w15, w7, w12), t1);
    r256!(b0, c, d, e, f, g, h, a, 0x106aa070, s256!(w15, w0, w8, w13), t1);

    r256!(a, b0, c, d, e, f, g, h, 0x19a4c116, s256!(w0, w1, w9, w14), t1);
    r256!(h, a, b0, c, d, e, f, g, 0x1e376c08, s256!(w1, w2, w10, w15), t1);
    r256!(g, h, a, b0, c, d, e, f, 0x2748774c, s256!(w2, w3, w11, w0), t1);
    r256!(f, g, h, a, b0, c, d, e, 0x34b0bcb5, s256!(w3, w4, w12, w1), t1);
    r256!(e, f, g, h, a, b0, c, d, 0x391c0cb3, s256!(w4, w5, w13, w2), t1);
    r256!(d, e, f, g, h, a, b0, c, 0x4ed8aa4a, s256!(w5, w6, w14, w3), t1);
    r256!(c, d, e, f, g, h, a, b0, 0x5b9cca4f, s256!(w6, w7, w15, w4), t1);
    r256!(b0, c, d, e, f, g, h, a, 0x682e6ff3, s256!(w7, w8, w0, w5), t1);
    r256!(a, b0, c, d, e, f, g, h, 0x748f82ee, s256!(w8, w9, w1, w6), t1);
    r256!(h, a, b0, c, d, e, f, g, 0x78a5636f, s256!(w9, w10, w2, w7), t1);
    r256!(g, h, a, b0, c, d, e, f, 0x84c87814, s256!(w10, w11, w3, w8), t1);
    r256!(f, g, h, a, b0, c, d, e, 0x8cc70208, s256!(w11, w12, w4, w9), t1);
    r256!(e, f, g, h, a, b0, c, d, 0x90befffa, s256!(w12, w13, w5, w10), t1);
    r256!(d, e, f, g, h, a, b0, c, 0xa4506ceb, s256!(w13, w14, w6, w11), t1);
    r256!(c, d, e, f, g, h, a, b0, 0xbef9a3f7, s256!(w14, w15, w7, w12), t1);
    r256!(b0, c, d, e, f, g, h, a, 0xc67178f2, s256!(w15, w0, w8, w13), t1);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn compress256_blocks_shani(state: &mut [u32; 8], mut blocks: &[u8]) {
    use std::arch::x86_64::*;
    // Byte-swap mask for big-endian 32-bit words inside 128-bit XMM registers.
    let shuf_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0bu64 as i64, 0x0405_0607_0001_0203u64 as i64);

    // Load current state: state = [A, B, C, D, E, F, G, H]
    // abef = [A, B, E, F] in lanes [3, 2, 1, 0], cdgh = [C, D, G, H] in lanes [3, 2, 1, 0]
    let tmp0 = _mm_loadu_si128(state.as_ptr() as *const __m128i); // [D, C, B, A] in lanes [3..0] -> lane0=A, lane1=B, lane2=C, lane3=D
    let tmp1 = _mm_loadu_si128(state.as_ptr().add(4) as *const __m128i); // lane0=E, lane1=F, lane2=G, lane3=H
    let dcba = _mm_shuffle_epi32(tmp0, 0xB1); // [C, D, A, B]
    let hgfe = _mm_shuffle_epi32(tmp1, 0x1B); // [E, F, G, H]
    let mut abef = _mm_alignr_epi8(dcba, hgfe, 8); // [A, B, E, F]
    let mut cdgh = _mm_blend_epi16(hgfe, dcba, 0xF0); // [C, D, G, H]

    while blocks.len() >= 64 {
        let ptr = blocks.as_ptr();
        let abef_save = abef;
        let cdgh_save = cdgh;

        macro_rules! rnd4 {
            ($msg:ident, $k0:expr, $k1:expr, $k2:expr, $k3:expr) => {{
                let wk = _mm_add_epi32($msg, _mm_set_epi32($k3 as i32, $k2 as i32, $k1 as i32, $k0 as i32));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                let wk_hi = _mm_shuffle_epi32(wk, 0x0E);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, wk_hi);
            }};
        }

        let mut m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), shuf_mask);
        let mut m1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), shuf_mask);
        let mut m2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), shuf_mask);
        let mut m3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), shuf_mask);

        rnd4!(m0, 0x428a2f98u32, 0x71374491u32, 0xb5c0fbcfu32, 0xe9b5dba5u32);
        rnd4!(m1, 0x3956c25bu32, 0x59f111f1u32, 0x923f82a4u32, 0xab1c5ed5u32);
        m0 = _mm_sha256msg1_epu32(m0, m1);
        rnd4!(m2, 0xd807aa98u32, 0x12835b01u32, 0x243185beu32, 0x550c7dc3u32);
        m1 = _mm_sha256msg1_epu32(m1, m2);
        rnd4!(m3, 0x72be5d74u32, 0x80deb1feu32, 0x9bdc06a7u32, 0xc19bf174u32);
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(m0, 0xe49b69c1u32, 0xefbe4786u32, 0x0fc19dc6u32, 0x240ca1ccu32);
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(m1, 0x2de92c6fu32, 0x4a7484aau32, 0x5cb0a9dcu32, 0x76f988dau32);
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);
        m0 = _mm_sha256msg1_epu32(m0, m1);

        rnd4!(m2, 0x983e5152u32, 0xa831c66du32, 0xb00327c8u32, 0xbf597fc7u32);
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);
        m1 = _mm_sha256msg1_epu32(m1, m2);

        rnd4!(m3, 0xc6e00bf3u32, 0xd5a79147u32, 0x06ca6351u32, 0x14292967u32);
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(m0, 0x27b70a85u32, 0x2e1b2138u32, 0x4d2c6dfcu32, 0x53380d13u32);
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(m1, 0x650a7354u32, 0x766a0abbu32, 0x81c2c92eu32, 0x92722c85u32);
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);
        m0 = _mm_sha256msg1_epu32(m0, m1);

        rnd4!(m2, 0xa2bfe8a1u32, 0xa81a664bu32, 0xc24b8b70u32, 0xc76c51a3u32);
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);
        m1 = _mm_sha256msg1_epu32(m1, m2);

        rnd4!(m3, 0xd192e819u32, 0xd6990624u32, 0xf40e3585u32, 0x106aa070u32);
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(m0, 0x19a4c116u32, 0x1e376c08u32, 0x2748774cu32, 0x34b0bcb5u32);
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(m1, 0x391c0cb3u32, 0x4ed8aa4au32, 0x5b9cca4fu32, 0x682e6ff3u32);
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);

        rnd4!(m2, 0x748f82eeu32, 0x78a5636fu32, 0x84c87814u32, 0x8cc70208u32);
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);

        rnd4!(m3, 0x90befffau32, 0xa4506cebu32, 0xbef9a3f7u32, 0xc67178f2u32);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
        blocks = &blocks[64..];
    }

    // Store back [A, B, C, D, E, F, G, H]
    let feba = _mm_shuffle_epi32(abef, 0x1B); // [F, E, B, A]
    let dchg = _mm_shuffle_epi32(cdgh, 0xB1); // [D, C, H, G]
    let dcba_out = _mm_blend_epi16(feba, dchg, 0xF0); // [D, C, B, A]
    let hgfe_out = _mm_alignr_epi8(dchg, feba, 8); // [H, G, F, E]
    _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, dcba_out);
    _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, hgfe_out);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_shani() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("sha")
                && std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3");
            CACHED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[inline]
fn compress256(state: &mut [u32; 8], b: &[u8; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_shani() {
            // SAFETY: runtime feature check confirmed `sha`, `sse4.1`, and `ssse3`.
            unsafe { compress256_blocks_shani(state, b) };
            return;
        }
    }
    compress256_scalar(state, b);
}

#[inline]
fn compress256_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_shani() {
            let aligned_len = blocks.len() & !63;
            if aligned_len > 0 {
                // SAFETY: runtime feature check confirmed `sha`, `sse4.1`, and `ssse3`.
                unsafe { compress256_blocks_shani(state, &blocks[..aligned_len]) };
            }
            return;
        }
    }
    let mut pos = 0usize;
    while pos + 64 <= blocks.len() {
        let block: &[u8; 64] = blocks[pos..pos + 64].try_into().unwrap();
        compress256_scalar(state, block);
        pos += 64;
    }
}

/// Zero-allocation streaming 256-bit FIPS 180-4 hasher.
#[derive(Clone)]
pub struct Hasher256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Hasher256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher256 {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: H256_INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress256(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }

        let aligned_len = data.len() & !63;
        if aligned_len > 0 {
            compress256_blocks(&mut self.state, &data[..aligned_len]);
            data = &data[aligned_len..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress256(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buf;
        compress256(&mut self.state, &final_block);

        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.state[0].to_be_bytes());
        out[4..8].copy_from_slice(&self.state[1].to_be_bytes());
        out[8..12].copy_from_slice(&self.state[2].to_be_bytes());
        out[12..16].copy_from_slice(&self.state[3].to_be_bytes());
        out[16..20].copy_from_slice(&self.state[4].to_be_bytes());
        out[20..24].copy_from_slice(&self.state[5].to_be_bytes());
        out[24..28].copy_from_slice(&self.state[6].to_be_bytes());
        out[28..32].copy_from_slice(&self.state[7].to_be_bytes());
        out
    }
}

/// Compute the 256-bit FIPS 180-4 digest of `data` in pure `std` Rust.
#[inline]
pub fn hash256(data: &[u8]) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(data);
    h.finalize()
}

/// Domain-separated leaf hash for a 4,096-byte `.bsrc` page (`bytes || len_le16 || page_idx_le32 || 0x00`).
/// Keeping `bytes` 64-byte block-aligned at offset 0 avoids intermediate block copies over 4 KiB pages.
#[inline]
pub fn hash_bsrc_leaf_page(page_idx: u32, page_bytes: &[u8]) -> [u8; 32] {
    let mut state = H256_INIT;
    let mut pos = 0usize;
    while pos + 64 <= page_bytes.len() {
        let block: &[u8; 64] = page_bytes[pos..pos + 64].try_into().unwrap();
        compress256(&mut state, block);
        pos += 64;
    }
    let rem = &page_bytes[pos..];
    let total_bytes = (page_bytes.len() + 7) as u64;
    let bit_len = total_bytes * 8;

    let mut trailer = [0u8; 7];
    trailer[0..2].copy_from_slice(&(page_bytes.len() as u16).to_le_bytes());
    trailer[2..6].copy_from_slice(&page_idx.to_le_bytes());
    trailer[6] = MERKLE_DOMAIN_LEAF;

    let mut buf = [0u8; 128];
    buf[..rem.len()].copy_from_slice(rem);
    buf[rem.len()..rem.len() + 7].copy_from_slice(&trailer);
    let msg_end = rem.len() + 7;
    buf[msg_end] = 0x80;
    if msg_end < 56 {
        buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let b0: &[u8; 64] = buf[0..64].try_into().unwrap();
        compress256(&mut state, b0);
    } else {
        buf[120..128].copy_from_slice(&bit_len.to_be_bytes());
        let b0: &[u8; 64] = buf[0..64].try_into().unwrap();
        let b1: &[u8; 64] = buf[64..128].try_into().unwrap();
        compress256(&mut state, b0);
        compress256(&mut state, b1);
    }

    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&state[0].to_be_bytes());
    out[4..8].copy_from_slice(&state[1].to_be_bytes());
    out[8..12].copy_from_slice(&state[2].to_be_bytes());
    out[12..16].copy_from_slice(&state[3].to_be_bytes());
    out[16..20].copy_from_slice(&state[4].to_be_bytes());
    out[20..24].copy_from_slice(&state[5].to_be_bytes());
    out[24..28].copy_from_slice(&state[6].to_be_bytes());
    out[28..32].copy_from_slice(&state[7].to_be_bytes());
    out
}

/// Domain-separated internal node hash (`left_32 || right_32 || 0x01`).
#[inline]
pub fn hash_merkle_parent(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut b0 = [0u8; 64];
    b0[0..32].copy_from_slice(left);
    b0[32..64].copy_from_slice(right);
    let mut b1 = [0u8; 64];
    b1[0] = MERKLE_DOMAIN_INTERNAL;
    b1[1] = 0x80;
    // 65 bytes * 8 = 520 bits = 0x0208
    b1[62] = 0x02;
    b1[63] = 0x08;
    let mut state = H256_INIT;
    compress256(&mut state, &b0);
    compress256(&mut state, &b1);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&state[0].to_be_bytes());
    out[4..8].copy_from_slice(&state[1].to_be_bytes());
    out[8..12].copy_from_slice(&state[2].to_be_bytes());
    out[12..16].copy_from_slice(&state[3].to_be_bytes());
    out[16..20].copy_from_slice(&state[4].to_be_bytes());
    out[20..24].copy_from_slice(&state[5].to_be_bytes());
    out[24..28].copy_from_slice(&state[6].to_be_bytes());
    out[28..32].copy_from_slice(&state[7].to_be_bytes());
    out
}

/// Zero-allocation streaming computation of the full 4,096-byte page Merkle root over `source_bytes`.
/// Produces the exact bit-identical root as [`BsrcMerkleTree::build`]`(source_bytes).root()` using
/// a fixed 33-slot stack accumulator (zero heap allocations).
pub fn compute_bsrc_merkle_root(source_bytes: &[u8]) -> [u8; 32] {
    if source_bytes.is_empty() {
        return hash_bsrc_leaf_page(0, &[]);
    }
    let mut stack = [([0u8; 32], 0u8); 33];
    let mut top = 0usize;
    for (idx, chunk) in source_bytes.chunks(BPROOF_PAGE_SIZE).enumerate() {
        let mut cur_hash = hash_bsrc_leaf_page(idx as u32, chunk);
        let mut cur_height = 0u8;
        while top > 0 && stack[top - 1].1 == cur_height {
            top -= 1;
            cur_hash = hash_merkle_parent(&stack[top].0, &cur_hash);
            cur_height += 1;
        }
        stack[top] = (cur_hash, cur_height);
        top += 1;
    }
    let mut acc = stack[top - 1].0;
    let mut k = top - 1;
    while k > 0 {
        k -= 1;
        acc = hash_merkle_parent(&stack[k].0, &acc);
    }
    acc
}

// ---------------------------------------------------------------------------
// Hex encoding / decoding helpers
// ---------------------------------------------------------------------------

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn hex_encode_32(hash: &[u8; 32]) -> String {
    hex_encode(hash)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn hex_decode(hex: &str) -> Result<Vec<u8>, BproofError> {
    let trimmed = hex.trim();
    if trimmed.len() % 2 != 0 {
        return Err(BproofError::InvalidHex("odd hex string length"));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = hex_nibble(bytes[i]).ok_or(BproofError::InvalidHex("invalid hex character"))?;
        let lo =
            hex_nibble(bytes[i + 1]).ok_or(BproofError::InvalidHex("invalid hex character"))?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

pub fn hex_decode_32(hex: &str) -> Result<[u8; 32], BproofError> {
    let raw = hex_decode(hex)?;
    if raw.len() != 32 {
        return Err(BproofError::InvalidHex("expected 64 hex chars (32 bytes)"));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&raw);
    Ok(arr)
}

// ---------------------------------------------------------------------------
// Error & audit types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BproofError {
    SpanOutOfBounds {
        byte_start: usize,
        byte_len: usize,
        source_len: usize,
    },
    SourceTooLarge(usize),
    SpanTooLarge(usize),
    TooManySpans(usize),
    TooManySiblings(usize),
    EmptySpanBatch,
    MissingSourceSpan(FactId),
    BitemporalWindowViolation {
        fact_id: FactId,
        as_of_day: i32,
    },
    InvalidTrustTier(u8),
    InvalidUnsatFlag(u8),
    TruncatedBytes {
        expected_at_least: usize,
        actual: usize,
    },
    TrailingBytes {
        expected: usize,
        actual: usize,
    },
    InvalidMagic,
    NonZeroReserved(u16),
    FactNotFound(FactId),
    InvalidHex(&'static str),
}

impl fmt::Display for BproofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BproofError::SpanOutOfBounds {
                byte_start,
                byte_len,
                source_len,
            } => write!(
                f,
                "span ({byte_start}..+{byte_len}) exceeds .bsrc length {source_len}"
            ),
            BproofError::SourceTooLarge(n) => write!(f, ".bsrc byte length {n} exceeds u32 bounds"),
            BproofError::SpanTooLarge(n) => {
                write!(f, "span byte length {n} exceeds u16 descriptor capacity")
            }
            BproofError::TooManySpans(n) => {
                write!(f, "span count {n} exceeds u16 certificate limit")
            }
            BproofError::TooManySiblings(n) => {
                write!(f, "Merkle sibling count {n} exceeds u8 descriptor limit")
            }
            BproofError::EmptySpanBatch => {
                write!(
                    f,
                    "cannot issue BproofCertificate with zero spans; at least one .bsrc-backed span is required"
                )
            }
            BproofError::MissingSourceSpan(fid) => write!(
                f,
                "fact_id {fid} has no verbatim .bsrc provenance span (missing or empty range)"
            ),
            BproofError::BitemporalWindowViolation {
                fact_id,
                as_of_day,
            } => write!(
                f,
                "fact_id {fact_id} is outside bitemporal validity window at as_of_day {as_of_day}"
            ),
            BproofError::InvalidTrustTier(tier) => write!(
                f,
                "trust tier {tier} exceeds valid Biba lattice range 0..={TRUST_TIER_L3_SOVEREIGN}"
            ),
            BproofError::InvalidUnsatFlag(v) => {
                write!(f, "non-boolean unsat_checked header byte: {v}")
            }
            BproofError::TruncatedBytes {
                expected_at_least,
                actual,
            } => write!(
                f,
                "truncated bproof certificate: expected >= {expected_at_least} bytes, got {actual}"
            ),
            BproofError::TrailingBytes { expected, actual } => write!(
                f,
                "bproof trailing bytes: expected exact {expected} bytes, got {actual}"
            ),
            BproofError::InvalidMagic => write!(f, "invalid BPRF\\x00\\x01\\x00\\x00 header magic"),
            BproofError::NonZeroReserved(r) => {
                write!(f, "non-zero reserved header field: 0x{r:04x}")
            }
            BproofError::FactNotFound(fid) => {
                write!(f, "fact_id {fid} not found or already revoked in engine")
            }
            BproofError::InvalidHex(msg) => write!(f, "invalid hex encoding: {msg}"),
        }
    }
}

impl std::error::Error for BproofError {}

// ---------------------------------------------------------------------------
// 4,096-byte Page Binary Merkle Tree
// ---------------------------------------------------------------------------

/// Number of 4,096-byte leaf pages for a `.bsrc` byte payload (minimum 1 leaf for empty payload).
#[inline]
pub fn page_count_for_len(byte_len: usize) -> Result<u32, BproofError> {
    if byte_len == 0 {
        return Ok(1);
    }
    let pages = byte_len.div_ceil(BPROOF_PAGE_SIZE);
    u32::try_from(pages).map_err(|_| BproofError::SourceTooLarge(byte_len))
}

#[inline]
fn touched_page_range(
    byte_start: usize,
    byte_len: usize,
    source_len: usize,
) -> Result<(u32, u32), BproofError> {
    let end = byte_start
        .checked_add(byte_len)
        .ok_or(BproofError::SpanOutOfBounds {
            byte_start,
            byte_len,
            source_len,
        })?;
    if end > source_len {
        return Err(BproofError::SpanOutOfBounds {
            byte_start,
            byte_len,
            source_len,
        });
    }
    if byte_len == 0 {
        if source_len == 0 && byte_start == 0 {
            return Ok((0, 1));
        }
        return Err(BproofError::SpanOutOfBounds {
            byte_start,
            byte_len,
            source_len,
        });
    }
    let first = byte_start / BPROOF_PAGE_SIZE;
    let last = (end - 1) / BPROOF_PAGE_SIZE;
    let first32 = u32::try_from(first).map_err(|_| BproofError::SourceTooLarge(source_len))?;
    let count32 =
        u32::try_from(last - first + 1).map_err(|_| BproofError::SourceTooLarge(source_len))?;
    Ok((first32, count32))
}

#[inline]
fn compute_source_leaf_page_hash(source_bytes: &[u8], page_idx: u32) -> Option<[u8; 32]> {
    let start = (page_idx as usize).checked_mul(BPROOF_PAGE_SIZE)?;
    let page_slice = if source_bytes.is_empty() {
        if page_idx != 0 {
            return None;
        }
        &[][..]
    } else {
        let avail = source_bytes.get(start..)?;
        if avail.is_empty() {
            return None;
        }
        &avail[..avail.len().min(BPROOF_PAGE_SIZE)]
    };
    Some(hash_bsrc_leaf_page(page_idx, page_slice))
}

/// Hybrid leaf-page hash cache:
/// - Zero heap allocations for up to 8 distinct pages (`inline` stack buffer).
/// - Automatically spills into `HashMap<u32, [u8; 32]>` at 9+ distinct pages so multi-span
///   and multi-megabyte range proofs verify in strict $O(P)$ linear time instead of $O(P^2)$.
struct LeafPageCache {
    inline: [(u32, [u8; 32]); 8],
    inline_len: usize,
    overflow: Option<HashMap<u32, [u8; 32]>>,
}

impl LeafPageCache {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [(0, [0u8; 32]); 8],
            inline_len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn get_or_hash_source(&mut self, source_bytes: &[u8], page_idx: u32) -> Option<[u8; 32]> {
        if let Some(ref mut map) = self.overflow {
            if let Some(h) = map.get(&page_idx) {
                return Some(*h);
            }
            let h = compute_source_leaf_page_hash(source_bytes, page_idx)?;
            map.insert(page_idx, h);
            return Some(h);
        }
        for &(p, ref cached_h) in self.inline.iter().take(self.inline_len) {
            if p == page_idx {
                return Some(*cached_h);
            }
        }
        let h = compute_source_leaf_page_hash(source_bytes, page_idx)?;
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (page_idx, h);
            self.inline_len += 1;
        } else {
            let mut map = HashMap::with_capacity(32);
            for &(p, cached_h) in self.inline.iter().take(self.inline_len) {
                map.insert(p, cached_h);
            }
            map.insert(page_idx, h);
            self.overflow = Some(map);
        }
        Some(h)
    }
}

/// Inclusion proof authenticating a contiguous byte span `[byte_start .. byte_start + byte_len)`
/// across one or more 4,096-byte pages of a `.bsrc` source buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleInclusionProof {
    pub byte_start: u32,
    pub byte_len: u32,
    pub first_page: u32,
    pub page_count: u32,
    pub total_pages: u32,
    pub sibling_hashes: Vec<[u8; 32]>,
}

impl MerkleInclusionProof {
    /// Verify this span proof against `source_bytes` and `expected_root` in strict
    /// `O(page_count + log2(total_pages))` time by hashing each touched 4,096-byte page directly.
    pub fn verify_against_source(&self, source_bytes: &[u8], expected_root: &[u8; 32]) -> bool {
        let Ok(actual_total_pages) = page_count_for_len(source_bytes.len()) else {
            return false;
        };
        if self.total_pages == 0 || self.total_pages != actual_total_pages || self.page_count == 0 {
            return false;
        }
        let Ok((exp_first, exp_count)) = touched_page_range(
            self.byte_start as usize,
            self.byte_len as usize,
            source_bytes.len(),
        ) else {
            return false;
        };
        if exp_first != self.first_page || exp_count != self.page_count {
            return false;
        }
        verify_page_range_direct(
            source_bytes,
            self.first_page,
            self.page_count,
            self.total_pages,
            &self.sibling_hashes,
            expected_root,
        )
    }
}

#[inline]
fn fold_single_page_siblings(
    mut cur: [u8; 32],
    mut idx: u32,
    mut cur_len: u32,
    siblings: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    let mut sib_cursor = 0usize;
    while cur_len > 1 {
        if (idx & 1) == 0 {
            if idx + 1 < cur_len {
                let Some(sib) = siblings.get(sib_cursor) else {
                    return false;
                };
                sib_cursor += 1;
                cur = hash_merkle_parent(&cur, sib);
            }
        } else {
            let Some(sib) = siblings.get(sib_cursor) else {
                return false;
            };
            sib_cursor += 1;
            cur = hash_merkle_parent(sib, &cur);
        }
        idx >>= 1;
        cur_len = cur_len.div_ceil(2);
    }
    sib_cursor == siblings.len() && &cur == expected_root
}

fn fold_multi_page_siblings(
    mut active: Vec<(u32, [u8; 32])>,
    total_pages: u32,
    siblings: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    let mut sib_cursor = 0usize;
    let mut cur_len = total_pages;
    let mut next_active: Vec<(u32, [u8; 32])> = Vec::with_capacity(active.len().div_ceil(2) + 1);

    while cur_len > 1 {
        next_active.clear();
        let mut i = 0usize;
        while i < active.len() {
            let (idx, ref h) = active[i];
            if (idx & 1) == 0 {
                if idx + 1 == cur_len {
                    next_active.push((idx / 2, *h));
                    i += 1;
                } else if i + 1 < active.len() && active[i + 1].0 == idx + 1 {
                    let parent = hash_merkle_parent(h, &active[i + 1].1);
                    next_active.push((idx / 2, parent));
                    i += 2;
                } else {
                    let Some(sib) = siblings.get(sib_cursor) else {
                        return false;
                    };
                    sib_cursor += 1;
                    next_active.push((idx / 2, hash_merkle_parent(h, sib)));
                    i += 1;
                }
            } else {
                let Some(sib) = siblings.get(sib_cursor) else {
                    return false;
                };
                sib_cursor += 1;
                next_active.push((idx / 2, hash_merkle_parent(sib, h)));
                i += 1;
            }
        }
        std::mem::swap(&mut active, &mut next_active);
        cur_len = cur_len.div_ceil(2);
    }

    sib_cursor == siblings.len() && active.len() == 1 && &active[0].1 == expected_root
}

/// Direct $O(P)$ single-range verifier with zero cache-scan overhead because pages in a single
/// contiguous `[first_page .. first_page + page_count)` range are strictly distinct.
fn verify_page_range_direct(
    source_bytes: &[u8],
    first_page: u32,
    page_count: u32,
    total_pages: u32,
    siblings: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    if page_count == 0 || total_pages == 0 {
        return false;
    }
    let Some(end_page) = first_page.checked_add(page_count) else {
        return false;
    };
    if end_page > total_pages {
        return false;
    }
    if page_count == 1 {
        let Some(leaf) = compute_source_leaf_page_hash(source_bytes, first_page) else {
            return false;
        };
        return fold_single_page_siblings(leaf, first_page, total_pages, siblings, expected_root);
    }
    let mut active: Vec<(u32, [u8; 32])> = Vec::with_capacity(page_count as usize);
    for p in first_page..end_page {
        let Some(h) = compute_source_leaf_page_hash(source_bytes, p) else {
            return false;
        };
        active.push((p, h));
    }
    fold_multi_page_siblings(active, total_pages, siblings, expected_root)
}

/// Deterministic range multi-proof verifier sharing an $O(1)$ [`LeafPageCache`] across multiple spans.
fn verify_page_range_siblings_cached(
    source_bytes: &[u8],
    first_page: u32,
    page_count: u32,
    total_pages: u32,
    siblings: &[[u8; 32]],
    expected_root: &[u8; 32],
    leaf_cache: &mut LeafPageCache,
) -> bool {
    if page_count == 0 || total_pages == 0 {
        return false;
    }
    let Some(end_page) = first_page.checked_add(page_count) else {
        return false;
    };
    if end_page > total_pages {
        return false;
    }

    if page_count == 1 {
        let Some(leaf) = leaf_cache.get_or_hash_source(source_bytes, first_page) else {
            return false;
        };
        return fold_single_page_siblings(leaf, first_page, total_pages, siblings, expected_root);
    }

    let mut active: Vec<(u32, [u8; 32])> = Vec::with_capacity(page_count as usize);
    for p in first_page..end_page {
        let Some(h) = leaf_cache.get_or_hash_source(source_bytes, p) else {
            return false;
        };
        active.push((p, h));
    }
    fold_multi_page_siblings(active, total_pages, siblings, expected_root)
}

/// 4,096-byte page binary Merkle tree over a `.bsrc` verbatim source payload.
#[derive(Clone, Debug)]
pub struct BsrcMerkleTree {
    levels: Vec<Vec<[u8; 32]>>,
    source_len: usize,
    num_pages: u32,
}

impl BsrcMerkleTree {
    /// Build a 4,096-byte page binary Merkle tree over `source_bytes`.
    pub fn build(source_bytes: &[u8]) -> Self {
        let source_len = source_bytes.len();
        let mut leaves = Vec::new();
        if source_bytes.is_empty() {
            leaves.push(hash_bsrc_leaf_page(0, &[]));
        } else {
            leaves.reserve(source_bytes.len().div_ceil(BPROOF_PAGE_SIZE));
            for (idx, chunk) in source_bytes.chunks(BPROOF_PAGE_SIZE).enumerate() {
                leaves.push(hash_bsrc_leaf_page(idx as u32, chunk));
            }
        }
        let num_pages = leaves.len() as u32;
        let mut levels = Vec::new();
        levels.push(leaves);

        while levels.last().is_some_and(|lvl| lvl.len() > 1) {
            let prev = levels.last().unwrap();
            let mut next = Vec::with_capacity(prev.len().div_ceil(2));
            let mut i = 0usize;
            while i + 1 < prev.len() {
                next.push(hash_merkle_parent(&prev[i], &prev[i + 1]));
                i += 2;
            }
            if i < prev.len() {
                next.push(prev[i]);
            }
            levels.push(next);
        }

        Self {
            levels,
            source_len,
            num_pages,
        }
    }

    /// Build directly from an opened [`BsrcStore`].
    pub fn from_bsrc_store(store: &BsrcStore) -> Self {
        Self::build(store.as_str().as_bytes())
    }

    /// Return the 32-byte Merkle root sealing all 4,096-byte pages.
    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.levels
            .last()
            .and_then(|lvl| lvl.first().copied())
            .unwrap_or([0u8; 32])
    }

    #[inline]
    pub fn source_len(&self) -> usize {
        self.source_len
    }

    #[inline]
    pub fn num_pages(&self) -> u32 {
        self.num_pages
    }

    /// Generate a compact [`MerkleInclusionProof`] for `[byte_start .. byte_start + byte_len)`.
    pub fn prove_span(
        &self,
        byte_start: usize,
        byte_len: usize,
    ) -> Result<MerkleInclusionProof, BproofError> {
        let start32 =
            u32::try_from(byte_start).map_err(|_| BproofError::SourceTooLarge(byte_start))?;
        let len32 = u32::try_from(byte_len).map_err(|_| BproofError::SourceTooLarge(byte_len))?;
        let (first_page, page_count) = touched_page_range(byte_start, byte_len, self.source_len)?;

        let mut active_indices: Vec<u32> = (first_page..first_page + page_count).collect();
        let mut next_indices: Vec<u32> = Vec::with_capacity(active_indices.len());
        let mut sibling_hashes = Vec::new();

        for level_nodes in &self.levels {
            let cur_len = level_nodes.len() as u32;
            if cur_len <= 1 {
                break;
            }
            next_indices.clear();
            let mut i = 0usize;
            while i < active_indices.len() {
                let idx = active_indices[i];
                if (idx & 1) == 0 {
                    if idx + 1 == cur_len {
                        next_indices.push(idx / 2);
                        i += 1;
                    } else if i + 1 < active_indices.len() && active_indices[i + 1] == idx + 1 {
                        next_indices.push(idx / 2);
                        i += 2;
                    } else {
                        sibling_hashes.push(level_nodes[(idx + 1) as usize]);
                        next_indices.push(idx / 2);
                        i += 1;
                    }
                } else {
                    sibling_hashes.push(level_nodes[(idx - 1) as usize]);
                    next_indices.push(idx / 2);
                    i += 1;
                }
            }
            std::mem::swap(&mut active_indices, &mut next_indices);
        }

        Ok(MerkleInclusionProof {
            byte_start: start32,
            byte_len: len32,
            first_page,
            page_count,
            total_pages: self.num_pages,
            sibling_hashes,
        })
    }
}

// ---------------------------------------------------------------------------
// 64-byte BproofHeader + 16-byte BproofSpanDescriptor + BproofCertificate
// ---------------------------------------------------------------------------

/// Fixed 64-byte header at offset `0..64` of every `.bproof` certificate.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BproofHeader {
    /// `BPRF\x00\x01\x00\x00` (8B, offset 0..8)
    pub magic: [u8; 8],
    /// Monotonic LSM / `.bmanifest` generation number (8B, offset 8..16)
    pub manifest_gen: u64,
    /// Bitemporal Unix day anchor `as_of_day` (4B, offset 16..20)
    pub as_of_day: i32,
    /// Query / packing modality tag (1B, offset 20..21)
    pub modality: u8,
    /// Conformal risk threshold `alpha` in Q0.8 fixed-point (`round(alpha * 255)`) (1B, offset 21..22)
    pub conformal_alpha_q8: u8,
    /// Minimum required Biba trust tier across all sealed spans (1B, offset 22..23)
    pub min_trust_tier: u8,
    /// Non-zero (`1`) if Bellman-Ford / Allen interval UNSAT gate passed (1B, offset 23..24)
    pub unsat_checked: u8,
    /// Number of 16-byte [`BproofSpanDescriptor`] records following this header (2B, offset 24..26)
    pub num_spans: u16,
    /// Reserved flags; must be `0` in v1 (2B, offset 26..28)
    pub reserved: u16,
    /// Total 4,096-byte leaf page count in the bound `.bsrc` Merkle tree (4B, offset 28..32)
    pub bsrc_num_pages: u32,
    /// 256-bit Merkle root of the 4,096-byte `.bsrc` page tree (32B, offset 32..64)
    pub bsrc_merkle_root: [u8; 32],
}

const _: [(); BPROOF_HEADER_BYTES] = [(); std::mem::size_of::<BproofHeader>()];

impl BproofHeader {
    pub fn to_bytes(&self) -> [u8; BPROOF_HEADER_BYTES] {
        let mut out = [0u8; BPROOF_HEADER_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..16].copy_from_slice(&self.manifest_gen.to_le_bytes());
        out[16..20].copy_from_slice(&self.as_of_day.to_le_bytes());
        out[20] = self.modality;
        out[21] = self.conformal_alpha_q8;
        out[22] = self.min_trust_tier;
        out[23] = self.unsat_checked;
        out[24..26].copy_from_slice(&self.num_spans.to_le_bytes());
        out[26..28].copy_from_slice(&self.reserved.to_le_bytes());
        out[28..32].copy_from_slice(&self.bsrc_num_pages.to_le_bytes());
        out[32..64].copy_from_slice(&self.bsrc_merkle_root);
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, BproofError> {
        if buf.len() < BPROOF_HEADER_BYTES {
            return Err(BproofError::TruncatedBytes {
                expected_at_least: BPROOF_HEADER_BYTES,
                actual: buf.len(),
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if magic != BPROOF_MAGIC {
            return Err(BproofError::InvalidMagic);
        }
        let manifest_gen = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let as_of_day = i32::from_le_bytes(buf[16..20].try_into().unwrap());
        let modality = buf[20];
        let conformal_alpha_q8 = buf[21];
        let min_trust_tier = buf[22];
        let unsat_checked = buf[23];
        if unsat_checked > 1 {
            return Err(BproofError::InvalidUnsatFlag(unsat_checked));
        }
        let num_spans = u16::from_le_bytes(buf[24..26].try_into().unwrap());
        let reserved = u16::from_le_bytes(buf[26..28].try_into().unwrap());
        if reserved != 0 {
            return Err(BproofError::NonZeroReserved(reserved));
        }
        let bsrc_num_pages = u32::from_le_bytes(buf[28..32].try_into().unwrap());
        let mut bsrc_merkle_root = [0u8; 32];
        bsrc_merkle_root.copy_from_slice(&buf[32..64]);
        Ok(Self {
            magic,
            manifest_gen,
            as_of_day,
            modality,
            conformal_alpha_q8,
            min_trust_tier,
            unsat_checked,
            num_spans,
            reserved,
            bsrc_num_pages,
            bsrc_merkle_root,
        })
    }
}

/// Fixed 16-byte span descriptor binding one [`FactId`] to its `.bsrc` coordinates,
/// Biba trust tier, and Merkle sibling slice count.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BproofSpanDescriptor {
    /// 64-bit stable `FactId` in `.bpack` / delta store (8B, offset 0..8)
    pub fact_id: u64,
    /// Starting byte offset inside `.bsrc` verbatim source text (4B, offset 8..12)
    pub byte_start: u32,
    /// Span length in bytes (2B, offset 12..14)
    pub byte_len: u16,
    /// Biba trust tier of this span's source fact (1B, offset 14..15)
    pub trust_tier: u8,
    /// Number of 32-byte Merkle sibling hashes belonging to this span (1B, offset 15..16)
    pub sibling_count: u8,
}

const _: [(); BPROOF_SPAN_BYTES] = [(); std::mem::size_of::<BproofSpanDescriptor>()];

impl BproofSpanDescriptor {
    pub fn to_bytes(&self) -> [u8; BPROOF_SPAN_BYTES] {
        let mut out = [0u8; BPROOF_SPAN_BYTES];
        out[0..8].copy_from_slice(&self.fact_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.byte_start.to_le_bytes());
        out[12..14].copy_from_slice(&self.byte_len.to_le_bytes());
        out[14] = self.trust_tier;
        out[15] = self.sibling_count;
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, BproofError> {
        if buf.len() < BPROOF_SPAN_BYTES {
            return Err(BproofError::TruncatedBytes {
                expected_at_least: BPROOF_SPAN_BYTES,
                actual: buf.len(),
            });
        }
        Ok(Self {
            fact_id: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            byte_start: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            byte_len: u16::from_le_bytes(buf[12..14].try_into().unwrap()),
            trust_tier: buf[14],
            sibling_count: buf[15],
        })
    }

    /// Cryptographically bind `(fact_id, span_start, span_end, trust_tier)` to `bsrc_merkle_root`.
    #[inline]
    pub fn binding_digest(&self, bsrc_merkle_root: &[u8; 32]) -> [u8; 32] {
        compute_span_binding_digest(
            self.fact_id,
            self.byte_start,
            self.byte_start.saturating_add(self.byte_len as u32),
            self.trust_tier,
            bsrc_merkle_root,
        )
    }
}

/// Compute the domain-separated 256-bit cryptographic binding digest over
/// `(fact_id, span_start, span_end, trust_tier, bsrc_merkle_root)`.
#[inline]
pub fn compute_span_binding_digest(
    fact_id: FactId,
    span_start: u32,
    span_end: u32,
    trust_tier: u8,
    bsrc_merkle_root: &[u8; 32],
) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(BPROOF_SPAN_BIND_DOMAIN);
    h.update(&fact_id.to_le_bytes());
    h.update(&span_start.to_le_bytes());
    h.update(&span_end.to_le_bytes());
    h.update(&[trust_tier]);
    h.update(bsrc_merkle_root);
    h.finalize()
}

/// Parameters sealing the 64-byte [`BproofHeader`] when issuing a [`BproofCertificate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BproofIssueParams {
    pub manifest_gen: u64,
    pub as_of_day: i32,
    pub modality: u8,
    pub conformal_alpha_q8: u8,
    pub min_trust_tier: u8,
    pub unsat_checked: bool,
}

impl Default for BproofIssueParams {
    fn default() -> Self {
        Self {
            manifest_gen: 0,
            as_of_day: 20_804, // 2026-12-16
            modality: 0,
            conformal_alpha_q8: 13, // ~0.05 in Q0.8
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        }
    }
}

/// Input specification for one span to be sealed into a [`BproofCertificate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BproofSpanInput {
    pub fact_id: FactId,
    pub byte_start: usize,
    pub byte_len: usize,
    pub trust_tier: u8,
}

/// Self-contained proof-carrying knowledge certificate:
/// 64-byte [`BproofHeader`] + `N * 16`-byte [`BproofSpanDescriptor`]s + `M * 32`-byte Merkle sibling hashes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BproofCertificate {
    pub header: BproofHeader,
    pub spans: Vec<BproofSpanDescriptor>,
    pub sibling_hashes: Vec<[u8; 32]>,
}

impl BproofCertificate {
    /// Issue a new [`BproofCertificate`] binding non-empty `span_inputs` to `tree`.
    pub fn issue(
        tree: &BsrcMerkleTree,
        params: BproofIssueParams,
        span_inputs: &[BproofSpanInput],
    ) -> Result<Self, BproofError> {
        if span_inputs.is_empty() {
            return Err(BproofError::EmptySpanBatch);
        }
        if params.min_trust_tier > TRUST_TIER_L3_SOVEREIGN {
            return Err(BproofError::InvalidTrustTier(params.min_trust_tier));
        }
        let num_spans = u16::try_from(span_inputs.len())
            .map_err(|_| BproofError::TooManySpans(span_inputs.len()))?;
        let mut spans = Vec::with_capacity(span_inputs.len());
        let mut sibling_hashes = Vec::new();

        for sp in span_inputs {
            if sp.byte_len == 0 {
                return Err(BproofError::MissingSourceSpan(sp.fact_id));
            }
            if sp.trust_tier > TRUST_TIER_L3_SOVEREIGN {
                return Err(BproofError::InvalidTrustTier(sp.trust_tier));
            }
            let byte_len_u16 = u16::try_from(sp.byte_len)
                .map_err(|_| BproofError::SpanTooLarge(sp.byte_len))?;
            let proof = tree.prove_span(sp.byte_start, sp.byte_len)?;
            let sib_count = u8::try_from(proof.sibling_hashes.len())
                .map_err(|_| BproofError::TooManySiblings(proof.sibling_hashes.len()))?;
            spans.push(BproofSpanDescriptor {
                fact_id: sp.fact_id,
                byte_start: proof.byte_start,
                byte_len: byte_len_u16,
                trust_tier: sp.trust_tier,
                sibling_count: sib_count,
            });
            sibling_hashes.extend_from_slice(&proof.sibling_hashes);
        }

        let header = BproofHeader {
            magic: BPROOF_MAGIC,
            manifest_gen: params.manifest_gen,
            as_of_day: params.as_of_day,
            modality: params.modality,
            conformal_alpha_q8: params.conformal_alpha_q8,
            min_trust_tier: params.min_trust_tier,
            unsat_checked: u8::from(params.unsat_checked),
            num_spans,
            reserved: 0,
            bsrc_num_pages: tree.num_pages(),
            bsrc_merkle_root: tree.root(),
        };

        Ok(Self {
            header,
            spans,
            sibling_hashes,
        })
    }

    /// Issue a [`BproofCertificate`] by resolving live `(FactId, trust_tier)` entries from `engine`.
    /// Rejects missing, tombstoned, superseded, bitemporally out-of-window, or spanless `(0, 0)` facts.
    pub fn issue_from_engine(
        engine: &OverlayEngine,
        tree: &BsrcMerkleTree,
        mut params: BproofIssueParams,
        fact_tiers: &[(FactId, u8)],
    ) -> Result<Self, BproofError> {
        if fact_tiers.is_empty() {
            return Err(BproofError::EmptySpanBatch);
        }
        if params.manifest_gen == 0 {
            params.manifest_gen = engine.manifest_generation();
        }
        let mut inputs = Vec::with_capacity(fact_tiers.len());
        for &(fact_id, trust_tier) in fact_tiers {
            if !engine.is_fact_alive(fact_id) {
                return Err(BproofError::FactNotFound(fact_id));
            }
            let (start, end) = lookup_engine_fact_span(engine, fact_id)
                .ok_or(BproofError::MissingSourceSpan(fact_id))?;
            if end <= start {
                return Err(BproofError::MissingSourceSpan(fact_id));
            }
            if !check_fact_bitemporal_window(engine, fact_id, params.as_of_day) {
                return Err(BproofError::BitemporalWindowViolation {
                    fact_id,
                    as_of_day: params.as_of_day,
                });
            }
            inputs.push(BproofSpanInput {
                fact_id,
                byte_start: start,
                byte_len: end - start,
                trust_tier,
            });
        }
        let mut cert = Self::issue(tree, params, &inputs)?;
        // Ensure engine-backed certificates never claim unsat_checked=1 when sealed facts contradict,
        // nor under-report conformal risk below the engine's empirical risk floor for the sealed tiers.
        if cert.header.unsat_checked != 0
            && !recompute_engine_unsat_check(engine, &cert.spans, cert.header.as_of_day)
        {
            cert.header.unsat_checked = 0;
        }
        let floor_q8 = recompute_engine_conformal_floor_q8(engine, &cert.spans, &[]);
        if cert.header.conformal_alpha_q8 < floor_q8 {
            cert.header.conformal_alpha_q8 = floor_q8;
        }
        Ok(cert)
    }

    /// Domain-separated 256-bit cryptographic envelope commitment authenticating:
    /// 1. All 64 bytes of [`BproofHeader`] (`manifest_gen`, `as_of_day`, `modality`,
    ///    `conformal_alpha_q8`, `min_trust_tier`, `unsat_checked`, `bsrc_num_pages`, `bsrc_merkle_root`).
    /// 2. Every [`BproofSpanDescriptor`] and its `(fact_id, span_start, span_end, trust_tier)` binding digest.
    /// 3. All Merkle sibling hashes.
    pub fn commitment_digest(&self) -> [u8; 32] {
        let mut h = Hasher256::new();
        h.update(BPROOF_ENVELOPE_DOMAIN);
        h.update(&self.header.to_bytes());
        for sp in &self.spans {
            h.update(&sp.to_bytes());
            let bind = sp.binding_digest(&self.header.bsrc_merkle_root);
            h.update(&bind);
        }
        for sib in &self.sibling_hashes {
            h.update(sib);
        }
        h.finalize()
    }

    /// Exact serialized wire length in bytes (`64 + 16 * N + 32 * M`).
    #[inline]
    pub fn byte_len(&self) -> usize {
        BPROOF_HEADER_BYTES
            + self.spans.len() * BPROOF_SPAN_BYTES
            + self.sibling_hashes.len() * 32
    }

    /// Serialize to compact binary wire format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.byte_len());
        buf.extend_from_slice(&self.header.to_bytes());
        for sp in &self.spans {
            buf.extend_from_slice(&sp.to_bytes());
        }
        for sib in &self.sibling_hashes {
            buf.extend_from_slice(sib);
        }
        buf
    }

    /// Parse and structurally validate a binary `.bproof` certificate.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BproofError> {
        let header = BproofHeader::from_bytes(bytes)?;
        let spans_bytes = (header.num_spans as usize) * BPROOF_SPAN_BYTES;
        let spans_end = BPROOF_HEADER_BYTES + spans_bytes;
        if bytes.len() < spans_end {
            return Err(BproofError::TruncatedBytes {
                expected_at_least: spans_end,
                actual: bytes.len(),
            });
        }

        let mut spans = Vec::with_capacity(header.num_spans as usize);
        let mut total_sibs = 0usize;
        for idx in 0..(header.num_spans as usize) {
            let off = BPROOF_HEADER_BYTES + idx * BPROOF_SPAN_BYTES;
            let desc = BproofSpanDescriptor::from_bytes(&bytes[off..off + BPROOF_SPAN_BYTES])?;
            total_sibs += desc.sibling_count as usize;
            spans.push(desc);
        }

        let sib_bytes = total_sibs
            .checked_mul(32)
            .ok_or(BproofError::TooManySiblings(total_sibs))?;
        let expected_total = spans_end
            .checked_add(sib_bytes)
            .ok_or(BproofError::TooManySiblings(total_sibs))?;
        if bytes.len() < expected_total {
            return Err(BproofError::TruncatedBytes {
                expected_at_least: expected_total,
                actual: bytes.len(),
            });
        }
        if bytes.len() > expected_total {
            return Err(BproofError::TrailingBytes {
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let mut sibling_hashes = Vec::with_capacity(total_sibs);
        for idx in 0..total_sibs {
            let off = spans_end + idx * 32;
            let mut h = [0u8; 32];
            h.copy_from_slice(&bytes[off..off + 32]);
            sibling_hashes.push(h);
        }

        Ok(Self {
            header,
            spans,
            sibling_hashes,
        })
    }
}

/// Resolve a live fact's non-empty `(span_start, span_end)` across `OverlayEngine`'s delta store or `.bpack` shards.
/// Returns `None` if the fact is missing, tombstoned, superseded, or lacks `.bsrc` byte provenance (`(0, 0)` / `end <= start`).
pub fn lookup_engine_fact_span(engine: &OverlayEngine, fact_id: FactId) -> Option<(usize, usize)> {
    if let Some(f) = engine.delta_store().get(fact_id) {
        if f.superseded_by.is_some() {
            return None;
        }
        let (start, end) = f.source.span;
        return if end > start { Some((start, end)) } else { None };
    }
    let (shard_idx, dense_id) = engine.find_shard_location(fact_id)?;
    let shard = engine.shards().get(shard_idx)?;
    if shard.tombstone.is_dead(dense_id) {
        return None;
    }
    shard.bpack.fact_span(dense_id)
}

// ---------------------------------------------------------------------------
// Sub-100µs Zero-LLM Offline Verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BproofRejectReason {
    InvalidHeaderMagic,
    NonZeroReservedHeader(u16),
    EmptyCertificate,
    EmptyFactSpan {
        fact_id: FactId,
    },
    InvalidPageCount {
        cert_pages: u32,
        actual_pages: u32,
    },
    SpanCountMismatch {
        header_spans: u16,
        actual_spans: usize,
    },
    SiblingPoolCountMismatch {
        declared: usize,
        actual: usize,
    },
    RootMismatch,
    CommitmentMismatch,
    UnauthenticatedPolicyMetadata,
    ManifestGenMismatch {
        expected: u64,
        actual: u64,
    },
    BitemporalDayMismatch {
        expected: i32,
        actual: i32,
    },
    UnsatNotChecked,
    ConformalAlphaExceeded {
        max_q8: u8,
        actual_q8: u8,
    },
    TrustTierMismatch {
        fact_id: FactId,
        required_min: u8,
        cert_min: u8,
        span_tier: u8,
        live_tier: Option<u8>,
    },
    FactRevoked {
        fact_id: FactId,
    },
    FactSpanMismatch {
        fact_id: FactId,
        expected_start: u32,
        expected_len: u16,
        cert_start: u32,
        cert_len: u16,
    },
    BitemporalWindowViolation {
        fact_id: FactId,
        as_of_day: i32,
    },
    SpanOutOfBounds {
        fact_id: FactId,
        byte_start: u32,
        byte_len: u16,
        source_len: usize,
    },
    MissingExcerptPage {
        fact_id: FactId,
        page_idx: u32,
    },
    MerkleProofFailed {
        fact_id: FactId,
        span_index: usize,
    },
}

impl BproofRejectReason {
    pub fn code(&self) -> &'static str {
        match self {
            BproofRejectReason::InvalidHeaderMagic => "invalid_header_magic",
            BproofRejectReason::NonZeroReservedHeader(_) => "nonzero_reserved_header",
            BproofRejectReason::EmptyCertificate => "empty_certificate",
            BproofRejectReason::EmptyFactSpan { .. } => "empty_fact_span",
            BproofRejectReason::InvalidPageCount { .. } => "invalid_page_count",
            BproofRejectReason::SpanCountMismatch { .. } => "span_count_mismatch",
            BproofRejectReason::SiblingPoolCountMismatch { .. } => "sibling_pool_count_mismatch",
            BproofRejectReason::RootMismatch => "merkle_root_mismatch",
            BproofRejectReason::CommitmentMismatch => "commitment_mismatch",
            BproofRejectReason::UnauthenticatedPolicyMetadata => "unauthenticated_policy_metadata",
            BproofRejectReason::ManifestGenMismatch { .. } => "manifest_gen_mismatch",
            BproofRejectReason::BitemporalDayMismatch { .. } => "bitemporal_day_mismatch",
            BproofRejectReason::UnsatNotChecked => "unsat_not_checked",
            BproofRejectReason::ConformalAlphaExceeded { .. } => "conformal_alpha_exceeded",
            BproofRejectReason::TrustTierMismatch { .. } => "trust_tier_mismatch",
            BproofRejectReason::FactRevoked { .. } => "fact_revoked",
            BproofRejectReason::FactSpanMismatch { .. } => "fact_span_mismatch",
            BproofRejectReason::BitemporalWindowViolation { .. } => "bitemporal_window_violation",
            BproofRejectReason::SpanOutOfBounds { .. } => "span_out_of_bounds",
            BproofRejectReason::MissingExcerptPage { .. } => "missing_excerpt_page",
            BproofRejectReason::MerkleProofFailed { .. } => "merkle_proof_failed",
        }
    }
}

/// Offline verification policy & optional store/tombstone/commitment bindings.
#[derive(Clone, Default)]
pub struct BproofVerifyContext<'a> {
    pub expected_merkle_root: Option<[u8; 32]>,
    pub expected_commitment_digest: Option<[u8; 32]>,
    pub expected_manifest_gen: Option<u64>,
    pub required_as_of_day: Option<i32>,
    pub required_min_trust_tier: u8,
    pub require_unsat_checked: bool,
    pub max_conformal_alpha_q8: Option<u8>,
    pub engine: Option<&'a OverlayEngine>,
    pub revoked_fact_ids: &'a [FactId],
    pub live_trust_tiers: &'a [(FactId, u8)],
    pub expected_fact_spans: &'a [(FactId, u32, u16)],
    pub enforce_bitemporal_window: bool,
    /// When `true` (or when calling [`verify_bproof_full_source`]), recomputes the zero-allocation
    /// full-source Merkle root across ALL pages (`O(N)`) of `source_bytes` so 1-byte tampering in
    /// non-target `.bsrc` pages is also caught. When `false` (default), [`verify_bproof_offline`]
    /// performs sub-100µs `O(k log N)` page-inclusion proof verification hashing only touched pages.
    pub full_source_audit: bool,
}

/// Structured audit report emitted by [`verify_bproof_offline`] and [`verify_bproof_excerpt_pages`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BproofVerifyReport {
    pub valid: bool,
    pub reject_reason: Option<BproofRejectReason>,
    pub verified_spans: usize,
    pub elapsed_ns: u64,
}

impl BproofVerifyReport {
    #[inline]
    pub fn elapsed_us(&self) -> f64 {
        (self.elapsed_ns as f64) / 1_000.0
    }

    fn fail(start: Instant, verified_spans: usize, reason: BproofRejectReason) -> Self {
        Self {
            valid: false,
            reject_reason: Some(reason),
            verified_spans,
            elapsed_ns: start.elapsed().as_nanos() as u64,
        }
    }

    fn ok(start: Instant, verified_spans: usize) -> Self {
        Self {
            valid: true,
            reject_reason: None,
            verified_spans,
            elapsed_ns: start.elapsed().as_nanos() as u64,
        }
    }
}

/// Verify whether `fact_id` in `engine` is valid under bitemporal day anchor `as_of_day`
/// (`recorded_at <= as_of_day` and `valid_from <= as_of_day <= valid_to` with `valid_from <= valid_to`).
pub fn check_fact_bitemporal_window(
    engine: &OverlayEngine,
    fact_id: FactId,
    as_of_day: i32,
) -> bool {
    let day = as_of_day as i64;
    if let Some(f) = engine.delta_store().get(fact_id) {
        if f.recorded_at > day {
            return false;
        }
        if let (Some(vf), Some(vt)) = (f.valid_from, f.valid_to) {
            if vf > vt {
                return false;
            }
        }
        if let Some(vf) = f.valid_from {
            if day < vf {
                return false;
            }
        }
        if let Some(vt) = f.valid_to {
            if day > vt {
                return false;
            }
        }
        return true;
    }
    if let Some((shard_idx, dense_id)) = engine.find_shard_location(fact_id) {
        if let Some(shard) = engine.shards().get(shard_idx) {
            if let Some(meta) = shard.bpack.fact_meta(dense_id) {
                if let Some(rec) = shard.bpack.fact_recorded_day(dense_id) {
                    if rec > day {
                        return false;
                    }
                }
                if let (Some(vf), Some(vt)) = (meta.valid_from_day(), meta.valid_to_day()) {
                    if vf > vt {
                        return false;
                    }
                }
                if let Some(vf) = meta.valid_from_day() {
                    if day < vf {
                        return false;
                    }
                }
                if let Some(vt) = meta.valid_to_day() {
                    if day > vt {
                        return false;
                    }
                }
            }
        }
    }
    true
}

#[inline]
fn tier_conformal_risk_floor_q8(tier: u8) -> u8 {
    match tier {
        TRUST_TIER_L3_SOVEREIGN => 2,
        TRUST_TIER_L2_VERIFIED => 4,
        TRUST_TIER_L1_CORROBORATED => 10,
        TRUST_TIER_L0_UNTRUSTED => 64,
        TRUST_TIER_COLD_ARCHIVE => 128,
        _ => 255,
    }
}

fn recompute_engine_conformal_floor_q8(
    engine: &OverlayEngine,
    spans: &[BproofSpanDescriptor],
    live_trust_tiers: &[(FactId, u8)],
) -> u8 {
    let mut worst_q8 = 0u8;
    for sp in spans {
        if !engine.is_fact_alive(sp.fact_id) {
            return 255;
        }
        let Some((eng_start, eng_end)) = lookup_engine_fact_span(engine, sp.fact_id) else {
            return 255;
        };
        if eng_start != sp.byte_start as usize || (eng_end - eng_start) != sp.byte_len as usize {
            return 255;
        }
        let mut eff_tier = sp.trust_tier;
        if let Some(&(_, live_t)) = live_trust_tiers.iter().find(|&&(fid, _)| fid == sp.fact_id) {
            eff_tier = eff_tier.min(live_t);
        }
        worst_q8 = worst_q8.max(tier_conformal_risk_floor_q8(eff_tier));
    }
    worst_q8
}

#[derive(Clone, Copy)]
enum EngineFactRef<'a> {
    Delta(&'a crate::fact::Fact),
    Shard {
        bpack: &'a crate::bpack::Bpack,
        dense_id: u32,
    },
}

impl<'a> EngineFactRef<'a> {
    #[inline]
    fn resolve(engine: &'a OverlayEngine, fact_id: FactId) -> Option<Self> {
        if let Some(f) = engine.delta_store().get(fact_id) {
            if f.superseded_by.is_some() {
                return None;
            }
            return Some(Self::Delta(f));
        }
        let (shard_idx, dense_id) = engine.find_shard_location(fact_id)?;
        let shard = engine.shards().get(shard_idx)?;
        if shard.tombstone.is_dead(dense_id) {
            return None;
        }
        Some(Self::Shard {
            bpack: &shard.bpack,
            dense_id,
        })
    }

    #[inline]
    fn bitemporal_ok(&self, as_of_day: i32) -> bool {
        let day = as_of_day as i64;
        match *self {
            Self::Delta(f) => {
                if f.recorded_at > day {
                    return false;
                }
                if let (Some(vf), Some(vt)) = (f.valid_from, f.valid_to) {
                    if vf > vt {
                        return false;
                    }
                }
                if f.valid_from.is_some_and(|vf| day < vf) {
                    return false;
                }
                if f.valid_to.is_some_and(|vt| day > vt) {
                    return false;
                }
                true
            }
            Self::Shard { bpack, dense_id } => {
                if let Some(meta) = bpack.fact_meta(dense_id) {
                    if bpack.fact_recorded_day(dense_id).is_some_and(|rec| rec > day) {
                        return false;
                    }
                    if let (Some(vf), Some(vt)) = (meta.valid_from_day(), meta.valid_to_day()) {
                        if vf > vt {
                            return false;
                        }
                    }
                    if meta.valid_from_day().is_some_and(|vf| day < vf) {
                        return false;
                    }
                    if meta.valid_to_day().is_some_and(|vt| day > vt) {
                        return false;
                    }
                }
                true
            }
        }
    }

    #[inline]
    fn pack_name(&self) -> &'a str {
        match *self {
            Self::Delta(f) => f.source.pack.as_str(),
            Self::Shard { bpack, dense_id } => bpack.fact_pack_name(dense_id).unwrap_or(""),
        }
    }

    #[inline]
    fn token_len(&self) -> usize {
        match *self {
            Self::Delta(f) => f.block.tokens.len(),
            Self::Shard { bpack, dense_id } => {
                bpack.fact_meta(dense_id).map_or(0, |m| m.block_len as usize)
            }
        }
    }

    #[inline]
    fn tokens_vec(&self) -> Vec<u32> {
        match *self {
            Self::Delta(f) => f.block.tokens.clone(),
            Self::Shard { bpack, dense_id } => bpack.fact_tokens(dense_id),
        }
    }
}

/// Recompute UNSAT / temporal / same-pack contradiction consistency across sealed spans in `engine`
/// using zero heap allocations unless two distinct facts share both `pack_name` and identical `token_len >= 5`.
fn recompute_engine_unsat_check(
    engine: &OverlayEngine,
    spans: &[BproofSpanDescriptor],
    as_of_day: i32,
) -> bool {
    let mut stack_refs: [Option<(FactId, EngineFactRef<'_>)>; 8] = [None; 8];
    let mut spill_refs: Vec<(FactId, EngineFactRef<'_>)> = Vec::new();
    let use_stack = spans.len() <= 8;
    if !use_stack && spans.len() <= 64 {
        spill_refs.reserve(spans.len());
    }

    for (i, sp) in spans.iter().enumerate() {
        let Some(fref) = EngineFactRef::resolve(engine, sp.fact_id) else {
            return false;
        };
        if !fref.bitemporal_ok(as_of_day) {
            return false;
        }
        for prev in &spans[..i] {
            if prev.fact_id == sp.fact_id
                && (prev.byte_start != sp.byte_start
                    || prev.byte_len != sp.byte_len
                    || prev.trust_tier != sp.trust_tier)
            {
                return false;
            }
        }
        if use_stack {
            stack_refs[i] = Some((sp.fact_id, fref));
        } else if spans.len() <= 64 {
            spill_refs.push((sp.fact_id, fref));
        }
    }

    if spans.len() >= 2 && spans.len() <= 64 {
        let n = spans.len();
        let get_ref = |idx: usize| -> (FactId, EngineFactRef<'_>) {
            if use_stack {
                stack_refs[idx].unwrap()
            } else {
                spill_refs[idx]
            }
        };
        for i in 0..n {
            let (id_i, ref_i) = get_ref(i);
            let len_i = ref_i.token_len();
            if len_i < 5 {
                continue;
            }
            let pack_i = ref_i.pack_name();
            for j in (i + 1)..n {
                let (id_j, ref_j) = get_ref(j);
                if id_i == id_j || ref_j.token_len() != len_i || ref_j.pack_name() != pack_i {
                    continue;
                }
                let a = ref_i.tokens_vec();
                let b = ref_j.tokens_vec();
                if a.len() >= 5 && a.len() == b.len() {
                    let same = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
                    let diff = a.len() - same;
                    if (1..=2).contains(&diff) && same * 4 >= a.len() * 3 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn validate_common_header_and_policy(
    start: Instant,
    cert: &BproofCertificate,
    ctx: &BproofVerifyContext<'_>,
) -> Result<u8, BproofVerifyReport> {
    let hdr = &cert.header;
    if hdr.magic != BPROOF_MAGIC {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::InvalidHeaderMagic,
        ));
    }
    if hdr.reserved != 0 {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::NonZeroReservedHeader(hdr.reserved),
        ));
    }
    if hdr.unsat_checked > 1 {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::UnsatNotChecked,
        ));
    }
    if cert.spans.len() != hdr.num_spans as usize {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::SpanCountMismatch {
                header_spans: hdr.num_spans,
                actual_spans: cert.spans.len(),
            },
        ));
    }
    if cert.spans.is_empty() {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::EmptyCertificate,
        ));
    }
    let declared_sibs: usize = cert.spans.iter().map(|s| s.sibling_count as usize).sum();
    if declared_sibs != cert.sibling_hashes.len() {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::SiblingPoolCountMismatch {
                declared: declared_sibs,
                actual: cert.sibling_hashes.len(),
            },
        ));
    }

    if let Some(ref exp_commit) = ctx.expected_commitment_digest {
        if &cert.commitment_digest() != exp_commit {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::CommitmentMismatch,
            ));
        }
    }
    if let Some(ref exp_root) = ctx.expected_merkle_root {
        if &hdr.bsrc_merkle_root != exp_root {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::RootMismatch,
            ));
        }
    }
    if let Some(exp_gen) = ctx.expected_manifest_gen {
        if hdr.manifest_gen != exp_gen {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::ManifestGenMismatch {
                    expected: exp_gen,
                    actual: hdr.manifest_gen,
                },
            ));
        }
    }
    if let Some(req_day) = ctx.required_as_of_day {
        if hdr.as_of_day != req_day {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::BitemporalDayMismatch {
                    expected: req_day,
                    actual: hdr.as_of_day,
                },
            ));
        }
    }

    // SEC_0003: Policy checks on unsat_checked / conformal_alpha_q8 require either a pinned
    // cryptographic envelope commitment (`expected_commitment_digest`) OR live `engine` state
    // to independently recompute and verify those claims.
    if (ctx.require_unsat_checked || ctx.max_conformal_alpha_q8.is_some())
        && ctx.expected_commitment_digest.is_none()
        && ctx.engine.is_none()
    {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::UnauthenticatedPolicyMetadata,
        ));
    }

    if ctx.require_unsat_checked {
        if hdr.unsat_checked == 0 {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::UnsatNotChecked,
            ));
        }
        if let Some(eng) = ctx.engine {
            if !recompute_engine_unsat_check(eng, &cert.spans, hdr.as_of_day) {
                return Err(BproofVerifyReport::fail(
                    start,
                    0,
                    BproofRejectReason::UnsatNotChecked,
                ));
            }
        }
    }
    if let Some(max_q8) = ctx.max_conformal_alpha_q8 {
        if hdr.conformal_alpha_q8 > max_q8 {
            return Err(BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::ConformalAlphaExceeded {
                    max_q8,
                    actual_q8: hdr.conformal_alpha_q8,
                },
            ));
        }
        if let Some(eng) = ctx.engine {
            let floor_q8 =
                recompute_engine_conformal_floor_q8(eng, &cert.spans, ctx.live_trust_tiers);
            if floor_q8 > max_q8
                || (ctx.expected_commitment_digest.is_none() && hdr.conformal_alpha_q8 < floor_q8)
            {
                return Err(BproofVerifyReport::fail(
                    start,
                    0,
                    BproofRejectReason::ConformalAlphaExceeded {
                        max_q8,
                        actual_q8: hdr.conformal_alpha_q8.max(floor_q8),
                    },
                ));
            }
        }
    }

    if hdr.min_trust_tier > TRUST_TIER_L3_SOVEREIGN
        || ctx.required_min_trust_tier > TRUST_TIER_L3_SOVEREIGN
    {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::TrustTierMismatch {
                fact_id: 0,
                required_min: ctx.required_min_trust_tier,
                cert_min: hdr.min_trust_tier,
                span_tier: hdr.min_trust_tier,
                live_tier: None,
            },
        ));
    }

    let effective_min_tier = hdr.min_trust_tier.max(ctx.required_min_trust_tier);
    if hdr.min_trust_tier < ctx.required_min_trust_tier {
        return Err(BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::TrustTierMismatch {
                fact_id: 0,
                required_min: ctx.required_min_trust_tier,
                cert_min: hdr.min_trust_tier,
                span_tier: hdr.min_trust_tier,
                live_tier: None,
            },
        ));
    }

    Ok(effective_min_tier)
}

fn validate_span_metadata(
    start: Instant,
    span_idx: usize,
    sp: &BproofSpanDescriptor,
    hdr: &BproofHeader,
    effective_min_tier: u8,
    ctx: &BproofVerifyContext<'_>,
) -> Result<(), BproofVerifyReport> {
    if sp.byte_len == 0 {
        return Err(BproofVerifyReport::fail(
            start,
            span_idx,
            BproofRejectReason::EmptyFactSpan {
                fact_id: sp.fact_id,
            },
        ));
    }
    if sp.trust_tier > TRUST_TIER_L3_SOVEREIGN || sp.trust_tier < effective_min_tier {
        return Err(BproofVerifyReport::fail(
            start,
            span_idx,
            BproofRejectReason::TrustTierMismatch {
                fact_id: sp.fact_id,
                required_min: effective_min_tier,
                cert_min: hdr.min_trust_tier,
                span_tier: sp.trust_tier,
                live_tier: None,
            },
        ));
    }
    if let Some(&(_, live_t)) = ctx
        .live_trust_tiers
        .iter()
        .find(|&&(fid, _)| fid == sp.fact_id)
    {
        if live_t > TRUST_TIER_L3_SOVEREIGN
            || live_t != sp.trust_tier
            || live_t < effective_min_tier
        {
            return Err(BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::TrustTierMismatch {
                    fact_id: sp.fact_id,
                    required_min: effective_min_tier,
                    cert_min: hdr.min_trust_tier,
                    span_tier: sp.trust_tier,
                    live_tier: Some(live_t),
                },
            ));
        }
    }

    if !ctx.expected_fact_spans.is_empty() {
        match ctx
            .expected_fact_spans
            .iter()
            .find(|&&(fid, _, _)| fid == sp.fact_id)
        {
            Some(&(_, exp_start, exp_len)) => {
                if exp_start != sp.byte_start || exp_len != sp.byte_len {
                    return Err(BproofVerifyReport::fail(
                        start,
                        span_idx,
                        BproofRejectReason::FactSpanMismatch {
                            fact_id: sp.fact_id,
                            expected_start: exp_start,
                            expected_len: exp_len,
                            cert_start: sp.byte_start,
                            cert_len: sp.byte_len,
                        },
                    ));
                }
            }
            None => {
                return Err(BproofVerifyReport::fail(
                    start,
                    span_idx,
                    BproofRejectReason::FactSpanMismatch {
                        fact_id: sp.fact_id,
                        expected_start: 0,
                        expected_len: 0,
                        cert_start: sp.byte_start,
                        cert_len: sp.byte_len,
                    },
                ));
            }
        }
    }

    if ctx.revoked_fact_ids.contains(&sp.fact_id) {
        return Err(BproofVerifyReport::fail(
            start,
            span_idx,
            BproofRejectReason::FactRevoked {
                fact_id: sp.fact_id,
            },
        ));
    }
    if let Some(eng) = ctx.engine {
        if !eng.is_fact_alive(sp.fact_id) {
            return Err(BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::FactRevoked {
                    fact_id: sp.fact_id,
                },
            ));
        }
        // SEC_0001: Verify that `fact_id`'s recorded `.bsrc` byte span in the engine/shard
        // matches the certificate's `(byte_start, byte_len)` so an unrelated page proof from
        // the same `.bsrc` cannot be attached to a different live `fact_id`.
        match lookup_engine_fact_span(eng, sp.fact_id) {
            Some((eng_start, eng_end)) => {
                let eng_len = eng_end.saturating_sub(eng_start);
                if eng_start != sp.byte_start as usize || eng_len != sp.byte_len as usize {
                    return Err(BproofVerifyReport::fail(
                        start,
                        span_idx,
                        BproofRejectReason::FactSpanMismatch {
                            fact_id: sp.fact_id,
                            expected_start: u32::try_from(eng_start).unwrap_or(u32::MAX),
                            expected_len: u16::try_from(eng_len).unwrap_or(u16::MAX),
                            cert_start: sp.byte_start,
                            cert_len: sp.byte_len,
                        },
                    ));
                }
            }
            None => {
                return Err(BproofVerifyReport::fail(
                    start,
                    span_idx,
                    BproofRejectReason::FactSpanMismatch {
                        fact_id: sp.fact_id,
                        expected_start: 0,
                        expected_len: 0,
                        cert_start: sp.byte_start,
                        cert_len: sp.byte_len,
                    },
                ));
            }
        }
        if ctx.enforce_bitemporal_window
            && !check_fact_bitemporal_window(eng, sp.fact_id, hdr.as_of_day)
        {
            return Err(BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::BitemporalWindowViolation {
                    fact_id: sp.fact_id,
                    as_of_day: hdr.as_of_day,
                },
            ));
        }
    }
    Ok(())
}

/// Verify a [`BproofCertificate`] offline in `< 100µs` with zero LLM calls against `source_bytes`.
///
/// Guarantees:
/// 1. **Sub-100µs `O(k log N)` Page-Inclusion Proof & Optional `O(N)` Full-Source `.bsrc` Audit**:
///    Always verifies every sealed span's 4,096-byte page Merkle inclusion proof (`O(k log N)`)
///    against `hdr.bsrc_merkle_root` (and `ctx.expected_merkle_root`). When `ctx.full_source_audit`
///    is `true` (or via [`verify_bproof_full_source`]), also recomputes the zero-allocation
///    full-tree Merkle root across ALL pages (`O(N)`) of `source_bytes` so modifications to
///    non-target `.bsrc` pages are caught as [`BproofRejectReason::RootMismatch`].
///    Light clients holding only excerpt pages should call [`verify_bproof_excerpt_pages`].
/// 2. **Fact-to-Span Provenance Binding**: When `ctx.engine` (or `ctx.expected_fact_spans` /
///    `ctx.expected_commitment_digest`) is supplied, verifies each `fact_id` maps to its exact
///    `(byte_start, byte_len)` span.
/// 3. **Tombstone & Supersession Revocation**: Rejects any `.btomb` / delta revoked fact.
/// 4. **Authenticated Policy Metadata**: Enforces Biba trust tiers, `manifest_gen`, bitemporal
///    `as_of_day`, and authenticated UNSAT / conformal-alpha bounds.
pub fn verify_bproof_offline(
    cert: &BproofCertificate,
    source_bytes: &[u8],
    ctx: &BproofVerifyContext<'_>,
) -> BproofVerifyReport {
    let start = Instant::now();
    let hdr = &cert.header;

    let effective_min_tier = match validate_common_header_and_policy(start, cert, ctx) {
        Ok(t) => t,
        Err(rep) => return rep,
    };

    let Ok(actual_pages) = page_count_for_len(source_bytes.len()) else {
        return BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::InvalidPageCount {
                cert_pages: hdr.bsrc_num_pages,
                actual_pages: u32::MAX,
            },
        );
    };
    if hdr.bsrc_num_pages == 0 || hdr.bsrc_num_pages != actual_pages {
        return BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::InvalidPageCount {
                cert_pages: hdr.bsrc_num_pages,
                actual_pages,
            },
        );
    }

    // SEC_0002: When `full_source_audit` is requested (e.g. auditing an on-disk `.bsrc` file
    // against a pinned Merkle root), recompute the zero-allocation full-file Merkle root across
    // all N pages so tampering in non-target pages is detected with 100% certainty.
    if ctx.full_source_audit {
        let actual_full_root = compute_bsrc_merkle_root(source_bytes);
        if actual_full_root != hdr.bsrc_merkle_root {
            return BproofVerifyReport::fail(start, 0, BproofRejectReason::RootMismatch);
        }
    }

    let mut leaf_cache = LeafPageCache::new();
    let mut sib_offset = 0usize;
    for (span_idx, sp) in cert.spans.iter().enumerate() {
        if let Err(rep) =
            validate_span_metadata(start, span_idx, sp, hdr, effective_min_tier, ctx)
        {
            return rep;
        }

        let Ok((first_page, page_count)) = touched_page_range(
            sp.byte_start as usize,
            sp.byte_len as usize,
            source_bytes.len(),
        ) else {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::SpanOutOfBounds {
                    fact_id: sp.fact_id,
                    byte_start: sp.byte_start,
                    byte_len: sp.byte_len,
                    source_len: source_bytes.len(),
                },
            );
        };

        let sib_end = sib_offset + (sp.sibling_count as usize);
        let sib_slice = &cert.sibling_hashes[sib_offset..sib_end];
        sib_offset = sib_end;

        if !verify_page_range_siblings_cached(
            source_bytes,
            first_page,
            page_count,
            hdr.bsrc_num_pages,
            sib_slice,
            &hdr.bsrc_merkle_root,
            &mut leaf_cache,
        ) {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::MerkleProofFailed {
                    fact_id: sp.fact_id,
                    span_index: span_idx,
                },
            );
        }
    }

    BproofVerifyReport::ok(start, cert.spans.len())
}

/// Full-file `O(N)` `.bsrc` audit wrapper: identical to [`verify_bproof_offline`] with
/// `ctx.full_source_audit = true`, verifying every 4,096-byte page of `source_bytes` (including
/// unproved non-target pages) against the certificate / pinned Merkle root in addition to all
/// span inclusion proofs, engine fact-span bindings, tombstones, and policy attributes.
pub fn verify_bproof_full_source(
    cert: &BproofCertificate,
    source_bytes: &[u8],
    ctx: &BproofVerifyContext<'_>,
) -> BproofVerifyReport {
    let mut full_ctx = ctx.clone();
    full_ctx.full_source_audit = true;
    verify_bproof_offline(cert, source_bytes, &full_ctx)
}

/// Light-client $O(k \log N)$ offline verifier authenticating only the proved 4,096-byte
/// `excerpt_pages` (`&[(page_idx, page_bytes)]`) + Merkle sibling hashes against a pinned
/// `expected_merkle_root` (or `expected_commitment_digest`) without downloading untouched pages.
pub fn verify_bproof_excerpt_pages(
    cert: &BproofCertificate,
    excerpt_pages: &[(u32, &[u8])],
    ctx: &BproofVerifyContext<'_>,
) -> BproofVerifyReport {
    let start = Instant::now();
    let hdr = &cert.header;

    let effective_min_tier = match validate_common_header_and_policy(start, cert, ctx) {
        Ok(t) => t,
        Err(rep) => return rep,
    };

    if hdr.bsrc_num_pages == 0 {
        return BproofVerifyReport::fail(
            start,
            0,
            BproofRejectReason::InvalidPageCount {
                cert_pages: 0,
                actual_pages: 0,
            },
        );
    }

    let mut page_hash_map: HashMap<u32, ([u8; 32], usize)> =
        HashMap::with_capacity(excerpt_pages.len());
    for &(p_idx, p_bytes) in excerpt_pages {
        if p_idx >= hdr.bsrc_num_pages || p_bytes.len() > BPROOF_PAGE_SIZE {
            return BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::InvalidPageCount {
                    cert_pages: hdr.bsrc_num_pages,
                    actual_pages: p_idx.saturating_add(1),
                },
            );
        }
        // Non-terminal pages in a multi-page `.bsrc` must be full 4,096-byte blocks.
        if p_idx + 1 < hdr.bsrc_num_pages && p_bytes.len() != BPROOF_PAGE_SIZE {
            return BproofVerifyReport::fail(
                start,
                0,
                BproofRejectReason::InvalidPageCount {
                    cert_pages: hdr.bsrc_num_pages,
                    actual_pages: p_idx.saturating_add(1),
                },
            );
        }
        let h = hash_bsrc_leaf_page(p_idx, p_bytes);
        if let Some(&(prev_h, prev_len)) = page_hash_map.get(&p_idx) {
            if prev_h != h || prev_len != p_bytes.len() {
                return BproofVerifyReport::fail(
                    start,
                    0,
                    BproofRejectReason::MerkleProofFailed {
                        fact_id: 0,
                        span_index: 0,
                    },
                );
            }
        } else {
            page_hash_map.insert(p_idx, (h, p_bytes.len()));
        }
    }

    let mut sib_offset = 0usize;
    for (span_idx, sp) in cert.spans.iter().enumerate() {
        if let Err(rep) =
            validate_span_metadata(start, span_idx, sp, hdr, effective_min_tier, ctx)
        {
            return rep;
        }

        let Some(end_byte) = (sp.byte_start as usize).checked_add(sp.byte_len as usize) else {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::SpanOutOfBounds {
                    fact_id: sp.fact_id,
                    byte_start: sp.byte_start,
                    byte_len: sp.byte_len,
                    source_len: (hdr.bsrc_num_pages as usize) * BPROOF_PAGE_SIZE,
                },
            );
        };
        let first_page = (sp.byte_start as usize) / BPROOF_PAGE_SIZE;
        let last_page = (end_byte - 1) / BPROOF_PAGE_SIZE;
        let Ok(first_p32) = u32::try_from(first_page) else {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::SpanOutOfBounds {
                    fact_id: sp.fact_id,
                    byte_start: sp.byte_start,
                    byte_len: sp.byte_len,
                    source_len: (hdr.bsrc_num_pages as usize) * BPROOF_PAGE_SIZE,
                },
            );
        };
        let Ok(last_p32) = u32::try_from(last_page) else {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::SpanOutOfBounds {
                    fact_id: sp.fact_id,
                    byte_start: sp.byte_start,
                    byte_len: sp.byte_len,
                    source_len: (hdr.bsrc_num_pages as usize) * BPROOF_PAGE_SIZE,
                },
            );
        };
        if last_p32 >= hdr.bsrc_num_pages {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::SpanOutOfBounds {
                    fact_id: sp.fact_id,
                    byte_start: sp.byte_start,
                    byte_len: sp.byte_len,
                    source_len: (hdr.bsrc_num_pages as usize) * BPROOF_PAGE_SIZE,
                },
            );
        }

        let page_count = last_p32 - first_p32 + 1;
        let sib_end = sib_offset + (sp.sibling_count as usize);
        let sib_slice = &cert.sibling_hashes[sib_offset..sib_end];
        sib_offset = sib_end;

        let ok = if page_count == 1 {
            let Some(&(leaf_h, leaf_len)) = page_hash_map.get(&first_p32) else {
                return BproofVerifyReport::fail(
                    start,
                    span_idx,
                    BproofRejectReason::MissingExcerptPage {
                        fact_id: sp.fact_id,
                        page_idx: first_p32,
                    },
                );
            };
            let page_base = (first_p32 as usize) * BPROOF_PAGE_SIZE;
            if end_byte > page_base + leaf_len {
                return BproofVerifyReport::fail(
                    start,
                    span_idx,
                    BproofRejectReason::SpanOutOfBounds {
                        fact_id: sp.fact_id,
                        byte_start: sp.byte_start,
                        byte_len: sp.byte_len,
                        source_len: page_base + leaf_len,
                    },
                );
            }
            fold_single_page_siblings(
                leaf_h,
                first_p32,
                hdr.bsrc_num_pages,
                sib_slice,
                &hdr.bsrc_merkle_root,
            )
        } else {
            let mut active = Vec::with_capacity(page_count as usize);
            for p in first_p32..=last_p32 {
                let Some(&(leaf_h, leaf_len)) = page_hash_map.get(&p) else {
                    return BproofVerifyReport::fail(
                        start,
                        span_idx,
                        BproofRejectReason::MissingExcerptPage {
                            fact_id: sp.fact_id,
                            page_idx: p,
                        },
                    );
                };
                if p == last_p32 {
                    let page_base = (p as usize) * BPROOF_PAGE_SIZE;
                    if end_byte > page_base + leaf_len {
                        return BproofVerifyReport::fail(
                            start,
                            span_idx,
                            BproofRejectReason::SpanOutOfBounds {
                                fact_id: sp.fact_id,
                                byte_start: sp.byte_start,
                                byte_len: sp.byte_len,
                                source_len: page_base + leaf_len,
                            },
                        );
                    }
                }
                active.push((p, leaf_h));
            }
            fold_multi_page_siblings(active, hdr.bsrc_num_pages, sib_slice, &hdr.bsrc_merkle_root)
        };

        if !ok {
            return BproofVerifyReport::fail(
                start,
                span_idx,
                BproofRejectReason::MerkleProofFailed {
                    fact_id: sp.fact_id,
                    span_index: span_idx,
                },
            );
        }
    }

    BproofVerifyReport::ok(start, cert.spans.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shani_matches_scalar_across_multi_block_payloads() {
        let mut payload = vec![0u8; 4096];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(17) & 0xFF) as u8;
        }
        let mut st_scalar = H256_INIT;
        for chunk in payload.chunks_exact(64) {
            let blk: &[u8; 64] = chunk.try_into().unwrap();
            compress256_scalar(&mut st_scalar, blk);
        }
        let mut st_dispatch = H256_INIT;
        compress256_blocks(&mut st_dispatch, &payload);
        assert_eq!(st_dispatch, st_scalar, "SHA-NI multi-block state must match scalar bit-for-bit");
    }

    #[test]
    fn fips_180_4_nist_test_vectors() {
        assert_eq!(
            hex_encode_32(&hash256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode_32(&hash256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode_32(&hash256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn streaming_merkle_root_matches_full_tree_across_all_odd_and_even_page_counts() {
        assert_eq!(
            compute_bsrc_merkle_root(b""),
            BsrcMerkleTree::build(b"").root()
        );
        for pages in 1..=33usize {
            let len = (pages - 1) * BPROOF_PAGE_SIZE + ((pages * 137) % BPROOF_PAGE_SIZE).max(1);
            let buf: Vec<u8> = (0..len).map(|i| ((i * 29 + pages) & 0xff) as u8).collect();
            assert_eq!(
                compute_bsrc_merkle_root(&buf),
                BsrcMerkleTree::build(&buf).root(),
                "streaming root mismatch for {pages} pages ({len} bytes)"
            );
        }
    }

    #[test]
    fn header_and_span_sizes_and_wire_roundtrip() {
        assert_eq!(std::mem::size_of::<BproofHeader>(), 64);
        assert_eq!(std::mem::size_of::<BproofSpanDescriptor>(), 16);

        let src = vec![b'A'; 9000];
        let tree = BsrcMerkleTree::build(&src);
        assert_eq!(tree.num_pages(), 3);

        let cert = BproofCertificate::issue(
            &tree,
            BproofIssueParams::default(),
            &[BproofSpanInput {
                fact_id: 42,
                byte_start: 4080,
                byte_len: 40,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            }],
        )
        .unwrap();

        let bytes = cert.to_bytes();
        let decoded = BproofCertificate::from_bytes(&bytes).unwrap();
        assert_eq!(cert, decoded);

        let rep = verify_bproof_offline(&decoded, &src, &BproofVerifyContext::default());
        assert!(rep.valid);
        assert_eq!(rep.verified_spans, 1);
    }
}
