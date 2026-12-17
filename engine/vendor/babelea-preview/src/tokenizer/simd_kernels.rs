//! Hardware-adaptive bit-parallel SIMD kernels for Babelea Sigma Phase 8B (#37):
//! 1. [`rank_popcnt_64b`], [`rank_bit_512`], & [`batch_rank_popcnt_64b`] — Wavelet Matrix 64-byte
//!    cache-line bitplane popcount rank evaluation.
//! 2. [`batch_bloom40_marginal_gains`] — Parallel 4–8 wide 40-bit submodular Bloom filter marginal
//!    coverage evaluation (`popcnt(candidate_bloom40 & uncovered_mask40)`).
//! 3. [`gallop_skip_u32`] — SIMD-accelerated exponential galloping + vector-leaf lower-bound search
//!    for Block-Max WAND posting skip lists.
//!
//! Compile-time and runtime dispatch targets:
//! - `x86_64` runtime `is_x86_feature_detected!("avx2")` 256-bit AVX2 kernels
//! - `aarch64` 128-bit ARM NEON kernels
//! - `wasm32` (`target_feature = "simd128"`) 128-bit WebAssembly SIMD kernels
//! - Portable bit-exact scalar reference kernels on all targets (also exposed publicly for parity testing).

/// Mask retaining the lower 40 bits used by `FactMetaV2::content_bloom40()`.
pub const BLOOM40_MASK: u64 = (1u64 << 40) - 1;

/// Identifies the active hardware SIMD backend selected on the current host/target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdBackend {
    Avx2,
    Neon,
    WasmSimd128,
    Scalar,
}

/// Report which SIMD backend is dispatched at runtime on the current CPU/target.
#[inline]
pub fn active_simd_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return SimdBackend::Avx2;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return SimdBackend::Neon;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return SimdBackend::WasmSimd128;
    }
    #[allow(unreachable_code)]
    SimdBackend::Scalar
}

/// 128-byte sliding prefix mask (`0..64` = `0xFF`, `64..128` = `0x00`) enabling branchless
/// 64-byte SIMD prefix masking at offset `64 - limit` for any `limit` in `0..=64`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
static PREFIX_MASK_128: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0usize;
    while i < 64 {
        t[i] = 0xFF;
        i += 1;
    }
    t
};

// ============================================================================
// 1. Wavelet Matrix 64-Byte Block Popcount & Batch Bitplane Rank Kernels
// ============================================================================

/// Portable scalar reference for [`rank_popcnt_64b`].
#[inline]
pub fn rank_popcnt_64b_scalar(block: &[u8; 64], byte_limit: usize) -> u32 {
    let limit = byte_limit.min(64);
    let mut sum = 0u32;
    let full_words = limit >> 3;
    let mut i = 0usize;
    while i < full_words {
        let off = i << 3;
        let w = u64::from_le_bytes([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
            block[off + 4],
            block[off + 5],
            block[off + 6],
            block[off + 7],
        ]);
        sum += w.count_ones();
        i += 1;
    }
    let mut b = full_words << 3;
    while b < limit {
        sum += block[b].count_ones();
        b += 1;
    }
    sum
}

/// Count set `1` bits in `&block[..byte_limit.min(64)]` using hardware-adaptive SIMD popcount.
#[inline]
pub fn rank_popcnt_64b(block: &[u8; 64], byte_limit: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
            return unsafe { x86_avx2::rank_popcnt_64b_avx2(block, byte_limit) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` target feature is statically enabled on aarch64.
        return unsafe { arm_neon::rank_popcnt_64b_neon(block, byte_limit) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm_simd128::rank_popcnt_64b_wasm128(block, byte_limit);
    }
    #[allow(unreachable_code)]
    rank_popcnt_64b_scalar(block, byte_limit)
}

/// Portable scalar reference for bit-exact prefix rank (`0..=512` bits, LSB-first within each byte).
#[inline]
pub fn rank_bit_512_scalar(block: &[u8; 64], bit_limit: usize) -> u32 {
    let clamped = bit_limit.min(512);
    let byte_limit = clamped >> 3;
    let rem_bits = clamped & 7;
    let mut total = rank_popcnt_64b_scalar(block, byte_limit);
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        total += (block[byte_limit] & mask).count_ones();
    }
    total
}

/// Count set `1` bits in the first `bit_limit.min(512)` bits (LSB-first per byte) of a 64B Wavelet block.
#[inline]
pub fn rank_bit_512(block: &[u8; 64], bit_limit: usize) -> u32 {
    let clamped = bit_limit.min(512);
    let byte_limit = clamped >> 3;
    let rem_bits = clamped & 7;
    let mut total = rank_popcnt_64b(block, byte_limit);
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        total += (block[byte_limit] & mask).count_ones();
    }
    total
}

/// Portable scalar reference for batch Wavelet Matrix bitplane 64B rank evaluation.
pub fn batch_rank_popcnt_64b_scalar(
    blocks: &[[u8; 64]],
    byte_limits: &[usize],
    out_ranks: &mut [u32],
) {
    let n = blocks.len().min(byte_limits.len()).min(out_ranks.len());
    for i in 0..n {
        out_ranks[i] = rank_popcnt_64b_scalar(&blocks[i], byte_limits[i]);
    }
}

/// Evaluate `rank_popcnt_64b` across a batch of Wavelet Matrix bitplane blocks in a single pass.
pub fn batch_rank_popcnt_64b(blocks: &[[u8; 64]], byte_limits: &[usize], out_ranks: &mut [u32]) {
    let n = blocks.len().min(byte_limits.len()).min(out_ranks.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
            unsafe {
                x86_avx2::batch_rank_popcnt_64b_avx2(
                    &blocks[..n],
                    &byte_limits[..n],
                    &mut out_ranks[..n],
                );
            }
            return;
        }
    }
    for i in 0..n {
        out_ranks[i] = rank_popcnt_64b(&blocks[i], byte_limits[i]);
    }
}

// ============================================================================
// 2. Parallel 40-Bit Bloom Marginal Gain Sweep Kernel
// ============================================================================

/// Portable scalar reference for [`batch_bloom40_marginal_gains`].
#[inline]
pub fn batch_bloom40_marginal_gains_scalar(
    uncovered_mask40: u64,
    candidates_bloom40: &[u64],
    out_counts: &mut [u8],
) {
    let mask = uncovered_mask40 & BLOOM40_MASK;
    let n = candidates_bloom40.len().min(out_counts.len());
    for i in 0..n {
        out_counts[i] = (candidates_bloom40[i] & mask).count_ones() as u8;
    }
}

/// Compute `popcnt(candidates_bloom40[i] & (uncovered_mask40 & BLOOM40_MASK))` for 4–8 candidates
/// in parallel using hardware SIMD nibble-LUT + horizontal `sad` / pairwise reductions.
#[inline]
pub fn batch_bloom40_marginal_gains(
    uncovered_mask40: u64,
    candidates_bloom40: &[u64],
    out_counts: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
            unsafe {
                x86_avx2::batch_bloom40_marginal_gains_avx2(
                    uncovered_mask40,
                    candidates_bloom40,
                    out_counts,
                );
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` target feature is statically enabled on aarch64.
        unsafe {
            arm_neon::batch_bloom40_marginal_gains_neon(
                uncovered_mask40,
                candidates_bloom40,
                out_counts,
            );
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm_simd128::batch_bloom40_marginal_gains_wasm128(
            uncovered_mask40,
            candidates_bloom40,
            out_counts,
        );
        return;
    }
    #[allow(unreachable_code)]
    batch_bloom40_marginal_gains_scalar(uncovered_mask40, candidates_bloom40, out_counts);
}

// ============================================================================
// 3. SIMD-Accelerated Galloping Search for WAND Posting Skip Lists
// ============================================================================

/// Portable scalar reference for [`gallop_skip_u32`]: returns the first index `idx` in
/// `0..=sorted_doc_ids.len()` where `sorted_doc_ids[idx] >= target`.
#[inline]
pub fn gallop_skip_u32_scalar(sorted_doc_ids: &[u32], target: u32) -> usize {
    let len = sorted_doc_ids.len();
    if len == 0 || sorted_doc_ids[0] >= target {
        return 0;
    }
    let mut prev = 0usize;
    let mut step = 1usize;
    let mut hi = 1usize;
    while hi < len && sorted_doc_ids[hi] < target {
        prev = hi;
        step = step.saturating_mul(2);
        hi = prev.saturating_add(step);
    }
    let mut lo = prev + 1;
    let mut right = hi.min(len);
    while lo < right {
        let mid = lo + (right - lo) / 2;
        if sorted_doc_ids[mid] < target {
            lo = mid + 1;
        } else {
            right = mid;
        }
    }
    lo
}

/// SIMD-accelerated exponential galloping lower-bound search over sorted `u32` posting/block IDs.
/// Returns the first index `idx` in `0..=sorted_doc_ids.len()` where `sorted_doc_ids[idx] >= target`.
#[inline]
pub fn gallop_skip_u32(sorted_doc_ids: &[u32], target: u32) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Guarded by runtime `is_x86_feature_detected!("avx2")`.
            return unsafe { x86_avx2::gallop_skip_u32_avx2(sorted_doc_ids, target) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` target feature is statically enabled on aarch64.
        return unsafe { arm_neon::gallop_skip_u32_neon(sorted_doc_ids, target) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm_simd128::gallop_skip_u32_wasm128(sorted_doc_ids, target);
    }
    #[allow(unreachable_code)]
    gallop_skip_u32_scalar(sorted_doc_ids, target)
}

// ============================================================================
// Architecture Backend: x86_64 AVX2 (256-bit)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_avx2 {
    use super::{BLOOM40_MASK, PREFIX_MASK_128};
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn nibble_lut() -> __m256i {
        _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // low 128-bit lane
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // high 128-bit lane
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn popcnt_epi8(v: __m256i, lut: __m256i, low_mask: __m256i) -> __m256i {
        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rank_popcnt_64b_avx2(block: &[u8; 64], byte_limit: usize) -> u32 {
        let limit = byte_limit.min(64);
        if limit == 0 {
            return 0;
        }
        let m_ptr = PREFIX_MASK_128.as_ptr().add(64 - limit);
        let mask0 = _mm256_loadu_si256(m_ptr.cast::<__m256i>());
        let mask1 = _mm256_loadu_si256(m_ptr.add(32).cast::<__m256i>());

        let b_ptr = block.as_ptr();
        let v0 = _mm256_and_si256(_mm256_loadu_si256(b_ptr.cast::<__m256i>()), mask0);
        let v1 = _mm256_and_si256(_mm256_loadu_si256(b_ptr.add(32).cast::<__m256i>()), mask1);

        let lut = nibble_lut();
        let low_mask = _mm256_set1_epi8(0x0f);
        let cnt0 = popcnt_epi8(v0, lut, low_mask);
        let cnt1 = popcnt_epi8(v1, lut, low_mask);
        let combined = _mm256_add_epi8(cnt0, cnt1);
        let sad = _mm256_sad_epu8(combined, _mm256_setzero_si256());

        (_mm256_extract_epi64::<0>(sad)
            + _mm256_extract_epi64::<1>(sad)
            + _mm256_extract_epi64::<2>(sad)
            + _mm256_extract_epi64::<3>(sad)) as u32
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn batch_rank_popcnt_64b_avx2(
        blocks: &[[u8; 64]],
        byte_limits: &[usize],
        out_ranks: &mut [u32],
    ) {
        let lut = nibble_lut();
        let low_mask = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();
        let n = blocks.len();
        for i in 0..n {
            let limit = byte_limits[i].min(64);
            if limit == 0 {
                out_ranks[i] = 0;
                continue;
            }
            let m_ptr = PREFIX_MASK_128.as_ptr().add(64 - limit);
            let mask0 = _mm256_loadu_si256(m_ptr.cast::<__m256i>());
            let mask1 = _mm256_loadu_si256(m_ptr.add(32).cast::<__m256i>());
            let b_ptr = blocks[i].as_ptr();
            let v0 = _mm256_and_si256(_mm256_loadu_si256(b_ptr.cast::<__m256i>()), mask0);
            let v1 = _mm256_and_si256(_mm256_loadu_si256(b_ptr.add(32).cast::<__m256i>()), mask1);
            let combined = _mm256_add_epi8(
                popcnt_epi8(v0, lut, low_mask),
                popcnt_epi8(v1, lut, low_mask),
            );
            let sad = _mm256_sad_epu8(combined, zero);
            out_ranks[i] = (_mm256_extract_epi64::<0>(sad)
                + _mm256_extract_epi64::<1>(sad)
                + _mm256_extract_epi64::<2>(sad)
                + _mm256_extract_epi64::<3>(sad)) as u32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn batch_bloom40_marginal_gains_avx2(
        uncovered_mask40: u64,
        candidates_bloom40: &[u64],
        out_counts: &mut [u8],
    ) {
        let mask40 = uncovered_mask40 & BLOOM40_MASK;
        let n = candidates_bloom40.len().min(out_counts.len());
        let v_mask = _mm256_set1_epi64x(mask40 as i64);
        let lut = nibble_lut();
        let low_mask = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();

        let c_ptr = candidates_bloom40.as_ptr();
        let mut i = 0usize;

        // Unrolled 8-wide 40-bit Bloom marginal gain sweep (2x 256-bit AVX2 vectors = 8x u64)
        while i + 8 <= n {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(c_ptr.add(i).cast::<__m256i>()), v_mask);
            let v1 = _mm256_and_si256(
                _mm256_loadu_si256(c_ptr.add(i + 4).cast::<__m256i>()),
                v_mask,
            );
            let sad0 = _mm256_sad_epu8(popcnt_epi8(v0, lut, low_mask), zero);
            let sad1 = _mm256_sad_epu8(popcnt_epi8(v1, lut, low_mask), zero);

            out_counts[i] = _mm256_extract_epi64::<0>(sad0) as u8;
            out_counts[i + 1] = _mm256_extract_epi64::<1>(sad0) as u8;
            out_counts[i + 2] = _mm256_extract_epi64::<2>(sad0) as u8;
            out_counts[i + 3] = _mm256_extract_epi64::<3>(sad0) as u8;
            out_counts[i + 4] = _mm256_extract_epi64::<0>(sad1) as u8;
            out_counts[i + 5] = _mm256_extract_epi64::<1>(sad1) as u8;
            out_counts[i + 6] = _mm256_extract_epi64::<2>(sad1) as u8;
            out_counts[i + 7] = _mm256_extract_epi64::<3>(sad1) as u8;
            i += 8;
        }

        // 4-wide tail vector
        if i + 4 <= n {
            let v0 = _mm256_and_si256(_mm256_loadu_si256(c_ptr.add(i).cast::<__m256i>()), v_mask);
            let sad0 = _mm256_sad_epu8(popcnt_epi8(v0, lut, low_mask), zero);
            out_counts[i] = _mm256_extract_epi64::<0>(sad0) as u8;
            out_counts[i + 1] = _mm256_extract_epi64::<1>(sad0) as u8;
            out_counts[i + 2] = _mm256_extract_epi64::<2>(sad0) as u8;
            out_counts[i + 3] = _mm256_extract_epi64::<3>(sad0) as u8;
            i += 4;
        }

        // Scalar tail (0..=3 elements)
        while i < n {
            out_counts[i] = (candidates_bloom40[i] & mask40).count_ones() as u8;
            i += 1;
        }
    }

    /// Return the 8-bit mask of lanes in `ptr[0..8]` that are strictly `< target` (unsigned `u32`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lt_mask8_u32(ptr: *const u32, v_target_biased: __m256i, bias: __m256i) -> u32 {
        let v = _mm256_xor_si256(_mm256_loadu_si256(ptr.cast::<__m256i>()), bias);
        let cmp = _mm256_cmpgt_epi32(v_target_biased, v);
        _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gallop_skip_u32_avx2(sorted_doc_ids: &[u32], target: u32) -> usize {
        let len = sorted_doc_ids.len();
        if len == 0 || sorted_doc_ids[0] >= target {
            return 0;
        }
        let bias = _mm256_set1_epi32(i32::MIN);
        let v_target = _mm256_set1_epi32((target ^ 0x8000_0000) as i32);
        let base_ptr = sorted_doc_ids.as_ptr();

        // Fast-path 16-element SIMD front probe covering short WAND advances in O(1)
        if len >= 8 {
            let m0 = lt_mask8_u32(base_ptr, v_target, bias);
            if m0 != 0xFF {
                return m0.trailing_ones() as usize;
            }
            if len >= 16 {
                let m1 = lt_mask8_u32(base_ptr.add(8), v_target, bias);
                if m1 != 0xFF {
                    return 8 + m1.trailing_ones() as usize;
                }
            } else {
                let mut idx = 8usize;
                while idx < len && sorted_doc_ids[idx] < target {
                    idx += 1;
                }
                return idx;
            }
        } else {
            let mut idx = 1usize;
            while idx < len && sorted_doc_ids[idx] < target {
                idx += 1;
            }
            return idx;
        }

        // Exponential galloping bracket starting past index 15
        let mut prev = 15usize;
        let mut step = 16usize;
        let mut hi = prev + step;
        while hi < len && sorted_doc_ids[hi] < target {
            prev = hi;
            step = step.saturating_mul(2);
            hi = prev.saturating_add(step);
        }

        // Binary search narrowing down to <= 32 elements, then 8-wide AVX2 leaf sweep
        let mut lo = prev + 1;
        let mut right = hi.min(len);
        while right - lo > 32 {
            let mid = lo + (right - lo) / 2;
            if sorted_doc_ids[mid] < target {
                lo = mid + 1;
            } else {
                right = mid;
            }
        }

        while lo + 8 <= right {
            let m = lt_mask8_u32(base_ptr.add(lo), v_target, bias);
            if m != 0xFF {
                return lo + m.trailing_ones() as usize;
            }
            lo += 8;
        }
        while lo < right && sorted_doc_ids[lo] < target {
            lo += 1;
        }
        lo
    }
}

// ============================================================================
// Architecture Backend: aarch64 ARM NEON (128-bit)
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod arm_neon {
    use super::{BLOOM40_MASK, PREFIX_MASK_128};
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rank_popcnt_64b_neon(block: &[u8; 64], byte_limit: usize) -> u32 {
        let limit = byte_limit.min(64);
        if limit == 0 {
            return 0;
        }
        let m_ptr = PREFIX_MASK_128.as_ptr().add(64 - limit);
        let b_ptr = block.as_ptr();

        let v0 = vandq_u8(vld1q_u8(b_ptr), vld1q_u8(m_ptr));
        let v1 = vandq_u8(vld1q_u8(b_ptr.add(16)), vld1q_u8(m_ptr.add(16)));
        let v2 = vandq_u8(vld1q_u8(b_ptr.add(32)), vld1q_u8(m_ptr.add(32)));
        let v3 = vandq_u8(vld1q_u8(b_ptr.add(48)), vld1q_u8(m_ptr.add(48)));

        let s01 = vaddq_u8(vcntq_u8(v0), vcntq_u8(v1));
        let s23 = vaddq_u8(vcntq_u8(v2), vcntq_u8(v3));
        let total = vaddq_u8(s01, s23);
        vaddlvq_u8(total) as u32
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn batch_bloom40_marginal_gains_neon(
        uncovered_mask40: u64,
        candidates_bloom40: &[u64],
        out_counts: &mut [u8],
    ) {
        let mask40 = uncovered_mask40 & BLOOM40_MASK;
        let n = candidates_bloom40.len().min(out_counts.len());
        let v_mask = vdupq_n_u64(mask40);
        let c_ptr = candidates_bloom40.as_ptr();
        let mut i = 0usize;

        while i + 4 <= n {
            let a = vandq_u64(vld1q_u64(c_ptr.add(i)), v_mask);
            let b = vandq_u64(vld1q_u64(c_ptr.add(i + 2)), v_mask);
            let pa = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(a)))));
            let pb = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(b)))));

            out_counts[i] = vgetq_lane_u64::<0>(pa) as u8;
            out_counts[i + 1] = vgetq_lane_u64::<1>(pa) as u8;
            out_counts[i + 2] = vgetq_lane_u64::<0>(pb) as u8;
            out_counts[i + 3] = vgetq_lane_u64::<1>(pb) as u8;
            i += 4;
        }
        while i < n {
            out_counts[i] = (candidates_bloom40[i] & mask40).count_ones() as u8;
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn gallop_skip_u32_neon(sorted_doc_ids: &[u32], target: u32) -> usize {
        let len = sorted_doc_ids.len();
        if len == 0 || sorted_doc_ids[0] >= target {
            return 0;
        }
        let v_target = vdupq_n_u32(target);
        let ptr = sorted_doc_ids.as_ptr();

        let mut prev = 0usize;
        let mut step = 1usize;
        let mut hi = 1usize;
        while hi < len && sorted_doc_ids[hi] < target {
            prev = hi;
            step = step.saturating_mul(2);
            hi = prev.saturating_add(step);
        }
        let mut lo = prev + 1;
        let mut right = hi.min(len);
        while right - lo > 16 {
            let mid = lo + (right - lo) / 2;
            if sorted_doc_ids[mid] < target {
                lo = mid + 1;
            } else {
                right = mid;
            }
        }
        while lo + 4 <= right {
            let v = vld1q_u32(ptr.add(lo));
            let lt = vcltq_u32(v, v_target);
            // Each true lane is 0xFFFF_FFFF (-1 in i32); horizontal sum of 0/1 flags gives count < target
            let count = (vgetq_lane_u32::<0>(lt) & 1)
                + (vgetq_lane_u32::<1>(lt) & 1)
                + (vgetq_lane_u32::<2>(lt) & 1)
                + (vgetq_lane_u32::<3>(lt) & 1);
            if count < 4 {
                return lo + (count as usize);
            }
            lo += 4;
        }
        while lo < right && sorted_doc_ids[lo] < target {
            lo += 1;
        }
        lo
    }
}

// ============================================================================
// Architecture Backend: wasm32 SIMD128 (128-bit)
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd128 {
    use super::{BLOOM40_MASK, PREFIX_MASK_128};
    use core::arch::wasm32::*;

    #[inline]
    pub(super) fn rank_popcnt_64b_wasm128(block: &[u8; 64], byte_limit: usize) -> u32 {
        let limit = byte_limit.min(64);
        if limit == 0 {
            return 0;
        }
        // SAFETY: `limit` in `1..=64` guarantees `64 - limit` + 64 <= 128 in `PREFIX_MASK_128`
        // and `block` is `[u8; 64]`.
        unsafe {
            let m_ptr = PREFIX_MASK_128.as_ptr().add(64 - limit);
            let b_ptr = block.as_ptr();

            let v0 = v128_and(v128_load(b_ptr.cast::<v128>()), v128_load(m_ptr.cast::<v128>()));
            let v1 = v128_and(
                v128_load(b_ptr.add(16).cast::<v128>()),
                v128_load(m_ptr.add(16).cast::<v128>()),
            );
            let v2 = v128_and(
                v128_load(b_ptr.add(32).cast::<v128>()),
                v128_load(m_ptr.add(32).cast::<v128>()),
            );
            let v3 = v128_and(
                v128_load(b_ptr.add(48).cast::<v128>()),
                v128_load(m_ptr.add(48).cast::<v128>()),
            );

            let s01 = u8x16_add(i8x16_popcnt(v0), i8x16_popcnt(v1));
            let s23 = u8x16_add(i8x16_popcnt(v2), i8x16_popcnt(v3));
            let sum16 = u16x8_extadd_pairwise_u8x16(u8x16_add(s01, s23));
            let sum32 = u32x4_extadd_pairwise_u16x8(sum16);
            u32x4_extract_lane::<0>(sum32)
                + u32x4_extract_lane::<1>(sum32)
                + u32x4_extract_lane::<2>(sum32)
                + u32x4_extract_lane::<3>(sum32)
        }
    }

    #[inline]
    pub(super) fn batch_bloom40_marginal_gains_wasm128(
        uncovered_mask40: u64,
        candidates_bloom40: &[u64],
        out_counts: &mut [u8],
    ) {
        let mask40 = uncovered_mask40 & BLOOM40_MASK;
        let n = candidates_bloom40.len().min(out_counts.len());
        let v_mask = u64x2_splat(mask40);
        let c_ptr = candidates_bloom40.as_ptr();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= candidates_bloom40.len()` bounds both 128-bit unaligned loads.
            unsafe {
                let a = v128_and(v128_load(c_ptr.add(i).cast::<v128>()), v_mask);
                let b = v128_and(v128_load(c_ptr.add(i + 2).cast::<v128>()), v_mask);

                let pa = u64x2_extadd_pairwise_u32x4(u32x4_extadd_pairwise_u16x8(
                    u16x8_extadd_pairwise_u8x16(i8x16_popcnt(a)),
                ));
                let pb = u64x2_extadd_pairwise_u32x4(u32x4_extadd_pairwise_u16x8(
                    u16x8_extadd_pairwise_u8x16(i8x16_popcnt(b)),
                ));

                out_counts[i] = u64x2_extract_lane::<0>(pa) as u8;
                out_counts[i + 1] = u64x2_extract_lane::<1>(pa) as u8;
                out_counts[i + 2] = u64x2_extract_lane::<0>(pb) as u8;
                out_counts[i + 3] = u64x2_extract_lane::<1>(pb) as u8;
            }
            i += 4;
        }
        while i < n {
            out_counts[i] = (candidates_bloom40[i] & mask40).count_ones() as u8;
            i += 1;
        }
    }

    #[inline]
    pub(super) fn gallop_skip_u32_wasm128(sorted_doc_ids: &[u32], target: u32) -> usize {
        let len = sorted_doc_ids.len();
        if len == 0 || sorted_doc_ids[0] >= target {
            return 0;
        }
        let v_target = u32x4_splat(target);
        let ptr = sorted_doc_ids.as_ptr();

        let mut prev = 0usize;
        let mut step = 1usize;
        let mut hi = 1usize;
        while hi < len && sorted_doc_ids[hi] < target {
            prev = hi;
            step = step.saturating_mul(2);
            hi = prev.saturating_add(step);
        }
        let mut lo = prev + 1;
        let mut right = hi.min(len);
        while right - lo > 16 {
            let mid = lo + (right - lo) / 2;
            if sorted_doc_ids[mid] < target {
                lo = mid + 1;
            } else {
                right = mid;
            }
        }
        while lo + 4 <= right {
            // SAFETY: `lo + 4 <= right <= len` bounds the 128-bit load.
            let mask = unsafe {
                let v = v128_load(ptr.add(lo).cast::<v128>());
                u32x4_bitmask(u32x4_lt(v, v_target)) as u32
            };
            if mask != 0x0F {
                return lo + mask.trailing_ones() as usize;
            }
            lo += 4;
        }
        while lo < right && sorted_doc_ids[lo] < target {
            lo += 1;
        }
        lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_simd_kernels_match_scalar_smoke() {
        let mut block = [0u8; 64];
        for (i, slot) in block.iter_mut().enumerate() {
            *slot = (i as u8).wrapping_mul(37) ^ 0xA5;
        }
        for lim in 0..=68 {
            assert_eq!(rank_popcnt_64b(&block, lim), rank_popcnt_64b_scalar(&block, lim));
        }
        for blim in 0..=520 {
            assert_eq!(rank_bit_512(&block, blim), rank_bit_512_scalar(&block, blim));
        }

        let cands: Vec<u64> = (0u64..37)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        let mut got = vec![0u8; cands.len()];
        let mut exp = vec![0u8; cands.len()];
        batch_bloom40_marginal_gains(0xFFFF_FFFF_FFFF_FFFF, &cands, &mut got);
        batch_bloom40_marginal_gains_scalar(0xFFFF_FFFF_FFFF_FFFF, &cands, &mut exp);
        assert_eq!(got, exp);
        assert!(got.iter().all(|&c| c <= 40));

        let sorted: Vec<u32> = (0u32..100).map(|i| i * 3 + 5).collect();
        for t in 0u32..315 {
            assert_eq!(
                gallop_skip_u32(&sorted, t),
                gallop_skip_u32_scalar(&sorted, t)
            );
        }
    }
}
