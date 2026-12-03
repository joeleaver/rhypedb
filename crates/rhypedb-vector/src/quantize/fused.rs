//! Fused decode + dot product: the allocation-free distance kernel.

#[cfg(target_arch = "x86_64")]
use super::linalg::{has_avx2_fma, hsum256};

/// `Σ_i centroids[idx_i] · rq[i]`, decoding `bits`-wide quantized indices
/// straight out of the packed byte stream — no intermediate `Vec`.
///
/// Dispatches to a runtime-detected AVX2 path (gather the centroids for 8 decoded
/// indices, then fused-multiply-add against `rq`) or a portable multiple-
/// accumulator scalar fallback. Both keep several accumulators in flight to break
/// the single-accumulator dependency chain, so they REASSOCIATE the sum — the
/// result differs from a strict position-ordered `.sum()` by a few ULPs. The
/// index *decode* stays exact (see [`decode8_indices`]); only the accumulation
/// order changes. This is the hottest function in HNSW search/build; recall is
/// verified preserved within HNSW run-to-run variance (e2e).
#[inline]
pub(super) fn mse_dot_fused(data: &[u8], bits: u8, centroids: &[f32], rq: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: gated on runtime AVX2+FMA. The decoded gather indices are
            // masked to `0..2^bits <= centroids.len()` so the gather is in-bounds,
            // and `rq` is read only within full 8-lane groups (`8*g + 8 <= dims`).
            return unsafe { mse_dot_avx2(data, bits, centroids, rq) };
        }
    }
    mse_dot_scalar(data, bits, centroids, rq)
}

/// Decode the 8 quantized indices of group `g` (logical positions `8g..8g+8`)
/// from the `bits` bytes holding them, MSB-first — matching [`bit_pack`]. Valid
/// only for full 8-index groups (`8·bits` bits = `bits` whole bytes, so groups
/// are byte-aligned). Every returned value is masked into `0..2^bits`, so it is
/// always a safe `centroids` index regardless of the input bytes.
///
/// [`bit_pack`]: super::bitpack::bit_pack
#[inline]
pub(super) fn decode8_indices(data: &[u8], bits: u8, g: usize) -> [i32; 8] {
    match bits {
        2 => {
            let b0 = data[2 * g];
            let b1 = data[2 * g + 1];
            [
                ((b0 >> 6) & 3) as i32,
                ((b0 >> 4) & 3) as i32,
                ((b0 >> 2) & 3) as i32,
                (b0 & 3) as i32,
                ((b1 >> 6) & 3) as i32,
                ((b1 >> 4) & 3) as i32,
                ((b1 >> 2) & 3) as i32,
                (b1 & 3) as i32,
            ]
        }
        3 => {
            let b0 = data[3 * g];
            let b1 = data[3 * g + 1];
            let b2 = data[3 * g + 2];
            [
                ((b0 >> 5) & 7) as i32,
                ((b0 >> 2) & 7) as i32,
                ((((b0 & 3) << 1) | (b1 >> 7)) & 7) as i32,
                ((b1 >> 4) & 7) as i32,
                ((b1 >> 1) & 7) as i32,
                ((((b1 & 1) << 2) | (b2 >> 6)) & 7) as i32,
                ((b2 >> 3) & 7) as i32,
                (b2 & 7) as i32,
            ]
        }
        4 => {
            let b0 = data[4 * g];
            let b1 = data[4 * g + 1];
            let b2 = data[4 * g + 2];
            let b3 = data[4 * g + 3];
            [
                (b0 >> 4) as i32,
                (b0 & 0xF) as i32,
                (b1 >> 4) as i32,
                (b1 & 0xF) as i32,
                (b2 >> 4) as i32,
                (b2 & 0xF) as i32,
                (b3 >> 4) as i32,
                (b3 & 0xF) as i32,
            ]
        }
        _ => unreachable!("TurboQuant bits must be 2, 3, or 4"),
    }
}

/// Portable multiple-accumulator `mse_dot`: decode 8 indices per group and FMA
/// them into 8 independent lanes (so the optimizer keeps several in flight), then
/// a bit-walked tail for the `< 8` remainder. Reassociated — see [`mse_dot_fused`].
fn mse_dot_scalar(data: &[u8], bits: u8, centroids: &[f32], rq: &[f32]) -> f32 {
    let dims = rq.len();
    let groups = dims / 8;
    let mut a = [0.0f32; 8];
    for g in 0..groups {
        let idx = decode8_indices(data, bits, g);
        let base = 8 * g;
        for l in 0..8 {
            a[l] += centroids[idx[l] as usize] * rq[base + l];
        }
    }
    let mut acc = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    let done = groups * 8;
    if done < dims {
        // Full groups consume `groups * bits` whole bytes, so the tail resumes on
        // a byte boundary and the bit-walker reads a clean sub-slice.
        acc += mse_dot_generic(&data[groups * bits as usize..], bits, centroids, &rq[done..]);
    }
    acc
}

/// AVX2+FMA `mse_dot`: the centroid codebook is tiny (`2^bits <= 16` entries), so
/// look it up with an in-register cross-lane permute (`permutevar8x32`) instead of
/// a memory gather — gather is microcoded and measured ~30% SLOWER here for a LUT
/// this small. Per group of 8: decode the indices, permute the codebook to get the
/// 8 centroids, then FMA against 8 `rq` values; two 256-bit accumulators in flight.
/// 4-bit needs both halves of the 16-entry codebook (two permutes blended on the
/// index's bit 3).
///
/// # Safety
/// Caller must ensure AVX2+FMA (see [`has_avx2_fma`]). All ops are register-only
/// except the `rq` loads, which stay within full 8-lane groups (`8*g + 8 <= dims`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mse_dot_avx2(data: &[u8], bits: u8, centroids: &[f32], rq: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let dims = rq.len();
    let groups = dims / 8;
    let rptr = rq.as_ptr();
    // Load the codebook into one (<=8 entries: 2-/3-bit) or two (16 entries:
    // 4-bit) registers via a zero-padded stack copy, so no out-of-bounds read of
    // the short `centroids` slice.
    let mut lut = [0.0f32; 16];
    lut[..centroids.len()].copy_from_slice(centroids);
    let four_bit = bits == 4;
    // SAFETY: see fn-level note. `lut` is a fixed 16-float array (two full
    // loadu_ps); the decoded-index array is 8×i32 = 32 bytes (one loadu_si256);
    // `rptr` loads stay within the full groups; permute/blend are register-only.
    unsafe {
        let lo = _mm256_loadu_ps(lut.as_ptr());
        let hi = _mm256_loadu_ps(lut.as_ptr().add(8));
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        // Permute the codebook by the (in-range) decoded indices in `iv`.
        let lookup = |iv: __m256i| -> __m256 {
            let clo = _mm256_permutevar8x32_ps(lo, iv);
            if four_bit {
                let chi = _mm256_permutevar8x32_ps(hi, iv); // permute masks index to &7
                // Select the high half where index bit 3 is set: shift bit 3 to the
                // sign bit and use it as the blend mask.
                let sel = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(iv));
                _mm256_blendv_ps(clo, chi, sel)
            } else {
                clo
            }
        };

        let mut g = 0usize;
        while g + 2 <= groups {
            let i0 = decode8_indices(data, bits, g);
            let i1 = decode8_indices(data, bits, g + 1);
            let iv0 = _mm256_loadu_si256(i0.as_ptr().cast());
            let iv1 = _mm256_loadu_si256(i1.as_ptr().cast());
            acc0 = _mm256_fmadd_ps(lookup(iv0), _mm256_loadu_ps(rptr.add(8 * g)), acc0);
            acc1 = _mm256_fmadd_ps(lookup(iv1), _mm256_loadu_ps(rptr.add(8 * (g + 1))), acc1);
            g += 2;
        }
        while g < groups {
            let i0 = decode8_indices(data, bits, g);
            let iv0 = _mm256_loadu_si256(i0.as_ptr().cast());
            acc0 = _mm256_fmadd_ps(lookup(iv0), _mm256_loadu_ps(rptr.add(8 * g)), acc0);
            g += 1;
        }
        let mut acc = hsum256(_mm256_add_ps(acc0, acc1));
        let done = groups * 8;
        if done < dims {
            acc += mse_dot_generic(&data[groups * bits as usize..], bits, centroids, &rq[done..]);
        }
        acc
    }
}

/// Generic bit-width fused decode+dot. Mirrors [`bit_unpack`]'s MSB-first walk
/// exactly, accumulating in place. Used for the non-byte-aligned 3-bit case.
///
/// [`bit_unpack`]: super::bitpack::bit_unpack
#[inline]
fn mse_dot_generic(data: &[u8], bits: u8, centroids: &[f32], rq: &[f32]) -> f32 {
    let bits = bits as usize;
    let mut acc = 0.0f32;
    let mut bit_pos = 0usize;
    for &rqi in rq {
        let mut val = 0u8;
        for _ in 0..bits {
            val <<= 1;
            if (data[bit_pos / 8] >> (7 - (bit_pos % 8))) & 1 == 1 {
                val |= 1;
            }
            bit_pos += 1;
        }
        acc += centroids[val as usize] * rqi;
    }
    acc
}
