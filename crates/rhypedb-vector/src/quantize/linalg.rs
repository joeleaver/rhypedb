//! The random rotation and the matrix-vector products that apply it,
//! with the SIMD dot product they are built on (the build hot path).

use rand::Rng;

/// Sample from N(0,1) via Box-Muller transform.
fn sample_normal(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.random_range(1e-10..1.0f32);
    let u2: f32 = rng.random_range(0.0..std::f32::consts::TAU);
    (-2.0 * u1.ln()).sqrt() * u2.cos()
}

/// Generate random orthogonal matrix via QR decomposition of Gaussian matrix.
pub(super) fn generate_rotation_matrix(dims: usize) -> Vec<f32> {
    let mut rng = rand::rng();
    // Fill with i.i.d. N(0,1).
    let gaussian = (0..dims * dims).map(|_| f64::from(sample_normal(&mut rng))).collect();
    orthonormalize_rows(gaussian, dims)
}

/// Orthonormalize the rows of a row-major `dims×dims` matrix by modified
/// Gram-Schmidt.
///
/// Works in `f64`, because what one pass leaves of `R·Rᵀ - I` is the rounding
/// error times the matrix's condition number, and a square Gaussian matrix is
/// now and then badly conditioned. In `f32`, at 64 dimensions, about 1 rotation
/// in 100 was off by 5e-4 or more, and the worst of 4,000 by 0.4; in `f64` what
/// is left is the rounding of the result to `f32`.
pub(super) fn orthonormalize_rows(mut matrix: Vec<f64>, dims: usize) -> Vec<f32> {
    debug_assert_eq!(matrix.len(), dims * dims);
    for i in 0..dims {
        // Orthogonalize row i against rows 0..i
        for j in 0..i {
            let dot: f64 = (0..dims)
                .map(|k| matrix[i * dims + k] * matrix[j * dims + k])
                .sum();
            for k in 0..dims {
                matrix[i * dims + k] -= dot * matrix[j * dims + k];
            }
        }

        // Normalize row i.
        let norm: f64 = (0..dims)
            .map(|k| matrix[i * dims + k] * matrix[i * dims + k])
            .sum::<f64>()
            .sqrt();
        if norm > 1e-10 {
            for k in 0..dims {
                matrix[i * dims + k] /= norm;
            }
        }
    }

    matrix.into_iter().map(|x| x as f32).collect()
}

/// Matrix–vector product `out[i] = Σ_j matrix[i*dims + j] · vector[j]` for a
/// row-major `dims×dims` matrix, allocating the result.
pub(super) fn mat_vec_mul(matrix: &[f32], vector: &[f32], dims: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; dims];
    mat_vec_mul_into(matrix, vector, dims, &mut result);
    result
}

/// Like [`mat_vec_mul`] but writes into a caller-owned buffer, so the build
/// hot path can reuse one allocation across the many `prepare_stored`
/// projections it performs per insert. Each output is the dot product of one
/// contiguous matrix row with `vector`, computed by the SIMD [`dot`] primitive.
fn mat_vec_mul_into(matrix: &[f32], vector: &[f32], dims: usize, out: &mut [f32]) {
    debug_assert_eq!(vector.len(), dims);
    debug_assert_eq!(out.len(), dims);
    debug_assert_eq!(matrix.len(), dims * dims);
    for (i, o) in out.iter_mut().enumerate() {
        *o = dot(&matrix[i * dims..i * dims + dims], vector);
    }
}

pub(super) fn mat_vec_mul_transpose(matrix: &[f32], vector: &[f32], dims: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; dims];
    for (i, res) in result.iter_mut().enumerate() {
        *res = (0..dims).map(|j| matrix[j * dims + i] * vector[j]).sum();
    }
    result
}

/// Dot product of two equal-length `f32` slices.
///
/// Uses a runtime-detected AVX2+FMA path on `x86_64` and a portable
/// multiple-accumulator fallback everywhere else. Both *reassociate* the
/// summation (and the AVX2 path fuses each multiply-add), so the result is NOT
/// bit-identical to a naive left-to-right `.sum()` — it differs by at most a
/// few ULPs. That is fine for every caller here: this dot feeds the rotation
/// matvecs, whose outputs are either quantized or handed to the
/// already-approximate TurboQuant distance estimator, where a sub-ULP
/// perturbation sits far below the quantization noise floor (recall is verified
/// to be preserved within HNSW run-to-run variance). The distance kernel
/// ([`mse_dot_fused`]) likewise reassociates for ILP;
/// the index *decode* there stays exact, only the accumulation order changes.
///
/// [`mse_dot_fused`]: super::fused::mse_dot_fused
#[inline]
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: `dot_avx2` is only entered when AVX2+FMA are detected at
            // runtime. It reads `a` and `b` exclusively through bounds-respecting
            // unaligned loads (`_mm256_loadu_ps`) and scalar indexing within
            // `a.len() == b.len()` (debug-asserted above).
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

/// Portable dot product with eight independent accumulators. Breaking the
/// loop-carried dependency a single accumulator would impose lets the compiler
/// pack the lanes into SSE/NEON and keep several FMAs in flight; this is also
/// the reference the SIMD path is checked against. Reassociated, so not
/// bit-identical to a naive `.sum()`.
pub(super) fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    // `as_chunks::<8>` yields `&[f32; 8]` arrays, so the optimizer drops the
    // bounds checks on the unrolled inner loop; the remainders are the tails.
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut total =
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        total += x * y;
    }
    total
}

/// True iff this CPU has both AVX2 and FMA. Cached after the first probe so the
/// per-call dispatch is a single relaxed load.
#[cfg(target_arch = "x86_64")]
pub(super) fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // u8::MAX = "not yet probed"; 0 = absent; 1 = present.
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = CACHE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return cached == 1;
    }
    let detected = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    CACHE.store(detected as u8, Ordering::Relaxed);
    detected
}

/// AVX2+FMA dot product: four 8-wide accumulators (32 floats/iter) for
/// instruction-level parallelism, an 8-wide drain, then a scalar tail.
///
/// # Safety
/// The caller must ensure AVX2 and FMA are available (see [`has_avx2_fma`]).
/// `a.len()` must equal `b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    // SAFETY: every intrinsic and pointer read below stays within `i < n` and
    // `n == a.len() == b.len()`; loads are unaligned (`loadu`), so no alignment
    // requirement. The enclosing `#[target_feature(enable = "avx2,fma")]` is
    // honored because callers gate on `has_avx2_fma()`.
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }
        // Combine the four 256-bit accumulators, then horizontally reduce.
        let mut total = hsum256(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
        // Scalar remainder (n not a multiple of 8).
        while i < n {
            total += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        total
    }
}

/// Horizontal sum of a `__m256` (8 lanes → scalar). AVX2 implies the AVX/SSE3
/// shuffles used here, so it is callable from any `avx2`-enabled context.
///
/// # Safety
/// Caller must ensure AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // All register-only shuffles/adds (no memory access), so safe in an avx2 ctx.
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let mut s = _mm_add_ps(lo, hi); // 4 partial sums
    let shuf = _mm_movehdup_ps(s); // [s1, s1, s3, s3]
    s = _mm_add_ps(s, shuf); // [s0+s1, _, s2+s3, _]
    let hi64 = _mm_movehl_ps(shuf, s); // bring s2+s3 down to lane 0
    s = _mm_add_ss(s, hi64); // (s0+s1) + (s2+s3)
    _mm_cvtss_f32(s)
}
