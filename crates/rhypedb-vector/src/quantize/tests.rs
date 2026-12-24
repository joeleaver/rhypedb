use rand::Rng;

use super::*;
use super::bitpack::{bit_pack, bit_unpack};
use super::fused::decode8_indices;
use super::linalg::{dot, dot_scalar, orthonormalize_rows};
use crate::distance;

#[test]
fn config_sizes() {
    let c2 = TurboQuantConfig::new(1536, 2);
    assert_eq!(c2.compressed_size(), 384);

    let c3 = TurboQuantConfig::new(1536, 3);
    assert_eq!(c3.compressed_size(), 576);

    let c4 = TurboQuantConfig::new(1536, 4);
    assert_eq!(c4.compressed_size(), 768);
}

#[test]
fn bit_pack_roundtrip_2bit() {
    let indices: Vec<u8> = vec![0, 1, 2, 3, 0, 1, 2, 3];
    let packed = bit_pack(&indices, 2);
    let unpacked = bit_unpack(&packed, 2, indices.len());
    assert_eq!(indices, unpacked);
}

#[test]
fn bit_pack_roundtrip_3bit() {
    let indices: Vec<u8> = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let packed = bit_pack(&indices, 3);
    let unpacked = bit_unpack(&packed, 3, indices.len());
    assert_eq!(indices, unpacked);
}

#[test]
fn bit_pack_roundtrip_4bit() {
    let indices: Vec<u8> = (0..16).collect();
    let packed = bit_pack(&indices, 4);
    let unpacked = bit_unpack(&packed, 4, indices.len());
    assert_eq!(indices, unpacked);
}

#[test]
fn beta_codebook_centroid_count() {
    let cb = compute_beta_codebook(64, 8);
    assert_eq!(cb.centroids.len(), 8);
    assert_eq!(cb.boundaries.len(), 7);
}

#[test]
fn beta_codebook_centroids_span_range() {
    let cb = compute_beta_codebook(64, 4);
    assert!(cb.centroids.iter().any(|&c| c < 0.0));
    assert!(cb.centroids.iter().any(|&c| c > 0.0));
}

#[test]
fn beta_codebook_boundaries_are_ordered() {
    let cb = compute_beta_codebook(128, 8);
    for w in cb.boundaries.windows(2) {
        assert!(w[0] < w[1], "boundaries not sorted: {:?}", cb.boundaries);
    }
}

#[test]
fn compress_preserves_direction() {
    let dims = 32;
    let config = TurboQuantConfig::new(dims, 4);
    let quantizer = TurboQuantizer::new(config);

    let mut rng = rand::rng();
    let original: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();

    let compressed = quantizer.compress(&original);
    let decompressed = quantizer.decompress(&compressed);

    let cosine_sim = distance::dot_product(&original, &decompressed)
        / (distance::dot_product(&original, &original).sqrt()
            * distance::dot_product(&decompressed, &decompressed).sqrt());

    assert!(
        cosine_sim > 0.8,
        "cosine similarity too low: {cosine_sim}"
    );
}

#[test]
fn norm_is_preserved() {
    let dims = 64;
    let config = TurboQuantConfig::new(dims, 3);
    let quantizer = TurboQuantizer::new(config);

    let mut rng = rand::rng();
    let original: Vec<f32> = (0..dims).map(|_| rng.random_range(-5.0..5.0)).collect();
    let original_norm = original.iter().map(|x| x * x).sum::<f32>().sqrt();

    let compressed = quantizer.compress(&original);
    assert!(
        (compressed.norm - original_norm).abs() < 1e-5,
        "norm mismatch: {} vs {}",
        compressed.norm,
        original_norm
    );
}

#[test]
fn mse_estimate_correlates_with_true_inner_product() {
    // TurboQuant_mse's estimate is biased (no QJL unbiasing) but must track
    // the true inner product well enough to rank — check Spearman correlation.
    let dims = 64;
    let quantizer = TurboQuantizer::new(TurboQuantConfig::new(dims, 4));
    let mut rng = rand::rng();
    let query: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();

    let targets: Vec<Vec<f32>> = (0..200)
        .map(|_| (0..dims).map(|_| rng.random_range(-1.0f32..1.0)).collect())
        .collect();
    let mut exact: Vec<(u64, f32)> = targets
        .iter()
        .enumerate()
        .map(|(i, t)| (i as u64, distance::dot_product(&query, t)))
        .collect();
    let mut est: Vec<(u64, f32)> = targets
        .iter()
        .enumerate()
        .map(|(i, t)| (i as u64, quantizer.inner_product_estimate(&query, &quantizer.compress(t))))
        .collect();
    // Higher inner product = more similar, so sort descending.
    exact.sort_by(|a, b| b.1.total_cmp(&a.1));
    est.sort_by(|a, b| b.1.total_cmp(&a.1));
    let exact_order: Vec<u64> = exact.iter().map(|(i, _)| *i).collect();
    let est_order: Vec<u64> = est.iter().map(|(i, _)| *i).collect();
    let rho = crate::index::rank_correlation(&exact_order, &est_order);
    assert!(rho > 0.5, "mse estimate ranks poorly: rho={rho}");
}

#[test]
fn l2_distance_estimate_reasonable() {
    let dims = 64;
    let config = TurboQuantConfig::new(dims, 4);
    let quantizer = TurboQuantizer::new(config);

    let mut rng = rand::rng();
    let query: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();
    let target: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();

    let true_dist = distance::l2_squared(&query, &target);
    let compressed = quantizer.compress(&target);
    let estimated = quantizer.distance_estimate(&query, &compressed, distance::Metric::L2);

    let ratio = estimated / true_dist;
    assert!(
        ratio > 0.3 && ratio < 3.0,
        "L2 estimate off: true={true_dist}, est={estimated}, ratio={ratio}"
    );
}

#[test]
fn compression_ratio() {
    let config = TurboQuantConfig::new(1536, 3);
    let original_size = 1536 * 4; // f32 = 4 bytes
    let compressed_size = config.total_size();
    let ratio = original_size as f32 / compressed_size as f32;
    assert!(ratio > 7.0, "compression ratio {ratio} should be >7x");
}

#[test]
fn no_training_needed() {
    // TurboQuant codebook is analytical — no samples required.
    let config = TurboQuantConfig::new(128, 3);
    let _quantizer = TurboQuantizer::new(config);
}

#[test]
fn compressed_vector_serialization_roundtrip() {
    let dims = 64;
    let config = TurboQuantConfig::new(dims, 4);
    let quantizer = TurboQuantizer::new(config);

    let mut rng = rand::rng();
    let original: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();
    let compressed = quantizer.compress(&original);

    let mut buf = Vec::new();
    compressed.write_to(&mut buf).unwrap();
    let restored = CompressedVector::read_from(&mut &buf[..]).unwrap();

    assert_eq!(compressed.data(), restored.data());
    assert_eq!(compressed.norm, restored.norm);
}

#[test]
fn quantizer_serialization_roundtrip() {
    let dims = 32;
    let config = TurboQuantConfig::new(dims, 3);
    let quantizer = TurboQuantizer::new(config);

    let mut buf = Vec::new();
    quantizer.write_to(&mut buf).unwrap();
    let restored = TurboQuantizer::read_from(&mut &buf[..]).unwrap();

    assert_eq!(quantizer.config.dimensions, restored.config.dimensions);
    assert_eq!(quantizer.config.bits, restored.config.bits);
    assert_eq!(quantizer.rotation_matrix, restored.rotation_matrix);
    assert_eq!(quantizer.codebook.centroids, restored.codebook.centroids);
    assert_eq!(quantizer.codebook.boundaries, restored.codebook.boundaries);
}

/// The fused kernel must match the materialize-then-zip reference to within
/// floating-point reassociation error, for every bit width and for dims that
/// are odd / not a multiple of 8 (exercising the tail paths). The multi-
/// accumulator / AVX2-gather kernel reassociates the sum (so NOT bit-identical),
/// but the *index decode* is exact (see `decode8_indices_matches_bit_unpack`);
/// the tolerance is conditioning-aware (`Σ|term|`), far below the quantization
/// noise floor, and a real decode/gather bug diverges by `O(magnitude)`.
#[test]
fn fused_kernel_matches_materialized() {
    let mut rng = rand::rng();
    for &dims in &[16usize, 30, 31, 32, 33, 64, 127, 384] {
        for &bits in &[2u8, 3, 4] {
            let quantizer = TurboQuantizer::new(TurboQuantConfig::new(dims as u32, bits));
            for _ in 0..25 {
                let query: Vec<f32> =
                    (0..dims).map(|_| rng.random_range(-3.0..3.0)).collect();
                let target: Vec<f32> =
                    (0..dims).map(|_| rng.random_range(-3.0..3.0)).collect();
                let prepared = quantizer.prepare_query(&query);
                let cv = quantizer.compress(&target);

                // Reference: materialize the indices and sum directly.
                let indices = bit_unpack(cv.data(), bits, dims);
                let ref_ip: f32 = indices
                    .iter()
                    .zip(prepared.rq.iter())
                    .map(|(&i, &rqi)| quantizer.codebook.centroids[i as usize] * rqi)
                    .sum::<f32>()
                    * cv.norm;

                // Conditioning bound: rounding error scales with Σ|term|.
                let mag: f32 = indices
                    .iter()
                    .zip(prepared.rq.iter())
                    .map(|(&i, &rqi)| (quantizer.codebook.centroids[i as usize] * rqi).abs())
                    .sum::<f32>()
                    * cv.norm;
                let tol = 1e-4 * mag + 1e-5;

                let got = quantizer.inner_product_estimate_prepared(&prepared, &cv);
                assert!(
                    (got - ref_ip).abs() <= tol,
                    "fused kernel diverged: dims={dims} bits={bits} got={got} \
                     ref={ref_ip} tol={tol}"
                );
            }
        }
    }
}

/// The fused helpers must match the materialized helpers to within
/// reassociation tolerance (they now use multiple accumulators).
#[test]
fn fused_helpers_match_materialized() {
    let mut rng = rand::rng();
    for &dims in &[1usize, 7, 8, 9, 15, 16, 17, 100] {
        // MSE: for each bit width, random indices + random rq.
        for &bits in &[2u8, 3, 4] {
            let max_idx = 1u8 << bits;
            let indices: Vec<u8> =
                (0..dims).map(|_| rng.random_range(0..max_idx)).collect();
            let centroids: Vec<f32> =
                (0..max_idx).map(|_| rng.random_range(-1.0..1.0)).collect();
            let rq: Vec<f32> = (0..dims).map(|_| rng.random_range(-2.0..2.0)).collect();
            let packed = bit_pack(&indices, bits);

            let reference: f32 = indices
                .iter()
                .zip(rq.iter())
                .map(|(&i, &r)| centroids[i as usize] * r)
                .sum();
            let mag: f32 = indices
                .iter()
                .zip(rq.iter())
                .map(|(&i, &r)| (centroids[i as usize] * r).abs())
                .sum();
            let fused = mse_dot_fused(&packed, bits, &centroids, &rq);
            assert!(
                (fused - reference).abs() <= 1e-4 * mag + 1e-6,
                "mse_dot_fused mismatch: dims={dims} bits={bits} fused={fused} ref={reference}"
            );
        }
    }
}

/// `decode8_indices` must reproduce `bit_unpack`'s indices EXACTLY for every
/// full 8-index group — the decode is the part that must stay bit-exact (only
/// the subsequent accumulation reassociates). Covers all bit widths.
#[test]
fn decode8_indices_matches_bit_unpack() {
    let mut rng = rand::rng();
    for &bits in &[2u8, 3, 4] {
        let max_idx = 1u8 << bits;
        let n = 8 * 6; // several full groups
        for _ in 0..50 {
            let indices: Vec<u8> = (0..n).map(|_| rng.random_range(0..max_idx)).collect();
            let packed = bit_pack(&indices, bits);
            for g in 0..(n / 8) {
                let got = decode8_indices(&packed, bits, g);
                for l in 0..8 {
                    assert_eq!(
                        got[l] as u8,
                        indices[8 * g + l],
                        "decode8 mismatch bits={bits} group={g} lane={l}"
                    );
                }
            }
        }
    }
}

/// Largest entry of `|R·Rᵀ - I|`.
fn orthonormality_error(r: &[f32], dims: usize) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..dims {
        for j in 0..=i {
            let dot: f64 = (0..dims)
                .map(|k| f64::from(r[i * dims + k]) * f64::from(r[j * dims + k]))
                .sum();
            worst = worst.max((dot - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    worst
}

/// A badly conditioned matrix must still give an orthonormal rotation. Rows 0
/// and 1 differ by 1e-5 in one place, so nearly all of row 1 cancels; done in
/// `f32`, what is left of it is mostly rounding error.
#[test]
fn nearly_parallel_rows_still_give_an_orthonormal_matrix() {
    let dims = 16;
    let mut m: Vec<f64> = (0..dims * dims).map(|i| ((i * i + 1) as f64).sin()).collect();
    for k in 0..dims {
        m[dims + k] = m[k];
    }
    m[dims + 3] += 1e-5;
    let error = orthonormality_error(&orthonormalize_rows(m, dims), dims);
    assert!(error < 1e-6, "off by {error:e}");
}

/// The fast `prepare_stored` (direct scaled-centroid decode) must match the
/// original `prepare_query(&decompress(cv))` path (inverse rotation) to within
/// the floating-point deviation of R·Rᵀ from identity. We assert on
/// the resulting stored-vs-stored distance estimates across all metrics —
/// that's the value the build path actually consumes.
#[test]
fn prepare_stored_matches_decompress_path() {
    let mut rng = rand::rng();
    for &dims in &[64usize, 128] {
        for &bits in &[2u8, 3, 4] {
            let q = TurboQuantizer::new(TurboQuantConfig::new(dims as u32, bits));
            for _ in 0..15 {
                let a_vec: Vec<f32> =
                    (0..dims).map(|_| rng.random_range(-2.0..2.0)).collect();
                let b_vec: Vec<f32> =
                    (0..dims).map(|_| rng.random_range(-2.0..2.0)).collect();
                let a = q.compress(&a_vec);
                let b = q.compress(&b_vec);

                let old_prepared = q.prepare_query(&q.decompress(&a));
                let new_prepared = q.prepare_stored(&a);

                for metric in [
                    distance::Metric::DotProduct,
                    distance::Metric::Cosine,
                    distance::Metric::L2,
                ] {
                    let old_d =
                        q.distance_estimate_prepared(&old_prepared, &b, metric);
                    let new_d =
                        q.distance_estimate_prepared(&new_prepared, &b, metric);
                    // The two differ only by rounding, which is an ABSOLUTE
                    // error on the inner product: it does not shrink when a
                    // DotProduct or Cosine distance lands near zero. So allow
                    // a small floor beside the relative tolerance. A wrong
                    // `prepare_stored` diverges by O(distance), far above it.
                    let diff = (old_d - new_d).abs();
                    assert!(
                        diff <= 1e-3 * old_d.abs() + 1e-3,
                        "prepare_stored diverged: dims={dims} bits={bits} \
                         metric={metric:?} old={old_d} new={new_d} diff={diff}"
                    );
                }
            }
        }
    }
}

#[test]
fn quantizer_roundtrip_preserves_distances() {
    let dims = 32;
    let config = TurboQuantConfig::new(dims, 3);
    let quantizer = TurboQuantizer::new(config);

    let mut buf = Vec::new();
    quantizer.write_to(&mut buf).unwrap();
    let restored = TurboQuantizer::read_from(&mut &buf[..]).unwrap();

    let mut rng = rand::rng();
    let query: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();
    let target: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();

    let compressed = quantizer.compress(&target);
    let ip_original = quantizer.inner_product_estimate(&query, &compressed);
    let ip_restored = restored.inner_product_estimate(&query, &compressed);
    assert_eq!(ip_original, ip_restored);
}

/// The SIMD `dot` and the portable `dot_scalar` must both agree with a naive
/// left-fold dot product to within floating-point reassociation error — they
/// reassociate (and the AVX2 path fuses multiply-add), so they are not
/// bit-identical to the naive sum, but must stay far inside the quantization
/// noise floor. Covers lengths that exercise the 32-/8-wide and scalar-tail
/// paths, plus the empty and sub-lane cases.
#[test]
fn dot_matches_naive_within_tolerance() {
    let mut rng = rand::rng();
    for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 127, 384, 1536] {
        for _ in 0..20 {
            let a: Vec<f32> = (0..len).map(|_| rng.random_range(-3.0..3.0)).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.random_range(-3.0..3.0)).collect();
            let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            // Conditioning bound: rounding error scales with Σ|a_i·b_i|.
            let mag: f32 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| x.abs() * y.abs())
                .sum::<f32>()
                .max(1e-6);
            let tol = 1e-3 * mag;
            let simd = dot(&a, &b);
            let scal = dot_scalar(&a, &b);
            assert!(
                (simd - naive).abs() <= tol,
                "dot diverged from naive: len={len} simd={simd} naive={naive} tol={tol}"
            );
            assert!(
                (scal - naive).abs() <= tol,
                "dot_scalar diverged from naive: len={len} scal={scal} naive={naive} tol={tol}"
            );
        }
    }
}

/// `prepare_stored_into` reuses a caller buffer; it must produce exactly the
/// same `PreparedQuery` as the allocating `prepare_stored` (they share the
/// code path), and must fully overwrite a pre-dirtied buffer (no stale tail).
#[test]
fn prepare_stored_into_matches_prepare_stored() {
    let mut rng = rand::rng();
    for &dims in &[64usize, 128, 384] {
        for &bits in &[2u8, 3, 4] {
            let q = TurboQuantizer::new(TurboQuantConfig::new(dims as u32, bits));
            // Pre-dirty with wrong lengths + sentinel values to prove a full
            // overwrite, then reuse the same buffer across iterations.
            let mut buf = PreparedQuery {
                rq: vec![123.0; dims + 5],
                q_norm: 999.0,
            };
            for _ in 0..10 {
                let v: Vec<f32> = (0..dims).map(|_| rng.random_range(-2.0..2.0)).collect();
                let cv = q.compress(&v);
                let fresh = q.prepare_stored(&cv);
                q.prepare_stored_into(&cv, &mut buf);
                assert_eq!(fresh.rq, buf.rq, "rq mismatch dims={dims} bits={bits}");
                assert_eq!(
                    fresh.q_norm.to_bits(),
                    buf.q_norm.to_bits(),
                    "q_norm mismatch dims={dims} bits={bits}"
                );
            }
        }
    }
}
