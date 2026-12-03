use std::io;

use crate::serial::{
    read_byte_vec, read_f32, read_f32_vec, read_u32, read_u8, write_byte_vec, write_f32,
    write_f32_slice, write_u32, write_u8,
};

use self::bitpack::{bit_pack, bit_unpack, unpack_scaled_centroids};
use self::codebook::compute_beta_codebook;
use self::fused::mse_dot_fused;
use self::linalg::{generate_rotation_matrix, mat_vec_mul, mat_vec_mul_transpose};

/// Configuration for TurboQuant vector compression.
#[derive(Debug, Clone)]
pub struct TurboQuantConfig {
    pub dimensions: u32,
    pub bits: u8, // 2, 3, or 4 bits per dimension
}

impl TurboQuantConfig {
    pub fn new(dimensions: u32, bits: u8) -> Self {
        assert!(matches!(bits, 2..=4), "bits must be 2, 3, or 4");
        Self { dimensions, bits }
    }

    pub fn compressed_size(&self) -> usize {
        let total_bits = self.dimensions as usize * self.bits as usize;
        total_bits.div_ceil(8)
    }

    pub fn total_size(&self) -> usize {
        // quantized data + norm (f32)
        self.compressed_size() + 4
    }
}

/// A trained TurboQuant quantizer for a specific vector collection.
///
/// Implements the MSE variant (TurboQuant_mse) of arXiv:2504.19874:
/// 1. Normalize to unit sphere, store norm
/// 2. Random orthogonal rotation (QR of Gaussian matrix) → coords ~ Beta
/// 3. Lloyd-Max scalar quantization with the analytic Beta-distribution codebook
///
/// The inner-product estimate is the rotated-query · centroids dot, rescaled by
/// the stored norm. (The paper's TurboQuant_prod variant adds a 1-bit QJL
/// residual correction to make the *dot-product* estimate unbiased — valuable
/// for aggregate inner products like attention, but for k-NN ranking at 2–4
/// bits it added ~2× build/search cost for no recall gain, so it is intentionally
/// omitted. See the perf/turboquant-mse change notes.)
pub struct TurboQuantizer {
    config: TurboQuantConfig,
    rotation_matrix: Vec<f32>, // d x d, row-major — orthogonal via QR
    codebook: Codebook,
}

/// Precomputed Lloyd-Max codebook for Beta-distributed values.
#[derive(Debug, Clone)]
struct Codebook {
    centroids: Vec<f32>,
    boundaries: Vec<f32>, // len = centroids.len() - 1 (interior boundaries)
}

impl TurboQuantizer {
    /// Build a quantizer for the given config. The codebook is computed
    /// analytically from the Beta distribution determined by the dimension,
    /// so no training samples are needed.
    pub fn new(config: TurboQuantConfig) -> Self {
        let dims = config.dimensions as usize;
        let num_centroids = 1usize << config.bits;

        let rotation_matrix = generate_rotation_matrix(dims);
        let codebook = compute_beta_codebook(dims, num_centroids);

        Self {
            config,
            rotation_matrix,
            codebook,
        }
    }

    /// Compress a single vector.
    pub fn compress(&self, vector: &[f32]) -> CompressedVector {
        let dims = self.config.dimensions as usize;
        assert_eq!(vector.len(), dims);

        // Step 1: Normalize to unit sphere.
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        let unit: Vec<f32> = if norm > 0.0 {
            vector.iter().map(|x| x / norm).collect()
        } else {
            vec![0.0; dims]
        };

        // Step 2: Rotate.
        let rotated = mat_vec_mul(&self.rotation_matrix, &unit, dims);

        // Step 3: Lloyd-Max quantize using precomputed Beta codebook.
        let mut indices = Vec::with_capacity(dims);
        for &val in &rotated {
            indices.push(self.codebook.quantize(val) as u8);
        }

        CompressedVector::from_parts(bit_pack(&indices, self.config.bits), norm)
    }

    /// Decompress to approximate f32 values (MSE reconstruction only, no QJL correction).
    pub fn decompress(&self, compressed: &CompressedVector) -> Vec<f32> {
        let dims = self.config.dimensions as usize;

        let indices = bit_unpack(compressed.data(), self.config.bits, dims);
        let rotated: Vec<f32> = indices
            .iter()
            .map(|&i| self.codebook.centroids[i as usize])
            .collect();

        // Inverse rotation (transpose of orthogonal matrix).
        let unit = mat_vec_mul_transpose(&self.rotation_matrix, &rotated, dims);

        // Rescale by original norm.
        unit.iter().map(|x| x * compressed.norm).collect()
    }

    /// Project a full-precision query through the rotation ONCE so every
    /// candidate distance can reuse it: `⟨q, Rᵀ·c⟩ = ⟨R·q, c⟩`, turning the
    /// per-distance cost from an O(d²) inverse rotation into an O(d) dot product.
    pub fn prepare_query(&self, query: &[f32]) -> PreparedQuery {
        let dims = self.config.dimensions as usize;
        PreparedQuery {
            rq: mat_vec_mul(&self.rotation_matrix, query, dims),
            q_norm: query.iter().map(|x| x * x).sum::<f32>().sqrt(),
        }
    }

    /// Prepare an already-*stored* (compressed) vector for use as a query,
    /// skipping the O(d²) inverse rotation that `decompress` + `prepare_query`
    /// would perform.
    ///
    /// A decompressed vector is `x̂ = ‖x‖·Rᵀ·c`, where `c` is the per-dimension
    /// centroid vector. Because R is orthonormal, `R·x̂ = ‖x‖·(R·Rᵀ)·c = ‖x‖·c`
    /// (the rotated query the MSE term needs — with NO matmul). Used on the HNSW
    /// build path, where neighbor pruning re-projects stored nodes. Equivalent to
    /// `prepare_query(&decompress(compressed))` up to the tiny floating-point
    /// deviation of R·Rᵀ from the identity.
    pub fn prepare_stored(&self, compressed: &CompressedVector) -> PreparedQuery {
        let mut out = PreparedQuery { rq: Vec::new(), q_norm: 0.0 };
        self.prepare_stored_into(compressed, &mut out);
        out
    }

    /// Like [`Self::prepare_stored`], but reuses the buffer in `out` instead of
    /// allocating a fresh `rq` vector. The HNSW build path prunes up to ~2·m
    /// stored neighbors per insert, each needing a projected query; threading one
    /// scratch `PreparedQuery` through that loop removes those per-prune
    /// allocations at millions of inserts. Produces values identical to
    /// `prepare_stored`.
    pub fn prepare_stored_into(&self, compressed: &CompressedVector, out: &mut PreparedQuery) {
        let dims = self.config.dimensions as usize;

        // rq = ‖x‖ · c  (this is exactly R·x̂, the rotated query the MSE term
        // consumes — produced without the inverse-rotation matmul). Decode the
        // packed indices straight into the scaled centroid values, reusing the
        // buffer, with no intermediate index `Vec`.
        unpack_scaled_centroids(
            compressed.data(),
            self.config.bits,
            dims,
            &self.codebook.centroids,
            compressed.norm,
            &mut out.rq,
        );
        out.q_norm = out.rq.iter().map(|x| x * x).sum::<f32>().sqrt();
    }

    /// MSE inner-product estimate reusing a [`PreparedQuery`]. O(d) per call —
    /// no matrix multiplies and no full `decompress`.
    pub fn inner_product_estimate_prepared(
        &self,
        prepared: &PreparedQuery,
        compressed: &CompressedVector,
    ) -> f32 {
        debug_assert_eq!(prepared.rq.len(), self.config.dimensions as usize);

        // MSE term: ⟨q, x̂_mse⟩ = ‖x‖ · ⟨R·q, cv⟩, where cv[i] is the centroid for
        // the quantized rotated coordinate i (decompress's pre-inverse-rotation
        // values). Avoids materializing x̂_mse (which would need the R^T multiply).
        //
        // The decode is fused into the dot product: instead of `bit_unpack`-ing
        // the indices into a heap `Vec<u8>` and then zipping, we walk the packed
        // bytes and accumulate `centroids[idx] · rq[i]` in one allocation-free
        // pass. Summation is strictly position-ordered, so the result is
        // bit-identical to the previous materialized path.
        mse_dot_fused(compressed.data(), self.config.bits, &self.codebook.centroids, &prepared.rq)
            * compressed.norm
    }

    /// Compute the inner product estimate between a full-precision query and a
    /// compressed vector. Convenience wrapper that prepares the query then
    /// delegates; prefer preparing once and reusing
    /// [`Self::inner_product_estimate_prepared`] across many candidates.
    pub fn inner_product_estimate(
        &self,
        query: &[f32],
        compressed: &CompressedVector,
    ) -> f32 {
        let prepared = self.prepare_query(query);
        self.inner_product_estimate_prepared(&prepared, compressed)
    }

    /// Compute approximate distance using the MSE estimate. Wrapper that
    /// prepares the query once; prefer [`Self::distance_estimate_prepared`] when
    /// scoring many candidates against the same query.
    pub fn distance_estimate(
        &self,
        query: &[f32],
        compressed: &CompressedVector,
        metric: crate::distance::Metric,
    ) -> f32 {
        let prepared = self.prepare_query(query);
        self.distance_estimate_prepared(&prepared, compressed, metric)
    }

    /// Approximate distance reusing a [`PreparedQuery`].
    pub fn distance_estimate_prepared(
        &self,
        prepared: &PreparedQuery,
        compressed: &CompressedVector,
        metric: crate::distance::Metric,
    ) -> f32 {
        match metric {
            crate::distance::Metric::DotProduct => {
                -self.inner_product_estimate_prepared(prepared, compressed)
            }
            crate::distance::Metric::Cosine => {
                let ip = self.inner_product_estimate_prepared(prepared, compressed);
                let denom = prepared.q_norm * compressed.norm;
                if denom == 0.0 {
                    1.0
                } else {
                    1.0 - ip / denom
                }
            }
            crate::distance::Metric::L2 => {
                // ‖q - x‖² = ‖q‖² + ‖x‖² - 2⟨q, x⟩
                let ip = self.inner_product_estimate_prepared(prepared, compressed);
                prepared.q_norm * prepared.q_norm + compressed.norm * compressed.norm - 2.0 * ip
            }
        }
    }

    pub fn config(&self) -> &TurboQuantConfig {
        &self.config
    }

    pub fn write_to(&self, w: &mut dyn io::Write) -> io::Result<()> {
        write_u32(w, self.config.dimensions)?;
        write_u8(w, self.config.bits)?;
        write_f32_slice(w, &self.rotation_matrix)?;
        self.codebook.write_to(w)
    }

    pub fn read_from(r: &mut dyn io::Read) -> io::Result<Self> {
        let dimensions = read_u32(r)?;
        let bits = read_u8(r)?;
        let config = TurboQuantConfig::new(dimensions, bits);
        let dims = dimensions as usize;
        let rotation_matrix = read_f32_vec(r, dims * dims)?;
        let codebook = Codebook::read_from(r)?;
        Ok(Self {
            config,
            rotation_matrix,
            codebook,
        })
    }
}

/// A query projected through the rotation once, so that many candidate distances
/// can be estimated against it in O(d) each. Built by
/// [`TurboQuantizer::prepare_query`].
#[derive(Debug, Clone)]
pub struct PreparedQuery {
    /// R · query — the rotated query (consumed by the MSE estimate).
    pub rq: Vec<f32>,
    /// ‖query‖ — cached for the cosine/L2 conversions.
    pub q_norm: f32,
}

/// A compressed vector: the bit-packed Lloyd-Max quantized indices plus the
/// original L2 norm. The MSE-variant quantizer keeps no QJL residual, so there
/// are no sign bits or residual norm (see [`TurboQuantizer`]).
#[derive(Debug, Clone)]
pub struct CompressedVector {
    data: Box<[u8]>, // bit-packed quantized indices
    pub norm: f32,   // original vector L2 norm
}

impl CompressedVector {
    /// Bit-packed quantized indices.
    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Resident heap bytes of the packed codes, excluding the inline struct
    /// fields (which the caller counts as node overhead).
    pub fn heap_bytes(&self) -> usize {
        self.data.len()
    }

    fn from_parts(data: Vec<u8>, norm: f32) -> Self {
        Self { data: data.into_boxed_slice(), norm }
    }

    pub fn total_bytes(&self) -> usize {
        self.data.len() + 4 // + f32 norm
    }

    pub fn write_to(&self, w: &mut dyn io::Write) -> io::Result<()> {
        write_byte_vec(w, &self.data)?;
        write_f32(w, self.norm)
    }

    pub fn read_from(r: &mut dyn io::Read) -> io::Result<Self> {
        let data = read_byte_vec(r)?;
        let norm = read_f32(r)?;
        Ok(Self::from_parts(data, norm))
    }
}

impl Codebook {
    fn write_to(&self, w: &mut dyn io::Write) -> io::Result<()> {
        write_u32(w, self.centroids.len() as u32)?;
        write_f32_slice(w, &self.centroids)?;
        write_f32_slice(w, &self.boundaries)
    }

    fn read_from(r: &mut dyn io::Read) -> io::Result<Self> {
        let num_centroids = read_u32(r)? as usize;
        let centroids = read_f32_vec(r, num_centroids)?;
        let num_boundaries = num_centroids.saturating_sub(1);
        let boundaries = read_f32_vec(r, num_boundaries)?;
        Ok(Self {
            centroids,
            boundaries,
        })
    }

    fn quantize(&self, value: f32) -> usize {
        // Binary search on decision boundaries. `total_cmp` gives a total order
        // even for non-finite `value` (NaN sorts above every finite boundary),
        // so this never panics the way `partial_cmp(..).unwrap()` would —
        // callers should still reject non-finite vectors before quantizing, but
        // this keeps the quantizer panic-free as a backstop. Boundaries are all
        // finite and ascending, so `total_cmp` agrees with their sort order.
        match self.boundaries.binary_search_by(|b| b.total_cmp(&value)) {
            Ok(i) => i + 1,
            Err(i) => i,
        }
    }
}

mod bitpack;
mod codebook;
mod fused;
mod linalg;

#[cfg(test)]
mod tests;
