//! Bit packing of quantized indices, and decoding them straight into
//! scaled centroids.

pub(super) fn bit_pack(indices: &[u8], bits: u8) -> Vec<u8> {
    let total_bits = indices.len() * bits as usize;
    let num_bytes = total_bits.div_ceil(8);
    let mut packed = vec![0u8; num_bytes];

    let mut bit_pos = 0usize;
    for &idx in indices {
        for b in (0..bits).rev() {
            if (idx >> b) & 1 == 1 {
                packed[bit_pos / 8] |= 1 << (7 - (bit_pos % 8));
            }
            bit_pos += 1;
        }
    }

    packed
}

pub(super) fn bit_unpack(packed: &[u8], bits: u8, count: usize) -> Vec<u8> {
    let mut indices = Vec::with_capacity(count);
    let mut bit_pos = 0usize;
    for _ in 0..count {
        let mut val = 0u8;
        for _ in 0..bits {
            val <<= 1;
            if (packed[bit_pos / 8] >> (7 - (bit_pos % 8))) & 1 == 1 {
                val |= 1;
            }
            bit_pos += 1;
        }
        indices.push(val);
    }
    indices
}

/// Decode `count` `bits`-wide packed indices into `out[i] = centroids[idx_i] *
/// scale`, reusing `out`'s buffer and never materializing the intermediate
/// index `Vec`. Walks the packed bytes MSB-first, exactly like [`bit_unpack`]
/// followed by the centroid lookup + scale. Used by
/// [`TurboQuantizer::prepare_stored_into`] on the build hot path.
///
/// [`TurboQuantizer::prepare_stored_into`]: super::TurboQuantizer::prepare_stored_into
#[inline]
pub(super) fn unpack_scaled_centroids(
    data: &[u8],
    bits: u8,
    count: usize,
    centroids: &[f32],
    scale: f32,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.reserve(count);
    let bits = bits as usize;
    let mut bit_pos = 0usize;
    for _ in 0..count {
        let mut val = 0u8;
        for _ in 0..bits {
            val <<= 1;
            if (data[bit_pos / 8] >> (7 - (bit_pos % 8))) & 1 == 1 {
                val |= 1;
            }
            bit_pos += 1;
        }
        out.push(centroids[val as usize] * scale);
    }
}
