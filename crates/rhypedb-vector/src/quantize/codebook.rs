//! Lloyd-Max codebook computation for the Beta distribution of rotated
//! unit-vector coordinates.

use super::Codebook;

/// Compute the Lloyd-Max optimal codebook for the Beta distribution that
/// arises after rotating a d-dimensional unit vector.
///
/// PDF: f(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 - x²)^((d-3)/2)
/// Supported on [-1, 1].
pub(super) fn compute_beta_codebook(dims: usize, num_centroids: usize) -> Codebook {
    let grid_size = 10000;
    let grid: Vec<f32> = (0..grid_size)
        .map(|i| -1.0 + 2.0 * (i as f32 + 0.5) / grid_size as f32)
        .collect();

    let pdf: Vec<f32> = grid.iter().map(|&x| beta_pdf(x, dims)).collect();
    let dx = 2.0 / grid_size as f32;

    // CDF for quantile initialization.
    let mut cdf = Vec::with_capacity(grid_size);
    let mut cum = 0.0f32;
    for &p in &pdf {
        cum += p * dx;
        cdf.push(cum);
    }
    // Normalize CDF.
    let total = cum;
    for c in &mut cdf {
        *c /= total;
    }

    // Initialize centroids at quantile midpoints.
    let mut centroids: Vec<f32> = (0..num_centroids)
        .map(|i| {
            let target = (i as f32 + 0.5) / num_centroids as f32;
            let idx = cdf.partition_point(|&c| c < target).min(grid_size - 1);
            grid[idx]
        })
        .collect();

    // Lloyd-Max iterations.
    for _ in 0..100 {
        // Compute decision boundaries (midpoints between consecutive centroids).
        let mut boundaries = Vec::with_capacity(num_centroids - 1);
        for i in 0..num_centroids - 1 {
            boundaries.push((centroids[i] + centroids[i + 1]) / 2.0);
        }

        // Update centroids: conditional expectation within each region.
        let mut new_centroids = vec![0.0f32; num_centroids];
        let mut changed = false;

        for (c_idx, centroid) in new_centroids.iter_mut().enumerate() {
            let lo = if c_idx == 0 {
                -1.0
            } else {
                boundaries[c_idx - 1]
            };
            let hi = if c_idx == num_centroids - 1 {
                1.0
            } else {
                boundaries[c_idx]
            };

            // Numerical integration: E[X | lo < X < hi]
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (j, &x) in grid.iter().enumerate() {
                if x >= lo && x < hi {
                    let w = pdf[j] * dx;
                    num += x * w;
                    den += w;
                }
            }

            *centroid = if den > 0.0 {
                num / den
            } else {
                centroids[c_idx]
            };

            if (*centroid - centroids[c_idx]).abs() > 1e-10 {
                changed = true;
            }
        }

        centroids = new_centroids;
        if !changed {
            break;
        }
    }

    // Final boundaries.
    let boundaries: Vec<f32> = (0..num_centroids - 1)
        .map(|i| (centroids[i] + centroids[i + 1]) / 2.0)
        .collect();

    Codebook {
        centroids,
        boundaries,
    }
}

/// Beta PDF for rotated unit vector coordinates in d dimensions.
/// f(x) = C · (1 - x²)^((d-3)/2) on [-1, 1]
fn beta_pdf(x: f32, dims: usize) -> f32 {
    let x2 = (x * x) as f64;
    if x2 >= 1.0 {
        return 0.0;
    }
    let exponent = (dims as f64 - 3.0) / 2.0;
    // We skip the normalization constant since Lloyd-Max only needs relative densities.
    (1.0 - x2).powf(exponent) as f32
}
