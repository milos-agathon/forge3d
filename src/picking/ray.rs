// src/picking/ray.rs
// Ray unprojection utilities for GPU ray picking
// Part of Plan 2: Standard - GPU Ray Picking + Hover Support

crate::core::record_with_constructor! {
    /// A ray in 3D space defined by an origin and direction
    #[derive(Debug, Clone, Copy)]
    pub struct Ray {
        pub origin: [f32; 3],
        pub direction: [f32; 3],
    }
    /// Create a new ray
    pub fn new(fields);
}

impl Ray {
    /// Get a point along the ray at parameter t
    pub fn point_at(&self, t: f32) -> [f32; 3] {
        [0, 1, 2].map(|i| self.origin[i] + self.direction[i] * t)
    }
}

/// Unproject a screen coordinate to a world-space ray
///
/// # Arguments
/// * `screen_x` - X coordinate in pixels (0 = left)
/// * `screen_y` - Y coordinate in pixels (0 = top)
/// * `screen_width` - Screen width in pixels
/// * `screen_height` - Screen height in pixels
/// * `inv_view_proj` - Inverse of the combined view-projection matrix
///
/// # Returns
/// A Ray from the camera through the given screen point
pub fn unproject_cursor(
    screen_x: u32,
    screen_y: u32,
    screen_width: u32,
    screen_height: u32,
    inv_view_proj: [[f32; 4]; 4],
) -> Ray {
    // Address the centre of the raster pixel. The GPU visibility buffer is
    // evaluated at pixel centres, so unprojecting the integer-valued top-left
    // corner gives a different triangle/background answer along every edge.
    let ndc_x = (2.0 * (screen_x as f32 + 0.5) / screen_width as f32) - 1.0;
    let ndc_y = 1.0 - (2.0 * (screen_y as f32 + 0.5) / screen_height as f32); // Y is flipped

    // Near and far points in NDC
    let near_ndc = [ndc_x, ndc_y, 0.0, 1.0];
    let far_ndc = [ndc_x, ndc_y, 1.0, 1.0];

    // Transform to world space
    let near_world = transform_point(near_ndc, inv_view_proj);
    let far_world = transform_point(far_ndc, inv_view_proj);

    // Compute direction
    let direction = normalize([0, 1, 2].map(|i| far_world[i] - near_world[i]));

    Ray {
        origin: near_world,
        direction,
    }
}

/// Transform a homogeneous point by a 4x4 matrix and perform perspective divide
pub(super) fn transform_point(point: [f32; 4], matrix: [[f32; 4]; 4]) -> [f32; 3] {
    let [x, y, z, w] = [0, 1, 2, 3].map(|i| {
        matrix[0][i] * point[0]
            + matrix[1][i] * point[1]
            + matrix[2][i] * point[2]
            + matrix[3][i] * point[3]
    });

    select_value!(w.abs() < 1e-10 => [x, y, z]; otherwise [x / w, y / w, z / w])
}

/// Normalize a 3D vector
fn normalize(v: [f32; 3]) -> [f32; 3] {
    normalize_or(v, [0.0, 0.0, 1.0])
}

pub(super) fn normalize_up(v: [f32; 3]) -> [f32; 3] {
    normalize_or(v, [0.0, 1.0, 0.0])
}

fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    select_value!(len < 1e-10 => fallback; otherwise v.map(|component| component / len))
}

/// Invert a 4x4 matrix
/// Returns None if the matrix is singular
pub fn invert_matrix(m: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let mut inv = [[0.0f32; 4]; 4];

    const REMAINING: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    // The inverse uses the transpose of the cofactor matrix.
    for (column, inverse_row) in inv.iter_mut().enumerate() {
        let [x, y, z] = REMAINING[column];
        for (row, cofactor) in inverse_row.iter_mut().enumerate() {
            let [a, b, c] = REMAINING[row];
            *cofactor = if (row + column) % 2 == 0 {
                m[a][x] * m[b][y] * m[c][z] - m[a][x] * m[b][z] * m[c][y]
                    - m[b][x] * m[a][y] * m[c][z]
                    + m[b][x] * m[a][z] * m[c][y]
                    + m[c][x] * m[a][y] * m[b][z]
                    - m[c][x] * m[a][z] * m[b][y]
            } else {
                -m[a][x] * m[b][y] * m[c][z] + m[a][x] * m[b][z] * m[c][y]
                    + m[b][x] * m[a][y] * m[c][z]
                    - m[b][x] * m[a][z] * m[c][y]
                    - m[c][x] * m[a][y] * m[b][z]
                    + m[c][x] * m[a][z] * m[b][y]
            };
        }
    }

    let det = m[0][0] * inv[0][0] + m[0][1] * inv[1][0] + m[0][2] * inv[2][0] + m[0][3] * inv[3][0];

    return_if!(det.abs() < 1e-10 => None);

    let inv_det = 1.0 / det;
    for (i, j) in crate::util::grid_indices(0..4, 0..4) {
        inv[i][j] *= inv_det;
    }

    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ray_point_at() {
        let ray = Ray::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let point = ray.point_at(5.0);
        assert!((point[0] - 5.0).abs() < 1e-6);
        assert!(point[1].abs() < 1e-6);
        assert!(point[2].abs() < 1e-6);
    }

    #[test]
    fn test_normalize() {
        let v = normalize([3.0, 4.0, 0.0]);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-6);
    }

    #[test]
    fn unproject_cursor_addresses_the_raster_pixel_center() {
        let ray = unproject_cursor(0, 0, 2, 2, glam::Mat4::IDENTITY.to_cols_array_2d());
        assert_eq!(ray.origin, [-0.5, 0.5, 0.0]);
        assert_eq!(ray.direction, [0.0, 0.0, 1.0]);
    }
}
