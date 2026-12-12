//! Geometry calculations shared by mesh processing and export.

use super::MeshBuffers;
use crate::math::{cross, sub};

/// Canonical edge key with smaller vertex first.
#[inline]
pub(crate) fn edge_key(a: u32, b: u32) -> (u32, u32) {
    select_value!(a < b => (a, b); otherwise (b, a))
}

fn area_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    cross(sub(b, a), sub(c, a))
}

fn normalized_or([nx, ny, nz]: [f32; 3], min_length: f32, fallback: [f32; 3]) -> [f32; 3] {
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    select_value!(len > min_length => [nx / len, ny / len, nz / len]; otherwise fallback)
}

pub(crate) fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    normalized_or(area_normal(a, b, c), 0.0, fallback)
}

pub(super) fn averaged_vertex_normal(sum: [f32; 3], count: f32) -> [f32; 3] {
    normalized_or(
        [sum[0] / count, sum[1] / count, sum[2] / count],
        0.0,
        [0.0, 0.0, 1.0],
    )
}

impl MeshBuffers {
    pub(super) fn accumulate_face_normals(&mut self) -> Vec<u32> {
        let mut counts = vec![0; self.positions.len()];
        self.sum_face_normals(|vertex| counts[vertex] += 1);
        counts
    }

    pub(super) fn recompute_area_weighted_normals(&mut self) {
        self.sum_face_normals(|_| {});
        for n in &mut self.normals {
            *n = normalized_or(*n, 1e-10, [0.0, 0.0, 1.0]);
        }
    }

    fn sum_face_normals(&mut self, mut visit: impl FnMut(usize)) {
        self.normals.clear();
        self.normals.resize(self.positions.len(), [0.0; 3]);
        for tri in self.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| self.positions[tri[i] as usize]);
            let [nx, ny, nz] = area_normal(a, b, c);
            for &vid in tri {
                let e = &mut self.normals[vid as usize];
                e[0] += nx;
                e[1] += ny;
                e[2] += nz;
                visit(vid as usize);
            }
        }
    }

    #[cfg(feature = "extension-module")]
    pub(crate) fn position_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let positions = &self.positions;
        return_if!(positions.is_empty() => None);
        let mut min = positions[0];
        let mut max = positions[0];
        for p in positions.iter() {
            for a in 0..3 {
                apply_if!(p[a] < min[a] => min[a] = p[a]);
                apply_if!(p[a] > max[a] => max[a] = p[a])
            }
        }
        Some((min, max))
    }
}
