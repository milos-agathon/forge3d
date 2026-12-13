// src/geometry/displacement.rs
// Heightmap and procedural displacement with normal recomputation and bounds growth.
use super::mesh_math::averaged_vertex_normal;
use super::MeshBuffers;

fn recompute_normals(mesh: &mut MeshBuffers) {
    let counts = mesh.accumulate_face_normals();
    for (i, n) in mesh.normals.iter_mut().enumerate() {
        let k = counts[i].max(1) as f32;
        *n = averaged_vertex_normal(*n, k);
    }
}

fn sample_height_bilinear(hm: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let uu = u.clamp(0.0, 1.0) * ((w - 1) as f32);
    let vv = v.clamp(0.0, 1.0) * ((h - 1) as f32);
    let x0 = uu.floor() as usize;
    let y0 = vv.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = uu - x0 as f32;
    let ty = vv - y0 as f32;
    let h00 = hm[y0 * w + x0];
    let h10 = hm[y0 * w + x1];
    let h01 = hm[y1 * w + x0];
    let h11 = hm[y1 * w + x1];
    crate::terrain::masked_height::bilinear([h00, h10, h01, h11], tx, ty)
}

pub fn displace_heightmap(
    mesh: &mut MeshBuffers,
    heightmap: &[f32],
    w: usize,
    h: usize,
    scale: f32,
    uv_space: bool,
) {
    // Ensure normals present for displacement direction
    apply_if!(mesh.normals.len() != mesh.positions.len() => recompute_normals(mesh));
    let_or!(Some((min, max)) = mesh.position_bounds() => return);
    let dx = (max[0] - min[0]).abs().max(1e-8);
    let dy = (max[1] - min[1]).abs().max(1e-8);
    let use_uv = uv_space && mesh.uvs.len() == mesh.positions.len();
    let uvs_copy = if use_uv { Some(mesh.uvs.clone()) } else { None };
    let mut missing = Vec::new();
    for (i, p) in mesh.positions.iter_mut().enumerate() {
        let (u, v) = if let (true, Some(ref uvc)) = (use_uv, &uvs_copy) {
            let uv = uvc[i];
            (uv[0], uv[1])
        } else {
            ((p[0] - min[0]) / dx, (p[1] - min[1]) / dy)
        };
        let hval = sample_height_bilinear(heightmap, w, h, u, v);
        exit_if!(!hval.is_finite() => missing.push(i as u32); continue);
        let n = mesh.normals[i];
        p[0] += n[0] * hval * scale;
        p[1] += n[1] * hval * scale;
        p[2] += n[2] * hval * scale;
    }
    apply_if!(!missing.is_empty() =>
        mesh.indices = mesh
        .indices
        .chunks_exact(3)
        .filter(|tri| tri.iter().all(|id| missing.binary_search(id).is_err()))
        .flatten()
        .copied()
        .collect());
    // Update normals after displacement
    recompute_normals(mesh);
}

pub fn displace_procedural(mesh: &mut MeshBuffers, amplitude: f32, frequency: f32) {
    apply_if!(mesh.normals.len() != mesh.positions.len() => recompute_normals(mesh));
    for (i, p) in mesh.positions.iter_mut().enumerate() {
        let n = mesh.normals[i];
        let s = (p[0] * frequency).sin() * (p[1] * frequency).cos() * amplitude;
        p[0] += n[0] * s;
        p[1] += n[1] * s;
        p[2] += n[2] * s;
    }
    recompute_normals(mesh);
}
