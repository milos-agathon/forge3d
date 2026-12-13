// src/geometry/curves.rs
// Curve & Tube primitives (F17)
use glam::Vec3;

use super::MeshBuffers;

fn safe_normal_from_tangent(t: Vec3, hint_up: Vec3) -> (Vec3, Vec3) {
    let mut n = hint_up.cross(t);
    if n.length_squared() < 1e-6 {
        // choose another hint
        n = Vec3::Y.cross(t);
        apply_if!(n.length_squared() < 1e-6 => n = Vec3::X.cross(t))
    }
    n = n.normalize();
    let b = t.cross(n).normalize();
    (n, b)
}

fn join_side_vector(i: usize, path: &[[f32; 3]], up: Vec3, style: &str, miter_limit: f32) -> Vec3 {
    let n = path.len();
    // Compute side vectors for prev and next segments
    let p_im1 = select_value!(i > 0 => Vec3::from(path[i - 1]); otherwise Vec3::from(path[i]));
    let p_i = Vec3::from(path[i]);
    let p_ip1 = select_value!(i + 1 < n => Vec3::from(path[i + 1]); otherwise Vec3::from(path[i]));
    let t_prev = (p_i - p_im1).normalize_or_zero();
    let t_next = (p_ip1 - p_i).normalize_or_zero();
    // Side vectors from frames (use in-plane normals to offset ribbon width)
    let (n_prev, _) = safe_normal_from_tangent(
        select_value!(t_prev.length_squared() > 0.0 => t_prev; otherwise t_next),
        up,
    );
    let (n_next, _) = safe_normal_from_tangent(
        select_value!(t_next.length_squared() > 0.0 => t_next; otherwise t_prev),
        up,
    );
    let s = (n_prev + n_next).normalize_or_zero();
    if s.length_squared() == 0.0 {
        return n_next; // straight or degenerate; fallback
    }
    match style {
        "bevel" => s, // no extra lengthening
        "round" => {
            // Use bisector length scaled modestly based on bisector alignment
            let denom = s.dot(n_next).abs().max(1e-6);
            let scale = (1.0 / denom).min(miter_limit.max(1.0));
            s * scale
        }
        "miter" => {
            // Scale by segment angle: 1 + (1 - |cos(theta)|), theta between t_prev and t_next
            // This yields >1 for sharp corners and ~1 for near-colinear segments.
            let cosang = t_prev.dot(t_next).clamp(-1.0, 1.0);
            let mut scale = 1.0 + (1.0 - cosang.abs());
            scale = scale.min(miter_limit.max(1.0));
            s * scale
        }
        _ => s,
    }
}

fn path_uv_lengths(path: &[[f32; 3]]) -> (Vec<f32>, f32) {
    // Precompute cumulative length for UVs
    let mut lengths = vec![0.0f32; path.len()];
    for i in 1..path.len() {
        let a = Vec3::from(path[i - 1]);
        let b = Vec3::from(path[i]);
        lengths[i] = lengths[i - 1] + (b - a).length();
    }
    let total_len = lengths.last().copied().unwrap_or(1.0).max(1e-8);
    (lengths, total_len)
}

pub fn generate_ribbon(
    path: &[[f32; 3]],
    width_start: f32,
    width_end: f32,
    join_style: &str,
    miter_limit: f32,
    join_styles: Option<&[u8]>, // 0=miter,1=bevel,2=round per vertex
) -> MeshBuffers {
    let mut mesh = MeshBuffers::new();
    return_if!(path.len() < 2 => mesh);
    let (lengths, total_len) = path_uv_lengths(path);

    let up = Vec3::Z;
    // Two verts per point
    mesh.positions.reserve(path.len() * 2);
    mesh.normals.reserve(path.len() * 2);
    mesh.uvs.reserve(path.len() * 2);

    for (i, p) in path.iter().enumerate() {
        let p0 = if i == 0 { *p } else { path[i - 1] };
        let p1 = if i == path.len() - 1 { *p } else { path[i + 1] };
        let t = (Vec3::from(p1) - Vec3::from(p0)).normalize_or_zero();
        let (n, _b) = safe_normal_from_tangent(t, up);
        let style_sel: &str = if let Some(arr) = join_styles {
            if i < arr.len() {
                match arr[i] {
                    1 => "bevel",
                    2 => "round",
                    _ => join_style,
                }
            } else {
                join_style
            }
        } else {
            join_style
        };
        let s = join_side_vector(i, path, up, style_sel, miter_limit); // side vector across ribbon
        let alpha = (i as f32) / ((path.len() - 1) as f32);
        let width = width_start * (1.0 - alpha) + width_end * alpha;
        let half = 0.5 * width;
        let center = Vec3::from(*p);
        let left = center - s * half;
        let right = center + s * half;
        mesh.positions.push(left.into());
        mesh.positions.push(right.into());
        // Normal facing using computed n
        let normal = n;
        mesh.normals.push(normal.into());
        mesh.normals.push(normal.into());
        let u = lengths[i] / total_len;
        mesh.uvs.push([u, 0.0]);
        mesh.uvs.push([u, 1.0]);
    }

    // Indices (two tris per segment)
    for i in 0..(path.len() - 1) {
        let a0 = (i * 2) as u32;
        let a1 = a0 + 1;
        let b0 = a0 + 2;
        let b1 = a0 + 3;
        extend_slices!(mesh.indices; &[a0, b0, b1], &[a0, b1, a1]);
    }

    mesh
}

pub fn generate_tube(
    path: &[[f32; 3]],
    radius_start: f32,
    radius_end: f32,
    radial_segments: u32,
    cap_ends: bool,
) -> MeshBuffers {
    let mut mesh = MeshBuffers::new();
    return_if!(path.len() < 2 || radial_segments < 3 => mesh);
    let rs = radial_segments as usize;

    let (lengths, total_len) = path_uv_lengths(path);
    let last = path.len() - 1;

    // Initial frame
    let up = Vec3::Z;
    let first_tangent = (Vec3::from(path[1]) - Vec3::from(path[0])).normalize_or_zero();
    let mut previous_tangent = first_tangent;
    let (mut normal, mut bitangent) = safe_normal_from_tangent(first_tangent, up);

    // Generate rings while parallel-transporting the frame.
    for (i, &point) in path.iter().enumerate() {
        let center = Vec3::from(point);
        let alpha = (i as f32) / ((path.len() - 1) as f32);
        let radius = radius_start * (1.0 - alpha) + radius_end * alpha;
        if i > 0 {
            let tangent = select_value! {
                i < last => (Vec3::from(path[i + 1]) - center).normalize_or_zero();
                otherwise (center - Vec3::from(path[i - 1])).normalize_or_zero(),
            };
            // Project the previous normal onto the plane orthogonal to the current tangent.
            let projected = (normal - tangent * normal.dot(tangent)).normalize_or_zero();
            if projected.length_squared() < 1e-6 {
                (normal, bitangent) = safe_normal_from_tangent(tangent, up);
            } else {
                normal = projected;
                bitangent = tangent.cross(normal).normalize_or_zero();
                apply_if!(bitangent.length_squared() < 1e-6 =>
                    bitangent = previous_tangent.cross(normal).normalize_or_zero());
            }
            previous_tangent = tangent;
        }
        for s in 0..rs {
            let phi = (s as f32) / (rs as f32) * std::f32::consts::TAU;
            let dir = normal * phi.cos() + bitangent * phi.sin();
            let pos = center + dir * radius;
            mesh.positions.push(pos.into());
            mesh.normals.push(dir.normalize().into());
            let u = lengths[i] / total_len;
            let v = (s as f32) / (rs as f32);
            mesh.uvs.push([u, v]);
        }
    }

    // Connect rings. Vertex indices retain their u32 representation.
    let ring_base = |ring: usize| (ring * rs) as u32 as usize;
    for i in 0..last {
        let a = ring_base(i);
        let b = ring_base(i + 1);
        for s in 0..rs {
            let s0 = s;
            let s1 = (s + 1) % rs;
            let a0 = (a + s0) as u32;
            let a1 = (a + s1) as u32;
            let b0 = (b + s0) as u32;
            let b1 = (b + s1) as u32;
            extend_slices!(mesh.indices; &[a0, b0, b1], &[a0, b1, a1]);
        }
    }

    if cap_ends {
        // The start and end caps have opposite winding.
        for (ring, normal, uv, order) in [
            (0, -first_tangent, [0.0, 0.0], [1, 0]),
            (last, previous_tangent, [1.0, 1.0], [0, 1]),
        ] {
            let base = ring_base(ring);
            let center = mesh.positions.len() as u32;
            mesh.positions.push(path[ring]);
            mesh.normals.push(normal.into());
            mesh.uvs.push(uv);
            for s in 0..rs {
                let edge = [(base + s) as u32, (base + (s + 1) % rs) as u32];
                mesh.indices
                    .extend_from_slice(&[center, edge[order[0]], edge[order[1]]]);
            }
        }
    }

    mesh
}
