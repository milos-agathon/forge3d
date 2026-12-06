// terrain_shadow_depth.wgsl
// Depth-only terrain rendering for CSM shadow passes
// Renders terrain heightmap as a tessellated grid from light's perspective

// Shadow pass uniforms (per-cascade)
// Size: 112 bytes - must match Rust struct exactly
struct ShadowPassUniforms {
    // Light view-projection matrix for this cascade (64 bytes)
    light_view_proj: mat4x4<f32>,
    // Terrain params: (terrain_span, z_scale, min_h, max_h) (16 bytes)
    terrain_params: vec4<f32>,
    // Grid params: (grid size (0=DEM), Y-up flag, _pad, _pad) (16 bytes)
    grid_params: vec4<f32>,
    // Height curve params: (mode, strength, power, _pad) (16 bytes)
    // mode: 0=linear, 1=pow, 2=smoothstep, 3=lut
    height_curve: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u_shadow: ShadowPassUniforms;

@group(0) @binding(1)
var height_tex: texture_2d<f32>;

@group(0) @binding(2)
var height_samp: sampler;

@group(0) @binding(3)
var height_curve_lut_tex: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

fn height_curve_lut_sample(t: f32) -> f32 {
    let dims = textureDimensions(height_curve_lut_tex, 0);
    let max_x = max(i32(dims.x) - 1, 0);
    let u = clamp(t, 0.0, 1.0);
    let x = i32(round(u * f32(max_x)));
    return textureLoad(height_curve_lut_tex, vec2<i32>(x, 0), 0).r;
}

// Keep the shadow caster on the same portable R32Float sampling path as the
// visible terrain. R32Float is not filterable on every supported adapter, so
// reconstruct bilinear filtering explicitly instead of relying on a sampler.
fn shadow_height_footprint(uv: vec2<f32>) -> vec3<f32> {
    let dimensions = textureDimensions(height_tex, 0);
    let max_x = max(i32(dimensions.x) - 1, 0);
    let max_y = max(i32(dimensions.y) - 1, 0);
    let texel_x = det_barrier(clamp(uv.x, 0.0, 1.0) * f32(max_x));
    let texel_y = det_barrier(clamp(uv.y, 0.0, 1.0) * f32(max_y));
    let x0 = i32(floor(texel_x));
    let y0 = i32(floor(texel_y));
    let x1 = clamp(x0 + 1, 0, max_x);
    let y1 = clamp(y0 + 1, 0, max_y);
    let blend = clamp(
        vec2<f32>(texel_x - f32(x0), texel_y - f32(y0)),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );

    let h00 = textureLoad(height_tex, vec2<i32>(x0, y0), 0).rg;
    let h10 = textureLoad(height_tex, vec2<i32>(x1, y0), 0).rg;
    let h01 = textureLoad(height_tex, vec2<i32>(x0, y1), 0).rg;
    let h11 = textureLoad(height_tex, vec2<i32>(x1, y1), 0).rg;
    return height_footprint(h00, h10, h01, h11, blend);
}

fn sample_height_bilinear(uv: vec2<f32>) -> f32 {
    return shadow_height_footprint(uv).x;
}

/// Apply height curve to normalized height value (matching main shader exactly)
/// t: input normalized height [0, 1]
/// Returns: curved normalized height [0, 1]
fn apply_height_curve(t: f32) -> f32 {
    let mode = u32(u_shadow.height_curve.x + 0.5);
    let strength = clamp(u_shadow.height_curve.y, 0.0, 1.0);

    if (strength <= 0.0) {
        return t;
    }

    var curved = t;
    if (mode == 1u) {
        let power = max(u_shadow.height_curve.z, 0.01);
        curved = det_pow(t, power);
    } else if (mode == 2u) {
        curved = det_barrier(t * t) * (3.0 - det_barrier(2.0 * t));
    } else if (mode == 3u) {
        curved = height_curve_lut_sample(t);
    }

    return det_mix(t, curved, strength);
}

/// Vertex shader for shadow depth pass
/// Uses vertex_index to generate a grid of vertices covering the terrain
@vertex
fn vs_shadow(@builtin(vertex_index) vertex_id: u32) -> VertexOutput {
    det_seed(f32(vertex_id));
    var out: VertexOutput;
    
    // Extract parameters in the order uploaded by the native terrain renderer.
    let terrain_span = u_shadow.terrain_params.x;
    let z_scale = u_shadow.terrain_params.y;
    let height_min = u_shadow.terrain_params.z;
    let height_max = u_shadow.terrain_params.w;
    // x/y are the caster grid the terrain renderer passes (the visible mesh's
    // own grid in every mesh mode); z carries the second dimension so a
    // non-square DEM keeps its aspect. A zero grid falls back to the texture.
    var grid_res = vec2<u32>(u32(u_shadow.grid_params.x), u32(u_shadow.grid_params.z));
    if (grid_res.x < 2u || grid_res.y < 2u) {
        grid_res = max(textureDimensions(height_tex, 0), vec2<u32>(2u));
    }
    
    // Decode vertex position from index
    // Six vertices per quad in a width-by-height grid.
    let quads_per_row = grid_res.x - 1u;
    
    // Which quad and which vertex within the quad
    let triangle_idx = vertex_id / 3u;
    let vertex_in_tri = vertex_id % 3u;
    let quad_idx = triangle_idx / 2u;
    let tri_in_quad = triangle_idx % 2u;
    
    let quad_x = quad_idx % quads_per_row;
    let quad_y = quad_idx / quads_per_row;
    
    // Vertex offsets for the two triangles in a quad.
    // This triangulation must match the visible mesh in
    // terrain_pbr_pom.wgsl exactly: (0,0),(1,0),(1,1) and (0,0),(1,1),(0,1).
    // The mesh and the caster previously split each cell along *opposite*
    // diagonals, so on a saddle cell the caster sat at the far corner's height
    // while the drawn surface was at the near corner's — up to the full relief
    // of false occlusion.
    var dx: u32;
    var dy: u32;
    if (tri_in_quad == 0u) {
        // First triangle: (0,0), (1,0), (1,1)
        if (vertex_in_tri == 0u) { dx = 0u; dy = 0u; }
        else if (vertex_in_tri == 1u) { dx = 1u; dy = 0u; }
        else { dx = 1u; dy = 1u; }
    } else {
        // Second triangle: (0,0), (1,1), (0,1)
        if (vertex_in_tri == 0u) { dx = 0u; dy = 0u; }
        else if (vertex_in_tri == 1u) { dx = 1u; dy = 1u; }
        else { dx = 0u; dy = 1u; }
    }
    
    let grid_x = quad_x + dx;
    let grid_y = quad_y + dy;
    
    // Convert grid position to UV [0,1]
    let uv = vec2<f32>(
        det_div(f32(grid_x), f32(grid_res.x - 1u)),
        det_div(f32(grid_y), f32(grid_res.y - 1u))
    );
    
    let h_raw = det_barrier(sample_height_bilinear(uv));
    
    // Match terrain_pbr_pom.wgsl::normalize_for_shadow exactly.
    let world_xy = (uv - vec2<f32>(0.5)) * terrain_span;
    let height_range = max(height_max - height_min, 1e-6);
    let height_normalized = clamp(det_div(h_raw - height_min, height_range), 0.0, 1.0);
    let height_curved = det_barrier(apply_height_curve(height_normalized));
    // The shadow slab lives in *metre relief*, centred on zero — never the
    // 1-metre z_scale compression: a sun ray exits a z_scale-thick slab after
    // a few metres of horizontal travel, so nothing could ever occlude
    // anything and shadows silently never appeared. The fragment's
    // normalize_for_shadow reconstructs the identical formula.
    let world_z = det_barrier((height_curved - 0.5) * height_range) * z_scale;
    let world_height = det_mix(height_min, height_max, height_curved) * z_scale;
    let world_pos = select(
        vec3<f32>(world_xy.x, world_xy.y, world_z),
        vec3<f32>(world_xy.x, world_height, world_xy.y),
        u_shadow.grid_params.y != 0.0,
    );
    
    // Transform to light clip space
    out.clip_position = det_mat4_mul_vec4(
        u_shadow.light_view_proj,
        vec4<f32>(world_pos, 1.0),
    );
    
    out.uv = uv;
    return out;
}

/// Fragment shader for shadow depth pass
/// No color output - depth is written automatically
@fragment
fn fs_shadow(in: VertexOutput) {
    det_seed(in.clip_position.x);
    if (textureNumLevels(height_tex) > 1u && shadow_height_footprint(in.uv).y < 0.5) {
        discard;
    }
}
