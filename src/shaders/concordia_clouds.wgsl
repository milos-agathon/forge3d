// A cloud layer above the terrain. One density function drives both passes:
// cs_cloud_draw marches it along the view ray, and cs_cloud_shadow marches it
// from the ground toward the sun, so every shadow belongs to a visible cloud.

struct CloudLayerUniforms {
    inv_view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    sun: vec4<f32>,       // xyz: direction to the sun, w: shadow strength
    sunlight: vec4<f32>,  // rgb: exposed sun irradiance, w: coverage
    skylight: vec4<f32>,  // rgb: exposed mean sky radiance, w: extinction per world unit
    slab: vec4<f32>,      // base z, top z, terrain span, width of one cloud
    offset: vec4<f32>,    // xy: drift in cloud widths
    heights: vec4<f32>,   // DEM minimum, maximum, centre, vertical scale
    march: vec4<u32>,     // view steps, frame index
}

@group(0) @binding(0) var<uniform> layer: CloudLayerUniforms;
@group(0) @binding(1) var heightmap: texture_2d<f32>;
@group(0) @binding(2) var shadow_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var color_in: texture_2d<f32>;
@group(0) @binding(4) var depth_in: texture_2d<f32>;
@group(0) @binding(5) var color_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var noise_volume: texture_3d<f32>;
@group(0) @binding(7) var noise_sampler: sampler;
@group(0) @binding(8) var noise_out: texture_storage_3d<rgba8unorm, write>;

// Lattice cells of the coarsest octave across the repeating noise volume.
const TILE: i32 = 8;
const RIM: f32 = 0.25;
const SUN_STEPS: i32 = 6;
const SHADOW_STEPS: i32 = 32;
// The octaves below reflect 0.31 of the light on a thick layer. Two-stream
// theory gives 0.75 for its optical depth of 40 and an asymmetry of 0.85.
const SCATTER_GAIN: f32 = 2.4;

fn saturate1(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }

// Integer hash, so every GPU draws the same clouds.
fn slope(cell: vec3<i32>, period: i32, f: vec3<f32>) -> f32 {
    var v = vec3<u32>((cell + period) % period) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return dot(vec3<f32>(v >> vec3<u32>(8u)) / 8388607.5 - 1.0, f);
}

// Gradient noise, about -0.6 to 0.6, that repeats every `period` cells.
fn noise(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let e = vec2<i32>(0, 1);
    let g = vec2<f32>(0.0, 1.0);
    let x00 = mix(slope(i, period, f), slope(i + e.yxx, period, f - g.yxx), u.x);
    let x10 = mix(slope(i + e.xyx, period, f - g.xyx), slope(i + e.yyx, period, f - g.yyx), u.x);
    let x01 = mix(slope(i + e.xxy, period, f - g.xxy), slope(i + e.yxy, period, f - g.yxy), u.x);
    let x11 = mix(slope(i + e.xyy, period, f - g.xyy), slope(i + e.yyy, period, f - g.yyy), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Bake the noise once: x places the clouds, y billows their surface.
@compute @workgroup_size(4, 4, 4)
fn cs_cloud_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(noise_out);
    if (any(gid >= size)) { return; }
    let p = (vec3<f32>(gid) + 0.5) / vec3<f32>(size) * f32(TILE);
    // The absolute value folds the noise into round billows with sharp creases.
    let billows = abs(noise(p, TILE)) + 0.5 * abs(noise(p * 2.0, 2 * TILE)) + 0.25 * abs(noise(p * 4.0, 4 * TILE));
    textureStore(noise_out, gid, vec4<f32>(noise(p, TILE) + 0.5, billows, 0.0, 1.0));
}

// Read the volume at a position in cells of its coarsest octave.
fn baked(p: vec3<f32>) -> vec2<f32> {
    return textureSampleLevel(noise_volume, noise_sampler, p / f32(TILE), 0.0).xy;
}

// Cloud density in [0, 1] at a world position.
fn density(p: vec3<f32>) -> f32 {
    let h = (p.z - layer.slab.x) / (layer.slab.y - layer.slab.x);
    let edge = 0.5 - max(abs(p.x), abs(p.y)) / layer.slab.z;
    let coverage = layer.sunlight.w;
    if (h <= 0.0 || h >= 1.0 || edge <= 0.0 || coverage <= 0.0) { return 0.0; }
    let q = vec3<f32>(p.xy, p.z - layer.slab.x) / layer.slab.w + vec3<f32>(layer.offset.xy, 0.0);
    // Bend the lookup so that no outline follows the noise lattice, and add a
    // second scale without a common period so that the pattern does not repeat.
    let bend = q.xy + 0.7 * (baked(vec3<f32>(q.yx * 0.9, 5.5)).x - 0.5);
    let weather = baked(vec3<f32>(bend, 0.5)).x + 0.5 * baked(vec3<f32>(bend.yx * 2.1, 3.5)).x - 0.75;
    // Spread the noise evenly, so that coverage reads as a share of the sky.
    // The erosion below eats every rim up to a heart of about RIM.
    let spread = smoothstep(-0.5, 0.5, weather);
    let heart = saturate1(mix(1.0, RIM, (1.0 - spread) / coverage)) * smoothstep(0.0, 0.15, edge);
    if (heart <= 0.0) { return 0.0; }
    // A flat base, and towers that rise unevenly toward the heart of the cloud.
    let tower = 1.6 * baked(vec3<f32>(q.xy * 2.3, 2.5)).x;
    let crown = clamp(mix(0.25, 1.1, heart) * tower, 0.25, 1.0);
    let profile = smoothstep(0.0, 0.15, h) * (1.0 - smoothstep(0.2 * crown, crown, h));
    let body = smoothstep(0.0, 0.6, heart) * profile;
    if (body <= 0.0) { return 0.0; }
    let billows = 0.7 * baked(q * 4.0).y + 0.3 * baked(q.zxy * 13.0).y;
    let shape = saturate1(body - 0.6 * (1.0 - 1.7 * billows));
    // Thin at the rim, solid at the heart.
    return shape * shape * (3.0 - 2.0 * shape) * mix(0.4, 1.0, h);
}

// Optical depth from p to the top of the layer, toward the sun.
fn sun_depth(p: vec3<f32>, steps: i32) -> f32 {
    let reach = (layer.slab.y - p.z) / layer.sun.z;
    var sum = 0.0;
    var last = 0.0;
    for (var i = 1; i <= steps; i++) {
        // Quadratic spacing: the nearest cloud shades the most.
        let s = f32(i) / f32(steps);
        let t = reach * s * s;
        sum += density(p + layer.sun.xyz * 0.5 * (t + last)) * (t - last);
        last = t;
    }
    return sum * layer.skylight.w;
}

// World z of the terrain, sampled on its grid points as the mesh is.
fn ground(xy: vec2<f32>) -> f32 {
    let last = textureDimensions(heightmap) - 1u;
    let p = clamp(xy / layer.slab.z + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(last);
    let i = vec2<u32>(p);
    let j = min(i + 1u, last);
    let f = fract(p);
    let low = mix(textureLoad(heightmap, i, 0).r, textureLoad(heightmap, vec2<u32>(j.x, i.y), 0).r, f.x);
    let high = mix(textureLoad(heightmap, vec2<u32>(i.x, j.y), 0).r, textureLoad(heightmap, j, 0).r, f.x);
    let height = clamp(mix(low, high, f.y), layer.heights.x, layer.heights.y);
    return (height - layer.heights.z) * layer.heights.w;
}

// Depth from a near plane of 0.1 is tens of metres coarse a few kilometres
// away, which cuts a cloud into stripes where it meets a slope. If the DEM
// crosses the ray within that error, take the crossing. A surface farther from
// the ground than that, such as a tall building, keeps its own depth.
fn refine_hit(origin: vec3<f32>, direction: vec3<f32>, hit: f32, error: f32) -> f32 {
    var above = max(hit - error, 0.0);
    var below = hit + error;
    let a = origin + direction * above;
    let b = origin + direction * below;
    if (a.z <= ground(a.xy) || b.z >= ground(b.xy)) { return hit; }
    for (var i = 0; i < 8; i++) {
        let middle = 0.5 * (above + below);
        let p = origin + direction * middle;
        if (p.z > ground(p.xy)) { above = middle; } else { below = middle; }
    }
    return above;
}

fn henyey_greenstein(cosine: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (12.566370614 * pow(max(1.0 + g2 - 2.0 * g * cosine, 1e-4), 1.5));
}

// Sunlight scattered toward the eye. Each octave stands for light that has
// scattered more often: weaker, less attenuated and less directional
// (Wrenninge et al., "Oz: The Great and Volumetric", 2013).
fn scattered_sun(depth: f32, cosine: f32) -> f32 {
    var sum = 0.0;
    var k = 1.0;
    for (var i = 0; i < 6; i++) {
        let phase = 0.5 * (henyey_greenstein(cosine, 0.7 * k) + henyey_greenstein(cosine, -0.2 * k));
        sum += k * phase * exp(-depth * k);
        k *= 0.5;
    }
    return sum * SCATTER_GAIN;
}

@compute @workgroup_size(8, 8, 1)
fn cs_cloud_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(shadow_out);
    if (any(gid.xy >= size)) { return; }
    // The field and the DEM share the terrain UV.
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let xy = (uv - 0.5) * layer.slab.z;
    let foot = vec3<f32>(xy, ground(xy));
    var visibility = 1.0;
    // Ground above the layer stays lit, and a sun below the horizon casts nothing.
    if (layer.sun.z > 0.01 && foot.z < layer.slab.y) {
        let enter = max(layer.slab.x - foot.z, 0.0) / layer.sun.z;
        let step = ((layer.slab.y - foot.z) / layer.sun.z - enter) / f32(SHADOW_STEPS);
        var sum = 0.0;
        for (var i = 0; i < SHADOW_STEPS; i++) {
            sum += density(foot + layer.sun.xyz * (enter + (f32(i) + 0.5) * step));
        }
        visibility = 1.0 - layer.sun.w * (1.0 - exp(-sum * step * layer.skylight.w));
    }
    textureStore(shadow_out, gid.xy, vec4<f32>(vec3<f32>(visibility), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_cloud_draw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(color_in);
    if (any(gid.xy >= size)) { return; }
    let color = textureLoad(color_in, gid.xy, 0);
    let ndc = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let near_h = layer.inv_proj * vec4<f32>(ndc, 0.0, 1.0);
    let far_h = layer.inv_proj * vec4<f32>(ndc, 1.0, 1.0);
    let near = near_h.xyz / near_h.w;
    let far = far_h.xyz / far_h.w;
    let origin = (layer.inv_view * vec4<f32>(near, 1.0)).xyz;
    let direction = (layer.inv_view * vec4<f32>(normalize(far - near), 0.0)).xyz;
    // Linear depth 0 marks the background, which lies behind every cloud.
    let depth = textureLoad(depth_in, gid.xy, 0).r;
    var limit = distance(near, far);
    if (depth > 0.0) {
        let scale = limit / (near.z - far.z);
        // Two steps of a 32-bit depth just below 1, as a distance in view space,
        // and two DEM cells, because the drawn mesh is not exactly the DEM.
        let step = 2.0 * exp2(-24.0) * depth * depth / -near.z;
        let cell = layer.slab.z / f32(textureDimensions(heightmap).x);
        limit = refine_hit(origin, direction, (depth + near.z) * scale, step * scale + 2.0 * cell);
    }

    // Clip the ray to the box the layer fills above the terrain.
    let half_span = 0.5 * layer.slab.z;
    let safe = select(direction, vec3<f32>(1e-6), abs(direction) < vec3<f32>(1e-6));
    let a = (vec3<f32>(-half_span, -half_span, layer.slab.x) - origin) / safe;
    let b = (vec3<f32>(half_span, half_span, layer.slab.y) - origin) / safe;
    let entry = min(a, b);
    let leave = max(a, b);
    let start = max(max(entry.x, entry.y), max(entry.z, 0.0));
    let end = min(min(leave.x, leave.y), min(leave.z, limit));

    var light = vec3<f32>(0.0);
    var through = 1.0;
    if (end > start) {
        let steps = i32(layer.march.x);
        let step = (end - start) / f32(steps);
        // Interleaved gradient noise trades step banding for fine grain.
        let pixel = vec2<f32>(gid.xy) + 5.588238 * f32(layer.march.y);
        let jitter = fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
        let cosine = dot(direction, layer.sun.xyz);
        for (var i = 0; i < steps; i++) {
            let p = origin + direction * (start + (f32(i) + jitter) * step);
            let amount = density(p);
            if (amount <= 0.0) { continue; }
            var sun = 0.0;
            if (layer.sun.z > 0.01) { sun = scattered_sun(sun_depth(p, SUN_STEPS), cosine); }
            let h = (p.z - layer.slab.x) / (layer.slab.y - layer.slab.x);
            let source = layer.sunlight.rgb * sun + layer.skylight.rgb * mix(0.35, 0.9, h);
            let kept = exp(-amount * layer.skylight.w * step);
            light += through * (1.0 - kept) * source;
            through *= kept;
            if (through < 0.01) { through = 0.0; break; }
        }
    }
    textureStore(color_out, gid.xy, vec4<f32>(color.rgb * through + light, color.a));
}
