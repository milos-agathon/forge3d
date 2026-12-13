// One radial light. The falloff is shared by the standalone and Scene draws.
struct SoftLightRadiusUniforms {
    light_position: vec3<f32>,
    light_intensity: f32,
    inner_radius: f32,
    outer_radius: f32,
    falloff_exponent: f32,
    edge_softness: f32,
    light_color: vec3<f32>,
    enabled: f32,
    falloff_mode: u32,
    shadow_softness: f32,
    _pad0: f32,
    _pad1: f32,
}

struct Camera {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> light: SoftLightRadiusUniforms;
@group(0) @binding(1) var depth_texture: texture_2d<f32>;
@group(0) @binding(2) var depth_sampler: sampler;
@group(0) @binding(3) var<uniform> camera: Camera;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return VertexOutput(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), uv);
}

fn contribution(world: vec3<f32>) -> vec3<f32> {
    let d = distance(world, light.light_position);
    if light.enabled < 0.5 || d >= light.outer_radius {
        return vec3<f32>(0.0);
    }
    var weight = 1.0;
    if d > light.inner_radius {
        let t = (d - light.inner_radius) / (light.outer_radius - light.inner_radius);
        switch light.falloff_mode {
            case 1u: { weight = pow(1.0 - t, light.falloff_exponent); }
            case 2u: { weight = 1.0 - t * t * t; }
            case 3u: { weight = exp(-light.falloff_exponent * t); }
            default: { weight = 1.0 - t; }
        }
    }
    let edge = light.edge_softness;
    if edge > 0.0 {
        weight *= 1.0 - smoothstep(light.inner_radius - edge, light.outer_radius + edge, d);
    }
    return light.light_color * (weight * light.light_intensity);
}

// Standalone Rust API. Its supplied red-channel texture represents a
// normalised volume spanning [-100, 100] in XY and [-50, 50] in Z.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let depth = textureSample(depth_texture, depth_sampler, in.uv).r;
    let world = vec3<f32>((in.uv - 0.5) * 200.0, depth * 100.0 - 50.0);
    return vec4<f32>(contribution(world), 1.0);
}

// Scene writes positive linear view depth in the normal target's alpha.
// The view is a rigid look-at transform, so transpose undoes its rotation.
@fragment
fn fs_scene(in: VertexOutput) -> @location(0) vec4<f32> {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), 0).a;
    if depth <= 0.0 {
        discard;
    }
    let ndc = in.uv * 2.0 - 1.0;
    let scale = vec2<f32>(camera.proj[0].x, camera.proj[1].y);
    let view_pos = depth * vec3<f32>(ndc / scale, -1.0);
    let view = camera.view;
    let rotation = mat3x3<f32>(view[0].xyz, view[1].xyz, view[2].xyz);
    let world = transpose(rotation) * (view_pos - view[3].xyz);
    return vec4<f32>(contribution(world), 0.0);
}
