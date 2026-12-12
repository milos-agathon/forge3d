// src/viewer/init/lit_init.rs
// Lit compute pipeline initialization for the Viewer

use crate::core::gpu_types::{DeviceSetup as _, descriptor::cube_view_descriptor};
use crate::viewer::render_targets::{Target, TargetKind};
use std::sync::Arc;
use wgpu::{BindGroupLayout, ComputePipeline, Device, Sampler, TextureView};

use crate::core::error::RenderResult;
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, TrackedBuffer};

use super::super::viewer_constants::LIT_WGSL_VERSION;

/// Lit shader source
pub const LIT_SHADER: &str = r#"
struct LitParams {
    // x,y,z = sun_dir_vs, w = sun_intensity
    sun_dir_and_intensity: vec4<f32>,
    // x = ibl_intensity, y = use_ibl (1.0|0.0), z = brdf index, w = pad
    ibl_use_brdf_pad: vec4<f32>,
    // x = roughness [0,1], y = debug_mode (0=off,1=roughness,2=NDF), z/w pad
    debug_extra: vec4<f32>,
};
@group(0) @binding(0) var normal_tex : texture_2d<f32>;
@group(0) @binding(1) var albedo_tex : texture_2d<f32>;
@group(0) @binding(2) var depth_tex  : texture_2d<f32>;
@group(0) @binding(3) var out_tex    : texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var env_cube   : texture_cube<f32>;
@group(0) @binding(5) var env_samp   : sampler;
@group(0) @binding(6) var<uniform> P : LitParams;

const BRDF_LAMBERT: f32 = 0.0;
const BRDF_PHONG: f32 = 1.0;
const BRDF_GGX: f32 = 4.0;
const BRDF_DISNEY: f32 = 6.0;

fn approx_eq(a: f32, b: f32) -> bool { return abs(a - b) < 0.5; }

@compute @workgroup_size(8,8,1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(normal_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let coord = vec2<i32>(gid.xy);
    var n = textureLoad(normal_tex, coord, 0).xyz;
    n = normalize(n);
    let a = textureLoad(albedo_tex, coord, 0).rgb;
    let l = -normalize(P.sun_dir_and_intensity.xyz);
    let rough = clamp(P.debug_extra.x, 0.0, 1.0);
    let dbg = u32(P.debug_extra.y + 0.5);

    if (dbg == 1u) {
        textureStore(out_tex, coord, vec4<f32>(rough, 0.0, 0.0, 1.0));
        return;
    }
    let ndl = max(dot(n, l), 0.0);
    var col = vec3<f32>(0.0);
    if (ndl > 0.0) {
        if (approx_eq(P.ibl_use_brdf_pad.z, BRDF_LAMBERT)) {
            let diffuse = a * (1.0 / 3.14159265);
            col = diffuse * P.sun_dir_and_intensity.w * ndl;
        } else if (approx_eq(P.ibl_use_brdf_pad.z, BRDF_PHONG)) {
            let v = vec3<f32>(0.0, 0.0, 1.0);
            let h = normalize(l + v);
            let shininess = 64.0;
            let spec = pow(max(dot(n, h), 0.0), shininess);
            let spec_c = mix(vec3<f32>(0.04), a, 0.0) * spec;
            let diffuse = a * (1.0 / 3.14159265);
            col = (diffuse + spec_c) * P.sun_dir_and_intensity.w * ndl;
        } else {
            let v = vec3<f32>(0.0, 0.0, 1.0);
            let h = normalize(l + v);
            let n_dot_h = max(dot(n, h), 0.0);
            let v_dot_h = max(dot(v, h), 0.0);
            let r = rough;
            let alpha = r * r;
            let denom = n_dot_h * n_dot_h * (alpha * alpha - 1.0) + 1.0;
            let D = (alpha * alpha) / (3.14159265 * denom * denom + 1e-6);
            let F0 = mix(vec3<f32>(0.04), a, 0.0);
            let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - v_dot_h, 5.0);
            let kS = F;
            let kD = (vec3<f32>(1.0) - kS);
            let diffuse = kD * a * (1.0 / 3.14159265);
            let specular = F * D;
            col = (diffuse + specular) * P.sun_dir_and_intensity.w * ndl;
        }
    }
    col += 0.1 * a;
    if (dbg == 2u) {
        let v = vec3<f32>(0.0, 0.0, 1.0);
        let h = normalize(l + v);
        let n_dot_h = max(dot(n, h), 0.0);
        let alpha = max(1e-3, rough * rough);
        let a2 = alpha * alpha;
        let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
        let D = a2 / max(3.14159265 * denom * denom, 1e-6);
        textureStore(out_tex, coord, vec4<f32>(D, D, D, 1.0));
        return;
    }
    if (P.ibl_use_brdf_pad.y > 0.5) {
        let env = textureSampleLevel(env_cube, env_samp, n, 0.0).rgb;
        col += a * env * P.ibl_use_brdf_pad.x;
    }
    textureStore(out_tex, coord, vec4<f32>(col, 1.0));
}
"#;

/// Resources created during lit pipeline initialization
pub struct LitResources {
    pub layout: BindGroupLayout,
    pub pipeline: ComputePipeline,
    pub uniform: TrackedBuffer,
    pub output: Target,
}

/// Create lit compute pipeline and resources
pub fn create_lit_resources(
    device: &Arc<Device>,
    width: u32,
    height: u32,
) -> RenderResult<(LitResources, (TextureView, Sampler))> {
    use crate::core::gpu_types::{descriptor, layout};
    let lit_bgl = device.bind_group_layout("viewer.lit.bgl", &[
        layout::compute::unfilterable_texture_2d(0),
        layout::compute::unfilterable_texture_2d(1),
        layout::compute::unfilterable_texture_2d(2),
        layout::compute::write_only_texture_2d(3, wgpu::TextureFormat::Rgba8Unorm),
        layout::filterable_cubemap(4, wgpu::ShaderStages::COMPUTE),
        layout::filtering_sampler(5, wgpu::ShaderStages::COMPUTE),
        layout::compute::uniform(6),
    ]);

    let lit_shader = device.registered_shader("viewer.lit.compute.shader", LIT_SHADER);

    let lit_pl =
        device.create_pipeline_layout(&descriptor::pipeline_layout("viewer.lit.pl", &[&lit_bgl]));

    let lit_pipeline =
        crate::core::shader_registry::with_error_scope(device, "viewer.lit.pipeline", || {
            device.compute_entry("viewer.lit.pipeline", &lit_pl, &lit_shader, "cs_main")
        });

    println!("[viewer] lit compute WGSL version {LIT_WGSL_VERSION} compiled");

    let lit_params: [f32; 12] = [
        0.3, 0.6, -1.0, 1.0, // sun_dir_vs.xyz, sun_intensity
        0.6, 1.0, 4.0, 0.0, // ibl_intensity, use_ibl, brdf, pad
        0.5, 0.0, 0.0, 0.0, // roughness, debug_mode, pad, pad
    ];
    let lit_uniform = tracked_updatable_uniform_buffer(
        device,
        "viewer.lit.uniform",
        bytemuck::cast_slice(&lit_params),
    )?;

    // Dummy IBL cube (1x1x6) and sampler
    let dummy_env = device.tracked_sampled_texture(
        "viewer.lit.dummy.env",
        (crate::core::texture_layout::extent_3d(1, 1, 6), wgpu::TextureDimension::D2),
        wgpu::TextureFormat::Rgba8Unorm,
    )?;
    let dummy_env_view = dummy_env.create_view(&cube_view_descriptor(
        "viewer.lit.dummy.env.view",
        wgpu::TextureFormat::Rgba8Unorm,
        None,
    ));
    let dummy_env_sampler =
        device.linear_sampler("viewer.lit.dummy.env.sampler", wgpu::FilterMode::Linear);

    let output = TargetKind::Lit.create(device, width, height)?;
    let lit = LitResources {
        layout: lit_bgl,
        pipeline: lit_pipeline,
        uniform: lit_uniform,
        output,
    };
    Ok((lit, (dummy_env_view, dummy_env_sampler)))
}
