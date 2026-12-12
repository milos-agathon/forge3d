// src/viewer/init/gbuffer_init.rs
// GBuffer pipeline initialization for the Viewer

use crate::core::gpu_types::DeviceSetup as _;
use crate::viewer::{render_targets::{Target, TargetKind}, viewer_types::PackedVertex};
use std::sync::Arc;
use wgpu::{BindGroup, BindGroupLayout, Device, RenderPipeline, Sampler, TextureView};

use crate::core::{error::RenderResult, resource_tracker::{TrackedBuffer, TrackedTexture}};
use crate::core::screen_space_effects::ScreenSpaceEffectsManager;

/// Resources created during GBuffer initialization
#[derive(Default)]
pub struct GBufferResources {
    pub geom_bind_group_layout: Option<BindGroupLayout>,
    pub geom_pipeline: Option<RenderPipeline>,
    pub object_overlay_pipeline: Option<RenderPipeline>,
    pub geom_camera_buffer: Option<TrackedBuffer>,
    pub geom_bind_group: Option<BindGroup>,
    pub z_texture: Option<TrackedTexture>,
    pub z_view: Option<TextureView>,
    pub albedo_texture: Option<TrackedTexture>,
    pub albedo_view: Option<TextureView>,
    pub albedo_sampler: Option<Sampler>,
    pub comp_bind_group_layout: Option<BindGroupLayout>,
    pub comp_pipeline: Option<RenderPipeline>,
}

/// GBuffer geometry shader source
pub const GBUFFER_GEOM_SHADER: &str = r#"
struct Camera {
    view : mat4x4<f32>,
    proj : mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> uCam : Camera;
@group(0) @binding(1) var tAlbedo : texture_2d<f32>;
@group(0) @binding(2) var sAlbedo : sampler;

struct VSIn {
    @location(0) pos : vec3<f32>,
    @location(1) nrm : vec3<f32>,
    @location(2) uv  : vec2<f32>,
    @location(3) rough_metal : vec2<f32>,
};
struct VSOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) v_nrm_vs : vec3<f32>,
    @location(1) v_depth_vs : f32,
    @location(2) v_uv : vec2<f32>,
    @location(3) v_rough_metal : vec2<f32>,
};

@vertex
fn vs_main(inp: VSIn) -> VSOut {
    var out: VSOut;
    let pos_ws = vec4<f32>(inp.pos, 1.0);
    let pos_vs = uCam.view * pos_ws;
    out.pos = uCam.proj * pos_vs;
    let nrm_vs = (uCam.view * vec4<f32>(inp.nrm, 0.0)).xyz;
    out.v_nrm_vs = normalize(nrm_vs);
    out.v_depth_vs = -pos_vs.z;
    out.v_uv = inp.uv;
    out.v_rough_metal = inp.rough_metal;
    return out;
}

struct FSOut {
    @location(0) normal_rgba : vec4<f32>,
    @location(1) albedo_rgba : vec4<f32>,
    @location(2) depth_r : f32,
};

@fragment
fn fs_main(inp: VSOut) -> FSOut {
    var out: FSOut;
    let n = normalize(inp.v_nrm_vs);
    let enc = n * 0.5 + vec3<f32>(0.5);
    out.normal_rgba = vec4<f32>(enc, clamp(inp.v_rough_metal.x, 0.0, 1.0));
    let color = textureSample(tAlbedo, sAlbedo, inp.v_uv);
    out.albedo_rgba = vec4<f32>(color.rgb, clamp(inp.v_rough_metal.y, 0.0, 1.0));
    out.depth_r = inp.v_depth_vs;
    return out;
}
"#;

const OBJECT_OVERLAY_SHADER: &str = r#"
struct Camera {
    view : mat4x4<f32>,
    proj : mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> uCam : Camera;
@group(0) @binding(1) var tAlbedo : texture_2d<f32>;
@group(0) @binding(2) var sAlbedo : sampler;

struct VSIn {
    @location(0) pos : vec3<f32>,
    @location(1) nrm : vec3<f32>,
    @location(2) uv  : vec2<f32>,
    @location(3) rough_metal : vec2<f32>,
};
struct VSOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) nrm : vec3<f32>,
    @location(1) uv : vec2<f32>,
};

@vertex
fn vs_main(inp: VSIn) -> VSOut {
    var out: VSOut;
    let pos_vs = uCam.view * vec4<f32>(inp.pos, 1.0);
    out.pos = uCam.proj * pos_vs;
    out.nrm = normalize((uCam.view * vec4<f32>(inp.nrm, 0.0)).xyz);
    out.uv = inp.uv;
    return out;
}

@fragment
fn fs_main(inp: VSOut) -> @location(0) vec4<f32> {
    let base = textureSample(tAlbedo, sAlbedo, inp.uv).rgb;
    let ndl = clamp(dot(normalize(inp.nrm), normalize(vec3<f32>(0.25, 0.75, 0.55))), 0.0, 1.0);
    let lit = base * (0.35 + 0.65 * ndl);
    return vec4<f32>(lit, 1.0);
}
"#;

/// Create GBuffer resources if GI manager is available
pub fn create_gbuffer_resources(
    device: &Arc<Device>,
    gi: Option<&ScreenSpaceEffectsManager>,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> RenderResult<GBufferResources> {
    use crate::core::gpu_types::{descriptor, layout};
    let gi_ref = value_or!(gi, g => return Ok(GBufferResources::default()));

    // Z-buffer for rasterization
    let Target {
        texture: z_texture,
        view: z_view,
    } = TargetKind::Depth.create(device, width, height)?;

    // Camera uniform
    let geom_camera_buffer = device.tracked_uniform_upload(
        "viewer.gbuf.cam", (std::mem::size_of::<[[f32; 4]; 4]>() * 2) as u64,
    )?;

    // Bind group layout: camera uniform + albedo texture + sampler
    let geom_bgl = device.bind_group_layout(
        "viewer.gbuf.geom.bgl", &layout::uniform_fragment_texture_sampler(wgpu::ShaderStages::VERTEX),
    );

    // Shader for geometry GBuffer write
    let shader = device.registered_shader("viewer.gbuf.geom.shader", GBUFFER_GEOM_SHADER);

    // Pipeline layout
    let pipeline_layout = device.pipeline_layout("viewer.gbuf.geom.pl", &[&geom_bgl]);

    let gb = gi_ref.gbuffer();
    let gb_cfg = gb.config();
    let pipeline =
        crate::core::shader_registry::with_error_scope(device, "viewer.gbuf.geom.pipeline", || {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &descriptor::mesh_color_pipeline(
                    "viewer.gbuf.geom.pipeline",
                    &pipeline_layout,
                    descriptor::vertex_stage(&shader, "vs_main", &[PackedVertex::LAYOUT]),
                    descriptor::fragment_stage(
                        &shader,
                        "fs_main",
                        &[
                            Some(wgpu::ColorTargetState::from(gb_cfg.normal_format)),
                            Some(wgpu::ColorTargetState::from(gb_cfg.material_format)),
                            Some(wgpu::ColorTargetState::from(gb_cfg.depth_format)),
                        ],
                    ),
                    true,
                    wgpu::CompareFunction::Less,
                ),
            )
        });

    let object_shader = device.registered_shader("viewer.object_overlay.shader", OBJECT_OVERLAY_SHADER);
    let object_overlay_pipeline = crate::core::shader_registry::with_error_scope(
        device,
        "viewer.object_overlay.pipeline",
        || {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &descriptor::mesh_color_pipeline(
                    "viewer.object_overlay.pipeline",
                    &pipeline_layout,
                    descriptor::vertex_stage(&object_shader, "vs_main", &[PackedVertex::LAYOUT]),
                    descriptor::fragment_stage(
                        &object_shader,
                        "fs_main",
                        &[Some(descriptor::blended_color_target(
                            surface_format,
                            wgpu::BlendState::ALPHA_BLENDING,
                        ))],
                    ),
                    false,
                    wgpu::CompareFunction::LessEqual,
                ),
            )
        },
    );

    // Composite bind group layout and pipeline - delegated to composite_init
    let comp_bgl = super::composite_init::create_composite_bind_group_layout(device);
    let comp_pipeline =
        super::composite_init::create_composite_pipeline(device, &comp_bgl, surface_format);

    Ok(GBufferResources {
        geom_bind_group_layout: Some(geom_bgl),
        geom_pipeline: Some(pipeline),
        object_overlay_pipeline: Some(object_overlay_pipeline),
        geom_camera_buffer: Some(geom_camera_buffer),
        geom_bind_group: None,
        z_texture: Some(z_texture),
        z_view: Some(z_view),
        albedo_texture: None,
        albedo_view: None,
        albedo_sampler: None,
        comp_bind_group_layout: Some(comp_bgl),
        comp_pipeline: Some(comp_pipeline),
    })
}
