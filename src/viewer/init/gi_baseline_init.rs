// src/viewer/init/gi_baseline_init.rs
// GI baseline pipeline initialization for the Viewer

use crate::{core::gpu_types::DeviceSetup as _, viewer::render_targets::{Target, TargetKind}};
use std::sync::Arc;
use wgpu::{BindGroupLayout, ComputePipeline, Device};

use crate::core::error::RenderResult;

/// GI baseline shader source (copy lit to HDR)
pub const GI_BASELINE_SHADER: &str = r#"
@group(0) @binding(0) var lit_tex : texture_2d<f32>;
@group(0) @binding(1) var hdr_tex : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8,8,1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lit_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let coord = vec2<i32>(gid.xy);
    let c = textureLoad(lit_tex, coord, 0);
    textureStore(hdr_tex, coord, c);
}
"#;

/// GI split shader source (split lit into diffuse/spec)
pub const GI_SPLIT_SHADER: &str = r#"
@group(0) @binding(0) var lit_tex     : texture_2d<f32>;
@group(0) @binding(1) var normal_tex  : texture_2d<f32>;
@group(0) @binding(2) var material_tex: texture_2d<f32>;
@group(0) @binding(3) var diff_tex    : texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var spec_tex    : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8,8,1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lit_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let coord = vec2<i32>(gid.xy);
    let lit = textureLoad(lit_tex, coord, 0).rgb;
    let mat = textureLoad(material_tex, coord, 0);
    let metallic = mat.a;
    // Approximate split: specular contribution scales with metallic
    let spec = lit * metallic * 0.3;
    let diff = lit - spec;
    textureStore(diff_tex, coord, vec4<f32>(diff, 1.0));
    textureStore(spec_tex, coord, vec4<f32>(spec, 1.0));
}
"#;

/// Resources created during GI baseline initialization
pub struct GiBaselineResources {
    pub gi_baseline_bgl: BindGroupLayout,
    pub gi_baseline_pipeline: ComputePipeline,
    pub gi_split_bgl: BindGroupLayout,
    pub gi_split_pipeline: ComputePipeline,
    pub gi_baseline: Target,
    pub gi_diffuse: Target,
    pub gi_specular: Target,
    pub gi_output: Target,
    pub gi_debug: Target,
}

/// Create GI baseline resources
pub fn create_gi_baseline_resources(
    device: &Arc<Device>,
    width: u32,
    height: u32,
) -> RenderResult<GiBaselineResources> {
    use crate::core::gpu_types::layout;
    // GI baseline bind group layout
    let gi_baseline_bgl = device.bind_group_layout("viewer.gi.baseline.bgl", &[
        layout::compute::unfilterable_texture_2d(0),
        layout::compute::write_only_texture_2d(1, wgpu::TextureFormat::Rgba16Float),
    ]);

    let gi_baseline_shader = device.registered_shader("viewer.gi.baseline.shader", GI_BASELINE_SHADER);

    let gi_baseline_pl = device.pipeline_layout("viewer.gi.baseline.pl", &[&gi_baseline_bgl]);

    let gi_baseline_pipeline = crate::core::shader_registry::with_error_scope(
        device,
        "viewer.gi.baseline.pipeline",
        || {
            device.compute_entry(
                "viewer.gi.baseline.pipeline",
                &gi_baseline_pl,
                &gi_baseline_shader,
                "cs_main",
            )
        },
    );

    // GI split bind group layout
    let gi_split_bgl = device.bind_group_layout("viewer.gi.split.bgl", &[
        layout::compute::unfilterable_texture_2d(0),
        layout::compute::unfilterable_texture_2d(1),
        layout::compute::unfilterable_texture_2d(2),
        layout::compute::write_only_texture_2d(3, wgpu::TextureFormat::Rgba16Float),
        layout::compute::write_only_texture_2d(4, wgpu::TextureFormat::Rgba16Float),
    ]);

    let gi_split_shader = device.registered_shader("viewer.gi.split.shader", GI_SPLIT_SHADER);

    let gi_split_pl = device.pipeline_layout("viewer.gi.split.pl", &[&gi_split_bgl]);

    let gi_split_pipeline =
        crate::core::shader_registry::with_error_scope(device, "viewer.gi.split.pipeline", || {
            device.compute_entry(
                "viewer.gi.split.pipeline",
                &gi_split_pl,
                &gi_split_shader,
                "cs_main",
            )
        });

    // Create HDR textures
    let gi_baseline = TargetKind::GiBaseline.create(device, width, height)?;

    let gi_diffuse = TargetKind::GiDiffuse.create(device, width, height)?;

    let gi_specular = TargetKind::GiSpecular.create(device, width, height)?;

    let gi_output = TargetKind::GiOutput.create(device, width, height)?;

    let gi_debug = TargetKind::GiDebug.create(device, width, height)?;

    Ok(GiBaselineResources {
        gi_baseline_bgl,
        gi_baseline_pipeline,
        gi_split_bgl,
        gi_split_pipeline,
        gi_baseline,
        gi_diffuse,
        gi_specular,
        gi_output,
        gi_debug,
    })
}
