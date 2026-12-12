// src/viewer/init/fog_init.rs
// Fog pipeline initialization for the Viewer

use crate::core::gpu_types::{DeviceSetup as _, texture_usage};
use crate::viewer::render_targets::{Target, TargetKind};
use std::sync::Arc;
use wgpu::{BindGroupLayout, ComputePipeline, Device, Sampler, TextureView};

use crate::core::error::RenderResult;
use crate::core::resource_tracker::{
    tracked_updatable_uniform_buffer, tracked_single_level_texture, TrackedBuffer, TrackedTexture,
};
use crate::viewer::{FogCameraUniforms, VolumetricUniformsStd140};

/// Resources created during fog initialization
pub struct FogResources {
    // Fog bind group layouts and shadow resources.
    pub fog_bgl0: BindGroupLayout,
    pub fog_bgl1: BindGroupLayout,
    pub fog_bgl2: BindGroupLayout,
    pub fog_bgl3: BindGroupLayout,
    pub fog_pipeline: ComputePipeline,
    pub fog_params: TrackedBuffer,
    pub fog_camera: TrackedBuffer,
    pub fog_output: Target,
    pub fog_history: Target,
    pub fog_depth_sampler: Sampler,
    pub fog_history_sampler: Sampler,
    pub _fog_shadow_map: TrackedTexture,
    pub fog_shadow_view: TextureView,
    pub fog_shadow_sampler: Sampler,
    pub fog_shadow_matrix: TrackedBuffer,
    // Fog zero fallback (1x1 RGBA16F zero) for disabled fog compositing.
    pub _fog_zero_tex: TrackedTexture,
    pub fog_zero_view: TextureView,
    // Froxelized volumetrics (Milestone 4).
    pub _froxel_tex: TrackedTexture,
    pub froxel_view: TextureView,
    pub froxel_sampler: Sampler,
    pub froxel_build_pipeline: ComputePipeline,
    pub froxel_apply_pipeline: ComputePipeline,
    pub fog_output_half: Target,
    pub fog_history_half: Target,
    pub fog_upsample_bgl: BindGroupLayout,
    pub fog_upsample_pipeline: ComputePipeline,
    pub fog_upsample_params: TrackedBuffer,
}

/// Create fog compute pipeline and resources
pub fn create_fog_resources(
    device: &Arc<Device>,
    width: u32,
    height: u32,
) -> RenderResult<FogResources> {
    create_fog_resources_internal(device, width, height, None)
}

pub(crate) fn create_shared_fog_resources(
    device: &Arc<Device>,
    width: u32,
    height: u32,
    source: &str,
    frame_layout: &BindGroupLayout,
) -> RenderResult<FogResources> {
    create_fog_resources_internal(device, width, height, Some((source, frame_layout)))
}

fn create_fog_resources_internal(
    device: &Arc<Device>,
    width: u32,
    height: u32,
    shared: Option<(&str, &BindGroupLayout)>,
) -> RenderResult<FogResources> {
    use crate::core::gpu_types::layout;
    // Fog BGL0: params + camera + depth
    let fog_bgl0 = device.bind_group_layout("viewer.fog.bgl0", &[
        layout::compute::uniform(0),
        layout::compute::uniform(1),
        crate::core::gpu_types::layout::float_texture_2d(
            2, wgpu::ShaderStages::COMPUTE, shared.is_none(),
        ),
        layout::filtering_sampler(3, wgpu::ShaderStages::COMPUTE),
    ]);

    // Fog BGL1: shadow map + sampler + matrix
    let fog_bgl1 = device.bind_group_layout("viewer.fog.bgl1", &[
        layout::depth_texture_array(0, wgpu::ShaderStages::COMPUTE),
        layout::comparison_sampler(1, wgpu::ShaderStages::COMPUTE),
        layout::compute::uniform(2),
    ]);

    // Fog BGL2: output + history
    let fog_bgl2 = device.bind_group_layout("viewer.fog.bgl2", &[
        layout::compute::write_only_texture_2d(0, wgpu::TextureFormat::Rgba16Float),
        layout::filterable_texture_2d(1, wgpu::ShaderStages::COMPUTE),
        layout::filtering_sampler(2, wgpu::ShaderStages::COMPUTE),
    ]);

    // Fog BGL3: froxel 3D texture
    let fog_bgl3 = device.bind_group_layout("viewer.fog.bgl3", &[
        layout::storage_texture(
            0,
            wgpu::ShaderStages::COMPUTE,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureViewDimension::D3,
            wgpu::StorageTextureAccess::WriteOnly,
        ),
        layout::filterable_volume(1, wgpu::ShaderStages::COMPUTE),
        layout::filtering_sampler(2, wgpu::ShaderStages::COMPUTE),
    ]);

    let fog_shader = crate::core::shader_registry::create_labeled_shader_module(
        device,
        select_value!(shared.is_some() => "concordia.froxel.shader"; otherwise "viewer.fog.shader"),
        shared
            .map(|value| value.0)
            .unwrap_or(include_str!("../../shaders/volumetric.wgsl")),
    );

    let mut raymarch_layouts = vec![&fog_bgl0, &fog_bgl1, &fog_bgl2];
    let mut froxel_layouts = vec![&fog_bgl0, &fog_bgl1, &fog_bgl2, &fog_bgl3];
    if let Some((_, frame)) = shared {
        raymarch_layouts.extend([&fog_bgl3, frame]);
        froxel_layouts.push(frame);
    }
    let fog_raymarch_pl = device.pipeline_layout("viewer.fog.raymarch.pl", &raymarch_layouts);
    let fog_froxel_pl = device.pipeline_layout("viewer.fog.froxel.pl", &froxel_layouts);

    let create_pipeline = |label, pipeline_layout: &wgpu::PipelineLayout, entry| {
        crate::core::shader_registry::with_error_scope(device, label, || {
            device.compute_entry(label, pipeline_layout, &fog_shader, entry)
        })
    };
    repeat_calls! { bind [function create_pipeline];
        fog_pipeline => ("viewer.fog.pipeline", &fog_raymarch_pl, "cs_volumetric"),
        froxel_build_pipeline => ("viewer.fog.froxel.build", &fog_froxel_pl, "cs_build_froxels"),
        froxel_apply_pipeline => ("viewer.fog.froxel.apply", &fog_froxel_pl, "cs_apply_froxels"),
    };

    // Fog params buffer
    let fog_params_data = [0u8; std::mem::size_of::<VolumetricUniformsStd140>()];
    let fog_params =
        tracked_updatable_uniform_buffer(device, "viewer.fog.params", &fog_params_data)?;

    // Fog camera buffer
    let fog_camera_data = [0u8; std::mem::size_of::<FogCameraUniforms>()];
    let fog_camera =
        tracked_updatable_uniform_buffer(device, "viewer.fog.camera", &fog_camera_data)?;

    // Fog output textures
    let fog_output = TargetKind::FogOutput.create(device, width, height)?;

    let fog_history = TargetKind::FogHistory.create(device, width, height)?;

    // Half-res fog textures
    let fog_output_half = TargetKind::FogOutputHalf.create(device, width, height)?;

    let fog_history_half = TargetKind::FogHistoryHalf.create(device, width, height)?;

    // Samplers
    let fog_depth_sampler =
        device.linear_sampler("viewer.fog.depth.sampler", wgpu::FilterMode::Nearest);

    let fog_history_sampler =
        device.linear_sampler("viewer.fog.history.sampler", wgpu::FilterMode::Nearest);

    // Dummy shadow map until fog integrates with the shadow pipeline.
    let fog_shadow_map = tracked_single_level_texture(
        device, "viewer.fog.shadow.map", crate::core::texture_layout::extent_3d(1, 1, 4),
        wgpu::TextureDimension::D2, wgpu::TextureFormat::Depth32Float, texture_usage::SAMPLED_TARGET,
    )?;
    let fog_shadow_view = fog_shadow_map.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    let fog_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("viewer.fog.shadow.sampler"),
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });

    let fog_shadow_matrix = tracked_updatable_uniform_buffer(
        device,
        "viewer.fog.shadow.matrix",
        bytemuck::cast_slice(&glam::Mat4::IDENTITY.to_cols_array()),
    )?;

    // Zero fallback texture
    let fog_zero_tex =
        device.tracked_sampled_texture("viewer.fog.zero", [1, 1], wgpu::TextureFormat::Rgba16Float)?;
    let fog_zero_view = fog_zero_tex.default_view();

    // Froxel 3D texture
    let froxel_tex = tracked_single_level_texture(
        device, "viewer.fog.froxel", crate::core::texture_layout::extent_3d(16, 8, 64),
        wgpu::TextureDimension::D3, wgpu::TextureFormat::Rgba16Float, texture_usage::SAMPLED_STORAGE,
    )?;
    let froxel_view = froxel_tex.default_view();
    let froxel_sampler = device.linear_sampler("viewer.fog.froxel.sampler", wgpu::FilterMode::Nearest);

    // Fog upsample pipeline
    let fog_upsample_bgl = device.bind_group_layout("viewer.fog.upsample.bgl", &[
        layout::filterable_texture_2d(0, wgpu::ShaderStages::COMPUTE),
        layout::filtering_sampler(1, wgpu::ShaderStages::COMPUTE),
        layout::compute::write_only_texture_2d(2, wgpu::TextureFormat::Rgba16Float),
        layout::filterable_texture_2d(3, wgpu::ShaderStages::COMPUTE),
        layout::filtering_sampler(4, wgpu::ShaderStages::COMPUTE),
        layout::compute::uniform(5),
    ]);

    let fog_upsample_shader = device.registered_shader(
        "viewer.fog.upsample.shader", include_str!("../../shaders/fog_upsample.wgsl"),
    );

    let fog_upsample_pl = device.pipeline_layout("viewer.fog.upsample.pl", &[&fog_upsample_bgl]);

    let fog_upsample_pipeline = crate::core::shader_registry::with_error_scope(
        device,
        "viewer.fog.upsample.pipeline",
        || {
            device.compute_entry(
                "viewer.fog.upsample.pipeline",
                &fog_upsample_pl,
                &fog_upsample_shader,
                "cs_main",
            )
        },
    );

    let fog_upsample_params =
        tracked_updatable_uniform_buffer(device, "viewer.fog.upsample.params", &[0u8; 16])?;

    Ok(FogResources {
        fog_bgl0,
        fog_bgl1,
        fog_bgl2,
        fog_bgl3,
        fog_pipeline,
        fog_params,
        fog_camera,
        fog_output,
        fog_history,
        fog_depth_sampler,
        fog_history_sampler,
        _fog_shadow_map: fog_shadow_map,
        fog_shadow_view,
        fog_shadow_sampler,
        fog_shadow_matrix,
        _fog_zero_tex: fog_zero_tex,
        fog_zero_view,
        _froxel_tex: froxel_tex,
        froxel_view,
        froxel_sampler,
        froxel_build_pipeline,
        froxel_apply_pipeline,
        fog_output_half,
        fog_history_half,
        fog_upsample_bgl,
        fog_upsample_pipeline,
        fog_upsample_params,
    })
}
