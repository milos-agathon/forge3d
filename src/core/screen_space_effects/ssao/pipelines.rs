use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::layout::compute::{unfilterable_texture_2d, uniform, write_only_texture_2d};

pub(super) struct SsaoLayouts {
    pub ssao_bind_group_layout: BindGroupLayout,
    pub blur_bind_group_layout: BindGroupLayout,
    pub temporal_bind_group_layout: BindGroupLayout,
    pub composite_bind_group_layout: BindGroupLayout,
}

pub(super) struct SsaoPipelines {
    pub ssao_pipeline: ComputePipeline,
    pub gtao_pipeline: ComputePipeline,
    pub blur_h_pipeline: ComputePipeline,
    pub blur_v_pipeline: ComputePipeline,
    pub temporal_pipeline: ComputePipeline,
    pub composite_pipeline: ComputePipeline,
}

pub(super) fn create_layouts(device: &Device) -> SsaoLayouts {
    let ssao_bind_group_layout = device.bind_group_layout(
        "ssao_bind_group_layout",
        &[
            unfilterable_texture_2d(0),
            unfilterable_texture_2d(1),
            unfilterable_texture_2d(2),
            unfilterable_texture_2d(3),
            crate::core::gpu_types::layout::nonfiltering_sampler(4, ShaderStages::COMPUTE),
            write_only_texture_2d(5, TextureFormat::R32Float),
            uniform(6),
            uniform(7),
        ],
    );

    let blur_bind_group_layout = device.bind_group_layout(
        "ssao_blur_bind_group_layout",
        &[
            unfilterable_texture_2d(0),
            unfilterable_texture_2d(1),
            unfilterable_texture_2d(2),
            write_only_texture_2d(3, TextureFormat::R32Float),
            uniform(4),
        ],
    );

    let temporal_bind_group_layout = device.bind_group_layout(
        "ssao_temporal_bgl",
        &[
            unfilterable_texture_2d(0),
            unfilterable_texture_2d(1),
            write_only_texture_2d(2, TextureFormat::R32Float),
            uniform(3),
        ],
    );

    let composite_bind_group_layout = device.bind_group_layout(
        "ssao_composite_bind_group_layout",
        &[
            unfilterable_texture_2d(0),
            write_only_texture_2d(1, TextureFormat::Rgba8Unorm),
            unfilterable_texture_2d(2),
            uniform(3),
        ],
    );

    SsaoLayouts {
        ssao_bind_group_layout,
        blur_bind_group_layout,
        temporal_bind_group_layout,
        composite_bind_group_layout,
    }
}

pub(super) fn create_pipelines(
    device: &Device,
    ssao_bind_group_layout: &BindGroupLayout,
    blur_bind_group_layout: &BindGroupLayout,
    temporal_bind_group_layout: &BindGroupLayout,
    composite_bind_group_layout: &BindGroupLayout,
) -> SsaoPipelines {
    repeat_calls! {
        bind [function crate::core::shader_registry::create_labeled_shader_module; before (device)];
        ssao_module => ("ssao_kernel_shader", SSAO_SHADER_SRC),
        gtao_module => ("gtao_kernel_shader", GTAO_SHADER_SRC),
        filter_shader => (
            "ssao_filter_shader",
            include_str!("../../../shaders/filters/bilateral_separable.wgsl"),
        ),
        temporal_shader => (
            "ssao_temporal_shader",
            include_str!("../../../shaders/temporal/resolve_ao.wgsl"),
        ),
        composite_shader => ("ssao_composite_shader", SSAO_COMPOSITE_SHADER_SRC),
    };

    let ssao_pipeline_layout =
        effect_pipeline_layout(device, "ssao_pipeline_layout", ssao_bind_group_layout);
    let blur_pipeline_layout =
        effect_pipeline_layout(device, "ssao_blur_pipeline_layout", blur_bind_group_layout);
    let temporal_pipeline_layout =
        effect_pipeline_layout(device, "ssao_temporal_pl", temporal_bind_group_layout);
    let composite_pipeline_layout = effect_pipeline_layout(
        device,
        "ssao_composite_pipeline_layout",
        composite_bind_group_layout,
    );

    let pipeline = |label, layout, module, entry| {
        effect_pipeline_with_layout(device, label, layout, module, entry)
    };
    SsaoPipelines {
        ssao_pipeline: pipeline(
            "ssao_pipeline",
            &ssao_pipeline_layout,
            &ssao_module,
            "cs_ssao",
        ),
        gtao_pipeline: pipeline(
            "gtao_pipeline",
            &ssao_pipeline_layout,
            &gtao_module,
            "cs_gtao",
        ),
        blur_h_pipeline: pipeline(
            "ssao_blur_h_pipeline",
            &blur_pipeline_layout,
            &filter_shader,
            "cs_blur_h",
        ),
        blur_v_pipeline: pipeline(
            "ssao_blur_v_pipeline",
            &blur_pipeline_layout,
            &filter_shader,
            "cs_blur_v",
        ),
        temporal_pipeline: pipeline(
            "ssao_temporal_pipeline",
            &temporal_pipeline_layout,
            &temporal_shader,
            "cs_resolve_temporal",
        ),
        composite_pipeline: pipeline(
            "ssao_composite_pipeline",
            &composite_pipeline_layout,
            &composite_shader,
            "cs_ssao_composite",
        ),
    }
}
