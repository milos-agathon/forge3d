use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::{error::RenderResult, resource_tracker::tracked_empty_uniform_buffer};
use wgpu::{
    FragmentState, MultisampleState, PrimitiveState, ShaderStages,
    TextureViewDimension,
};

impl CloudRenderer {
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        sample_count: u32,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let uniform_buffer = tracked_empty_uniform_buffer::<CloudUniforms>(
            device,
            "cloud_uniform_buffer",
        )?;

        let bind_group_layout_uniforms = device.bind_group_layout(
            "cloud_bind_group_layout_uniforms",
            &[layout::uniform(0, ShaderStages::VERTEX_FRAGMENT)],
        );
        let bind_group_layout_textures = layout::for_stage!(
            device, "cloud_bind_group_layout_textures", ShaderStages::FRAGMENT;
            0 => filterable_texture(TextureViewDimension::D3),
            1 => filtering_sampler,
            2 => filterable_texture_2d,
            3 => filtering_sampler,
        );
        let bind_group_layout_ibl = layout::for_stage!(
            device, "cloud_bind_group_layout_ibl", ShaderStages::FRAGMENT;
            0 => filterable_texture(TextureViewDimension::Cube),
            1 => filtering_sampler,
            2 => filterable_texture(TextureViewDimension::Cube),
            3 => filtering_sampler,
        );

        let (vertex_buffer, index_buffer, index_count) = Self::create_cloud_quad_geometry(device)?;

        let cloud_sampler = device.create_sampler(
            &descriptor::repeating_sampler("cloud_density_sampler"),
        );
        let shape_sampler = device.linear_sampler("cloud_shape_sampler", wgpu::FilterMode::Linear);
        let ibl_sampler = device.linear_sampler("cloud_ibl_sampler", wgpu::FilterMode::Linear);

        let bind_group_uniforms = device.bind_buffers(
            "cloud_bind_group_uniforms", &bind_group_layout_uniforms,
            [(0, &uniform_buffer)],
        );
        let shader = device.registered_shader(
            "cloud_shader", include_str!("../../../shaders/clouds.wgsl"),
        );
        let pipeline_layout = device.pipeline_layout("cloud_pipeline_layout", &[
            &bind_group_layout_uniforms,
            &bind_group_layout_textures,
            &bind_group_layout_ibl,
        ]);

        let vertex_buffer_layout = descriptor::surface_vertex_layout();
        let cloud_pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("cloud_render_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, "vs_main", &[vertex_buffer_layout]),
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState {
                    count: sample_count.max(1),
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: "fs_main",
                    targets: &[Some(descriptor::blended_color_target(
                        color_format,
                        wgpu::BlendState::ALPHA_BLENDING,
                    ))],
                }),
                multiview: None,
            },
        );

        let uniforms = CloudUniforms::default();
        let mut params = CloudParams::default();
        params.quality = match sample_count {
            0 | 1 | 2 => CloudQuality::Medium,
            4 => CloudQuality::High,
            _ => CloudQuality::High,
        };

        let mut renderer = record_fields! { Self;
            (fields
                uniforms,
                params,
                uniform_buffer,
                cloud_pipeline,
                compute_pipeline: None,
                vertex_buffer,
                index_buffer,
                index_count,
                bind_group_layout_uniforms,
                bind_group_layout_textures,
                bind_group_layout_ibl,
                bind_group_uniforms,
            )
            (value None;
                bind_group_textures, bind_group_ibl, noise_texture, noise_view, shape_texture,
                shape_view, ibl_irradiance_texture, ibl_irradiance_view, ibl_prefilter_texture,
                ibl_prefilter_view,
            )
            (fields
                cloud_sampler,
                shape_sampler,
                ibl_sampler,
                noise_resolution: 0,
                time: 0.0,
                enabled: true,
            )
        };
        renderer.update_uniforms();
        Ok(renderer)
    }
}
