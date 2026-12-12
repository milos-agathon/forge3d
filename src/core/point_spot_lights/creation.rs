use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use super::{structs::PointSpotLightRenderer, types::{Light, PointSpotLightUniforms}};
use crate::core::resource_tracker::StorageBufferUsage;
use std::collections::HashMap;
use wgpu;

impl PointSpotLightRenderer {
    pub fn new(device: &wgpu::Device, max_lights: usize) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let max_lights = max_lights.min(64); // Cap at reasonable limit

        // Load shader
        let shader = device.registered_shader(
            "point_spot_lights_shader", include_str!("../../shaders/point_spot_lights.wgsl"),
        );

        // Create bind group layouts
        let main_bind_group_layout = device.bind_group_layout(
            "point_spot_lights_main_layout",
            &[
                // Uniforms
                layout::uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                // Lights storage buffer
                layout::read_only_storage(1, wgpu::ShaderStages::FRAGMENT),
                // G-buffer albedo
                layout::filterable_texture_2d(2, wgpu::ShaderStages::FRAGMENT),
                // G-buffer normal
                layout::filterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
                // G-buffer depth
                layout::filterable_texture_2d(4, wgpu::ShaderStages::FRAGMENT),
                // G-buffer sampler
                layout::filtering_sampler(5, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        let shadow_bind_group_layout = device.bind_group_layout(
            "point_spot_lights_shadow_layout",
            &[
                // Shadow map array
                layout::depth_texture_array(0, wgpu::ShaderStages::FRAGMENT),
                // Shadow sampler
                layout::comparison_sampler(1, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        // Create pipeline layouts
        let pipeline_layout = device.pipeline_layout(
            "point_spot_lights_pipeline_layout", &[&main_bind_group_layout, &shadow_bind_group_layout],
        );

        // Create deferred lighting pipeline
        let deferred_pipeline = descriptor::fullscreen_main(
            device, "point_spot_lights_deferred_pipeline",
            &pipeline_layout, &shader,
            descriptor::additive_target(wgpu::TextureFormat::Rgba8UnormSrgb),
        );

        // Create forward rendering pipeline (simplified vertex layout)
        let forward_pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("point_spot_lights_forward_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: "vs_forward",
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 32, // position(12) + normal(12) + uv(8)
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &repeat_calls! { array
                            using [record wgpu::VertexAttribute;
                                fields (offset, shader_location, format)
                            ];
                            (0, 0, wgpu::VertexFormat::Float32x3),
                            (12, 1, wgpu::VertexFormat::Float32x3),
                            (24, 2, wgpu::VertexFormat::Float32x2),
                        },
                    }],
                },
                fragment: Some(descriptor::fragment_stage(
                    &shader,
                    "fs_forward",
                    &[Some(wgpu::ColorTargetState::from(wgpu::TextureFormat::Rgba8UnormSrgb))],
                )),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(descriptor::depth_test(
                    wgpu::TextureFormat::Depth32Float, true, wgpu::CompareFunction::Less,
                )),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            },
        );

        // Create buffers
        let mut uniforms = PointSpotLightUniforms::default();
        uniforms.max_lights = max_lights as u32;

        let uniforms_buffer = device
            .tracked_updatable_uniform("point_spot_lights_uniforms", &[uniforms])?;

        // Create lights storage buffer (initially empty)
        let lights_buffer = StorageBufferUsage::COPY_DST.allocate(
            device,
            "point_spot_lights_buffer",
            (max_lights * std::mem::size_of::<Light>()) as u64,
        )?;

        // Create shadow sampler
        let shadow_sampler = device.create_sampler(
            &descriptor::comparison_sampler("shadow_sampler"),
        );

        Ok(Self {
            deferred_pipeline,
            _forward_pipeline: forward_pipeline,
            main_bind_group_layout,
            shadow_bind_group_layout,
            uniforms_buffer,
            lights_buffer,
            _shadow_map_array: None,
            shadow_map_view: None,
            shadow_sampler,
            main_bind_group: None,
            shadow_bind_group: None,
            lights: Vec::new(),
            light_id_counter: 0,
            light_id_map: HashMap::new(),
            max_lights,
            uniforms,
            _shadow_map_size: 1024,
        })
    }
}
