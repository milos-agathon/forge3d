use super::*;
use crate::core::gpu_types::descriptor::single_mip_array_view;
use crate::core::gpu_types::{labeled_encoder, DeviceSetup as _, RenderPassExt as _};
use crate::core::resource_tracker::tracked_create_buffer_init;

impl TerrainScene {
    pub(in crate::terrain::renderer) fn create_noop_shadow(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Result<NoopShadow> {
        use crate::core::gpu_types::{binding, descriptor};
        use crate::core::shadow_mapping::{CsmCascadeData, CsmUniforms};

        // `CsmUniforms` stores `light_projection`/`light_view` as flat
        // column-major arrays and `light_view_proj` as a 2D array, so build each
        // shape from one matrix the way `ShadowCascade::new` does instead of
        // repeating the identity literals.
        let identity = glam::Mat4::IDENTITY;
        let default_cascade = CsmCascadeData {
            light_projection: identity.to_cols_array(),
            light_view_proj: identity.to_cols_array_2d(),
            near_distance: 0.0,
            far_distance: 100000.0,
            texel_size: 1.0,
            _padding: 0.0,
        };
        let csm_uniforms = CsmUniforms {
            light_direction: [0.0, -1.0, 0.0, 0.0],
            light_view: identity.to_cols_array(),
            cascades: [default_cascade; 4],
            cascade_count: 0,
            pcf_kernel_size: 1,
            depth_bias: 0.0,
            slope_bias: 0.0,
            shadow_map_size: 1.0,
            debug_mode: 0,
            evsm_positive_exp: 40.0,
            evsm_negative_exp: 5.0,
            peter_panning_offset: 0.0,
            enable_unclipped_depth: 0,
            depth_clip_factor: 1.0,
            technique: 1,
            technique_flags: 0,
            _padding1: [0.0; 3],
            technique_params: [0.0; 4],
            technique_reserved: [0.0; 4],
            cascade_blend_range: 0.0,
            terrain_span: 0.0,
            _padding2: [0.0; 26],
        };
        let csm_uniform_buffer = tracked_create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.noop_shadow.csm_uniforms"),
                contents: bytemuck::bytes_of(&csm_uniforms),
                // Terrain reads storage, NEPHELE reads the same prefix as a uniform.
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
            },
        )?;

        let shadow_maps_texture = device.tracked_sampled_target(
            "terrain.noop_shadow.maps",
            [1, 1],
            wgpu::TextureFormat::Depth32Float,
        )?;
        let shadow_clear_view = shadow_maps_texture.create_view(&descriptor::depth_layer(
            "terrain.noop_shadow.maps.clear_view",
            0,
        ));

        let mut encoder = labeled_encoder(device, "terrain.noop_shadow.clear_encoder");
        {
            let _clear_pass = encoder.depth_pass(
                "terrain.noop_shadow.depth_clear",
                &shadow_clear_view,
                wgpu::LoadOp::Clear(1.0),
            );
        }
        queue.submit(Some(encoder.finish()));

        let shadow_maps_view = shadow_maps_texture
            .create_view(&descriptor::depth_array("terrain.noop_shadow.maps.view", 1));

        let shadow_sampler =
            device.create_sampler(&descriptor::shadow_sampler("terrain.noop_shadow.sampler"));

        let moment_maps_format = wgpu::TextureFormat::Rgba16Float;
        let moment_maps_texture = device.tracked_sampled_texture(
            "terrain.noop_shadow.moments",
            [1, 1],
            moment_maps_format,
        )?;
        debug_assert_eq!(moment_maps_format, wgpu::TextureFormat::Rgba16Float);
        let moment_maps_view = moment_maps_texture.create_view(&single_mip_array_view(
            "terrain.noop_shadow.moments.view",
            wgpu::TextureFormat::Rgba16Float,
            1,
        ));

        let moment_sampler = device.deterministic_sampler(
            "terrain.noop_shadow.moment_sampler",
            wgpu::FilterMode::Linear,
            wgpu::FilterMode::Nearest,
        );

        let entries = [
            binding::resource(0, csm_uniform_buffer.as_entire_binding()),
            binding::texture(1, &shadow_maps_view),
            binding::sampler(2, &shadow_sampler),
            binding::texture(3, &moment_maps_view),
            binding::sampler(4, &moment_sampler),
        ];

        debug_assert_eq!(entries.len(), 5);

        let bind_group = device.bind_group(
            "terrain.noop_shadow.bind_group",
            shadow_bind_group_layout,
            &entries,
        );

        Ok(NoopShadow {
            uniforms: csm_uniforms,
            uniform_buffer: csm_uniform_buffer,
            shadow_maps_texture: Arc::new(shadow_maps_texture),
            shadow_maps_view,
            shadow_sampler,
            _moment_maps_texture: moment_maps_texture,
            moment_maps_view,
            moment_sampler,
            bind_group,
        })
    }

    pub(in crate::terrain::renderer) fn create_shadow_depth_pipeline(
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
    ) -> wgpu::RenderPipeline {
        use crate::core::gpu_types::descriptor;
        let shader_source = crate::shader_sources::terrain_shadow_depth();
        let shader = device.registered_shader("terrain.shadow_depth.shader", &shader_source);

        let pipeline_layout =
            device.layout_for("terrain.shadow_depth.pipeline_layout", bind_group_layout);

        crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("terrain.shadow_depth.pipeline"),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, "vs_shadow", &[]),
                fragment: Some(descriptor::fragment_stage(&shader, "fs_shadow", &[])),
                primitive: wgpu::PrimitiveState {
                    // Render the heightfield caster two-sided so steep cliffs
                    // facing away from the sun cannot be culled and leak light
                    // onto basins or lower slopes behind them.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            },
        )
    }
}
