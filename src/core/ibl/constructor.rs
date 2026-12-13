use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::error::RenderResult;

impl IBLRenderer {
    pub fn new(device: &wgpu::Device, quality: IBLQuality) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        // IBL precompute feeds the deterministic terrain reference. Assemble
        // it through the certificate-aware registry so normalized WGSL hashes
        // describe exactly the source wgpu compiles.
        let equirect_source = crate::shader_sources::ibl_equirect();
        let prefilter_source = crate::shader_sources::ibl_prefilter();
        let brdf_source = crate::shader_sources::ibl_brdf();
        repeat_calls! { bind [function crate::core::shader_registry::create_labeled_shader_module];
            shader_equirect => (device, "ibl.precompute.shader.equirect", &equirect_source),
            shader_prefilter => (device, "ibl.precompute.shader.prefilter", &prefilter_source),
            shader_brdf => (device, "ibl.precompute.shader.brdf", &brdf_source),
        };

        let sampled_input_layout = |label, input_dimension| {
            device.bind_group_layout(label, &[
                layout::compute::uniform(0),
                layout::filterable_texture(1, wgpu::ShaderStages::COMPUTE, input_dimension),
                layout::filtering_sampler(2, wgpu::ShaderStages::COMPUTE),
                layout::storage_texture(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureViewDimension::D2Array,
                    wgpu::StorageTextureAccess::WriteOnly,
                ),
            ])
        };
        repeat_calls! { bind [function sampled_input_layout];
            equirect_layout => ("ibl.precompute.equirect.layout", wgpu::TextureViewDimension::D2),
            convolve_layout => ("ibl.precompute.convolve.layout", wgpu::TextureViewDimension::Cube),
        };

        let brdf_layout = device.bind_group_layout("ibl.precompute.brdf.layout", &[
            layout::compute::uniform(0),
            layout::compute::write_only_texture_2d(1, wgpu::TextureFormat::Rgba16Float),
        ]);

        let pbr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl.runtime.pbr.layout"),
            entries: &repeat_calls! { array using [function layout::filterable_texture];
                (0, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::Cube),
                (1, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::Cube),
                ; after [
                    layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
                    layout::filterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT)
                ]
            },
        });

        let create_pipeline = |label, layout_label, bind_group_layout, shader, entry| {
            let pipeline_layout = device.pipeline_layout(layout_label, &[bind_group_layout]);
            device.compute_entry(label, &pipeline_layout, shader, entry)
        };

        repeat_calls! { bind [function create_pipeline];
            equirect_pipeline => (
                "ibl.precompute.pipeline.equirect",
                "ibl.precompute.layout.equirect",
                &equirect_layout,
                &shader_equirect,
                "cs_equirect_to_cubemap",
            ),
            irradiance_pipeline => (
                "ibl.precompute.pipeline.irradiance",
                "ibl.precompute.layout.irradiance",
                &convolve_layout,
                &shader_prefilter,
                "cs_irradiance_convolve",
            ),
            specular_pipeline => (
                "ibl.precompute.pipeline.specular",
                "ibl.precompute.layout.specular",
                &convolve_layout,
                &shader_prefilter,
                "cs_specular_prefilter",
            ),
            brdf_pipeline => (
                "ibl.precompute.pipeline.brdf",
                "ibl.precompute.layout.brdf",
                &brdf_layout,
                &shader_brdf,
                "cs_brdf_lut",
            ),
        };

        let base_resolution = quality.base_environment_size();
        let uniforms = PrefilterUniforms::new(base_resolution, quality);
        let uniform_buffer = device.tracked_updatable_uniform("ibl.prefilter.uniforms", &uniforms)?;

        let create_sampler = |label, address_mode_u| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u,
                lod_max_clamp: 16.0,
                ..descriptor::deterministic_sampler(
                    label, wgpu::FilterMode::Linear, wgpu::FilterMode::Linear,
                )
            })
        };
        let env_sampler =
            create_sampler("ibl.runtime.sampler", wgpu::AddressMode::ClampToEdge);
        // Separate sampler for equirectangular sampling: Repeat on U to avoid horizontal seam
        let equirect_sampler =
            create_sampler("ibl.precompute.equirect.sampler", wgpu::AddressMode::Repeat);

        Ok(record_fields! { Self;
            (fields
                quality,
                base_resolution,
                equirect_layout,
                convolve_layout,
                brdf_layout,
                pbr_layout,
                equirect_pipeline,
                irradiance_pipeline,
                specular_pipeline,
                brdf_pipeline,
                uniforms,
                uniform_buffer,
            )
            (value None;
                environment_equirect, environment_cubemap, environment_view, irradiance_map,
                irradiance_view, specular_map, specular_view, brdf_lut, brdf_view,
                specular_size_override, irradiance_size_override, brdf_size_override,
            )
            (fields
                env_sampler,
                equirect_sampler,
                cache: None,
                pbr_bind_group: None,
                is_initialized: false,
            )
        })
    }
}
