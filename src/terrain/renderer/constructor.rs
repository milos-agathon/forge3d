use crate::core::gpu_types::{DeviceSetup as _, texture_usage, QueueUpload as _};
#[cfg(feature = "enable-gpu-instancing")]
use super::core::TERRAIN_DEPTH_FORMAT;
use super::*;
use crate::core::resource_tracker::{tracked_single_level_texture, StorageBufferUsage};
use wgpu::{Adapter, Device, Queue};

impl TerrainScene {
    /// Internal constructor used by Python and (later) the viewer.
    pub fn new(device: Arc<Device>, queue: Arc<Queue>, adapter: Arc<Adapter>) -> Result<Self> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        #[cfg(feature = "enable-globe")]
        use crate::core::{gpu_types::layout, resource_tracker::tracked_empty_uniform_buffer};
        let allocation_owner = crate::core::resource_tracker::AllocationOwner::new();
        let _allocation_scope = allocation_owner.activate();
        let height_page_table_fallback_buffer = {
            let _height_scope = allocation_owner.activate_group("orbis.height");
            crate::terrain::page_table::create_disabled_page_table(device.as_ref())?
        };
        let base_layouts = create_base_bind_group_layouts(device.as_ref());
        let bind_group_layout = base_layouts.bind_group_layout;
        let ibl_bind_group_layout = base_layouts.ibl_bind_group_layout;
        let blit_bind_group_layout = base_layouts.blit_bind_group_layout;

        let base_resources = create_base_init_resources(device.as_ref(), queue.as_ref())?;
        bind_fields!(base_resources; sampler_linear, height_curve_lut_sampler);
        let atmosphere_resources =
            create_atmosphere_init_resources(device.as_ref(), queue.as_ref())?;
        bind_fields!(atmosphere_resources;
            sky_bind_group_layout0, sky_bind_group_layout1, sky_pipeline,
            aether_sky_bind_group_layout2, aether_sky_pipeline, atmosphere_lut_cache,
            sky_fallback_texture, sky_fallback_view,
        );
        let atmosphere_scattering_fallback_texture =
            atmosphere_resources.scattering_fallback_texture;
        let atmosphere_scattering_fallback_view = atmosphere_resources.scattering_fallback_view;
        bind_fields!(base_resources;
            height_curve_identity_texture, height_curve_identity_view, water_mask_fallback_texture,
            water_mask_fallback_view, detail_normal_fallback_view, detail_normal_sampler,
        );
        let categorical_fallback_texture =
            crate::terrain::categorical_raster::create_id_texture(&device, 1, 1, 1)?;
        let categorical_fallback_view =
            categorical_fallback_texture.default_view();

        let heightfield_resources =
            create_heightfield_init_resources(device.as_ref(), queue.as_ref())?;
        let light_buffer = LightBuffer::new(&device)?;
        let color_format = select_value!(crate::core::gpu::deterministic_mode() =>
            wgpu::TextureFormat::Rgba16Float; otherwise wgpu::TextureFormat::Rgba8Unorm);
        let light_buffer_layout = light_buffer.bind_group_layout();

        let shadow_bind_group_layout = Self::create_shadow_bind_group_layout(device.as_ref());

        let fog_bind_group_layout = Self::create_fog_bind_group_layout(device.as_ref());
        let fog_uniform_buffer = device
            .tracked_updatable_uniform("terrain.fog.uniform_buffer", &FogUniforms::disabled())?;
        let media_light_transmittance_fallback_texture = tracked_single_level_texture(
            &device, "nephele.media.light_transmittance.fallback", extent_2d(1, 1),
            wgpu::TextureDimension::D3, wgpu::TextureFormat::Rgba16Float, texture_usage::SAMPLED_UPLOAD,
        )?;
        queue.write_image_2d(
            &media_light_transmittance_fallback_texture,
            bytemuck::cast_slice(&[half::f16::ONE.to_bits(); 4]),
            8, 1, 1,
        );
        let media_light_transmittance_fallback_view = media_light_transmittance_fallback_texture.default_view();

        let water_reflection_bind_group_layout =
            Self::create_water_reflection_bind_group_layout(device.as_ref());
        let water_reflection_resources =
            create_water_reflection_init_resources(device.as_ref(), queue.as_ref(), color_format)?;
        bind_fields!(water_reflection_resources;
            water_reflection_uniform_buffer, water_reflection_texture, water_reflection_view,
            water_reflection_sampler, water_reflection_depth_texture, water_reflection_depth_view,
            water_reflection_size, water_reflection_fallback_view,
        );

        let material_layer_bind_group_layout =
            Self::create_material_layer_bind_group_layout(device.as_ref());
        let visibility_resolve_bind_group_layout =
            Self::create_visibility_resolve_bind_group_layout(device.as_ref());
        let material_layer_uniform_buffer = device.tracked_updatable_uniform(
            "terrain.material_layer.uniform_buffer", &MaterialLayerUniforms::disabled(),
        )?;

        // VT fallback resources
        let bindless_bc = super::virtual_texture::bindless_bc_supported(device.as_ref());
        let fallback_specs = if bindless_bc {
            vec![
                (
                    wgpu::TextureFormat::Bc7RgbaUnormSrgb,
                    crate::core::compressed_textures::encode_bc7_rgba8(&[255; 4 * 4 * 4], 4, 4)
                        .map_err(anyhow::Error::msg)?,
                ),
                (
                    wgpu::TextureFormat::Bc5RgUnorm,
                    crate::core::compressed_textures::encode_bc5_rg8(&[128; 4 * 4 * 2], 4, 4)
                        .map_err(anyhow::Error::msg)?,
                ),
                (
                    wgpu::TextureFormat::Bc7RgbaUnorm,
                    crate::core::compressed_textures::encode_bc7_rgba8(&[255; 4 * 4 * 4], 4, 4)
                        .map_err(anyhow::Error::msg)?,
                ),
            ]
        } else {
            vec![(wgpu::TextureFormat::Rgba8UnormSrgb, vec![255; 4])]
        };
        let mut vt_atlas_fallback_textures = Vec::with_capacity(fallback_specs.len());
        let mut vt_atlas_fallback_views = Vec::with_capacity(fallback_specs.len());
        for (index, (format, data)) in fallback_specs.into_iter().enumerate() {
            let side = if format.is_compressed() { 4 } else { 1 };
            let texture = device.tracked_sampled_upload("vt_atlas_fallback", [side, side], format)?;
            let view = texture.create_view(&crate::core::gpu_types::descriptor::formatted_2d_view(
                "vt_atlas_fallback_view", format,
            ));
            queue.write_texture(
                texture.as_image_copy(),
                &data,
                descriptor::image_data_layout(
                    if format.is_compressed() { 16 } else { 4 },
                    select_value!(format.is_compressed() => side / 4; otherwise side),
                ),
                extent_2d(side, side),
            );
            debug_assert_eq!(index, vt_atlas_fallback_textures.len());
            vt_atlas_fallback_textures.push(texture);
            vt_atlas_fallback_views.push(view);
        }

        let vt_page_table_fallback_texture = tracked_single_level_texture(
            &device, "vt_page_table_fallback",
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: super::core::MATERIAL_LAYER_CAPACITY as u32,
            },
            wgpu::TextureDimension::D2, wgpu::TextureFormat::Rgba32Float, texture_usage::SAMPLED_UPLOAD,
        )?;

        let vt_page_table_fallback_view =
            vt_page_table_fallback_texture.create_view(&crate::core::gpu_types::descriptor::single_mip_array_view(
                "vt_page_table_fallback_view",
                wgpu::TextureFormat::Rgba32Float,
                super::core::MATERIAL_LAYER_CAPACITY as u32,
            ));

        let vt_page_table_fallback_data = vec![0u8; 16 * super::core::MATERIAL_LAYER_CAPACITY];
        queue.write_image(
            &vt_page_table_fallback_texture, &vt_page_table_fallback_data,
            16,
            crate::core::texture_layout::extent_3d(1, 1, super::core::MATERIAL_LAYER_CAPACITY as u32),
        );

        // Must cover TerrainVTUniformsGpu (3x vec4<u32> config + 3x
        // 2x-vec4<u32> per-family records + the bounded-feedback
        // config3 vec4<u32> = 160 bytes). `vt_uniform_buffer_covers_gpu_struct`
        // in virtual_texture.rs fails if this drifts.
        let vt_uniform_buffer = device.tracked_uniform_upload(
            "vt_uniforms", crate::terrain::renderer::virtual_texture::VT_UNIFORM_BUFFER_BYTES,
        )?;

        let vt_fallback_uniform_buffer = device.tracked_uniform_upload("vt_fallback_colors", 256)?;

        let vt_feedback_fallback_buffer = StorageBufferUsage::NO_COPY
            .initialize(&device, "vt_feedback_fallback", bytemuck::cast_slice(&[0u32; 4]))?;
        let vt_frame_counters_buffer = StorageBufferUsage::COPY_SRC_DST
            .initialize(&device, "terrain.vt.frame_counters", bytemuck::cast_slice(&[0u32; 4]))?;

        let vt_atlas_sampler = device.deterministic_sampler(
            "vt_atlas_sampler", wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest,
        );
        let probe_grid_uniform_buffer = device.tracked_updatable_uniform(
            "terrain.probes.grid_uniform_buffer",
            &crate::terrain::probes::ProbeGridUniformsGpu::disabled(),
        )?;
        let probe_ssbo_init = [crate::terrain::probes::GpuProbeData::zeroed()];
        let probe_ssbo = StorageBufferUsage::COPY_DST
            .initialize(&device, "terrain.probes.ssbo", bytemuck::cast_slice(&probe_ssbo_init))?;
        let probe_grid_uniform_alloc_bytes =
            std::mem::size_of::<crate::terrain::probes::ProbeGridUniformsGpu>() as u64;
        let probe_ssbo_alloc_bytes =
            std::mem::size_of::<crate::terrain::probes::GpuProbeData>() as u64;
        let reflection_probe_grid_uniform_buffer = device.tracked_updatable_uniform(
            "terrain.reflection_probes.grid_uniform_buffer",
            &crate::terrain::probes::ReflectionProbeGridUniformsGpu::disabled(),
        )?;
        let reflection_probe_grid_uniform_alloc_bytes =
            std::mem::size_of::<crate::terrain::probes::ReflectionProbeGridUniformsGpu>() as u64;
        let reflection_probe_sampler = device.deterministic_sampler(
            "terrain.reflection_probes.sampler", wgpu::FilterMode::Linear, wgpu::FilterMode::Linear,
        );
        let reflection_probe_fallback_texture = tracked_single_level_texture(
            &device, "terrain.reflection_probes.fallback_texture",
            crate::core::texture_layout::extent_3d(1, 1, 6), wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba16Float, texture_usage::SAMPLED_UPLOAD,
        )?;
        let reflection_probe_fallback_zeroes = [0u16; 4 * 6];
        queue.write_image(
            &reflection_probe_fallback_texture,
            bytemuck::cast_slice(&reflection_probe_fallback_zeroes),
            8, crate::core::texture_layout::extent_3d(1, 1, 6),
        );
        let reflection_probe_fallback_view =
            reflection_probe_fallback_texture.create_view(&crate::core::gpu_types::descriptor::single_mip_array_view(
                "terrain.reflection_probes.fallback_view",
                wgpu::TextureFormat::Rgba16Float,
                6,
            ));
        let reflection_probe_view =
            reflection_probe_fallback_texture.create_view(&crate::core::gpu_types::descriptor::single_mip_array_view(
                "terrain.reflection_probes.active_view",
                wgpu::TextureFormat::Rgba16Float,
                6,
            ));

        // A DX12 forward variant depends on the DEM and frame settings. Select
        // it on the first draw, as we already do for clipmap geometry.
        let eager_forward = !super::pipeline_cache::needs_fxc_specialization(&adapter);
        let make_forward = || Self::create_forward_pipeline(
            device.as_ref(),
            [
                &bind_group_layout,
                light_buffer_layout,
                &ibl_bind_group_layout,
                &shadow_bind_group_layout,
                &fog_bind_group_layout,
                &water_reflection_bind_group_layout,
                &material_layer_bind_group_layout,
            ],
            color_format,
            1,
            super::pipeline_cache::ForwardGeometry::Grid(super::pipeline_cache::ForwardShader::General),
        );
        let pipeline = eager_forward.then(make_forward).transpose()?;
        let clipmap_pipeline = None;
        let water_reflection_pipeline = once_cell::sync::OnceCell::new();
        apply_if!(eager_forward => water_reflection_pipeline.get_or_try_init(make_forward)?);

        let blit_pipeline =
            Self::create_blit_pipeline(device.as_ref(), &blit_bind_group_layout, color_format, 1);
        let aov_blit_pipeline = Self::create_blit_pipeline(
            device.as_ref(),
            &blit_bind_group_layout,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let background_blit_pipeline = Self::create_depth_blit_pipeline(
            device.as_ref(),
            &blit_bind_group_layout,
            color_format,
            1,
        );
        let aether_background_blit_pipeline = Self::create_aether_depth_blit_pipeline(
            device.as_ref(),
            &blit_bind_group_layout,
            color_format,
            1,
        );
        let normal_blit_pipeline = Self::create_normal_blit_pipeline(
            device.as_ref(),
            &blit_bind_group_layout,
            wgpu::TextureFormat::Rgba16Float,
            1,
        );
        let (
            media_tonemap_bind_group_layout,
            media_tonemap_pipeline,
            media_tonemap_sampler,
            media_tonemap_lut_sampler,
        ) = Self::create_media_tonemap_pipeline(device.as_ref(), color_format);
        let media_tonemap_identity_lut = tracked_single_level_texture(
            device.as_ref(), "nephele.media.tonemap.identity_lut",
            record_fields!(wgpu::Extent3d; (value 2; width, height, depth_or_array_layers)),
            wgpu::TextureDimension::D3, wgpu::TextureFormat::Rgba8Unorm, texture_usage::SAMPLED_UPLOAD,
        )?;
        let identity_lut: [u8; 32] = [
            0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 255, 255, 0, 255, 0, 0, 255, 255, 255, 0,
            255, 255, 0, 255, 255, 255, 255, 255, 255, 255,
        ];
        queue.write_image(
            &media_tonemap_identity_lut, &identity_lut,
            8, record_fields!(wgpu::Extent3d; (value 2; width, height, depth_or_array_layers)),
        );
        let media_tonemap_identity_lut_view =
            media_tonemap_identity_lut.default_view();
        let offline_compute = Self::create_offline_compute_resources(device.as_ref());

        #[cfg(feature = "enable-gpu-instancing")]
        // Terrain scatter is composited after the terrain pass. Keep the shared instancing
        // renderer reusable, but avoid inheriting terrain-depth mismatches into this path.
        let scatter_renderer =
            crate::render::mesh_instanced::MeshInstancedRenderer::new_with_depth_state_and_shadow_layout(
                device.as_ref(),
                color_format,
                Some(TERRAIN_DEPTH_FORMAT),
                1,
                wgpu::CompareFunction::Always,
                false,
                Some(&shadow_bind_group_layout),
            )?;

        let noop_shadow =
            Self::create_noop_shadow(device.as_ref(), queue.as_ref(), &shadow_bind_group_layout)?;

        let shadow_debug_mode = crate::core::shadows::parse_shadow_debug_env();
        let csm_config = crate::shadows::CsmConfig {
            cascade_count: 4,
            shadow_map_size: 2048,
            max_shadow_distance: 3000.0,
            pcf_kernel_size: 3,
            depth_bias: 0.0005,
            slope_bias: 0.001,
            peter_panning_offset: 0.0002,
            enable_evsm: true,
            stabilize_cascades: true,
            cascade_blend_range: 0.1,
            debug_mode: shadow_debug_mode,
            ..Default::default()
        };
        if shadow_debug_mode > 0 {
            log::info!(
                target: "terrain.shadow",
                "Shadow debug mode enabled: {} (FORGE3D_TERRAIN_SHADOW_DEBUG)",
                shadow_debug_mode
            );
        }
        let csm_renderer = crate::shadows::CsmRenderer::new(device.as_ref(), csm_config)?;

        let shadow_depth_bind_group_layout =
            Self::create_shadow_depth_bind_group_layout(device.as_ref());
        let shadow_depth_pipeline =
            Self::create_shadow_depth_pipeline(device.as_ref(), &shadow_depth_bind_group_layout);

        #[cfg(feature = "enable-globe")]
        let orbis_globe_background_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("orbis.globe.background.layout"),
                entries: &layout::uniform_fragment_texture_sampler(wgpu::ShaderStages::FRAGMENT),
            });
        #[cfg(feature = "enable-globe")]
        let orbis_globe_background_uniform = tracked_empty_uniform_buffer::<super::orbis_globe_background::OrbisGlobeUniforms>(
            &device,
            "orbis.globe.background.uniform",
        )?;
        #[cfg(feature = "enable-globe")]
        let (orbis_earth_texture, orbis_earth_view) =
            super::orbis_globe_background::create_orbis_earth_texture(
                &device,
                &queue,
                1,
                1,
                &[9, 24, 31, 255],
            )?;
        #[cfg(feature = "enable-globe")]
        let orbis_earth_sampler = device.create_sampler(
            &descriptor::longitude_sampler("orbis.globe.earth-sampler"),
        );
        #[cfg(feature = "enable-globe")]
        let orbis_globe_background_bind_group =
            super::orbis_globe_background::create_orbis_globe_background_bind_group(
                &device,
                &orbis_globe_background_layout,
                &orbis_globe_background_uniform,
                &orbis_earth_view,
                &orbis_earth_sampler,
            );

        let tracker = crate::core::memory_tracker::global_tracker();
        tracker.track_buffer_allocation(probe_grid_uniform_alloc_bytes, false)?;
        tracker.track_buffer_allocation(probe_ssbo_alloc_bytes, false)?;
        tracker.track_buffer_allocation(reflection_probe_grid_uniform_alloc_bytes, false)?;
        // These allocation labels were originally generated from call sites. They are
        // part of signed certificates, so preserve them independently of source layout.
        use crate::core::resource_tracker::register_texture_labeled;
        let tracked_scene_textures = repeat_calls! { vec using [function register_texture_labeled];
            ("src/terrain/renderer/constructor.rs:669", 1, 1, wgpu::TextureFormat::Rgba8Unorm),
            ("src/terrain/renderer/constructor.rs:670", 256, 1, wgpu::TextureFormat::R32Float),
            ("src/terrain/renderer/constructor.rs:671", 1, 1, wgpu::TextureFormat::R8Unorm),
            ("src/terrain/renderer/constructor.rs:672", 1, 1, wgpu::TextureFormat::R32Float),
            ("src/terrain/renderer/constructor.rs:673", 512, 512, color_format),
            (
                "src/terrain/renderer/constructor.rs:674", 512, 512,
                wgpu::TextureFormat::Depth32Float,
            ),
            ("src/terrain/renderer/constructor.rs:679", 1, 1, wgpu::TextureFormat::Rgba8UnormSrgb),
            ("src/terrain/renderer/constructor.rs:684", 1, 1, wgpu::TextureFormat::Rgba32Float),
            ("src/terrain/renderer/constructor.rs:685", 1, 1, wgpu::TextureFormat::Rgba16Float),
        };

        let pipeline_cache = PipelineCache {
            sample_count: 1,
            color_format,
            pipeline,
            forward_shader: super::pipeline_cache::ForwardShader::General,
            clipmap_pipeline,
            visibility_write_pipeline: None,
            visibility_resolve_pipeline: None,
        };

        Ok(Self {
            gpu_generation: None,
            concordia: None,
            concordia_report: String::new(),
            concordia_geometry_signature: None,
            concordia_readbacks: None,
            device,
            queue,
            adapter,
            allocation_owner,
            last_anamnesis_pass_keys: std::collections::BTreeMap::new(),
            pipeline: Mutex::new(pipeline_cache),
            bind_group_layout,
            ibl_bind_group_layout,
            blit_bind_group_layout,
            blit_pipeline,
            aov_blit_pipeline,
            background_blit_pipeline,
            aether_background_blit_pipeline,
            normal_blit_pipeline,
            media_tonemap_bind_group_layout,
            media_tonemap_pipeline,
            media_tonemap_sampler,
            _media_tonemap_identity_lut: media_tonemap_identity_lut,
            media_tonemap_identity_lut_view,
            media_tonemap_lut_sampler,
            media_tonemap_lut: Mutex::new(None),
            offline_compute,
            sampler_linear,
            sky_bind_group_layout0,
            sky_bind_group_layout1,
            sky_pipeline,
            aether_sky_bind_group_layout2,
            aether_sky_pipeline,
            atmosphere_lut_cache,
            _sky_fallback_texture: sky_fallback_texture,
            sky_fallback_view,
            _atmosphere_scattering_fallback_texture: atmosphere_scattering_fallback_texture,
            atmosphere_scattering_fallback_view,
            _height_curve_identity_texture: height_curve_identity_texture,
            height_curve_identity_view,
            _water_mask_fallback_texture: water_mask_fallback_texture,
            water_mask_fallback_view,
            ao_debug_view: None,
            coarse_ao_texture: None,
            coarse_ao_view: None,
            detail_normal_fallback_view,
            _categorical_fallback_texture: categorical_fallback_texture,
            categorical_fallback_view,
            detail_normal_sampler,
            heightfield_resources,
            height_ao_output: Default::default(),
            sun_vis_output: Default::default(),
            height_curve_lut_sampler,
            color_format,
            light_buffer: Arc::new(Mutex::new(light_buffer)),
            light_override: Mutex::new(None),
            noop_shadow,
            csm_renderer,
            shadow_depth_pipeline,
            shadow_depth_bind_group_layout,
            shadow_bind_group_layout,
            shadow_pcss_radius: 0.0,
            shadow_technique: 1,
            moment_pass: None,
            moment_blur_pass: None,
            fog_bind_group_layout,
            fog_uniform_buffer,
            _media_light_transmittance_fallback_texture: media_light_transmittance_fallback_texture,
            media_light_transmittance_fallback_view,
            water_reflection_bind_group_layout,
            water_reflection_uniform_buffer,
            water_reflection_texture: Mutex::new(water_reflection_texture),
            water_reflection_view: Mutex::new(water_reflection_view),
            water_reflection_sampler,
            water_reflection_depth_texture: Mutex::new(water_reflection_depth_texture),
            water_reflection_depth_view: Mutex::new(water_reflection_depth_view),
            water_reflection_size: Mutex::new(water_reflection_size),
            water_reflection_fallback_view,
            water_reflection_pipeline,
            material_layer_bind_group_layout,
            visibility_resolve_bind_group_layout,
            material_layer_uniform_buffer,
            vt_uniform_buffer,
            vt_fallback_uniform_buffer,
            _vt_atlas_fallback_textures: vt_atlas_fallback_textures,
            vt_atlas_fallback_views,
            _vt_page_table_fallback_texture: vt_page_table_fallback_texture,
            vt_page_table_fallback_view,
            vt_feedback_fallback_buffer,
            height_page_table_fallback_buffer,
            vt_frame_counters_buffer,
            vt_atlas_sampler,
            probe_grid_uniform_buffer,
            probe_ssbo,
            probe_grid_uniform_alloc_bytes,
            probe_ssbo_alloc_bytes,
            probe_grid_uniform_bytes: 0,
            probe_ssbo_bytes: 0,
            probe_cache_key: None,
            probe_cached_grid: None,
            probe_cached_data: Vec::new(),
            reflection_probe_grid_uniform_buffer,
            reflection_probe_sampler,
            reflection_probe_fallback_texture,
            _reflection_probe_fallback_view: reflection_probe_fallback_view,
            reflection_probe_texture: None,
            reflection_probe_view,
            reflection_probe_grid_uniform_alloc_bytes,
            reflection_probe_grid_uniform_bytes: 0,
            reflection_probe_texture_alloc_bytes: 0,
            reflection_probe_texture_bytes: 0,
            reflection_probe_cache_key: None,
            reflection_probe_cached_grid: None,
            reflection_probe_count: 0,
            reflection_probe_resolution: 0,
            reflection_probe_mip_levels: 0,
            #[cfg(feature = "enable-renderer-config")]
            config: Arc::new(Mutex::new(crate::render::params::RendererConfig::default())),
            aov_pipeline: Mutex::new(None),
            #[cfg(feature = "enable-globe")]
            orbis_coverage_pipeline: Mutex::new(None),
            #[cfg(feature = "enable-globe")]
            orbis_globe_background_layout,
            #[cfg(feature = "enable-globe")]
            orbis_globe_background_uniform,
            #[cfg(feature = "enable-globe")]
            orbis_globe_background_bind_group,
            #[cfg(feature = "enable-globe")]
            orbis_earth_texture,
            #[cfg(feature = "enable-globe")]
            orbis_earth_view,
            #[cfg(feature = "enable-globe")]
            orbis_earth_sampler,
            #[cfg(feature = "enable-globe")]
            orbis_earth_textured: false,
            #[cfg(feature = "enable-globe")]
            orbis_globe_background_pipeline: Mutex::new(None),
            _dof_renderer: Mutex::new(None),
            offline_state: Mutex::new(None),
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_renderer,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_renderer_sample_count: 1,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_concordia: false,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_renderer_format: color_format,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_renderer_depth_test: false,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_renderer_identity: false,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_batches: Vec::new(),
            #[cfg(feature = "enable-gpu-instancing")]
            scatter_last_frame_stats: crate::terrain::scatter::TerrainScatterFrameStats::default(),
            material_vt: Mutex::new(super::virtual_texture::TerrainMaterialVT::new()),
            visibility_buffer: Mutex::new(None),
            cpu_visibility_oracle: Mutex::new(None),
            pending_cpu_visibility_oracle: Mutex::new(None),
            viewer_heightmap: None,
            geometry_provider: None,
            two_phase_culler: None,
            terrain_minmax_pyramid: None,
            culling_stats: crate::terrain::culling::two_phase::CullingStats::default(),
            height_streaming: None,
            media_resources: Mutex::new(None),
            media_terrain_occlusion_enabled: Mutex::new(true),
            height_detail_blend_override: None,
            #[cfg(feature = "enable-globe")]
            orbis_capture_request: None,
            #[cfg(feature = "enable-globe")]
            orbis_pending_capture: None,
            #[cfg(feature = "enable-globe")]
            orbis_descent_active: false,
            gpu_timing: Mutex::new(None),
            _tracked_scene_textures: tracked_scene_textures,
        })
    }

    pub(in crate::terrain::renderer) fn blit_sampler(
        &self,
        sampling: &crate::terrain::render_params::SamplingSettingsNative,
        label: &str,
    ) -> wgpu::Sampler {
        let filter = |mode| crate::core::gpu::deterministic_filter_mode(match mode {
            FilterModeNative::Linear => wgpu::FilterMode::Linear,
            FilterModeNative::Nearest => wgpu::FilterMode::Nearest,
        });
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            // Framebuffer edges cannot wrap like repeating material textures.
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter(sampling.mag_filter),
            min_filter: filter(sampling.min_filter),
            mipmap_filter: filter(sampling.mip_filter),
            anisotropy_clamp: select_value!(crate::core::gpu::deterministic_mode() =>
                1; otherwise sampling.anisotropy as u16),
            ..Default::default()
        })
    }
}
