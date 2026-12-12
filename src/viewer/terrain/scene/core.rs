use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use super::*;
use crate::viewer::{event_loop::update_terrain_volumetrics_report, ipc::TerrainVolumetricsReport};

impl ViewerTerrainScene {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter: Arc<wgpu::Adapter>,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let bind_group_layout = device.bind_group_layout(
            "terrain_viewer.bind_group_layout",
            &[
                gpu_layout::uniform_with_size(
                    0, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::BufferSize::new(160),
                ),
                layout::unfilterable_texture_2d(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                layout::nonfiltering_sampler(2, wgpu::ShaderStages::VERTEX),
            ],
        );

        let shader = device.registered_shader("terrain_viewer.shader", TERRAIN_SHADER);

        let pipeline_layout = device.layout_for("terrain_viewer.pipeline_layout", &bind_group_layout);

        let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            &device,
            &descriptor::mesh_color_pipeline(
                "terrain_viewer.pipeline",
                &pipeline_layout,
                descriptor::vertex_stage(&shader, "vs_main", &[TERRAIN_VERTEX_LAYOUT]),
                descriptor::fragment_stage(
                    &shader,
                    "fs_main",
                    &[Some(wgpu::ColorTargetState::from(target_format))],
                ),
                true,
                wgpu::CompareFunction::Less,
            ),
        );

        #[cfg(feature = "enable-gpu-instancing")]
        // Match the offscreen terrain scatter composition mode.
        let scatter_renderer =
            crate::render::mesh_instanced::MeshInstancedRenderer::new_with_depth_state(
                &device,
                target_format,
                Some(wgpu::TextureFormat::Depth32Float),
                1,
                wgpu::CompareFunction::LessEqual,
                false,
            )?;
        #[cfg(feature = "enable-gpu-instancing")]
        let scatter_hlod_instance_buffer =
            device.tracked_vertex_upload(
                "terrain.viewer.scatter.hlod.instance_buffer",
                (std::mem::size_of::<f32>() * 16) as u64,
            )?;

        Ok(record_fields! { Self;
            (fields
                device,
                queue,
                adapter,
                pipeline,
                bind_group_layout,
            )
            (value None; depth_texture, depth_view)
            (fields
                depth_size: (0, 0),
            )
            (value None; snapshot_depth_texture, snapshot_class_texture, terrain)
            (fields
                pbr_config: crate::viewer::terrain::pbr_renderer::ViewerTerrainPbrConfig::default(),
                canonical_media: None,
                canonical_media_version: 0,
                canonical_media_options: crate::terrain::realtime_media::ViewerMediaOptions::default(),
            )
            (value None;
                canonical_media_pass, canonical_media_diagnostics, canonical_media_render_error,
                media_light_transmittance_fallback, media_light_transmittance_fallback_view,
                pbr_pipeline, class_id_pipeline, pbr_bind_group_layout, pbr_uniform_buffer,
                pbr_bind_group, terrain_ibl_renderer, terrain_ibl_hdr_path,
                terrain_ibl_specular_view, terrain_ibl_irradiance_view, terrain_ibl_brdf_view,
                terrain_ibl_sampler,
            )
            (fields
                terrain_ibl_specular_mip_count: 1,
            )
            (value None;
                terrain_ibl_fallback_cube, terrain_ibl_fallback_cube_view,
                terrain_ibl_fallback_brdf, terrain_ibl_fallback_brdf_view, height_ao_pipeline,
                height_ao_bind_group_layout, height_ao_texture, height_ao_view,
                height_ao_uniform_buffer, sun_vis_pipeline, sun_vis_bind_group_layout,
                sun_vis_texture, sun_vis_view, sun_vis_uniform_buffer, sampler_nearest,
                fallback_texture, fallback_texture_view, post_process, dof_pass, motion_blur_pass,
                motion_blur_depth_pass, volumetrics_pass, denoise_pass,
            )
            (fields
                surface_format: target_format,
            )
            (value None; overlay_stack, vector_overlay_stack)
            (fields
                oit_enabled: false,
                oit_mode: "off".to_string(),
            )
            (value None;
                wboit_color_texture, wboit_color_view, wboit_reveal_texture, wboit_reveal_view,
                wboit_compose_pipeline, wboit_compose_bind_group, wboit_compose_bind_group_layout,
                wboit_sampler,
            )
            (fields
                wboit_size: (0, 0),
            )
            (value None;
                csm_renderer, moment_pass, moment_blur_pass, csm_uniform_buffer, shadow_pipeline,
            )
            (value Vec::new(); shadow_uniform_buffers, shadow_bind_groups)
            (fields
                shadow_bind_group_revision: 0,
                // P1.4: TAA support
                taa_renderer: None,
                taa_jitter: crate::core::jitter::JitterState::new(),
            )
            (value None; taa_velocity_texture, taa_velocity_view)
            (fields
                taa_velocity_size: (0, 0),
                terrain_revision_counter: 0,
                #[cfg(feature = "enable-gpu-instancing")]
                scatter_renderer,
                #[cfg(feature = "enable-gpu-instancing")]
                scatter_hlod_instance_buffer,
                #[cfg(feature = "enable-gpu-instancing")]
                scatter_batches: Vec::new(),
                #[cfg(feature = "enable-gpu-instancing")]
                scatter_last_frame_stats: crate::terrain::scatter::TerrainScatterFrameStats::default(),
                scatter_elapsed_time: 0.0,
            )
        })
    }

    pub(crate) fn set_media(
        &mut self,
        medium: Option<crate::media::Medium>,
        version: u64,
        options: crate::terrain::realtime_media::ViewerMediaOptions,
    ) -> Result<()> {
        let format_changes = self.canonical_media.is_some() != medium.is_some();
        if let Some(value) = &medium {
            let majorant = crate::media::MajorantGrid::construct(value, version)
                .map_err(|error| anyhow::anyhow!("media majorant validation failed: {error}"))?;
            crate::media::TrackingContext::new(value.clone(), majorant)
                .map_err(|error| anyhow::anyhow!("media tracking validation failed: {error}"))?;
        }
        match &medium {
            Some(value) => options
                .validate(value, self.device.limits().max_texture_dimension_3d)
                .map_err(|error| anyhow::anyhow!(error))?,
            None if options != crate::terrain::realtime_media::ViewerMediaOptions::default() => {
                anyhow::bail!("viewer media options require a medium")
            }
            None => {}
        }
        self.canonical_media = medium;
        self.canonical_media_version = version;
        self.canonical_media_options = options;
        self.canonical_media_pass = None;
        self.canonical_media_diagnostics = None;
        self.canonical_media_render_error = None;
        if format_changes {
            assign_fields!(self; value None =>
                pbr_pipeline, class_id_pipeline, pbr_bind_group_layout, pbr_uniform_buffer,
                pbr_bind_group, dof_pass, wboit_compose_pipeline, wboit_compose_bind_group,
            );
            self.wboit_size = (0, 0);
            if let Some(stack) = self.vector_overlay_stack.as_mut() {
                assign_fields!(stack; value None =>
                    pipeline_triangles, pipeline_lines, pipeline_points, oit_pipeline_triangles,
                    oit_pipeline_lines, oit_pipeline_points, bind_group_layout, uniform_buffer,
                    bind_group, sampler,
                );
            }
        }
        self.invalidate_temporal_history();
        Ok(())
    }

    pub(crate) fn media_render_status(&self) -> (Option<serde_json::Value>, Option<String>) {
        let diagnostics = self
            .canonical_media_diagnostics
            .as_ref()
            .and_then(|diagnostics| serde_json::to_value(diagnostics).ok());
        (diagnostics, self.canonical_media_render_error.clone())
    }

    /// P0.1/M1: Set OIT mode for transparent overlay rendering
    pub fn set_oit_mode(&mut self, enabled: bool, mode: &str) {
        self.oit_enabled = enabled;
        self.oit_mode = mode.to_string();
        println!("[terrain_scene] OIT set: enabled={} mode={}", enabled, mode);
    }

    /// P1.4: Enable or disable TAA for terrain viewer
    pub fn set_taa_enabled(&mut self, enabled: bool) {
        if enabled && self.taa_renderer.is_none() {
            // Get current dimensions from depth texture or use defaults
            let (width, height) = if self.depth_size.0 > 0 {
                self.depth_size
            } else {
                (1920, 1080) // Default, will resize on first render
            };

            match crate::core::taa::TaaRenderer::new(&self.device, width, height) {
                Ok(renderer) => {
                    self.taa_renderer = Some(renderer);
                    println!("[terrain_taa] TAA renderer initialized ({width}x{height})");
                }
                Err(e) => {
                    eprintln!("[terrain_taa] Failed to create TAA renderer: {}", e);
                    return;
                }
            }
        }

        apply_if!(let Some(ref mut taa) = self.taa_renderer => taa.set_enabled(enabled));

        // Enable/disable jitter
        if enabled {
            self.taa_jitter = crate::core::jitter::JitterState::enabled();
            println!("[terrain_taa] TAA enabled with jitter");
        } else {
            self.taa_jitter = crate::core::jitter::JitterState::new();
            println!("[terrain_taa] TAA disabled");
        }
    }

    /// P1.4: Set TAA parameters (history weight, jitter scale)
    pub fn set_taa_params(&mut self, history_weight: Option<f32>, jitter_scale: Option<f32>) {
        if let Some(w) = history_weight {
            apply_if!(let Some(ref mut taa) = self.taa_renderer => taa.set_history_weight(w))
        }

        if let Some(scale) = jitter_scale {
            self.taa_jitter.set_scale(scale);
            // Note: we don't automatically disable jitter if scale is 0 here,
            // as the user might want to temporarily zero the scale but keep state enabled.
        }

        let current_weight = self
            .taa_renderer
            .as_ref()
            .map(|t| t.history_weight())
            .unwrap_or(0.0);
        println!(
            "[terrain_taa] params updated: weight={:.2} jitter_scale={:.2}",
            current_weight, self.taa_jitter.scale
        );
    }

    /// Configure PBR terrain rendering
    pub fn set_terrain_pbr(
        &mut self,
        enabled: Option<bool>,
        hdr_path: Option<String>,
        ibl_intensity: Option<f32>,
        hdr_rotate_deg: Option<f32>,
        shadow_technique: Option<String>,
        shadow_map_res: Option<u32>,
        exposure: Option<f32>,
        msaa: Option<u32>,
        normal_strength: Option<f32>,
        height_ao: Option<crate::viewer::viewer_enums::ViewerHeightAoConfig>,
        sun_visibility: Option<crate::viewer::viewer_enums::ViewerSunVisConfig>,
        materials: Option<crate::viewer::viewer_enums::ViewerMaterialLayerConfig>,
        vector_overlay: Option<crate::viewer::viewer_enums::ViewerVectorOverlayConfig>,
        tonemap: Option<crate::viewer::viewer_enums::ViewerTonemapConfig>,
        lens_effects: Option<crate::viewer::viewer_enums::ViewerLensEffectsConfig>,
        dof: Option<crate::viewer::viewer_enums::ViewerDofConfig>,
        motion_blur: Option<crate::viewer::viewer_enums::ViewerMotionBlurConfig>,
        volumetrics: Option<crate::viewer::viewer_enums::ViewerVolumetricsConfig>,
        denoise: Option<crate::viewer::viewer_enums::ViewerDenoiseConfig>,
        debug_mode: Option<u32>,
    ) -> Result<()> {
        // Stage every configuration change first. Shadow resources are also
        // staged before this candidate is published, so a rejected allocation
        // cannot leave the scene configured for resources it does not own.
        let mut candidate = self.pbr_config.clone();
        candidate.apply_updates(
            enabled,
            hdr_path,
            ibl_intensity,
            hdr_rotate_deg,
            shadow_technique,
            shadow_map_res,
            exposure,
            msaa,
            normal_strength,
            height_ao,
            sun_visibility,
            materials,
            vector_overlay,
            tonemap,
            denoise.clone(),
            debug_mode,
        );

        // Handle specialized config updates
        apply_if! {
            let Some(lens) = lens_effects => candidate.apply_lens_effects(lens),

            let Some(d) = dof => candidate.apply_dof(d),

            let Some(mb) = motion_blur => candidate.apply_motion_blur(mb),

            let Some(v) = volumetrics => candidate.apply_volumetrics(v),
        }

        let requires_moments =
            crate::viewer::terrain::pbr_renderer::shadow_technique_requires_moments(
                &candidate.shadow_technique,
            );
        crate::shadows::validate_shadow_allocation_budget(
            candidate.shadow_map_res.clamp(512, 8192),
            4,
            requires_moments,
        )?;
        apply_if!(candidate.enabled =>
            self.init_shadows_for_config(
                candidate.shadow_map_res.clamp(512, 8192),
                requires_moments,
            )?);
        self.pbr_config = candidate;

        // Re-init specialized passes if enabled
        apply_if! {
            self.pbr_config.lens_effects.enabled => self.init_post_process(),
            self.pbr_config.dof.enabled => self.init_dof_pass(),
            self.pbr_config.denoise.enabled => self.init_denoise_pass(),
            !self.pbr_config.volumetrics.is_effectively_enabled()
                || self.pbr_config.volumetrics.density_volumes.is_empty() =>
                update_terrain_volumetrics_report(TerrainVolumetricsReport::default()),
        }

        println!(
            "[terrain_pbr] updated: {}",
            self.pbr_config.to_display_string()
        );
        Ok(())
    }
}
