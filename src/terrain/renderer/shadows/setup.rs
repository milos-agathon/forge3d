use super::*;
use crate::lighting::types::ShadowTechnique;

fn terrain_shadow_uniform_params(
    settings: &crate::terrain::render_params::ShadowSettingsNative,
) -> ([f32; 4], [f32; 4]) {
    (
        [
            settings.pcss_blocker_radius,
            settings.pcss_filter_radius,
            0.0005,
            settings.light_size,
        ],
        [settings.pcss_light_radius, 0.0, 0.0, 0.0],
    )
}

pub(in crate::terrain::renderer) struct ShadowSetup {
    pub(in crate::terrain::renderer) eye: glam::Vec3,
    pub(in crate::terrain::renderer) view_matrix: glam::Mat4,
    pub(in crate::terrain::renderer) proj_matrix: glam::Mat4,
    pub(in crate::terrain::renderer) height_exag: f32,
    pub(in crate::terrain::renderer) height_min: f32,
    pub(in crate::terrain::renderer) shadow_bind_group: Option<wgpu::BindGroup>,
}

impl TerrainScene {
    fn generate_shadow_moments(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        technique: ShadowTechnique,
    ) -> Result<()> {
        let Some(moment_pass) = self.moment_pass.as_mut() else {
            return Ok(());
        };
        let csm = self
            .csm_renderer
            .as_ref()
            .ok_or_else(|| anyhow!("shadow moments require an active atlas"))?;
        let Some(moment_texture) = csm.evsm_maps.as_ref() else {
            return Ok(());
        };

        let cascade_count = csm.config.cascade_count;
        let shadow_map_size = csm.config.shadow_map_size;
        let positive_exponent = csm.uniforms.evsm_positive_exp;
        let negative_exponent = csm.uniforms.evsm_negative_exp;
        moment_pass.prepare_textures_checked(
            &self.device,
            csm.shadow_maps.as_ref(),
            moment_texture,
        )?;
        moment_pass.execute_checked(
            &self.queue,
            encoder,
            technique,
            cascade_count,
            shadow_map_size,
            positive_exponent,
            negative_exponent,
        )?;
        apply_if!(let Some(blur_pass) = self.moment_blur_pass.as_mut() =>
            blur_pass.execute(
                &self.device,
                &self.queue,
                encoder,
                moment_texture,
                cascade_count,
                shadow_map_size,
                crate::shadows::DEFAULT_MOMENT_BLUR_RADIUS,
                technique,
                positive_exponent,
            )?);
        log::debug!(
            target: "terrain.shadow",
            "Executed moment generation pass for technique {} with {} cascades",
            technique.as_u32(),
            cascade_count
        );
        Ok(())
    }

    pub(in crate::terrain::renderer) fn ensure_shadow_atlas(
        &mut self,
        settings: &crate::terrain::render_params::ShadowSettingsNative,
    ) -> Result<Option<ShadowTechnique>> {
        // Match the ORBIS flag in the overlay uniform. Flat clipmaps still cast.
        let technique = if settings.enabled && self.orbis_render_frame_latitude().is_none() {
            Some(
                ShadowTechnique::from_name(&settings.technique)
                    .filter(|technique| *technique != ShadowTechnique::CSM)
                    .ok_or_else(|| {
                        anyhow!(
                            "Unsupported terrain shadow technique: {}",
                            settings.technique
                        )
                    })?,
            )
        } else {
            None
        };
        let replacement = if let Some(filter) = technique {
            let requires_moments = filter.requires_moments();
            if self.csm_renderer.as_ref().is_some_and(|csm| {
                csm.allocation_size == settings.resolution
                    && csm.allocation_layers == settings.cascades
                    && csm.evsm_maps.is_some() == requires_moments
            }) {
                return Ok(technique);
            }
            // CsmRenderer::new checks device limits and the complete depth,
            // moment and blur budget before allocating any resources.
            let config = crate::shadows::CsmConfig {
                shadow_map_size: settings.resolution,
                cascade_count: settings.cascades,
                enable_evsm: requires_moments,
                debug_mode: self.shadow_debug_mode,
                cascade_blend_range: 0.1,
                ..Default::default()
            };
            Some(crate::shadows::CsmRenderer::new(&self.device, config)?)
        } else if self.csm_renderer.is_some() {
            None
        } else {
            return Ok(None);
        };

        // Release cached views and bind groups before dropping the tracked
        // atlas, including when a frame disables shadows without drawing media.
        if let Some(media) = self
            .media_resources
            .get_mut()
            .map_err(|_| anyhow!("media_resources mutex poisoned"))?
        {
            media.invalidate_shadow_inputs();
        }
        self.moment_pass = None;
        self.moment_blur_pass = None;
        self.csm_renderer = replacement;
        Ok(technique)
    }

    pub(in crate::terrain::renderer) fn prepare_shadow_setup(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        heightmap_view: &wgpu::TextureView,
        height_curve_view: &wgpu::TextureView,
        heightmap_width: u32,
        heightmap_height: u32,
    ) -> Result<ShadowSetup> {
        self.prepare_shadow_setup_with_mode(
            encoder,
            params,
            decoded,
            heightmap_view,
            height_curve_view,
            heightmap_width,
            heightmap_height,
            false,
        )
    }

    pub(in crate::terrain::renderer) fn prepare_interactive_shadow_setup(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        heightmap_view: &wgpu::TextureView,
        height_curve_view: &wgpu::TextureView,
        heightmap_width: u32,
        heightmap_height: u32,
    ) -> Result<ShadowSetup> {
        self.prepare_shadow_setup_with_mode(
            encoder,
            params,
            decoded,
            heightmap_view,
            height_curve_view,
            heightmap_width,
            heightmap_height,
            true,
        )
    }

    pub(in crate::terrain::renderer) fn prepare_shadow_setup_with_mode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        heightmap_view: &wgpu::TextureView,
        height_curve_view: &wgpu::TextureView,
        heightmap_width: u32,
        heightmap_height: u32,
        shared_frame: bool,
    ) -> Result<ShadowSetup> {
        let phi_rad = params.cam_phi_deg.to_radians();
        let theta_rad = params.cam_theta_deg.to_radians();
        let eye_x = params.cam_target[0] + params.cam_radius * theta_rad.sin() * phi_rad.cos();
        let eye_y = params.cam_target[1] + params.cam_radius * theta_rad.cos();
        let eye_z = params.cam_target[2] + params.cam_radius * theta_rad.sin() * phi_rad.sin();
        let eye = glam::Vec3::new(eye_x, eye_y, eye_z);
        let target = glam::Vec3::from_array(params.cam_target);
        let up = glam::Vec3::Y;
        let aspect = params.size_px.0 as f32 / params.size_px.1 as f32;
        let (view_matrix, proj_matrix) =
            if crate::terrain::renderer::is_north_up_camera_mode(&params.camera_mode) {
                // Fit cascades to the camera that actually renders the frame.
                let (_, view, proj) = super::super::interactive::camera_matrices(params);
                (view, proj)
            } else {
                (
                    glam::Mat4::look_at_rh(eye, target, up),
                    glam::Mat4::perspective_rh(
                        params.fov_y_deg.to_radians(),
                        aspect,
                        params.clip.0,
                        params.clip.1,
                    ),
                )
            };

        let sun_direction =
            -media::terrain_light_direction(&params.camera_mode, decoded.light.direction);
        let terrain_spacing = params.terrain_span.max(1e-3);
        let height_exag = params.z_scale;
        let height_min = decoded.clamp.height_range.0;
        let height_max = decoded.clamp.height_range.1;

        let shadow_settings = &decoded.shadow;
        let mut setup = ShadowSetup {
            eye: if shared_frame {
                super::super::interactive::camera_matrices(params).0
            } else {
                eye
            },
            view_matrix,
            proj_matrix,
            height_exag,
            height_min,
            shadow_bind_group: None,
        };
        // The graph still needs the camera and height state. None selects
        // NoopShadow (zero cascades, debug off) for every consuming pass.
        let Some(technique_enum) = self.ensure_shadow_atlas(shadow_settings)? else {
            if shadow_settings.enabled {
                crate::core::degradation::record_degradation(
                    "rendering_fallback",
                    "orbis_terrain_shadows",
                    "Flat terrain shadow maps are unsupported on the ORBIS globe. Terrain cast shadows are disabled.",
                );
            }
            return Ok(setup);
        };
        self.shadow_pcss_radius = shadow_settings.pcss_light_radius.max(0.0);
        let requires_moments = technique_enum.requires_moments();
        let cascade_count = shadow_settings.cascades;
        let shadow_far = params
            .clip
            .1
            .min(shadow_settings.max_distance)
            .max(params.clip.0);

        let mut cascade_splits: Vec<f32> = Vec::with_capacity(cascade_count as usize + 1);
        cascade_splits.push(params.clip.0);
        for split in TERRAIN_DEFAULT_CASCADE_SPLITS
            .iter()
            .take(cascade_count.saturating_sub(1) as usize)
        {
            let clamped = (*split).min(shadow_far);
            apply_if!(clamped > *cascade_splits.last().unwrap_or(&params.clip.0) =>
                cascade_splits.push(clamped));
        }
        while cascade_splits.len() < cascade_count as usize {
            let last = *cascade_splits.last().unwrap_or(&params.clip.0);
            let remaining = cascade_count as usize + 1 - cascade_splits.len();
            let step = (shadow_far - last) / remaining.max(1) as f32;
            cascade_splits.push((last + step).min(shadow_far));
        }
        apply_if!(cascade_splits.len() == cascade_count as usize =>
            cascade_splits.push(shadow_far);
            otherwise *cascade_splits.last_mut().unwrap() = shadow_far);

        let csm = self
            .csm_renderer
            .as_mut()
            .ok_or_else(|| anyhow!("terrain shadow setup requires an active atlas"))?;
        csm.config.cascade_count = cascade_count;
        csm.config.cascade_splits = cascade_splits.clone();
        csm.config.shadow_map_size = shadow_settings.resolution;
        csm.config.max_shadow_distance = shadow_far;
        csm.config.depth_bias = shadow_settings.depth_bias;
        csm.config.slope_bias = shadow_settings.slope_scale_bias;
        csm.config.peter_panning_offset = shadow_settings.normal_bias;

        csm.uniforms.technique = technique_enum.as_u32();

        let requires_moment_blur = crate::shadows::requires_moment_blur(technique_enum);
        if requires_moments && self.moment_pass.is_none() {
            self.moment_pass = Some(crate::shadows::MomentGenerationPass::new(&self.device)?);
            log::info!(
                target: "terrain.shadow",
                "Created moment generation pass for technique: {:?}",
                technique_enum
            );
        }
        apply_if! {
            requires_moment_blur && self.moment_blur_pass.is_none() =>
                self.moment_blur_pass = Some(crate::shadows::ShadowBlurPass::new(&self.device)?),
            !requires_moment_blur => self.moment_blur_pass = None,
        }
        if !requires_moments && self.moment_pass.is_some() {
            self.moment_pass = None;
            log::info!(target: "terrain.shadow", "Removed moment generation pass");
        }
        csm.config.pcf_kernel_size = match technique_enum {
            ShadowTechnique::Hard => 1,
            ShadowTechnique::PCSS => 5,
            _ => 3,
        };
        let (technique_params, technique_reserved) = terrain_shadow_uniform_params(shadow_settings);
        csm.uniforms.technique_params = technique_params;
        csm.uniforms.technique_reserved = technique_reserved;

        log::info!(
            target: "terrain.shadow",
            "Shadow CLI params: enabled={}, technique={} (id={}), cascades={}, resolution={}, max_dist={:.0}, pcss_radius={:.4}",
            shadow_settings.enabled, shadow_settings.technique, technique_enum.as_u32(), shadow_settings.cascades,
            shadow_settings.resolution, shadow_settings.max_distance, self.shadow_pcss_radius
        );
        log::info!(
            target: "terrain.shadow",
            "Shadow bias: depth={:.6}, slope={:.6}, normal={:.6}, softness={:.4}, splits={:?}",
            shadow_settings.depth_bias, shadow_settings.slope_scale_bias,
            shadow_settings.normal_bias, shadow_settings.softness, cascade_splits
        );

        let height_curve = [
            match params.height_curve_mode.as_str() {
                "linear" => 0.0,
                "pow" => 1.0,
                "smoothstep" => 2.0,
                "lut" => 3.0,
                _ => 0.0,
            },
            params.height_curve_strength.clamp(0.0, 1.0),
            params.height_curve_power.max(0.01),
            0.0,
        ];

        setup.shadow_bind_group = Some(self.render_shadow_depth_passes(
            encoder,
            heightmap_view,
            height_curve_view,
            heightmap_width,
            heightmap_height,
            // Every mesh mode casts from the grid it draws: `:dem` uses
            // the DEM dimensions, plain `mesh:zup`/`mesh` its 512-grid.
            // A 1024 caster over a 512 mesh sampled texels the visible
            // triangles never touch (a ridge in the skipped column cast a
            // shadow from geometry the frame did not draw).
            is_mesh_camera_mode(&params.camera_mode).then(|| {
                terrain_grid_size(&params.camera_mode, (heightmap_width, heightmap_height))
            }),
            terrain_spacing,
            height_exag,
            height_min,
            height_max,
            view_matrix,
            proj_matrix,
            sun_direction,
            params.clip.0,
            shadow_far,
            height_curve,
            params.height_curve_lut.as_deref().map(Vec::as_slice),
            is_yup_camera_mode(&params.camera_mode),
        )?);
        self.generate_shadow_moments(encoder, technique_enum)?;
        Ok(setup)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_terrain_pcss_params_preserve_texel_controls() {
        let settings = crate::terrain::render_params::ShadowSettingsNative {
            pcss_blocker_radius: 7.25,
            pcss_filter_radius: 3.5,
            light_size: 2.75,
            ..Default::default()
        };

        assert_eq!(
            terrain_shadow_uniform_params(&settings).0,
            [7.25, 3.5, 0.0005, 2.75]
        );
    }

    #[test]
    fn legacy_world_radius_is_encoded_for_per_cascade_conversion() {
        let settings = crate::terrain::render_params::ShadowSettingsNative {
            light_size: 2.75,
            pcss_light_radius: 0.75,
            ..Default::default()
        };

        let (params, reserved) = terrain_shadow_uniform_params(&settings);
        assert_eq!(params[3], 2.75);
        assert_eq!(reserved, [0.75, 0.0, 0.0, 0.0]);
    }
}
