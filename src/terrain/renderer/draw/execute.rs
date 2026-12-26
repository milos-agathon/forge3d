use crate::core::{error::OrError as _, capabilities::IndirectDrawMode, gpu_types::draw_fullscreen};
use crate::core::gpu_types::{
    DeviceSetup as _, texture_usage, QueueUpload as _, RenderPassExt as _,
    color_attachment as gpu_color_attachment, depth_attachment as gpu_depth_attachment,
};
use super::setup::RenderTargets;
use crate::terrain::renderer::bind_groups::TerrainDrawBindings;
use super::*;
use crate::core::resource_tracker::TrackedTexture;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MediaTonemapUniforms {
    exposure: f32,
    white_point: f32,
    gamma: f32,
    operator_index: u32,
    lut_enabled: u32,
    lut_strength: f32,
    lut_size: f32,
    white_balance_enabled: u32,
    temperature: f32,
    tint: f32,
    output_gamma_enabled: f32,
    _pad1: f32,
}

impl RenderTargets {
    pub(in crate::terrain::renderer) fn encode_background_blit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        pass_label: &str,
        shader_label: &str,
        color_load: wgpu::LoadOp<wgpu::Color>,
    ) {
        use crate::core::gpu_types::depth_attachment;
        let mut pass = encoder.render_pass(
            pass_label,
            &[Some(self.color_attachment(color_load))],
            Some(depth_attachment(&self.depth_view, wgpu::LoadOp::Clear(1.0))),
        );
        crate::core::shader_registry::record_shader_use(shader_label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn parse_cube_lut(path: &str) -> Result<(String, u32, Vec<u8>)> {
    use std::hash::{Hash, Hasher};
    let source = std::fs::read_to_string(path)
        .map_err(|error| anyhow!("failed to read terrain tonemap LUT {path:?}: {error}"))?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hasher);
    source.hash(&mut hasher);
    let key = format!("{path}:{:016x}", hasher.finish());
    let mut size = None;
    let mut values = Vec::new();
    for (line_number, raw) in source.lines().enumerate() {
        let line = raw.trim();
        continue_if!(line.is_empty() || line.starts_with('#') || line.starts_with("TITLE"));
        if let Some(value) = line.strip_prefix("LUT_3D_SIZE") {
            size = Some(
                value
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| anyhow!("invalid LUT_3D_SIZE at {path}:{}", line_number + 1))?,
            );
            continue;
        }
        continue_if!(line.starts_with("DOMAIN_MIN 0 0 0") || line.starts_with("DOMAIN_MAX 1 1 1"));
        reject_if!(line.starts_with("DOMAIN_") =>
            anyhow!(
                "terrain tonemap LUT requires the canonical [0,1] domain: {path}:{}",
                line_number + 1
            ));
        let components = crate::util::try_map_vec(line.split_whitespace(), str::parse::<f32>)
            .map_err(|_| anyhow!("invalid LUT sample at {path}:{}", line_number + 1))?;
        reject_if! {
            components.len() != 3
                || components
                    .iter()
                    .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value)) => anyhow!(
                "LUT sample must contain three finite [0,1] values at {path}:{}",
                line_number + 1
            ),
        }
        values.extend(
            components
                .into_iter()
                .map(|value| (value * 255.0).round() as u8),
        );
        values.push(255);
    }
    let size = size.ok_or_else(|| anyhow!("terrain tonemap LUT {path:?} has no LUT_3D_SIZE"))?;
    let expected = usize::try_from(u64::from(size).pow(3) * 4)
        .or_failure("terrain tonemap LUT size exceeds usize")?;
    reject_if!(values.len() != expected =>
        anyhow!("terrain tonemap LUT {path:?} has {} bytes; expected {expected}", values.len()));
    Ok((key, size, values))
}

#[derive(Clone, Copy)]
enum TerrainDrawSource<'a> {
    Direct,
    Lod(&'a crate::terrain::clipmap::gpu_lod::GpuLodDrawResources),
    Culled(&'a crate::terrain::culling::two_phase::CullDrawResources),
}

impl TerrainScene {
    pub(in crate::terrain::renderer) fn resolve_realtime_media_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        render_targets: &RenderTargets,
    ) -> Result<(Arc<TrackedTexture>, u32, u32)> {
        reject_if!(!render_targets.linear_hdr =>
            anyhow!("realtime media presentation requires a floating-point linear-HDR target"));
        let composite = self.realtime_media_composite_view()?;
        self.resolve_realtime_media_output_from_view(
            encoder,
            params,
            decoded,
            render_targets,
            &composite,
        )
    }

    pub(in crate::terrain::renderer) fn resolve_realtime_media_output_from_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        render_targets: &RenderTargets,
        composite: &wgpu::TextureView,
    ) -> Result<(Arc<TrackedTexture>, u32, u32)> {
        use crate::core::gpu_types::binding;
        reject_if!(!render_targets.linear_hdr =>
            anyhow!("realtime media presentation requires a floating-point linear-HDR target"));
        let mut lut_guard = self.media_tonemap_lut.lock()
            .or_failure("terrain media tonemap LUT mutex poisoned")?;
        if decoded.tonemap.lut_enabled {
            let path = decoded.tonemap.lut_path.as_deref()
                .or_failure("terrain media tonemap LUT is enabled without a LUT path")?;
            let (key, size, data) = parse_cube_lut(path)?;
            if lut_guard.as_ref().is_none_or(|lut| lut.key != key) {
                let texture = crate::core::resource_tracker::tracked_single_level_texture(
                    self.device.as_ref(), "nephele.media.tonemap.lut",
                    crate::core::texture_layout::extent_3d(size, size, size), wgpu::TextureDimension::D3,
                    wgpu::TextureFormat::Rgba8Unorm, texture_usage::SAMPLED_UPLOAD,
                )?;
                self.queue.write_image(
                    &texture, &data,
                    size * 4, crate::core::texture_layout::extent_3d(size, size, size),
                );
                let view = texture.default_view();
                *lut_guard = Some(super::super::core::MediaTonemapLut {
                    key,
                    _texture: texture,
                    view,
                    size,
                });
            }
        }
        let (lut_view, lut_size) = lut_guard
            .as_ref()
            .map_or((&self.media_tonemap_identity_lut_view, 2), |lut| {
                (&lut.view, lut.size)
            });
        let uniforms = MediaTonemapUniforms {
            exposure: params.exposure,
            white_point: decoded.tonemap.white_point,
            gamma: params.gamma(),
            operator_index: decoded.tonemap.operator_index,
            lut_enabled: u32::from(decoded.tonemap.lut_enabled),
            lut_strength: decoded.tonemap.lut_strength,
            lut_size: lut_size as f32,
            white_balance_enabled: u32::from(decoded.tonemap.white_balance_enabled),
            temperature: decoded.tonemap.temperature,
            tint: decoded.tonemap.tint,
            output_gamma_enabled: 1.0,
            _pad1: 0.0,
        };
        let uniform_buffer =
            self.device.as_ref().tracked_uniform("nephele.media.tonemap.uniforms", &uniforms)?;
        let bind_group = binding::group!(
            self.device, "nephele.media.tonemap.bind_group", &self.media_tonemap_bind_group_layout;
            texture 0 => composite,
            sampler 1 => &self.media_tonemap_sampler,
            buffer 2 => uniform_buffer,
            texture 3 => lut_view,
            sampler 4 => &self.media_tonemap_lut_sampler,
        );
        let mut pass = encoder.single_color_pass(
            "nephele.media.tonemap.pass", &render_targets.resolved_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        );
        crate::core::shader_registry::record_shader_use("nephele.media.tonemap.shader");
        draw_fullscreen(&mut pass, &self.media_tonemap_pipeline, &bind_group);
        drop(pass);
        Ok((
            render_targets.resolved_texture.clone(),
            render_targets.out_width,
            render_targets.out_height,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain::renderer) fn encode_forward_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        height_inputs: &UploadedHeightInputs,
        materials: &PreparedMaterials,
        uniform_buffer: &Arc<crate::core::resource_tracker::TrackedBuffer>,
        ibl_bind_group: &wgpu::BindGroup,
        media_environment_radiance: [f32; 3],
        environment: Option<crate::terrain::renderer::atmosphere::SkyEnvironment>,
        media_environment_intensity: f32,
        height_curve_view: &wgpu::TextureView,
        render_targets: &RenderTargets,
        shadow_setup: &crate::terrain::renderer::shadows::ShadowSetup,
        material_vt_ready: bool,
        height_ao_computed: bool,
        sun_vis_computed: bool,
        time_seconds: f32,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
        staged_lod_selection: &mut Option<super::super::geometry::StagedLodSelection>,
        terrain_visibility: Option<&mut Option<crate::core::resource_tracker::TrackedTexture>>,
    ) -> Result<()> {
        let media_environment = environment.map(|environment| environment.image.as_ref());
        let shadow_bind_group = shadow_setup
            .shadow_bind_group
            .as_ref()
            .unwrap_or(&self.noop_shadow.bind_group);
        // Sky, atmosphere, and water must reconstruct the same rays as the
        // main terrain uniforms. ShadowSetup retains its own legacy camera for
        // cascade work and is not an authoritative view-camera source.
        let (camera_eye, camera_view, camera_proj) =
            if let Some(frame) = render_targets.concordia.as_ref() {
                let view = glam::Mat4::from_cols_array_2d(&frame.current_uniforms.view);
                (
                    view.inverse().w_axis.truncate(),
                    view,
                    glam::Mat4::from_cols_array_2d(&frame.current_uniforms.proj),
                )
            } else {
                Self::build_camera_matrices(params)
            };
        let camera_height = select_value!(is_zup_camera_mode(&params.camera_mode) =>
            camera_eye.z; otherwise camera_eye.y);
        let sky_scope = ts_begin(timing, encoder, "terrain.sky");
        let sky_texture = self.render_sky_texture(
            encoder,
            decoded,
            environment,
            &params.camera_mode,
            camera_view,
            camera_proj,
            camera_eye,
            render_targets.internal_width,
            render_targets.internal_height,
        )?;
        ts_end(timing, encoder, sky_scope, 0);
        apply_if!(!self.realtime_media_directional_enabled()? =>
            self.prepare_realtime_media_radiance_provider(
                encoder,
                sky_texture.as_ref(),
                decoded,
                media_environment,
                media_environment_intensity,
                media_environment_radiance,
            )?);
        let pass_bind_groups = self.create_terrain_pass_bind_groups(
            uniform_buffer,
            height_inputs,
            &params.camera_mode,
            materials,
            height_curve_view,
            sky_texture.as_ref(),
            height_ao_computed,
            sun_vis_computed,
            decoded,
            shadow_setup,
            camera_height,
            material_vt_ready,
        )?;
        let water_reflection_bind_group = self.prepare_water_reflection_bind_group(
            encoder,
            params,
            decoded,
            render_targets,
            camera_eye,
            camera_view,
            camera_proj,
            height_inputs,
            materials,
            height_curve_view,
            height_ao_computed,
            sun_vis_computed,
            ibl_bind_group,
            shadow_bind_group,
            &pass_bind_groups,
        )?;
        if let Some(sky) = sky_texture.as_ref() {
            let scope = ts_begin(timing, encoder, "terrain.background");
            self.blit_background_texture(encoder, render_targets, &sky.view, sky.linear_hdr)?;
            ts_end(timing, encoder, scope, 1);
        }
        let uniform_environment_background = sky_texture.is_none()
            && self.clear_uniform_environment_background(
                encoder,
                render_targets,
                params,
                media_environment,
                media_environment_radiance,
            );
        #[cfg(feature = "enable-globe")]
        let globe_background = self.render_orbis_globe_background(
            encoder,
            params,
            render_targets,
            sky_texture.is_some(),
        )?;
        #[cfg(not(feature = "enable-globe"))]
        let globe_background = false;
        let main_scope = ts_begin(timing, encoder, "terrain.main");
        let terrain_draw_calls = self.run_main_pass(
            encoder,
            params,
            decoded,
            render_targets,
            &pass_bind_groups.draw_bindings(
                ibl_bind_group,
                shadow_bind_group,
                &water_reflection_bind_group,
            ),
            sky_texture.is_some() || globe_background || uniform_environment_background,
            staged_lod_selection,
        )?;
        ts_end(timing, encoder, main_scope, terrain_draw_calls);

        #[cfg(feature = "enable-globe")]
        if let Some(request) = self.orbis_capture_request.take() {
            reject_if!(render_targets.sample_count != 1 =>
                anyhow!("ORBIS physical depth capture requires msaa_samples=1"));
            let pending = self.encode_orbis_capture(
                encoder,
                &render_targets._depth_texture,
                render_targets.orbis_coverage_texture.as_deref()
                    .or_failure("ORBIS coverage texture was not allocated")?,
                render_targets.internal_width,
                render_targets.internal_height,
                params,
                request,
                &pass_bind_groups.main,
                staged_lod_selection.as_ref().copied().or_failure(
                    "ORBIS capture requires an exact submitted indirect LOD selection",
                )?,
            )?;
            self.orbis_pending_capture = Some(pending);
        }

        apply_if!(let Some(terrain_visibility) = terrain_visibility =>
            *terrain_visibility = Some(self.capture_visibility_depth(encoder, render_targets)?));

        #[cfg(feature = "enable-gpu-instancing")]
        {
            let scatter_state = self.build_scatter_render_state(
                params,
                decoded,
                height_inputs.width,
                height_inputs.height,
                select_value!(render_targets.concordia.is_some() =>
                    camera_view; otherwise shadow_setup.view_matrix),
                select_value!(render_targets.concordia.is_some() =>
                    camera_proj; otherwise shadow_setup.proj_matrix),
                select_value!(render_targets.concordia.is_some() =>
                    camera_eye; otherwise shadow_setup.eye),
                time_seconds,
            );
            self.render_scatter_pass(
                encoder,
                render_targets,
                &height_inputs.heightmap_view,
                shadow_setup.shadow_bind_group.as_ref(),
                &scatter_state,
                None,
            )?;
        }
        #[cfg(not(feature = "enable-gpu-instancing"))]
        let _ = time_seconds;
        apply_if!(let Some(frame) = render_targets.concordia.as_ref() =>
            *frame.atmosphere_group.lock().or_failure("CONCORDIA atmosphere mutex poisoned")? =
            Some(pass_bind_groups.fog));
        Ok(())
    }

    pub(in crate::terrain::renderer) fn clear_uniform_environment_background(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_targets: &RenderTargets,
        params: &crate::terrain::render_params::TerrainRenderParams,
        media_environment: Option<&crate::formats::hdr::HdrImage>,
        media_environment_radiance: [f32; 3],
    ) -> bool {
        use crate::core::gpu_types::depth_attachment;
        // A uniform authored HDR environment is also the camera-visible
        // boundary radiance. Keep it linear here; the common presentation
        // resolve applies exposure and the colour pipeline exactly once.
        let uniform_environment_background = render_targets.linear_hdr
            && params.terrain_shading_model == "lambert_physical"
            && media_environment.is_some_and(|image| {
                image.data.len() >= 3
                    && image.data.chunks_exact(3).all(|rgb| rgb == &image.data[..3])
            });
        if uniform_environment_background {
            let _pass = encoder.render_pass(
                "terrain.uniform_environment.background",
                &[Some(render_targets.color_attachment(wgpu::LoadOp::Clear(
                    crate::core::gpu_types::descriptor::rgb(
                        f64::from(media_environment_radiance[0]),
                        f64::from(media_environment_radiance[1]),
                        f64::from(media_environment_radiance[2]),
                    ),
                )))],
                Some(depth_attachment(
                    &render_targets.depth_view,
                    wgpu::LoadOp::Clear(1.0),
                )),
            );
        }
        uniform_environment_background
    }

    pub(in crate::terrain::renderer) fn blit_background_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_targets: &RenderTargets,
        source_view: &wgpu::TextureView,
        linear_hdr: bool,
    ) -> Result<()> {
        let blit_bind_group =
            self.create_background_blit_bind_group(source_view, "terrain.background.blit.bind_group");
        let msaa_pipeline = option_if!(
            render_targets.sample_count > 1 => if linear_hdr {
                Self::create_aether_depth_blit_pipeline(
                    self.device.as_ref(),
                    &self.blit_bind_group_layout,
                    self.color_format,
                    render_targets.sample_count,
                )
            } else {
                Self::create_depth_blit_pipeline(
                    self.device.as_ref(),
                    &self.blit_bind_group_layout,
                    self.color_format,
                    render_targets.sample_count,
                )
            },
        );
        let blit_pipeline = msaa_pipeline.as_ref().unwrap_or(
            if let Some(frame) = render_targets.concordia.as_ref() {
                select_value!(linear_hdr =>
                    &frame.background_hdr_pipeline; otherwise &frame.background_pipeline)
            } else if linear_hdr {
                &self.aether_background_blit_pipeline
            } else {
                &self.background_blit_pipeline
            },
        );

        let shader_label = select_value! {
            linear_hdr => "terrain.aether.blit.shader",
            render_targets.sample_count > 1 => "terrain.blit.depth.shader";
            otherwise "terrain.blit.shader",
        };
        render_targets.encode_background_blit(
            encoder,
            blit_pipeline,
            &blit_bind_group,
            "terrain.background.blit_pass",
            shader_label,
            wgpu::LoadOp::Clear(RenderTargets::BACKGROUND_COLOR),
        );
        Ok(())
    }

    pub(in crate::terrain::renderer) fn create_background_blit_bind_group(
        &self,
        source_view: &wgpu::TextureView,
        label: &str,
    ) -> wgpu::BindGroup {
        use crate::core::gpu_types::binding;
        self.device.bind_group(
            label, &self.blit_bind_group_layout,
            &binding::texture_sampler(source_view, &self.sampler_linear),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_main_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        render_targets: &RenderTargets,
        bindings: &TerrainDrawBindings,
        preserve_background: bool,
        staged_lod_selection: &mut Option<super::super::geometry::StagedLodSelection>,
    ) -> Result<u32> {
        let geometry = self.geometry_provider()?;
        // TESSELLA: the indirect-draw capability decision lives in
        // `core::capabilities` so the fallback it implies is named in one place
        // and recorded from inside the render capture (see below).
        let granted = self.device.features();
        let draw_mode = IndirectDrawMode::negotiate(granted);
        let half_height = (decoded.clamp.height_range.1 - decoded.clamp.height_range.0).abs()
            * params.z_scale.abs()
            * 0.5;
        let skirt = match geometry {
            TerrainGeometryProvider::Clipmap { cpu_mesh, .. } => {
                let legacy_skirt_depth = clipmap_camera_config(&params.camera_mode)
                    .map(|config| config.ring_resolution as f32 * 0.001)
                    .unwrap_or(0.0);
                cpu_mesh
                    .vertices
                    .iter()
                    .map(|vertex| vertex.skirt_depth_or(legacy_skirt_depth))
                    .fold(0.0_f32, f32::max)
                    * params.z_scale.abs()
            }
            TerrainGeometryProvider::Grid { .. } => 0.0,
        };
        // `culling="none"` is the pixel-correctness oracle: submit the exact
        // combined clipmap mesh once. Feeding every off-screen region through
        // the compacted indirect path changes overlap/order at ring corners
        // and previously produced a uniformly magenta baseline on Metal.
        let encoded_lod = if params.culling == "none" {
            None
        } else {
            geometry.encode_indirect(
                self.queue.as_ref(),
                encoder,
                params,
                (-half_height - skirt, half_height),
                draw_mode.first_instance,
            )?
        };
        apply_if!(let Some(encoded) = encoded_lod => *staged_lod_selection = Some(encoded.selection));
        let indirect = encoded_lod.map(|encoded| encoded.resources);
        // Only a frame that actually issues indirect draws may claim the CPU
        // draw-loop fallback: `culling="none"` and non-clipmap Grid geometry both
        // leave `indirect` as None and draw once, directly. Recording here (and
        // not in `TerrainGeometry::draw_indirect_buffers`, which runs up to four
        // times per frame) keeps the claim exactly as strong as the truth.
        if indirect.is_some() {
            draw_mode.record_fallbacks(granted);
        }
        let hzb_requested = params.culling == "hzb_two_phase";
        let hzb_enabled = hzb_requested
            && render_targets.sample_count == 1
            && indirect.is_some()
            && self.two_phase_culler.is_some();
        apply_if!(hzb_requested && !hzb_enabled =>
            crate::core::degradation::record_degradation(
                "rendering_fallback",
                "terrain_hzb_two_phase",
                "requires single-sample clipmap geometry; using frustum-only indirect draws",
            ));
        let visibility_requested = params.shading == "visibility";
        let visibility_enabled =
            visibility_requested && geometry.is_clipmap() && render_targets.sample_count == 1;
        apply_if!(visibility_requested && !visibility_enabled =>
            crate::core::degradation::record_degradation(
                "rendering_fallback",
                "terrain_visibility_buffer",
                "requires single-sample clipmap geometry; using forward material shading",
            ));
        if visibility_enabled {
            self.ensure_visibility_buffer(
                render_targets.internal_width,
                render_targets.internal_height,
            )?;
        } else if geometry.is_clipmap() && render_targets.sample_count == 1 {
            // Reuse the counters readback to capture the actual forward
            // material/feedback invocation baseline.
            self.ensure_visibility_buffer(
                render_targets.internal_width,
                render_targets.internal_height,
            )?;
        }
        encoder.clear_buffer(&self.vt_frame_counters_buffer, 0, None);
        if hzb_enabled {
            let lod = indirect.expect("HZB requires clipmap LOD resources");
            let (_, view, proj) = Self::build_camera_matrices(params);
            let view_proj = proj * view;
            let culler = self
                .two_phase_culler
                .as_ref()
                .expect("HZB culler prepared with clipmap geometry");
            culler.phase1(
                self.queue.as_ref(),
                encoder,
                view_proj,
                (-half_height - skirt, half_height),
                draw_mode.first_instance,
            );
            let phase1_source = TerrainDrawSource::Culled(culler.phase1_resources());
            let phase1_calls = self.encode_terrain_draw_pass(
                encoder,
                render_targets,
                bindings,
                preserve_background,
                false,
                visibility_enabled,
                phase1_source,
                draw_mode,
            )?;
            culler.build_phase2_hzb(self.device.as_ref(), encoder, &render_targets.depth_view)?;
            culler.phase2(
                self.queue.as_ref(),
                encoder,
                view_proj,
                (-half_height - skirt, half_height),
                draw_mode.first_instance,
            );
            let phase2_source = TerrainDrawSource::Culled(culler.phase2_resources());
            let phase2_calls = self.encode_terrain_draw_pass(
                encoder,
                render_targets,
                bindings,
                true,
                true,
                visibility_enabled,
                phase2_source,
                draw_mode,
            )?;
            if visibility_enabled {
                repeat_calls! {
                    run [method self => encode_visibility_resolve_pass;
                        before (encoder, render_targets, bindings)
                        after (draw_mode)
                        then (?)
                    ];
                    (preserve_background, phase1_source),
                    (true, phase2_source),
                };
            }
            apply_if!(self.runtime_visibility_stats_enabled() =>
                self.stage_visibility_stats(encoder)?);
            // No second pyramid build here: `build_phase2_hzb` above already
            // produced the max-reduced pyramid, and `finish_frame`'s index flip
            // hands that same pyramid to the next frame's phase 1. See
            // `TwoPhaseCuller::build_phase2_hzb`.
            culler.stage_stats(encoder, lod);
            return Ok(phase1_calls + phase2_calls);
        }
        let draw_source = indirect
            .map(TerrainDrawSource::Lod)
            .unwrap_or(TerrainDrawSource::Direct);
        let draw_calls = self.encode_terrain_draw_pass(
            encoder,
            render_targets,
            bindings,
            preserve_background,
            false,
            visibility_enabled,
            draw_source,
            draw_mode,
        )?;
        if visibility_enabled {
            self.encode_visibility_resolve_pass(
                encoder,
                render_targets,
                bindings,
                preserve_background,
                draw_source,
                draw_mode,
            )?;
            apply_if!(self.runtime_visibility_stats_enabled() =>
                self.stage_visibility_stats(encoder)?);
        } else if geometry.is_clipmap()
            && render_targets.sample_count == 1
            && self.runtime_visibility_stats_enabled()
        {
            self.stage_visibility_stats(encoder)?;
        }
        Ok(draw_calls)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_visibility_draw_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_targets: &RenderTargets,
        bind_group: &wgpu::BindGroup,
        load_depth: bool,
        load_visibility: bool,
        draw_source: TerrainDrawSource<'_>,
        draw_mode: IndirectDrawMode,
    ) -> Result<u32> {
        let geometry = self.geometry_provider()?;
        let pipeline_cache = lock_scene_resource!(self, pipeline)?;
        let pipeline = pipeline_cache.visibility_write_pipeline.as_ref()
            .or_failure("visibility write pipeline not initialized")?;
        let visibility = self.lock_visibility_buffer()?;
        let visibility = visibility.as_ref()
            .or_failure("terrain visibility buffer not initialized")?;
        let mut pass = encoder.render_pass(
            "terrain.visibility.write_pass",
            &[Some(gpu_color_attachment(
                visibility.view(),
                select_value!(load_visibility =>
                    wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
            ))],
            Some(gpu_depth_attachment(
                &render_targets.depth_view,
                select_value!(load_depth => wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(1.0)),
            )),
        );
        Self::record_terrain_pipeline_use(self.device.features(), "terrain_visbuffer_write.shader");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        let draw_calls = draw_source.draw(geometry, &mut pass, draw_mode);
        Ok(draw_calls)
    }

    fn encode_visibility_resolve_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_targets: &RenderTargets,
        bindings: &TerrainDrawBindings,
        preserve_color: bool,
        draw_source: TerrainDrawSource<'_>,
        draw_mode: IndirectDrawMode,
    ) -> Result<()> {
        use crate::core::gpu_types::depth_attachment;
        let resolve_bind_group = self.visibility_resolve_bind_group()?;
        let pipeline_cache = lock_scene_resource!(self, pipeline)?;
        let pipeline = pipeline_cache.visibility_resolve_pipeline.as_ref()
            .or_failure("visibility resolve pipeline not initialized")?;
        let light_buffer_guard = self.lock_light_buffer()?;
        let light_bind_group = light_buffer_guard
            .bind_group()
            .expect("LightBuffer should always provide a bind group");
        let mut pass = encoder.render_pass(
            "terrain.visibility.geometry_resolve",
            &[Some(render_targets.terrain_color_attachment(preserve_color))],
            Some(depth_attachment(
                &render_targets.depth_view,
                wgpu::LoadOp::Load,
            )),
        );
        Self::record_terrain_pipeline_use(self.device.features(), "terrain_visbuffer_resolve.shader");
        pass.set_pipeline(pipeline);
        bindings.bind(&mut pass, light_bind_group);
        pass.set_bind_group(7, &resolve_bind_group, &[]);
        let geometry = self.geometry_provider()?;
        draw_source.draw(geometry, &mut pass, draw_mode);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_terrain_draw_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_targets: &RenderTargets,
        bindings: &TerrainDrawBindings,
        preserve_color: bool,
        load_depth: bool,
        visibility_enabled: bool,
        draw_source: TerrainDrawSource<'_>,
        draw_mode: IndirectDrawMode,
    ) -> Result<u32> {
        if visibility_enabled {
            // The first visibility draw may load background depth, but its IDs
            // are only loaded when continuing the second HZB draw.
            return self.encode_visibility_draw_pass(
                encoder,
                render_targets,
                bindings.main,
                preserve_color,
                load_depth,
                draw_source,
                draw_mode,
            );
        }
        let geometry = self.geometry_provider()?;
        let pipeline_cache = lock_scene_resource!(self, pipeline)?;


        let light_buffer_guard = self.lock_light_buffer()?;
        let light_bind_group = light_buffer_guard
            .bind_group()
            .expect("LightBuffer should always provide a bind group");

        #[cfg(feature = "enable-globe")]
        let orbis_pipeline_guard = lock_scene_resource!(self, orbis_coverage_pipeline)?;
        #[cfg(feature = "enable-globe")]
        let orbis_capture = geometry.is_clipmap()
            && render_targets.orbis_coverage_view.is_some()
            && self.orbis_capture_request.is_some();

        let terrain_color = render_targets.terrain_color_attachment(preserve_color);
        let color_attachments = if let Some(frame) = render_targets.concordia.as_ref() {
            frame
                .gbuffer()
                .geometry_attachments(
                    terrain_color.view,
                    terrain_color.ops.load,
                    true,
                    &frame.surface_kind_view,
                )
                .to_vec()
        } else {
            vec![Some(terrain_color)]
        };
        #[cfg(feature = "enable-globe")]
        let mut color_attachments = color_attachments;
        #[cfg(feature = "enable-globe")]
        if orbis_capture {
            color_attachments.extend([None, None, None, None]);
            color_attachments.push(Some(gpu_color_attachment(
                render_targets.orbis_coverage_view.as_ref()
                    .or_failure("ORBIS capture requires a coverage render target")?,
                select_value!(load_depth =>
                    wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
            )));
        }

        {
            let mut pass = encoder.render_pass(
                "terrain.render_pass",
                &color_attachments,
                Some(gpu_depth_attachment(
                    &render_targets.depth_view,
                    select_value!(load_depth =>
                        wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(1.0)),
                )),
            );

            if render_targets.concordia.is_some() {
                crate::core::shader_registry::record_shader_use("concordia.geometry.shader");
            } else {
                let shader_label = if geometry.is_clipmap() {
                    "terrain_pbr_pom.clipmap.shader"
                } else {
                    pipeline_cache.forward_shader.label()
                };
                Self::record_terrain_pipeline_use(self.device.features(), shader_label);
            }
            pass.set_pipeline(if let Some(frame) = render_targets.concordia.as_ref() {
                &frame.geometry_pipeline
            } else if geometry.is_clipmap() {
                let clipmap_pipeline = || {
                    pipeline_cache.clipmap_pipeline.as_ref()
                        .or_failure("clipmap pipeline not initialized for clipmap geometry")
                };
                #[cfg(feature = "enable-globe")]
                {
                    if orbis_capture {
                        orbis_pipeline_guard.as_ref()
                            .or_failure("ORBIS coverage pipeline not initialized")?
                    } else {
                        clipmap_pipeline()?
                    }
                }
                #[cfg(not(feature = "enable-globe"))]
                clipmap_pipeline()?
            } else {
                pipeline_cache.pipeline.as_ref().or_failure("terrain forward pipeline is missing")?
            });
            bindings.bind(&mut pass, light_bind_group);
            apply_if!(let Some(frame) = render_targets.concordia.as_ref() =>
                pass.set_bind_group(7, &frame.frame_bind_group, &[]));
            let draw_calls = draw_source.draw(geometry, &mut pass, draw_mode);
            return Ok(draw_calls);
        }
    }

    pub(in crate::terrain::renderer) fn resolve_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        render_targets: &RenderTargets,
    ) -> Result<(Arc<TrackedTexture>, u32, u32)> {
        use crate::core::gpu_types::binding;
        return_if!(!render_targets.needs_scaling =>
            Ok((
                render_targets.resolved_texture.clone(),
                render_targets.out_width,
                render_targets.out_height,
            )));
        let sampling = &decoded.sampling;
        let blit_sampler = self.blit_sampler(sampling, "terrain.blit.sampler");
        let blit_bind_group = self.device.bind_group(
            "terrain.blit.bind_group", &self.blit_bind_group_layout,
            &binding::texture_sampler(&render_targets.internal_view, &blit_sampler),
        );

        {
            let mut blit_pass = encoder.single_color_pass(
                "terrain.blit_pass", &render_targets.resolved_view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            );

            crate::core::shader_registry::record_shader_use("terrain.blit.shader");
            draw_fullscreen(&mut blit_pass, &self.blit_pipeline, &blit_bind_group);
        }

        let _ = params;
        Ok((
            render_targets.resolved_texture.clone(),
            render_targets.out_width,
            render_targets.out_height,
        ))
    }
}

impl TerrainDrawSource<'_> {
    fn draw<'pass>(
        &'pass self,
        geometry: &'pass TerrainGeometryProvider,
        pass: &mut wgpu::RenderPass<'pass>,
        mode: IndirectDrawMode,
    ) -> u32 {
        match self {
            Self::Direct => {
                geometry.draw(pass);
                1
            }
            Self::Lod(resources) => {
                geometry.draw_indirect(pass, resources, mode.multi_draw_count, mode.first_instance)
            }
            Self::Culled(resources) => {
                geometry.draw_culled(pass, resources, mode.multi_draw_count, mode.first_instance)
            }
        }
    }
}

#[cfg(test)]
mod media_tonemap_tests {
    #[test]
    fn realtime_media_honors_configured_aces_instead_of_legacy_filmic() {
        let source = include_str!("execute.rs")
            .split_once("#[cfg(test)]")
            .map_or("", |(production, _)| production);
        assert!(source.contains("operator_index: decoded.tonemap.operator_index"));
        assert!(!source.contains("operator_index: 5,"));
    }

    #[test]
    fn realtime_media_uses_authoritative_tonemap_contract() {
        let shader = include_str!("../../../shaders/postprocess_tonemap.wgsl");
        let common = include_str!("../../../shaders/includes/tonemap_common.wgsl");
        assert!(shader.contains("apply_white_balance"));
        assert!(shader.contains("sample_lut"));
        assert!(shader.contains("linear_to_srgb(tonemapped_color)"));
        assert!(!shader.contains("pow(tonemapped_color"));
        assert!(common.contains("0.0031308"));
        assert!(common.contains("12.92"));
        assert!(common.contains("let a = vec3<f32>(0.055)"));
        assert!(common.contains("(vec3<f32>(1.0) + a) * powed"));
        let constructor = include_str!("../pipeline_cache.rs");
        assert!(constructor.contains("postprocess_tonemap.wgsl"));
        assert!(constructor.contains("tonemap_common.wgsl"));
        assert!(!constructor.contains("struct MediaTonemapUniforms"));
    }

    #[test]
    fn enabled_and_acceptance_no_medium_share_one_presentation_resolver() {
        let aov = include_str!("../aov.rs");
        let py_api = include_str!("../py_api.rs");
        assert!(aov.contains("render_nephele_acceptance_no_medium"));
        assert!(aov.contains("if presentation_enabled"));
        assert!(aov.contains("resolve_realtime_media_output_from_view"));
        assert!(py_api.contains("include_no_medium=false"));
        assert!(py_api.contains("no_medium_beauty"));
        assert!(py_api.contains("camera_contract"));
        let acceptance = py_api
            .split("fn _capture_nephele_acceptance")
            .nth(1)
            .expect("private acceptance capture must exist");
        assert!(
            acceptance
                .find("read_realtime_media_termination_slice")
                .unwrap()
                < acceptance.find("clear_realtime_media").unwrap(),
            "enabled termination evidence must be read before the no-medium baseline detaches media"
        );
    }
}
