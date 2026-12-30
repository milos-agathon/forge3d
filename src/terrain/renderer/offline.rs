use super::aov::{AovPass, AovPipelineKey, AOV_ALL_BITS};
use super::core::{OfflineComputePass, OfflineComputeResources};
use super::draw::RenderTargets;
use super::*;
use crate::core::error::{detailed_context, runtime_context, OrError as _};
use crate::core::gpu_types::{
    dispatch_single_group, labeled_encoder, DeviceSetup as _, QueueUpload as _,
};
use crate::core::resource_tracker::{tracked_texture_2d, tracked_uniform_buffer, TrackedTexture};
use crate::terrain::accumulation::apply_jitter_to_projection;
use crate::PyValueError;
use half::f16;
use numpy::{PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use std::time::Instant;

const OFFLINE_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OFFLINE_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const OFFLINE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const OFFLINE_LUMINANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const OFFLINE_LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEFAULT_METRIC_TILE_SIZE: u32 = 16;
const DEFAULT_METRIC_HISTORY_WINDOW: usize = 3;
const OFFLINE_LUMINANCE_EPSILON: f32 = 1e-4;
const OFFLINE_TERRAIN_FILMIC_OPERATOR: u32 = 5;

macro_rules! offline_pass_labels {
    ($prefix:literal) => {
        (
            concat!($prefix, ".bind_group_layout"),
            [
                concat!($prefix, ".uniforms"),
                concat!($prefix, ".bind_group"),
                concat!($prefix, ".pass"),
                concat!($prefix, ".pipeline"),
            ],
        )
    };
}

fn resolve_offline_jitter_sequence_samples(
    aa_samples: u32,
    jitter_sequence_samples: Option<u32>,
) -> Result<u32, &'static str> {
    let sample_count = jitter_sequence_samples.unwrap_or(aa_samples);
    reject_if!(sample_count == 0 => "jitter_sequence_samples must be >= 1");
    Ok(sample_count)
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OfflineAccumulateUniforms {
    sample_index: u32,
    width: u32,
    height: u32,
    _pad: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OfflineResolveUniforms {
    width: u32,
    height: u32,
    sample_count: u32,
    renormalize_normals: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OfflineLuminanceUniforms {
    width: u32,
    height: u32,
    sample_count: u32,
    _pad: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OfflineTonemapUniforms {
    width: u32,
    height: u32,
    operator_index: u32,
    _pad0: u32,
    white_point: f32,
    gamma: f32,
    _pad1: [f32; 2],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OfflineDepthCopyUniforms {
    width: u32,
    height: u32,
    _pad: [u32; 2],
}

impl TerrainScene {
    pub(super) fn create_offline_compute_resources(
        device: &wgpu::Device,
    ) -> OfflineComputeResources {
        use crate::core::gpu_types::{descriptor, layout};
        let create_pass = |(layout_label, labels): (&str, [&'static str; 4]),
                           entries: &[wgpu::BindGroupLayoutEntry],
                           shader_source: &str| {
            let layout = device.bind_group_layout(layout_label, entries);
            let label = labels[3];
            let shader = crate::core::shader_registry::create_labeled_shader_module(
                device,
                label,
                shader_source,
            );
            let pipeline_layout = device.pipeline_layout(&format!("{label}.layout"), &[&layout]);
            let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
                device,
                &descriptor::compute_main(label, Some(&pipeline_layout), &shader),
            );
            OfflineComputePass {
                layout,
                pipeline,
                labels,
            }
        };
        let image_pass = |labels, output_format, shader_source| {
            create_pass(
                labels,
                &[
                    layout::compute::unfilterable_texture_2d(0),
                    layout::compute::write_only_texture_2d(1, output_format),
                    layout::compute::uniform(2),
                ],
                shader_source,
            )
        };

        OfflineComputeResources {
            accumulate: create_pass(
                offline_pass_labels!("terrain.offline.accumulate"),
                &[
                    layout::compute::unfilterable_texture_2d(0),
                    layout::compute::unfilterable_texture_2d(1),
                    layout::compute::write_only_texture_2d(2, OFFLINE_ACCUM_FORMAT),
                    layout::compute::uniform(3),
                ],
                include_str!("../../shaders/offline_accumulate.wgsl"),
            ),
            resolve: image_pass(
                offline_pass_labels!("terrain.offline.resolve"),
                OFFLINE_HDR_FORMAT,
                include_str!("../../shaders/offline_resolve.wgsl"),
            ),
            depth_extract: image_pass(
                offline_pass_labels!("terrain.offline.depth_extract"),
                OFFLINE_DEPTH_FORMAT,
                include_str!("../../shaders/offline_depth_extract.wgsl"),
            ),
            depth_expand: image_pass(
                offline_pass_labels!("terrain.offline.depth_expand"),
                OFFLINE_HDR_FORMAT,
                include_str!("../../shaders/offline_depth_expand.wgsl"),
            ),
            luminance: image_pass(
                offline_pass_labels!("terrain.offline.luminance"),
                OFFLINE_LUMINANCE_FORMAT,
                include_str!("../../shaders/offline_luminance.wgsl"),
            ),
            tonemap: image_pass(
                offline_pass_labels!("terrain.offline.tonemap"),
                OFFLINE_LDR_FORMAT,
                &crate::shader_sources::offline_tonemap(),
            ),
        }
    }

    pub(super) fn offline_session_active(&self) -> Result<bool> {
        Ok(lock_resource(&self.offline_state, "offline_state mutex poisoned")?.is_some())
    }

    fn create_offline_output_texture(
        &self,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Result<(TrackedTexture, wgpu::TextureView)> {
        let texture =
            tracked_texture_2d(self.device.as_ref(), label, width, height, format, usage)?;
        let view = texture.default_view();
        Ok((texture, view))
    }

    fn build_offline_state(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &crate::terrain::render_params::TerrainRenderParams,
        heightmap: PyReadonlyArray2<'_, f32>,
        water_mask: Option<PyReadonlyArray2<'_, f32>>,
        jitter_sequence_samples: u32,
    ) -> Result<super::core::OfflineAccumulationState> {
        let decoded = params.decoded().clone();
        self.prepare_frame_lighting(&decoded)?;

        let mut offline_params = params.clone();
        offline_params.msaa_samples = 1;

        let height_inputs = self.prepare_height_inputs(heightmap, water_mask, &offline_params)?;
        let probe_world_span = select_value!(is_mesh_camera_mode(&offline_params.camera_mode) =>
            offline_params.terrain_span.max(1e-3); otherwise 1.0);
        let materials = self.prepare_frame_materials(
            material_set,
            env_maps,
            &offline_params,
            &decoded,
            &height_inputs,
            probe_world_span,
            true,
            None,
        )?;
        let ibl_bind_group = self.prepare_ibl_bind_group(env_maps)?;
        let height_curve_lut_uploaded = self.prepare_height_curve(&offline_params)?;
        let render_targets =
            self.create_render_targets_for_format(&offline_params, 1, 1, OFFLINE_HDR_FORMAT)?;
        let aov_targets = self.create_aov_render_targets(
            render_targets.internal_width,
            render_targets.internal_height,
            1,
            super::aov::AOV_ALL_BITS,
            None,
            false,
        )?;
        let new_accumulation = || {
            crate::terrain::AccumulationBuffer::new(
                self.device.as_ref(),
                render_targets.internal_width,
                render_targets.internal_height,
            )
        };
        let beauty_accumulation = new_accumulation()?;
        let albedo_accumulation = new_accumulation()?;
        let normal_accumulation = new_accumulation()?;
        let (depth_reference_texture, depth_reference_view) = self.create_offline_output_texture(
            "terrain.offline.depth_reference",
            render_targets.internal_width,
            render_targets.internal_height,
            OFFLINE_DEPTH_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        )?;
        let luminance_width = (render_targets.internal_width + 3) / 4;
        let luminance_height = (render_targets.internal_height + 3) / 4;
        let (luminance_texture, luminance_view) = self.create_offline_output_texture(
            "terrain.offline.luminance",
            luminance_width,
            luminance_height,
            OFFLINE_LUMINANCE_FORMAT,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        )?;
        bind_fields!(render_targets;
            out_width, out_height, internal_width, internal_height, needs_scaling,
        );
        let light_buffer = self.lock_light_buffer()?;
        let hdr_aov_pipeline = Self::create_aov_render_pipeline(
            self.device.as_ref(),
            self.terrain_layouts(light_buffer.bind_group_layout()),
            AovPipelineKey {
                shader: self.forward_shader_for_draw(
                    &offline_params,
                    self.shadow_technique_for_frame(&decoded.shadow)?,
                    &height_inputs.heightmap_texture,
                    &materials.overlay_binding.uniform,
                ),
                sample_count: 1,
                color_format: OFFLINE_HDR_FORMAT,
                output_mask: AOV_ALL_BITS,
                // Source IDs are capture-only because accumulation averages samples.
                include_source_id: false,
                clipmap_geometry: is_clipmap_camera_mode(&offline_params.camera_mode),
                categorical_history: false,
            },
        )?;
        let hdr_background_blit_pipeline = Self::create_depth_blit_pipeline(
            self.device.as_ref(),
            &self.blit_bind_group_layout,
            OFFLINE_HDR_FORMAT,
            1,
        );
        drop(light_buffer);

        Ok(super::core::OfflineAccumulationState {
            params: offline_params.clone(),
            decoded,
            height_inputs,
            materials,
            ibl_bind_group,
            media_environment_radiance: media::ibl_mean_radiance(env_maps),
            sky_environment_image: env_maps.hdr_image().cloned(),
            sky_environment_rotation_rad: env_maps.rotation_rad(),
            height_curve_lut_uploaded,
            hdr_aov_pipeline,
            hdr_background_blit_pipeline,
            render_targets,
            aov_targets,
            beauty_accumulation,
            albedo_accumulation,
            normal_accumulation,
            _depth_reference_texture: depth_reference_texture,
            depth_reference_view,
            luminance_texture,
            luminance_view,
            luminance_width,
            luminance_height,
            jitter_sequence: crate::terrain::JitterSequence::new(
                jitter_sequence_samples,
                offline_params.aa_seed,
            ),
            total_samples: 0,
            out_width,
            out_height,
            internal_width,
            internal_height,
            needs_scaling,
            prev_tile_mean_history: Vec::new(),
            prev_tile_size: 0,
        })
    }

    /// Render one offline accumulation sample.
    ///
    /// `batch_scope_draws` (CENSOR F-04): when `Some(draws)`, this sample's
    /// encoder is bracketed in a "terrain.offline.accumulate_batch" timing
    /// scope (recorded with `draws` = the batch's sample count) and the
    /// queries are resolved before this sample's submit. `accumulate_batch`
    /// passes it for the FIRST sample of a batch only, so the certificate
    /// keeps exactly one pass per batch; the timed region is that one
    /// representative sample.
    fn render_offline_sample(
        &mut self,
        state: &mut super::core::OfflineAccumulationState,
        jitter: (f32, f32),
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
        batch_scope_draws: Option<u32>,
    ) -> Result<()> {
        use crate::core::gpu_types::extent_2d;
        // Re-prepare per sample: interleaved non-offline renders may have
        // switched the geometry provider; the clipmap mesh cache makes this
        // free when nothing changed.
        self.prepare_geometry(&state.params, &state.height_inputs)?;
        let (eye, view, proj) = Self::build_camera_matrices(&state.params);
        let jittered_proj = apply_jitter_to_projection(
            proj,
            jitter.0,
            jitter.1,
            state.internal_width,
            state.internal_height,
        );
        let uniforms =
            Self::build_uniforms_with_matrices(&state.params, &state.decoded, view, jittered_proj);
        super::runtime_contract::record_observation(
            "terrain.accumulate_batch",
            &uniforms,
            &state.materials,
            &state.height_inputs,
            &state.params,
        )
        .map_err(anyhow::Error::msg)?;
        let uniform_buffer = tracked_uniform_buffer(
            self.device.as_ref(),
            "terrain.offline.uniform_buffer",
            bytemuck::cast_slice(&uniforms),
        )?;

        let mut encoder = labeled_encoder(&self.device, "terrain.offline.encoder");

        let batch_scope = select_value!(batch_scope_draws.is_some() =>
            ts_begin(timing, &mut encoder, "terrain.offline.accumulate_batch"); otherwise None);

        let material_vt_ready = self.prepare_material_vt_frame(
            &mut encoder,
            &state.params,
            &state.decoded,
            state.materials.gpu_materials.layer_count,
            state.internal_width,
            state.internal_height,
        )?;
        let media_sample_view;
        {
            let render_targets = &state.render_targets;
            let aov_targets = &state.aov_targets;

            let (height_ao_computed, sun_vis_computed) = self.encode_heightfield_lighting(
                &mut encoder,
                &mut None,
                &state.height_inputs,
                render_targets,
                &state.params,
                &state.decoded,
            )?;
            let height_curve_view =
                self.height_curve_view(state.height_curve_lut_uploaded.as_ref());

            let shadow_setup = self.prepare_shadow_setup_with_mode(
                &mut encoder,
                &state.params,
                &state.decoded,
                &state.height_inputs.heightmap_view,
                &height_curve_view,
                state.height_inputs.width,
                state.height_inputs.height,
                crate::terrain::renderer::shadows::ShadowFrame::Independent,
            )?;
            let shadow_bind_group = shadow_setup
                .shadow_bind_group
                .as_ref()
                .unwrap_or(&self.noop_shadow.bind_group);
            let sky_environment = state.sky_environment_image.as_ref().map(|image| {
                crate::terrain::renderer::atmosphere::SkyEnvironment {
                    image,
                    rotation_rad: state.sky_environment_rotation_rad,
                }
            });
            let sky_texture = self.render_sky_texture(
                &mut encoder,
                &state.decoded,
                sky_environment,
                &state.params.camera_mode,
                view,
                jittered_proj,
                eye,
                render_targets.internal_width,
                render_targets.internal_height,
            )?;
            self.prepare_realtime_media_radiance_provider(
                &mut encoder,
                sky_texture.as_ref(),
                &state.decoded,
                None,
                1.0,
                state.media_environment_radiance,
            )?;
            self.encode_attached_surface_cloudlight_with_matrices(
                &mut encoder,
                &state.params,
                &state.decoded,
                eye,
                view,
                jittered_proj,
            )?;

            let pass_bind_groups = self.create_terrain_pass_bind_groups(
                &uniform_buffer,
                &state.height_inputs,
                &state.params.camera_mode,
                &state.materials,
                &height_curve_view,
                sky_texture.as_ref(),
                height_ao_computed,
                sun_vis_computed,
                &state.decoded,
                &shadow_setup,
                if is_zup_camera_mode(&state.params.camera_mode) {
                    eye.z
                } else {
                    eye.y
                },
                material_vt_ready,
            )?;

            let water_reflection_bind_group = self.prepare_water_reflection_bind_group(
                &mut encoder,
                &state.params,
                &state.decoded,
                render_targets,
                eye,
                view,
                jittered_proj,
                &state.height_inputs,
                &state.materials,
                &height_curve_view,
                height_ao_computed,
                sun_vis_computed,
                &state.ibl_bind_group,
                shadow_bind_group,
                &pass_bind_groups,
            )?;

            if let Some(sky) = sky_texture.as_ref() {
                if sky.linear_hdr {
                    // Both textures are exact-resolution RGBA16F. A direct
                    // copy preserves linear HDR radiance and avoids a filtered
                    // fullscreen presentation pass before accumulation.
                    encoder.copy_texture_to_texture(
                        sky.texture.as_image_copy(),
                        render_targets.internal_texture.as_image_copy(),
                        extent_2d(
                            render_targets.internal_width,
                            render_targets.internal_height,
                        ),
                    );
                } else {
                    let bind_group = self.create_background_blit_bind_group(
                        &sky.view,
                        "terrain.offline.background.blit.bind_group",
                    );
                    render_targets.encode_background_blit(
                        &mut encoder,
                        &state.hdr_background_blit_pipeline,
                        &bind_group,
                        "terrain.offline.background.blit_pass",
                        "terrain.blit.depth.shader",
                        wgpu::LoadOp::Clear(RenderTargets::BACKGROUND_COLOR),
                    );
                }
            }

            self.run_main_pass_with_aov(
                &mut encoder,
                &state.params,
                render_targets,
                aov_targets,
                &pass_bind_groups.draw_bindings(
                    &state.ibl_bind_group,
                    shadow_bind_group,
                    &water_reflection_bind_group,
                ),
                sky_texture.is_some(),
                AovPass::Offline(&state.hdr_aov_pipeline),
            )?;

            #[cfg(feature = "enable-gpu-instancing")]
            {
                let mut scatter_state = self.build_scatter_render_state(
                    &state.params,
                    &state.decoded,
                    state.height_inputs.width,
                    state.height_inputs.height,
                    view,
                    jittered_proj,
                    eye,
                    // Offline's public API has no animation-time parameter;
                    // freeze the scene at the same default time as reference.
                    0.0,
                );
                scatter_state.offline = true;
                self.render_scatter_pass(
                    &mut encoder,
                    render_targets,
                    &state.height_inputs.heightmap_view,
                    shadow_setup.shadow_bind_group.as_ref(),
                    &scatter_state,
                    None,
                )?;
            }
            media_sample_view = if self
                .encode_attached_realtime_media_inject_with_matrices(
                    &mut encoder,
                    &state.params,
                    &state.decoded,
                    eye,
                    view,
                    jittered_proj,
                )?
                .is_some()
            {
                try_each!(stage in [
                    "nephele.media.integrate",
                    "nephele.media.composite",
                    "nephele.media.history.commit",
                ] => self.encode_terrain_media_post_pass(stage, &mut encoder, render_targets));
                Some(self.realtime_media_composite_view()?)
            } else {
                None
            };

            apply_if!(state.total_samples == 0 =>
                self.dispatch_offline_depth_copy_pass(
                    &mut encoder,
                    &aov_targets.required_depth()?.internal_view,
                    &state.depth_reference_view,
                    state.internal_width,
                    state.internal_height,
                    &self.offline_compute.depth_extract,
                )?);
        }

        repeat_calls! {
            run [method self => dispatch_offline_accumulation_pass;
                before (&mut encoder)
                after (state.total_samples)
                then (?)
            ];
            (
                media_sample_view
                .as_ref()
                .unwrap_or(&state.render_targets.internal_view),
                &mut state.beauty_accumulation,
            ),
            (&state.aov_targets.required_albedo()?.internal_view, &mut state.albedo_accumulation),
            (&state.aov_targets.required_normal()?.internal_view, &mut state.normal_accumulation),
        };

        self.stage_material_vt_feedback_readback(&mut encoder)?;
        apply_if!(let Some(draws) = batch_scope_draws =>
            ts_end(timing, &mut encoder, batch_scope, draws));
        if batch_scope_draws.is_some() {
            apply_if!(let Some(manager) = timing.as_mut() =>
                manager.submit(encoder); otherwise self.queue.submit(Some(encoder.finish())));
        } else {
            self.queue.submit(Some(encoder.finish()));
        }
        self.finish_material_vt_frame()?;
        state.total_samples += 1;
        Ok(())
    }
    fn dispatch_offline_accumulation_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sample_view: &wgpu::TextureView,
        accumulation: &mut crate::terrain::AccumulationBuffer,
        sample_index: u32,
    ) -> Result<()> {
        use crate::core::gpu_types::{binding, descriptor};
        let resources = &self.offline_compute.accumulate;
        let [uniform_label, group_label, pass_label, pipeline_label] = resources.labels;
        let uniforms = OfflineAccumulateUniforms {
            sample_index,
            width: accumulation.width,
            height: accumulation.height,
            _pad: 0,
        };
        let uniform_buffer = self
            .device
            .as_ref()
            .tracked_uniform(uniform_label, &uniforms)?;
        let bind_group = binding::group!(self.device, group_label, &resources.layout;
            texture 0 => sample_view,
            texture 1 => accumulation.current_view(),
            texture 2 => accumulation.write_view(),
            buffer 3 => uniform_buffer,
        );

        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(pass_label));
        crate::core::shader_registry::record_shader_use(pipeline_label);
        dispatch_single_group(
            &mut pass,
            &resources.pipeline,
            &bind_group,
            [
                (accumulation.width + 7) / 8,
                (accumulation.height + 7) / 8,
                1,
            ],
        );
        drop(pass);

        accumulation.swap();
        accumulation.increment_sample();
        Ok(())
    }

    fn upload_rgba16_texture(
        &self,
        width: u32,
        height: u32,
        data: &[f32],
        label: &str,
    ) -> Result<TrackedTexture> {
        let texture = self.device.as_ref().tracked_sampled_target_transfer(
            label,
            [width, height],
            OFFLINE_HDR_FORMAT,
        )?;

        let mut bytes = Vec::with_capacity(data.len() * 2);
        extend_slices!(bytes, for value in data => &f16::from_f32(*value).to_bits().to_le_bytes());
        self.queue
            .write_image_2d(&texture, &bytes, width * 8, width, height);
        Ok(texture)
    }

    fn dispatch_offline_resolve_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        accumulation: &crate::terrain::AccumulationBuffer,
        output_view: &wgpu::TextureView,
        sample_count: u32,
        renormalize_normals: bool,
    ) -> Result<()> {
        let uniforms = OfflineResolveUniforms {
            width: accumulation.width,
            height: accumulation.height,
            sample_count: sample_count.max(1),
            renormalize_normals: renormalize_normals as u32,
        };
        self.dispatch_offline_image_pass(
            encoder,
            [accumulation.current_view(), output_view],
            &self.offline_compute.resolve,
            bytemuck::bytes_of(&uniforms),
            [
                (accumulation.width + 7) / 8,
                (accumulation.height + 7) / 8,
                1,
            ],
        )
    }

    fn dispatch_offline_depth_copy_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        resources: &OfflineComputePass,
    ) -> Result<()> {
        let uniforms = OfflineDepthCopyUniforms {
            width,
            height,
            _pad: [0; 2],
        };
        self.dispatch_offline_image_pass(
            encoder,
            [input_view, output_view],
            resources,
            bytemuck::bytes_of(&uniforms),
            [(width + 7) / 8, (height + 7) / 8, 1],
        )
    }

    fn dispatch_offline_luminance_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        accumulation: &crate::terrain::AccumulationBuffer,
        output_view: &wgpu::TextureView,
        sample_count: u32,
    ) -> Result<()> {
        let uniforms = OfflineLuminanceUniforms {
            width: accumulation.width,
            height: accumulation.height,
            sample_count: sample_count.max(1),
            _pad: 0,
        };
        self.dispatch_offline_image_pass(
            encoder,
            [accumulation.current_view(), output_view],
            &self.offline_compute.luminance,
            bytemuck::bytes_of(&uniforms),
            [
                ((accumulation.width + 3) / 4 + 7) / 8,
                ((accumulation.height + 3) / 4 + 7) / 8,
                1,
            ],
        )
    }

    pub(in crate::terrain::renderer) fn dispatch_offline_tonemap_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        operator_index: u32,
        white_point: f32,
        gamma: f32,
    ) -> Result<()> {
        let uniforms = OfflineTonemapUniforms {
            width,
            height,
            operator_index,
            _pad0: 0,
            white_point,
            gamma,
            _pad1: [0.0; 2],
        };
        self.dispatch_offline_image_pass(
            encoder,
            [hdr_view, output_view],
            &self.offline_compute.tonemap,
            bytemuck::bytes_of(&uniforms),
            [(width + 7) / 8, (height + 7) / 8, 1],
        )
    }

    fn dispatch_offline_image_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        [input_view, output_view]: [&wgpu::TextureView; 2],
        resources: &OfflineComputePass,
        uniforms: &[u8],
        workgroups: [u32; 3],
    ) -> Result<()> {
        use crate::core::gpu_types::{binding, descriptor};
        let [uniform_label, group_label, pass_label, pipeline_label] = resources.labels;
        let uniform_buffer = tracked_uniform_buffer(self.device.as_ref(), uniform_label, uniforms)?;
        let bind_group = binding::group!(self.device, group_label, &resources.layout;
            texture 0 => input_view,
            texture 1 => output_view,
            buffer 2 => uniform_buffer,
        );
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(pass_label));
        crate::core::shader_registry::record_shader_use(pipeline_label);
        dispatch_single_group(&mut pass, &resources.pipeline, &bind_group, workgroups);
        Ok(())
    }

    pub(in crate::terrain::renderer) fn resolved_offline_tonemap_operator(
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
    ) -> u32 {
        let tonemap = &decoded.tonemap;
        let has_override = tonemap.lut_enabled
            || tonemap.white_balance_enabled
            || tonemap.operator_index != 2
            || (tonemap.white_point - 4.0).abs() > f32::EPSILON;
        select_value!(has_override =>
            tonemap.operator_index; otherwise OFFLINE_TERRAIN_FILMIC_OPERATOR)
    }

    fn tile_luminance_means(
        luminance: &[f32],
        width: u32,
        height: u32,
        tile_size: u32,
    ) -> Vec<f32> {
        let tile = tile_size.max(1) as usize;
        let width_usize = width as usize;
        let height_usize = height as usize;
        let mut means = Vec::new();

        for y0 in (0..height_usize).step_by(tile) {
            for x0 in (0..width_usize).step_by(tile) {
                let y1 = (y0 + tile).min(height_usize);
                let x1 = (x0 + tile).min(width_usize);
                let mut sum = 0.0f32;
                let mut count = 0u32;
                for y in y0..y1 {
                    let row_offset = y * width_usize;
                    for x in x0..x1 {
                        let idx = row_offset + x;
                        sum += luminance[idx];
                        count += 1;
                    }
                }
                means.push(sum / count.max(1) as f32);
            }
        }

        means
    }
}

impl TerrainRenderer {
    fn lock_offline_state(
        &self,
    ) -> PyResult<std::sync::MutexGuard<'_, Option<super::core::OfflineAccumulationState>>> {
        self.scene
            .offline_state
            .lock()
            .or_runtime_error("offline_state mutex poisoned")
    }

    pub(super) fn require_inactive_offline_session(
        &self,
        active_error: &'static str,
    ) -> PyResult<()> {
        reject_if!(self.scene.offline_session_active()
            .map_err(detailed_context("Failed to query offline state"))? =>
            PyRuntimeError::new_err(active_error));
        Ok(())
    }
}

#[pymethods]
impl TerrainRenderer {
    #[pyo3(signature = (
        material_set,
        env_maps,
        params,
        heightmap,
        water_mask=None,
        jitter_sequence_samples=None
    ))]
    pub fn begin_offline_accumulation<'py>(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &crate::terrain::render_params::TerrainRenderParams,
        heightmap: PyReadonlyArray2<'py, f32>,
        water_mask: Option<PyReadonlyArray2<'py, f32>>,
        jitter_sequence_samples: Option<u32>,
    ) -> PyResult<()> {
        self.check_gpu_generation()?;
        self.require_inactive_offline_session(
            "An offline accumulation session is already active.",
        )?;

        // Keep missing or malformed VT family requests fail-before-mutation:
        // build_offline_state allocates the complete offline graph and the
        // returned state is installed as an active session below.
        self.scene
            .validate_material_vt_request(params, material_set.materials().len() as u32)
            .map_err(detailed_context(
                "Failed to begin offline accumulation during material VT preflight",
            ))?;

        let jitter_sequence_samples =
            resolve_offline_jitter_sequence_samples(params.aa_samples, jitter_sequence_samples)
                .map_err(PyValueError::new_err)?;

        let state = self
            .scene
            .build_offline_state(
                material_set,
                env_maps,
                params,
                heightmap,
                water_mask,
                jitter_sequence_samples,
            )
            .map_err(|e| {
                super::py_api::terrain_render_error("Failed to begin offline accumulation", e)
            })?;

        let mut guard = self.lock_offline_state()?;
        *guard = Some(state);
        Ok(())
    }

    #[pyo3(signature = (sample_count))]
    pub fn accumulate_batch(
        &mut self,
        py: Python<'_>,
        sample_count: u32,
    ) -> PyResult<Py<crate::OfflineBatchResult>> {
        self.check_gpu_generation()?;
        reject_if!(sample_count == 0 => PyValueError::new_err("sample_count must be >= 1"));

        let (certificate_capture, _allocation_scope) = self
            .scene
            .begin_certificate_capture("terrain.accumulate_batch");
        // CENSOR F-04: live GPU timing through the scene's per-render timing
        // manager. The first sample of the batch carries the one
        // "terrain.offline.accumulate_batch" scope (see render_offline_sample).
        let mut timing = self.scene.take_render_timing();

        let start = Instant::now();
        let mut state = {
            let mut guard = self.lock_offline_state()?;
            guard
                .take()
                .or_runtime_error("No offline accumulation session is active")?
        };

        let work_result = (|| -> PyResult<()> {
            for sample_index in 0..sample_count {
                let jitter = state.jitter_sequence.next();
                let batch_scope_draws = option_if!(sample_index == 0 => sample_count);
                self.scene
                    .render_offline_sample(&mut state, jitter, &mut timing, batch_scope_draws)
                    .map_err(detailed_context("Offline sample render failed"))?;
            }
            Ok(())
        })();

        let total_samples = state.total_samples;
        let mut guard = self.lock_offline_state()?;
        *guard = Some(state);
        if let Err(err) = work_result {
            // Drop the manager rather than storing it: the batch scope may
            // hold unresolved/undrained queries that would otherwise leak
            // into the NEXT render's certificate. take_render_timing lazily
            // rebuilds one.
            drop(timing);
            return Err(err);
        }
        // Record the batch pass: live timestamps when they read back, else the
        // honest 0.0 record with the same label so certificate pass lists stay
        // identical across adapters.
        let mut recorded_live = false;
        let mut drained = true;
        if let Some(manager) = timing.as_mut() {
            match manager.get_results_blocking() {
                Ok(results) => {
                    for result in &results {
                        // Invalid timestamps are recorded as 0.0, never as a
                        // garbage delta (CENSOR audit F-04).
                        crate::core::certificate::record_pass(
                            &result.name,
                            result.certificate_gpu_ms(),
                            result.draw_calls,
                        );
                        recorded_live = true;
                    }
                }
                Err(e) => {
                    drained = false;
                    log::warn!("GPU timing readback failed: {e}");
                }
            }
        }
        apply_if! {
            !recorded_live => crate::core::certificate::record_pass(
                "terrain.offline.accumulate_batch",
                0.0,
                sample_count,
            ),
            drained => self.scene.store_render_timing(timing),
        }
        self.scene.finish_certificate_capture(certificate_capture)?;
        Py::new(
            py,
            crate::OfflineBatchResult::new(total_samples, start.elapsed().as_secs_f64() * 1000.0),
        )
    }
    #[pyo3(signature = (target_variance, tile_size=DEFAULT_METRIC_TILE_SIZE))]
    pub fn read_accumulation_metrics(
        &mut self,
        py: Python<'_>,
        target_variance: f32,
        tile_size: u32,
    ) -> PyResult<Py<crate::OfflineMetrics>> {
        self.check_gpu_generation()?;
        let mut state = {
            let mut guard = self.lock_offline_state()?;
            guard
                .take()
                .or_runtime_error("No offline accumulation session is active")?
        };
        if state.total_samples == 0 {
            let mut guard = self.lock_offline_state()?;
            *guard = Some(state);
            return Err(PyRuntimeError::new_err(
                "Cannot read accumulation metrics before rendering any samples",
            ));
        }

        let metrics_result = (|| -> PyResult<crate::OfflineMetrics> {
            let mut encoder =
                labeled_encoder(&self.scene.device, "terrain.offline.metrics.encoder");
            self.scene
                .dispatch_offline_luminance_pass(
                    &mut encoder,
                    &state.beauty_accumulation,
                    &state.luminance_view,
                    state.total_samples,
                )
                .map_err(detailed_context("Luminance pass failed"))?;
            self.scene.queue.submit(Some(encoder.finish()));

            let luminance = py
                .allow_threads(|| {
                    crate::core::hdr::read_r32_texture(
                        &self.scene.device,
                        &self.scene.queue,
                        &state.luminance_texture,
                        state.luminance_width,
                        state.luminance_height,
                    )
                })
                .map_err(runtime_context("Luminance readback failed"))?;
            let means = TerrainScene::tile_luminance_means(
                &luminance,
                state.luminance_width,
                state.luminance_height,
                tile_size,
            );
            let prev_compatible = state.prev_tile_size == tile_size
                && !state.prev_tile_mean_history.is_empty()
                && state
                    .prev_tile_mean_history
                    .iter()
                    .all(|history| history.len() == means.len());
            let deltas: Vec<f32> = if prev_compatible {
                means
                    .iter()
                    .enumerate()
                    .map(|(idx, current)| {
                        let baseline = state
                            .prev_tile_mean_history
                            .iter()
                            .map(|history| history[idx])
                            .sum::<f32>()
                            / state.prev_tile_mean_history.len() as f32;
                        let denom = current
                            .abs()
                            .max(baseline.abs())
                            .max(OFFLINE_LUMINANCE_EPSILON);
                        (*current - baseline).abs() / denom
                    })
                    .collect()
            } else {
                vec![1.0; means.len()]
            };
            state.prev_tile_mean_history.push(means);
            apply_if!(state.prev_tile_mean_history.len() > DEFAULT_METRIC_HISTORY_WINDOW =>
                state.prev_tile_mean_history.remove(0));
            state.prev_tile_size = tile_size;

            let mut sorted = deltas.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mean_delta = if deltas.is_empty() {
                0.0
            } else {
                deltas.iter().sum::<f32>() / deltas.len() as f32
            };
            let p95_index = if sorted.is_empty() {
                0
            } else {
                ((sorted.len() - 1) as f32 * 0.95).round() as usize
            };
            let p95_delta = sorted.get(p95_index).copied().unwrap_or(0.0);
            let max_tile_delta = sorted.last().copied().unwrap_or(0.0);
            let converged_tiles = deltas
                .iter()
                .filter(|delta| **delta < target_variance.max(0.0))
                .count();
            let converged_tile_ratio = if deltas.is_empty() {
                1.0
            } else {
                converged_tiles as f32 / deltas.len() as f32
            };
            Ok(crate::OfflineMetrics::new(
                state.total_samples,
                mean_delta,
                p95_delta,
                max_tile_delta,
                converged_tile_ratio,
            ))
        })();

        let mut guard = self.lock_offline_state()?;
        *guard = Some(state);

        Py::new(py, metrics_result?)
    }

    #[pyo3(signature = ())]
    pub fn resolve_offline_hdr<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Py<crate::HdrFrame>, Py<crate::AovFrame>)> {
        self.check_gpu_generation()?;
        let guard = self.lock_offline_state()?;
        let state = guard
            .as_ref()
            .or_runtime_error("No offline accumulation session is active")?;
        reject_if!(state.total_samples == 0 =>
            PyRuntimeError::new_err("Cannot resolve offline HDR before rendering any samples"));

        bind_fields!(state; internal_width, internal_height, out_width, out_height, needs_scaling);
        let decoded = state.decoded.clone();

        let mut encoder = labeled_encoder(&self.scene.device, "terrain.offline.resolve.encoder");

        let mut resolve = |channel: &str,
                           accumulation: &crate::terrain::AccumulationBuffer,
                           renormalize,
                           [internal_label, resolved_label]: [&str; 2]|
         -> PyResult<_> {
            let (texture, view) = self
                .scene
                .create_offline_output_texture(
                    internal_label,
                    internal_width,
                    internal_height,
                    OFFLINE_HDR_FORMAT,
                    wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("{channel} target alloc failed: {e:#}"))
                })?;
            self.scene
                .dispatch_offline_resolve_pass(
                    &mut encoder,
                    accumulation,
                    &view,
                    state.total_samples,
                    renormalize,
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("{channel} resolve pass failed: {e:#}"))
                })?;
            self.scene
                .resolve_aux_output(
                    &mut encoder,
                    &decoded.sampling,
                    texture,
                    view,
                    out_width,
                    out_height,
                    needs_scaling,
                    renormalize,
                    resolved_label,
                )
                .map_err(|e| PyRuntimeError::new_err(format!("{channel} resolve failed: {e:#}")))
        };
        let beauty_texture = resolve(
            "Beauty",
            &state.beauty_accumulation,
            false,
            [
                "terrain.offline.beauty.internal",
                "terrain.offline.beauty.resolved",
            ],
        )?;
        let albedo_texture = resolve(
            "Albedo",
            &state.albedo_accumulation,
            false,
            [
                "terrain.offline.albedo.internal",
                "terrain.offline.albedo.resolved",
            ],
        )?;
        let normal_texture = resolve(
            "Normal",
            &state.normal_accumulation,
            true,
            [
                "terrain.offline.normal.internal",
                "terrain.offline.normal.resolved",
            ],
        )?;

        let (depth_internal, depth_internal_view) = self
            .scene
            .create_offline_output_texture(
                "terrain.offline.depth.internal",
                internal_width,
                internal_height,
                OFFLINE_HDR_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            )
            .map_err(detailed_context("Depth target alloc failed"))?;
        self.scene
            .dispatch_offline_depth_copy_pass(
                &mut encoder,
                &state.depth_reference_view,
                &depth_internal_view,
                internal_width,
                internal_height,
                &self.scene.offline_compute.depth_expand,
            )
            .map_err(detailed_context("Depth expand pass failed"))?;
        let depth_texture = self
            .scene
            .resolve_aux_output(
                &mut encoder,
                &decoded.sampling,
                depth_internal,
                depth_internal_view,
                out_width,
                out_height,
                needs_scaling,
                false,
                "terrain.offline.depth.resolved",
            )
            .map_err(detailed_context("Depth resolve failed"))?;

        self.scene.queue.submit(Some(encoder.finish()));
        drop(guard);

        let hdr_frame = crate::HdrFrame::new(
            self.scene.device.clone(),
            self.scene.queue.clone(),
            beauty_texture,
            out_width,
            out_height,
        )
        .with_gpu_generation(Some(self.gpu_generation.clone()));
        let aov_frame = crate::AovFrame::new(
            self.scene.device.clone(),
            self.scene.queue.clone(),
            Some(albedo_texture),
            Some(normal_texture),
            Some(depth_texture),
            None,
            None,
            None,
            None,
            None,
            None,
            out_width,
            out_height,
        )
        .with_gpu_generation(Some(self.gpu_generation.clone()));
        Ok((Py::new(py, hdr_frame)?, Py::new(py, aov_frame)?))
    }

    #[pyo3(signature = (data, size))]
    pub fn upload_hdr_frame<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray3<'py, f32>,
        size: (u32, u32),
    ) -> PyResult<Py<crate::HdrFrame>> {
        self.check_gpu_generation()?;
        let shape = data.shape();
        let (height, width, channels) = (shape[0] as u32, shape[1] as u32, shape[2]);
        reject_if! {
            via PyValueError::new_err;
            (width, height) != size =>
                format!("size {:?} does not match data shape ({}, {})", size, width, height),
            !matches!(channels, 3 | 4) => "data must have 3 or 4 channels",
        }

        let array = data.as_array();
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in array.outer_iter() {
            for pixel in row.outer_iter() {
                rgba.push(pixel[0]);
                rgba.push(pixel[1]);
                rgba.push(pixel[2]);
                rgba.push(if channels == 4 { pixel[3] } else { 1.0 });
            }
        }

        let texture = self
            .scene
            .upload_rgba16_texture(width, height, &rgba, "terrain.offline.hdr_upload")
            .map_err(detailed_context("HDR upload failed"))?;
        Py::new(
            py,
            crate::HdrFrame::new(
                self.scene.device.clone(),
                self.scene.queue.clone(),
                texture,
                width,
                height,
            )
            .with_gpu_generation(Some(self.gpu_generation.clone())),
        )
    }

    #[pyo3(signature = (hdr_frame))]
    pub fn tonemap_offline_hdr<'py>(
        &mut self,
        py: Python<'py>,
        hdr_frame: &crate::HdrFrame,
    ) -> PyResult<Py<crate::Frame>> {
        self.check_gpu_generation()?;
        hdr_frame.check_gpu_generation()?;
        let (width, height) = hdr_frame.dimensions();
        let (operator_index, white_point, gamma) = {
            let guard = self.lock_offline_state()?;
            if let Some(state) = guard.as_ref() {
                (
                    TerrainScene::resolved_offline_tonemap_operator(&state.decoded),
                    state.decoded.tonemap.white_point,
                    state.params.gamma.max(0.1),
                )
            } else {
                (OFFLINE_TERRAIN_FILMIC_OPERATOR, 4.0, 2.2)
            }
        };

        let (texture, output_view) = self
            .scene
            .create_offline_output_texture(
                "terrain.offline.tonemapped",
                width,
                height,
                OFFLINE_LDR_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            )
            .map_err(detailed_context("Tonemap target alloc failed"))?;
        let hdr_view = hdr_frame
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = labeled_encoder(&self.scene.device, "terrain.offline.tonemap.encoder");
        self.scene
            .dispatch_offline_tonemap_pass(
                &mut encoder,
                &hdr_view,
                &output_view,
                width,
                height,
                operator_index,
                white_point,
                gamma,
            )
            .map_err(detailed_context("Tonemap pass failed"))?;
        self.scene.queue.submit(Some(encoder.finish()));
        let frame = crate::Frame::new(
            self.scene.device.clone(),
            self.scene.queue.clone(),
            texture,
            width,
            height,
            OFFLINE_LDR_FORMAT,
        )
        .with_gpu_generation(Some(self.gpu_generation.clone()));
        self.end_offline_accumulation()?;
        Py::new(py, frame)
    }

    #[pyo3(signature = ())]
    pub fn end_offline_accumulation(&mut self) -> PyResult<()> {
        let mut guard = self.lock_offline_state()?;
        *guard = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        resolve_offline_jitter_sequence_samples, OFFLINE_DEPTH_FORMAT, OFFLINE_LDR_FORMAT,
    };

    #[test]
    fn test_resolve_offline_jitter_sequence_samples_defaults_to_aa_samples() {
        assert_eq!(resolve_offline_jitter_sequence_samples(8, None).unwrap(), 8);
    }

    #[test]
    fn test_resolve_offline_jitter_sequence_samples_uses_explicit_override() {
        assert_eq!(
            resolve_offline_jitter_sequence_samples(8, Some(24)).unwrap(),
            24
        );
    }

    #[test]
    fn test_resolve_offline_jitter_sequence_samples_rejects_zero() {
        assert_eq!(
            resolve_offline_jitter_sequence_samples(8, Some(0)).unwrap_err(),
            "jitter_sequence_samples must be >= 1"
        );
    }

    #[test]
    fn test_offline_depth_reference_uses_scalar_r32() {
        assert_eq!(OFFLINE_DEPTH_FORMAT, wgpu::TextureFormat::R32Float);
    }

    #[test]
    fn test_offline_tonemap_output_stays_linear_rgba8() {
        assert_eq!(OFFLINE_LDR_FORMAT, wgpu::TextureFormat::Rgba8Unorm);
    }
}
