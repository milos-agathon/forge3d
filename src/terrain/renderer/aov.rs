use super::draw::RenderTargets;
use super::*;
use crate::core::gpu_types::{labeled_encoder, DeviceSetup as _, RenderPassExt as _};
use crate::core::resource_tracker::{
    tracked_create_texture, tracked_texture_2d, tracked_uniform_buffer, TrackedTexture,
};
use crate::core::{error::OrError as _, gpu_types::draw_fullscreen};
use crate::terrain::render_params;
use crate::terrain::renderer::bind_groups::TerrainDrawBindings;

const TERRAIN_AOV_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(super) const AOV_ALBEDO_BIT: u8 = 1 << 0;
pub(super) const AOV_NORMAL_BIT: u8 = 1 << 1;
pub(super) const AOV_DEPTH_BIT: u8 = 1 << 2;
pub(super) const AOV_ALL_BITS: u8 = AOV_ALBEDO_BIT | AOV_NORMAL_BIT | AOV_DEPTH_BIT;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct AovPipelineKey {
    pub(super) shader: super::pipeline_cache::ForwardShader,
    pub(super) sample_count: u32,
    pub(super) color_format: wgpu::TextureFormat,
    /// Selects the albedo, normal and depth attachments independently.
    pub(super) output_mask: u8,
    /// VERITAS source-id target, which uses a single-sample R32Uint attachment.
    pub(super) include_source_id: bool,
    /// Selects the indexed clipmap vertex stream instead of the procedural grid.
    pub(super) clipmap_geometry: bool,
    pub(super) categorical_history: bool,
}

pub(super) struct CachedAovPipeline {
    pub(super) key: AovPipelineKey,
    pub(super) pipeline: wgpu::RenderPipeline,
    pub(super) label: String,
}

pub(super) fn ordered_aov_main_passes(
    graph: &crate::core::framegraph_impl::RendererGraphPlan,
) -> Vec<String> {
    graph
        .ordered_passes()
        .filter(|pass| {
            matches!(
                pass.name.as_str(),
                "terrain.forward_aov"
                    | "nephele.media.inject"
                    | "nephele.media.integrate"
                    | "nephele.media.composite"
                    | "nephele.media.history.commit"
            )
        })
        .map(|pass| pass.name.clone())
        .collect()
}

pub(super) fn observe_aov_shadow_transition(
    label: &str,
    barriers: &[&crate::core::framegraph_impl::ResourceBarrier],
    shadow: crate::core::framegraph_impl::ResourceHandle,
    observed: &mut bool,
) -> Result<()> {
    *observed |= barriers.iter().any(|barrier| barrier.resource == shadow);
    reject_if!(label == "terrain.forward_aov" && !*observed =>
        anyhow!("terrain.forward_aov lost its compiled shadow transition"));
    Ok(())
}

fn requested_aov_output_mask(settings: &render_params::AovSettingsNative) -> u8 {
    // `render_with_aov` is itself an explicit capture request. Preserve its
    // established contract: the per-channel flags select outputs even when
    // `enabled` is false (the master flag controls ambient AOV behavior on
    // other render surfaces).
    (u8::from(settings.albedo) * AOV_ALBEDO_BIT)
        | (u8::from(settings.normal) * AOV_NORMAL_BIT)
        | (u8::from(settings.depth) * AOV_DEPTH_BIT)
}

fn requested_media_aovs(settings: &render_params::AovSettingsNative) -> [bool; 4] {
    field_values!(settings; transmittance, in_scatter, cloud_shadow, optical_depth)
}

fn ensure_media_aov_capture_supported(selection: [bool; 4], media_enabled: bool) -> Result<()> {
    reject_if!(selection.into_iter().any(|selected| selected) && !media_enabled =>
        anyhow!("media AOV capture requires TerrainRenderParams.media to be attached"));
    Ok(())
}

fn resolved_media_capture_dimensions(
    internal: (u32, u32),
    output: (u32, u32),
    needs_scaling: bool,
) -> (u32, u32) {
    select_value!(needs_scaling => output; otherwise internal)
}

#[cfg(test)]
mod output_mask_tests {
    use super::*;

    #[test]
    fn explicit_capture_uses_channel_flags_when_master_switch_is_off() {
        let settings = render_params::AovSettingsNative::default();
        assert!(!settings.enabled);
        assert_eq!(requested_aov_output_mask(&settings), AOV_ALL_BITS);
    }

    #[test]
    fn depth_only_capture_selects_only_the_depth_attachment() {
        let mut settings = render_params::AovSettingsNative::default();
        settings.albedo = false;
        settings.normal = false;
        assert_eq!(requested_aov_output_mask(&settings), AOV_DEPTH_BIT);
    }

    #[test]
    fn media_capture_selectors_require_an_attached_canonical_medium() {
        let mut settings = render_params::AovSettingsNative::default();
        settings.transmittance = true;
        settings.cloud_shadow = true;
        let selection = requested_media_aovs(&settings);
        assert_eq!(selection, [true, false, true, false]);
        assert!(ensure_media_aov_capture_supported(selection, false)
            .unwrap_err()
            .to_string()
            .contains("TerrainRenderParams.media"));
        ensure_media_aov_capture_supported(selection, true).unwrap();
    }

    #[test]
    fn scaled_media_capture_uses_public_frame_dimensions() {
        assert_eq!(
            resolved_media_capture_dimensions((320, 180), (640, 360), true),
            (640, 360)
        );
        assert_eq!(
            resolved_media_capture_dimensions((320, 180), (640, 360), false),
            (320, 180)
        );
    }

    // Exercise both users of the grid pipeline on the scene that the
    // validation check already constructed. No extra shader build is needed.
    fn check_reflection_targets(scene: &TerrainScene) -> Result<()> {
        // Tracked textures already account for the actual color and depth targets.
        let ledger = crate::core::resource_tracker::ledger_snapshot();
        assert!(!ledger
            .by_label
            .contains_key("src/terrain/renderer/constructor.rs:673"));
        assert!(!ledger
            .by_label
            .contains_key("src/terrain/renderer/constructor.rs:674"));
        for (w, h, enabled, changed, expected) in [
            (3840, 2160, false, false, (1, 1)),
            (259, 171, true, true, (129, 85)),
            (259, 171, true, false, (129, 85)),
            (259, 171, false, true, (1, 1)),
            (1, 1, true, false, (1, 1)),
            (64, 32, true, true, (32, 16)),
        ] {
            assert_eq!(scene.ensure_reflection_texture_size(w, h, enabled)?, changed);
            assert_eq!(*scene.water_reflection_size.lock().unwrap(), expected);
            let color = scene.water_reflection_texture.lock().unwrap();
            let depth = scene.water_reflection_depth_texture.lock().unwrap();
            assert_eq!((color.width(), color.height()), expected);
            assert_eq!((depth.width(), depth.height()), expected);
        }
        Ok(())
    }

    #[test]
    fn terrain_pipeline_refuses_incompatible_colour_before_drawing() -> Result<()> {
        // The Windows debug shader compiler overflows libtest's default thread stack.
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| -> Result<()> {
                let context = crate::core::gpu::try_ctx()?;
                let scene = TerrainScene::new(
                    context.device.clone(),
                    context.queue.clone(),
                    context.adapter.clone(),
                )?;
                let original = scene.pipeline.lock().unwrap().color_format;
                let lazy = super::super::pipeline_cache::needs_fxc_specialization(&scene.adapter);
                assert_eq!(scene.shared_grid_pipeline.get().is_none(), lazy);
                if let Some(shared) = scene.shared_grid_pipeline.get() {
                    let active = scene.pipeline.lock().unwrap();
                    assert!(Arc::ptr_eq(shared, active.pipeline.as_ref().unwrap()));
                }
                check_reflection_targets(&scene)?;
                // fs_main writes floating-point colour. An integer target must fail validation.
                let error = scene
                    .ensure_pipeline_sample_count(1, false, wgpu::TextureFormat::R32Uint)
                    .expect_err("an invalid render pipeline must never enter the cache");
                assert!(matches!(
                    error.downcast_ref(),
                    Some(crate::core::error::RenderError::DegradedCapability(detail))
                        if detail.contains("terrain_pbr_pom.pipeline")
                ));
                assert_eq!(scene.pipeline.lock().unwrap().color_format, original);
                // Force the same path as a return from a different MSAA mode.
                scene.pipeline.lock().unwrap().pipeline = None;
                scene.ensure_pipeline_sample_count(1, false, original)?;
                let shared = scene.shared_grid_pipeline.get().unwrap();
                let active = scene.pipeline.lock().unwrap();
                assert!(Arc::ptr_eq(shared, active.pipeline.as_ref().unwrap()));
                Ok(())
            })?
            .join()
            .expect("terrain validation thread panicked")
    }

    #[test]
    fn scaled_media_capture_executes_resolve_and_public_dimension_readback() {
        let context = crate::core::gpu::try_ctx().expect("scaled media AOV test requires a GPU");
        let scene = TerrainScene::new(
            context.device.clone(),
            context.queue.clone(),
            context.adapter.clone(),
        )
        .expect("terrain renderer must construct for scaled media AOV capture");
        let source_size = wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        };
        let source = tracked_create_texture(
            context.device.as_ref(),
            &wgpu::TextureDescriptor {
                label: Some("terrain.aov.media.scaled-test.source"),
                size: source_size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TERRAIN_AOV_FORMAT,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        )
        .unwrap();
        let pixel = [
            half::f16::from_f32(0.25).to_bits(),
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(0.75).to_bits(),
            half::f16::ONE.to_bits(),
        ];
        let pixels = pixel.repeat(4);
        context.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&pixels),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(source_size.width * 8),
                rows_per_image: Some(source_size.height),
            },
            source_size,
        );
        let sampling = render_params::SamplingSettingsNative {
            mag_filter: render_params::FilterModeNative::Linear,
            min_filter: render_params::FilterModeNative::Linear,
            mip_filter: render_params::FilterModeNative::Linear,
            anisotropy: 1,
            address_u: render_params::AddressModeNative::ClampToEdge,
            address_v: render_params::AddressModeNative::ClampToEdge,
            address_w: render_params::AddressModeNative::ClampToEdge,
        };
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain.aov.media.scaled-test.encoder"),
            });
        let resolved = scene
            .resolve_media_capture_texture(
                &mut encoder,
                &sampling,
                Some(source),
                5,
                3,
                true,
                "terrain.aov.media.scaled-test.resolved",
            )
            .unwrap()
            .unwrap();
        context.queue.submit(Some(encoder.finish()));
        let size = resolved.size();
        assert_eq!((size.width, size.height), (5, 3));
        let readback = crate::core::hdr::read_hdr_texture(
            context.device.as_ref(),
            context.queue.as_ref(),
            &resolved,
            5,
            3,
            TERRAIN_AOV_FORMAT,
        )
        .unwrap();
        assert_eq!(readback.len(), 5 * 3 * 4);
        for pixel in readback.chunks_exact(4) {
            assert_eq!(pixel, [0.25, 0.5, 0.75, 1.0]);
        }
    }
}

fn ensure_aov_shading_supported(shading: &str) -> Result<()> {
    if shading == "visibility" {
        return Err(anyhow!(
            "terrain AOV capture does not support shading='visibility'; use \
             render_terrain_pbr_pom for visibility rendering"
        ));
    }
    Ok(())
}

pub(super) struct AovAttachmentTarget {
    pub(super) internal_texture: TrackedTexture,
    pub(super) internal_view: wgpu::TextureView,
    pub(super) _msaa_texture: Option<TrackedTexture>,
    pub(super) msaa_view: Option<wgpu::TextureView>,
}

pub(super) struct TerrainAovTargets {
    pub(super) albedo: Option<AovAttachmentTarget>,
    pub(super) normal: Option<AovAttachmentTarget>,
    pub(super) depth: Option<AovAttachmentTarget>,
    /// Single-sample R32Uint per-pixel identity (VT source or categorical index).
    pub(super) identity: Option<AovAttachmentTarget>,
}

impl TerrainAovTargets {
    pub(super) fn required_albedo(&self) -> Result<&AovAttachmentTarget> {
        self.albedo
            .as_ref()
            .or_failure("offline AOV graph requires the albedo attachment")
    }

    pub(super) fn required_normal(&self) -> Result<&AovAttachmentTarget> {
        self.normal
            .as_ref()
            .or_failure("offline AOV graph requires the normal attachment")
    }

    pub(super) fn required_depth(&self) -> Result<&AovAttachmentTarget> {
        self.depth
            .as_ref()
            .or_failure("offline AOV graph requires the depth attachment")
    }
}

pub(super) enum AovPass<'a> {
    Capture {
        history_view: Option<&'a wgpu::TextureView>,
        primary_depth_preinitialized: bool,
    },
    Offline(&'a CachedAovPipeline),
}

fn aov_color_attachment(target: &AovAttachmentTarget) -> wgpu::RenderPassColorAttachment<'_> {
    let view = target.msaa_view.as_ref().unwrap_or(&target.internal_view);
    let resolve_target = target.msaa_view.as_ref().map(|_| &target.internal_view);
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            store: wgpu::StoreOp::Store,
        },
    }
}

pub(super) const AOV_SHADER_LABELS: [&str; 2] = [
    "terrain_pbr_pom.aov.shader",
    "terrain_pbr_pom.aov.categorical_history.shader",
];

impl TerrainScene {
    /// Snapshot the actual raster depth, without quantizing through RGBA16F.
    pub(super) fn capture_visibility_depth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
    ) -> Result<TrackedTexture> {
        let size = targets._depth_texture.size();
        let texture = self.device.as_ref().tracked_transfer_texture(
            "terrain.visibility.depth",
            (size, wgpu::TextureDimension::D2),
            wgpu::TextureFormat::Depth32Float,
        )?;
        encoder.copy_texture_to_texture(
            crate::core::gpu_types::descriptor::image_copy_aspect(
                &targets._depth_texture,
                wgpu::TextureAspect::DepthOnly,
            ),
            crate::core::gpu_types::descriptor::image_copy_aspect(
                &texture,
                wgpu::TextureAspect::DepthOnly,
            ),
            size,
        );
        Ok(texture)
    }
    fn ensure_aov_pipeline(&self, key: AovPipelineKey) -> Result<()> {
        let mut cache = lock_scene_resource!(self, aov_pipeline)?;
        return_if!(cache.as_ref().is_some_and(|cached| cached.key == key) => Ok(()));

        let light_buffer = self.lock_light_buffer()?;
        let pipeline = Self::create_aov_render_pipeline(
            self.device.as_ref(),
            self.terrain_layouts(light_buffer.bind_group_layout()),
            key,
        )?;
        *cache = Some(pipeline);
        Ok(())
    }

    fn create_aov_attachment_target(
        &self,
        label: &str,
        width: u32,
        height: u32,
        sample_count: u32,
        format: wgpu::TextureFormat,
        sampleable: bool,
    ) -> Result<AovAttachmentTarget> {
        use crate::core::gpu_types::extent_2d;
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        apply_if!(sampleable => usage |= wgpu::TextureUsages::TEXTURE_BINDING);
        let internal_texture =
            tracked_texture_2d(self.device.as_ref(), label, width, height, format, usage)?;
        let internal_view = internal_texture.default_view();

        let msaa_texture = option_if!(
            sample_count > 1 => tracked_create_texture(
                self.device.as_ref(),
                &wgpu::TextureDescriptor {
                    label: Some(&format!("{label}.msaa")),
                    size: extent_2d(width, height),
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                },
            )?,
        );
        let msaa_view = msaa_texture.as_ref().map(|texture| texture.default_view());

        Ok(AovAttachmentTarget {
            internal_texture,
            internal_view,
            _msaa_texture: msaa_texture,
            msaa_view,
        })
    }

    pub(super) fn create_aov_render_targets(
        &self,
        width: u32,
        height: u32,
        sample_count: u32,
        output_mask: u8,
        identity_label: Option<&str>,
        categorical_history: bool,
    ) -> Result<TerrainAovTargets> {
        let attachment = |bit, label| {
            (output_mask & bit != 0)
                .then(|| {
                    self.create_aov_attachment_target(
                        label,
                        width,
                        height,
                        sample_count,
                        TERRAIN_AOV_FORMAT,
                        true,
                    )
                })
                .transpose()
        };
        Ok(TerrainAovTargets {
            albedo: attachment(AOV_ALBEDO_BIT, "terrain.aov.albedo")?,
            normal: attachment(AOV_NORMAL_BIT, "terrain.aov.normal")?,
            depth: attachment(AOV_DEPTH_BIT, "terrain.aov.depth")?,
            // VERITAS: single-sample R32Uint source-id attachment. Registry/ledger
            // accounting is owned by the `TrackedTexture` RAII wrapper (freed when
            // the owning `AovFrame` drops the texture).
            identity: identity_label
                .map(|label| {
                    self.create_aov_attachment_target(
                        label,
                        width,
                        height,
                        1,
                        wgpu::TextureFormat::R32Uint,
                        categorical_history,
                    )
                })
                .transpose()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_main_pass_with_aov(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        render_targets: &RenderTargets,
        aov_targets: &TerrainAovTargets,
        bindings: &TerrainDrawBindings,
        preserve_background: bool,
        mode: AovPass<'_>,
    ) -> Result<()> {
        use crate::core::gpu_types::{color_attachment, depth_attachment};

        let offline = matches!(mode, AovPass::Offline(_));
        let cached_pipeline;
        let (cached, history_view, primary_depth_preinitialized) = match mode {
            AovPass::Capture {
                history_view,
                primary_depth_preinitialized,
            } => {
                cached_pipeline = lock_scene_resource!(self, aov_pipeline)?;
                let cached = cached_pipeline
                    .as_ref()
                    .or_failure("terrain AOV pipeline not initialized")?;
                (cached, history_view, primary_depth_preinitialized)
            }
            // The offline background may come from an AETHER color copy.
            // That copy leaves depth untouched, so the terrain draw clears it.
            AovPass::Offline(pipeline) => (pipeline, None, false),
        };
        let pipeline = &cached.pipeline;
        let history_bind_group = history_view.map(|view| {
            self.device.bind_group(
                "terrain.categorical_history",
                &pipeline.get_bind_group_layout(7),
                &[crate::core::gpu_types::binding::texture(0, view)],
            )
        });

        let light_buffer_guard = self.lock_light_buffer()?;
        let light_bind_group = light_buffer_guard
            .bind_group()
            .expect("LightBuffer should always provide a bind group");

        let (albedo, normal, depth) = if offline {
            (
                Some(aov_targets.required_albedo()?),
                Some(aov_targets.required_normal()?),
                Some(aov_targets.required_depth()?),
            )
        } else {
            (
                aov_targets.albedo.as_ref(),
                aov_targets.normal.as_ref(),
                aov_targets.depth.as_ref(),
            )
        };
        // Zero is reserved for pixels where the terrain supplied no identity.
        let identity = aov_targets
            .identity
            .as_ref()
            .filter(|_| !offline)
            .map(|id| {
                color_attachment(
                    &id.internal_view,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                )
            });
        let attachment_count = 4 + usize::from(identity.is_some());
        let color_attachments = [
            Some(
                render_targets
                    .terrain_color_attachment(preserve_background || primary_depth_preinitialized),
            ),
            albedo.map(aov_color_attachment),
            normal.map(aov_color_attachment),
            depth.map(aov_color_attachment),
            identity,
        ];

        {
            let mut pass = encoder.render_pass(
                select_value!(offline =>
                    "terrain.offline.render_pass.aov"; otherwise "terrain.render_pass.aov"),
                &color_attachments[..attachment_count],
                Some(depth_attachment(
                    &render_targets.depth_view,
                    aov_depth_load_op(primary_depth_preinitialized),
                )),
            );

            Self::record_terrain_pipeline_use(self.device.features(), &cached.label);
            pass.set_pipeline(pipeline);
            bindings.bind(&mut pass, light_bind_group);
            apply_if!(let Some(group) = &history_bind_group => pass.set_bind_group(7, group, &[]));

            if params.culling == "hzb_two_phase" {
                let (key, message) = if offline {
                    (
                        "terrain_hzb_two_phase_offline_aov",
                        "offline AOV rendering uses the direct clipmap path; two-phase HZB applies to the beauty pass",
                    )
                } else {
                    (
                        "terrain_hzb_two_phase_aov",
                        "AOV rendering uses the direct clipmap path; two-phase HZB applies to the beauty pass",
                    )
                };
                crate::core::degradation::record_degradation("rendering_fallback", key, message);
            }
            self.geometry_provider()?.draw(&mut pass);
        }

        Ok(())
    }

    pub(super) fn encode_terrain_media_post_pass(
        &self,
        stage: &str,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
    ) -> Result<()> {
        match stage {
            "nephele.media.integrate" => {
                self.encode_attached_realtime_media_integrate(encoder, &targets.depth_view)?;
            }
            "nephele.media.composite" => {
                self.encode_attached_realtime_media_composite(encoder, &targets.internal_view)?;
            }
            "nephele.media.history.commit" => {
                self.commit_attached_realtime_media_history(encoder, &targets._depth_texture)?;
            }
            _ => return Err(anyhow!("unexpected terrain media post-pass {stage}")),
        }
        Ok(())
    }

    pub(super) fn resolve_aux_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sampling: &crate::terrain::render_params::SamplingSettingsNative,
        internal_texture: TrackedTexture,
        internal_view: wgpu::TextureView,
        out_width: u32,
        out_height: u32,
        needs_scaling: bool,
        renormalize_normals: bool,
        label: &str,
    ) -> Result<TrackedTexture> {
        use crate::core::gpu_types::{binding, color_attachment};
        return_if!(!needs_scaling => Ok(internal_texture));

        let output_texture = self.device.as_ref().tracked_sampled_readback_target(
            label,
            [out_width, out_height],
            TERRAIN_AOV_FORMAT,
        )?;
        let output_view = output_texture.default_view();

        let blit_sampler = self.blit_sampler(sampling, "terrain.aov.blit.sampler");
        let blit_bind_group = self.device.bind_group(
            "terrain.aov.blit.bind_group",
            &self.blit_bind_group_layout,
            &binding::texture_sampler(&internal_view, &blit_sampler),
        );
        let blit_pipeline = select_value!(renormalize_normals =>
            &self.normal_blit_pipeline; otherwise &self.aov_blit_pipeline);

        {
            let mut blit_pass = encoder.color_pass(
                "terrain.aov.blit_pass",
                &[Some(color_attachment(
                    &output_view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                ))],
            );
            crate::core::shader_registry::record_shader_use(if renormalize_normals {
                "terrain.blit.normal.shader"
            } else {
                "terrain.blit.shader"
            });
            draw_fullscreen(&mut blit_pass, blit_pipeline, &blit_bind_group);
        }

        Ok(output_texture)
    }

    fn resolve_media_capture_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sampling: &crate::terrain::render_params::SamplingSettingsNative,
        texture: Option<TrackedTexture>,
        out_width: u32,
        out_height: u32,
        needs_scaling: bool,
        label: &str,
    ) -> Result<Option<TrackedTexture>> {
        texture
            .map(|texture| {
                let size = texture.size();
                let expected = resolved_media_capture_dimensions(
                    (size.width, size.height),
                    (out_width, out_height),
                    needs_scaling,
                );
                let view = texture.default_view();
                let resolved = self.resolve_aux_output(
                    encoder,
                    sampling,
                    texture,
                    view,
                    out_width,
                    out_height,
                    needs_scaling,
                    false,
                    label,
                )?;
                let resolved_size = resolved.size();
                debug_assert_eq!((resolved_size.width, resolved_size.height), expected);
                Ok(resolved)
            })
            .transpose()
    }

    /// Internal render method with populated terrain AOV capture.
    /// Returns (beauty_frame, aov_frame) tuple.
    pub(crate) fn render_internal_with_aov(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: numpy::PyReadonlyArray2<'_, f32>,
        water_mask: Option<numpy::PyReadonlyArray2<'_, f32>>,
        time_seconds: f32,
    ) -> Result<(crate::Frame, crate::AovFrame)> {
        self.render_internal_with_aov_presentation(
            material_set,
            env_maps,
            params,
            heightmap,
            water_mask,
            time_seconds,
            false,
        )
    }

    /// Acceptance-only no-medium baseline.  It deliberately reuses the
    /// floating-point terrain target and authoritative NEPHELE presentation
    /// pass without enabling any media transport.  Ordinary public no-medium
    /// rendering continues through [`Self::render_internal_with_aov`] and its
    /// legacy target/presentation route.
    pub(crate) fn render_nephele_acceptance_no_medium(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: numpy::PyReadonlyArray2<'_, f32>,
    ) -> Result<crate::Frame> {
        let (frame, _) = self.render_internal_with_aov_presentation(
            material_set,
            env_maps,
            params,
            heightmap,
            None,
            0.0,
            true,
        )?;
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_internal_with_aov_presentation(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: numpy::PyReadonlyArray2<'_, f32>,
        water_mask: Option<numpy::PyReadonlyArray2<'_, f32>>,
        time_seconds: f32,
        acceptance_no_medium_presentation: bool,
    ) -> Result<(crate::Frame, crate::AovFrame)> {
        use crate::core::gpu_types::color_attachment;
        ensure_aov_shading_supported(&params.shading)?;
        let (certificate_capture, _allocation_scope) =
            self.begin_certificate_capture("terrain.render_internal_with_aov");
        let decoded = params.decoded();
        let shadow_technique = self.ensure_shadow_atlas(&decoded.shadow)?;
        let shadows_enabled = shadow_technique.is_some();
        let media_graph = self.realtime_media_graph_config(params.size_px)?;
        let media_enabled = media_graph.enabled;
        reject_if!(acceptance_no_medium_presentation && media_enabled =>
            anyhow!("NEPHELE no-medium acceptance presentation requires detached media transport"));
        let presentation_enabled = media_enabled || acceptance_no_medium_presentation;
        let media_aov_selection = select_value!(acceptance_no_medium_presentation =>
            [false; 4]; otherwise requested_media_aovs(&decoded.aov));
        ensure_media_aov_capture_supported(media_aov_selection, media_enabled)?;
        let (height_height, height_width) = heightmap.as_array().dim();
        let mut declaration_uniforms = Vec::new();
        declaration_uniforms.extend_from_slice(&params.size_px.0.to_le_bytes());
        declaration_uniforms.extend_from_slice(&params.size_px.1.to_le_bytes());
        declaration_uniforms.extend_from_slice(&(height_width as u64).to_le_bytes());
        declaration_uniforms.extend_from_slice(&(height_height as u64).to_le_bytes());
        declaration_uniforms.extend_from_slice(&time_seconds.to_bits().to_le_bytes());
        declaration_uniforms.extend_from_slice(
            &params
                .terrain_data_revision
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        let shadow_maps = self.shadow_inputs().shadow_maps;
        let graph_bundle = super::render_graph::build_terrain_render_graph(
            params.size_px.0,
            params.size_px.1,
            params.size_px.0,
            params.size_px.1,
            height_width as u32,
            height_height as u32,
            shadow_maps.width(),
            shadow_maps.depth_or_array_layers(),
            super::draw::terrain_internal_color_format(presentation_enabled, self.color_format),
            true,
            media_graph,
            super::render_graph::TerrainPassDeclarations {
                prepare: declaration_uniforms.clone(),
                shadow: declaration_uniforms.clone(),
                forward: declaration_uniforms.clone(),
                resolve: declaration_uniforms,
                prepared_output_size: std::mem::size_of::<crate::terrain::TerrainUniforms>() as u64,
            },
            false,
        )?;
        let graph_shadow = graph_bundle.handles.shadow;
        let mut graph = graph_bundle.plan;
        debug_assert_eq!(graph.labels.len(), if media_enabled { 9 } else { 4 });
        let mut timing = self.take_render_timing();
        let height_inputs = graph.execute_with_barriers("terrain.prepare", |_barriers| {
            self.prepare_frame_lighting(decoded)?;
            self.prepare_height_inputs(heightmap, water_mask, params)
        })?;
        let probe_world_span = select_value!(is_mesh_camera_mode(&params.camera_mode) =>
            params.terrain_span.max(1e-3); otherwise 1.0);
        let materials = self.prepare_frame_materials(
            material_set,
            env_maps,
            params,
            decoded,
            &height_inputs,
            probe_world_span,
            presentation_enabled,
            None,
        )?;
        if media_enabled {
            self.prepare_realtime_media_terrain_trace(
                params,
                &height_inputs.heightmap_data,
                (height_inputs.width, height_inputs.height),
                height_inputs.terrain_data_hash,
                materials.terrain_trace_albedo,
            )?;
        }

        let uniforms = self.build_uniforms(params, decoded)?;
        super::runtime_contract::record_observation(
            "terrain.render_internal_with_aov",
            &uniforms,
            &materials,
            &height_inputs,
            params,
        )
        .map_err(anyhow::Error::msg)?;
        let uniform_buffer = tracked_uniform_buffer(
            self.device.as_ref(),
            "terrain.uniform_buffer",
            bytemuck::cast_slice(&uniforms),
        )?;

        let ibl_bind_group = self.prepare_ibl_bind_group(env_maps)?;
        let lut_texture_uploaded = self.prepare_height_curve(params)?;
        let height_curve_view = self.height_curve_view(lut_texture_uploaded.as_ref());
        let requested_msaa = params.msaa_samples.max(1);
        let render_format =
            super::draw::terrain_internal_color_format(presentation_enabled, self.color_format);
        let effective_msaa =
            select_effective_msaa(requested_msaa, render_format, &self.adapter, module_path!());

        // R32Uint cannot be multisample-resolved or rescaled without losing
        // exact attribution to the pixel, irrespective of the slot's owner.
        let aov_output_mask = requested_aov_output_mask(&decoded.aov);
        let want_source_id = decoded.aov.enabled && decoded.aov.source_id;
        let want_class_id = materials.has_categorical();
        let history = materials.overlay_binding.lut.as_ref().and_then(|lut| {
            Some((
                lut.content_hash,
                lut.categorical.as_ref()?.history.as_ref()?,
            ))
        });
        reject_if!(want_source_id && want_class_id =>
            anyhow!("categorical class IDs and VT source IDs cannot share a frame"));
        let identity_label = select_value! {
            want_class_id => Some("terrain.aov.class_id"),
            want_source_id => Some("terrain.aov.source_id");
            otherwise None,
        };
        let want_building_id = decoded.aov.enabled && decoded.aov.building_id;
        reject_if!(want_building_id && effective_msaa > 1 =>
            anyhow!("building identity requires single-sample native reference rendering"));
        apply_if!(let Some(label) = identity_label.filter(|_| effective_msaa > 1) => return Err(anyhow!(
            "{label} capture requires msaa_samples=1 (R32Uint targets cannot be multisample-resolved); got {effective_msaa}"
        )));

        let needs_clipmap = is_clipmap_camera_mode(&params.camera_mode);
        let shader = self.forward_shader_for_draw(
            params, shadow_technique, &height_inputs.heightmap_texture, &materials.overlay_binding.uniform,
        );
        self.ensure_forward_pipeline(effective_msaa, needs_clipmap, render_format, shader)?;
        self.ensure_aov_pipeline(AovPipelineKey {
            shader,
            sample_count: effective_msaa,
            color_format: render_format,
            output_mask: aov_output_mask,
            include_source_id: identity_label.is_some(),
            clipmap_geometry: needs_clipmap,
            categorical_history: history.is_some(),
        })?;
        let render_targets = if presentation_enabled {
            self.create_realtime_media_render_targets(params)?
        } else {
            self.create_render_targets(params, requested_msaa, effective_msaa)?
        };
        reject_if!(want_building_id && render_targets.needs_scaling =>
            anyhow!("building identity requires an unscaled native reference"));
        let building_ids = want_building_id
            .then(|| {
                self.create_aov_attachment_target(
                    "terrain.aov.building_id",
                    render_targets.internal_width,
                    render_targets.internal_height,
                    1,
                    wgpu::TextureFormat::R32Uint,
                    false,
                )
            })
            .transpose()?;
        apply_if!(let Some(label) = identity_label.filter(|_| render_targets.needs_scaling) =>
        return Err(anyhow!(
            "{label} capture requires render_scale=1.0 (per-pixel attribution cannot be resampled)"
        )));
        let aov_targets = self.create_aov_render_targets(
            render_targets.internal_width,
            render_targets.internal_height,
            effective_msaa,
            aov_output_mask,
            identity_label,
            history.is_some(),
        )?;
        let previous_view = history
            .and_then(|(_, state)| state.previous.as_ref())
            .filter(|texture| {
                texture.width() == render_targets.internal_width
                    && texture.height() == render_targets.internal_height
            })
            .map(|texture| texture.default_view());
        let history_view = history.map(|_| {
            previous_view.unwrap_or_else(|| self._categorical_fallback_texture.default_view())
        });

        let mut encoder = labeled_encoder(&self.device, "terrain.encoder.aov");
        let vt_scope = ts_begin(&mut timing, &mut encoder, "terrain.material_vt");
        let material_vt_ready = self.prepare_material_vt_frame(
            &mut encoder,
            params,
            decoded,
            materials.gpu_materials.layer_count,
            render_targets.internal_width,
            render_targets.internal_height,
        )?;
        ts_end(&mut timing, &mut encoder, vt_scope, 0);

        let (height_ao_computed, sun_vis_computed) = self.encode_heightfield_lighting(
            &mut encoder,
            &mut timing,
            &height_inputs,
            &render_targets,
            params,
            decoded,
        )?;

        apply_if!(media_enabled =>
            graph.execute_with_barriers("nephele.media.cloudlight", |_barriers| {
                let scope=ts_begin(&mut timing,&mut encoder,"nephele.media.cloudlight");
                self.encode_attached_surface_cloudlight(&mut encoder, params, &decoded, env_maps)?;
                ts_end(&mut timing,&mut encoder,scope,0);
                Ok::<(), crate::core::error::RenderError>(())
            })?);
        let shadow_setup = graph.execute_with_barriers("terrain.shadow", |_barriers| {
            let shadow_scope = if shadows_enabled {
                ts_begin(&mut timing, &mut encoder, "terrain.shadow")
            } else {
                None
            };
            let setup = self.prepare_shadow_setup_with_mode(
                &mut encoder,
                params,
                decoded,
                &height_inputs.heightmap_view,
                &height_curve_view,
                height_inputs.width,
                height_inputs.height,
                crate::terrain::renderer::shadows::ShadowFrame::Independent,
            )?;
            ts_end(&mut timing, &mut encoder, shadow_scope, 0);
            Ok::<_, anyhow::Error>(setup)
        })?;
        let shadow_bind_group = shadow_setup
            .shadow_bind_group
            .as_ref()
            .unwrap_or(&self.noop_shadow.bind_group);
        let mut media_tonemap_input = None;
        // Keep sky/atmosphere/water aligned with the camera matrices already
        // uploaded to the main terrain pass; ShadowSetup owns cascade state.
        let (camera_eye, camera_view, camera_proj) = Self::build_camera_matrices(params);
        let camera_height = select_value!(is_zup_camera_mode(&params.camera_mode) =>
            camera_eye.z; otherwise camera_eye.y);
        let sky_scope = ts_begin(&mut timing, &mut encoder, "terrain.sky");
        let sky_texture = self.render_sky_texture(
            &mut encoder,
            decoded,
            crate::terrain::renderer::atmosphere::SkyEnvironment::from_ibl(env_maps),
            &params.camera_mode,
            camera_view,
            camera_proj,
            camera_eye,
            render_targets.internal_width,
            render_targets.internal_height,
        )?;
        ts_end(&mut timing, &mut encoder, sky_scope, 0);
        let pass_bind_groups = self.create_terrain_pass_bind_groups(
            &uniform_buffer,
            &height_inputs,
            &params.camera_mode,
            &materials,
            &height_curve_view,
            sky_texture.as_ref(),
            height_ao_computed,
            sun_vis_computed,
            decoded,
            &shadow_setup,
            camera_height,
            material_vt_ready,
        )?;
        let water_reflection_bind_group = self.prepare_water_reflection_bind_group(
            &mut encoder,
            params,
            decoded,
            &render_targets,
            camera_eye,
            camera_view,
            camera_proj,
            &height_inputs,
            &materials,
            &height_curve_view,
            height_ao_computed,
            sun_vis_computed,
            &ibl_bind_group,
            shadow_bind_group,
            &pass_bind_groups,
        )?;

        if media_enabled {
            self.queue.submit(Some(encoder.finish()));
            crate::core::gpu::wait_for_device_idle(&self.device);
            encoder = labeled_encoder(&self.device, "terrain.encoder.aov.depth-preinitialize");
            {
                let _pass = encoder.depth_pass(
                    "terrain.aov.depth-preinitialize",
                    &render_targets.depth_view,
                    wgpu::LoadOp::Clear(1.0),
                );
            }
            self.queue.submit(Some(encoder.finish()));
            crate::core::gpu::wait_for_device_idle(&self.device);
            encoder = labeled_encoder(&self.device, "terrain.encoder.aov.background-preinitialize");
        }

        let uniform_environment_background = sky_texture.is_none()
            && self.clear_uniform_environment_background(
                &mut encoder,
                &render_targets,
                params,
                env_maps.hdr_image().map(AsRef::as_ref),
                media::ibl_mean_radiance(env_maps),
            );
        if let Some(sky) = sky_texture.as_ref() {
            let bg_scope = ts_begin(&mut timing, &mut encoder, "terrain.background");
            self.blit_background_texture(&mut encoder, &render_targets, &sky.view, sky.linear_hdr)?;
            ts_end(&mut timing, &mut encoder, bg_scope, 1);
        } else if media_enabled && !uniform_environment_background {
            let _pass = encoder.color_pass(
                "terrain.aov.background-preinitialize",
                &[Some(color_attachment(
                    &render_targets.internal_view,
                    wgpu::LoadOp::Clear(RenderTargets::BACKGROUND_COLOR),
                ))],
            );
        }
        if media_enabled {
            self.queue.submit(Some(encoder.finish()));
            crate::core::gpu::wait_for_device_idle(&self.device);
            encoder = labeled_encoder(&self.device, "terrain.encoder.aov.forward-draw");
        }

        let mut shadow_transition_observed = false;
        for label in ordered_aov_main_passes(&graph) {
            match label.as_str() {
                "terrain.forward_aov" => {
                    graph.execute_with_barriers("terrain.forward_aov", |barriers| {
                        observe_aov_shadow_transition(
                            &label,
                            barriers,
                            graph_shadow,
                            &mut shadow_transition_observed,
                        )?;
                        apply_if!(!self.realtime_media_directional_enabled()? =>
                            self.prepare_realtime_media_radiance_provider(
                                &mut encoder,
                                sky_texture.as_ref(),
                                decoded,
                                env_maps.hdr_image().map(AsRef::as_ref),
                                env_maps.intensity.max(0.0),
                                media::ibl_mean_radiance(env_maps),
                            )?);
                        let main_scope = ts_begin(&mut timing, &mut encoder, "terrain.main");
                        self.run_main_pass_with_aov(
                            &mut encoder,
                            params,
                            &render_targets,
                            &aov_targets,
                            &pass_bind_groups.draw_bindings(
                                &ibl_bind_group,
                                shadow_bind_group,
                                &water_reflection_bind_group,
                            ),
                            sky_texture.is_some() || uniform_environment_background,
                            AovPass::Capture {
                                history_view: history_view.as_ref(),
                                primary_depth_preinitialized: media_enabled,
                            },
                        )?;
                        ts_end(&mut timing, &mut encoder, main_scope, 1);
                        Ok::<_, anyhow::Error>(())
                    })?;
                    if media_enabled {
                        // The full terrain render pass and NEPHELE's storage-texture
                        // compute chain require distinct Metal command buffers. Queue
                        // submission order preserves the compiled graph dependency while
                        // making render-attachment writes visible to media sampling.
                        self.queue.submit(Some(encoder.finish()));
                        crate::core::gpu::wait_for_device_idle(&self.device);
                        encoder = labeled_encoder(&self.device, "terrain.encoder.aov.media");
                    }
                }
                "nephele.media.inject" => {
                    graph.execute_with_barriers("nephele.media.inject", |barriers| {
                        observe_aov_shadow_transition(
                            &label,
                            barriers,
                            graph_shadow,
                            &mut shadow_transition_observed,
                        )?;
                        self.encode_attached_realtime_media_inject_for_terrain(
                            &mut encoder,
                            params,
                            decoded,
                        )
                    })?;
                }
                stage @ ("nephele.media.integrate"
                | "nephele.media.composite"
                | "nephele.media.history.commit") => {
                    // Integrate reads the authoritative depth without a separate
                    // transition. The compiled dependency guards execution order.
                    graph.execute_with_barriers(stage, |_barriers| {
                        self.encode_terrain_media_post_pass(stage, &mut encoder, &render_targets)
                    })?;
                }
                _ => return Err(anyhow!("unexpected AOV main pass {label}")),
            }
        }

        if media_enabled {
            // Media storage writes feed both the authoritative tonemap and
            // persistent AOV copies. Submit them before those transfer/read
            // consumers so Metal observes the storage-to-sampled/copy edge.
            self.queue.submit(Some(encoder.finish()));
            crate::core::gpu::wait_for_device_idle(&self.device);
            media_tonemap_input = Some(self.realtime_media_composite_view()?);
            encoder = labeled_encoder(&self.device, "terrain.encoder.aov.media-resolve");
        }

        let terrain_visibility = option_if!(
            render_targets.sample_count == 1 && !render_targets.needs_scaling =>
                self.capture_visibility_depth(&mut encoder, &render_targets)?,
        );

        #[cfg(feature = "enable-gpu-instancing")]
        {
            let scatter_state = self.build_scatter_render_state(
                params,
                decoded,
                height_inputs.width,
                height_inputs.height,
                shadow_setup.view_matrix,
                shadow_setup.proj_matrix,
                shadow_setup.eye,
                time_seconds,
            );
            self.render_scatter_pass(
                &mut encoder,
                &render_targets,
                &height_inputs.heightmap_view,
                shadow_setup.shadow_bind_group.as_ref(),
                &scatter_state,
                building_ids.as_ref().map(|target| &target.internal_view),
            )?;
        }

        let visibility_depth = terrain_visibility
            .map(|terrain| {
                self.capture_visibility_depth(&mut encoder, &render_targets)
                    .map(|scene| [terrain, scene])
            })
            .transpose()?;

        let needs_scaling = render_targets.needs_scaling;
        let (
            final_texture,
            final_width,
            final_height,
            albedo_texture,
            normal_texture,
            depth_texture,
        ) = graph.execute_with_barriers("terrain.resolve_aov", |barriers| {
            reject_if!(barriers.is_empty() =>
                anyhow::anyhow!("terrain.resolve_aov lost its compiled beauty transition"));
            let resolve_scope = ts_begin(&mut timing, &mut encoder, "terrain.resolve");
            let (final_texture, final_width, final_height) = if presentation_enabled {
                let presentation_input = if media_enabled {
                    media_tonemap_input
                        .as_ref()
                        .or_failure("media tonemap input was not materialized")?
                } else {
                    &render_targets.internal_view
                };
                self.resolve_realtime_media_output_from_view(
                    &mut encoder,
                    params,
                    decoded,
                    &render_targets,
                    presentation_input,
                )?
            } else {
                self.resolve_output(&mut encoder, params, decoded, &render_targets)?
            };
            if presentation_enabled {
                let next = labeled_encoder(&self.device, "terrain.encoder.aov.resolve-aux");
                let tonemap = std::mem::replace(&mut encoder, next);
                self.queue.submit(Some(tonemap.finish()));
                crate::core::gpu::wait_for_device_idle(&self.device);
            }

            let mut resolve = |target: Option<AovAttachmentTarget>, normal, label| {
                target
                    .map(|target| {
                        self.resolve_aux_output(
                            &mut encoder,
                            &decoded.sampling,
                            target.internal_texture,
                            target.internal_view,
                            final_width,
                            final_height,
                            needs_scaling,
                            normal,
                            label,
                        )
                    })
                    .transpose()
            };
            let albedo_texture = resolve(aov_targets.albedo, false, "terrain.aov.albedo.resolved")?;
            let normal_texture = resolve(aov_targets.normal, true, "terrain.aov.normal.resolved")?;
            let depth_texture = resolve(aov_targets.depth, false, "terrain.aov.depth.resolved")?;
            ts_end(
                &mut timing,
                &mut encoder,
                resolve_scope,
                1 + aov_output_mask.count_ones(),
            );
            self.stage_material_vt_feedback_readback(&mut encoder)?;
            Ok::<_, anyhow::Error>((
                final_texture,
                final_width,
                final_height,
                albedo_texture,
                normal_texture,
                depth_texture,
            ))
        })?;
        let captured_media_aovs = if media_aov_selection.into_iter().any(|selected| selected) {
            self.copy_realtime_media_capture_textures(media_aov_selection)?
        } else {
            record_fields!(super::media::RealtimeMediaCaptureTextures; (value None;
                transmittance, in_scatter, cloud_shadow, optical_depth,
            ))
        };
        let mut resolve_media = |texture, label| {
            self.resolve_media_capture_texture(
                &mut encoder,
                &decoded.sampling,
                texture,
                final_width,
                final_height,
                needs_scaling,
                label,
            )
        };
        let media_aovs = super::media::RealtimeMediaCaptureTextures {
            transmittance: resolve_media(
                captured_media_aovs.transmittance,
                "terrain.aov.transmittance.resolved",
            )?,
            in_scatter: resolve_media(
                captured_media_aovs.in_scatter,
                "terrain.aov.in_scatter.resolved",
            )?,
            cloud_shadow: resolve_media(
                captured_media_aovs.cloud_shadow,
                "terrain.aov.cloud_shadow.resolved",
            )?,
            optical_depth: resolve_media(
                captured_media_aovs.optical_depth,
                "terrain.aov.optical_depth.resolved",
            )?,
        };
        apply_if!(let Some(t) = timing.as_mut() =>
            t.submit(encoder); otherwise self.queue.submit(Some(encoder.finish())));
        graph.finish()?;
        self.finish_material_vt_frame()?;

        self.record_render_timings(&mut timing);
        self.store_render_timing(timing);
        self.finish_certificate_capture(certificate_capture)?;

        let media_diagnostics_json = option_if!(
            media_enabled => serde_json::to_string(&self.realtime_media_diagnostics()?)?,
        );

        let aov_frame = crate::AovFrame::new(
            self.device.clone(),
            self.queue.clone(),
            albedo_texture,
            normal_texture,
            depth_texture,
            media_aovs.transmittance,
            media_aovs.in_scatter,
            media_aovs.cloud_shadow,
            media_aovs.optical_depth,
            media_diagnostics_json,
            // VERITAS: needs_scaling is rejected above, so the internal
            // texture is already at the final output dimensions.
            aov_targets.identity.map(|target| target.internal_texture),
            final_width,
            final_height,
        )
        .with_gpu_generation(self.gpu_generation.clone())
        .with_visibility_depth(visibility_depth)
        .with_building_ids(building_ids.map(|target| target.internal_texture));
        let aov_frame = if want_class_id {
            aov_frame.with_class_indices(history.map(|(source_hash, _)| source_hash))
        } else {
            aov_frame
        };

        let beauty_frame = crate::Frame::new(
            self.device.clone(),
            self.queue.clone(),
            final_texture,
            final_width,
            final_height,
            self.color_format,
        )
        .with_gpu_generation(self.gpu_generation.clone());

        Ok((beauty_frame, aov_frame))
    }

    pub(super) fn log_color_debug(
        &self,
        _params: &render_params::TerrainRenderParams,
        binding: &OverlayBinding,
    ) {
        let debug_mode = binding.uniform.params1[1] as i32;
        let albedo_mode = match binding.uniform.params1[2] as i32 {
            0 => "material",
            1 => "colormap",
            2 => "mix",
            _ => "unknown",
        };
        let blend_mode = match binding.uniform.params1[0] as i32 {
            0 => "Replace",
            1 => "Alpha",
            2 => "Multiply",
            3 => "Additive",
            _ => "unknown",
        };

        log::info!(target: "color.debug", "╔══════════════════════════════════════════════════");
        log::info!(target: "color.debug", "║ Color Configuration Debug");
        log::info!(target: "color.debug", "╠══════════════════════════════════════════════════");
        log::info!(target: "color.debug", "║ Domain: [{}, {}]", binding.uniform.params0[0],
            binding.uniform.params0[0] + 1.0 / binding.uniform.params0[1].max(1e-6));
        log::info!(target: "color.debug", "║ Overlay Strength: {}", binding.uniform.params0[2]);
        log::info!(target: "color.debug", "║ Colormap Strength: {}", binding.uniform.params1[3]);
        log::info!(target: "color.debug", "║ Albedo Mode: {}", albedo_mode);
        log::info!(target: "color.debug", "║ Blend Mode: {}", blend_mode);
        log::info!(target: "color.debug", "║ Debug Mode: {}", debug_mode);
        log::info!(target: "color.debug", "║ Gamma: {}", binding.uniform.params2[0]);
        log::info!(target: "color.debug", "║ Roughness Mult: {}", binding.uniform.params2[1]);
        log::info!(target: "color.debug", "║ Spec AA Enabled: {}", binding.uniform.params2[2]);

        if binding.lut.is_some() {
            log::info!(target: "color.debug", "╠══════════════════════════════════════════════════");
            log::info!(target: "color.debug", "║ LUT Samples:");
            log::info!(target: "color.debug", "║   t=0.0 probe ready");
            log::info!(target: "color.debug", "║   t=0.5 probe ready");
            log::info!(target: "color.debug", "║   t=1.0 probe ready");
            log::info!(target: "color.debug", "║ LUT texture bound: yes");
        } else {
            log::info!(target: "color.debug", "║ LUT texture bound: no");
        }
        log::info!(target: "color.debug", "╚══════════════════════════════════════════════════");
    }
}

fn aov_depth_load_op(preinitialized: bool) -> wgpu::LoadOp<f32> {
    select_value!(preinitialized => wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(1.0))
}

#[cfg(test)]
mod tests {
    use super::{aov_depth_load_op, ensure_aov_shading_supported};

    #[test]
    fn media_draw_loads_only_after_attachment_preinitialization() {
        assert!(matches!(aov_depth_load_op(true), wgpu::LoadOp::Load));
        match aov_depth_load_op(false) {
            wgpu::LoadOp::Clear(value) => assert_eq!(value, 1.0),
            wgpu::LoadOp::Load => panic!("an uninitialized AOV depth attachment must be cleared"),
        }
    }

    #[test]
    fn visibility_aov_is_rejected_instead_of_silently_rendering_forward() {
        ensure_aov_shading_supported("forward").expect("forward AOV must remain supported");
        let error = ensure_aov_shading_supported("visibility")
            .expect_err("visibility AOV must fail closed until it has a real resolve path");
        assert!(error
            .to_string()
            .contains("does not support shading='visibility'"));
    }
}
