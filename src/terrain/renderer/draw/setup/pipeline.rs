use crate::core::{error::OrError as _, gpu_types::{extent_2d, DeviceSetup as _}};
use super::*;
use crate::terrain::renderer::{pipeline_cache::ForwardGeometry, core::TERRAIN_DEPTH_FORMAT};
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};

pub(in crate::terrain::renderer) struct RenderTargets {
    pub(in crate::terrain::renderer) concordia:
        Option<super::super::super::interactive::ConcordiaFrame>,
    pub(in crate::terrain::renderer) internal_texture: Arc<TrackedTexture>,
    pub(in crate::terrain::renderer) internal_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) _msaa_texture: Option<Arc<TrackedTexture>>,
    pub(in crate::terrain::renderer) msaa_view: Option<wgpu::TextureView>,
    pub(in crate::terrain::renderer) _depth_texture: Arc<TrackedTexture>,
    pub(in crate::terrain::renderer) depth_view: wgpu::TextureView,
    #[cfg(feature = "enable-globe")]
    pub(in crate::terrain::renderer) orbis_coverage_texture: Option<Arc<TrackedTexture>>,
    #[cfg(feature = "enable-globe")]
    pub(in crate::terrain::renderer) orbis_coverage_view: Option<wgpu::TextureView>,
    pub(in crate::terrain::renderer) resolved_texture: Arc<TrackedTexture>,
    pub(in crate::terrain::renderer) resolved_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) out_width: u32,
    pub(in crate::terrain::renderer) out_height: u32,
    pub(in crate::terrain::renderer) internal_width: u32,
    pub(in crate::terrain::renderer) internal_height: u32,
    pub(in crate::terrain::renderer) needs_scaling: bool,
    pub(in crate::terrain::renderer) sample_count: u32,
    pub(in crate::terrain::renderer) linear_hdr: bool,
}

impl RenderTargets {
    pub(in crate::terrain::renderer) const BACKGROUND_COLOR: wgpu::Color = wgpu::Color {
        r: 0.1,
        g: 0.1,
        b: 0.15,
        a: 1.0,
    };

    pub(in crate::terrain::renderer) fn color_attachment(
        &self,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> wgpu::RenderPassColorAttachment<'_> {
        let multisampled = self.msaa_view.as_ref();
        let mut attachment = crate::core::gpu_types::color_attachment(
            multisampled.unwrap_or(&self.internal_view),
            load,
        );
        attachment.resolve_target = multisampled.map(|_| &self.internal_view);
        attachment
    }

    pub(in crate::terrain::renderer) fn terrain_color_attachment(
        &self,
        preserve_color: bool,
    ) -> wgpu::RenderPassColorAttachment<'_> {
        let load = select_value!(preserve_color =>
            wgpu::LoadOp::Load; otherwise wgpu::LoadOp::Clear(Self::BACKGROUND_COLOR));
        self.color_attachment(load)
    }
}

pub(in crate::terrain::renderer) fn terrain_internal_color_format(
    media_enabled: bool,
    legacy_format: wgpu::TextureFormat,
) -> wgpu::TextureFormat {
    select_value!(media_enabled => wgpu::TextureFormat::Rgba16Float; otherwise legacy_format)
}

impl TerrainScene {
    pub(in crate::terrain::renderer) fn prepare_frame_lighting(
        &self,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
    ) -> Result<()> {
        let override_lights = self.light_override.lock()
            .or_failure("TerrainRenderer light override mutex poisoned")?
            .clone();
        let mut light_buffer_guard = self.lock_light_buffer()?;
        light_buffer_guard.next_frame();

        let lights = if let Some(lights) = override_lights {
            lights
        } else if decoded.light.intensity > 0.0 {
            vec![Light {
                kind: LightType::Directional.as_u32(),
                intensity: decoded.light.intensity,
                range: 0.0,
                env_texture_index: 0,
                color: decoded.light.color,
                _pad1: 0.0,
                pos_ws: [0.0; 3],
                _pad2: 0.0,
                dir_ws: decoded.light.direction,
                _pad3: 0.0,
                cone_cos: [1.0, 1.0],
                area_half: [0.0, 0.0],
            }]
        } else {
            vec![Light {
                kind: LightType::Directional.as_u32(),
                intensity: 0.0,
                range: 0.0,
                env_texture_index: 0,
                color: [1.0, 1.0, 1.0],
                _pad1: 0.0,
                pos_ws: [0.0; 3],
                _pad2: 0.0,
                dir_ws: [0.0, 1.0, 0.0],
                _pad3: 0.0,
                cone_cos: [1.0, 1.0],
                area_half: [0.0, 0.0],
            }]
        };

        light_buffer_guard
            .update(self.device.as_ref(), self.queue.as_ref(), &lights)
            .map_err(|e| anyhow!("Failed to update light buffer: {}", e))?;
        Ok(())
    }

    pub(in crate::terrain::renderer) fn ensure_pipeline_sample_count(
        &self,
        effective_msaa: u32,
        needs_clipmap: bool,
        color_format: wgpu::TextureFormat,
    ) -> Result<()> {
        self.ensure_forward_pipeline(
            effective_msaa,
            needs_clipmap,
            color_format,
            crate::terrain::renderer::pipeline_cache::ForwardShader::General,
        )
    }

    pub(in crate::terrain::renderer) fn ensure_forward_pipeline(
        &self,
        effective_msaa: u32,
        needs_clipmap: bool,
        color_format: wgpu::TextureFormat,
        shader: crate::terrain::renderer::pipeline_cache::ForwardShader,
    ) -> Result<()> {
        let mut pipeline_cache = lock_scene_resource!(self, pipeline)?;
        if pipeline_cache.pipeline.is_none()
            || pipeline_cache.forward_shader != shader
            || pipeline_cache.sample_count != effective_msaa
            || pipeline_cache.color_format != color_format
        {
            let light_buffer = self.lock_light_buffer()?;
            let light = light_buffer.bind_group_layout();
            let grid = if effective_msaa == 1
                && color_format == self.color_format
                && shader == crate::terrain::renderer::pipeline_cache::ForwardShader::General
            {
                Arc::clone(self.shared_grid_pipeline(light)?)
            } else {
                Arc::new(Self::create_forward_pipeline(
                    self.device.as_ref(),
                    self.terrain_layouts(light),
                    color_format,
                    effective_msaa,
                    ForwardGeometry::Grid(shader),
                )?)
            };
            pipeline_cache.pipeline = Some(grid);
            pipeline_cache.forward_shader = shader;
            // Invalidate so the clipmap variant is rebuilt at the new sample
            // count on next use.
            pipeline_cache.clipmap_pipeline = None;
            pipeline_cache.visibility_write_pipeline = None;
            pipeline_cache.visibility_resolve_pipeline = None;
            pipeline_cache.sample_count = effective_msaa;
            pipeline_cache.color_format = color_format;
        }
        if needs_clipmap && pipeline_cache.clipmap_pipeline.is_none() {
            let light_buffer = self.lock_light_buffer()?;
            pipeline_cache.clipmap_pipeline = Some(Self::create_forward_pipeline(
                self.device.as_ref(),
                self.terrain_layouts(light_buffer.bind_group_layout()),
                color_format,
                effective_msaa,
                ForwardGeometry::Clipmap,
            )?);
        }
        #[cfg(feature = "enable-globe")]
        if needs_clipmap
            && self.orbis_capture_request.is_some()
            && lock_scene_resource!(self, orbis_coverage_pipeline)?.is_none()
        {
            let light_buffer = self.lock_light_buffer()?;
            *lock_scene_resource!(self, orbis_coverage_pipeline)? =
                Some(Self::create_orbis_coverage_pipeline(
                    self.device.as_ref(),
                    self.terrain_layouts(light_buffer.bind_group_layout()),
                    self.color_format,
                ));
        }
        if needs_clipmap
            && effective_msaa == 1
            && pipeline_cache.visibility_write_pipeline.is_none()
        {
            reject_if! {
                !self
                    .device
                    .features()
                    .contains(wgpu::Features::SHADER_PRIMITIVE_INDEX) => anyhow!(
                    "terrain visibility rendering requires unavailable SHADER_PRIMITIVE_INDEX"
                ),
            }
            let light_buffer = self.lock_light_buffer()?;
            pipeline_cache.visibility_write_pipeline =
                Some(Self::create_clipmap_visibility_write_pipeline(
                    self.device.as_ref(),
                    &self.bind_group_layout,
                ));
            pipeline_cache.visibility_resolve_pipeline =
                Some(Self::create_clipmap_visibility_resolve_pipeline(
                    self.device.as_ref(),
                    self.terrain_layouts(light_buffer.bind_group_layout()),
                    &self.visibility_resolve_bind_group_layout,
                    color_format,
                ));
        }
        Ok(())
    }

    pub(in crate::terrain::renderer) fn create_render_targets(
        &self,
        params: &crate::terrain::render_params::TerrainRenderParams,
        requested_msaa: u32,
        effective_msaa: u32,
    ) -> Result<RenderTargets> {
        self.create_render_targets_for_format(
            params,
            requested_msaa,
            effective_msaa,
            self.color_format,
        )
    }

    pub(in crate::terrain::renderer) fn create_render_targets_for_format(
        &self,
        params: &crate::terrain::render_params::TerrainRenderParams,
        requested_msaa: u32,
        effective_msaa: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<RenderTargets> {
        let (out_width, out_height) = params.size_px;
        let render_scale = params.render_scale.clamp(0.25, 4.0);
        let internal_width = ((out_width as f32 * render_scale).round().max(1.0)) as u32;
        let internal_height = ((out_height as f32 * render_scale).round().max(1.0)) as u32;
        let needs_scaling = internal_width != out_width || internal_height != out_height;

        let internal_texture = Arc::new(self.device.as_ref().tracked_sampled_target_transfer(
            "terrain.internal.render_target", [internal_width, internal_height], color_format,
        )?);
        let internal_view = internal_texture.default_view();

        let msaa_texture = option_if!(
            effective_msaa > 1 => Arc::new(tracked_create_texture(
                self.device.as_ref(),
                &wgpu::TextureDescriptor {
                    label: Some("terrain.msaa.render_target"),
                    size: extent_2d(internal_width, internal_height),
                    mip_level_count: 1,
                    sample_count: effective_msaa,
                    dimension: wgpu::TextureDimension::D2,
                    format: color_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                },
            )?),
        );
        let msaa_view = msaa_texture
            .as_ref()
            .map(|texture| texture.default_view());

        let depth_texture = Arc::new(tracked_create_texture(
            self.device.as_ref(),
            &wgpu::TextureDescriptor {
                label: Some("terrain.depth.render_target"),
                size: extent_2d(internal_width, internal_height),
                mip_level_count: 1,
                sample_count: effective_msaa,
                dimension: wgpu::TextureDimension::D2,
                format: TERRAIN_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | if effective_msaa == 1 {
                        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC
                    } else {
                        wgpu::TextureUsages::empty()
                    },
                view_formats: &[],
            },
        )?);
        let depth_view = depth_texture.default_view();

        #[cfg(feature = "enable-globe")]
        let orbis_coverage_texture = if self.orbis_capture_request.is_some() {
            anyhow::ensure!(
                effective_msaa == 1,
                "ORBIS coverage capture requires one sample"
            );
            Some(Arc::new(self.device.as_ref().tracked_readback_target(
                "orbis.metric.terrain_coverage",
                [internal_width, internal_height], wgpu::TextureFormat::R8Unorm,
            )?))
        } else {
            None
        };
        #[cfg(feature = "enable-globe")]
        let orbis_coverage_view = orbis_coverage_texture
            .as_ref()
            .map(|texture| texture.default_view());

        let resolved_texture = if needs_scaling {
            Arc::new(self.device.as_ref().tracked_sampled_target_transfer(
                "terrain.output.resolved", [out_width, out_height], color_format,
            )?)
        } else {
            internal_texture.clone()
        };
        let resolved_view = resolved_texture.default_view();

        let color_attachment_sample_count = select_value!(effective_msaa > 1 =>
            effective_msaa; otherwise 1);
        let resolve_sample_count = if effective_msaa > 1 { Some(1) } else { None };

        log_msaa_debug(
            &self.adapter,
            color_format,
            Some(TERRAIN_DEPTH_FORMAT),
            requested_msaa,
            effective_msaa,
            color_attachment_sample_count,
            resolve_sample_count,
            Some(effective_msaa),
            effective_msaa,
        );

        let invariants = MsaaInvariants {
            effective_msaa,
            pipeline_sample_count: effective_msaa,
            color_attachment_sample_count,
            has_resolve_target: effective_msaa > 1,
            resolve_sample_count,
            depth_sample_count: Some(effective_msaa),
            readback_sample_count: 1,
        };
        assert_msaa_invariants(&invariants, color_format)?;

        Ok(RenderTargets {
            concordia: None,
            internal_texture,
            internal_view,
            _msaa_texture: msaa_texture,
            msaa_view,
            _depth_texture: depth_texture,
            depth_view,
            #[cfg(feature = "enable-globe")]
            orbis_coverage_texture,
            #[cfg(feature = "enable-globe")]
            orbis_coverage_view,
            resolved_texture,
            resolved_view,
            out_width,
            out_height,
            internal_width,
            internal_height,
            needs_scaling,
            sample_count: effective_msaa,
            linear_hdr: false,
        })
    }

    pub(in crate::terrain::renderer) fn create_realtime_media_render_targets(
        &self,
        params: &crate::terrain::render_params::TerrainRenderParams,
    ) -> Result<RenderTargets> {
        reject_if! {
            params.msaa_samples.max(1) != 1 => anyhow!(
                "realtime media requires msaa_samples=1 so authoritative depth can be sampled"
            ),
            (params.render_scale - 1.0).abs() > f32::EPSILON => anyhow!(
                "realtime media requires render_scale=1.0 until HDR presentation resampling is available"
            ),
        }
        let mut targets =
            self.create_render_targets_for_format(params, 1, 1, wgpu::TextureFormat::Rgba16Float)?;
        let resolved_texture = Arc::new(self.device.as_ref().tracked_storage_target_transfer(
            "nephele.media.output.single_tonemap",
            [targets.out_width, targets.out_height], self.color_format,
        )?);
        targets.resolved_view =
            resolved_texture.default_view();
        targets.resolved_texture = resolved_texture;
        targets.linear_hdr = true;
        Ok(targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_media_preserves_legacy_renderer_format_and_presentation_route() {
        assert_eq!(
            terrain_internal_color_format(false, wgpu::TextureFormat::Rgba8Unorm),
            wgpu::TextureFormat::Rgba8Unorm
        );
        assert_eq!(FogUniforms::disabled().media_params[0], 0.0);
    }
}
