// src/viewer/terrain/render.rs
// Terrain rendering for the interactive viewer

use crate::core::{error::OrError as _, gpu_types::{QueueUpload as _, DeviceSetup as _}};
use super::scene::ViewerTerrainScene;
use crate::lighting::shadow::ShadowTechnique;
use crate::shadows::CsmUniforms;
use wgpu::TextureFormat;

/// Shader for accumulating frames (additive blend)
const ACCUMULATE_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    out.position = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 1.0 - y);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(input_tex, samp, in.uv);
}
"#;

/// Terrain uniforms for the simple terrain shader
#[repr(C, align(16))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TerrainUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub terrain_params: [f32; 4],
    pub lighting: [f32; 4],
    pub background: [f32; 4],
    pub water_color: [f32; 4],
    pub render_origin_xz: [f32; 2],
    pub render_span_xz: [f32; 2],
}

impl TerrainUniforms {
    fn new(
        terrain: &super::scene::ViewerTerrainData,
        view_proj: glam::Mat4,
        sun_dir: glam::Vec3,
        terrain_params: [f32; 4],
        render_origin_span: [f32; 4],
    ) -> Self {
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            terrain_params,
            lighting: field_values!(terrain; sun_intensity, ambient, shadow_intensity, water_level),
            background: crate::util::with_w(terrain.background_color, 0.0),
            water_color: crate::util::with_w(terrain.water_color, 0.0),
            render_origin_xz: [render_origin_span[0], render_origin_span[1]],
            render_span_xz: [render_origin_span[2], render_origin_span[3]],
        }
    }
}

/// Shadow pass uniforms for depth-only terrain rendering (per cascade)
/// Must match ShadowPassUniforms in terrain_shadow_depth.wgsl exactly (128 bytes)
#[repr(C, align(16))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowPassUniforms {
    pub light_view_proj: [[f32; 4]; 4], // 64 bytes
    pub terrain_params: [f32; 4],       // 16 bytes: spacing, height_exag, height_min, height_max
    pub grid_params: [f32; 4],          // 16 bytes: grid_resolution, _pad, _pad, _pad
    pub height_curve: [f32; 4],         // 16 bytes: mode, strength, power, _pad
    pub render_origin_xz: [f32; 2],     // offset 112
    pub render_span_xz: [f32; 2],       // offset 120
}

/// Extended uniforms for PBR terrain shader
#[repr(C, align(16))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TerrainPbrUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub terrain_params: [f32; 4],
    pub lighting: [f32; 4],
    pub background: [f32; 4],
    pub water_color: [f32; 4],
    pub pbr_params: [f32; 4], // exposure, normal_strength, ibl_intensity, overlay_preserve_colors
    pub ibl_params: [f32; 4], // use_hdri (>0.5), specular_max_mip, sin_theta, cos_theta
    pub camera_pos: [f32; 4], // camera world position
    pub lens_params: [f32; 4], // vignette_strength, vignette_radius, vignette_softness, _
    pub screen_dims: [f32; 4], // width, height, media near, media far
    pub overlay_params: [f32; 4], // enabled, opacity, blend operation (add 3 for linear premultiplied), solid
    pub render_origin_xz: [f32; 2],
    pub render_span_xz: [f32; 2],
    pub categorical_extent: [f32; 4],
    pub categorical_dimensions: [u32; 2],
    pub categorical_opacity: f32,
    pub categorical_enabled: f32,
}

const _: [(); 160] = [(); std::mem::size_of::<TerrainUniforms>()];
const _: [(); 16] = [(); std::mem::align_of::<TerrainUniforms>()];
const _: [(); 144] = [(); std::mem::offset_of!(TerrainUniforms, render_origin_xz)];
const _: [(); 152] = [(); std::mem::offset_of!(TerrainUniforms, render_span_xz)];
const _: [(); 128] = [(); std::mem::size_of::<ShadowPassUniforms>()];
const _: [(); 16] = [(); std::mem::align_of::<ShadowPassUniforms>()];
const _: [(); 112] = [(); std::mem::offset_of!(ShadowPassUniforms, render_origin_xz)];
const _: [(); 120] = [(); std::mem::offset_of!(ShadowPassUniforms, render_span_xz)];
const _: [(); 288] = [(); std::mem::size_of::<TerrainPbrUniforms>()];
const _: [(); 16] = [(); std::mem::align_of::<TerrainPbrUniforms>()];
const _: [(); 240] = [(); std::mem::offset_of!(TerrainPbrUniforms, render_origin_xz)];
const _: [(); 248] = [(); std::mem::offset_of!(TerrainPbrUniforms, render_span_xz)];
const _: [(); 256] = [(); std::mem::offset_of!(TerrainPbrUniforms, categorical_extent)];
const _: [(); 272] = [(); std::mem::offset_of!(TerrainPbrUniforms, categorical_dimensions)];
const _: [(); 280] = [(); std::mem::offset_of!(TerrainPbrUniforms, categorical_opacity)];
const _: [(); 284] = [(); std::mem::offset_of!(TerrainPbrUniforms, categorical_enabled)];

#[cfg(test)]
mod terrain_uniform_abi_tests {
    use super::{ShadowPassUniforms, TerrainPbrUniforms, TerrainUniforms};

    #[test]
    fn append_only_uniform_sizes_and_offsets_match_the_m06_contract() {
        assert_eq!(std::mem::size_of::<TerrainUniforms>(), 160);
        assert_eq!(std::mem::align_of::<TerrainUniforms>(), 16);
        assert_eq!(std::mem::offset_of!(TerrainUniforms, render_origin_xz), 144);
        assert_eq!(std::mem::offset_of!(TerrainUniforms, render_span_xz), 152);

        assert_eq!(std::mem::size_of::<ShadowPassUniforms>(), 128);
        assert_eq!(std::mem::align_of::<ShadowPassUniforms>(), 16);
        assert_eq!(
            std::mem::offset_of!(ShadowPassUniforms, render_origin_xz),
            112
        );
        assert_eq!(
            std::mem::offset_of!(ShadowPassUniforms, render_span_xz),
            120
        );

        assert_eq!(std::mem::size_of::<TerrainPbrUniforms>(), 288);
        assert_eq!(std::mem::align_of::<TerrainPbrUniforms>(), 16);
        assert_eq!(
            std::mem::offset_of!(TerrainPbrUniforms, render_origin_xz),
            240
        );
        assert_eq!(
            std::mem::offset_of!(TerrainPbrUniforms, render_span_xz),
            248
        );
    }
}

impl ViewerTerrainScene {
    /// Canonical media always consumes and produces linear HDR. Legacy viewer
    /// paths keep their established output format.
    pub(super) fn scene_color_format(&self) -> wgpu::TextureFormat {
        select_value!(self.canonical_media.is_some() =>
            wgpu::TextureFormat::Rgba16Float; otherwise self.surface_format)
    }

    pub(super) fn scene_color_format_for(&self, output_format: TextureFormat) -> TextureFormat {
        select_value!(self.canonical_media.is_some() =>
            wgpu::TextureFormat::Rgba16Float; otherwise output_format)
    }

    pub(super) fn ensure_depth(&mut self, width: u32, height: u32) -> anyhow::Result<()> {
        if self.depth_size != (width, height) {
            let tex = self.device.tracked_sampled_readback_target(
                "terrain_viewer.depth", [width, height], wgpu::TextureFormat::Depth32Float,
            )?;
            // Create depth view with explicit DepthOnly aspect for sampling
            self.depth_view = Some(tex.create_view(&crate::core::gpu_types::descriptor::depth_view(
                "terrain_viewer.depth_view",
            )));
            self.depth_texture = Some(tex);
            self.depth_size = (width, height);
        }
        Ok(())
    }
}

pub(super) enum OverlayTarget {
    Screen,
    Snapshot,
}

impl OverlayTarget {
    fn log_prefix(&self) -> &'static str {
        match self {
            Self::Screen => "[render]",
            Self::Snapshot => "[snapshot]",
        }
    }
}

pub(super) enum WboitAttachment {
    Color,
    Reveal,
}

impl ViewerTerrainScene {
    #[track_caller]
    pub(super) fn create_wboit_target(
        &self,
        (width, height): (u32, u32),
        target: OverlayTarget,
        attachment: WboitAttachment,
    ) -> Option<(
        crate::core::resource_tracker::TrackedTexture,
        wgpu::TextureView,
    )> {
        let (color_label, reveal_label, log, stage, fallback) = match target {
            OverlayTarget::Screen => (
                "terrain_viewer.wboit.color_accum",
                "terrain_viewer.wboit.reveal_accum",
                "[terrain_scene] failed to allocate WBOIT",
                "viewer.wboit",
                "weighted OIT disabled; transparent overlays may composite incorrectly",
            ),
            OverlayTarget::Snapshot => (
                "terrain_viewer.snapshot_oit_color",
                "terrain_viewer.snapshot_oit_reveal",
                "[terrain] failed to allocate snapshot OIT",
                "viewer.snapshot_wboit",
                "snapshot OIT targets unavailable; transparent overlays may composite incorrectly",
            ),
        };
        let (label, format, component) = match attachment {
            WboitAttachment::Color => (color_label, wgpu::TextureFormat::Rgba16Float, "color"),
            WboitAttachment::Reveal => (reveal_label, wgpu::TextureFormat::R16Float, "reveal"),
        };
        match self.device.tracked_sampled_target(label, [width, height], format) {
            Ok(texture) => {
                let view = texture.default_view();
                Some((texture, view))
            }
            Err(error) => {
                eprintln!("{log} {component} texture: {error}");
                crate::core::degradation::record_degradation(
                    "allocation_fallback",
                    stage,
                    fallback,
                );
                None
            }
        }
    }
}


fn terrain_span_in_render_units(terrain: &super::scene::ViewerTerrainData) -> glam::Vec3 {
    let span = terrain.world_span_xz;
    crate::camera::Anchor::offset_to_render(crate::geo::units::SceneOffset::scene(
        glam::DVec3::new(span.x, 0.0, span.y),
    ))
}

fn terrain_sun_direction(azimuth_deg: f32, elevation_deg: f32) -> glam::Vec3 {
    let azimuth = azimuth_deg.to_radians();
    let elevation = elevation_deg.to_radians();
    glam::Vec3::new(
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
        elevation.cos() * azimuth.cos(),
    )
    .normalize()
}

struct TerrainPbrPresentation {
    lens_params: [f32; 4],
    screen_dims: [f32; 4],
    overlay_params: [f32; 4],
}

impl ViewerTerrainScene {
    fn prepare_terrain_frame_pipelines(
        &mut self,
        format: wgpu::TextureFormat,
        require_pbr: bool,
        target: OverlayTarget,
    ) -> anyhow::Result<bool> {
        let needs_pbr = self.pbr_config.enabled || require_pbr;
        let prefix = target.log_prefix();
        if needs_pbr && self.pbr_pipeline.is_none() {
            if let Err(e) = self.init_pbr_pipeline(format) {
                reject_if!(require_pbr => e);
                eprintln!("{prefix} Failed to initialize PBR pipeline: {}", e);
            }
        }

        if self.pbr_config.enabled
            && (self.pbr_config.height_ao.enabled || self.pbr_config.sun_visibility.enabled)
        {
            if let Err(e) = self.init_heightfield_compute_pipelines() {
                eprintln!("{prefix} Failed to initialize heightfield compute pipelines: {e}");
            }
        }

        Ok(needs_pbr && self.pbr_pipeline.is_some())
    }

    fn prepare_terrain_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        (frame, proj, view_mat, view_proj, eye): (
            crate::viewer::viewer_types::FrameCamera,
            glam::Mat4,
            glam::Mat4,
            glam::Mat4,
            glam::Vec3,
        ),
        (origin, span): (glam::Vec3, glam::Vec3),
        use_pbr: bool,
        target: OverlayTarget,
    ) -> anyhow::Result<(TerrainRenderState, TerrainUniforms, f32)> {
        let on_screen = matches!(target, OverlayTarget::Screen);
        let terrain = self.terrain.as_ref().unwrap();
        let (shader_z_scale, h_range, domain) =
            (terrain.z_scale, terrain.height_range(), terrain.domain);
        let camera_target = on_screen.then(|| terrain.camera_target());
        let render_origin_span = [origin.x, origin.z, span.x, span.z];
        let terrain_width = span.x;
        let sun_dir = terrain_sun_direction(terrain.sun_azimuth_deg, terrain.sun_elevation_deg);

        let needs_shadows = use_pbr || self.canonical_media.is_some();
        apply_if!(needs_shadows =>
            self.prepare_terrain_shadows(
                encoder,
                target.log_prefix(),
                (view_mat, proj),
                (frame.near, frame.far),
                -sun_dir,
                render_origin_span,
            ));

        if let Some(target) = camera_target {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                println!(
                    "[render] terrain_params: min_h={:.1}, h_range={:.1}, width={:.1}, z_scale={:.2}",
                    domain.0, h_range, terrain_width, shader_z_scale
                );
                let max_y = h_range * shader_z_scale;
                println!("[render] Expected Y range: 0 to {:.1}", max_y);
                println!(
                    "[render] Camera target: ({:.1}, {:.1}, {:.1})",
                    target.x, target.y, target.z
                );
            });
        }

        let terrain = self.terrain.as_ref().unwrap();
        let (min_height, height_range) = select_value!(on_screen =>
            (terrain.domain.0, terrain.height_range()); otherwise (domain.0, h_range));
        let viewport = (width, height);
        let terrain_params = [min_height, height_range, terrain_width, shader_z_scale];
        let uniforms =
            TerrainUniforms::new(terrain, view_proj, sun_dir, terrain_params, render_origin_span);
        self.queue.write_value(&terrain.uniform_buffer, &uniforms);
        let vo_lighting = [
            terrain.sun_intensity,
            terrain.ambient,
            terrain.shadow_intensity,
            terrain_width,
        ];
        let cam_radius = terrain.cam_radius;
        let (media_near, media_far) =
            self.canonical_media_clip(eye, render_origin_span, shader_z_scale);
        self.prepare_canonical_media_frame(
            viewport,
            eye,
            view_proj,
            media_near,
            media_far,
            sun_dir,
            render_origin_span,
            shader_z_scale,
        )?;

        if use_pbr {
            if let Err(e) = self.ensure_terrain_ibl_resources() {
                eprintln!("[terrain] IBL resource preparation failed: {e}");
            }
        }

        let state = TerrainRenderState {
            viewport: (width, height),
            use_pbr,
            view_mat,
            proj,
            view_proj,
            view_proj_array: view_proj.to_cols_array_2d(),
            sun_dir,
            eye,
            render_origin_span,
            h_range,
            shader_z_scale,
            near: frame.near,
            far: frame.far,
            vo_sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z],
            vo_lighting,
        };
        Ok((state, uniforms, cam_radius))
    }

    fn prepare_terrain_shadows(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        log_prefix: &str,
        (view, projection): (glam::Mat4, glam::Mat4),
        depth_range: (f32, f32),
        light_direction: glam::Vec3,
        render_origin_span: [f32; 4],
    ) {
        if self.shadow_pipeline.is_none() {
            match self.init_shadow_depth_pipeline() {
                Ok(()) => self.update_shadow_bind_groups(),
                Err(error) => eprintln!("{log_prefix} Failed to initialize shadow pipeline: {error}"),
            }
        }
        if self.shadow_pipeline.is_some() {
            self.render_shadow_passes(
                encoder,
                view,
                projection,
                depth_range,
                light_direction,
                render_origin_span,
            );
        } else {
            eprintln!(
                "{log_prefix} Skipping shadow passes: pipeline={}",
                self.shadow_pipeline.is_some()
            );
        }
    }

    fn prepare_frame_pbr_bind_group(
        &mut self,
        uniforms: TerrainUniforms,
        eye: glam::Vec3,
        presentation: TerrainPbrPresentation,
        snapshot_requires_pbr: Option<bool>,
    ) -> anyhow::Result<()> {
        let pbr_uniforms = self.terrain_pbr_uniforms(uniforms, eye, presentation);
        if snapshot_requires_pbr.is_some() {
            eprintln!(
                "[DEBUG render_to_texture] overlay_params: enabled={}, opacity={}, blend={}, solid={}",
                pbr_uniforms.overlay_params[0],
                pbr_uniforms.overlay_params[1],
                pbr_uniforms.overlay_params[2],
                pbr_uniforms.overlay_params[3]
            );
        }
        if let Err(e) = self.prepare_pbr_bind_group_internal(&pbr_uniforms) {
            reject_if!(snapshot_requires_pbr.unwrap_or_else(|| {
                self.canonical_media.is_some() || self.categorical_overlay_visible()
            }) => e);
            eprintln!("[terrain] PBR bind group preparation failed: {e}");
        }
        Ok(())
    }

    fn dispatch_frame_heightfield_lighting(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        state: &TerrainRenderState,
    ) {
        self.dispatch_heightfield_compute(
            encoder,
            [state.render_origin_span[2], state.render_origin_span[3]],
            state.sun_dir,
        );
    }

    fn terrain_pbr_uniforms(
        &self,
        uniforms: TerrainUniforms,
        eye: glam::Vec3,
        presentation: TerrainPbrPresentation,
    ) -> TerrainPbrUniforms {
        record_fields! { TerrainPbrUniforms;
            (from uniforms; view_proj, sun_dir, terrain_params, lighting, background, water_color)
            (fields
                pbr_params: [
                    self.pbr_config.exposure,
                    self.pbr_config.normal_strength,
                    self.pbr_config.ibl_intensity,
                    flag_value!(float self.pbr_config.overlay.preserve_colors),
                ],
                ibl_params: self.terrain_ibl_uniform_params(),
                camera_pos: [eye.x, eye.y, eye.z, 1.0],
            )
            (from presentation; lens_params, screen_dims, overlay_params)
            (from uniforms; render_origin_xz, render_span_xz)
            (fields
                categorical_extent: [0.0; 4],
                categorical_dimensions: [0; 2],
            )
            (value 0.0; categorical_opacity, categorical_enabled)
        }
    }
}

pub(super) struct TerrainRenderState {
    pub(super) viewport: (u32, u32),
    pub(super) use_pbr: bool,
    pub(super) view_mat: glam::Mat4,
    pub(super) proj: glam::Mat4,
    pub(super) view_proj: glam::Mat4,
    pub(super) sun_dir: glam::Vec3,
    pub(super) eye: glam::Vec3,
    pub(super) render_origin_span: [f32; 4],
    pub(super) h_range: f32,
    pub(super) shader_z_scale: f32,
    /// Clip planes of the frame camera (depth linearisation in effects).
    pub(super) near: f32,
    pub(super) far: f32,
    pub(super) view_proj_array: [[f32; 4]; 4],
    pub(super) vo_sun_dir: [f32; 3],
    pub(super) vo_lighting: [f32; 4],
}

impl ViewerTerrainScene {
    fn take_viewer_media_pass(
        &mut self,
        viewport: (u32, u32),
        medium: crate::media::Medium,
    ) -> crate::core::error::RenderResult<crate::terrain::realtime_media::ViewerMediaPass> {
        self.canonical_media_pass.take().map_or_else(
            || {
                crate::terrain::realtime_media::ViewerMediaPass::new(
                    self.device.as_ref(),
                    self.queue.as_ref(),
                    viewport,
                    medium,
                    self.canonical_media_version,
                    self.canonical_media_options,
                )
            },
            Ok,
        )
    }

    fn prepare_viewer_media_trace(
        &self,
        pass: &mut crate::terrain::realtime_media::ViewerMediaPass,
        terrain: &super::scene::ViewerTerrainData,
        viewport: (u32, u32),
        [origin_x, origin_z, span_x, span_z]: [f32; 4],
        z_scale: f32,
    ) -> crate::core::error::RenderResult<()> {
        pass.prepare_viewer_terrain_trace(
            self.device.as_ref(),
            self.queue.as_ref(),
            self.adapter.as_ref(),
            viewport,
            &terrain.heightmap,
            terrain.dimensions,
            [origin_x, origin_z],
            [span_x, span_z],
            terrain.domain.0,
            terrain.height_range(),
            z_scale,
            terrain.revision,
        )
    }

    fn encode_viewer_media(
        &self,
        pass: &mut crate::terrain::realtime_media::ViewerMediaPass,
        encoder: &mut wgpu::CommandEncoder,
        state: &TerrainRenderState,
        snapshot_depth: Option<(&wgpu::Texture, &wgpu::TextureView)>,
        input_color: &wgpu::TextureView,
    ) -> anyhow::Result<wgpu::TextureView> {
        let (near, far) =
            self.canonical_media_clip(state.eye, state.render_origin_span, state.shader_z_scale);
        let terrain = self.terrain.as_ref().or_failure("canonical media requires loaded terrain")?;
        let (depth_texture, depth_view) = if let Some(depth) = snapshot_depth {
            depth
        } else {
            (
                self.depth_texture.as_deref()
                    .or_failure("canonical media depth texture is unavailable")?,
                self.depth_view.as_ref().or_failure("canonical media depth view is unavailable")?,
            )
        };
        let csm = self.csm_renderer.as_ref()
            .or_failure("canonical media shadow resources are unavailable")?;
        self.prepare_viewer_media_trace(
            pass,
            terrain,
            state.viewport,
            state.render_origin_span,
            state.shader_z_scale,
        )?;
        Ok(pass.encode(
            self.device.as_ref(),
            self.queue.as_ref(),
            self.adapter.as_ref(),
            encoder,
            state.viewport,
            state.eye,
            state.view_mat,
            state.proj,
            near,
            far,
            state.sun_dir,
            [terrain.sun_intensity; 3],
            terrain.revision,
            depth_texture,
            depth_view,
            input_color,
            csm,
        )?)
    }
}

mod helpers;

fn report_snapshot_target<T>(
    allocation: crate::core::error::RenderResult<T>,
    target: &str,
    stage: &str,
    fallback: &str,
) -> crate::core::error::RenderResult<T> {
    allocation.inspect_err(|error| {
        eprintln!("[terrain] failed to allocate {target}: {error}");
        crate::core::degradation::record_degradation("allocation_fallback", stage, fallback);
    })
}

mod motion_blur;
mod offscreen;
mod screen;
mod shadow;
mod vector_layers;
