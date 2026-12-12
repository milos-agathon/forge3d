use super::terrain_span_in_render_units;
use super::{OverlayTarget, ScreenRenderFlags, TerrainPbrPresentation, TerrainRenderState};
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {
    pub(super) fn build_screen_render_state(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        flags: &ScreenRenderFlags,
        frame: crate::viewer::viewer_types::FrameCamera,
    ) -> anyhow::Result<TerrainRenderState> {
        let origin_world = self.terrain.as_ref().unwrap().world_origin_xz;
        let origin = frame
            .anchor
            .to_render_f32(crate::geo::units::SceneCoord::scene(glam::DVec3::new(
                origin_world.x,
                0.0,
                origin_world.y,
            )));
        let span = terrain_span_in_render_units(self.terrain.as_ref().unwrap());
        let proj_base = frame.projection(width, height);
        let proj = if self.taa_jitter.enabled {
            crate::core::jitter::apply_jitter(
                proj_base,
                self.taa_jitter.offset.0,
                self.taa_jitter.offset.1,
                width,
                height,
            )
        } else {
            proj_base
        };
        let view_mat = frame.view();
        let view_proj = proj * view_mat;
        let eye = frame.render_eye();
        let (state, uniforms, cam_radius) = self.prepare_terrain_frame(
            encoder,
            (width, height),
            (frame, proj, view_mat, view_proj, eye),
            (origin, span),
            flags.use_pbr,
            OverlayTarget::Screen,
        )?;

        if flags.use_pbr {
            let presentation = TerrainPbrPresentation {
                lens_params: [
                    select_value!(self.canonical_media.is_some() =>
                        0.0; otherwise self.pbr_config.lens_effects.vignette_strength),
                    self.pbr_config.lens_effects.vignette_radius,
                    self.pbr_config.lens_effects.vignette_softness,
                    if self.canonical_media.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                ],
                screen_dims: [width as f32, height as f32, 1.0, cam_radius * 10.0],
                overlay_params: [
                    if self.pbr_config.overlay.enabled {
                        1.0
                    } else {
                        0.0
                    },
                    self.pbr_config.overlay.global_opacity,
                    self.overlay_stack
                        .as_ref()
                        .map_or(0.0, |stack| stack.shader_blend_mode()),
                    flag_value!(float self.pbr_config.overlay.solid),
                ],
            };
            self.prepare_frame_pbr_bind_group(uniforms, state.eye, presentation, None)?;
        }

        self.dispatch_frame_heightfield_lighting(encoder, &state);
        Ok(state)
    }
}
