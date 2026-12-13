mod effects;
mod resources;
mod scene;
mod setup;

use super::*;

pub(super) struct ScreenRenderFlags {
    pub(super) use_pbr: bool,
    pub(super) needs_taa: bool,
    pub(super) needs_dof: bool,
    pub(super) needs_post_process: bool,
    pub(super) needs_volumetrics: bool,
    pub(super) needs_canonical_media: bool,
    pub(super) needs_denoise: bool,
}

impl ViewerTerrainScene {
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
        selected_feature_id: u32,
        frame: crate::viewer::viewer_types::FrameCamera,
    ) -> bool {
        return_if!(self.terrain.is_none() => false);

        let flags = value_or!(
            self.prepare_screen_resources(width, height), flags, err => {
                if self.canonical_media.is_some() {
                    self.canonical_media_render_error =
                        Some(format!("media_prepare_failed: {err:#}"));
                }
                eprintln!("[terrain] screen resource preparation failed: {err:#}");
                return false;
            },
        );
        let state = value_or!(
            self.build_screen_render_state(encoder, width, height, &flags, frame), state, error => {
                self.canonical_media_render_error =
                    Some(format!("media_prepare_failed: {error:#}"));
                return false;
            },
        );

        let overlays = self
            .prepare_vector_overlays(OverlayTarget::Screen)
            .then_some(vector_layers::OverlayFrame {
                view_proj: state.view_proj_array,
                sun_dir: state.vo_sun_dir,
                lighting: state.vo_lighting,
                render_origin_span: state.render_origin_span,
                selected_feature_id,
            });
        self.render_screen_scene_path(
            encoder,
            view,
            &flags,
            &state,
            overlays.as_ref(),
        );
        if let Err(error) = self.apply_screen_effects(encoder, view, width, height, &flags, &state)
        {
            self.canonical_media_render_error = Some(format!("media_render_failed: {error:#}"));
            return false;
        }
        self.canonical_media_render_error = None;

        true
    }
}
