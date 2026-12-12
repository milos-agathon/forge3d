use super::{ScreenRenderFlags, TerrainRenderState};
#[cfg(feature = "enable-gpu-instancing")]
use crate::viewer::terrain::scene::scatter::render_scatter_batches;
use super::super::vector_layers::{self, OverlayFrame};
use super::super::OverlayTarget;
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {
    pub(super) fn render_screen_scene_path(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        flags: &ScreenRenderFlags,
        state: &TerrainRenderState,
        overlays: Option<&OverlayFrame>,
    ) {
        let render_target: &wgpu::TextureView = select_value! {
            flags.needs_denoise => self.denoise_pass.as_ref().unwrap().view_a.as_ref().unwrap(),
            flags.needs_taa || flags.needs_volumetrics || flags.needs_canonical_media =>
                self.post_process
                    .as_ref()
                    .unwrap()
                    .intermediate_view
                    .as_ref()
                    .unwrap(),
            flags.needs_dof => self.dof_pass.as_ref().unwrap().input_view.as_ref().unwrap(),
            flags.needs_post_process => self.post_process
                .as_ref()
                .unwrap()
                .intermediate_view
                .as_ref()
                .unwrap();
            otherwise view,
        };
        let depth_view = self.depth_view.as_ref().unwrap();
        #[cfg(feature = "enable-gpu-instancing")]
        let mut scatter_batches = std::mem::take(&mut self.scatter_batches);

        self.encode_terrain_mesh_pass(
            encoder,
            render_target,
            depth_view,
            None,
            flags.use_pbr,
            "terrain_viewer.render_pass",
        );

        #[cfg(feature = "enable-gpu-instancing")]
        let scatter_result = {
            let terrain = self.terrain.as_ref().unwrap();
            render_scatter_batches(
                encoder,
                render_target,
                depth_view,
                &mut scatter_batches,
                state,
                terrain,
                self.scatter_elapsed_time,
                self.device.as_ref(),
                self.queue.as_ref(),
                &mut self.scatter_renderer,
                &self.scatter_hlod_instance_buffer,
            )
        };

        apply_if!(let Some(overlay) = overlays.filter(|_| !self.oit_enabled) =>
            overlay.draw(
                encoder,
                self.vector_overlay_stack.as_ref(),
                render_target,
                depth_view,
                "terrain_viewer.overlay_pass",
            ));

        if let Some(overlay) = overlays.filter(|_| self.oit_enabled) {
            apply_if!(let (Some(color_view), Some(reveal_view)) = (
                self.wboit_color_view.as_ref(),
                self.wboit_reveal_view.as_ref(),
            ) => overlay.accumulate(
                encoder,
                self.vector_overlay_stack.as_ref(),
                color_view,
                reveal_view,
                depth_view,
                OverlayTarget::Screen,
            ));

            apply_if!(let (Some(pipeline), Some(bind_group)) = (
                self.wboit_compose_pipeline.as_ref(),
                self.wboit_compose_bind_group.as_ref(),
            ) => vector_layers::compose(
                encoder,
                render_target,
                pipeline,
                bind_group,
                "terrain_viewer.wboit.compose_pass",
            ));

            static OIT_LOG_ONCE: std::sync::Once = std::sync::Once::new();
            OIT_LOG_ONCE.call_once(|| {
                println!("[render] WBOIT active: mode={}", self.oit_mode);
            });
        }

        if flags.needs_taa {
            let color_view = self
                .post_process
                .as_ref()
                .and_then(|pp| pp.intermediate_view.as_ref());
            let velocity_view = self.taa_velocity_view.as_ref();
            if let (Some(color_view), Some(velocity_view), Some(taa)) =
                (color_view, velocity_view, self.taa_renderer.as_mut())
            {
                taa.update_settings(
                    &self.queue,
                    self.taa_jitter.offset_array(),
                    self.taa_jitter.index,
                );
                taa.execute(
                    &self.device,
                    encoder,
                    &self.queue,
                    color_view,
                    velocity_view,
                    velocity_view,
                );
                self.taa_jitter.advance();
            }
        }

        #[cfg(feature = "enable-gpu-instancing")]
        self.finish_scatter_frame(scatter_batches, scatter_result, "screen");
    }
}
