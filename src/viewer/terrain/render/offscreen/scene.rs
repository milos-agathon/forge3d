use super::TerrainRenderState;
#[cfg(feature = "enable-gpu-instancing")]
use crate::viewer::terrain::scene::scatter::render_scatter_batches;
use super::super::vector_layers::{self, OverlayFrame};
use super::super::{OverlayTarget, WboitAttachment};
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {

    pub(super) fn render_snapshot_scene_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        class_id_view: Option<&wgpu::TextureView>,
        state: &TerrainRenderState,
        overlays: Option<&OverlayFrame>,
    ) {
        #[cfg(feature = "enable-gpu-instancing")]
        let mut scatter_batches = std::mem::take(&mut self.scatter_batches);

        self.encode_terrain_mesh_pass(
            encoder,
            color_view,
            depth_view,
            class_id_view,
            state.use_pbr,
            "terrain_viewer.snapshot_pass",
        );

        #[cfg(feature = "enable-gpu-instancing")]
        let scatter_result = {
            let terrain = self.terrain.as_ref().unwrap();
            render_scatter_batches(
                encoder,
                color_view,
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
                color_view,
                depth_view,
                "terrain_viewer.snapshot_overlay_pass",
            ));

        #[cfg(feature = "enable-gpu-instancing")]
        self.finish_scatter_frame(scatter_batches, scatter_result, "snapshot");
    }

    pub(super) fn render_snapshot_oit_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        overlays: Option<&OverlayFrame>,
    ) {
        use crate::core::gpu_types::binding;
        let_or!(Some(overlay) = overlays.filter(|_| self.oit_enabled) => return);

        self.init_wboit_pipeline();

        let_or! {
            Some((_oit_color_tex, oit_color_view)) = self.create_wboit_target((width, height), OverlayTarget::Snapshot, WboitAttachment::Color) =>
                return,
            Some((_oit_reveal_tex, oit_reveal_view)) = self.create_wboit_target((width, height), OverlayTarget::Snapshot, WboitAttachment::Reveal) =>
                return,
        }

        overlay.accumulate(
            encoder,
            self.vector_overlay_stack.as_ref(),
            &oit_color_view,
            &oit_reveal_view,
            depth_view,
            OverlayTarget::Snapshot,
        );

        if let (Some(ref pipeline), Some(ref sampler)) = (
            self.wboit_compose_pipeline.as_ref(),
            self.wboit_sampler.as_ref(),
        ) {
            println!("[snapshot] Compositing OIT result");
            let layout = &pipeline.get_bind_group_layout(0);
            let compose_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain_viewer.snapshot_oit_compose_bind_group"),
                layout,
                entries: &[
                    binding::texture(0, &oit_color_view),
                    binding::texture(1, &oit_reveal_view),
                    binding::sampler(2, sampler),
                ],
            });

            vector_layers::compose(
                encoder,
                color_view,
                pipeline,
                &compose_bind_group,
                "terrain_viewer.snapshot_oit_compose",
            );
        }
    }
}
