use super::OverlayTarget;
use crate::core::gpu_types::{draw_fullscreen, color_attachment, depth_attachment, RenderPassExt as _};
use crate::viewer::terrain::vector_overlay::{RenderLayerParams, VectorOverlayStack};
use wgpu::{CommandEncoder, LoadOp, TextureView};

pub(super) struct OverlayFrame {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 3],
    pub lighting: [f32; 4],
    pub render_origin_span: [f32; 4],
    pub selected_feature_id: u32,
}

impl OverlayFrame {
    fn layer(&self, layer_index: usize) -> RenderLayerParams {
        RenderLayerParams {
            layer_index,
            view_proj: self.view_proj,
            sun_dir: self.sun_dir,
            lighting: self.lighting,
            render_origin_span: self.render_origin_span,
            selected_feature_id: self.selected_feature_id,
            highlight_color: [1.0, 0.8, 0.0, 0.5],
        }
    }

    pub(super) fn draw(
        &self,
        encoder: &mut CommandEncoder,
        stack: Option<&VectorOverlayStack>,
        target: &TextureView,
        depth_view: &TextureView,
        label: &str,
    ) {
        let Some(stack) = stack else { return };
        return_if!(!stack.pipelines_ready() || stack.bind_group.is_none());
        let mut pass = encoder.render_pass(
            label,
            &[Some(color_attachment(target, LoadOp::Load))],
            Some(depth_attachment(depth_view, LoadOp::Load)),
        );
        for i in 0..stack.visible_layer_count() {
            stack.render_layer_with_highlight(&mut pass, self.layer(i));
        }
    }

    pub(super) fn accumulate(
        &self,
        encoder: &mut CommandEncoder,
        stack: Option<&VectorOverlayStack>,
        color_view: &TextureView,
        reveal_view: &TextureView,
        depth_view: &TextureView,
        target: OverlayTarget,
    ) {
        let label = match target {
            OverlayTarget::Screen => "terrain_viewer.wboit.accumulation_pass",
            OverlayTarget::Snapshot => "terrain_viewer.snapshot_oit_accumulation",
        };
        let mut pass = encoder.render_pass(
            label,
            &[
                Some(color_attachment(color_view, LoadOp::Clear(wgpu::Color::TRANSPARENT))),
                Some(color_attachment(
                    reveal_view,
                    LoadOp::Clear(wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                )),
            ],
            Some(depth_attachment(depth_view, LoadOp::Load)),
        );
        if let Some(stack) = stack {
            if stack.oit_pipelines_ready() && stack.bind_group.is_some() {
                for i in 0..stack.visible_layer_count() {
                    stack.render_layer_oit(&mut pass, self.layer(i));
                }
            } else if matches!(target, OverlayTarget::Snapshot) {
                println!(
                    "[snapshot] OIT skip: pipelines_ready={} bind_group={}",
                    stack.oit_pipelines_ready(),
                    stack.bind_group.is_some()
                );
            }
        }
    }
}

pub(super) fn compose(
    encoder: &mut CommandEncoder,
    target: &TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    label: &str,
) {
    let mut pass = encoder.color_pass(label, &[Some(color_attachment(target, LoadOp::Load))]);
    draw_fullscreen(&mut pass, pipeline, bind_group);
}
