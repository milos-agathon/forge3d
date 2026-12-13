use super::*;

impl WaterSurfaceRenderer {
    pub fn render<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        return_if!(!self.is_enabled());

        render_pass.set_pipeline(&self.water_pipeline);
        bind_groups!(render_pass; 0 => &self.bind_group, 1 => &self.mask_bind_group);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}
