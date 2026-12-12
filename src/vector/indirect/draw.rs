use super::IndirectRenderer;
use wgpu::RenderPass;

impl IndirectRenderer {
    pub fn draw_indirect<'pass>(&'pass self, render_pass: &mut RenderPass<'pass>, draw_count: u32) {
        apply_if!(draw_count > 0 => render_pass.draw_indirect(&self.draw_commands_buffer, 0))
    }
}
