use super::*;

impl SsgiRenderer {
    field_getters! {
        pub fn get_output(&self) -> &TextureView = &targets.filtered.view;

        pub fn get_output_view(&self) -> &TextureView = &targets.filtered.view;

        pub fn get_upscaled_view(&self) -> &TextureView = &targets.upscaled.view;
    }

    /// Get display-ready output (upscaled if running half-res)
    pub fn get_output_for_display(&self) -> &TextureView {
        select_value!(self.half_res =>
            &self.targets.upscaled.view; otherwise &self.targets.filtered.view)
    }

    pub fn timings_ms(&self) -> (f32, f32, f32, f32) {
        field_values!(tuple self; last_trace_ms, last_shade_ms, last_temporal_ms, last_upsample_ms)
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    field_getters! {
        pub fn is_half_res(&self) -> bool = half_res;

        pub fn hit_texture(&self) -> &Texture = &targets.hit.texture;

        pub fn filtered_texture(&self) -> &Texture = &targets.filtered.texture;

        pub fn history_texture(&self) -> &Texture = &targets.history.texture;
    }

    pub fn history_allocation_id(&self) -> u64 {
        self.targets.history.texture.ledger_id()
    }

    field_getters! {
        pub fn upscaled_texture(&self) -> &Texture = &targets.upscaled.texture;

        pub fn get_composited(&self) -> &TextureView = &targets.composited.view;
    }

    pub fn set_composite_intensity(&mut self, queue: &Queue, intensity: f32) {
        let params: [f32; 4] = [intensity, 0.0, 0.0, 0.0];
        queue.write_buffer(&self.buffers.composite_uniform, 0, bytemuck::cast_slice(&params));
    }

    pub fn reset_history(&mut self) {
        self.invalidate_history();
        self.scene_history_ready = false;
        self.scene_history_index = 0;
    }

    pub fn history_valid(&self) -> bool {
        self.history_valid
    }

    pub(crate) fn invalidate_history(&mut self) {
        self.history_valid = false;
    }
}
