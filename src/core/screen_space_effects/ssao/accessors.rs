use super::*;

impl SsaoRenderer {
    field_getters! {
        pub fn get_output(&self) -> &TextureView = &targets.blurred.view;

        pub fn get_raw_ao_view(&self) -> &TextureView = &targets.raw.view;

        pub fn get_tmp_ao_view(&self) -> &TextureView = &targets.temporary.view;

        pub fn get_resolved_ao_view(&self) -> &TextureView = &targets.resolved.view;

        pub fn get_composited(&self) -> &TextureView = &targets.composited.view;
    }

    pub fn set_composite_multiplier(&mut self, queue: &Queue, mul: f32) {
        let params: [f32; 4] = [1.0, mul.clamp(0.0, 1.0), 0.0, 0.0];
        queue.write_buffer(&self.buffers.comp_uniform, 0, bytemuck::cast_slice(&params));
    }

    pub fn set_blur_enabled(&mut self, on: bool) {
        apply_if!(all self.blur_enabled != on; self.blur_enabled = on, self.invalidate_history());
    }

    pub fn set_temporal_enabled(&mut self, on: bool) {
        if self.temporal_enabled != on {
            self.temporal_enabled = on;
            self.invalidate_history();
        }
    }

    field_getters! {
        pub fn blur_enabled(&self) -> bool = blur_enabled;

        pub fn raw_ao_texture(&self) -> &Texture = &targets.raw.texture;

        pub fn blurred_ao_texture(&self) -> &Texture = &targets.blurred.texture;

        pub fn resolved_ao_texture(&self) -> &Texture = &targets.resolved.texture;

        pub fn composited_texture(&self) -> &Texture = &targets.composited.texture;
    }

    pub fn timings_ms(&self) -> (f32, f32, f32) {
        (self.last_ao_ms, self.last_blur_ms, self.last_temporal_ms)
    }
}
