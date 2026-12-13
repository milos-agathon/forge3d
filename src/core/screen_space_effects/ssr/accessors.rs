use crate::core::gpu_types::DeviceSetup as _;
use super::*;

impl SsrRenderer {
    pub fn history_allocation_id(&self) -> u64 {
        self.history.texture.ledger_id()
    }
    field_getters! {
        pub fn get_output(&self) -> &TextureView = &filtered.view;

        pub fn output_texture(&self) -> &Texture = &filtered.texture;
    }

    pub fn set_scene_color_view(&mut self, view: TextureView) {
        self.scene_color_override = Some(view);
    }

    pub(crate) fn clear_scene_color_override(&mut self) {
        self.scene_color_override = None;
    }

    pub fn update_settings(&mut self, queue: &Queue, settings: SsrSettings) {
        self.settings = settings;
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&self.settings));
    }

    pub fn update_camera(&mut self, queue: &Queue, camera: &CameraParams) {
        queue.write_buffer(&self.buffers.camera_buffer, 0, bytemuck::bytes_of(camera));
    }

    /// Invalidate temporal provenance without allocating or replacing any GPU
    /// resource. The next execute binds current SSR as its own history.
    pub(crate) fn invalidate_history(&mut self) {
        self.history_state.invalidate();
    }

    pub fn history_valid(&self) -> bool {
        self.history_state.is_valid()
    }

    field_getters! {
        pub fn spec_view(&self) -> &TextureView = &specular.view;

        pub fn final_view(&self) -> &TextureView = &ssr_final_view;

        pub fn hit_data_view(&self) -> &TextureView = &hit.view;

        pub fn hit_data_texture(&self) -> &Texture = &hit.texture;

        pub fn composite_view(&self) -> &TextureView = &composited.view;
    }

    pub fn timings_ms(&self) -> (f32, f32, f32) {
        field_values!(tuple self; last_trace_ms, last_shade_ms, last_fallback_ms)
    }

    pub fn get_settings(&self) -> SsrSettings {
        self.settings
    }

    pub fn set_environment(&mut self, _env_view: &TextureView, _env_sampler: &Sampler) {
        // Deprecated in favor of set_environment_texture; kept for API-compat.
    }

    pub fn set_environment_texture(&mut self, device: &Device, env_texture: &Texture) {
        log::debug!("[SSR] Updating environment texture");
        let view = env_texture.create_view(&TextureViewDescriptor {
            label: Some("p5.ssr.env.view"),
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        });
        self.env_view = view;
        self.env_sampler = device.linear_sampler("gi.env.cube.sampler", wgpu::FilterMode::Linear);
    }
}
