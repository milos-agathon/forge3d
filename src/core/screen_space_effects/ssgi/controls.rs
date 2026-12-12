use crate::core::gpu_types::DeviceSetup as _;
use super::*;

impl SsgiRenderer {
    pub fn set_seed(&mut self, queue: &Queue, seed: u32) {
        self.frame_index = seed;
        self.settings.frame_index = self.frame_index;
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&self.settings));
    }

    pub fn update_settings(&mut self, queue: &Queue, settings: SsgiSettings) {
        self.settings = settings;
        self.settings.use_half_res = if self.half_res { 1 } else { 0 };
        self.settings.frame_index = self.frame_index;
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&self.settings));
    }

    pub fn update_camera(&mut self, queue: &Queue, camera: &CameraParams) {
        queue.write_buffer(&self.buffers.camera_buffer, 0, bytemuck::bytes_of(camera));
    }

    pub fn get_settings(&self) -> SsgiSettings {
        self.settings
    }

    pub fn set_environment(&mut self, _env_view: &TextureView, _env_sampler: &Sampler) {
        // Deprecated in favor of set_environment_texture; kept for API-compat.
    }

    pub fn set_environment_texture(&mut self, device: &Device, env_texture: &Texture) {
        // Create a cube view from the provided texture
        let view = env_texture.create_view(&TextureViewDescriptor {
            label: Some("gi.env.cube.view"),
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        });
        self.env_view = view;
        // Create a linear sampler suitable for sampling the environment
        self.env_sampler = device.linear_sampler("gi.env.cube.sampler", wgpu::FilterMode::Linear);
    }

    pub fn advance_frame(&mut self, queue: &Queue) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.settings.frame_index = self.frame_index;
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&self.settings));
    }

    pub fn set_half_res(&mut self, device: &Device, queue: &Queue, on: bool) -> RenderResult<()> {
        self.half_res = on;
        let size = trace_size(self.width, self.height, on);
        let (w, h) = size;

        // Recreate output and temporal textures at new resolution
        self.targets.hit = TraceTarget::Hit.allocate(device, size)?;
        self.targets.radiance = TraceTarget::Radiance.allocate(device, size)?;
        self.targets.history = TraceTarget::History.allocate(device, size)?;
        self.targets.filtered = TraceTarget::Filtered.allocate(device, size)?;

        // Update inv_resolution in settings
        self.settings.inv_resolution = [1.0 / w as f32, 1.0 / h as f32];
        self.settings.use_half_res = if on { 1 } else { 0 };
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&self.settings));
        Ok(())
    }
}

impl SsgiRenderer {
    pub(crate) fn set_scene_color_view(&mut self, view: TextureView) {
        self.scene_color_override = Some(view);
    }
    pub(crate) fn clear_scene_color_override(&mut self) {
        self.scene_color_override = None;
    }
}
