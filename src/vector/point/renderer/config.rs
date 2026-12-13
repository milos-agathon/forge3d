use super::*;
use crate::core::{resource_tracker::tracked_sampled_texel, error::RenderResult};
use wgpu::{Device, Queue};

impl PointRenderer {
    pub fn set_debug_flags(&mut self, debug_flags: DebugFlags) {
        self.debug_flags = debug_flags;
    }

    pub fn get_debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    pub fn set_texture_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: Option<TextureAtlas>,
    ) -> Result<(), crate::core::error::RenderError> {
        self.texture_atlas = atlas;
        self.recreate_bind_group(device, queue)
    }

    fn recreate_bind_group(&mut self, device: &Device, queue: &Queue) -> RenderResult<()> {
        use crate::core::gpu_types::binding;
        static DEFAULT_TEXTURE: std::sync::OnceLock<(wgpu::TextureView, wgpu::Sampler)> =
            std::sync::OnceLock::new();
        let (texture_view, sampler) = if let Some(atlas) = &self.texture_atlas {
            (&atlas.view, &atlas.sampler)
        } else {
            if DEFAULT_TEXTURE.get().is_none() {
                let texture = tracked_sampled_texel(
                    device,
                    queue,
                    "vf.Vector.Point.DefaultTexture",
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    &[255, 255, 255, 255],
                )?;

                let _ = DEFAULT_TEXTURE.set((
                    texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    device.create_sampler(&wgpu::SamplerDescriptor::default()),
                ));
            }
            let (view, sampler) = DEFAULT_TEXTURE.get().unwrap();
            (view, sampler)
        };

        self.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vf.Vector.Point.BindGroup"),
            layout: &self.bind_group_layout,
            entries: &binding::buffer_texture_sampler(&self.uniform_buffer, texture_view, sampler),
        });
        Ok(())
    }

    pub fn get_texture_atlas(&self) -> Option<&TextureAtlas> {
        self.texture_atlas.as_ref()
    }

    pub fn set_clip_w_scaling(&mut self, enabled: bool) {
        self.enable_clip_w_scaling = enabled;
    }

    pub fn set_depth_range(&mut self, near: f32, far: f32) {
        self.depth_range = (near, far);
    }

    pub fn is_clip_w_scaling_enabled(&self) -> bool {
        self.enable_clip_w_scaling
    }

    field_setters! {
        pub fn set_shape_mode(&mut self, mode: u32) => shape_mode;

        pub fn set_lod_threshold(&mut self, threshold: f32) => lod_threshold;
    }

    pub fn layer() -> Layer {
        Layer::Points
    }
}
