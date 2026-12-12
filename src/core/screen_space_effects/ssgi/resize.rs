use super::*;

pub(crate) struct PreparedSsgiTargets {
    width: u32,
    height: u32,
    textures: constructor::ViewportTextures,
}

impl SsgiRenderer {
    #[cfg(all(test, windows))]
    pub(crate) fn viewport_textures(&self) -> Vec<&crate::core::resource_tracker::TrackedTexture> {
        vec![
            &self.targets.hit.texture,
            &self.targets.radiance.texture,
            &self.targets.history.texture,
            &self.targets.filtered.texture,
            &self.targets.upscaled.texture,
            &self.targets.composited.texture,
            &self.targets.scene_history[0].texture,
            &self.targets.scene_history[1].texture,
        ]
    }

    pub(crate) fn prepare_resize(
        &self,
        device: &Device,
        width: u32,
        height: u32,
        material_format: TextureFormat,
    ) -> RenderResult<PreparedSsgiTargets> {
        Ok(PreparedSsgiTargets {
            width,
            height,
            textures: constructor::resources::create_viewport_textures(
                device,
                width,
                height,
                material_format,
                self.half_res,
            )?,
        })
    }

    pub(crate) fn install_resize(&mut self, prepared: PreparedSsgiTargets, queue: &Queue) {
        self.targets = prepared.textures;
        assign_fields!(self; from prepared => width, height);
        let (width, height) = trace_size(self.width, self.height, self.half_res);
        self.settings.inv_resolution = [1.0 / width as f32, 1.0 / height as f32];
        self.update_settings(queue, self.settings);
        self.reset_history();
    }
}
