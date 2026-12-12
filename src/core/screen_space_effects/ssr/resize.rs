use super::*;

pub(crate) struct PreparedSsrTargets {
    width: u32,
    height: u32,
    textures: constructor::ViewportTextures,
}

impl SsrRenderer {
    #[cfg(all(test, windows))]
    pub(crate) fn viewport_textures(&self) -> Vec<&crate::core::resource_tracker::TrackedTexture> {
        vec![
            &self.specular.texture,
            &self._ssr_final_texture,
            &self.history.texture,
            &self.filtered.texture,
            &self.hit.texture,
            &self.composited.texture,
        ]
    }

    pub(crate) fn prepare_resize(
        &self,
        device: &Device,
        width: u32,
        height: u32,
    ) -> RenderResult<PreparedSsrTargets> {
        Ok(PreparedSsrTargets {
            width,
            height,
            textures: constructor::resources::create_viewport_textures(device, width, height)?,
        })
    }

    pub(crate) fn install_resize(&mut self, prepared: PreparedSsrTargets, queue: &Queue) {
        let textures = prepared.textures;
        assign_fields!(self; from textures => specular, ssr_final_view, history, filtered, hit, composited);
        self._ssr_final_texture = textures.ssr_final_texture;
        assign_fields!(self; from prepared => width, height);
        self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / self.height as f32];
        self.update_settings(queue, self.settings);
        self.scene_color_override = None;
        self.invalidate_history();
    }
}
