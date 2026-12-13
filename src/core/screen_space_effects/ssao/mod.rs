use super::settings::SsaoTemporalParamsUniform;
use super::*;

mod accessors;
mod constructor;
mod passes;
mod pipelines;
mod resources;
mod runtime;
mod temporal;

pub use constructor::SsaoRenderer;

pub(crate) struct PreparedSsaoTargets {
    width: u32,
    height: u32,
    textures: resources::SsaoViewportTextures,
}

impl SsaoRenderer {
    #[cfg(all(test, windows))]
    pub(crate) fn viewport_textures(&self) -> Vec<&crate::core::resource_tracker::TrackedTexture> {
        vec![
            &self.targets.raw.texture,
            &self.targets.blurred.texture,
            &self.targets.history.texture,
            &self.targets.resolved.texture,
            &self.targets.temporary.texture,
            &self.targets.composited.texture,
        ]
    }

    pub(crate) fn prepare_resize(
        &self,
        device: &Device,
        width: u32,
        height: u32,
    ) -> RenderResult<PreparedSsaoTargets> {
        Ok(PreparedSsaoTargets {
            width,
            height,
            textures: resources::create_viewport_textures(device, width, height)?,
        })
    }

    pub(crate) fn install_resize(&mut self, prepared: PreparedSsaoTargets, queue: &Queue) {
        self.targets = prepared.textures;
        self.settings.proj_scale *= prepared.height as f32 / self.height as f32;
        assign_fields!(self; from prepared => width, height);
        self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / self.height as f32];
        self.update_settings(queue, self.settings);
        self.invalidate_history();
    }
}
