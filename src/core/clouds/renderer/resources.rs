use crate::core::{error::OrError as _, gpu_types::DeviceSetup as _};
use super::*;
use crate::core::gpu_types::binding;
use wgpu::IndexFormat;

impl CloudRenderer {
    pub fn ensure_resources(&mut self, device: &Device, queue: &Queue) -> Result<(), String> {
        let desired_resolution = self.desired_noise_resolution();
        apply_if! {
            self.noise_view.is_none() || self.noise_resolution != desired_resolution =>
                self.recreate_noise_texture(device, queue)?,
            self.shape_view.is_none() => self.recreate_shape_texture(device, queue)?,
            self.ibl_irradiance_view.is_none() || self.ibl_prefilter_view.is_none() =>
                self.recreate_default_ibl(device, queue)?,
        }

        if self.bind_group_textures.is_none() {
            let noise_view = self.noise_view.as_ref().or_string_error("Noise texture missing")?;
            let shape_view = self.shape_view.as_ref().or_string_error("Shape texture missing")?;

            self.bind_group_textures = Some(binding::group!(
                device, "cloud_bind_group_textures", &self.bind_group_layout_textures;
                texture 0 => noise_view,
                sampler 1 => &self.cloud_sampler,
                texture 2 => shape_view,
                sampler 3 => &self.shape_sampler,
            ));
        }

        if self.bind_group_ibl.is_none() {
            let irradiance_view = self.ibl_irradiance_view.as_ref()
                .or_string_error("IBL irradiance view missing")?;
            let prefilter_view = self.ibl_prefilter_view.as_ref()
                .or_string_error("IBL prefilter view missing")?;

            self.bind_group_ibl = Some(binding::group!(
                device, "cloud_bind_group_ibl", &self.bind_group_layout_ibl;
                texture 0 => irradiance_view,
                sampler 1 => &self.ibl_sampler,
                texture 2 => prefilter_view,
                sampler 3 => &self.ibl_sampler,
            ));
        }

        Ok(())
    }

    pub fn prepare_frame(&mut self, device: &Device, queue: &Queue) -> Result<(), String> {
        self.ensure_resources(device, queue)
    }

    pub(super) fn desired_noise_resolution(&self) -> u32 {
        self.params.quality.noise_resolution().min(128)
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        return_if!(!self.enabled);
        let_or! {
            Some(ref textures_bg) = self.bind_group_textures => return,
            Some(ref ibl_bg) = self.bind_group_ibl => return,
        }

        pass.set_pipeline(&self.cloud_pipeline);
        bind_groups!(pass; 0 => &self.bind_group_uniforms, 1 => textures_bg, 2 => ibl_bg);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}
