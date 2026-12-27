use crate::core::error::OrError as _;
use crate::core::gpu_types::{texture_usage, DeviceSetup as _, descriptor::labeled_view_descriptor};
use crate::terrain::renderer::height_ao::{pass_label, HeightfieldOutput, HeightfieldPass};
use super::*;
use crate::core::resource_tracker::tracked_texture_2d;

impl TerrainScene {
    pub(in crate::terrain::renderer) fn ensure_reflection_texture_size(
        &self,
        width: u32,
        height: u32,
        enabled: bool,
    ) -> Result<bool> {
        let (target_width, target_height) = if enabled {
            ((width / 2).max(1), (height / 2).max(1))
        } else {
            (1, 1)
        };

        let mut size = self.water_reflection_size.lock()
            .or_failure("water_reflection_size mutex poisoned")?;

        return_if!(size.0 == target_width && size.1 == target_height => Ok(false));

        log::info!(
            target: "terrain.water_reflection",
            "P4: Recreating reflection textures: {}x{} -> {}x{} (frame {}x{}, enabled={enabled})",
            size.0, size.1, target_width, target_height, width, height
        );

        let new_texture = self.device.tracked_sampled_target(
            "terrain.water_reflection.texture", [target_width, target_height], self.color_format,
        )?;
        let new_view = new_texture.default_view();

        let new_depth_texture = self.device.tracked_attachment(
            "terrain.water_reflection.depth",
            [target_width, target_height], wgpu::TextureFormat::Depth32Float,
        )?;
        let new_depth_view = new_depth_texture.default_view();

        let mut tex = self.water_reflection_texture.lock()
            .or_failure("water_reflection_texture mutex poisoned")?;
        let mut view = lock_scene_resource!(self, water_reflection_view)?;
        let mut depth_tex = self.water_reflection_depth_texture.lock()
            .or_failure("water_reflection_depth_texture mutex poisoned")?;
        let mut depth_view = lock_scene_resource!(self, water_reflection_depth_view)?;

        *tex = new_texture;
        *view = new_view;
        *depth_tex = new_depth_texture;
        *depth_view = new_depth_view;
        *size = (target_width, target_height);

        Ok(true)
    }

    pub(in crate::terrain::renderer) fn ensure_height_ao_texture_size(
        &self,
        width: u32,
        height: u32,
        resolution_scale: f32,
    ) -> Result<bool> {
        let target_width = ((width as f32 * resolution_scale) as u32).max(1);
        let target_height = ((height as f32 * resolution_scale) as u32).max(1);

        self.height_ao_output.resize(
            &self.device,
            HeightfieldPass::AmbientOcclusion,
            (target_width, target_height),
            (width, height),
            resolution_scale,
        )
    }

    pub(in crate::terrain::renderer) fn ensure_sun_vis_texture_size(
        &self,
        width: u32,
        height: u32,
        resolution_scale: f32,
    ) -> Result<bool> {
        let target_width = ((width as f32 * resolution_scale) as u32).max(1);
        let target_height = ((height as f32 * resolution_scale) as u32).max(1);

        self.sun_vis_output.resize(
            &self.device,
            HeightfieldPass::SunVisibility,
            (target_width, target_height),
            (width, height),
            resolution_scale,
        )
    }
}

impl HeightfieldOutput {
    #[track_caller]
    fn resize(
        &self,
        device: &wgpu::Device,
        pass: HeightfieldPass,
        target: (u32, u32),
        source: (u32, u32),
        scale: f32,
    ) -> Result<bool> {
        let mut size = lock_resource(&self.size, pass_label!(pass, "", "_size mutex poisoned"))?;
        return_if!(*size == target => Ok(false));

        let (usage, description) = match pass {
            HeightfieldPass::AmbientOcclusion => (texture_usage::SAMPLED_STORAGE_READBACK, "height AO"),
            HeightfieldPass::SunVisibility => (texture_usage::SAMPLED_STORAGE, "sun visibility"),
        };
        log::info!(
            target: pass_label!(pass, "terrain.", ""),
            "Recreating {} texture: {}x{} -> {}x{} (scale={:.2} of {}x{})",
            description, size.0, size.1, target.0, target.1, scale, source.0, source.1
        );
        let new_texture = tracked_texture_2d(
            device,
            pass_label!(pass, "terrain.", ".texture"),
            target.0,
            target.1,
            wgpu::TextureFormat::R32Float,
            usage,
        )?;
        let view = |label| new_texture.create_view(&labeled_view_descriptor(label));
        let new_storage = view(pass_label!(pass, "terrain.", ".storage_view"));
        let new_sample = view(pass_label!(pass, "terrain.", ".sample_view"));

        let mut texture = lock_resource(&self.texture, pass_label!(pass, "", "_texture mutex poisoned"))?;
        let mut storage = lock_resource(
            &self.storage_view,
            pass_label!(pass, "", "_storage_view mutex poisoned"),
        )?;
        let mut sample =
            lock_resource(&self.sample_view, pass_label!(pass, "", "_sample_view mutex poisoned"))?;
        *texture = Some(new_texture);
        *storage = Some(new_storage);
        *sample = Some(new_sample);
        *size = target;
        Ok(true)
    }
}
