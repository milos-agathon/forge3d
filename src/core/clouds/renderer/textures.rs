use crate::core::{error::error_string, gpu_types::DeviceSetup as _};
use crate::core::gpu_types::{QueueUpload as _, texture_usage, descriptor::cube_view_descriptor};
use super::*;
use crate::core::resource_tracker::tracked_single_level_texture;

impl CloudRenderer {
    pub(super) fn recreate_noise_texture(
        &mut self,
        device: &Device,
        queue: &Queue,
    ) -> Result<(), String> {
        let resolution = self.desired_noise_resolution();
        let (data, padded_row) = Self::build_noise_data(resolution);
        let texture = tracked_single_level_texture(
            device, "cloud_noise_texture",
            crate::core::texture_layout::extent_3d(resolution, resolution, resolution),
            wgpu::TextureDimension::D3, TextureFormat::R8Unorm, texture_usage::SAMPLED_UPLOAD,
        ).map_err(error_string)?;
        queue.write_image(
            &texture, &data,
            padded_row, crate::core::texture_layout::extent_3d(resolution, resolution, resolution),
        );
        self.noise_texture = Some(texture);
        self.noise_view = self
            .noise_texture
            .as_ref()
            .map(|texture| texture.default_view());
        self.noise_resolution = resolution;
        self.bind_group_textures = None;
        Ok(())
    }

    pub(super) fn recreate_shape_texture(
        &mut self,
        device: &Device,
        queue: &Queue,
    ) -> Result<(), String> {
        let size = 256;
        let (data, padded_row) = Self::build_shape_data(size);
        let texture =
            device.tracked_sampled_upload("cloud_shape_texture", [size, size], TextureFormat::R8Unorm)
        .map_err(|e| e.to_string())?;
        queue.write_image_2d(&texture, &data, padded_row, size, size);
        self.shape_texture = Some(texture);
        self.shape_view = self
            .shape_texture
            .as_ref()
            .map(|texture| texture.default_view());
        self.bind_group_textures = None;
        Ok(())
    }

    pub(super) fn recreate_default_ibl(
        &mut self,
        device: &Device,
        queue: &Queue,
    ) -> Result<(), String> {
        let padded_row = Self::align_to(4, 256);
        let mut irradiance_data = vec![0u8; padded_row as usize * 6];
        let mut prefilter_data = vec![0u8; padded_row as usize * 6];
        let irradiance_colors = [
            [0.62, 0.72, 0.92],
            [0.58, 0.68, 0.88],
            [0.70, 0.80, 0.95],
            [0.64, 0.74, 0.90],
            [0.55, 0.65, 0.85],
            [0.60, 0.70, 0.89],
        ];
        let prefilter_colors = [
            [0.80, 0.82, 0.86],
            [0.78, 0.80, 0.84],
            [0.82, 0.84, 0.88],
            [0.76, 0.78, 0.82],
            [0.74, 0.76, 0.80],
            [0.83, 0.85, 0.89],
        ];

        for (colors, data) in [
            (&irradiance_colors, &mut irradiance_data),
            (&prefilter_colors, &mut prefilter_data),
        ] {
            for (layer, color) in colors.iter().enumerate() {
                let offset = layer * padded_row as usize;
                data[offset] = Self::float_to_u8(color[0]);
                data[offset + 1] = Self::float_to_u8(color[1]);
                data[offset + 2] = Self::float_to_u8(color[2]);
                data[offset + 3] = 255;
            }
        }

        let upload_cube = |texture_label, view_label, data: &[u8]| {
            let size = crate::core::texture_layout::extent_3d(1, 1, 6);
            let texture = device.tracked_sampled_upload(
                texture_label, (size, wgpu::TextureDimension::D2), TextureFormat::Rgba8Unorm,
            ).map_err(error_string)?;
            queue.write_image(&texture, data, padded_row, size);
            let view = texture.create_view(&cube_view_descriptor(
                view_label,
                TextureFormat::Rgba8Unorm,
                Some(1),
            ));
            Ok::<_, String>((texture, view))
        };
        let (irradiance, irradiance_view) = upload_cube(
            "cloud_ibl_irradiance",
            "cloud_ibl_irradiance_view",
            &irradiance_data,
        )?;
        let (prefilter, prefilter_view) = upload_cube(
            "cloud_ibl_prefilter",
            "cloud_ibl_prefilter_view",
            &prefilter_data,
        )?;

        self.ibl_irradiance_texture = Some(irradiance);
        self.ibl_irradiance_view = Some(irradiance_view);
        self.ibl_prefilter_texture = Some(prefilter);
        self.ibl_prefilter_view = Some(prefilter_view);
        self.bind_group_ibl = None;
        Ok(())
    }
}
