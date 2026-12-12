use crate::core::gpu_types::{texture_usage, DeviceSetup as _, QueueUpload as _};
use super::*;
use std::sync::Arc;

use crate::core::resource_tracker::{tracked_texture_2d, TrackedTexture};

// ---------- Colormaps ----------

pub struct ColormapLUT {
    pub texture: Arc<TrackedTexture>,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub format: wgpu::TextureFormat,
    /// Authored bytes identify radiance changes without reading the GPU image.
    pub(crate) content_hash: [u8; 32],
    #[cfg(feature = "extension-module")]
    pub(crate) categorical: Option<crate::terrain::categorical_raster::CategoricalRaster>,
}

impl ColormapLUT {
    /// Display-sRGB raster cells; textureLoad in the terrain shader avoids
    /// interpolating categorical classes or nodata across cell boundaries.
    pub fn new_raster_rgba(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use crate::core::gpu_types::extent_2d;
        let limits = device.limits();
        reject_if!(width == 0
            || height == 0
            || width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
            || u64::from(width) * u64::from(height) * 4 != data.len() as u64 =>
            "raster RGBA dimensions/bytes exceed the device texture contract".into());
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = extent_2d(width, height);
        let texture = device.tracked_sampled_upload(
            "terrain.thematic_rgba", (size, wgpu::TextureDimension::D2), format,
        )?;
        queue.write_image(&texture, data, width * 4, size);
        Ok(Self::from_raster_texture(
            device,
            Arc::new(texture),
            <sha2::Sha256 as sha2::Digest>::digest(data).into(),
        ))
    }

    pub(crate) fn from_raster_texture(
        device: &wgpu::Device,
        texture: Arc<TrackedTexture>,
        content_hash: [u8; 32],
    ) -> Self {
        use crate::core::gpu_types::descriptor;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            ..Default::default()
        });
        let sampler = device.create_sampler(&descriptor::labeled_sampler("terrain.thematic_nearest"));
        Self {
            texture,
            view,
            sampler,
            format,
            content_hash,
            #[cfg(feature = "extension-module")]
            categorical: None,
        }
    }

    pub fn new_single_palette(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: &wgpu::Adapter,
        data: &[u8],
        srgb: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        reject_if!(data.len() != 256 * 4 =>
            format!("Invalid colormap data length: expected 1024 bytes, got {}", data.len()).into());

        // With `srgb`, same runtime format selection as `ColormapLUT::new`:
        // stop colors are authored in sRGB, so sample them through an Srgb
        // texture view when the adapter allows it, otherwise CPU-linearize
        // into a Unorm texture. Without it (the default), keep the legacy
        // bit-exact behavior — sRGB bytes uploaded straight into a Unorm
        // texture, i.e. display-space values lit as linear — because the
        // existing visual goldens pin that output; flipping the default is a
        // major-release decision.
        let (preferred, _) = Self::palette_format(adapter);
        let format = select_value!(srgb => preferred; otherwise wgpu::TextureFormat::Rgba8Unorm);
        let upload = select_value!(srgb && format == wgpu::TextureFormat::Rgba8Unorm =>
            to_linear_u8_rgba(data); otherwise data.to_vec());
        let texture = Self::palette_texture(device, "colormap1d-lut", 1, format)?;
        Ok(Self::upload_palette(
            device,
            queue,
            texture,
            "colormap1d-lut-sampler",
            &upload,
            data,
        ))
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: &wgpu::Adapter,
        which: ColormapType,
    ) -> Result<(Self, &'static str), Box<dyn std::error::Error>> {
        let name = match which {
            ColormapType::Viridis => "viridis",
            ColormapType::Magma => "magma",
            ColormapType::Terrain => "terrain",
        };

        let (format, format_name) = Self::palette_format(adapter);
        let palette = Self::decode_palette(name, format)?;
        let texture = Self::palette_texture(device, "colormap-lut", 1, format)?;
        Ok((
            Self::upload_palette(
                device,
                queue,
                texture,
                "colormap-lut-sampler",
                &palette,
                &palette,
            ),
            format_name,
        ))
    }

    /// Create a multi-palette LUT supporting runtime palette selection
    /// Creates a 256xN texture where N is the number of palettes
    pub fn new_multi_palette(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: &wgpu::Adapter,
        palette_names: &[&str],
    ) -> Result<(Self, &'static str), Box<dyn std::error::Error>> {
        reject_if!(palette_names.is_empty() => "At least one palette must be specified".into());

        let (format, format_name) = Self::palette_format(adapter);
        let height = palette_names.len() as u32;
        // Reserve the texture before decoding the palette names.
        let texture = Self::palette_texture(device, "colormap-lut-multi", height, format)?;

        // Create combined palette data
        let mut combined_data = Vec::with_capacity(256 * height as usize * 4);

        for &palette_name in palette_names {
            let _palette_type = map_name_to_type(palette_name)?;

            let palette_data = Self::decode_palette(palette_name, format)?;
            reject_if!(palette_data.len() != 256 * 4 =>
                format!(
                    "Invalid palette size for {}: expected 1024 bytes, got {}",
                    palette_name,
                    palette_data.len()
                )
                .into());

            combined_data.extend_from_slice(&palette_data);
        }

        Ok((
            Self::upload_palette(
                device,
                queue,
                texture,
                "colormap-lut-multi-sampler",
                &combined_data,
                &combined_data,
            ),
            format_name,
        ))
    }

    /// Get the number of palette rows in this LUT
    pub fn palette_count(&self) -> u32 {
        self.texture.height()
    }

    fn palette_format(adapter: &wgpu::Adapter) -> (wgpu::TextureFormat, &'static str) {
        let force_unorm = std::env::var_os("VF_FORCE_LUT_UNORM").is_some();
        let srgb_ok = adapter
            .get_texture_format_features(wgpu::TextureFormat::Rgba8UnormSrgb)
            .allowed_usages
            .contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        select_value! {
            !force_unorm && srgb_ok => (wgpu::TextureFormat::Rgba8UnormSrgb, "Rgba8UnormSrgb");
            otherwise (wgpu::TextureFormat::Rgba8Unorm, "Rgba8Unorm"),
        }
    }

    fn decode_palette(name: &str, format: wgpu::TextureFormat) -> Result<Vec<u8>, std::io::Error> {
        let bytes = decode_png_rgba8(name)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(select_value!(format == wgpu::TextureFormat::Rgba8UnormSrgb =>
            bytes; otherwise to_linear_u8_rgba(&bytes)))
    }

    #[track_caller]
    fn palette_texture(
        device: &wgpu::Device,
        label: &str,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<TrackedTexture, crate::core::error::RenderError> {
        tracked_texture_2d(device, label, 256, height, format, texture_usage::SAMPLED_UPLOAD)
    }

    fn upload_palette(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: TrackedTexture,
        sampler_label: &str,
        rgba: &[u8],
        hash_source: &[u8],
    ) -> Self {
        let format = texture.format();
        queue.write_texture(
            texture.as_image_copy(),
            rgba,
            crate::core::gpu_types::descriptor::nonzero_image_data_layout(
                256 * 4,
                texture.height(),
            ),
            texture.size(),
        );
        let view = texture.default_view();
        let sampler = device.deterministic_sampler(
            sampler_label, wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest,
        );
        Self {
            texture: Arc::new(texture),
            view,
            sampler,
            format,
            content_hash: <sha2::Sha256 as sha2::Digest>::digest(hash_source).into(),
            #[cfg(feature = "extension-module")]
            categorical: None,
        }
    }
}
