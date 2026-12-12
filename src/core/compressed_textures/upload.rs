use wgpu::{
    Device, Queue, Texture, TextureAspect, TextureDimension, TextureUsages,
};

use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};
use crate::core::texture_format::global_format_registry;

use crate::core::texture_layout::{resident_2d_size, resident_size, TransferLayout};

use super::compression::{estimate_psnr, estimate_quality_score};
use super::{CompressedImage, CompressionStats};

impl CompressedImage {
    /// Create GPU texture from compressed image
    pub fn decode_to_gpu(
        &self,
        device: &Device,
        queue: &Queue,
        label: Option<&str>,
    ) -> Result<TrackedTexture, String> {
        use crate::core::gpu_types::extent_2d;
        // The tracked wrapper performs registry + ledger accounting itself, so
        // the previous manual budget check and `track_texture_allocation` call
        // are gone (they would double-count).
        let texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::mip_chain(
                label, extent_2d(self.width, self.height),
                self.mip_levels, self.format,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            ),
        )
        .map_err(|e| e.to_string())?;

        self.upload_to_texture(&texture, queue)?;
        Ok(texture)
    }

    /// Upload compressed data to existing texture
    pub fn upload_to_texture(&self, texture: &Texture, queue: &Queue) -> Result<(), String> {
        use crate::core::gpu_types::extent_2d;
        global_format_registry()
            .get_format_info(self.format)
            .ok_or_else(|| format!("Unknown format: {:?}", self.format))?;
        let layout = TransferLayout::queue_write(
            self.format,
            TextureAspect::All,
            extent_2d(self.width, self.height),
        )
        .map_err(str::to_string)?;

        queue.write_texture(
            texture.as_image_copy(),
            &self.data,
            layout.image_data_layout(),
            extent_2d(self.width, self.height),
        );

        apply_if!(self.mip_levels > 1 => self.upload_mip_levels(texture, queue)?);

        Ok(())
    }

    /// Calculate GPU memory size
    pub fn calculate_gpu_size(&self) -> u64 {
        use crate::core::gpu_types::extent_2d;
        resident_size(
            self.format,
            extent_2d(self.width, self.height),
            TextureDimension::D2,
            self.mip_levels,
            1,
        )
    }

    /// Get compression statistics
    pub fn get_compression_stats(&self) -> CompressionStats {
        let uncompressed_size =
            resident_2d_size(self.width, self.height, wgpu::TextureFormat::Rgba8Unorm);
        let compressed_size = self.data.len() as u64;
        let compression_ratio = uncompressed_size as f32 / compressed_size as f32;

        CompressionStats {
            uncompressed_size,
            compressed_size,
            compression_ratio,
            compression_time_ms: 0.0,
            quality_score: estimate_quality_score(self.format),
            psnr_db: estimate_psnr(self.format),
        }
    }

    fn upload_mip_levels(&self, _texture: &Texture, _queue: &Queue) -> Result<(), String> {
        crate::core::degradation::record_degradation(
            "not_implemented",
            "compressed_textures.mip_generation",
            "Compressed mipmap generation is not implemented; mip levels above 0 cannot be populated",
        );
        Err("Compressed mipmap generation not implemented".to_string())
    }
}
