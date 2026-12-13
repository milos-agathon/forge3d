//! External image import types and configuration.

settings_with_defaults! {
    /// Configuration for external image import operations.
    #[derive(Debug, Clone)]
    pub struct ImageImportConfig {
        /// Target texture format (always RGBA8UnormSrgb for WebGPU parity).
        pub target_format: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb,
        /// Texture usage flags.
        pub usage: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        /// Whether to generate mipmaps.
        pub generate_mipmaps: bool = false,
        /// Texture label for debugging.
        pub label: Option<String> = None,
        /// Maximum allowed texture dimension (for safety).
        pub max_dimension: u32 = 8192,
        /// Whether to premultiply alpha.
        pub premultiply_alpha: bool = false,
    }
}

/// Information about an imported texture.
#[derive(Debug)]
pub struct ImportedTextureInfo {
    /// The created WGPU texture (tracked in the global allocation ledger).
    pub texture: crate::core::resource_tracker::TrackedTexture,
    /// Texture view for binding.
    pub view: wgpu::TextureView,
    /// Original image dimensions.
    pub width: u32,
    pub height: u32,
    /// Detected source format.
    pub source_format: ImageSourceFormat,
    /// Final texture format.
    pub texture_format: wgpu::TextureFormat,
    /// Size in bytes.
    pub size_bytes: u64,
}

/// Detected source image format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSourceFormat {
    /// PNG with RGBA channels.
    PngRgba,
    /// PNG with RGB channels (converted to RGBA).
    PngRgb,
    /// PNG grayscale (converted to RGBA).
    PngGrayscale,
    /// JPEG RGB (converted to RGBA).
    JpegRgb,
}

impl ImageSourceFormat {
    enum_properties! {
        [PngRgba, PngRgb, PngGrayscale, JpegRgb];
        /// Get human-readable format name.
        pub fn name(self) -> &'static str = ["PNG RGBA", "PNG RGB", "PNG Grayscale", "JPEG RGB"];
        /// Get number of channels in source format.
        pub fn channels(self) -> u32 = [4, 3, 1, 3];
    }
}
