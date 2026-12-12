//! AOV (Arbitrary Output Variables) support for path tracing
//!
//! This module defines the AOV types, formats, and utilities for rendering
//! multiple output channels from the GPU path tracer.
//! RELEVANT FILES: src/shaders/pt_kernel.wgsl, src/path_tracing/compute.rs, python/forge3d/path_tracing.py

use crate::core::{error::RenderResult, resource_tracker::{tracked_create_texture, TrackedTexture}};
use std::collections::HashMap;
use wgpu::{Device, Texture, TextureDimension, TextureFormat, TextureUsages};

macro_rules! path_tracing_outputs {
    ($($(#[$doc:meta])* $kind:ident = $slot:literal => $name:literal, $format:ident;)+) => {
        /// AOV (Arbitrary Output Variable) types supported by the path tracer
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum AovKind { $($(#[$doc])* $kind = $slot,)+ }

        impl AovKind {
            /// Get all available AOV types
            pub fn all() -> &'static [AovKind] {
                &[$(Self::$kind,)+]
            }

            /// Get the canonical string name for this AOV
            pub fn name(self) -> &'static str {
                match self { $(Self::$kind => $name,)+ }
            }

            /// Parse AOV kind from string name
            pub fn from_name(name: &str) -> Option<AovKind> {
                match name.to_lowercase().as_str() {
                    $($name => Some(Self::$kind),)+
                    _ => None,
                }
            }

            /// Get the GPU texture format for this AOV
            pub fn texture_format(self) -> TextureFormat {
                match self { $(Self::$kind => TextureFormat::$format,)+ }
            }
        }
    };
}

path_tracing_outputs! {
    /// Material albedo/base color
    Albedo = 0 => "albedo", Rgba16Float;
    /// Surface normal in world space
    Normal = 1 => "normal", Rgba16Float;
    /// Linear depth from camera
    Depth = 2 => "depth", R32Float;
    /// Direct illumination
    Direct = 3 => "direct", Rgba16Float;
    /// Indirect/ambient illumination
    Indirect = 4 => "indirect", Rgba16Float;
    /// Emissive contribution
    Emission = 5 => "emission", Rgba16Float;
    /// Visibility mask (1 = hit geometry, 0 = sky)
    Visibility = 6 => "visibility", Rgba8Unorm;
    /// RGB medium transmittance along the camera segment.
    Transmittance = 7 => "transmittance", Rgba16Float;
    /// RGB medium in-scattered radiance.
    InScatter = 8 => "in_scatter", Rgba16Float;
    /// RGB medium transmittance applied to terrain direct lighting.
    CloudShadow = 9 => "cloud_shadow", Rgba16Float;
    /// RGB optical depth along the camera segment.
    OpticalDepth = 10 => "optical_depth", Rgba16Float;
}

impl AovKind {
    /// Get the bind group binding index for this AOV in the shader
    pub fn binding_index(self) -> u32 {
        self as u32
    }

    /// Get the number of color channels for this AOV
    pub fn channel_count(self) -> u32 {
        match self {
            Self::Depth | Self::Visibility => 1,
            _ => 3,
        }
    }

    /// Calculate memory usage for this AOV at given resolution
    pub fn memory_usage_bytes(self, width: u32, height: u32) -> u64 {
        // Every AOV uses a single uncompressed color texel per pixel.
        let bytes_per_pixel = self
            .texture_format()
            .block_copy_size(None)
            .expect("AOV formats have a fixed-size color texel");
        u64::from(width) * u64::from(height) * u64::from(bytes_per_pixel)
    }
}

crate::core::record_with_constructor! {
    /// AOV descriptor with enabled state
    #[derive(Debug, Clone)]
    pub struct AovDesc {
        pub kind: AovKind,
        pub enabled: bool,
    }
    pub fn new(fields);
}

/// GPU textures and resources for AOV rendering
#[derive(Debug)]
pub struct AovFrames {
    /// Map from AOV kind to GPU texture
    pub textures: HashMap<AovKind, TrackedTexture>,
    /// Enabled AOV flags bitmask
    pub enabled_mask: u32,
    /// Dimensions
    pub width: u32,
    pub height: u32,
}

impl AovFrames {
    /// Create AOV textures for the specified AOVs
    pub fn new(device: &Device, width: u32, height: u32, aovs: &[AovKind]) -> RenderResult<Self> {
        Self::new_with_copy_dst(device, width, height, aovs, &[])
    }

    pub(crate) fn new_with_copy_dst(
        device: &Device,
        width: u32,
        height: u32,
        aovs: &[AovKind],
        copy_dst: &[AovKind],
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::extent_2d;
        let mut textures = HashMap::new();
        let mut enabled_mask = 0u32;

        let extent = extent_2d(width, height);

        for &aov_kind in aovs {
            let texture = tracked_create_texture(
                device,
                &crate::core::gpu_types::single_level_texture_descriptor(
                    &format!("AOV_{}", aov_kind.name()),
                    extent,
                    TextureDimension::D2,
                    aov_kind.texture_format(),
                    TextureUsages::STORAGE_BINDING
                        | TextureUsages::COPY_SRC
                        | select_value!(copy_dst.contains(&aov_kind) =>
                            TextureUsages::COPY_DST; otherwise TextureUsages::empty()),
                ),
            )?;

            textures.insert(aov_kind, texture);
            enabled_mask |= 1u32 << aov_kind.binding_index();
        }

        Ok(Self {
            textures,
            enabled_mask,
            width,
            height,
        })
    }

    /// Get texture for specific AOV kind
    pub fn get_texture(&self, kind: AovKind) -> Option<&Texture> {
        self.textures.get(&kind).map(|t| &**t)
    }

    /// Check if AOV is enabled
    pub fn is_enabled(&self, kind: AovKind) -> bool {
        (self.enabled_mask & (1u32 << kind.binding_index())) != 0
    }

    /// Calculate total memory usage for all enabled AOVs
    pub fn total_memory_usage(&self) -> u64 {
        self.textures
            .keys()
            .map(|&kind| kind.memory_usage_bytes(self.width, self.height))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aov_kind_name_parsing() {
        assert_eq!(AovKind::from_name("albedo"), Some(AovKind::Albedo));
        assert_eq!(AovKind::from_name("NORMAL"), Some(AovKind::Normal));
        assert_eq!(AovKind::from_name("Depth"), Some(AovKind::Depth));
        assert_eq!(AovKind::from_name("invalid"), None);
    }

    #[test]
    fn test_aov_properties() {
        assert_eq!(AovKind::Albedo.name(), "albedo");
        assert_eq!(AovKind::Albedo.texture_format(), TextureFormat::Rgba16Float);
        assert_eq!(AovKind::Depth.texture_format(), TextureFormat::R32Float);
        assert_eq!(
            AovKind::Visibility.texture_format(),
            TextureFormat::Rgba8Unorm
        );

        assert!(AovKind::all()
            .iter()
            .copied()
            .map(AovKind::binding_index)
            .eq(0..AovKind::all().len() as u32));

        assert_eq!(AovKind::Albedo.channel_count(), 3);
        assert_eq!(AovKind::Depth.channel_count(), 1);
    }

    #[test]
    fn test_memory_calculations() {
        // 100x100 texture
        assert_eq!(AovKind::Albedo.memory_usage_bytes(100, 100), 80000); // 10k pixels * 8 bytes (rgba16f)
        assert_eq!(AovKind::Depth.memory_usage_bytes(100, 100), 40000); // 10k pixels * 4 bytes (r32f)
        assert_eq!(AovKind::Visibility.memory_usage_bytes(100, 100), 40000); // 10k pixels * 4 bytes (rgba8unorm)
    }
}
