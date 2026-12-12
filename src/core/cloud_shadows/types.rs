use bytemuck::{Pod, Zeroable};
use glam::Vec2;

settings_with_defaults! {
    /// Cloud shadow parameters matching WGSL CloudShadowUniforms structure
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct CloudShadowUniforms {
        // Cloud movement parameters
        // Cloud movement speed (x, y)
        pub cloud_speed: [f32; 2] = [0.02, 0.01], // Slow drift
        pub time: f32 = 0.0,             // Current time for animation
        // Scale of cloud patterns
        pub cloud_scale: f32 = 2.0, // Medium scale clouds

        // Cloud appearance parameters

        // Base cloud density [0, 1]
        pub cloud_density: f32 = 0.6, // Moderate density
        // Cloud coverage amount [0, 1]
        pub cloud_coverage: f32 = 0.4, // 40% coverage
        // Shadow strength [0, 1]
        pub shadow_intensity: f32 = 0.7, // Strong shadows
        // Shadow edge softness
        pub shadow_softness: f32 = 0.3, // Soft edges

        // Texture parameters

        // Size of cloud shadow texture
        pub texture_size: [f32; 2] = [512.0, 512.0], // Default texture size
        pub inv_texture_size: [f32; 2] = [1.0 / 512.0, 1.0 / 512.0], // 1.0 / texture_size

        // Noise parameters

        // Number of noise octaves
        pub noise_octaves: u32 = 4, // 4 octaves of noise
        // Base noise frequency
        pub noise_frequency: f32 = 1.0, // Base frequency
        // Noise amplitude
        pub noise_amplitude: f32 = 1.0, // Full amplitude
        // Wind direction in radians
        pub wind_direction: f32 = 0.0, // No initial wind

        // Debug and visualization

        // Debug visualization mode
        pub debug_mode: u32 = 0, // Normal rendering
        // Show only cloud patterns
        pub show_clouds_only: u32 = 0, // Show shadows
        pub _padding: [f32; 2] = [0.0; 2],    // Padding for alignment
    }
}

/// Cloud shadow quality settings
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudShadowQuality {
    /// Low quality: 256x256 texture, 3 octaves
    Low,
    /// Medium quality: 512x512 texture, 4 octaves
    Medium,
    /// High quality: 1024x1024 texture, 5 octaves
    High,
    /// Ultra quality: 2048x2048 texture, 6 octaves
    Ultra,
}

impl CloudShadowQuality {
    enum_properties! {
        [Low, Medium, High, Ultra];
        /// Get texture size for this quality setting
        pub fn texture_size(self) -> u32 = [256, 512, 1024, 2048];
        /// Get noise octaves for this quality
        pub fn noise_octaves(self) -> u32 = [3, 4, 5, 6];
    }
}

settings_with_defaults! {
    /// Cloud shadow animation parameters
    #[derive(Debug, Clone, Copy)]
    pub struct CloudAnimationParams {
        pub speed: Vec2 = Vec2::new(0.02, 0.01),         // Cloud movement speed
        pub wind_direction: f32 = 0.0, // Wind direction in radians
        pub wind_strength: f32 = 1.0,  // Wind strength multiplier
        pub turbulence: f32 = 0.1,     // Amount of turbulence
    }
}
