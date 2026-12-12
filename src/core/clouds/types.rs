use glam::{Mat4, Vec2};

/// Cloud rendering quality levels
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloudQuality {
    Low,    // 32^3 noise, 16 steps, billboard-heavy
    Medium, // 64^3 noise, 32 steps, balanced
    High,   // 128^3 noise, 64 steps, volumetric-heavy
    Ultra,  // 256^3 noise, 128 steps, maximum quality
}

impl CloudQuality {
    enum_properties! {
        [Low, Medium, High, Ultra];
        pub fn noise_resolution(&self) -> u32 = [32, 64, 128, 256];
        pub fn max_ray_steps(&self) -> u32 = [16, 32, 64, 128];
    }

    pub fn billboard_threshold(&self) -> f32 {
        match self {
            CloudQuality::Low => 50.0,     // Use billboard beyond 50 units
            CloudQuality::Medium => 100.0, // Use billboard beyond 100 units
            CloudQuality::High => 200.0,   // Use billboard beyond 200 units
            CloudQuality::Ultra => 500.0,  // Use billboard beyond 500 units
        }
    }
}

/// Cloud rendering mode
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloudRenderMode {
    Billboard,  // Fast billboard-only rendering
    Volumetric, // High-quality volumetric rendering
    Hybrid,     // Distance-based LOD (billboard far, volumetric near)
}

/// Cloud animation presets
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloudAnimationPreset {
    Static,   // No animation
    Gentle,   // Slow, calm movement
    Moderate, // Normal wind conditions
    Stormy,   // Fast, chaotic movement
}

impl CloudAnimationPreset {
    enum_properties! {
        [Static, Gentle, Moderate, Stormy];
        pub fn wind_strength(&self) -> f32 = [0.0, 0.2, 0.5, 1.2];
        pub fn animation_speed(&self) -> f32 = [0.0, 0.3, 0.8, 2.0];
    }
}

settings_with_defaults! {
    /// Cloud uniforms structure (must match WGSL exactly)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct CloudUniforms {
        pub view_proj: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),    // 64 bytes - View-projection matrix
        pub camera_pos: [f32; 4] = [0.0, 10.0, 0.0, 0.0],        // 16 bytes - Camera position (xyz) + cloud_time (w)
        // Light blue sky
        pub sky_params: [f32; 4] = [0.6, 0.8, 1.0, 1.0],        // 16 bytes - Sky color (rgb) + sun_intensity (w)
        // Angled sun + medium density
        pub sun_direction: [f32; 4] = [0.3, 0.7, 0.2, 0.8],     // 16 bytes - Sun direction (xyz) + cloud_density (w)
        // coverage, scale, height, fade_distance
        pub cloud_params: [f32; 4] = [0.6, 200.0, 150.0, 1000.0], // 16 bytes - coverage (x), scale (y), height (z), fade_distance (w)
        // wind direction + strength + speed
        pub wind_params: [f32; 4] = [1.0, 0.0, 0.5, 1.0],  // 16 bytes - wind_dir (xy), wind_strength (z), animation_speed (w)
        // scatter, absorption, phase_g, ambient
        pub scattering_params: [f32; 4] = [1.2, 0.8, 0.3, 0.4], // 16 bytes - scatter_strength (x), absorption (y), phase_g (z), ambient_strength (w)
        // max_steps, step_size, billboard_size, lod_bias
        pub render_params: [f32; 4] = [32.0, 5.0, 50.0, 0.0], // 16 bytes - max_steps (x), step_size (y), billboard_size (z), lod_bias (w)
    }
}

settings_with_defaults! {
    /// Cloud instance data
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct CloudInstance {
        pub world_matrix: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(), // World transformation matrix
        // size (x), density (y), type (z), blend_factor (w)
        pub cloud_data: [f32; 4] = [100.0, 0.8, 0.0, 1.0], // size, density, type, blend
        // offset (xy), phase (z), lifetime (w)
        pub animation_data: [f32; 4] = [0.0, 0.0, 0.0, 1.0], // offset, phase, lifetime
    }
}

settings_with_defaults! {
    /// Cloud rendering parameters
    #[derive(Debug, Clone)]
    pub struct CloudParams {
        pub quality: CloudQuality = CloudQuality::Medium,
        pub render_mode: CloudRenderMode = CloudRenderMode::Hybrid,
        pub animation_preset: CloudAnimationPreset = CloudAnimationPreset::Moderate,
        pub density: f32 = 0.8,
        pub coverage: f32 = 0.6,
        pub scale: f32 = 200.0,
        pub height: f32 = 150.0,
        pub fade_distance: f32 = 1000.0,
        pub wind_direction: Vec2 = Vec2::new(1.0, 0.0),
        pub wind_strength: f32 = 0.5,
        pub sun_intensity: f32 = 1.0,
        pub scatter_strength: f32 = 1.2,
        pub absorption: f32 = 0.8,
        pub phase_g: f32 = 0.3,
        pub ambient_strength: f32 = 0.4,
    }
}
