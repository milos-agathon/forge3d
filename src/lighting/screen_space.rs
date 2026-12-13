// src/lighting/screen_space.rs
// Screen-space effect settings (SSAO, SSGI, SSR)
// Split from types.rs for single-responsibility

use bytemuck::{Pod, Zeroable};

named_lighting_mode! {
    /// Screen-space effect technique enumeration (P5)
    pub enum ScreenSpaceEffect {
        None = 0 => "none",
        SSAO = 1 => "ssao",
        GTAO = 2 => "gtao",
        SSGI = 3 => "ssgi",
        SSR = 4 => "ssr",
    }
}

settings_with_defaults! {
    /// SSAO/GTAO settings (P5)
    /// Size: 32 bytes (2 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct SSAOSettings {
        pub radius: f32 = 0.5,
        pub intensity: f32 = 1.0,
        pub bias: f32 = 0.025,
        pub sample_count: u32 = 16,
        pub spiral_turns: f32 = 7.0,
        pub technique: u32 = 0,
        pub blur_radius: u32 = 2,
        pub temporal_alpha: f32 = 0.0,
    }
}

impl SSAOSettings {
    pub fn ssao(radius: f32, intensity: f32) -> Self {
        Self {
            radius,
            intensity,
            technique: 0,
            ..Default::default()
        }
    }

    pub fn gtao(radius: f32, intensity: f32) -> Self {
        Self {
            radius,
            intensity,
            technique: 1,
            ..Default::default()
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        reject_if! {
            self.radius <= 0.0 || self.radius > 100.0 => "radius must be in (0, 100]",
            self.intensity < 0.0 || self.intensity > 5.0 => "intensity must be in [0, 5]",
            self.sample_count == 0 || self.sample_count > 64 => "sample_count must be in [1, 64]",
            self.technique > 1 => "technique must be 0 (SSAO) or 1 (GTAO)",
        }
        Ok(())
    }
}

settings_with_defaults! {
    /// SSGI settings (P5)
    /// Size: 32 bytes (2 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct SSGISettings {
        pub ray_steps: u32 = 24,
        pub ray_radius: f32 = 5.0,
        pub ray_thickness: f32 = 0.5,
        pub intensity: f32 = 1.0,
        pub temporal_alpha: f32 = 0.0,
        pub use_half_res: u32 = 1,
        pub ibl_fallback: f32 = 0.3,
        pub _pad: f32 = 0.0,
    }
}

impl SSGISettings {
    pub fn new(ray_radius: f32, intensity: f32) -> Self {
        Self {
            ray_radius,
            intensity,
            ..Default::default()
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        reject_if! {
            self.ray_steps == 0 || self.ray_steps > 128 => "ray_steps must be in [1, 128]",
            self.ray_radius <= 0.0 || self.ray_radius > 1000.0 => "ray_radius must be in (0, 1000]",
            self.intensity < 0.0 || self.intensity > 10.0 => "intensity must be in [0, 10]",
        }
        Ok(())
    }
}

settings_with_defaults! {
    /// SSR settings (P5)
    /// Size: 32 bytes (2 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct SSRSettings {
        pub max_steps: u32 = 48,
        pub max_distance: f32 = 50.0,
        pub thickness: f32 = 0.5,
        pub stride: f32 = 1.0,
        pub intensity: f32 = 1.0,
        pub roughness_fade: f32 = 0.8,
        pub edge_fade: f32 = 0.1,
        pub temporal_alpha: f32 = 0.0,
    }
}

impl SSRSettings {
    pub fn new(max_distance: f32, intensity: f32) -> Self {
        Self {
            max_distance,
            intensity,
            ..Default::default()
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        reject_if! {
            self.max_steps == 0 || self.max_steps > 256 => "max_steps must be in [1, 256]",
            self.max_distance <= 0.0 || self.max_distance > 1000.0 =>
                "max_distance must be in (0, 1000]",
            self.intensity < 0.0 || self.intensity > 10.0 => "intensity must be in [0, 10]",
        }
        Ok(())
    }
}

/// Combined screen-space settings (P5)
#[derive(Debug, Clone, Copy, Default)]
pub struct ScreenSpaceSettings {
    pub ssao: Option<SSAOSettings>,
    pub ssgi: Option<SSGISettings>,
    pub ssr: Option<SSRSettings>,
}

impl ScreenSpaceSettings {
    pub fn with_ssao(radius: f32, intensity: f32) -> Self {
        Self {
            ssao: Some(SSAOSettings::ssao(radius, intensity)),
            ..Default::default()
        }
    }

    pub fn with_gtao(radius: f32, intensity: f32) -> Self {
        Self {
            ssao: Some(SSAOSettings::gtao(radius, intensity)),
            ..Default::default()
        }
    }

    pub fn with_ssgi(ray_radius: f32, intensity: f32) -> Self {
        Self {
            ssgi: Some(SSGISettings::new(ray_radius, intensity)),
            ..Default::default()
        }
    }

    pub fn with_ssr(max_distance: f32, intensity: f32) -> Self {
        Self {
            ssr: Some(SSRSettings::new(max_distance, intensity)),
            ..Default::default()
        }
    }
}
