// src/lighting/shadow.rs
// Shadow and GI settings with GPU-aligned layouts
// Split from types.rs for single-responsibility

use bytemuck::{Pod, Zeroable};

named_lighting_mode! {
    /// Shadow technique enumeration (P0/P3)
    pub enum ShadowTechnique {
        Hard = 0 => "hard",
        PCF = 1 => "pcf",
        PCSS = 2 => "pcss",
        VSM = 3 => "vsm",
        EVSM = 4 => "evsm",
        MSM = 5 => "msm",
        CSM = 6 => "csm",
    }
}

impl ShadowTechnique {
    pub fn from_u32(value: u32) -> Self {
        match value {
            0 => ShadowTechnique::Hard,
            1 => ShadowTechnique::PCF,
            2 => ShadowTechnique::PCSS,
            3 => ShadowTechnique::VSM,
            4 => ShadowTechnique::EVSM,
            5 => ShadowTechnique::MSM,
            6 => ShadowTechnique::CSM,
            _ => ShadowTechnique::PCF, // Default fallback
        }
    }

    pub fn requires_moments(&self) -> bool {
        matches!(
            self,
            ShadowTechnique::VSM | ShadowTechnique::EVSM | ShadowTechnique::MSM
        )
    }

    pub fn channels(&self) -> u32 {
        match self {
            ShadowTechnique::VSM => 2,
            ShadowTechnique::EVSM | ShadowTechnique::MSM => 4,
            _ => 1,
        }
    }
}

/// Global illumination technique enumeration (P0)
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GiTechnique {
    None = 0,
    Ibl = 1,
}

impl GiTechnique {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

settings_with_defaults! {
    /// Shadow settings (P0)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct ShadowSettings {
        pub tech: u32 = ShadowTechnique::PCF.as_u32(),
        pub map_res: u32 = 2048,
        pub bias: f32 = 0.002,
        pub normal_bias: f32 = 0.5,
        pub softness: f32 = 1.25,
        pub pcss_blocker_radius: f32 = 0.03,
        pub pcss_filter_radius: f32 = 0.06,
        pub light_size: f32 = 0.25,
        pub moment_bias: f32 = 0.0005,
        pub _pad: [f32; 3] = [0.0; 3],
    }
}

impl ShadowSettings {
    fn technique_enum(&self) -> Option<ShadowTechnique> {
        match self.tech {
            x if x == ShadowTechnique::Hard.as_u32() => Some(ShadowTechnique::Hard),
            x if x == ShadowTechnique::PCF.as_u32() => Some(ShadowTechnique::PCF),
            x if x == ShadowTechnique::PCSS.as_u32() => Some(ShadowTechnique::PCSS),
            x if x == ShadowTechnique::VSM.as_u32() => Some(ShadowTechnique::VSM),
            x if x == ShadowTechnique::EVSM.as_u32() => Some(ShadowTechnique::EVSM),
            x if x == ShadowTechnique::MSM.as_u32() => Some(ShadowTechnique::MSM),
            x if x == ShadowTechnique::CSM.as_u32() => Some(ShadowTechnique::CSM),
            _ => None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        reject_if! {
            self.map_res == 0 => "map_res must be greater than zero".to_string(),
            self.map_res > 4096 => format!("map_res must be <= 4096, got {}", self.map_res),
            !self.map_res.is_power_of_two() => format!(
                "map_res must be power of two, got {}",
                self.map_res
            ),
        }
        let technique = self
            .technique_enum()
            .ok_or_else(|| format!("unknown shadow technique id {}", self.tech))?;
        if technique == ShadowTechnique::PCSS {
            reject_if! {
                self.pcss_blocker_radius < 0.0 => "pcss_blocker_radius must be non-negative".to_string(),
                self.pcss_filter_radius < 0.0 => "pcss_filter_radius must be non-negative".to_string(),
                self.light_size <= 0.0 => "light_size must be positive for PCSS".to_string(),
            }
        }
        reject_if!(technique.requires_moments() && self.moment_bias <= 0.0 =>
            "moment_bias must be positive for moment-based techniques".to_string());
        Ok(())
    }

    pub fn memory_budget(&self) -> u64 {
        let pixels = (self.map_res as u64) * (self.map_res as u64);
        let depth_bytes = pixels * 4;
        let moment_bytes = match self.technique_enum().unwrap_or(ShadowTechnique::Hard) {
            ShadowTechnique::VSM => pixels * 8,
            ShadowTechnique::EVSM | ShadowTechnique::MSM => pixels * 16,
            _ => 0,
        };
        depth_bytes + moment_bytes
    }
}

settings_with_defaults! {
    /// Global illumination settings (P0)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct GiSettings {
        pub tech: u32 = GiTechnique::Ibl.as_u32(),
        pub ibl_intensity: f32 = 1.0,
        pub ibl_rotation_deg: f32 = 0.0,
        pub _pad: f32 = 0.0,
    }
}

settings_with_defaults! {
    /// Atmospheric settings (P0)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct Atmosphere {
        pub fog_density: f32 = 0.0,
        pub exposure: f32 = 1.0,
        pub sky_model: u32 = 0,
        pub _pad: f32 = 0.0,
    }
}
