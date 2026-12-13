// src/lighting/atmospherics.rs
// Sky and volumetric fog settings (P6)
// Split from types.rs for single-responsibility

use bytemuck::{Pod, Zeroable};

named_lighting_mode! {
    /// Sky model enumeration (P6)
    pub enum SkyModel {
        Off = 0 => "off",
        Preetham = 1 => "preetham",
        HosekWilkie = 2 => "hosek-wilkie" | "hosek_wilkie" | "hosekwilkie",
    }
}

settings_with_defaults! {
    /// Sky settings (P6)
    /// Size: 48 bytes (3 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct SkySettings {
        pub sun_direction: [f32; 3] = [0.3, 0.8, 0.5],
        pub turbidity: f32 = 2.5,
        pub ground_albedo: f32 = 0.2,
        pub model: u32 = SkyModel::HosekWilkie.as_u32(),
        pub sun_intensity: f32 = 20.0,
        pub exposure: f32 = 1.0,
        pub _pad: [f32; 4] = [0.0; 4],
    }
}

impl SkySettings {
    pub fn preetham(turbidity: f32, ground_albedo: f32) -> Self {
        Self {
            turbidity,
            ground_albedo,
            model: SkyModel::Preetham.as_u32(),
            ..Default::default()
        }
    }

    pub fn hosek_wilkie(turbidity: f32, ground_albedo: f32) -> Self {
        Self {
            turbidity,
            ground_albedo,
            model: SkyModel::HosekWilkie.as_u32(),
            ..Default::default()
        }
    }

    pub fn with_sun_angles(mut self, azimuth_deg: f32, elevation_deg: f32) -> Self {
        let az_rad = azimuth_deg.to_radians();
        let el_rad = elevation_deg.to_radians();
        self.sun_direction = [
            el_rad.cos() * az_rad.sin(),
            el_rad.sin(),
            el_rad.cos() * az_rad.cos(),
        ];
        self
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        reject_if! {
            self.turbidity < 1.0 || self.turbidity > 10.0 => "turbidity must be in [1.0, 10.0]",
            self.ground_albedo < 0.0 || self.ground_albedo > 1.0 =>
                "ground_albedo must be in [0, 1]",
            self.sun_intensity < 0.0 || self.sun_intensity > 1000.0 =>
                "sun_intensity must be in [0, 1000]",
        }
        Ok(())
    }
}

named_lighting_mode! {
    /// Volumetric phase function enumeration (P6)
    pub enum VolumetricPhase {
        Isotropic = 0 => "isotropic" | "iso",
        HenyeyGreenstein = 1 => "hg" | "henyey-greenstein" | "henyey_greenstein",
    }
}

settings_with_defaults! {
    /// Volumetric fog settings (P6)
    /// Size: 80 bytes (5 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct VolumetricSettings {
        pub density: f32 = 0.015,
        pub height_falloff: f32 = 0.1,
        pub phase_g: f32 = 0.7,
        pub max_steps: u32 = 48,
        pub start_distance: f32 = 0.1,
        pub max_distance: f32 = 100.0,
        pub absorption: f32 = 0.5,
        pub sun_intensity: f32 = 1.0,
        pub scattering_color: [f32; 3] = [1.0, 1.0, 1.0],
        pub temporal_alpha: f32 = 0.0,
        pub ambient_color: [f32; 3] = [0.3, 0.4, 0.5],
        pub use_shadows: u32 = 1,
        pub jitter_strength: f32 = 0.5,
        pub phase_function: u32 = VolumetricPhase::HenyeyGreenstein.as_u32(),
        pub _pad: [f32; 2] = [0.0; 2],
    }
}

impl VolumetricSettings {
    pub fn with_god_rays(density: f32, phase_g: f32) -> Self {
        Self {
            density,
            phase_g,
            use_shadows: 1,
            ..Default::default()
        }
    }

    pub fn uniform_fog(density: f32) -> Self {
        Self {
            density,
            phase_g: 0.0,
            use_shadows: 0,
            height_falloff: 0.0,
            ..Default::default()
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        reject_if! {
            self.density < 0.0 || self.density > 10.0 => "density must be in [0, 10]",
            self.height_falloff < 0.0 || self.height_falloff > 10.0 =>
                "height_falloff must be in [0, 10]",
            self.phase_g < -1.0 || self.phase_g > 1.0 => "phase_g must be in [-1, 1]",
            self.max_steps == 0 || self.max_steps > 256 => "max_steps must be in [1, 256]",
            self.start_distance < 0.0 || self.start_distance >= self.max_distance =>
                "start_distance must be in [0, max_distance)",
        }
        Ok(())
    }

    pub fn froxel_memory_budget(&self) -> usize {
        8192 * 8
    }
}

/// Combined atmospherics settings (P6)
#[derive(Debug, Clone, Copy, Default)]
pub struct AtmosphericsSettings {
    pub sky: Option<SkySettings>,
    pub volumetric: Option<VolumetricSettings>,
}

impl AtmosphericsSettings {
    pub fn with_sky(turbidity: f32, ground_albedo: f32) -> Self {
        Self {
            sky: Some(SkySettings::hosek_wilkie(turbidity, ground_albedo)),
            ..Default::default()
        }
    }

    pub fn with_volumetric(density: f32, phase_g: f32) -> Self {
        Self {
            volumetric: Some(VolumetricSettings::with_god_rays(density, phase_g)),
            ..Default::default()
        }
    }

    pub fn full_atmospherics(
        turbidity: f32,
        ground_albedo: f32,
        fog_density: f32,
        phase_g: f32,
    ) -> Self {
        Self {
            sky: Some(SkySettings::hosek_wilkie(turbidity, ground_albedo)),
            volumetric: Some(VolumetricSettings::with_god_rays(fog_density, phase_g)),
        }
    }
}
