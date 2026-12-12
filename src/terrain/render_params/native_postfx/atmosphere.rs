settings_with_defaults! {
    #[derive(Clone, Debug)]
    pub struct VolumetricsSettingsNative {
        pub enabled: bool = false,
        pub mode: VolumetricsModeNative = VolumetricsModeNative::Uniform,
        pub density: f32 = 0.01,
        pub height_falloff: f32 = 0.1,
        pub base_height: f32 = 0.0,
        pub scattering: f32 = 0.5,
        pub absorption: f32 = 0.1,
        pub phase_g: f32 = 0.0,
        pub light_shafts: bool = false,
        pub shaft_intensity: f32 = 1.0,
        pub shaft_samples: u32 = 32,
        pub use_shadows: bool = true,
        pub half_res: bool = false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumetricsModeNative {
    Uniform,
    Height,
    Exponential,
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct SkySettingsNative {
        pub enabled: bool = false,
        pub model: u32 = 1,
        pub turbidity: f32 = 2.0,
        pub ground_albedo: f32 = 0.3,
        pub ozone_du: f32 = 300.0,
        pub mie_g: f32 = 0.8,
        pub sun_intensity: f32 = 1.0,
        pub sun_size: f32 = 1.0,
        pub aerial_perspective: bool = true,
        pub aerial_density: f32 = 1.0,
        pub sky_exposure: f32 = 1.0,
        /// Exact tracked LUT payload. AETHER always resolves either the shipped
        /// bank or a caller-provided offline bake into this typed handoff.
        pub lut_handle: Option<crate::core::atmosphere::AtmosphereLutHandle> = None,
    }
}
