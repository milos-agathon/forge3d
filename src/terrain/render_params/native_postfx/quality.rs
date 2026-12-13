settings_with_defaults! {
    #[derive(Clone)]
    pub struct AovSettingsNative {
        pub enabled: bool = false,
        pub albedo: bool = true,
        pub normal: bool = true,
        pub depth: bool = true,
        pub transmittance: bool = false,
        pub in_scatter: bool = false,
        pub cloud_shadow: bool = false,
        pub optical_depth: bool = false,
        /// VERITAS: capture the per-pixel VT source-id map (R32Uint attachment).
        pub source_id: bool = false,
        /// C01: visible scatter batch ID, co-written with beauty (0 = terrain/sky).
        pub building_id: bool = false,
        pub output_dir: Option<String> = None,
        pub format: String = "png".to_string(),
    }
}

impl AovSettingsNative {
    pub fn any_enabled(&self) -> bool {
        self.enabled
            && (self.albedo
                || self.normal
                || self.depth
                || self.transmittance
                || self.in_scatter
                || self.cloud_shadow
                || self.optical_depth
                || self.source_id
                || self.building_id)
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct ScreenSpaceSettingsNative {
        pub enabled: bool = false,
        pub ssao_enabled: bool = false,
        pub ssao_radius: f32 = 1.5,
        pub ssao_intensity: f32 = 1.0,
        pub ssgi_enabled: bool = false,
        pub ssgi_intensity: f32 = 1.0,
        pub ssr_enabled: bool = false,
        pub ssr_intensity: f32 = 1.0,
        pub taa_enabled: bool = false,
        pub temporal_alpha: f32 = 0.1,
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct DenoiseSettingsNative {
        pub enabled: bool = false,
        pub method: DenoiseMethodNative = DenoiseMethodNative::Atrous,
        pub iterations: u32 = 3,
        pub sigma_color: f32 = 0.1,
        pub sigma_normal: f32 = 0.1,
        pub sigma_depth: f32 = 0.1,
        pub edge_stopping: f32 = 1.0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DenoiseMethodNative {
    Atrous,
    Oidn,
    None,
}

impl DenoiseSettingsNative {
    pub fn uses_guidance(&self) -> bool {
        (self.sigma_normal > 0.001 || self.sigma_depth > 0.001)
            && self.method == DenoiseMethodNative::Atrous
    }
}
