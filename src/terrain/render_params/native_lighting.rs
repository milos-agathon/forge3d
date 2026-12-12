#[derive(Clone, Copy)]
pub enum FilterModeNative {
    Linear,
    Nearest,
}

#[derive(Clone, Copy)]
pub enum AddressModeNative {
    Repeat,
    ClampToEdge,
    MirrorRepeat,
}

#[derive(Clone)]
pub struct LightSettingsNative {
    pub direction: [f32; 3],
    pub intensity: f32,
    pub color: [f32; 3],
}

#[derive(Clone)]
pub struct TriplanarSettingsNative {
    pub scale: f32,
    pub blend_sharpness: f32,
    pub normal_strength: f32,
}

#[derive(Clone)]
pub struct PomSettingsNative {
    pub enabled: bool,
    pub scale: f32,
    pub min_steps: u32,
    pub max_steps: u32,
    pub refine_steps: u32,
    pub shadow: bool,
    pub occlusion: bool,
}

#[derive(Clone)]
pub struct LodSettingsNative {
    pub level: i32,
    pub bias: f32,
    pub lod0_bias: f32,
}

#[derive(Clone)]
pub struct ClampSettingsNative {
    pub height_range: (f32, f32),
    pub slope_range: (f32, f32),
    pub ambient_range: (f32, f32),
    pub shadow_range: (f32, f32),
    pub occlusion_range: (f32, f32),
}

#[derive(Clone)]
pub struct SamplingSettingsNative {
    pub mag_filter: FilterModeNative,
    pub min_filter: FilterModeNative,
    pub mip_filter: FilterModeNative,
    pub anisotropy: u32,
    pub address_u: AddressModeNative,
    pub address_v: AddressModeNative,
    pub address_w: AddressModeNative,
}

settings_with_defaults! {
    /// Shadow settings extracted from Python ShadowSettings dataclass
    #[derive(Clone)]
    pub struct ShadowSettingsNative {
        pub enabled: bool = true,
        pub technique: String = "PCSS".to_string(),
        pub resolution: u32 = 2048,
        pub cascades: u32 = 4,
        pub max_distance: f32 = 3000.0,
        pub softness: f32 = 0.01,
        /// Legacy world-space radius, converted to texels per cascade by WGSL.
        pub pcss_light_radius: f32 = 0.0,
        pub pcss_blocker_radius: f32 = crate::shadows::DEFAULT_PCSS_BLOCKER_RADIUS_TEXELS,
        pub pcss_filter_radius: f32 = crate::shadows::DEFAULT_PCSS_FILTER_RADIUS_TEXELS,
        /// PCSS area-light radius in shadow-map texels.
        pub light_size: f32 = crate::shadows::DEFAULT_PCSS_LIGHT_SIZE,
        pub intensity: f32 = 1.0,
        pub slope_scale_bias: f32 = 0.001,
        pub depth_bias: f32 = 0.0005,
        pub normal_bias: f32 = 0.0002,
    }
}
