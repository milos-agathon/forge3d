settings_with_defaults! {
    #[derive(Clone, Debug)]
    pub struct FogSettingsNative {
        /// Fog density coefficient (0.0 = disabled)
        pub density: f32 = 0.0, // Disabled by default (P1 compatibility)
        /// Height falloff rate (higher = fog thins faster at altitude)
        pub height_falloff: f32 = 0.0,
        /// Base height for fog calculation (world-space Y)
        pub base_height: f32 = 0.0,
        /// Inscatter color (linear RGB, typically sky-tinted)
        pub inscatter: [f32; 3] = [1.0, 1.0, 1.0],
    }
}

settings_with_defaults! {
    /// P4: Water reflection settings extracted from Python ReflectionSettings or CLI args
    /// When enabled = false, reflections are disabled (no-op for P3 compatibility)
    #[derive(Clone)]
    pub struct ReflectionSettingsNative {
        /// Enable water planar reflections
        pub enabled: bool = false, // Disabled by default (P3 compatibility)
        /// Reflection intensity (0.0-1.0, default 0.8)
        pub intensity: f32 = 0.8,
        /// Fresnel power for reflection falloff (default 5.0)
        pub fresnel_power: f32 = 5.0,
        /// Wave-based UV distortion strength (default 0.02)
        pub wave_strength: f32 = 0.02,
        /// Shore attenuation width - reduce reflections near land (default 0.3)
        pub shore_atten_width: f32 = 0.3,
        /// Water plane height in world space (default 0.0 = sea level)
        pub water_plane_height: f32 = 0.0,
    }
}

settings_with_defaults! {
    /// M2: Bloom post-processing settings
    /// When enabled = false, bloom is disabled (identical output for backward compatibility)
    #[derive(Clone, Copy)]
    pub struct BloomSettingsNative {
        /// Enable bloom post-processing
        pub enabled: bool = false, // Disabled by default for backward compatibility
        /// Brightness threshold for bloom extraction (default 1.5 = HDR only)
        pub threshold: f32 = 1.5, // Conservative: only HDR values bloom
        /// Softness of threshold transition (0.0 = hard, 1.0 = very soft)
        pub softness: f32 = 0.5,
        /// Bloom intensity when compositing (0.0-1.0+)
        pub intensity: f32 = 0.3, // Conservative: subtle bloom
        /// Blur radius multiplier (affects spread)
        pub radius: f32 = 1.0,
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct HeightAoSettingsNative {
        pub enabled: bool = false,
        pub resolution_scale: f32 = 0.5,
        pub directions: u32 = 6,
        pub steps: u32 = 16,
        pub max_distance: f32 = 200.0,
        pub strength: f32 = 1.0,
        pub blur: bool = false,
    }
}

settings_with_defaults! {
    /// Heightfield ray-traced sun visibility settings
    /// When enabled = false, sun visibility is disabled (fallback 1x1 white texture)
    #[derive(Clone)]
    pub struct SunVisibilitySettingsNative {
        pub enabled: bool = false,
        pub mode: String = "hard".to_string(),
        pub resolution_scale: f32 = 0.5,
        pub samples: u32 = 4,
        pub steps: u32 = 24,
        pub max_distance: f32 = 400.0,
        pub softness: f32 = 1.0,
        pub bias: f32 = 0.01,
    }
}
