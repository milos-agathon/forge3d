settings_with_defaults! {
    #[derive(Clone)]
    pub struct MaterialNoiseSettingsNative {
        pub macro_scale: f32 = 3.5,
        pub detail_scale: f32 = 18.0,
        pub octaves: u32 = 4,
        pub snow_macro_amplitude: f32 = 0.0,
        pub snow_detail_amplitude: f32 = 0.0,
        pub rock_macro_amplitude: f32 = 0.0,
        pub rock_detail_amplitude: f32 = 0.0,
        pub wetness_macro_amplitude: f32 = 0.0,
        pub wetness_detail_amplitude: f32 = 0.0,
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct MaterialLayerSettingsNative {
        // Optional terrain-wide material maps sampled in heightmap UV space.
        pub normal_path: Option<String> = None,
        pub physical_normals: bool = false,
        pub roughness_path: Option<String> = None,
        pub mask_path: Option<String> = None,
        pub albedo_path: Option<String> = None,
        pub albedo_linear_light: bool = false,
        // Snow layer
        pub snow_enabled: bool = false,
        pub snow_altitude_min: f32 = 2000.0,
        pub snow_altitude_blend: f32 = 500.0,
        pub snow_slope_max: f32 = 45.0,   // degrees
        pub snow_slope_blend: f32 = 15.0, // degrees
        pub snow_aspect_influence: f32 = 0.3,
        pub snow_color: [f32; 3] = [0.95, 0.95, 0.98],
        pub snow_roughness: f32 = 0.4,
        pub snow_subsurface_strength: f32 = 0.0,
        pub snow_subsurface_tint: [f32; 3] = [1.0, 1.0, 1.0],
        // Rock layer
        pub rock_enabled: bool = false,
        pub rock_slope_min: f32 = 45.0,   // degrees
        pub rock_slope_blend: f32 = 10.0, // degrees
        pub rock_color: [f32; 3] = [0.35, 0.32, 0.28],
        pub rock_roughness: f32 = 0.8,
        pub rock_subsurface_strength: f32 = 0.0,
        pub rock_subsurface_tint: [f32; 3] = [1.0, 1.0, 1.0],
        // Wetness layer
        pub wetness_enabled: bool = false,
        pub wetness_strength: f32 = 0.3,
        pub wetness_slope_influence: f32 = 0.5,
        pub wetness_subsurface_strength: f32 = 0.0,
        pub wetness_subsurface_tint: [f32; 3] = [1.0, 1.0, 1.0],
        // TV4: Procedural variation controls shared across terrain material layers.
        pub variation: MaterialNoiseSettingsNative = MaterialNoiseSettingsNative::default(),
    }
}

settings_with_defaults! {
    /// M5: Vector overlay settings for depth-correct rendering and halos
    /// When depth_test = false, output is identical to baseline
    #[derive(Clone)]
    pub struct DetailSettingsNative {
        /// Enable micro-detail enhancement
        pub enabled: bool = false, // Disabled by default (P5 compatibility)
        /// World-space repeat interval for detail (default 2.0 meters)
        pub detail_scale: f32 = 2.0,
        /// Detail normal blending strength (0.0-1.0)
        pub normal_strength: f32 = 0.3,
        /// Albedo brightness noise amplitude (±percentage)
        pub albedo_noise: f32 = 0.1,
        /// Distance at which detail begins fading (world units)
        pub fade_start: f32 = 50.0,
        /// Distance at which detail is fully faded (world units)
        pub fade_end: f32 = 200.0,
        /// Linear RGB tangent-space normal map in terrain UV coordinates.
        pub detail_normal_path: Option<String> = None,
        /// Metadata for the precomputed DEM residual (not a runtime blur).
        pub detail_sigma_px: f32 = 3.0,
        /// DEM normal strength, independent of the procedural normal strength.
        pub detail_strength: f32 = 0.0,
    }
}
