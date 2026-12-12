settings_with_defaults! {
    #[derive(Clone, Debug)]
    pub struct ProbeSettingsNative {
        pub enabled: bool = false,
        pub grid_dims: (u32, u32) = (8, 8),
        pub origin: Option<(f32, f32)> = None,
        pub spacing: Option<(f32, f32)> = None,
        pub height_offset: f32 = 5.0,
        pub ray_count: u32 = 64,
        pub fallback_blend_distance: Option<f32> = None,
        pub sky_color: [f32; 3] = [0.6, 0.75, 1.0],
        pub sky_intensity: f32 = 1.0,
    }
}

settings_with_defaults! {
    #[derive(Clone, Debug)]
    pub struct ReflectionProbeSettingsNative {
        pub enabled: bool = false,
        pub grid_dims: (u32, u32) = (4, 4),
        pub origin: Option<(f32, f32)> = None,
        pub spacing: Option<(f32, f32)> = None,
        pub height_offset: f32 = 5.0,
        pub resolution: u32 = 16,
        pub ray_count: u32 = 64,
        pub trace_steps: u32 = 192,
        pub trace_refine_steps: u32 = 5,
        pub fallback_blend_distance: Option<(f32, f32)> = None,
        pub strength: f32 = 1.0,
    }
}
