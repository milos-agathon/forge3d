settings_with_defaults! {
    #[derive(Clone)]
    pub struct VectorOverlaySettingsNative {
        /// When true, vectors are occluded by terrain
        pub depth_test: bool = false,
        /// Depth offset to prevent z-fighting
        pub depth_bias: f32 = 0.001,
        /// Slope-scaled bias for grazing angles
        pub depth_bias_slope: f32 = 1.0,
        /// Enable halo/outline rendering
        pub halo_enabled: bool = false,
        /// Halo width in pixels
        pub halo_width: f32 = 2.0,
        /// Halo color (RGBA)
        pub halo_color: [f32; 4] = [0.0, 0.0, 0.0, 0.5],
        /// Halo blur/softness
        pub halo_blur: f32 = 1.0,
        /// Enable contour rendering
        pub contour_enabled: bool = false,
        /// Contour line width in pixels
        pub contour_width: f32 = 1.0,
        /// Contour color (RGBA)
        pub contour_color: [f32; 4] = [0.0, 0.0, 0.0, 0.8],
    }
}
