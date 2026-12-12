//! Depth of Field types and configuration.

use bytemuck::{Pod, Zeroable};

settings_with_defaults! {
    /// DOF parameters matching WGSL DofUniforms structure.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct DofUniforms {
        // Camera parameters
        pub aperture: f32 = 0.1,
        pub focus_distance: f32 = 10.0,
        pub focal_length: f32 = 50.0,
        pub sensor_size: f32 = 36.0,

        // Quality and performance settings
        pub blur_radius_scale: f32 = 1.0,
        pub max_blur_radius: f32 = 16.0,
        pub sample_count: u32 = 16,
        pub quality_level: u32 = 1,

        // Near and far field settings
        pub near_transition_range: f32 = 2.0,
        pub far_transition_range: f32 = 5.0,
        pub coc_bias: f32 = 0.0,
        pub bokeh_rotation: f32 = 0.0,

        // Screen space parameters
        pub screen_size: [f32; 2] = [1920.0, 1080.0],
        pub inv_screen_size: [f32; 2] = [1.0 / 1920.0, 1.0 / 1080.0],

        // Debug and visualization
        pub debug_mode: u32 = 0,
        pub show_coc: u32 = 0,

        // M3: Tilt-shift parameters for Scheimpflug effect
        pub tilt_pitch: f32 = 0.0, // Tilt around horizontal axis (radians)
        pub tilt_yaw: f32 = 0.0,   // Tilt around vertical axis (radians)
    }
}

/// DOF quality settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofQuality {
    /// Low quality: 8 samples, fast but lower quality.
    Low,
    /// Medium quality: 16 samples, balanced.
    Medium,
    /// High quality: 24 samples, high quality.
    High,
    /// Ultra quality: 32 samples, best quality.
    Ultra,
}

impl DofQuality {
    enum_properties! {
        [Low, Medium, High, Ultra];
        /// Get sample count for this quality setting.
        pub fn sample_count(self) -> u32 = [8, 16, 24, 32];
        /// Get quality level index.
        pub fn level(self) -> u32 = [0, 1, 2, 3];
        /// Get max blur radius for this quality.
        pub fn max_blur_radius(self) -> f32 = [8.0, 12.0, 16.0, 20.0];
    }
}

/// DOF rendering method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofMethod {
    /// Single-pass gather blur (higher quality).
    Gather,
    /// Two-pass separable blur (better performance).
    Separable,
}

settings_with_defaults! {
    /// Camera DOF parameters.
    #[derive(Debug, Clone, Copy)]
    pub struct CameraDofParams {
        pub aperture: f32 = 0.1,
        pub focus_distance: f32 = 10.0,
        pub focal_length: f32 = 50.0,
        pub auto_focus: bool = false,
        pub auto_focus_speed: f32 = 2.0,
    }
}

/// Utility functions for DOF calculations.
pub mod utils {
    /// Convert f-stop to aperture value.
    pub fn f_stop_to_aperture(f_stop: f32) -> f32 {
        1.0 / f_stop.max(1.0)
    }

    /// Convert aperture to f-stop.
    pub fn aperture_to_f_stop(aperture: f32) -> f32 {
        1.0 / aperture.max(0.001)
    }

    /// Calculate hyperfocal distance.
    pub fn hyperfocal_distance(focal_length: f32, f_stop: f32, coc: f32) -> f32 {
        (focal_length * focal_length) / (f_stop * coc) + focal_length
    }

    /// Calculate depth of field range.
    pub fn depth_of_field_range(
        focal_length: f32,
        f_stop: f32,
        focus_distance: f32,
        coc: f32,
    ) -> (f32, f32) {
        let h = hyperfocal_distance(focal_length, f_stop, coc);
        let near = (h * focus_distance) / (h + focus_distance - focal_length);
        let far = select_value!(focus_distance < (h - focal_length) =>
            (h * focus_distance) / (h - focus_distance + focal_length); otherwise f32::INFINITY);
        (near, far)
    }
}
