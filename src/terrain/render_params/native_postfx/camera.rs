settings_with_defaults! {
    #[derive(Clone)]
    pub struct DofSettingsNative {
        pub enabled: bool = false,
        pub f_stop: f32 = 5.6,
        pub focus_distance: f32 = 100.0,
        pub focal_length: f32 = 50.0,
        pub tilt_pitch: f32 = 0.0,
        pub tilt_yaw: f32 = 0.0,
        pub method: DofMethodNative = DofMethodNative::Gather,
        pub quality: DofQualityNative = DofQualityNative::Medium,
        pub show_coc: bool = false,
        pub debug_mode: u32 = 0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DofMethodNative {
    Gather,
    Separable,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DofQualityNative {
    Low,
    Medium,
    High,
    Ultra,
}

impl DofSettingsNative {
    pub fn aperture(&self) -> f32 {
        1.0 / self.f_stop.max(0.1)
    }

    pub fn has_tilt(&self) -> bool {
        self.tilt_pitch.abs() > 0.001 || self.tilt_yaw.abs() > 0.001
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct MotionBlurSettingsNative {
        pub enabled: bool = false,
        pub samples: u32 = 8,
        pub shutter_open: f32 = 0.0,
        pub shutter_close: f32 = 0.5,
        pub cam_phi_delta: f32 = 0.0,
        pub cam_theta_delta: f32 = 0.0,
        pub cam_radius_delta: f32 = 0.0,
        pub seed: Option<u64> = None,
    }
}

impl MotionBlurSettingsNative {
    pub fn has_camera_motion(&self) -> bool {
        self.cam_phi_delta.abs() > 0.001
            || self.cam_theta_delta.abs() > 0.001
            || self.cam_radius_delta.abs() > 0.001
    }

    pub fn shutter_angle(&self) -> f32 {
        (self.shutter_close - self.shutter_open) * 360.0
    }

    pub fn interpolate_camera(&self, t: f32) -> (f32, f32, f32) {
        let shutter_t = self.shutter_open + t * (self.shutter_close - self.shutter_open);
        let phi_offset = self.cam_phi_delta * shutter_t;
        let theta_offset = self.cam_theta_delta * shutter_t;
        let radius_offset = self.cam_radius_delta * shutter_t;
        (phi_offset, theta_offset, radius_offset)
    }
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct LensEffectsSettingsNative {
        pub enabled: bool = false,
        pub distortion: f32 = 0.0,
        pub chromatic_aberration: f32 = 0.0,
        pub vignette_strength: f32 = 0.0,
        pub vignette_radius: f32 = 0.7,
        pub vignette_softness: f32 = 0.3,
    }
}

impl LensEffectsSettingsNative {
    pub fn has_any_effect(&self) -> bool {
        self.distortion.abs() > 0.001
            || self.chromatic_aberration.abs() > 0.001
            || self.vignette_strength > 0.001
    }
}
