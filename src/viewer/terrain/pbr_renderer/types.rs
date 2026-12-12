use crate::viewer::terrain::overlay::OverlayConfig;
use crate::viewer::viewer_enums::{for_each_viewer_effect, viewer_effect_with_wire_defaults};
use std::path::PathBuf;

// Only declarations with matching renderer fields, order, and defaults opt in.
macro_rules! matching_renderer_config {
    ($(#[$doc:meta])* $wire:ident => $viewer:ident [$parser:ident] as $renderer:ident $fields:tt) => {
        viewer_effect_with_wire_defaults! { $wire => $renderer $fields }
    };
    ($($other:tt)*) => {};
}

for_each_viewer_effect!(matching_renderer_config, matching_renderer_config);

settings_with_defaults! {
    /// Configuration for PBR terrain rendering mode
    #[derive(Debug, Clone)]
    pub struct ViewerTerrainPbrConfig {
        pub enabled: bool = false,
        pub hdr_path: Option<PathBuf> = None,
        pub ibl_intensity: f32 = 1.0,
        pub hdr_rotate_deg: f32 = 0.0,
        pub shadow_technique: String = "pcss".to_string(),
        pub shadow_map_res: u32 = 2048,
        pub exposure: f32 = 1.0,
        pub msaa: u32 = 1,
        pub normal_strength: f32 = 1.0,
        pub height_ao: HeightAoConfig = HeightAoConfig::default(),
        pub sun_visibility: SunVisConfig = SunVisConfig::default(),
        pub materials: MaterialLayerConfig = MaterialLayerConfig::default(),
        pub vector_overlay: VectorOverlayConfig = VectorOverlayConfig::default(),
        pub tonemap: TonemapConfig = TonemapConfig::default(),
        pub lens_effects: LensEffectsConfig = LensEffectsConfig::default(),
        pub dof: DofConfig = DofConfig::default(),
        pub motion_blur: MotionBlurConfig = MotionBlurConfig::default(),
        pub volumetrics: VolumetricsConfig = VolumetricsConfig::default(),
        pub denoise: DenoiseConfig = DenoiseConfig::default(),
        pub overlay: OverlayConfig = OverlayConfig::new(),
        pub debug_mode: u32 = 0,
    }
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct LensEffectsConfig {
        pub enabled: bool = false,
        pub vignette_strength: f32 = 0.0,
        pub vignette_radius: f32 = 0.7,
        pub vignette_softness: f32 = 0.3,
        pub distortion: f32 = 0.0,
        pub chromatic_aberration: f32 = 0.0,
    }
}

impl LensEffectsConfig {
    pub fn is_effectively_enabled(&self) -> bool {
        self.enabled
            && (self.distortion.abs() > 0.001
                || self.chromatic_aberration > 0.001
                || self.vignette_strength > 0.001)
    }
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct DofConfig {
        pub enabled: bool = false,
        pub focus_distance: f32 = 500.0,
        pub f_stop: f32 = 5.6,
        pub focal_length: f32 = 50.0,
        pub quality: u32 = 8,
        pub max_blur_radius: f32 = 32.0,
        pub blur_strength: f32 = 25.0,
        pub tilt_pitch: f32 = 0.0,
        pub tilt_yaw: f32 = 0.0,
    }
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct MotionBlurConfig {
        pub enabled: bool = false,
        pub samples: u32 = 16,
        pub shutter_open: f32 = 0.0,
        pub shutter_close: f32 = 0.5,
        pub cam_phi_delta: f32 = 0.0,
        pub cam_theta_delta: f32 = 0.0,
        pub cam_radius_delta: f32 = 0.0,
    }
}

#[derive(Debug, Clone)]
pub struct DensityVolumeConfig {
    pub preset: String,
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub resolution: [u32; 3],
    pub density_scale: f32,
    pub edge_softness: f32,
    pub noise_strength: f32,
    pub floor_offset: f32,
    pub ceiling: f32,
    pub plume_spread: f32,
    pub wind: [f32; 3],
    pub seed: u32,
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct VolumetricsConfig {
        pub enabled: bool = false,
        pub mode: String = "height".to_string(),
        pub density: f32 = 0.01,
        pub scattering: f32 = 0.5,
        pub absorption: f32 = 0.1,
        pub height_falloff: f32 = 0.01,
        pub light_shafts: bool = false,
        pub shaft_intensity: f32 = 1.0,
        pub steps: u32 = 32,
        pub half_res: bool = false,
        pub density_volumes: Vec<DensityVolumeConfig> = Vec::<DensityVolumeConfig>::new(),
    }
}

impl VolumetricsConfig {
    pub fn is_effectively_enabled(&self) -> bool {
        self.enabled && (self.density > 0.0001 || !self.density_volumes.is_empty())
    }
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct DenoiseConfig {
        pub enabled: bool = false,
        pub method: String = "atrous".to_string(),
        pub iterations: u32 = 3,
        pub sigma_color: f32 = 10.0,
    }
}
