use crate::geometry::MeshBuffers;
#[cfg(feature = "enable-gpu-instancing")]
use crate::terrain::scatter::ScatterWindSettingsNative;

/// Legacy eight-lane vector IPC row with typed storage:
/// XYZ=f64, RGBA=f32, feature ID=u32.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewerVectorVertex {
    pub position: [f64; 3],
    pub color: [f32; 4],
    pub feature_id: u32,
}

impl<'de> serde::Deserialize<'de> for ViewerVectorVertex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let lanes = <Vec<f64> as serde::Deserialize>::deserialize(deserializer)?;
        reject_if! {
            via serde::de::Error::custom;
            lanes.len() != 8 =>
                format!("vector vertex must contain exactly 8 lanes, got {}", lanes.len()),
            lanes[..7].iter().any(|value| !value.is_finite()) => "vector XYZ/RGBA lanes must be finite",
            lanes[3..7].iter().any(|value| !(0.0..=1.0).contains(value)) =>
                "vector RGBA lanes must be finite values in [0, 1]",
        }
        let id = lanes[7];
        if !id.is_finite() || id < 0.0 || id.fract() != 0.0 || id > f64::from(u32::MAX) {
            return Err(serde::de::Error::custom(
                "vector feature ID must be an integer in [0, u32::MAX]",
            ));
        }
        let rgb = glam::DVec3::new(lanes[3], lanes[4], lanes[5]).as_vec3();
        let alpha = lanes[6] as f32;
        Ok(Self {
            position: [lanes[0], lanes[1], lanes[2]],
            color: [rgb.x, rgb.y, rgb.z, alpha],
            feature_id: id as u32,
        })
    }
}

#[cfg(test)]
mod vector_vertex_tests {
    use super::ViewerVectorVertex;

    #[test]
    fn legacy_eight_lane_shape_preserves_earth_scale_xyz_and_typed_id() {
        let vertex: ViewerVectorVertex = serde_json::from_str(
            "[6378137.001,500000.002,-5500000.003,1.0,0.5,0.25,1.0,4294967295]",
        )
        .unwrap();
        assert_eq!(
            vertex.position,
            [6_378_137.001, 500_000.002, -5_500_000.003]
        );
        assert_eq!(vertex.color, [1.0, 0.5, 0.25, 1.0]);
        assert_eq!(vertex.feature_id, u32::MAX);
    }

    #[test]
    fn malformed_lengths_and_ids_are_rejected_by_the_custom_visitor() {
        for json in [
            "[0,0,0,1,1,1,1]",
            "[0,0,0,1,1,1,1,1,9]",
            "[0,0,0,1,1,1,1,1.5]",
            "[0,0,0,1,1,1,1,-1]",
            "[0,0,0,1,1,1,1,4294967296]",
        ] {
            assert!(
                serde_json::from_str::<ViewerVectorVertex>(json).is_err(),
                "{json}"
            );
        }
    }

    #[test]
    fn rgba_overflow_and_out_of_domain_values_are_rejected() {
        for json in [
            "[0,0,0,1e300,0,0,1,1]",
            "[0,0,0,-0.001,0,0,1,1]",
            "[0,0,0,1.001,0,0,1,1]",
            "[0,0,0,1,0,0,2,1]",
        ] {
            assert!(
                serde_json::from_str::<ViewerVectorVertex>(json).is_err(),
                "accepted invalid RGBA row {json}"
            );
        }
    }
}

// The wire defaults below apply to omitted IPC fields. Scene presets start from
// the command type’s Rust Default and keep it when a field is missing or malformed.
macro_rules! for_each_viewer_effect {
    ($define:ident, $with_wire_defaults:ident) => {
        $define! {
            /// Heightfield ray-traced AO configuration for viewer
            IpcHeightAoConfig => ViewerHeightAoConfig [parse_height_ao_config] as HeightAoConfig {
                enabled: bool = false,
                directions: u32 = 6,
                steps: u32 = 16,
                max_distance: f32 = 200.0,
                strength: f32 = 1.0,
                resolution_scale: f32 = 0.5,
            }
        }
        $define! {
            /// Heightfield ray-traced sun visibility configuration for viewer
            IpcSunVisConfig => ViewerSunVisConfig [parse_sun_visibility_config] as SunVisConfig {
                enabled: bool = false,
                mode: String = "soft",
                samples: u32 = 4,
                steps: u32 = 24,
                max_distance: f32 = 400.0,
                softness: f32 = 1.0,
                bias: f32 = 0.01,
                resolution_scale: f32 = 0.5,
            }
        }
        $define! {
            /// M4: Material layer configuration for viewer
            IpcMaterialLayerConfig => ViewerMaterialLayerConfig [parse_materials_config] as MaterialLayerConfig {
                snow_enabled: bool = false,
                snow_altitude_min: f32 = 2500.0,
                snow_altitude_blend: f32 = 200.0,
                snow_slope_max: f32 = 45.0,
                rock_enabled: bool = false,
                rock_slope_min: f32 = 45.0,
                wetness_enabled: bool = false,
                wetness_strength: f32 = 0.3,
            }
        }
        $define! {
            /// M5: Vector overlay configuration for viewer
            IpcVectorOverlayConfig => ViewerVectorOverlayConfig [parse_vector_overlay_config] as VectorOverlayConfig {
                depth_test: bool = false,
                depth_bias: f32 = 0.001,
                halo_enabled: bool = false,
                halo_width: f32 = 2.0,
                halo_color: [f32; 4] = [0.0, 0.0, 0.0, 0.5],
            }
        }
        $define! {
            /// M3: Depth of Field configuration for viewer
            IpcDofConfig => ViewerDofConfig [parse_dof_config] {
                enabled: bool = false,
                f_stop: f32 = 5.6,
                focus_distance: f32 = 100.0,
                focal_length: f32 = 50.0,
                tilt_pitch: f32 = 0.0,
                tilt_yaw: f32 = 0.0,
                quality: String = "medium",
            }
        }
        $define! {
            /// M4: Motion blur configuration for viewer
            IpcMotionBlurConfig => ViewerMotionBlurConfig [parse_motion_blur_config] {
                enabled: bool = false,
                samples: u32 = 8,
                shutter_open: f32 = 0.0,
                shutter_close: f32 = 0.5,
                cam_phi_delta: f32 = 0.0,
                cam_theta_delta: f32 = 0.0,
                cam_radius_delta: f32 = 0.0,
            }
        }
        $define! {
            /// M5: Lens effects configuration for viewer
            IpcLensEffectsConfig => ViewerLensEffectsConfig [parse_lens_effects_config] {
                enabled: bool = false,
                distortion: f32 = 0.0,
                chromatic_aberration: f32 = 0.0,
                vignette_strength: f32 = 0.0,
                vignette_radius: f32 = 0.7,
                vignette_softness: f32 = 0.3,
            }
        }
        $define! {
            /// M5: Denoise configuration for viewer
            IpcDenoiseConfig => ViewerDenoiseConfig [parse_denoise_config] {
                enabled: bool = false,
                method: String = "atrous",
                iterations: u32 = 3,
                sigma_color: f32 = 0.1,
            }
        }
        $with_wire_defaults! {
            /// M6: Tonemap configuration for viewer
            IpcTonemapConfig => ViewerTonemapConfig [parse_tonemap_config] as TonemapConfig {
                operator: String = "aces",
                white_point: f32 = 4.0,
                white_balance_enabled: bool = false,
                temperature: f32 = 6500.0,
                tint: f32 = 0.0,
            }
        }
        $define! {
            /// M6: Volumetrics configuration for viewer
            IpcDensityVolumeConfig => ViewerDensityVolumeConfig [parse_density_volume_config] {
                preset: String = "valley_fog",
                center: [f32; 3] = [0.0, 0.0, 0.0],
                size: [f32; 3] = [128.0, 64.0, 128.0],
                resolution: [u32; 3] = [64, 32, 64],
                density_scale: f32 = 1.0,
                edge_softness: f32 = 0.25,
                noise_strength: f32 = 0.35,
                floor_offset: f32 = 0.0,
                ceiling: f32 = 0.4,
                plume_spread: f32 = 0.35,
                wind: [f32; 3] = [0.25, 1.0, 0.0],
                seed: u32 = 0,
            }
        }
        $define! {
            /// M6: Volumetrics configuration for viewer
            IpcVolumetricsConfig => ViewerVolumetricsConfig [parse_volumetrics_config] {
                enabled: bool = false,
                mode: String = "uniform",
                density: f32 = 0.01,
                height_falloff: f32 = 0.1,
                scattering: f32 = 0.5,
                absorption: f32 = 0.1,
                light_shafts: bool = false,
                shaft_intensity: f32 = 1.0,
                steps: u32 = 32,
                half_res: bool = false,
            } with density_volumes: Vec<ViewerDensityVolumeConfig> from IpcDensityVolumeConfig [parse_density_volume_config]
        }
        $with_wire_defaults! {
            /// M6: Sky configuration for viewer
            IpcSkyConfig => ViewerSkyConfig [parse_sky_config] {
                enabled: bool = false,
                turbidity: f32 = 2.0,
                ground_albedo: f32 = 0.3,
                sun_intensity: f32 = 1.0,
                aerial_perspective: bool = true,
                sky_exposure: f32 = 1.0,
            }
        }
        $with_wire_defaults! {
            IpcTerrainScatterBlend => ViewerTerrainScatterBlendConfig {
                enabled: bool = false,
                bury_depth: f32 = 0.75,
                fade_distance: f32 = 2.5,
            }
        }
        $with_wire_defaults! {
            IpcTerrainScatterContact => ViewerTerrainScatterContactConfig {
                enabled: bool = false,
                distance: f32 = 3.0,
                strength: f32 = 0.35,
                vertical_weight: f32 = 0.65,
            }
        }
    };
}
pub(in crate::viewer) use for_each_viewer_effect;

macro_rules! viewer_effect_config {
    ($(#[$doc:meta])* $wire:ident => $viewer:ident [$parser:ident] $(as $renderer:ident)? {
        $($field:ident: $ty:tt = $default:expr),+ $(,)?
    } $(with $list:ident: Vec<$item:ident> from $wire_item:ident [$read_item:ident])?) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Default)]
        pub struct $viewer {
            $(pub $field: $ty,)+
            $(pub $list: Vec<$item>,)?
        }
    };
}

// These settings also use the wire fallback for their Rust defaults.
macro_rules! viewer_effect_with_wire_defaults {
    ($(#[$doc:meta])* $wire:ident => $viewer:ident $([$parser:ident])? $(as $renderer:ident)? {
        $($field:ident: $ty:tt = $default:expr),+ $(,)?
    }) => {
        settings_with_defaults! {
            $(#[$doc])*
            #[derive(Debug, Clone)]
            pub struct $viewer {
                $(pub $field: $ty = viewer_effect_with_wire_defaults!(@value $ty, $default),)+
            }
        }
    };
    (@value String, $default:expr) => { $default.to_string() };
    (@value $ty:tt, $default:expr) => { $default };
}

pub(in crate::viewer) use viewer_effect_with_wire_defaults;

for_each_viewer_effect!(viewer_effect_config, viewer_effect_with_wire_defaults);

#[derive(Debug, Clone, Default)]
pub struct ViewerTerrainScatterLevelConfig {
    pub mesh: MeshBuffers,
    pub max_distance: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct ViewerTerrainScatterBatchConfig {
    pub name: Option<String>,
    pub color: [f32; 4],
    pub max_draw_distance: Option<f32>,
    pub terrain_blend: ViewerTerrainScatterBlendConfig,
    pub terrain_contact: ViewerTerrainScatterContactConfig,
    pub transforms: Vec<[f32; 16]>,
    pub levels: Vec<ViewerTerrainScatterLevelConfig>,
    #[cfg(feature = "enable-gpu-instancing")]
    pub wind: ScatterWindSettingsNative,
    #[cfg(feature = "enable-gpu-instancing")]
    pub hlod_config: Option<crate::terrain::scatter::HlodConfig>,
}
