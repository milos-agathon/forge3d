use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::viewer::scene_review::{
    ViewerRasterOverlayConfig, ViewerSceneVariantConfig, ViewerVectorOverlayLayerConfig,
};
use crate::viewer::viewer_enums::{
    ViewerDenoiseConfig, ViewerDensityVolumeConfig, ViewerDofConfig, ViewerHeightAoConfig,
    ViewerLensEffectsConfig, ViewerMaterialLayerConfig, ViewerMotionBlurConfig, ViewerSkyConfig,
    ViewerSunVisConfig, ViewerTerrainScatterBlendConfig, ViewerTerrainScatterContactConfig,
    ViewerTonemapConfig, ViewerVectorOverlayConfig, ViewerVectorVertex, ViewerVolumetricsConfig,
};

// Each omitted wire field has a viewer-specific fallback. Keep the optional wire
// record and its conversion together so the field order and types stay aligned.
macro_rules! viewer_effect_payload {
    ($(#[$doc:meta])* $wire:ident => $viewer:ident $([$parser:ident])? $(as $renderer:ident)? {
        $($field:ident: $ty:tt = $default:expr),+ $(,)?
    } $(with $list:ident: Vec<$item:ident> from $wire_item:ident [$read_item:ident])?) => {
        #[derive(Debug, Clone, Deserialize, Default)]
        #[serde(default)]
        pub struct $wire {
            $(pub $field: Option<$ty>,)+
            $(pub $list: Vec<$wire_item>,)?
        }

        impl $wire {
            pub(super) fn to_viewer(&self) -> $viewer {
                $viewer {
                    $($field: viewer_effect_payload!(@value self.$field, $ty, $default),)+
                    $($list: self.$list.iter().map($wire_item::to_viewer).collect(),)?
                }
            }
        }
    };
    (@value $field:expr, String, $default:expr) => {
        $field.clone().unwrap_or_else(|| $default.to_string())
    };
    (@value $field:expr, $ty:tt, $default:expr) => {
        $field.unwrap_or($default)
    };
}

crate::viewer::viewer_enums::for_each_viewer_effect!(viewer_effect_payload, viewer_effect_payload);

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct IpcTerrainScatterLevel {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub max_distance: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IpcHlodConfig {
    pub hlod_distance: f32,
    pub cluster_radius: f32,
    pub simplify_ratio: f32,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct IpcTerrainScatterBatch {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub color: Option<[f32; 4]>,
    #[serde(default)]
    pub max_draw_distance: Option<f32>,
    #[serde(default)]
    pub terrain_blend: Option<IpcTerrainScatterBlend>,
    #[serde(default)]
    pub terrain_contact: Option<IpcTerrainScatterContact>,
    #[serde(default)]
    pub transforms: Vec<[f32; 16]>,
    #[serde(default)]
    pub levels: Vec<IpcTerrainScatterLevel>,
    #[serde(default)]
    pub wind: Option<IpcScatterWind>,
    pub hlod: Option<IpcHlodConfig>,
}

fn default_speed() -> f32 {
    1.0
}
fn default_rigidity() -> f32 {
    0.5
}
fn default_bend_extent() -> f32 {
    1.0
}
fn default_gust_frequency() -> f32 {
    0.3
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct IpcScatterWind {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub direction_deg: f32,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub amplitude: f32,
    #[serde(default = "default_rigidity")]
    pub rigidity: f32,
    #[serde(default)]
    pub bend_start: f32,
    #[serde(default = "default_bend_extent")]
    pub bend_extent: f32,
    #[serde(default)]
    pub gust_strength: f32,
    #[serde(default = "default_gust_frequency")]
    pub gust_frequency: f32,
    #[serde(default)]
    pub fade_start: f32,
    #[serde(default)]
    pub fade_end: f32,
}

macro_rules! scene_review_payload {
    ($(#[$wire_attr:meta])* $wire:ident => $config:ident {
        $($(#[$attr:meta])* $field:ident: $ty:ty),+ $(,)?
    }) => {
        $(#[$wire_attr])*
        pub struct $wire {
            $($(#[$attr])* pub $field: $ty,)+
        }

        impl $wire {
            pub(super) fn to_viewer(&self) -> $config {
                $config { $($field: Clone::clone(&self.$field)),+ }
            }
        }
    };
}

crate::viewer::scene_review::scene_review_records!(scene_review_payload);

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct IpcSceneBaseState {
    pub preset: Option<Map<String, Value>>,
    pub raster_overlays: Vec<IpcRasterOverlaySpec>,
    pub vector_overlays: Vec<IpcSceneVectorOverlay>,
    pub labels: Vec<Map<String, Value>>,
    pub scatter_batches: Vec<IpcTerrainScatterBatch>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct IpcReviewLayer {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub raster_overlays: Vec<IpcRasterOverlaySpec>,
    #[serde(default)]
    pub vector_overlays: Vec<IpcSceneVectorOverlay>,
    #[serde(default)]
    pub labels: Vec<Map<String, Value>>,
    #[serde(default)]
    pub scatter_batches: Vec<IpcTerrainScatterBatch>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct IpcSceneReviewState {
    pub base_state: IpcSceneBaseState,
    pub review_layers: Vec<IpcReviewLayer>,
    pub variants: Vec<IpcSceneVariant>,
    pub active_variant_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ViewerStats {
    pub adapter_name: String,
    pub adapter_vendor: u32,
    pub adapter_device: u32,
    pub adapter_backend: String,
    pub adapter_device_type: String,
    pub adapter_driver: String,
    pub adapter_driver_info: String,
    pub vb_ready: bool,
    pub vertex_count: u32,
    pub index_count: u32,
    pub scene_has_mesh: bool,
    pub transform_version: u64,
    pub transform_is_identity: bool,
    pub active_camera: String,
    pub camera_anchor_origin: [f64; 3],
    pub camera_rebase_count: u64,
    pub history_invalidation_count: u64,
    pub last_vector_source_delta: [f64; 3],
    pub last_vector_packed_delta: [f32; 3],
    pub vector_source_bytes: u64,
    pub vector_render_cache_bytes: u64,
    pub vector_gpu_bytes: u64,
    pub vector_gpu_allocation_ids: Vec<u64>,
    pub vector_bvh_cpu_bytes: u64,
    pub frame_count: u64,
    /// Latest command revision that completed validation and publication.
    pub applied_command_revision: u64,
    /// Applied revision observed by the latest submitted/presented frame.
    pub rendered_frame_revision: u64,
    pub taa_enabled: bool,
    pub taa_history_valid: bool,
    pub ssgi_enabled: bool,
    pub ssgi_temporal_enabled: bool,
    pub ssgi_history_valid: bool,
    pub ssr_enabled: bool,
    pub ssr_history_valid: bool,
    pub fog_enabled: bool,
    pub fog_history_valid: bool,
    /// TAA-A, TAA-B, SSGI, SSR, fog-full, fog-half ledger identities.
    pub temporal_history_allocation_ids: [u64; 6],
    pub terrain_revision: u64,
    pub terrain_heightmap_allocation_id: u64,
    pub terrain_heightmap_bytes: u64,
    pub terrain_shadow_binding_revision: u64,
    pub point_cloud_point_count: u64,
    pub point_cloud_visible_point_count: u64,
    pub point_cloud_source_bytes: u64,
    pub point_cloud_render_cache_bytes: u64,
    pub point_cloud_gpu_instance_bytes: u64,
    pub point_cloud_gpu_instance_id: u64,
    pub tracked_buffer_count: u32,
    pub tracked_texture_count: u32,
    pub tracked_total_bytes: u64,
    pub host_visible_bytes: u64,
    pub peak_host_visible_bytes: u64,
    pub host_visible_limit_bytes: u64,
    pub within_host_visible_budget: bool,
    pub media_diagnostics: Option<serde_json::Value>,
    pub media_render_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TerrainVolumetricsVolumeReport {
    pub preset: String,
    pub center: [f32; 3],
    pub size: [f32; 3],
    pub resolution: [u32; 3],
    pub atlas_offset: [u32; 3],
    pub voxel_count: u64,
}

settings_with_defaults! {
    #[derive(Debug, Clone, Serialize)]
    pub struct TerrainVolumetricsReport {
        pub active_volume_count: u32 = 0,
        pub atlas_dimensions: [u32; 3] = [0, 0, 0],
        pub total_voxels: u64 = 0,
        pub texture_bytes: u64 = 0,
        /// Process-local ledger identity of the live atlas texture (zero if absent).
        pub atlas_allocation_id: u64 = 0,
        pub memory_budget_bytes: u64 = 16 * 1024 * 1024,
        pub raymarch_steps: u32 = 0,
        pub half_res: bool = false,
        pub volumes: Vec<TerrainVolumetricsVolumeReport> = Vec::new(),
    }
}

crate::core::record_with_constructor! {
    #[derive(Debug, Clone, Serialize)]
    pub struct BundleRequest {
        pub pending: bool = false,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub path: Option<String> = None,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub name: Option<String> = None,
    }

    pub fn none();
}

impl BundleRequest {
    pub fn save(path: String, name: Option<String>) -> Self {
        Self {
            pending: true,
            path: Some(path),
            name,
        }
    }

    pub fn load(path: String) -> Self {
        Self {
            pending: true,
            path: Some(path),
            name: None,
        }
    }
}
