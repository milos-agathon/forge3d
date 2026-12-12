use serde::Serialize;

use super::payloads::{BundleRequest, TerrainVolumetricsReport, ViewerStats};
use crate::viewer::scene_review::{ReviewLayerSummary, SceneVariantSummary};

// Each successful payload has one optional wire field and a constructor that sets it.
macro_rules! ipc_response {
    ($($field:ident: $ty:ty => $constructor:ident($arg:ident)),+ $(,)?) => {
        #[derive(Debug, Clone, Serialize)]
        pub struct IpcResponse {
            pub ok: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub error: Option<String>,
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $field: Option<$ty>,
            )+
        }

        impl IpcResponse {
            pub fn success() -> Self {
                Self { ok: true, error: None, $($field: None,)+ }
            }

            $(
                pub fn $constructor($arg: $ty) -> Self {
                    Self { $field: Some($arg), ..Self::success() }
                }
            )+
        }
    };
}

ipc_response! {
    id: u64 => with_id(id),
    stats: ViewerStats => with_stats(stats),
    pick_events: Vec<crate::picking::PickEvent> => with_pick_events(events),
    lasso_state: String => with_lasso_state(state),
    bundle_request: BundleRequest => with_bundle_request(req),
    terrain_volumetrics_report: TerrainVolumetricsReport => with_terrain_volumetrics_report(report),
    scene_variants: Vec<SceneVariantSummary> => with_scene_variants(scene_variants),
    review_layers: Vec<ReviewLayerSummary> => with_review_layers(review_layers),
    active_scene_variant: Option<String> => with_active_scene_variant(active_scene_variant),
}

impl IpcResponse {
    pub fn error(msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(msg.into()),
            ..Self::success()
        }
    }
}
