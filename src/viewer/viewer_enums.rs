// src/viewer/viewer_enums.rs
// Enum types for the interactive viewer
// RELEVANT FILES: src/viewer/mod.rs

mod commands;
mod config;
mod modes;

// Keep key command names visible in this orchestrator because a few contract
// tests assert their presence in this file specifically.
// ViewerCmd variants include: SetTaaEnabled, GetTaaStatus.
pub use commands::ViewerCmd;
pub(super) use config::{for_each_viewer_effect, viewer_effect_with_wire_defaults};
pub use config::{
    ViewerDenoiseConfig, ViewerDensityVolumeConfig, ViewerDofConfig, ViewerHeightAoConfig,
    ViewerLensEffectsConfig, ViewerMaterialLayerConfig, ViewerMotionBlurConfig, ViewerSkyConfig,
    ViewerSunVisConfig, ViewerTerrainScatterBatchConfig, ViewerTerrainScatterBlendConfig,
    ViewerTerrainScatterContactConfig, ViewerTerrainScatterLevelConfig, ViewerTonemapConfig,
    ViewerVectorOverlayConfig, ViewerVectorVertex, ViewerVolumetricsConfig,
};
pub use modes::{parse_gi_viz_mode_token, CaptureKind, FogMode, VizMode};
