use crate::viewer::scene_review::{
    ViewerReviewLayerConfig, ViewerSceneBaseStateConfig, ViewerSceneReviewStateConfig,
};
use crate::viewer::viewer_enums::{ViewerCmd, ViewerTerrainScatterBatchConfig};

use super::super::payloads::{
    IpcRasterOverlaySpec, IpcReviewLayer, IpcSceneBaseState, IpcSceneReviewState, IpcSceneVariant,
    IpcSceneVectorOverlay, IpcTerrainScatterBatch,
};
use super::super::request::IpcRequest;
use super::terrain::map_terrain_scatter_batch;

pub(super) fn to_viewer_cmd(req: &IpcRequest) -> Result<Option<ViewerCmd>, String> {
    match req {
        IpcRequest::SetSceneReviewState { state } => Ok(Some(ViewerCmd::SetSceneReviewState {
            state: map_scene_review_state(state)?,
        })),
        _ => Ok(None),
    }
}

fn map_scene_review_state(
    config: &IpcSceneReviewState,
) -> Result<ViewerSceneReviewStateConfig, String> {
    let state = ViewerSceneReviewStateConfig {
        base_state: map_base_state(&config.base_state)?,
        review_layers: crate::util::try_map_vec(
            config.review_layers.iter().enumerate(),
            |(index, layer)| map_review_layer(layer, index),
        )?,
        variants: crate::util::map_vec(config.variants.iter(), IpcSceneVariant::to_viewer),
        active_variant_id: config.active_variant_id.clone(),
    };
    state.validate()?;
    Ok(state)
}

fn map_base_state(config: &IpcSceneBaseState) -> Result<ViewerSceneBaseStateConfig, String> {
    Ok(ViewerSceneBaseStateConfig {
        preset: config.preset.clone(),
        raster_overlays: crate::util::map_collect(
            config.raster_overlays.iter(),
            IpcRasterOverlaySpec::to_viewer,
        ),
        vector_overlays: crate::util::map_collect(
            config.vector_overlays.iter(),
            IpcSceneVectorOverlay::to_viewer,
        ),
        labels: config.labels.clone(),
        scatter_batches: map_scatter_batches(&config.scatter_batches, "base_state")?,
    })
}

fn map_review_layer(
    config: &IpcReviewLayer,
    layer_index: usize,
) -> Result<ViewerReviewLayerConfig, String> {
    Ok(ViewerReviewLayerConfig {
        id: config.id.clone(),
        name: config.name.clone(),
        description: config.description.clone(),
        raster_overlays: crate::util::map_collect(
            config.raster_overlays.iter(),
            IpcRasterOverlaySpec::to_viewer,
        ),
        vector_overlays: crate::util::map_collect(
            config.vector_overlays.iter(),
            IpcSceneVectorOverlay::to_viewer,
        ),
        labels: config.labels.clone(),
        scatter_batches: map_scatter_batches(
            &config.scatter_batches,
            format_args!("review layer {layer_index}"),
        )?,
    })
}

fn map_scatter_batches(
    batches: &[IpcTerrainScatterBatch],
    context: impl std::fmt::Display,
) -> Result<Vec<ViewerTerrainScatterBatchConfig>, String> {
    crate::util::map_collect(batches.iter().enumerate(), |(index, batch)| {
        map_terrain_scatter_batch(batch, index).map_err(|error| format!("{context}: {error}"))
    })
}
