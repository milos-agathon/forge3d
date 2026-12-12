use crate::viewer::{viewer_enums::ViewerCmd, Viewer};

pub(crate) fn handle_cmd(viewer: &mut Viewer, cmd: &ViewerCmd) -> bool {
    match cmd {
        ViewerCmd::SetSceneReviewState { state } => {
            if let Err(err) = viewer.set_scene_review_state(state.clone()) {
                eprintln!("[scene_review] failed to install review state: {err}");
                viewer.reject_command(format!("scene_review_transaction_failed: {err}"));
            };
        }
        ViewerCmd::ApplySceneVariant { variant_id } => {
            if let Err(err) = viewer.apply_scene_variant(variant_id) {
                eprintln!("[scene_review] failed to apply variant '{variant_id}': {err}");
                viewer.reject_command(format!("scene_variant_transaction_failed: {err}"));
            };
        }
        ViewerCmd::SetReviewLayerVisible { layer_id, visible } => {
            if let Err(err) = viewer.set_review_layer_visible(layer_id, *visible) {
                eprintln!(
                    "[scene_review] failed to set layer '{layer_id}' visible={visible}: {err}"
                );
                viewer.reject_command(format!("review_layer_transaction_failed: {err}"));
            };
        }
        _ => return false,
    }
    true
}
