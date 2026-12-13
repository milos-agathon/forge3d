mod core;
mod scene_review;
mod terrain;

use crate::viewer::viewer_enums::ViewerCmd;

use super::request::IpcRequest;

pub fn ipc_request_to_viewer_cmd(req: &IpcRequest) -> Result<Option<ViewerCmd>, String> {
    return_if!(matches!(
        req,
        IpcRequest::GetStats
            | IpcRequest::PollPickEvents
            | IpcRequest::GetLassoState
            | IpcRequest::ListSceneVariants
            | IpcRequest::ListReviewLayers
            | IpcRequest::GetActiveSceneVariant
            | IpcRequest::PollPendingBundleSave
            | IpcRequest::PollPendingBundleLoad
    ) => Ok(None));

    apply_if! {
        let Some(cmd) = req.direct_command() => return Ok(Some(cmd)),
        let Some(cmd) = core::to_viewer_cmd(req) => return Ok(Some(cmd)),
        let Some(cmd) = terrain::to_viewer_cmd(req)? => return Ok(Some(cmd)),
        let Some(cmd) = scene_review::to_viewer_cmd(req)? => return Ok(Some(cmd)),
    }

    Err(format!("Unhandled IPC request: {req:?}"))
}
