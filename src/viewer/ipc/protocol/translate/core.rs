use crate::viewer::viewer_enums::ViewerCmd;

use super::super::request::IpcRequest;

pub(super) fn to_viewer_cmd(req: &IpcRequest) -> Option<ViewerCmd> {
    match req {
        IpcRequest::SetTaaEnabled { enabled } => {
            Some(ViewerCmd::SetTaaEnabled { enabled: *enabled })
        }
        IpcRequest::GetTaaStatus => Some(ViewerCmd::GetTaaStatus),
        IpcRequest::LoadObj { path } => Some(ViewerCmd::LoadObj(path.clone())),
        IpcRequest::LoadGltf { path } => Some(ViewerCmd::LoadGltf(path.clone())),
        IpcRequest::CamLookat { eye, target, up } => Some(ViewerCmd::SetCamLookAt {
            eye: *eye,
            target: *target,
            up: *up,
        }),
        IpcRequest::SetFov { deg } => Some(ViewerCmd::SetFov(*deg)),
        IpcRequest::LitSun {
            azimuth_deg,
            elevation_deg,
        } => Some(ViewerCmd::SetSunDirection {
            azimuth_deg: *azimuth_deg,
            elevation_deg: *elevation_deg,
        }),
        IpcRequest::LitIbl { path, intensity } => Some(ViewerCmd::SetIbl {
            path: path.clone(),
            intensity: *intensity,
        }),
        IpcRequest::SetZScale { value } => Some(ViewerCmd::SetZScale(*value)),
        IpcRequest::Snapshot {
            path,
            width,
            height,
        } => Some(ViewerCmd::SnapshotWithSize {
            path: path.clone(),
            width: *width,
            height: *height,
        }),
        IpcRequest::Close => Some(ViewerCmd::Quit),
        _ => None,
    }
}
