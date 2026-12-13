use super::super::*;

mod aether_reference;
mod gpu;
mod gpu_mesh;
mod hybrid;
mod terrain_reference;

pub(crate) use aether_reference::*;
pub(crate) use gpu::*;
pub(crate) use gpu_mesh::*;
pub(crate) use hybrid::*;
pub(crate) use terrain_reference::*;

fn camera_uniforms(
    cam: &Bound<'_, PyAny>,
    [width, height]: [u32; 2],
    [seed_hi, seed_lo]: [u32; 2],
    read_aspect: impl FnOnce() -> f32,
) -> PyResult<crate::path_tracing::compute::Uniforms> {
    let origin: (f32, f32, f32) = cam.get_item("origin")?.extract()?;
    let look_at: (f32, f32, f32) = cam.get_item("look_at")?.extract()?;
    let up: (f32, f32, f32) = cam
        .get_item("up")
        .ok()
        .and_then(|value| value.extract().ok())
        .unwrap_or((0.0, 1.0, 0.0));
    let optional_float = |key, default| {
        cam.get_item(key)
            .ok()
            .and_then(|value| value.extract().ok())
            .unwrap_or(default)
    };
    let fov_y = optional_float("fov_y", 45.0);
    let aspect = read_aspect();
    let exposure = optional_float("exposure", 1.0);

    let origin_vec = Vec3::new(origin.0, origin.1, origin.2);
    let look_at_vec = Vec3::new(look_at.0, look_at.1, look_at.2);
    let up_vec = Vec3::new(up.0, up.1, up.2);
    let forward = (look_at_vec - origin_vec).normalize_or_zero();
    let right = forward.cross(up_vec).normalize_or_zero();
    let camera_up = right.cross(forward).normalize_or_zero();

    Ok(crate::path_tracing::compute::Uniforms {
        cam_origin: [origin.0, origin.1, origin.2],
        cam_fov_y: fov_y,
        cam_right: [right.x, right.y, right.z],
        cam_aspect: aspect,
        cam_up: [camera_up.x, camera_up.y, camera_up.z],
        cam_exposure: exposure,
        cam_forward: [forward.x, forward.y, forward.z],
        seed_hi,
        seed_lo,
        ..crate::path_tracing::compute::Uniforms::full_frame(width, height)
    })
}

pub(super) fn terrain_camera_vectors(cam: &Bound<'_, PyDict>) -> PyResult<[[f32; 3]; 3]> {
    let get_vec3 = |key: &str, default: [f32; 3]| -> PyResult<[f32; 3]> {
        match cam.get_item(key)? {
            Some(v) => {
                let t: (f32, f32, f32) = v.extract()?;
                Ok([t.0, t.1, t.2])
            }
            None => Ok(default),
        }
    };
    let cam_origin = get_vec3("origin", [0.0, 50.0, 120.0])?;
    let cam_look_at = get_vec3("look_at", [0.0, 0.0, 0.0])?;
    let cam_up = get_vec3("up", [0.0, 1.0, 0.0])?;
    Ok([cam_origin, cam_look_at, cam_up])
}

type EnvironmentPixels = (Vec<f32>, u32, u32);

pub(super) fn terrain_environment(
    env_map: Option<&numpy::PyReadonlyArray3<'_, f32>>,
) -> PyResult<Option<EnvironmentPixels>> {
    env_map
        .map(|arr| {
            let a = arr.as_array();
            reject_if!(a.shape()[2] != 3 => PyValueError::new_err("env_map must have shape (H, W, 3)"));
            Ok((
                a.iter().copied().collect(),
                a.shape()[1] as u32,
                a.shape()[0] as u32,
            ))
        })
        .transpose()
}
