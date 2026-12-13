use crate::core::error::{OrError as _, runtime_context, string_context};
use super::*;

#[pyfunction]
pub(crate) fn _pt_render_gpu_mesh(
    py: Python<'_>,
    width: u32,
    height: u32,
    vertices: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    cam: &Bound<'_, PyAny>,
    seed: u32,
    frames: u32,
    lighting_type: &str,
    lighting_intensity: f32,
    lighting_azimuth: f32,
    lighting_elevation: f32,
    shadows: bool,
    shadow_intensity: f32,
) -> PyResult<Py<PyAny>> {
    use numpy::{PyArray1, PyReadonlyArray2};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};

    // Fallible first GPU touch: later ctx() calls cannot fail once this succeeds.
    crate::core::gpu::try_ctx()?;

    let verts_arr: PyReadonlyArray2<f32> = vertices.extract()
        .or_value_error("vertices must be a NumPy array with shape (N,3) float32")?;
    let idx_arr: PyReadonlyArray2<u32> = indices.extract()
        .or_value_error("indices must be a NumPy array with shape (M,3) uint32")?;

    let v = verts_arr.as_array();
    let i = idx_arr.as_array();
    reject_if! {
        via PyValueError::new_err;
        v.ndim() != 2 || v.shape()[1] != 3 => "vertices must have shape (N,3)",
        i.ndim() != 2 || i.shape()[1] != 3 => "indices must have shape (M,3)",
    }

    let mut verts: Vec<crate::sdf::hybrid::Vertex> = Vec::with_capacity(v.shape()[0]);
    push_each!(verts, for row in v.rows() => crate::sdf::hybrid::Vertex {
        position: [row[0], row[1], row[2]],
        _pad: 0.0,
    });

    let mut flat_idx: Vec<u32> = Vec::with_capacity(i.shape()[0] * 3);
    for row in i.rows() {
        flat_idx.push(row[0]);
        flat_idx.push(row[1]);
        flat_idx.push(row[2]);
    }

    let mut tris: Vec<crate::accel::types::Triangle> = Vec::with_capacity(i.shape()[0]);
    for row in i.rows() {
        let [iv0, iv1, iv2] = [0, 1, 2].map(|i| row[i] as usize);
        reject_if!(iv0 >= v.shape()[0] || iv1 >= v.shape()[0] || iv2 >= v.shape()[0] =>
            PyValueError::new_err("indices reference out-of-bounds vertex"));
        let v0 = [v[[iv0, 0]], v[[iv0, 1]], v[[iv0, 2]]];
        let v1 = [v[[iv1, 0]], v[[iv1, 1]], v[[iv1, 2]]];
        let v2 = [v[[iv2, 0]], v[[iv2, 1]], v[[iv2, 2]]];
        tris.push(crate::accel::types::Triangle::new(v0, v1, v2));
    }

    let options = crate::accel::types::BuildOptions::default();
    let bvh_handle =
        crate::accel::build_bvh(&tris, &options, crate::accel::GpuContext::NotAvailable)
            .map_err(runtime_context("BVH build failed"))?;

    let mut hybrid = crate::sdf::hybrid::HybridScene::mesh_only(verts, flat_idx, bvh_handle);

    let uniforms = camera_uniforms(cam, [width, height], [seed, frames], || {
        let aspect: f32 = cam
            .get_item("aspect")
            .ok()
            .and_then(|v| v.extract().ok())
            .unwrap_or((width as f32) / (height as f32));
        aspect
    })?;

    let lighting_type_id = match lighting_type.to_lowercase().as_str() {
        "flat" => 0u32,
        "lambertian" | "lambert" => 1u32,
        "phong" => 2u32,
        "blinn-phong" | "blinn_phong" | "blinnphong" => 3u32,
        _ => 1u32,
    };

    let azimuth_rad = lighting_azimuth.to_radians();
    let elevation_rad = lighting_elevation.to_radians();
    let light_dir = [
        azimuth_rad.cos() * elevation_rad.cos(),
        elevation_rad.sin(),
        azimuth_rad.sin() * elevation_rad.cos(),
    ];
    let len =
        (light_dir[0] * light_dir[0] + light_dir[1] * light_dir[1] + light_dir[2] * light_dir[2])
            .sqrt();
    let light_dir_normalized = select_value! {
        len > 1e-6 => [light_dir[0] / len, light_dir[1] / len, light_dir[2] / len];
        otherwise [0.0, 1.0, 0.0],
    };

    let lighting_uniforms = crate::path_tracing::hybrid_compute::LightingUniforms {
        light_dir: light_dir_normalized,
        lighting_type: lighting_type_id,
        light_color: [
            lighting_intensity,
            lighting_intensity * 0.95,
            lighting_intensity * 0.8,
        ],
        shadows_enabled: if shadows { 1 } else { 0 },
        ambient_color: [0.1, 0.12, 0.15],
        shadow_intensity,
        hdri_intensity: 0.0,
        hdri_rotation: 0.0,
        specular_power: 32.0,
        _pad: [0, 0, 0, 0, 0],
    };

    let params = crate::path_tracing::hybrid_compute::HybridTracerParams {
        base_uniforms: uniforms,
        lighting_uniforms,
        traversal_mode: crate::path_tracing::hybrid_compute::TraversalMode::MeshOnly,
        early_exit_distance: 0.01,
        shadow_softness: 4.0,
    };

    let rgba: Vec<u8> = {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let params = params.clone();
        let result = catch_unwind(AssertUnwindSafe(|| {
            hybrid.prepare_gpu_resources()
                .map_err(string_context("hybrid scene preparation failed"))?;
            let tracer = crate::path_tracing::hybrid_compute::HybridPathTracer::new()
                .map_err(string_context("hybrid path tracer creation failed"))?;
            tracer
                .render(width, height, &[], &hybrid, None, params)
                .map_err(string_context("hybrid path trace failed"))
        }));
        match result {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(error)) => return Err(PyRuntimeError::new_err(error)),
            Err(_) => {
                return Err(PyRuntimeError::new_err(
                    "hybrid GPU path tracer panicked; no fallback image was emitted",
                ))
            }
        }
    };

    let arr1 = PyArray1::<u8>::from_vec_bound(py, rgba);
    let arr3 = arr1.reshape([height as usize, width as usize, 4])?;
    Ok(arr3.into_py(py))
}
