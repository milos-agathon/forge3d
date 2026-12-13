use crate::core::error::{OrError as _, runtime_context};
use super::*;

#[pyfunction]
pub(crate) fn _pt_render_gpu(
    py: Python<'_>,
    width: u32,
    height: u32,
    scene: &Bound<'_, PyAny>,
    cam: &Bound<'_, PyAny>,
    seed: u32,
    _frames: u32,
) -> PyResult<Py<PyAny>> {
    use crate::path_tracing::compute::{PathTracerGPU, Sphere as PtSphere};

    let mut spheres: Vec<PtSphere> = Vec::new();
    if let Ok(seq) = scene.extract::<Vec<&PyAny>>() {
        for item in seq.iter() {
            let dict = item
                .downcast::<pyo3::types::PyDict>().or_value_error("scene items must be dicts")?;
            let center: (f32, f32, f32) = dict
                .get_item("center")?.or_value_error("sphere missing 'center'")?
                .extract()?;
            let radius: f32 = dict
                .get_item("radius")?.or_value_error("sphere missing 'radius'")?
                .extract()?;
            let albedo: (f32, f32, f32) = select_value! {
                let Some(value) = dict.get_item("albedo")? => value.extract()?;
                otherwise (0.8, 0.8, 0.8),
            };
            let metallic: f32 = select_value!(let Some(value) = dict.get_item("metallic")? =>
                value.extract()?; otherwise 0.0);
            let roughness: f32 = select_value!(let Some(value) = dict.get_item("roughness")? =>
                value.extract()?; otherwise 0.5);
            let emissive: (f32, f32, f32) = select_value! {
                let Some(value) = dict.get_item("emissive")? => value.extract()?;
                otherwise (0.0, 0.0, 0.0),
            };
            let ior: f32 = select_value!(let Some(value) = dict.get_item("ior")? =>
                value.extract()?; otherwise 1.0);
            let ax: f32 = select_value!(let Some(value) = dict.get_item("ax")? =>
                value.extract()?; otherwise 0.2);
            let ay: f32 = select_value!(let Some(value) = dict.get_item("ay")? =>
                value.extract()?; otherwise 0.2);

            spheres.push(PtSphere {
                center: [center.0, center.1, center.2],
                radius,
                albedo: [albedo.0, albedo.1, albedo.2],
                metallic,
                emissive: [emissive.0, emissive.1, emissive.2],
                roughness,
                ior,
                ax,
                ay,
                _pad1: 0.0,
            });
        }
    }

    let uniforms = camera_uniforms(cam, [width, height], [seed, 0], || {
        cam.get_item("aspect")
            .ok()
            .and_then(|value| value.extract().ok())
            .unwrap_or((width as f32) / (height as f32))
    })?;

    let rgba =
        std::panic::catch_unwind(|| PathTracerGPU::render(width, height, &spheres, uniforms))
            .or_runtime_error("GPU path tracer panicked; no fallback image was emitted")?
            .map_err(runtime_context("GPU path tracer failed"))?;
    let arr1 = PyArray1::<u8>::from_vec_bound(py, rgba);
    let arr3 = arr1.reshape([height as usize, width as usize, 4])?;
    Ok(arr3.into_py(py))
}
