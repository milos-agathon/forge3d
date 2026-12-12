//! Narrow Python acceptance seam for PROMETHEUS's stochastic AETHER reference.

use super::super::super::*;

py_signature! {
/// Run the independent GPU spectral atmosphere reference over a real DEM.
///
/// The returned `mean_xyz` is the unclipped per-pixel estimator and
/// `linear_rgb` is its untonemapped, non-negative public rendering form.
/// `variance` is the maximum per-pixel estimated variance of the sample-mean
/// luminance; the exact seed and SPP used by the dispatch are returned too.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hybrid_render_aether_spectral_reference(
    #[python] py: Python<'_>,
    heightmap: numpy::PyReadonlyArray2<'_, f32>,
    width: u32,
    height: u32,
    cam: &Bound<'_, PyDict>,
    spacing: (f32, f32) = (1.0, 1.0),
    exaggeration: f32 = 1.0,
    sun_azimuth_deg: f32 = 90.0,
    sun_elevation_deg: f32 = 10.0,
    sun_intensity: f32 = 20.0,
    turbidity: f32 = 2.0,
    ozone_du: f32 = 300.0,
    mie_g: f32 = 0.8,
    ground_albedo: f32 = 0.3,
    spp: u32 = 64u32,
    seed: u32 = 7u32,
    enabled: bool = true,
    variance_threshold: f32 = 1e-3,
    certificate: Option<Bound<'_, PyAny>> = None,
    cache: Option<Bound<'_, PyAny>> = None,
) -> PyResult<Py<PyAny>> {
    use crate::path_tracing::hybrid_compute::{AetherSpectralReferenceDesc, HybridPathTracer};
    use numpy::PyArray1;
    use std::sync::{Arc, Mutex};

    // Keep the pipeline graph alive across dispatches on the same device. On
    // Metal, recreating it between dispatches has caused command buffers to
    // complete without executing the selected entry point.
    static AETHER_REFERENCE_TRACER: Mutex<Option<(u64, Arc<HybridPathTracer>)>> =
        Mutex::new(None);

    // The acceptance reference is intentionally recomputed; accepting the
    // keyword keeps the CENSOR/ANAMNESIS public render contract uniform.
    let _ = cache;
    let capture =
        crate::core::certificate::begin_render_capture("hybrid_render_aether_spectral_reference");
    let context = crate::core::gpu::try_ctx_generation()?;
    let dem = heightmap.as_array();
    let (dem_height, dem_width) = (dem.shape()[0] as u32, dem.shape()[1] as u32);
    let vector = |key: &str, default: [f32; 3]| -> PyResult<[f32; 3]> {
        match cam.get_item(key)? {
            Some(value) => {
                let tuple: (f32, f32, f32) = value.extract()?;
                Ok([tuple.0, tuple.1, tuple.2])
            }
            None => Ok(default),
        }
    };
    let fov_y_deg = cam
        .get_item("fov_y")?
        .map(|value| value.extract::<f32>())
        .transpose()?
        .unwrap_or(20.0);
    let collect_timing = certificate
        .as_ref()
        .is_some_and(|value| !value.is_none() && !matches!(value.extract::<bool>(), Ok(false)));
    let desc = AetherSpectralReferenceDesc {
        heights: dem.iter().copied().collect(),
        dem_width,
        dem_height,
        spacing,
        exaggeration,
        cam_origin: vector("origin", [0.0, 1.0, 0.0])?,
        cam_look_at: vector("look_at", [1.0, 1.0, 0.0])?,
        cam_up: vector("up", [0.0, 1.0, 0.0])?,
        fov_y_deg,
        sun_azimuth_deg,
        sun_elevation_deg,
        sun_intensity,
        turbidity,
        ozone_du,
        mie_g,
        ground_albedo,
        width,
        height,
        seed,
        spp,
        enabled,
        variance_threshold,
        collect_timing,
    };
    let tracer = {
        let mut cached = AETHER_REFERENCE_TRACER
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match cached.as_ref() {
            Some((generation, tracer)) if *generation == context.number => Arc::clone(tracer),
            _ => {
                let tracer = Arc::new(HybridPathTracer::new_on(Arc::clone(&context))?);
                *cached = Some((context.number, Arc::clone(&tracer)));
                tracer
            }
        }
    };
    let output = tracer.render_aether_spectral_reference(&desc)?;
    let result = PyDict::new_bound(py);
    let mean_xyz = PyArray1::<f32>::from_vec_bound(py, output.mean_xyz).reshape([
        height as usize,
        width as usize,
        3,
    ])?;
    let rgb = PyArray1::<f32>::from_vec_bound(py, output.linear_rgb).reshape([
        height as usize,
        width as usize,
        3,
    ])?;
    result.set_item("mean_xyz", mean_xyz)?;
    result.set_item("linear_rgb", rgb)?;
    set_dict_fields!(result, output;
        variance, converged, seed, spp, terrain_primary_hits, gpu_resource_bytes
    );
    result.set_item("environment", "black")?;
    result.set_item("wavelength_count", crate::core::atmosphere::NUM_WAVELENGTHS)?;
    result.set_item("max_depth", 6u32)?;
    context.check_live()?;
    capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
    Ok(result.into_py(py))
}
}
