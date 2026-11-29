// src/py_functions/path_tracing/terrain_reference.rs
// PROMETHEUS Python seam: GPU-backed converged terrain path-traced reference
// rooted in HybridPathTracer::render_terrain_reference. This is the honest
// GPU entry point â€” the legacy `hybrid_render` stays a CPU/SDF compatibility
// wrapper and never claimed to reach the GPU path.
// RELEVANT FILES: src/path_tracing/hybrid_compute/render_terrain.rs,
//                 python/forge3d/path_tracing.py

use super::super::super::*;
use pyo3::types::PyMapping;

#[cfg(feature = "extension-module")]
type CategoricalTerrainInput = (
    Py<numpy::PyArray2<u32>>, Vec<[u8; 4]>, Vec<i64>, Vec<i64>, Option<f64>, bool,
);

#[cfg(feature = "extension-module")]
fn extract_sun_color(obj: &Bound<'_, PyAny>) -> PyResult<[f32; 3]> {
    let reject =
        || PyValueError::new_err("sun_color must be exactly three finite, non-negative numbers");
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyMemoryView>()
    {
        return Err(reject());
    }

    let mut out = [0.0f32; 3];
    let mut count = 0usize;
    for item in obj.iter().map_err(|_| reject())? {
        let item = item.map_err(|_| reject())?;
        if count == 3
            || item.is_instance_of::<PyString>()
            || item.is_instance_of::<PyBytes>()
            || item.is_instance_of::<PyByteArray>()
            || item.is_instance_of::<PyMemoryView>()
        {
            return Err(reject());
        }
        out[count] = item.extract::<f32>().map_err(|_| reject())?;
        count += 1;
    }
    if count != 3 || out.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(reject());
    }
    Ok(out)
}

#[cfg(feature = "extension-module")]
fn extract_atmosphere_lut_handle(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<crate::core::atmosphere::AtmosphereLutHandle>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }

    let extract_handle = |value: &Bound<'_, PyAny>| {
        value
            .extract::<PyRef<'_, crate::py_types::PyAtmosphereLutHandle>>()
            .map(|handle| handle.core_handle().clone())
            .map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "atmosphere.lut_handle must be an AtmosphereLutHandle returned by atmosphere_bake_luts()",
                )
            })
    };
    if let Ok(handle) = obj.extract::<PyRef<'_, crate::py_types::PyAtmosphereLutHandle>>() {
        return Ok(Some(handle.core_handle().clone()));
    }

    let mapping = obj.downcast::<PyMapping>().ok();
    let is_mapping = mapping.is_some();
    if let Some(mapping) = mapping {
        const ALLOWED_KEYS: [&str; 7] = [
            "enabled",
            "lut_handle",
            "turbidity",
            "ozone_du",
            "mie_g",
            "ground_albedo",
            "scattering_orders",
        ];
        for key in mapping.keys()?.iter()? {
            let key = key?;
            let key = key.extract::<String>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err("atmosphere mapping keys must be strings")
            })?;
            if !ALLOWED_KEYS.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "unknown atmosphere setting {key:?}; expected one of {}",
                    ALLOWED_KEYS.join(", ")
                )));
            }
        }
    }
    let item = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        if let Ok(mapping) = obj.downcast::<PyMapping>() {
            match mapping.get_item(name) {
                Ok(value) => Ok(Some(value)),
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyKeyError>(obj.py()) => {
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        } else {
            match obj.getattr(name) {
                Ok(value) => Ok(Some(value)),
                Err(error)
                    if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) =>
                {
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        }
    };
    let enabled_value = item("enabled")?;
    let lut_handle_value = item("lut_handle")?;
    let turbidity_value = item("turbidity")?;
    let ozone_du_value = item("ozone_du")?;
    let mie_g_value = item("mie_g")?;
    let ground_albedo_value = item("ground_albedo")?;
    let scattering_orders_value = item("scattering_orders")?;
    if !is_mapping
        && [
            enabled_value.as_ref(),
            lut_handle_value.as_ref(),
            turbidity_value.as_ref(),
            ozone_du_value.as_ref(),
            mie_g_value.as_ref(),
            ground_albedo_value.as_ref(),
            scattering_orders_value.as_ref(),
        ]
        .iter()
        .all(|value| value.is_none())
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "atmosphere must be an AtmosphereLutHandle, a mapping, or an object with recognized AETHER settings",
        ));
    }
    if enabled_value
        .map(|value| value.extract::<bool>())
        .transpose()?
        == Some(false)
    {
        return Ok(None);
    }

    if let Some(value) = lut_handle_value.filter(|value| !value.is_none()) {
        let handle = extract_handle(&value)?;
        let config = handle.config();
        let float_fields = [
            ("turbidity", turbidity_value.as_ref(), config.turbidity),
            ("ozone_du", ozone_du_value.as_ref(), config.ozone_du),
            ("mie_g", mie_g_value.as_ref(), config.mie_g),
            (
                "ground_albedo",
                ground_albedo_value.as_ref(),
                config.ground_albedo,
            ),
        ];
        for (name, value, expected) in float_fields {
            if let Some(value) = value {
                let supplied = value.extract::<f32>()?;
                if supplied.to_bits() != expected.to_bits() {
                    return Err(PyValueError::new_err(format!(
                        "atmosphere.{name}={supplied} does not match the exact LUT handle value {expected}; refusing to substitute or relabel transport"
                    )));
                }
            }
        }
        if let Some(value) = scattering_orders_value {
            let supplied = value.extract::<u32>()?;
            if supplied != config.scattering_orders {
                return Err(PyValueError::new_err(format!(
                    "atmosphere.scattering_orders={supplied} does not match the exact LUT handle value {}; refusing to substitute or relabel transport",
                    config.scattering_orders
                )));
            }
        }
        return Ok(Some(handle));
    }

    let mut config = crate::core::atmosphere::AtmosphereConfig::default();
    if let Some(value) = turbidity_value {
        config.turbidity = value.extract()?;
    }
    if let Some(value) = ozone_du_value {
        config.ozone_du = value.extract()?;
    }
    if let Some(value) = mie_g_value {
        config.mie_g = value.extract()?;
    }
    if let Some(value) = ground_albedo_value {
        config.ground_albedo = value.extract()?;
    }
    if let Some(value) = scattering_orders_value {
        config.scattering_orders = value.extract()?;
    }
    config
        .validate()
        .map_err(|error| PyValueError::new_err(format!("invalid AETHER settings: {error}")))?;
    crate::core::atmosphere::AtmosphereLutHandle::load_shipped(config)
        .map(Some)
        .map_err(|error| {
            PyRuntimeError::new_err(format!(
                "PROMETHEUS AETHER could not resolve the shipped LUT bank: {error}. Custom physical inputs require lut_handle=atmosphere_bake_luts(...) from an atmosphere-bake build; no nearby or default LUT was substituted."
            ))
        })
}

#[cfg(feature = "extension-module")]
#[pyfunction]
pub(crate) fn _terrain_checkpoint_runtime(py: Python) -> PyResult<Py<PyAny>> {
    let identity = PyDict::new_bound(py);
    for (name, digest) in crate::path_tracing::hybrid_compute::checkpoint_runtime()? {
        identity.set_item(name, crate::core::provenance::to_hex(&digest))?;
    }
    Ok(identity.into_py(py))
}

#[cfg(feature = "resurgam-test-hooks")]
#[pyfunction]
pub(crate) fn _test_destroy_terrain_device(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let context = crate::core::gpu::current_generation().ok_or_else(|| {
        PyRuntimeError::new_err("initialize the GPU before injecting device loss")
    })?;
    context.check_live()?;
    context.device.destroy();
    crate::core::gpu::wait_for_device_idle(&context.device);
    let loss = context
        .loss()
        .ok_or_else(|| PyRuntimeError::new_err("wgpu did not deliver the device-loss callback"))?;
    let info = context.adapter.get_info();
    let event = PyDict::new_bound(py);
    event.set_item("generation", context.number)?;
    event.set_item("reason", &loss.reason)?;
    event.set_item("detail", &loss.detail)?;
    event.set_item("adapter", info.name)?;
    event.set_item("backend", format!("{:?}", info.backend).to_lowercase())?;
    event.set_item(
        "deterministic_canaries_passed",
        context.deterministic_canaries_passed,
    )?;
    Ok(event.into_py(py))
}

/// Render a converged path-traced reference of a real DEM under sun + IBL,
/// optionally mixed with mesh geometry (terrain stays a first-class primitive
/// of the shared hybrid traversal).
///
/// Returns a dict:
///   rgba (H,W,4) u8, albedo (H,W,3) f32, normal (H,W,3) f32, depth (H,W) f32,
///   radiance (H,W,3) f32 linear mean radiance, luminance_variance (H,W) f32
///   per-pixel estimated variance of the mean frame luminance
///   (Welford M2/(N*(N-1)) over all accumulated frames),
///   frames: int, variance: float (max of luminance_variance â€” the scalar
///   convergence metric named by `convergence_metric`), converged: bool
///   (always True â€” non-convergence raises), traversal: dict of measured
///   last-frame descent counters (frame_index, mip_count, primary/shadow
///   lanes node_visits/minmax_loads/height_loads/rays), and
///   peak_host_visible_bytes / minmax_pyramid_bytes / gpu_resource_bytes
///   memory diagnostics.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    heightmap,
    width,
    height,
    cam,
    spacing = (1.0, 1.0),
    exaggeration = 1.0,
    albedo = (0.6, 0.6, 0.6),
    albedo_map = None,
    turbidity = 1.0,
    sun_azimuth_deg = 315.0,
    sun_elevation_deg = 45.0,
    sun_intensity = 2.5,
    env_map = None,
    env_intensity = 0.35,
    mesh_vertices = None,
    mesh_indices = None,
    spp = 1u32,
    max_frames = 512,
    min_frames = 32,
    variance_threshold = 1e-3,
    seed = 7u32,
    certificate = None,
    sun_color = None,
    cache = None,
    camera_model = None,
    sensor_rect = None,
    full_width = None,
    full_height = None,
    pixel_offset = None,
    albedo_sampling = None,
    observer_latitude_deg = 0.0,
    observer_longitude_deg = 0.0,
    earth_model = "ellipsoid",
    sphere_radius_m = 6371008.8,
    refraction_model = "bennett",
    refraction_k = 0.13,
    pressure_mbar = 1013.25,
    temperature_c = 15.0,
    atmosphere = None,
    sdf_scene = None,
    *, _on_progress = None, _checkpoint = None, _categorical_albedo = None,
))]
pub(crate) fn hybrid_render_terrain_reference(
    py: Python<'_>,
    heightmap: numpy::PyReadonlyArray2<'_, f32>,
    width: u32,
    height: u32,
    cam: &Bound<'_, PyDict>,
    spacing: (f32, f32),
    exaggeration: f32,
    albedo: (f32, f32, f32),
    albedo_map: Option<numpy::PyReadonlyArray3<'_, f32>>,
    turbidity: f32,
    sun_azimuth_deg: f32,
    sun_elevation_deg: f32,
    sun_intensity: f32,
    env_map: Option<numpy::PyReadonlyArray3<'_, f32>>,
    env_intensity: f32,
    mesh_vertices: Option<numpy::PyReadonlyArray2<'_, f32>>,
    mesh_indices: Option<numpy::PyReadonlyArray2<'_, u32>>,
    spp: u32,
    max_frames: u32,
    min_frames: u32,
    variance_threshold: f32,
    seed: u32,
    certificate: Option<Bound<'_, PyAny>>,
    sun_color: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
    camera_model: Option<String>,
    sensor_rect: Option<(f32, f32, f32, f32)>,
    full_width: Option<u32>,
    full_height: Option<u32>,
    pixel_offset: Option<(u32, u32)>,
    albedo_sampling: Option<&str>,
    observer_latitude_deg: f64,
    observer_longitude_deg: f64,
    earth_model: &str,
    sphere_radius_m: f64,
    refraction_model: &str,
    refraction_k: f64,
    pressure_mbar: f64,
    temperature_c: f64,
    atmosphere: Option<Bound<'_, PyAny>>,
    sdf_scene: Option<PyRef<'_, crate::sdf::py::PySdfScene>>,
    _on_progress: Option<Bound<PyAny>>,
    _checkpoint: Option<(std::path::PathBuf, Option<u32>, bool)>,
    _categorical_albedo: Option<CategoricalTerrainInput>,
) -> PyResult<Py<PyAny>> {
    let _ = cache;
    use crate::path_tracing::hybrid_compute::{
        AlbedoSampling, CameraModel, FrameProgress, HybridPathTracer, TerrainCheckpointOptions,
        TerrainCategoricalAlbedo, TerrainReferenceDesc,
    };
    use numpy::{PyArray1, PyArrayMethods};

    let sun_color = match sun_color.as_ref() {
        None => [1.0, 0.97, 0.92],
        Some(obj) => extract_sun_color(obj)?,
    };
    let earth_model = crate::geo::refraction::EarthModel::from_name(
        earth_model,
        observer_latitude_deg,
        sphere_radius_m,
    )
    .map_err(PyValueError::new_err)?;
    let refraction_model = crate::geo::refraction::RefractionModel::from_name(
        refraction_model,
        pressure_mbar,
        temperature_c,
        refraction_k,
    )
    .map_err(PyValueError::new_err)?;
    let atmosphere = extract_atmosphere_lut_handle(atmosphere.as_ref())?;

    let certificate_capture =
        crate::core::certificate::begin_render_capture("hybrid_render_terrain_reference");

    let dem = heightmap.as_array();
    let (dem_h, dem_w) = (dem.shape()[0] as u32, dem.shape()[1] as u32);
    let heights: Vec<f32> = dem.iter().copied().collect();
    let categorical = _categorical_albedo.map(|(indices, palette, source_ids, order, minimum, unlit)| {
        if albedo_map.is_some() || albedo_sampling.is_some() || _on_progress.is_some() || _checkpoint.is_some()
            || (unlit && atmosphere.is_some())
        {
            return Err(PyValueError::new_err("categorical albedo cannot be combined with RGBA albedo, progress or checkpoints, or with an atmosphere in unlit mode"));
        }
        if palette.len().checked_sub(1) != Some(source_ids.len())
            || source_ids.windows(2).any(|ids| ids[0] >= ids[1])
        {
            return Err(PyValueError::new_err("categorical palette requires ascending, unique source IDs"));
        }
        let priorities = order.iter().map(|id| {
            let position = source_ids.binary_search(id)
                .map_err(|_| PyValueError::new_err(format!("priority class {id} has no palette entry")))?;
            u32::try_from(position + 1).map_err(|_| PyValueError::new_err("categorical palette is too large"))
        }).collect::<PyResult<Vec<_>>>()?;
        let indices = indices.bind(py).readonly().as_array().to_owned();
        let inputs = TerrainCategoricalAlbedo { indices, palette, priorities, minimum, unlit };
        Ok((inputs, source_ids, order))
    }).transpose()?;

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
    let exposure: f32 = match cam.get_item("exposure")? {
        Some(v) => v.extract()?,
        None => 1.0,
    };
    let camera_model = match camera_model {
        Some(value) => Some(value),
        None => match cam.get_item("model")? {
            Some(value) if !value.is_none() => Some(value.extract::<String>()?),
            _ => None,
        },
    };
    let camera_model = match camera_model.as_deref().unwrap_or("pinhole") {
        "pinhole" => CameraModel::Pinhole,
        "orthographic" => CameraModel::Orthographic,
        "off_axis" => CameraModel::OffAxis,
        value => {
            return Err(PyValueError::new_err(format!(
                "camera_model must be 'pinhole', 'orthographic', or 'off_axis', got {value:?}"
            )))
        }
    };
    let ortho_half_height: f32 = if camera_model == CameraModel::Orthographic {
        match cam.get_item("half_height")? {
            Some(value) if !value.is_none() => value.extract()?,
            _ => 1.0,
        }
    } else {
        1.0
    };
    let fov_y_deg: f32 = if camera_model == CameraModel::Orthographic {
        45.0
    } else {
        match cam.get_item("fov_y")? {
            Some(value) if !value.is_none() => value.extract()?,
            _ => 45.0,
        }
    };
    let sensor_rect = match sensor_rect {
        Some(value) => Some(value),
        None => match cam.get_item("sensor_rect")? {
            Some(value) if !value.is_none() => Some(value.extract::<(f32, f32, f32, f32)>()?),
            _ => None,
        },
    };
    if full_width.is_some() != full_height.is_some() {
        return Err(PyValueError::new_err(
            "full_width and full_height must be provided together",
        ));
    }
    if pixel_offset.is_some_and(|offset| offset != (0, 0)) && full_width.is_none() {
        return Err(PyValueError::new_err(
            "offset renders require full_width and full_height",
        ));
    }
    if sensor_rect.is_some_and(|rect| rect != (0.0, 0.0, 1.0, 1.0)) && full_width.is_none() {
        return Err(PyValueError::new_err(
            "cropped sensor_rect requires full_width and full_height",
        ));
    }
    let global_camera_contract = full_width.is_some() || full_height.is_some();
    let full_width = full_width.unwrap_or(width);
    let full_height = full_height.unwrap_or(height);
    let mut resolved_pixel_offset = pixel_offset.unwrap_or((0, 0));
    if let Some((x0, y0, x1, y1)) = sensor_rect {
        let span_x = (x1 - x0) * full_width as f32;
        let span_y = (y1 - y0) * full_height as f32;
        if (span_x - width as f32).abs() > 1e-4 || (span_y - height as f32).abs() > 1e-4 {
            return Err(PyValueError::new_err(
                "sensor_rect span must match the output tile dimensions",
            ));
        }
        let origin_x = x0 * full_width as f32;
        let origin_y = y0 * full_height as f32;
        if (origin_x - origin_x.round()).abs() > 1e-4 || (origin_y - origin_y.round()).abs() > 1e-4
        {
            return Err(PyValueError::new_err(
                "sensor_rect origin must be pixel-aligned",
            ));
        }
        let rect_offset = (origin_x.round() as u32, origin_y.round() as u32);
        match pixel_offset {
            Some(explicit) if explicit != rect_offset => {
                return Err(PyValueError::new_err(format!(
                    "pixel_offset {explicit:?} does not match sensor_rect origin {rect_offset:?}"
                )));
            }
            Some(_) => {}
            None => resolved_pixel_offset = rect_offset,
        }
    }
    let pixel_offset = resolved_pixel_offset;
    let seamless_camera =
        camera_model != CameraModel::Pinhole || global_camera_contract || pixel_offset != (0, 0);
    let sensor_rect = sensor_rect.unwrap_or_else(|| {
        (
            pixel_offset.0 as f32 / full_width as f32,
            pixel_offset.1 as f32 / full_height as f32,
            (pixel_offset.0 + width) as f32 / full_width as f32,
            (pixel_offset.1 + height) as f32 / full_height as f32,
        )
    });

    let env = match &env_map {
        Some(arr) => {
            let a = arr.as_array();
            if a.shape()[2] != 3 {
                return Err(PyValueError::new_err("env_map must have shape (H, W, 3)"));
            }
            Some((
                a.iter().copied().collect::<Vec<f32>>(),
                a.shape()[1] as u32,
                a.shape()[0] as u32,
            ))
        }
        None => None,
    };

    // albedo_map: (H, W, 4) RGBA on the DEM grid (alpha < 1 falls back to the
    // constant albedo), or (H, W, 3) linear RGB, which is RGBA with alpha 1.
    // Default sampling follows the form: nearest for RGBA (categorical
    // palettes, the 1.36 contract), bilinear for RGB (the continuous-field
    // form the inverse solver's adjoint is built on). An explicit value wins.
    let (albedo_map, channels) = match &albedo_map {
        Some(arr) => {
            let map = arr.as_array();
            let shape = map.shape();
            if shape[0] != dem_h as usize
                || shape[1] != dem_w as usize
                || !(shape[2] == 3 || shape[2] == 4)
            {
                return Err(PyValueError::new_err(format!(
                    "albedo_map must have shape ({dem_h}, {dem_w}, 4) or ({dem_h}, {dem_w}, 3), got {shape:?}"
                )));
            }
            let rgba: Vec<f32> = if shape[2] == 4 {
                map.iter().copied().collect()
            } else {
                map.as_slice()
                    .map(|s| s.to_vec())
                    .unwrap_or_else(|| map.iter().copied().collect())
                    .chunks_exact(3)
                    .flat_map(|c| [c[0], c[1], c[2], 1.0])
                    .collect()
            };
            (Some(rgba), shape[2])
        }
        None => (None, 4),
    };
    let albedo_sampling = match albedo_sampling {
        Some("nearest") => AlbedoSampling::Nearest,
        Some("bilinear") => AlbedoSampling::Bilinear,
        None if channels == 3 => AlbedoSampling::Bilinear,
        None => AlbedoSampling::Nearest,
        Some(value) => {
            return Err(PyValueError::new_err(format!(
                "albedo_sampling must be 'nearest' or 'bilinear', got {value:?}"
            )))
        }
    };

    let mesh = match (&mesh_vertices, &mesh_indices) {
        (Some(v), Some(i)) => {
            let v = v.as_array();
            let i = i.as_array();
            if v.shape()[1] != 3 {
                return Err(PyValueError::new_err(
                    "mesh_vertices must have shape (N, 3)",
                ));
            }
            if i.shape()[1] != 3 {
                return Err(PyValueError::new_err("mesh_indices must have shape (M, 3)"));
            }
            Some((
                v.iter().copied().collect::<Vec<f32>>(),
                i.iter().copied().collect::<Vec<u32>>(),
            ))
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "mesh_vertices and mesh_indices must be provided together",
            ))
        }
    };

    let unlit = categorical.as_ref().is_some_and(|(inputs, _, _)| inputs.unlit);
    let desc = TerrainReferenceDesc {
        heights,
        dem_width: dem_w,
        dem_height: dem_h,
        spacing,
        exaggeration,
        albedo: [albedo.0, albedo.1, albedo.2],
        albedo_map,
        albedo_sampling,
        turbidity,
        cam_origin,
        cam_look_at,
        cam_up,
        camera_model,
        seamless_camera,
        fov_y_deg,
        ortho_half_height,
        sensor_rect: [sensor_rect.0, sensor_rect.1, sensor_rect.2, sensor_rect.3],
        full_width,
        full_height,
        pixel_offset_x: pixel_offset.0,
        pixel_offset_y: pixel_offset.1,
        exposure,
        sun_azimuth_deg,
        sun_elevation_deg,
        sun_intensity: if unlit { 0.0 } else { sun_intensity },
        sun_color,
        observer_geodetic_deg: [observer_latitude_deg, observer_longitude_deg],
        earth_model,
        refraction_model,
        env_map: env,
        env_intensity: if unlit { 0.0 } else { env_intensity },
        atmosphere,
        mesh,
        sdf_scene: sdf_scene.map(|scene| scene.0.clone()),
        width,
        height,
        seed,
        spp,
        max_frames,
        min_frames,
        variance_threshold,
    };

    let model_name = match camera_model {
        CameraModel::Pinhole => "pinhole",
        CameraModel::Orthographic => "orthographic",
        CameraModel::OffAxis => "off_axis",
    };
    crate::core::certificate::record_input("camera_model", model_name);
    crate::core::certificate::record_input(
        "sensor_rect",
        format!(
            "{},{},{},{}",
            sensor_rect.0, sensor_rect.1, sensor_rect.2, sensor_rect.3
        ),
    );
    crate::core::certificate::record_input(
        "albedo_map_sha256",
        desc.albedo_map
            .as_deref()
            .map(|map| {
                crate::core::provenance::to_hex(&crate::core::provenance::sha256(
                    bytemuck::cast_slice(map),
                ))
            })
            .unwrap_or_else(|| "none".to_string()),
    );
    crate::core::certificate::record_input(
        "albedo_sampling",
        match (categorical.is_some(), albedo_sampling) {
            (true, _) => "area_majority",
            (_, AlbedoSampling::Nearest) => "nearest",
            (_, AlbedoSampling::Bilinear) => "bilinear",
        },
    );
    crate::core::certificate::record_input(
        "albedo",
        format!("{},{},{}", desc.albedo[0], desc.albedo[1], desc.albedo[2]),
    );

    let call_progress = _on_progress
        .as_ref()
        .map(|_| {
            py.import_bound("forge3d.certificate")?
                .getattr("_call_render_progress")
        })
        .transpose()?;
    let mut resume_checkpoint = _checkpoint.as_ref().is_some_and(|(_, _, resume)| *resume);
    let mut interrupted = false;
    let ((out, dispatch, class_indices), owner_report, context) = loop {
        py.check_signals()?;
        let context = crate::core::gpu::try_ctx_generation()?;
        let mut callback_error = None;
        let attempt = crate::core::certificate::terrain_render_attempt(|| {
            let owner = crate::core::resource_tracker::AllocationOwner::new();
            let _owner_guard = owner.activate();
            let owner_capture = crate::core::resource_tracker::begin_owner_capture(owner.id());
            let rendered = context.run_on_live_device::<_, crate::core::error::RenderError>(|| {
                if let Some((inputs, source_ids, order)) = categorical.as_ref() {
                    let rule = serde_json::json!({
                        "policy": "area_majority", "tie_break": "lowest_source_class_id", "coverage": "valid_source_area",
                        "priority_classes": order, "priority_min_coverage": inputs.minimum, "unlit": inputs.unlit,
                        "source_ids": source_ids,
                    });
                    crate::core::certificate::record_input("categorical_sampling", rule.to_string());
                    let mut id_bytes = Vec::with_capacity(inputs.indices.len() * size_of::<u32>());
                    for index in inputs.indices.iter() {
                        id_bytes.extend_from_slice(&index.to_le_bytes());
                    }
                    crate::core::certificate::record_input("categorical_source_sha256", crate::core::provenance::to_hex(&crate::core::provenance::sha256(&id_bytes)));
                    crate::core::certificate::record_input("categorical_palette_sha256", crate::core::provenance::to_hex(&crate::core::provenance::sha256(bytemuck::cast_slice(&inputs.palette))));
                    let (out, indices) = HybridPathTracer::render_terrain_reference_categorical(context.clone(), &desc, inputs)?;
                    return Ok((out, None, Some(indices)));
                }
                if _on_progress.is_none() && _checkpoint.is_none() {
                    let out = HybridPathTracer::new_on(context.clone())?
                        .render_terrain_reference(&desc)?;
                    return Ok((out, None, None));
                }
                let options = if let Some((path, every, _)) = &_checkpoint {
                    Some(TerrainCheckpointOptions {
                        path: path.clone(),
                        every: *every,
                        resume: resume_checkpoint,
                        runtime: crate::path_tracing::hybrid_compute::checkpoint_runtime_on(
                            &context,
                        )?,
                    })
                } else {
                    None
                };
                let mut on_frame = |progress: FrameProgress, published| {
                    resume_checkpoint |= published;
                    let result = (|| -> PyResult<()> {
                        py.check_signals()?;
                        if let Some((call, callback)) =
                            call_progress.as_ref().zip(_on_progress.as_ref())
                        {
                            call.call1((
                                callback,
                                (
                                    progress.frames,
                                    progress.variance_at,
                                    progress.variance,
                                    progress.converged,
                                    published,
                                ),
                            ))?;
                        }
                        Ok(())
                    })();
                    result.map_err(|error| {
                        callback_error = Some(error);
                        crate::core::error::RenderError::render("terrain progress callback aborted")
                    })
                };
                let (out, dispatch) = HybridPathTracer::render_terrain_reference_recoverable(
                    context.clone(),
                    &desc,
                    options,
                    &mut on_frame,
                )?;
                Ok((out, Some(dispatch), None))
            })?;
            Ok::<_, crate::core::error::RenderError>((rendered, owner_capture.finish()))
        });
        if let Some(error) = callback_error {
            return Err(error);
        }
        match attempt {
            Ok((rendered, owner_report)) => break (rendered, owner_report, context),
            Err(_) if context.loss().is_some() => interrupted = true,
            Err(error) => return Err(error.into()),
        }
    };
    if owner_report.peak_host_visible_bytes > 512 * 1024 * 1024 {
        return Err(PyRuntimeError::new_err(format!(
            "terrain tile exceeded 512 MiB host-visible budget: {}",
            owner_report.peak_host_visible_bytes
        )));
    }

    let d = PyDict::new_bound(py);
    let rgba = PyArray1::<u8>::from_vec_bound(py, out.rgba).reshape([
        height as usize,
        width as usize,
        4,
    ])?;
    let albedo_arr = PyArray1::<f32>::from_vec_bound(py, out.albedo).reshape([
        height as usize,
        width as usize,
        3,
    ])?;
    let normal_arr = PyArray1::<f32>::from_vec_bound(py, out.normal).reshape([
        height as usize,
        width as usize,
        3,
    ])?;
    let depth_arr = PyArray1::<f32>::from_vec_bound(py, out.depth)
        .reshape([height as usize, width as usize])?;
    let radiance_arr = PyArray1::<f32>::from_vec_bound(py, out.radiance).reshape([
        height as usize,
        width as usize,
        3,
    ])?;
    let luminance_variance_arr = PyArray1::<f32>::from_vec_bound(py, out.luminance_variance)
        .reshape([height as usize, width as usize])?;
    d.set_item("rgba", rgba)?;
    d.set_item("albedo", albedo_arr)?;
    d.set_item("normal", normal_arr)?;
    d.set_item("depth", depth_arr)?;
    d.set_item("radiance", radiance_arr)?;
    d.set_item("luminance_variance", luminance_variance_arr)?;
    if let Some((indices, (_, source_ids, _))) = class_indices.zip(categorical) {
        let mut ids = Vec::with_capacity(indices.len());
        let mut valid = Vec::with_capacity(indices.len());
        for index in indices {
            valid.push(index != 0);
            let id = if index == 0 { 0 } else {
                *source_ids.get(index as usize - 1)
                    .ok_or_else(|| PyRuntimeError::new_err(format!("unknown traced palette index {index}")))?
            };
            ids.push(id);
        }
        let shape = [height as usize, width as usize];
        d.set_item("class_id", PyArray1::from_vec_bound(py, ids).reshape(shape)?)?;
        d.set_item("class_valid", PyArray1::from_vec_bound(py, valid).reshape(shape)?)?;
    }
    d.set_item("convergence_metric", "frame_mean_estimator_variance")?;
    let traversal = PyDict::new_bound(py);
    traversal.set_item("frame_index", out.frames.saturating_sub(1))?;
    traversal.set_item("mip_count", out.traversal_mip_count)?;
    for (name, counts) in [
        ("primary", out.traversal_primary),
        ("shadow", out.traversal_shadow),
    ] {
        let lane = PyDict::new_bound(py);
        lane.set_item("node_visits", counts[0])?;
        lane.set_item("minmax_loads", counts[1])?;
        lane.set_item("height_loads", counts[2])?;
        lane.set_item("rays", counts[3])?;
        traversal.set_item(name, lane)?;
    }
    d.set_item("traversal", traversal)?;
    d.set_item("frames", out.frames)?;
    if let Some((resume_frame, frames_dispatched)) = dispatch {
        d.set_item("resumed", resume_frame > 0)?;
        d.set_item("resume_frame", resume_frame)?;
        d.set_item("frames_dispatched", frames_dispatched)?;
    }
    d.set_item("variance", out.variance)?;
    d.set_item("converged", out.converged)?;
    d.set_item(
        "peak_host_visible_bytes",
        owner_report.peak_host_visible_bytes,
    )?;
    d.set_item(
        "peak_device_local_bytes",
        owner_report.peak_device_local_bytes,
    )?;
    d.set_item("reservoir_valid_count", out.reservoir_valid_count)?;
    d.set_item("reservoir_m_min", out.reservoir_m_min)?;
    d.set_item("reservoir_m_max", out.reservoir_m_max)?;
    d.set_item("minmax_pyramid_bytes", out.minmax_pyramid_bytes)?;
    d.set_item("gpu_resource_bytes", out.gpu_resource_bytes)?;
    // This low-level native seam only accepts resolved angles. The public
    // Python SolarTime wrapper replaces this diagnostic after resolution.
    d.set_item("sun_source", "manual_angles")?;
    d.set_item("solar_azimuth_deg", sun_azimuth_deg)?;
    d.set_item("solar_elevation_deg", sun_elevation_deg)?;
    // The hybrid_pt.* passes (live gpu_ms when timestamps are granted) are
    // recorded inside HybridPathTracer::render_terrain_reference.
    crate::core::certificate::observe_gpu_generation(&context, interrupted);
    certificate_capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
    Ok(d.into_py(py))
}
