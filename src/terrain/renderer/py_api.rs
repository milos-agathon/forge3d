use crate::core::error::{
    detailed_context, detailed_error, OrError as _, runtime_context, runtime_error, value_error,
};
use super::streaming::{HeightStreamingCamera, HeightVtFamilyRuntime};
use super::*;
use crate::terrain::{page_table::{HeightReader, OverviewUvTransform}, render_params};
use numpy::{IntoPyArray, PyUntypedArrayMethods};
use pyo3::types::PyDict;
use sha2::{Digest, Sha256};
use std::sync::Arc;

const ONE_SHOT_OFFLINE_ACTIVE: &str =
    "An offline accumulation session is active; call end_offline_accumulation() before one-shot rendering.";
const HEIGHT_STREAMING_DISABLED: &str =
    "height streaming not enabled; call enable_height_streaming() first";

pub(super) fn terrain_render_error(context: &str, error: anyhow::Error) -> PyErr {
    if let Some(error) = error.downcast_ref::<crate::core::error::RenderError>() {
        apply_if!(let Some(code) = error.device_code() =>
            return crate::core::error::RenderError::coded_py_err(code, error));
        apply_if!(let crate::core::error::RenderError::DegradedCapability(message) = error =>
            return crate::core::error::DegradedCapability::new_err(message.clone()));
    }
    PyRuntimeError::new_err(format!("{context}: {error:#}"))
}

#[cfg(feature = "enable-gpu-instancing")]
struct ScatterFields<'py, 'a> {
    dict: &'py PyDict,
    context: &'a str,
    prefix: &'static str,
}

#[cfg(feature = "enable-gpu-instancing")]
impl<'py> ScatterFields<'py, '_> {
    fn get(&self, key: &str) -> PyResult<Option<&'py PyAny>> {
        self.dict
            .get_item(key)
            .map_err(|e| PyRuntimeError::new_err(format!("{}: {e}", self.context)))
    }

    fn extract<T: FromPyObject<'py>>(&self, key: &str, value: &'py PyAny) -> PyResult<T> {
        value.extract().map_err(format_error!(block py e => PyRuntimeError;
            "{}: invalid '{}{key}': {e}",
            self.context, self.prefix
        ))
    }

    fn optional<T: FromPyObject<'py>>(&self, key: &str) -> PyResult<Option<T>> {
        self.get(key)?
            .filter(|v| !v.is_none())
            .map(|v| self.extract(key, v))
            .transpose()
    }

    // A missing switch defaults to false. An explicit None is a type error.
    fn flag(&self, key: &str) -> PyResult<bool> {
        Ok(self.dict.get_item(key)?.map(PyAny::extract).transpose()?.unwrap_or(false))
    }

    fn required(&self, key: &str) -> PyResult<&'py PyAny> {
        self.get(key)?.ok_or_else(|| {
            PyRuntimeError::new_err(format!("{} missing required '{key}'", self.context))
        })
    }

    fn as_dict(&self, key: &str, value: &'py PyAny) -> PyResult<&'py PyDict> {
        value.downcast().map_err(|_| {
            PyRuntimeError::new_err(format!("{}: '{key}' must be a dict", self.context))
        })
    }

    fn section(&self, key: &str) -> PyResult<Option<&'py PyDict>> {
        self.get(key)?
            .filter(|v| !v.is_none())
            .map(|v| self.as_dict(key, v))
            .transpose()
    }
}

fn terrain_cache_bypass_reason(
    scene: &TerrainScene,
    params: &render_params::TerrainRenderParams,
) -> Option<&'static str> {
    if params.media.is_some() {
        // NEPHELE owns persistent temporal media resources; draw executes it
        // without the native cache, so never derive a key for it.
        return Some("participating_media");
    }
    return_if!(params.anamnesis_input_snapshot.is_none() => Some("parameter_identity_unavailable"));
    let decoded = params.decoded();
    return_if! {
        decoded.vt.enabled && !decoded.vt.layers.is_empty() => Some("material_virtual_textures"),
        matches!(
            decoded.shadow.technique.to_ascii_uppercase().as_str(),
            "VSM" | "EVSM" | "MSM"
        ) => Some("moment_shadows"),
    }
    scene.anamnesis_cache_bypass_reason()
}

fn append_content_digest(target: &mut Vec<u8>, domain: &[u8], content: &[u8]) {
    target.extend_from_slice(&(domain.len() as u64).to_le_bytes());
    target.extend_from_slice(domain);
    target.extend_from_slice(&(content.len() as u64).to_le_bytes());
    target.extend_from_slice(&Sha256::digest(content));
}

fn resize_scalar_nearest(
    values: Vec<f32>,
    source: (u32, u32),
    destination: (u32, u32),
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        values.len() == (u64::from(source.0) * u64::from(source.1)) as usize,
        "scalar capture size does not match its source dimensions"
    );
    return_if!(source == destination => Ok(values));
    let mut resized =
        Vec::with_capacity((u64::from(destination.0) * u64::from(destination.1)) as usize);
    for y in 0..destination.1 {
        let source_y = (u64::from(y) * u64::from(source.1) / u64::from(destination.1)) as u32;
        for x in 0..destination.0 {
            let source_x = (u64::from(x) * u64::from(source.0) / u64::from(destination.0)) as u32;
            resized.push(values[(source_y * source.0 + source_x) as usize]);
        }
    }
    Ok(resized)
}

fn anamnesis_resource_state(
    material_set: &crate::render::material_set::MaterialSet,
    env_maps: &crate::lighting::ibl_wrapper::IBL,
    adapter: &wgpu::Adapter,
    device: &std::sync::Arc<wgpu::Device>,
    queue: &wgpu::Queue,
) -> PyResult<Vec<u8>> {
    let mut state = Vec::new();
    append_content_digest(
        &mut state,
        b"material",
        &material_set.anamnesis_bytes(device, queue)?,
    );
    let ibl = env_maps.anamnesis_bytes().map_err(detailed_error)?;
    append_content_digest(&mut state, b"ibl", &ibl);
    let adapter = format!("{:?}", adapter.get_info());
    append_content_digest(&mut state, b"physical-adapter", adapter.as_bytes());
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
fn terrain_cache_options<'py>(
    py: Python<'py>,
    cache: Option<&Bound<'py, PyAny>>,
    scene: &TerrainScene,
    material_set: &crate::render::material_set::MaterialSet,
    env_maps: &crate::lighting::ibl_wrapper::IBL,
    params: &render_params::TerrainRenderParams,
    heightmap: &PyReadonlyArray2<'py, f32>,
    water_mask: Option<&PyReadonlyArray2<'py, f32>>,
    time_seconds: f32,
) -> PyResult<Option<super::anamnesis::TerrainCacheOptions>> {
    let_or!(Some(cache) = cache => return Ok(None));
    if terrain_cache_bypass_reason(scene, params).is_some() {
        // Moment textures and mutable streaming/scatter resources are not
        // complete graph outputs. Accept the inert cache option and encode
        // freshly instead of serving an incomplete declaration.
        return Ok(None);
    }
    let root = cache.extract::<std::path::PathBuf>().or_else(|_| {
        cache
            .call_method0("__fspath__")?
            .extract::<std::path::PathBuf>()
    })?;
    let dataclasses = py.import_bound("dataclasses")?;
    let params_dict = dataclasses
        .getattr("asdict")?
        .call1((params.python_object.bind(py),))?;
    let params_mapping = params_dict.downcast::<PyDict>()?;
    // The public LUT constructor owns a float32 ndarray. JSON cannot encode
    // that container directly; preserve every normalized sample in the key.
    if let Some(lut) = params_mapping.get_item("height_curve_lut")? {
        apply_if!(!lut.is_none() =>
            params_mapping.set_item("height_curve_lut", lut.call_method0("tolist")?)?);
    }
    let canonical = py.import_bound("forge3d._canonical_json")?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("error_context", "native terrain ANAMNESIS state")?;
    let params_bytes = canonical
        .getattr("canonical_json_bytes")?
        .call((params_dict.clone(),), Some(&kwargs))?
        .extract::<Vec<u8>>()?;
    let shadow_projection = PyDict::new_bound(py);
    for key in [
        "size_px",
        "terrain_span",
        "z_scale",
        "cam_target",
        "cam_radius",
        "cam_phi_deg",
        "cam_theta_deg",
        "fov_y_deg",
        "clip",
        "light",
        "shadows",
        "clamp",
        "height_curve_mode",
        "height_curve_strength",
        "height_curve_power",
        "height_curve_lut",
    ] {
        apply_if!(let Some(value) = params_mapping.get_item(key)? =>
            shadow_projection.set_item(key, value)?);
    }
    if is_dem_mesh_camera_mode(&params.camera_mode) {
        // DEM density changes the shadow caster grid. Keep legacy cache keys
        // unchanged, while preventing reuse across the opt-in geometry modes.
        shadow_projection.set_item("camera_mode", &params.camera_mode)?;
    }
    kwargs.set_item("error_context", "native terrain ANAMNESIS shadow state")?;
    let mut shadow_bytes = canonical
        .getattr("canonical_json_bytes")?
        .call((shadow_projection,), Some(&kwargs))?
        .extract::<Vec<u8>>()?;

    let snapshot = params.anamnesis_input_snapshot.as_deref()
        .or_runtime_error("terrain parameter identity unavailable")?;
    append_content_digest(&mut shadow_bytes, b"decoded-input-snapshot", snapshot);
    let mut state = Vec::new();
    state.extend_from_slice(b"forge3d.terrain.native-inputs/v2\0");
    append_content_digest(&mut state, b"decoded-input-snapshot", snapshot);
    extend_slices!(state; &(params_bytes.len() as u64).to_le_bytes(), &params_bytes);
    let material_bytes = material_set
        .anamnesis_bytes(&scene.device, &scene.queue)
        .map_err(format_error!(block py error => PyRuntimeError;
            "failed to identify terrain material source: {error}"
        ))?;
    append_content_digest(&mut state, b"material-set", &material_bytes);
    let ibl_bytes = env_maps.anamnesis_bytes().map_err(detailed_error)?;
    append_content_digest(&mut state, b"ibl", &ibl_bytes);

    let height = heightmap.as_array();
    let mut height_bytes = Vec::new();
    height_bytes.extend_from_slice(&(height.shape()[0] as u64).to_le_bytes());
    height_bytes.extend_from_slice(&(height.shape()[1] as u64).to_le_bytes());
    extend_slices!(height_bytes, for value in height.iter() => &value.to_bits().to_le_bytes());
    match water_mask {
        Some(mask) => {
            state.push(1);
            let mask = mask.as_array();
            state.extend_from_slice(&(mask.shape()[0] as u64).to_le_bytes());
            state.extend_from_slice(&(mask.shape()[1] as u64).to_le_bytes());
            let mut digest = Sha256::new();
            for value in mask.iter() {
                digest.update(value.to_bits().to_le_bytes());
            }
            state.extend_from_slice(&digest.finalize());
        }
        None => state.push(0),
    }
    state.extend_from_slice(&time_seconds.to_bits().to_le_bytes());
    for name in [
        "FORGE3D_TERRAIN_SHADOW_DEBUG",
        "VF_COLOR_DEBUG_MODE",
        "VF_ROUGHNESS_MULT",
        "VF_SPEC_AA_ENABLED",
        "VF_SPECAA_SIGMA_SCALE",
        "VF_FORCE_LUT_UNORM",
    ] {
        extend_slices!(state; &(name.len() as u64).to_le_bytes(), name.as_bytes());
        match std::env::var_os(name) {
            Some(value) => {
                state.push(1);
                let value = value.to_string_lossy();
                extend_slices!(state; &(value.len() as u64).to_le_bytes(), value.as_bytes());
            }
            None => state.push(0),
        }
    }
    let detail = &params.decoded().detail;
    let mut material_maps = std::collections::BTreeMap::new();
    for path in [
        params.decoded().materials.normal_path.as_ref(),
        params.decoded().materials.roughness_path.as_ref(),
        params.decoded().materials.mask_path.as_ref(),
        params.decoded().materials.albedo_path.as_ref(),
        detail
            .detail_normal_path
            .as_ref()
            .filter(|_| detail.enabled && detail.detail_strength > 0.0),
    ] {
        match path {
            Some(path) => {
                state.push(1);
                let content = match material_maps.entry(path.clone()) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(std::fs::read(path).map_err(format_error!(block py error => PyRuntimeError;
                            "failed to identify terrain material map {path:?}: {error}"
                        ))?)
                    }
                };
                let extension = std::path::Path::new(path)
                    .extension()
                    .and_then(|value| value.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                append_content_digest(&mut state, extension.as_bytes(), content);
            }
            None => state.push(0),
        }
    }
    scene.append_anamnesis_external_state(&mut state).map_err(detailed_error)?;
    scene.append_anamnesis_external_state(&mut shadow_bytes).map_err(detailed_error)?;
    let context = scene.gpu_generation.as_deref()
        .or_runtime_error("terrain cache requires an offscreen device generation")?;
    context.check_handle()?;
    super::anamnesis::TerrainCacheOptions::new(root, state, height_bytes, shadow_bytes, context)
        .map(|mut options| {
            options.material_maps = material_maps;
            Some(options)
        }).map_err(detailed_error)
}

#[pymethods]
impl TerrainRenderer {
    /// Private sequence-adapter boundary: identify the resources owned by
    /// this renderer without opening a store or encoding a terrain frame.
    fn _anamnesis_resource_fingerprint(
        &self,
        py: Python<'_>,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        self.check_gpu_generation()?;
        return_if!(!self.scene.supports_anamnesis_cache() => Ok(None));
        let mut state = anamnesis_resource_state(
            material_set,
            env_maps,
            &self.scene.adapter,
            &self.scene.device,
            &self.scene.queue,
        )?;
        self.scene.append_anamnesis_external_state(&mut state).map_err(detailed_error)?;
        Ok(Some(
            pyo3::types::PyBytes::new_bound(py, &Sha256::digest(state)).unbind(),
        ))
    }

    /// Identity of fresh default resources, without compiling an unused
    /// TerrainScene. An existing renderer always uses the instance probe.
    #[staticmethod]
    #[pyo3(signature = (material_set, env_maps, context_ready=None))]
    fn _anamnesis_default_resource_fingerprint(
        py: Python<'_>,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        context_ready: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<pyo3::types::PyBytes>> {
        let prepared = py.allow_threads(|| material_set.prepare_material_upload());
        if let Some(ready) = context_ready {
            // Propagate the original initialization result before trying the
            // context again. A failed initializer must not be retried here.
            ready.call_method0("result")?;
        }
        let ctx = crate::core::gpu::try_ctx_generation()?;
        apply_if!(let Some(prepared) = prepared =>
            py.allow_threads(|| {
                material_set.upload_prepared_material(&ctx.device, &ctx.queue, prepared)
            }).map_err(detailed_error)?);
        let mut state = anamnesis_resource_state(
            material_set,
            env_maps,
            &ctx.adapter,
            &ctx.device,
            &ctx.queue,
        )?;
        super::anamnesis::append_default_external_state(&mut state);
        Ok(pyo3::types::PyBytes::new_bound(py, &Sha256::digest(state)).unbind())
    }

    #[new]
    pub fn new(session: &crate::core::session::Session) -> PyResult<Self> {
        let ctx = &session.context;
        ctx.check_handle()?;
        // Keep the constructed renderer state off the Python thread's stack.
        // The loss guard and PyO3 only need to move its owning pointer.
        let mut scene = ctx.run_on_live_device(|| {
            TerrainScene::new(ctx.device.clone(), ctx.queue.clone(), ctx.adapter.clone())
                .map(Box::new)
        })
            .map_err(|e| terrain_render_error("Failed to create TerrainRenderer", e))?;
        ctx.check_handle()?;
        scene.gpu_generation = Some(ctx.clone());

        Ok(Self {
            gpu_generation: ctx.clone(),
            scene,
            last_anamnesis_report: crate::core::anamnesis::CacheReport::default(),
            last_anamnesis_graph_submissions: 0,
            last_anamnesis_bypass_reason: None,
        })
    }

    #[pyo3(signature = (lights))]
    #[allow(deprecated)]
    fn set_lights(&self, py: Python, lights: &PyAny) -> PyResult<()> {
        self.check_gpu_generation()?;
        use pyo3::types::PyList;

        let lights_list = lights
            .downcast::<PyList>().or_runtime_error("lights must be a list")?;

        let mut native_lights = Vec::new();
        for (i, light_dict) in lights_list.iter().enumerate() {
            match crate::lighting::py_bindings::parse_light_dict(py, light_dict) {
                Ok(light) => native_lights.push(light),
                Err(e) => {
                    return Err(PyRuntimeError::new_err(format!("Failed to parse light {i}: {e}")));
                }
            }
        }

        {
            let mut override_guard = self.scene.light_override.lock()
                .map_err(crate::core::error::runtime_context("Failed to lock light override"))?;
            *override_guard = Some(native_lights.clone());
        }

        let mut light_buffer =
            self.scene.light_buffer.lock().map_err(runtime_context("Failed to lock light buffer"))?;

        light_buffer
            .update(&self.scene.device, &self.scene.queue, &native_lights)
            .map_err(runtime_context("Failed to update lights"))?;

        Ok(())
    }

    #[pyo3(signature = () )]
    fn light_debug_info(&self) -> PyResult<String> {
        self.scene.light_debug_info()
    }

    #[pyo3(signature = (material_set, env_maps, params, heightmap, target=None, water_mask=None, time_seconds=0.0, certificate=None, cache=None))]
    pub fn render_terrain_pbr_pom<'py>(
        &mut self,
        py: Python<'py>,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: PyReadonlyArray2<'py, f32>,
        target: Option<&Bound<'_, PyAny>>,
        water_mask: Option<PyReadonlyArray2<'py, f32>>,
        time_seconds: f32,
        certificate: Option<Bound<'py, PyAny>>,
        cache: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<crate::Frame>> {
        self.check_gpu_generation()?;
        self.reset_one_shot_cache_report(None);
        self.require_inactive_offline_session(ONE_SHOT_OFFLINE_ACTIVE)?;

        reject_if!(target.is_some() => PyRuntimeError::new_err(
            "Custom render targets not yet supported. Use target=None for offscreen rendering.",
        ));

        self.prepare_one_shot_render(py, params, material_set.materials().len() as u32, "Rendering failed")?;

        let certificate_enabled = certificate
            .as_ref()
            .is_some_and(|value| !value.is_none() && !matches!(value.extract::<bool>(), Ok(false)));
        self.last_anamnesis_bypass_reason = if cache.is_some() {
            select_value!(certificate_enabled =>
                Some("certificate"); otherwise terrain_cache_bypass_reason(&self.scene, params))
        } else {
            None
        };
        let cache_options = terrain_cache_options(
            py,
            select_value!(certificate_enabled => None; otherwise cache.as_ref()),
            &self.scene,
            material_set,
            env_maps,
            params,
            &heightmap,
            water_mask.as_ref(),
            time_seconds,
        )?;
        let (frame, report, graph_submissions) = self.gpu_generation
            .run_on_live_device(|| self.scene.render_internal(
                material_set,
                env_maps,
                params,
                heightmap,
                water_mask,
                time_seconds,
                cache_options.as_ref(),
            ))
            .map_err(|e| terrain_render_error("Rendering failed", e))?;
        self.last_anamnesis_report = report;
        self.last_anamnesis_graph_submissions = graph_submissions;

        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;

        Py::new(py, frame)
    }

    #[pyo3(signature = (material_set, env_maps, params, heightmap, water_mask=None, time_seconds=0.0, certificate=None, cache=None))]
    pub fn render_with_aov<'py>(
        &mut self,
        py: Python<'py>,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: PyReadonlyArray2<'py, f32>,
        water_mask: Option<PyReadonlyArray2<'py, f32>>,
        time_seconds: f32,
        certificate: Option<Bound<'py, PyAny>>,
        cache: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Py<crate::Frame>, Py<crate::AovFrame>)> {
        self.check_gpu_generation()?;
        // ANAMNESIS does not yet serialize the multi-attachment AOV graph.
        // Every attachment is freshly encoded; no cache is opened or served.
        self.reset_one_shot_cache_report(cache.as_ref().map(|_| "render_with_aov"));
        drop(cache);
        self.require_inactive_offline_session(ONE_SHOT_OFFLINE_ACTIVE)?;

        self.prepare_one_shot_render(py, params, material_set.materials().len() as u32, "Rendering with AOV failed")?;

        let (frame, aov_frame) = self.gpu_generation
            .run_on_live_device(|| self.scene.render_internal_with_aov(
                material_set,
                env_maps,
                params,
                heightmap,
                water_mask,
                time_seconds,
            ))
            .map_err(|e| terrain_render_error("Rendering with AOV failed", e))?;

        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok((Py::new(py, frame)?, Py::new(py, aov_frame)?))
    }

    /// Acceptance-only deterministic capture for NEPHELE physical gates.
    /// This deliberately remains a private native method rather than a stable
    /// public rendering API.
    #[pyo3(signature = (material_set, env_maps, params, heightmap, *, terrain_occlusion_in_media=true, include_no_medium=false, capture_radiance_provider=false, capture_scatter_components=false))]
    fn _capture_nephele_acceptance<'py>(
        &mut self,
        py: Python<'py>,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &render_params::TerrainRenderParams,
        heightmap: PyReadonlyArray2<'py, f32>,
        terrain_occlusion_in_media: bool,
        include_no_medium: bool,
        capture_radiance_provider: bool,
        capture_scatter_components: bool,
    ) -> PyResult<PyObject> {
        self.check_gpu_generation()?;
        let media = params.media.as_ref()
            .or_runtime_error("NEPHELE acceptance capture requires TerrainRenderParams.media")?;
        let aov = &params.decoded().aov;
        reject_if! {
            !field_values!(aov; transmittance, in_scatter, cloud_shadow, optical_depth)
            .into_iter()
            .all(|selected| selected) => PyRuntimeError::new_err(
                "NEPHELE acceptance capture requires all four media AOV selectors",
            ),
        }
        let (acceptance_capture, _allocation_scope) = self
            .scene
            .begin_certificate_capture("terrain._capture_nephele_acceptance");
        let media = media.borrow(py);
        self.scene
            .prepare_realtime_media_for_terrain(
                params,
                params.decoded(),
                media.medium(),
                media.version_value(),
            ).map_err(detailed_context("NEPHELE acceptance media preparation failed"))?;
        let previous_occlusion = self
            .scene
            .replace_media_terrain_occlusion_enabled(terrain_occlusion_in_media)
            .map_err(detailed_error)?;
        let rendered = self.scene.render_internal_with_aov(
            material_set,
            env_maps,
            params,
            heightmap.clone(),
            None,
            0.0,
        );
        let restore = self
            .scene
            .replace_media_terrain_occlusion_enabled(previous_occlusion);
        let (frame, aov_frame) = rendered
            .map_err(detailed_context("NEPHELE acceptance render failed"))?;
        restore.map_err(detailed_context("NEPHELE acceptance state restoration failed"))?;

        // Read the enabled transport's termination evidence before the
        // optional no-medium baseline temporarily detaches and recreates the
        // media resources.  Reattached resources have no executed termination
        // history and must never replace the enabled capture's evidence.
        let (termination, internal_viewport, froxel_depth, _termination_allocation) = self
            .scene
            .read_realtime_media_termination_slice().map_err(detailed_error)?;
        reject_if!(termination.iter().any(|value| !value.is_finite()) => PyRuntimeError::new_err(
            "NEPHELE acceptance termination readback contains non-finite values",
        ));

        // Optional B2 readback observes the uploaded directional radiance and
        // diffuse irradiance before a no-medium capture detaches the resources.
        let radiance_provider = if capture_radiance_provider {
            let resources = self.scene.media_resources.lock()
                .or_runtime_error("media_resources mutex poisoned")?;
            let resources = resources.as_ref()
                .or_runtime_error("B2 capture requires attached realtime media")?;
            let values = crate::core::hdr::read_hdr_texture(
                self.scene.device.as_ref(),
                self.scene.queue.as_ref(),
                &resources.radiance_provider,
                internal_viewport.0,
                internal_viewport.1,
                wgpu::TextureFormat::Rgba16Float,
            ).map_err(detailed_context("B2 readback failed"))?;
            Some((values, resources.diffuse_ibl))
        } else {
            None
        };

        let no_medium_frame = if include_no_medium {
            self.scene.clear_realtime_media()
                .map_err(detailed_context("NEPHELE acceptance no-medium detachment failed"))?;
            let no_medium = self.scene.render_nephele_acceptance_no_medium(
                material_set,
                env_maps,
                params,
                heightmap,
            );
            let reattach = self.scene.prepare_realtime_media_for_terrain(
                params,
                params.decoded(),
                media.medium(),
                media.version_value(),
            );
            let no_medium = no_medium
                .map_err(detailed_context("NEPHELE acceptance no-medium render failed"))?;
            reattach.map_err(detailed_context("NEPHELE acceptance media reattachment failed"))?;
            Some(no_medium)
        } else {
            None
        };

        let (beauty, media_aovs, no_medium_beauty, multiple_scatter_luminance) = py
            .allow_threads(|| {
                Ok::<_, anyhow::Error>((
                    frame.read_rgb_u8()?,
                    aov_frame.read_all_media_rgb()?,
                    no_medium_frame
                        .map(|frame| frame.read_rgb_u8())
                        .transpose()?,
                    capture_scatter_components
                        .then(|| aov_frame.read_in_scatter_multiple_luminance())
                        .transpose()?,
                ))
            }).map_err(detailed_context("NEPHELE acceptance readback failed"))?;
        reject_if! {
            media_aovs
                .iter()
                .flat_map(|array| array.iter())
                .any(|value| !value.is_finite()) => PyRuntimeError::new_err(
                "NEPHELE acceptance media AOV readback contains non-finite values",
            ),
        }
        let termination = resize_scalar_nearest(termination, internal_viewport, params.size_px)
            .map_err(detailed_error)?;
        let viewport = params.size_px;
        let termination = ndarray::Array2::from_shape_vec(
            (viewport.1 as usize, viewport.0 as usize),
            termination,
        ).or_runtime_error("failed to reshape termination_slice")?;
        let diagnostics = aov_frame.media_diagnostics_value()
            .map_err(detailed_context("NEPHELE acceptance diagnostics failed"))?;
        let diagnostic_u64 = |name: &str| -> PyResult<u64> {
            diagnostics
                .get(name)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    PyRuntimeError::new_err(format!(
                        "NEPHELE acceptance diagnostic {name} is missing or invalid"
                    ))
                })
        };
        let staging_bytes = self.scene.realtime_media_staging_bytes().map_err(detailed_error)?;
        self.scene.finish_certificate_capture(acceptance_capture)?;
        let allocation_report = crate::core::certificate::completed_ledger_report()
            .map_err(detailed_error)?;
        let memory = PyDict::new_bound(py);
        set_dict_fields!(memory; items
            "peak_host_visible_bytes" => allocation_report.peak_host_visible_bytes,
            "froxel_device_local_bytes" => diagnostic_u64("froxel_device_local_bytes")?,
            "density_majorant_device_local_bytes" => diagnostic_u64("density_device_local_bytes")?
                + diagnostic_u64("majorant_device_local_bytes")?,
            "staging_bytes" => staging_bytes,
            "readback_bytes" => media::acceptance_readback_bytes(
                    viewport,
                    internal_viewport,
                    no_medium_beauty.is_some(),
                ) + u64::from(capture_radiance_provider)
                    * u64::from(internal_viewport.0)
                    * u64::from(internal_viewport.1)
                    * 8,
        );

        let result = PyDict::new_bound(py);
        if let Some((radiance, irradiance)) = radiance_provider {
            result.set_item("radiance_provider", radiance.into_pyarray_bound(py))?;
            result.set_item("diffuse_ibl", irradiance)?;
        }
        result.set_item("beauty", beauty.into_pyarray_bound(py))?;
        apply_if!(let Some(no_medium_beauty) = no_medium_beauty =>
            result.set_item("no_medium_beauty", no_medium_beauty.into_pyarray_bound(py))?);
        try_each!((name, array) in [
            "transmittance",
            "in_scatter",
            "cloud_shadow",
            "optical_depth",
        ]
        .into_iter()
        .zip(media_aovs) => result.set_item(name, array.into_pyarray_bound(py)));
        apply_if!(let Some(luminance) = multiple_scatter_luminance =>
            result.set_item(
                "in_scatter_multiple_luminance",
                luminance.into_pyarray_bound(py),
            )?);
        result.set_item("termination_slice", termination.into_pyarray_bound(py))?;
        set_dict_fields!(result; froxel_depth, memory);
        let (camera_eye, camera_view, _) = TerrainScene::build_camera_matrices(params);
        let camera_target = glam::Vec3::from_array(params.cam_target);
        let camera_forward = (camera_target - camera_eye).normalize();
        repeat_calls! { bind [function glam::Vec3::new];
            camera_right => (camera_view.x_axis.x, camera_view.y_axis.x, camera_view.z_axis.x),
            camera_up => (camera_view.x_axis.y, camera_view.y_axis.y, camera_view.z_axis.y),
        };
        let camera_contract = PyDict::new_bound(py);
        camera_contract.set_item("origin", camera_eye.to_array())?;
        camera_contract.set_item("look_at", camera_target.to_array())?;
        camera_contract.set_item("up", camera_up.to_array())?;
        camera_contract.set_item("right", camera_right.to_array())?;
        camera_contract.set_item("forward", camera_forward.to_array())?;
        camera_contract.set_item("fov_y", params.fov_y_deg)?;
        result.set_item("camera_contract", camera_contract)?;
        let diagnostics_json = serde_json::to_string(&diagnostics).map_err(runtime_error)?;
        result.set_item(
            "diagnostics",
            py.import_bound("json")?
                .call_method1("loads", (diagnostics_json,))?,
        )?;
        Ok(result.into())
    }

    pub fn info(&self) -> String {
        format!(
            "TerrainRenderer(backend=wgpu, device={:?})",
            self.scene.device.features()
        )
    }

    /// Report the most recent native one-shot ANAMNESIS lookup.
    #[getter]
    fn last_anamnesis_cache_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        let report = &self.last_anamnesis_report;
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict, ref report; hits, misses);
        set_dict_fields!(dict, report; bytes_read, bytes_written, wall_ms_saved);
        set_dict_fields!(dict; items
            "hit_rate" => report.hit_rate(),
            "pass_keys" => &self.scene.last_anamnesis_pass_keys,
            "bypass_reason" => self.last_anamnesis_bypass_reason,
            "graph_command_submissions" => self.last_anamnesis_graph_submissions,
        );
        Ok(dict.into())
    }

    #[cfg(feature = "enable-gpu-instancing")]
    #[pyo3(signature = (batches))]
    pub fn set_scatter_batches(&mut self, batches: &PyAny) -> PyResult<()> {
        self.check_gpu_generation()?;
        use crate::terrain::scatter::{
            HlodConfig, ScatterWindSettingsNative, TerrainScatterBlendConfig,
            TerrainScatterContactConfig,
        };
        use pyo3::types::{PyDict, PyList};

        // Override only supplied fields, using the native configuration's defaults.
        macro_rules! read_settings {
            ($batch:ident, $settings:ident: $ty:ty, $context:expr, $prefix:literal;
                $($field:ident),+ $(,)?) => {
                let mut $settings = <$ty>::default();
                if let Some(dict) = $batch.section(stringify!($settings))? {
                    let fields = ScatterFields { dict, context: $context, prefix: $prefix };
                    $(if let Some(value) = fields.optional(stringify!($field))? {
                        $settings.$field = value;
                    })+
                }
            };
        }

        let batch_list = batches
            .downcast::<PyList>().or_runtime_error("batches must be a list of dicts")?;

        let mut native_batches = Vec::with_capacity(batch_list.len());
        for (batch_index, batch_any) in batch_list.iter().enumerate() {
            let batch_dict = batch_any.downcast::<PyDict>().map_err(|_| {
                PyRuntimeError::new_err(format!("scatter batch {batch_index} must be a dict"))
            })?;

            let context = format!("batch {batch_index}");
            let batch = ScatterFields {
                dict: batch_dict,
                context: &context,
                prefix: "",
            };
            let name = batch.optional("name")?;
            let color = batch
                .optional::<(f32, f32, f32, f32)>("color")?
                .map(|(r, g, b, a)| [r, g, b, a])
                .unwrap_or([0.85, 0.85, 0.85, 1.0]);
            let max_draw_distance = batch.optional("max_draw_distance")?;

            read_settings!(batch, terrain_blend: TerrainScatterBlendConfig, &context, "terrain_blend.";
                enabled, bury_depth, fade_distance);
            read_settings!(batch, terrain_contact: TerrainScatterContactConfig, &context, "terrain_contact.";
                enabled, distance, strength, vertical_weight);

            let transforms_any = batch.required("transforms")?;
            let transforms_array: numpy::PyReadonlyArray2<'_, f32> =
                transforms_any.extract().map_err(format_error!(block py e => PyRuntimeError;
                    "batch {batch_index}: 'transforms' must be a float32 array: {e}"
                ))?;
            reject_if!(transforms_array.ndim() != 2 || transforms_array.shape()[1] != 16 =>
                PyRuntimeError::new_err(format!(
                    "batch {batch_index}: transforms must have shape (N, 16)"
                )));
            let transforms =
                crate::util::map_vec(transforms_array.as_array().rows().into_iter(), |row| {
                    let mut out = [0.0f32; 16];
                    for (dst, src) in out.iter_mut().zip(row.iter()) {
                        *dst = *src;
                    }
                    out
                });

            let levels_any = batch.required("levels")?;
            let levels_list = levels_any.downcast::<PyList>().map_err(|_| {
                PyRuntimeError::new_err(format!(
                    "batch {batch_index}: 'levels' must be a list of dicts"
                ))
            })?;

            let mut levels = Vec::with_capacity(levels_list.len());
            for (level_index, level_any) in levels_list.iter().enumerate() {
                let level_dict = level_any.downcast::<PyDict>().map_err(|_| {
                    PyRuntimeError::new_err(format!(
                        "batch {batch_index} level {level_index} must be a dict"
                    ))
                })?;
                let level_context = format!("{context} level {level_index}");
                let level = ScatterFields {
                    dict: level_dict,
                    context: &level_context,
                    prefix: "",
                };
                let mesh_dict = level.as_dict("mesh", level.required("mesh")?)?;
                let mesh = crate::geometry::mesh_from_python_dict(mesh_dict).map_err(format_error!(block py e => PyRuntimeError;
                    "batch {batch_index} level {level_index}: invalid mesh: {e}"
                ))?;
                let max_distance = level.optional("max_distance")?;
                levels
                    .push(crate::terrain::scatter::TerrainScatterLevelSpec { mesh, max_distance });
            }

            read_settings!(batch, wind: ScatterWindSettingsNative, &format!("{context} wind"), "";
                enabled, direction_deg, speed, amplitude, rigidity, bend_start, bend_extent,
                gust_strength, gust_frequency, fade_start, fade_end);
            wind.validate()
                .map_err(|e| PyRuntimeError::new_err(format!("batch {batch_index}: {e}")))?;

            let hlod_config = batch
                .get("hlod")?
                .filter(|value| !value.is_none())
                .map(|value| -> PyResult<HlodConfig> {
                    let fields = ScatterFields {
                        dict: batch.as_dict("hlod", value)?,
                        prefix: "hlod.",
                        ..batch
                    };
                    let required = |key: &str| {
                        fields.get(key)?.ok_or_else(|| {
                            PyRuntimeError::new_err(format!("{context}: 'hlod.{key}' is required"))
                        })
                    };
                    // Missing keys take precedence over conversion errors in supplied values.
                    let distance = required("hlod_distance")?;
                    let radius = required("cluster_radius")?;
                    let ratio = required("simplify_ratio")?;
                    Ok(HlodConfig {
                        hlod_distance: fields.extract("hlod_distance", distance)?,
                        cluster_radius: fields.extract("cluster_radius", radius)?,
                        simplify_ratio: fields.extract("simplify_ratio", ratio)?,
                    })
                })
                .transpose()
                .map_err(|e| PyRuntimeError::new_err(format!("{context}: invalid 'hlod': {e}")))?;

            native_batches.push(super::scatter::TerrainScatterUploadBatch {
                name,
                color,
                physical_color: batch.flag("physical_color")?,
                surface_depth: batch.flag("surface_depth")?,
                max_draw_distance,
                terrain_blend,
                terrain_contact,
                transforms_rowmajor: transforms,
                levels,
                wind,
                hlod_config,
            });
        }

        self.scene.set_scatter_batches_native(native_batches)
            .map_err(detailed_context("Failed to set scatter batches"))
    }

    #[cfg(feature = "enable-gpu-instancing")]
    #[pyo3(signature = ())]
    pub fn clear_scatter_batches(&mut self) -> PyResult<()> {
        self.scene.clear_scatter_batches_native();
        Ok(())
    }

    #[cfg(feature = "enable-gpu-instancing")]
    #[pyo3(signature = ())]
    pub fn get_scatter_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let stats = self.scene.scatter_last_frame_stats();
        let dict = pyo3::types::PyDict::new(py);
        set_dict_fields!(dict, stats;
            batch_count, rendered_batches, total_instances, visible_instances, culled_instances,
            lod_instance_counts, hlod_cluster_draws, hlod_covered_instances, effective_draws
        );
        Ok(dict.into())
    }

    #[cfg(feature = "enable-gpu-instancing")]
    #[pyo3(signature = ())]
    pub fn get_scatter_memory_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        let report = self.scene.scatter_memory_report();
        let dict = pyo3::types::PyDict::new(py);
        set_dict_fields!(dict, report;
            batch_count, level_count, total_instances, vertex_buffer_bytes, index_buffer_bytes,
            instance_buffer_bytes, hlod_cluster_count, hlod_buffer_bytes
        );
        dict.set_item("total_buffer_bytes", report.total_buffer_bytes())?;
        Ok(dict.into())
    }

    #[pyo3(signature = ())]
    pub fn get_probe_memory_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = pyo3::types::PyDict::new(py);
        let probe_stride = std::mem::size_of::<crate::terrain::probes::GpuProbeData>() as u64;
        let probe_count = self
            .scene
            .probe_ssbo_bytes
            .checked_div(probe_stride)
            .unwrap_or(0);
        set_dict_fields!(dict; items
            "probe_count" => probe_count,
            "grid_uniform_bytes" => self.scene.probe_grid_uniform_bytes,
            "probe_ssbo_bytes" => self.scene.probe_ssbo_bytes,
            "total_bytes" => self.scene.probe_grid_uniform_bytes + self.scene.probe_ssbo_bytes,
        );
        Ok(dict.into())
    }

    #[pyo3(signature = ())]
    pub fn get_reflection_probe_memory_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = pyo3::types::PyDict::new(py);
        set_dict_fields!(dict; items
            "probe_count" => self.scene.reflection_probe_count,
            "resolution" => self.scene.reflection_probe_resolution,
            "mip_levels" => self.scene.reflection_probe_mip_levels,
            "grid_uniform_bytes" => self.scene.reflection_probe_grid_uniform_bytes,
            "cubemap_texture_bytes" => self.scene.reflection_probe_texture_bytes,
            "total_bytes" => self.scene.reflection_probe_grid_uniform_bytes
                + self.scene.reflection_probe_texture_bytes,
        );
        Ok(dict.into())
    }

    fn __repr__(&self) -> String {
        format!(
            "TerrainRenderer(features={:?})",
            self.scene.device.features()
        )
    }

    #[pyo3(
        text_signature = "(self, material_index, family, image_or_pyramid, virtual_size_px, fallback_color)"
    )]
    fn register_material_vt_source(
        &self,
        material_index: u32,
        family: String,
        image_or_pyramid: &Bound<'_, PyAny>,
        virtual_size_px: (u32, u32),
        fallback_color: Option<Vec<f32>>,
    ) -> PyResult<()> {
        self.check_gpu_generation()?;
        use pyo3::prelude::*;

        // Extract image data from numpy array or bytes
        let data = if let Ok(arr) = image_or_pyramid.extract::<Vec<u8>>() {
            arr
        } else if let Ok(arr_any) = image_or_pyramid.getattr("tobytes") {
            arr_any.call0()?.extract::<Vec<u8>>()?
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "image_or_pyramid must be bytes or numpy array",
            ));
        };

        // Parse fallback color
        let fallback = match fallback_color {
            Some(vec) if vec.len() >= 4 => [vec[0], vec[1], vec[2], vec[3]],
            _ => [0.5, 0.5, 0.5, 1.0],
        };

        let mut material_vt = self.lock_material_vt_for_python()?;

        material_vt
            .register_source(material_index, family, virtual_size_px, data, fallback)
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(text_signature = "(self)")]
    fn clear_material_vt_sources(&self) -> PyResult<()> {
        let mut material_vt = self.lock_material_vt_for_python()?;
        material_vt.clear_sources();
        Ok(())
    }

    #[pyo3(text_signature = "(self)")]
    fn get_material_vt_stats(&self) -> PyResult<std::collections::HashMap<String, f32>> {
        let material_vt = self.lock_material_vt_for_python()?;
        Ok(material_vt.get_stats())
    }

    /// VERITAS test seam: pin the exact ordered tile list the next physical
    /// render pages in, bypassing camera-driven request collection. Each
    /// entry is ``(family, material_index, tile_x, tile_y, mip_level)``; an
    /// empty list renders with no resident tiles. Setting the schedule
    /// resets the VT runtime so the next render starts empty.
    #[pyo3(text_signature = "(self, schedule)")]
    fn set_material_vt_residency_schedule_for_test(
        &self,
        schedule: Vec<(String, u32, u32, u32, u32)>,
    ) -> PyResult<()> {
        let mut material_vt = self.lock_material_vt_for_python()?;
        material_vt
            .set_test_residency_schedule(schedule)
            .map_err(PyRuntimeError::new_err)
    }

    /// Test hook for the mandatory live feedback-retention acceptance gate.
    /// The request is inserted into the active renderer VT runtime, held while
    /// feedback is forced not-ready, then converges through the normal upload
    /// path after the requested number of frames.
    #[pyo3(text_signature = "(self, not_ready_frames)")]
    fn force_vt_feedback_not_ready_for_test(&self, not_ready_frames: u32) -> PyResult<()> {
        let mut material_vt = self.lock_material_vt_for_python()?;
        material_vt
            .force_live_retention_probe(not_ready_frames)
            .map_err(PyRuntimeError::new_err)
    }

    /// TESSELLA win 6: the retained VT request set as
    /// `(family_slot, material_index, mip_level, tile_x, tile_y)` tuples.
    ///
    /// The retention gate compares this SET across a forced not-ready feedback
    /// window; `get_material_vt_stats()["retained_requests"]` only reports its
    /// cardinality, which cannot tell a preserved set from a silently swapped
    /// one of the same size.
    #[pyo3(text_signature = "(self)")]
    fn read_retained_vt_requests(&self) -> PyResult<Vec<(u32, u32, u32, u32, u32)>> {
        let material_vt = self.lock_material_vt_for_python()?;
        Ok(material_vt.retained_request_set())
    }

    /// CHRONOS test seam: the exact resident material-VT page set after the
    /// last render as `(family_slot, material_index, mip_level, tile_x,
    /// tile_y)` tuples, so a compiled-residency gate can assert set equality
    /// rather than the `resident_pages` count alone.
    #[pyo3(text_signature = "(self)")]
    fn read_material_vt_resident_pages_for_test(&self) -> PyResult<Vec<(u32, u32, u32, u32, u32)>> {
        let material_vt = self.lock_material_vt_for_python()?;
        Ok(material_vt.resident_page_set())
    }

    /// Exact family-specific records emitted by the most recently staged GPU
    /// material-VT feedback pass. CPU prefetch and test-seeded requests are
    /// intentionally excluded.
    #[pyo3(text_signature = "(self)")]
    fn read_latest_vt_shader_feedback(&self) -> PyResult<Vec<(u32, u32, u32, u32, u32)>> {
        self.scene.drain_latest_material_vt_shader_feedback()
            .map_err(detailed_context("Failed to read material VT shader feedback"))
    }

    /// Return `(tile_id, triangle_id)` identities for visibility-buffer
    /// pixels. Background pixels return `None`.
    #[pyo3(text_signature = "(self, pixels)")]
    fn pick_visibility_pixels(&self, pixels: Vec<(u32, u32)>) -> PyResult<Vec<Option<(u32, u32)>>> {
        self.check_gpu_generation()?;
        self.scene.pick_visibility_pixels(&pixels).map_err(runtime_error)
    }

    /// Independent CPU-BVH oracle for TESSELLA visibility-buffer acceptance.
    #[pyo3(text_signature = "(self, pixels)")]
    fn pick_visibility_pixels_cpu(
        &self,
        pixels: Vec<(u32, u32)>,
    ) -> PyResult<Vec<Option<(u32, u32)>>> {
        self.scene.pick_visibility_pixels_cpu(&pixels).map_err(runtime_error)
    }

    /// Read-only snapped CPU geometry and independently computed LOD evidence.
    #[pyo3(text_signature = "(self)")]
    fn _visibility_cpu_frame(&self) -> PyResult<String> {
        self.scene.visibility_cpu_frame().map_err(runtime_error)
    }

    /// VERITAS: resident-tile provenance for unresolved shader demand in the
    /// last rendered frame.
    ///
    /// Blocking drain of the VT feedback stream, resolved on the CPU to the
    /// resident mip each sampled texel actually landed on. Returns one dict
    /// per deduplicated tile: `{family, family_slot, source_id, tile_x,
    /// tile_y, mip_level, content_hash}` (hash hex-encoded). Empty when the
    /// terrain VT/feedback path is inactive or the latest frame had no
    /// unresolved desired pages.
    #[pyo3(text_signature = "(self)")]
    fn read_contributing_tiles(&self, py: Python<'_>) -> PyResult<PyObject> {
        let tiles = self.scene.read_material_vt_contributing_tiles()
            .map_err(detailed_context("Failed to read contributing tiles"))?;

        contributing_tiles_to_py(py, tiles)
    }

    /// Resolve a retained raw VT shader-feedback snapshot against currently
    /// resident pages, preserving `read_contributing_tiles()` last-frame
    /// semantics. Feedback entries are `(family_slot, material_index,
    /// mip_level, tile_x, tile_y)`.
    #[pyo3(text_signature = "(self, feedback)")]
    fn resolve_captured_vt_feedback_provenance(
        &self,
        py: Python<'_>,
        feedback: Vec<(u32, u32, u32, u32, u32)>,
    ) -> PyResult<PyObject> {
        let tiles = self.scene.resolve_captured_material_vt_feedback(&feedback)
            .map_err(detailed_context("Failed to resolve captured VT feedback provenance"))?;
        contributing_tiles_to_py(py, tiles)
    }

    #[cfg(feature = "enable-renderer-config")]
    pub fn get_config(&self) -> PyResult<String> {
        let config = self.scene.config.lock().map_err(runtime_context("Failed to lock config"))?;
        serde_json::to_string_pretty(&*config).map_err(runtime_context("Failed to serialize config"))
    }

    /// BOP-P2-02: enable runtime height-tile streaming for clipmap terrain.
    ///
    /// Builds a bounded sparse height atlas, GPU page table, asynchronous
    /// loader, and camera-driven clipmap demand. Until the asynchronously
    /// requested root tile is resident, all terrain passes keep using the
    /// overview supplied to the render call; afterwards page misses walk to
    /// the pinned root. `coarse_prefill=true` requests that root asynchronously
    /// at construction; false defers it until camera demand requests the local
    /// ancestor chain. The option never performs synchronous I/O. Flat
    /// streaming accepts `lod` in `0..=6`, bounding complete-root expansion
    /// to at most 64 x 64 live mosaic tiles.
    ///
    /// Two independent limits apply. `max_resident_bytes` bounds the
    /// height-tile working set: resident tile slots times per-tile texel
    /// bytes (R32 height + R8 coverage); it must hold at least one tile.
    /// `max_gpu_visible_bytes` is the hard ceiling on every tracked height
    /// allocation (atlas, page table, upload ring, overview double residency)
    /// and is always clamped to the ORBIS 512 MiB envelope; `None` selects
    /// that envelope. Construction fails if either limit cannot be met.
    #[pyo3(signature = (terrain_extent_m, ring_count=4, ring_resolution=64, lod=2, tile_resolution=128, max_in_flight=16, pool_size=2, dem=None, coarse_prefill=true, max_resident_bytes=None, max_gpu_visible_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn enable_height_streaming(
        &mut self,
        terrain_extent_m: f32,
        ring_count: u32,
        ring_resolution: u32,
        lod: u32,
        tile_resolution: u32,
        max_in_flight: usize,
        pool_size: usize,
        dem: Option<PyReadonlyArray2<f32>>,
        coarse_prefill: bool,
        max_resident_bytes: Option<u64>,
        max_gpu_visible_bytes: Option<u64>,
    ) -> PyResult<()> {
        self.check_gpu_generation()?;
        validate_streaming_extent(terrain_extent_m)?;
        super::streaming::validate_flat_height_streaming_lod(lod).map_err(value_error)?;
        let reader: Arc<dyn HeightReader> = match dem {
            Some(arr) => {
                let a = arr.as_array();
                let (h, w) = (a.shape()[0], a.shape()[1]);
                reject_if!(h < 2 || w < 2 =>
                    PyRuntimeError::new_err("dem must be at least 2x2 for bilinear tile slicing"));
                Arc::new(super::streaming::DemSliceHeightReader::new(
                    a.iter().copied().collect(),
                    w,
                    h,
                ))
            }
            None => {
                return Err(PyRuntimeError::new_err(
                    "dem is required; synthetic height streaming is test-only",
                ))
            }
        };
        HeightVtFamilyRuntime::install(
            &mut self.scene,
            terrain_extent_m,
            ring_count,
            ring_resolution,
            lod,
            tile_resolution,
            max_in_flight,
            pool_size,
            reader,
            coarse_prefill,
            max_resident_bytes,
            max_gpu_visible_bytes,
            false,
            OverviewUvTransform::identity(),
            super::streaming::DEFAULT_HEIGHT_OVERVIEW_SIZE,
        ).map_err(detailed_context("enable_height_streaming failed"))
    }

    /// Enable legacy flat COG height streaming. Enabling globe support at
    /// compile time does not alter this method's coordinate or mesh semantics;
    /// planetary callers must use `enable_height_streaming_cog_globe`. Flat
    /// streaming accepts `lod` in `0..=6` so root expansion remains bounded.
    /// `max_resident_bytes` and `max_gpu_visible_bytes` follow
    /// `enable_height_streaming`.
    #[cfg(feature = "cog_streaming")]
    #[pyo3(signature = (dataset, terrain_extent_m, ring_count=4, ring_resolution=64, lod=2, tile_resolution=128, max_in_flight=16, pool_size=2, coarse_prefill=true, max_resident_bytes=None, overview_lonlat_bounds=None, max_gpu_visible_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn enable_height_streaming_cog(
        &mut self,
        dataset: &crate::terrain::cog::py_bindings::PyCogDataset,
        terrain_extent_m: f32,
        ring_count: u32,
        ring_resolution: u32,
        lod: u32,
        tile_resolution: u32,
        max_in_flight: usize,
        pool_size: usize,
        coarse_prefill: bool,
        max_resident_bytes: Option<u64>,
        overview_lonlat_bounds: Option<(f64, f64, f64, f64)>,
        max_gpu_visible_bytes: Option<u64>,
    ) -> PyResult<()> {
        self.check_gpu_generation()?;
        validate_streaming_extent(terrain_extent_m)?;
        super::streaming::validate_flat_height_streaming_lod(lod).map_err(value_error)?;
        let reader: Arc<dyn HeightReader> = dataset.reader();
        let overview = overview_lonlat_bounds
            .map(OverviewUvTransform::from_lonlat_bounds)
            .transpose()
            .map_err(pyo3::exceptions::PyValueError::new_err)?
            .unwrap_or_else(OverviewUvTransform::identity);
        HeightVtFamilyRuntime::install(
            &mut self.scene,
            terrain_extent_m,
            ring_count,
            ring_resolution,
            lod,
            tile_resolution,
            max_in_flight,
            pool_size,
            reader,
            coarse_prefill,
            max_resident_bytes,
            max_gpu_visible_bytes,
            false,
            overview,
            super::streaming::DEFAULT_HEIGHT_OVERVIEW_SIZE,
        ).map_err(detailed_context("enable_height_streaming_cog failed"))
    }

    /// Enable camera-relative planetary COG height streaming with f64 ECEF
    /// camera updates and bounded target-LOD footprints.
    /// `max_resident_bytes` and `max_gpu_visible_bytes` follow
    /// `enable_height_streaming`.
    #[cfg(all(feature = "cog_streaming", feature = "enable-globe"))]
    #[pyo3(signature = (dataset, terrain_extent_m, ring_count=4, ring_resolution=64, lod=2, tile_resolution=128, max_in_flight=16, pool_size=2, coarse_prefill=true, max_resident_bytes=None, overview_lonlat_bounds=None, max_gpu_visible_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn enable_height_streaming_cog_globe(
        &mut self,
        dataset: &crate::terrain::cog::py_bindings::PyCogDataset,
        terrain_extent_m: f32,
        ring_count: u32,
        ring_resolution: u32,
        lod: u32,
        tile_resolution: u32,
        max_in_flight: usize,
        pool_size: usize,
        coarse_prefill: bool,
        max_resident_bytes: Option<u64>,
        overview_lonlat_bounds: Option<(f64, f64, f64, f64)>,
        max_gpu_visible_bytes: Option<u64>,
    ) -> PyResult<()> {
        self.check_gpu_generation()?;
        self.enable_height_streaming_cog_globe_with_overview_capacity(
            dataset,
            terrain_extent_m,
            ring_count,
            ring_resolution,
            lod,
            tile_resolution,
            max_in_flight,
            pool_size,
            coarse_prefill,
            max_resident_bytes,
            overview_lonlat_bounds,
            max_gpu_visible_bytes,
            super::streaming::DEFAULT_HEIGHT_OVERVIEW_SIZE,
        )
    }

    /// BOP-P2-02: drop the streaming state; renders fall back to the
    /// per-call overview heightmap.
    pub fn disable_height_streaming(&mut self) {
        assign_fields!(self.scene; value None => height_streaming, geometry_provider);
    }

    /// BOP-P2-02: one streaming step — update the clipmap center from the
    /// camera position, request missing height tiles asynchronously, and
    /// drain completed tiles into the GPU mosaic. Returns a stats dict.
    #[pyo3(signature = (camera_pos, max_uploads=8))]
    pub fn stream_height_tiles(
        &mut self,
        py: Python<'_>,
        camera_pos: (f32, f32, f32),
        max_uploads: usize,
    ) -> PyResult<PyObject> {
        self.check_gpu_generation()?;
        self.stream_height_from_camera(
            py,
            HeightStreamingCamera::Flat(glam::Vec3::new(camera_pos.0, camera_pos.1, camera_pos.2)),
            max_uploads,
        )
    }

    /// Advance planetary COG streaming from a double-precision ECEF camera.
    /// The dedicated entry point avoids truncating Earth-scale positions to
    /// f32 before the clipmap establishes its camera-relative frame.
    #[cfg(feature = "enable-globe")]
    #[pyo3(signature = (camera_ecef, max_uploads=8))]
    pub fn stream_height_tiles_globe(
        &mut self,
        py: Python<'_>,
        camera_ecef: (f64, f64, f64),
        max_uploads: usize,
    ) -> PyResult<PyObject> {
        self.check_gpu_generation()?;
        let camera = glam::DVec3::new(camera_ecef.0, camera_ecef.1, camera_ecef.2);
        reject_if!(!camera.is_finite() || camera.length_squared() == 0.0 =>
            PyRuntimeError::new_err("globe streaming camera ECEF must be finite and non-zero"));
        let focus =
            camera.normalize() * crate::terrain::clipmap::globe::GlobeFrame::WGS84_MEAN_RADIUS_M;
        self.stream_height_tiles_globe_focus(py, camera, focus, max_uploads)
    }

    /// Test-only completion barrier for submitted uploads and pending reads.
    /// Streaming and rendering retain their nonblocking production paths.
    fn _wait_height_streaming(&mut self, py: Python<'_>) -> PyResult<()> {
        self.check_gpu_generation()?;
        let device = self.scene.device.clone();
        let runtime = self.scene.height_streaming.as_mut();
        py.allow_threads(move || {
            crate::core::gpu::wait_for_device_idle(&device);
            apply_if!(let Some(runtime) = runtime => runtime.wait_for_loader_for_test()?);
            Ok::<(), String>(())
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// BOP-P2-02: current streaming stats without advancing the stream.
    pub fn height_streaming_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let state = self
            .scene
            .height_streaming
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(HEIGHT_STREAMING_DISABLED))?;
        let stats = state.stats().map_err(detailed_context("height streaming failed"))?;
        height_streaming_stats_to_py(py, &stats)
    }
}

#[cfg(feature = "enable-globe")]
impl TerrainRenderer {
    pub(crate) fn stream_height_tiles_globe_focus(
        &mut self,
        py: Python<'_>,
        camera_ecef: glam::DVec3,
        focus_ecef: glam::DVec3,
        max_uploads: usize,
    ) -> PyResult<PyObject> {
        self.stream_height_from_camera(
            py,
            HeightStreamingCamera::Globe {
                camera_anchor: camera_ecef,
                focus_ecef,
            },
            max_uploads,
        )
    }
}

impl TerrainRenderer {
    fn lock_material_vt_for_python(
        &self,
    ) -> PyResult<std::sync::MutexGuard<'_, super::virtual_texture::TerrainMaterialVT>> {
        self.scene.material_vt.lock().map_err(runtime_context("Failed to lock material_vt"))
    }

    fn reset_one_shot_cache_report(&mut self, bypass_reason: Option<&'static str>) {
        self.last_anamnesis_report = crate::core::anamnesis::CacheReport::default();
        self.last_anamnesis_graph_submissions = 0;
        self.last_anamnesis_bypass_reason = bypass_reason;
        self.scene.last_anamnesis_pass_keys.clear();
    }

    fn prepare_one_shot_render(
        &self,
        py: Python<'_>,
        params: &render_params::TerrainRenderParams,
        material_count: u32,
        error_context: &str,
    ) -> PyResult<()> {
        self.scene
            .validate_material_vt_request(params, material_count)
            .map_err(|error| PyRuntimeError::new_err(format!("{error_context}: {error:#}")))?;
        if let Some(media) = &params.media {
            let media = media.borrow(py);
            self.scene
                .prepare_realtime_media_for_terrain(
                    params,
                    params.decoded(),
                    media.medium(),
                    media.version_value(),
                ).map_err(detailed_context("Media preparation failed"))?;
        } else {
            self.scene.clear_realtime_media().map_err(detailed_context("Media removal failed"))?;
        }
        Ok(())
    }

    fn stream_height_from_camera(
        &mut self,
        py: Python<'_>,
        camera: HeightStreamingCamera,
        max_uploads: usize,
    ) -> PyResult<PyObject> {
        let queue = self.scene.queue.clone();
        let feedback_uvs = self.scene.material_vt.lock()
            .or_runtime_error("material VT mutex poisoned")?
            .latest_feedback_uvs();
        let (globe, disabled_error, mode_error) = match &camera {
            HeightStreamingCamera::Flat(_) => (
                false,
                HEIGHT_STREAMING_DISABLED,
                "COG globe height streaming requires stream_height_tiles_globe() with f64 ECEF coordinates",
            ),
            #[cfg(feature = "enable-globe")]
            HeightStreamingCamera::Globe { .. } => (
                true,
                "height streaming not enabled; call enable_height_streaming_cog_globe() first",
                "flat height streaming requires stream_height_tiles()",
            ),
        };
        let state = self
            .scene
            .height_streaming
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err(disabled_error))?;
        reject_if!(state.is_globe() != globe => PyRuntimeError::new_err(mode_error));
        let stats = state
            .stream_step(queue.as_ref(), camera, &feedback_uvs, max_uploads)
            .map_err(detailed_context("height streaming failed"))?;
        if globe {
            // Each ECEF update sets a new tangent frame for globe meshes.
            self.scene.geometry_provider = None;
        }
        height_streaming_stats_to_py(py, &stats)
    }

    /// Reserve the exact regional overview capacity required by the internal
    /// GlobeTerrainScene switching path. This does not add a Python API option.
    #[cfg(all(feature = "cog_streaming", feature = "enable-globe"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enable_height_streaming_cog_globe_with_overview_capacity(
        &mut self,
        dataset: &crate::terrain::cog::py_bindings::PyCogDataset,
        terrain_extent_m: f32,
        ring_count: u32,
        ring_resolution: u32,
        lod: u32,
        tile_resolution: u32,
        max_in_flight: usize,
        pool_size: usize,
        coarse_prefill: bool,
        max_resident_bytes: Option<u64>,
        overview_lonlat_bounds: Option<(f64, f64, f64, f64)>,
        max_gpu_visible_bytes: Option<u64>,
        overview_reservation_size: u32,
    ) -> PyResult<()> {
        validate_streaming_extent(terrain_extent_m)?;
        let reader: Arc<dyn HeightReader> = dataset.reader();
        let overview = overview_lonlat_bounds
            .map(OverviewUvTransform::from_lonlat_bounds)
            .transpose()
            .map_err(pyo3::exceptions::PyValueError::new_err)?
            .unwrap_or_else(OverviewUvTransform::identity);
        HeightVtFamilyRuntime::install(
            &mut self.scene,
            terrain_extent_m,
            ring_count,
            ring_resolution,
            lod,
            tile_resolution,
            max_in_flight,
            pool_size,
            reader,
            coarse_prefill,
            max_resident_bytes,
            max_gpu_visible_bytes,
            true,
            overview,
            overview_reservation_size,
        ).map_err(detailed_context("enable_height_streaming_cog_globe failed"))
    }
}

fn validate_streaming_extent(terrain_extent_m: f32) -> PyResult<()> {
    result_if!(
        terrain_extent_m.is_finite() && terrain_extent_m > 0.0 => (),
        PyRuntimeError::new_err(
            "terrain_extent_m must be a positive finite value",
        ),
    )
}

fn contributing_tiles_to_py(
    py: Python<'_>,
    tiles: Vec<crate::core::provenance::ContributingTile>,
) -> PyResult<PyObject> {
    use crate::core::provenance::{to_hex, FAMILY_NAMES};

    let out = pyo3::types::PyList::empty_bound(py);
    for tile in tiles {
        let dict = pyo3::types::PyDict::new_bound(py);
        let family = FAMILY_NAMES
            .get(tile.family_slot as usize)
            .copied()
            .unwrap_or("unknown");
        dict.set_item("family", family)?;
        set_dict_fields!(dict, tile; family_slot, source_id, tile_x, tile_y, mip_level);
        dict.set_item("content_hash", to_hex(&tile.content_hash))?;
        out.append(dict)?;
    }
    Ok(out.into())
}

fn height_streaming_stats_to_py(
    py: Python<'_>,
    stats: &super::streaming::HeightStreamingStats,
) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("center", (stats.center.x, stats.center.y))?;
    set_dict_fields!(dict, stats;
        pending_ring_tiles, loaded_ring_tiles, resident_fine_tiles, resident_ancestor_tiles,
        total_tiles, tiles_requested, tiles_uploaded, coarse_prefilled, resident_height_bytes,
        gpu_visible_current_bytes, gpu_visible_high_water_bytes, ancestor_fallbacks, converged,
        loader_pending, loader_completed, bounded_steps
    );
    dict.set_item("effective_target_lod", stats.effective_target_lod)?;
    dict.set_item("coarse_prefill_enabled", stats.coarse_prefill_enabled)?;
    dict.set_item("required_leaf_tiles", stats.required_leaf_tiles)?;
    dict.set_item("page_table_updates", stats.page_table_updates)?;
    Ok(dict.into())
}

#[cfg(test)]
mod nephele_acceptance_tests {
    use super::resize_scalar_nearest;

    #[test]
    fn termination_slice_resolves_to_public_capture_dimensions() {
        let source = vec![0.0, 1.0, 2.0, 3.0];
        let resolved = resize_scalar_nearest(source, (2, 2), (4, 4)).unwrap();
        assert_eq!(resolved.len(), 16);
        assert_eq!(&resolved[0..4], &[0.0, 0.0, 1.0, 1.0]);
        assert_eq!(&resolved[12..16], &[2.0, 2.0, 3.0, 3.0]);
    }
}
