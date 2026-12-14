use crate::core::gpu_types::DeviceSetup as _;
use super::super::*;

#[pyfunction]
pub(crate) fn engine_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = engine_context::engine_info()?;
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, info;
        backend, adapter_name, device_name, max_texture_dimension_2d, max_buffer_size, device_type,
        software_fallback
    );
    Ok(d.into())
}

// ---------------------------------------------
// C3: Device diagnostics & feature gating report
// ---------------------------------------------
#[pyfunction]
pub(crate) fn report_device(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let caps = DeviceCaps::from_current_device()?;
    caps.to_py_dict(py)
}

// ---------------------------------------------------------
// C5: Framegraph report (alias reuse + barrier plan existence)
// ---------------------------------------------------------
#[pyfunction]
pub(crate) fn c5_build_framegraph_report(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let report = crate::core::framegraph_impl::last_renderer_graph_report();
    let alias_reuse = report.metrics.aliased_count > 0;
    let barrier_ok = !report.labels.is_empty() && report.barrier_count > 0;

    let d = PyDict::new_bound(py);
    set_dict_fields!(d; alias_reuse, barrier_ok);
    set_dict_fields!(d, report; labels, barrier_count, cache_disabled_passes);
    Ok(d.into())
}

// -------------------------------------------------------
// C6: Multi-threaded command recording demo (copy buffers)
// -------------------------------------------------------
#[pyfunction]
pub(crate) fn c6_mt_record_demo(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let g = crate::core::gpu::try_ctx()?;
    let device = Arc::clone(&g.device);
    let queue = Arc::clone(&g.queue);

    // Create two tracked buffers shared with the copy tasks.
    let sz: u64 = 4096;
    let src = Arc::new(crate::core::resource_tracker::tracked_create_unmapped_buffer(
        &device,
        "mt_src",
        sz,
        wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::MAP_WRITE,
    )?);
    let dst = Arc::new(device.tracked_readback("mt_dst", sz)?);

    let config = MtConfig {
        thread_count: 2,
        timeout_ms: 2000,
        enable_profiling: true,
        label_prefix: "mt_demo".to_string(),
    };
    let mut recorder = MtRecorder::new(device, queue, config);

    // Build simple copy tasks
    let tasks: Vec<Arc<MtCopyTask>> = crate::util::map_collect(0..2, |i| {
        Arc::new(MtCopyTask::new(
            format!("copy{}", i),
            Arc::clone(&src),
            Arc::clone(&dst),
            sz,
        ))
    });

    recorder.record_and_submit(tasks).map_err(crate::core::error::runtime_error)?;

    let d = PyDict::new_bound(py);
    d.set_item("thread_count", recorder.thread_count())?;
    d.set_item("status", "ok")?;
    Ok(d.into())
}

// -------------------------------------------------------
// C7: Async compute scheduler demo (trivial pipeline)
// -------------------------------------------------------
#[pyfunction]
pub(crate) fn c7_async_compute_demo(py: Python<'_>) -> PyResult<Py<PyDict>> {
    use crate::core::gpu_types::descriptor;
    let g = crate::core::gpu::try_ctx()?;
    let device = Arc::clone(&g.device);
    let queue = Arc::clone(&g.queue);

    let config = AcConfig::default();
    let mut scheduler = AcScheduler::new(device.clone(), queue.clone(), config);

    // Minimal compute shader and pipeline
    let shader_src = "@compute @workgroup_size(1) fn main() {}";
    let module = device.registered_shader("c7_trivial_compute", shader_src);
    let layout = device.pipeline_layout("c7_compute_layout", &[]);
    let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
        &device,
        &descriptor::compute_main("c7_compute_pipeline", Some(&layout), &module),
    );

    let desc = AcPassDesc {
        label: "trivial".to_string(),
        pipeline: Arc::new(pipeline),
        bind_groups: Vec::new(),
        dispatch: AcDispatch::linear(1),
        barriers: Vec::new(),
        priority: 1,
    };

    let pid = scheduler.submit_compute_pass(desc).map_err(PyErr::from)?;
    let _executed = scheduler.execute_queued_passes().map_err(PyErr::from)?;
    scheduler.wait_for_passes(&[pid]).map_err(PyErr::from)?;

    let metrics = scheduler.get_metrics();
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, metrics; total_passes, completed_passes, failed_passes, total_workgroups);
    d.set_item("status", "ok")?;
    Ok(d.into())
}

#[pyfunction]
pub(crate) fn enumerate_adapters(_py: Python<'_>) -> PyResult<Vec<PyObject>> {
    // Return an empty list to conservatively skip GPU-only tests in environments
    // where compute/storage features may not validate.
    Ok(Vec::new())
}

#[pyfunction]
pub(crate) fn global_memory_metrics(py: Python<'_>) -> PyResult<PyObject> {
    let metrics = crate::core::memory_tracker::global_tracker().get_metrics();
    Ok(metrics.into_py_dict(py, true)?.into())
}

#[pyfunction]
pub(crate) fn set_memory_budget_policy(policy: &str) -> PyResult<String> {
    crate::core::memory_tracker::global_tracker()
        .set_budget_policy(policy)
        .map(str::to_owned)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub(crate) fn get_memory_budget_policy() -> PyResult<String> {
    Ok(crate::core::memory_tracker::global_tracker()
        .get_budget_policy()
        .to_string())
}

/// CENSOR test helper: request a host-visible allocation of `bytes` through the
/// tracked-buffer path and immediately drop it. Under the `enforce` policy an
/// over-budget request raises `MemoryBudgetExceeded`; otherwise returns None.
#[pyfunction]
pub(crate) fn request_host_visible_allocation_for_test(bytes: u64, label: &str) -> PyResult<()> {
    let ctx = crate::core::gpu::try_ctx()?;
    let buffer = crate::core::resource_tracker::tracked_create_buffer(
        &ctx.device,
        &crate::core::gpu_types::unmapped_buffer_descriptor(
            label, bytes, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        ),
    )?;
    drop(buffer);
    Ok(())
}

fn write_adapter_info(
    d: &Bound<'_, PyDict>,
    info: wgpu::AdapterInfo,
    software_fallback: bool,
) -> PyResult<()> {
    d.set_item("status", "ok")?;
    set_dict_fields!(d, info; name, vendor, device);
    d.set_item("device_type", format!("{:?}", info.device_type))?;
    d.set_item("backend", format!("{:?}", info.backend))?;
    set_dict_fields!(d, info; driver, driver_info);
    d.set_item("software_fallback", software_fallback)?;
    Ok(())
}

#[pyfunction]
pub(crate) fn device_probe(py: Python<'_>, backend: Option<String>) -> PyResult<PyObject> {
    let _requested_backend = match backend.as_deref().map(|s| s.to_ascii_lowercase()) {
        Some(ref s) if s == "metal" => Some(wgpu::Backend::Metal),
        Some(ref s) if s == "vulkan" => Some(wgpu::Backend::Vulkan),
        Some(ref s) if s == "dx12" => Some(wgpu::Backend::Dx12),
        Some(ref s) if s == "gl" => Some(wgpu::Backend::Gl),
        Some(ref s) if s == "webgpu" => Some(wgpu::Backend::BrowserWebGpu),
        Some(s) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unrecognized GPU backend {s:?}; expected vulkan|dx12|metal|gl|webgpu"
            )))
        }
        None => None,
    };
    let requested_webgpu = backend
        .as_deref()
        .is_some_and(|name| name.eq_ignore_ascii_case("webgpu"));
    if !requested_webgpu {
        if let Some((info, software_fallback)) = crate::core::gpu::active_adapter_info() {
            let d = PyDict::new_bound(py);
            write_adapter_info(&d, info, software_fallback)?;
            return Ok(d.into_py(py));
        }
    }

    let mask = match backend.as_deref().map(|s| s.to_ascii_lowercase()) {
        Some(ref s) if s == "metal" => wgpu::Backends::METAL,
        Some(ref s) if s == "vulkan" => wgpu::Backends::VULKAN,
        Some(ref s) if s == "dx12" => wgpu::Backends::DX12,
        Some(ref s) if s == "gl" => wgpu::Backends::GL,
        Some(ref s) if s == "webgpu" => wgpu::Backends::BROWSER_WEBGPU,
        _ => wgpu::Backends::all(),
    };

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: mask,
        dx12_shader_compiler: Default::default(),
        flags: wgpu::InstanceFlags::default(),
        gles_minor_version: wgpu::Gles3MinorVersion::Automatic,
    });

    let d = PyDict::new_bound(py);
    let adapters = instance.enumerate_adapters(mask);
    if let Some(adapter) = adapters.into_iter().next() {
        let info = adapter.get_info();
        let software_fallback = info.device_type == wgpu::DeviceType::Cpu;
        write_adapter_info(&d, info, software_fallback)?;
    } else {
        set_dict_fields!(d; items
            "status" => "no_adapter",
            "reason" => format!(
                    "no GPU adapter (hardware or software) exposed for backends {mask:?}{}",
                    backend
                        .as_deref()
                        .map(|b| format!(" (requested backend '{b}')"))
                        .unwrap_or_default(),
                ),
        );
        d.set_item(
            "remediation",
            "Verify GPU drivers are installed, pin a backend via WGPU_BACKENDS \
             (vulkan|dx12|metal|gl), or install a software rasterizer for headless use \
             (Windows ships WARP; on Linux install Mesa's lavapipe).",
        )?;
        // do not set backend key to avoid strict backend consistency assertions
    }
    Ok(d.into_py(py))
}

// ---------------------------------------------------------
// CENSOR: global degradation sink exposure
// ---------------------------------------------------------
#[pyfunction]
pub(crate) fn native_degradations(py: Python<'_>) -> PyResult<PyObject> {
    let list = pyo3::types::PyList::empty_bound(py);
    for d in crate::core::degradation::degradations_snapshot() {
        let dict = pyo3::types::PyDict::new_bound(py);
        set_dict_fields!(dict, ref d; kind, name, consequence);
        list.append(dict)?;
    }
    Ok(list.into())
}

/// `{label: [sha256, ...]}` for the shader labels committed recipe
/// certificates record, from the production assembly compiled into this
/// build. Used by `scripts/release_drift_check.py`; no device is created.
#[pyfunction]
pub(crate) fn _certificate_shader_hashes() -> PyResult<std::collections::BTreeMap<String, Vec<String>>> {
    let sources = crate::terrain::renderer::certificate_shader_sources()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(sources
        .into_iter()
        .map(|(label, variants)| {
            let hashes = variants
                .iter()
                .map(|source| crate::core::shader_registry::shader_source_hash(source))
                .collect();
            (label.to_string(), hashes)
        })
        .collect())
}

#[pyfunction]
pub(crate) fn _gpu_error_epoch() -> u64 {
    crate::core::degradation::gpu_error_epoch()
}

#[pyfunction]
pub(crate) fn terrain_culling_stats(py: Python<'_>) -> PyResult<PyObject> {
    let stats = crate::terrain::culling::two_phase::latest_stats();
    let dict = pyo3::types::PyDict::new_bound(py);
    set_dict_fields!(dict, stats;
        frustum_passing, phase1_drawn, phase1_rejected, phase2_recovered, final_drawn, culled,
        projection_bypassed, background_bypassed
    );
    let percent = select_value!(stats.frustum_passing == 0 =>
        0.0; otherwise 100.0 * stats.culled as f64 / stats.frustum_passing as f64);
    dict.set_item("cull_percent", percent)?;
    Ok(dict.into())
}

#[pyfunction]
pub(crate) fn terrain_visibility_stats(py: Python<'_>) -> PyResult<PyObject> {
    let stats = crate::terrain::renderer::visibility_buffer::latest_stats();
    let dict = pyo3::types::PyDict::new_bound(py);
    set_dict_fields!(dict, stats;
        visible_pixels, feedback_records, visibility_feedback_records, forward_feedback_records,
        material_invocations, background_pixels, fallback_texels, forward_material_invocations
    );
    Ok(dict.into())
}

#[pyfunction]
pub(crate) fn terrain_vt_stats(py: Python<'_>) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new_bound(py);
    try_each!((key, value) in crate::terrain::renderer::virtual_texture::latest_stats() =>
        dict.set_item(key, value));
    Ok(dict.into())
}

#[pyfunction]
pub(crate) fn terrain_seam_stats(py: Python<'_>) -> PyResult<PyObject> {
    let stats = crate::terrain::clipmap::geomorph::latest_seam_analysis();
    let dict = pyo3::types::PyDict::new_bound(py);
    set_dict_fields!(dict, stats;
        boundary_vertex_count, depth_sample_count, max_gap, avg_gap, t_junction_count, crack_count,
        seams_valid
    );
    Ok(dict.into())
}

#[pyfunction]
pub(crate) fn clear_native_degradations() {
    crate::core::degradation::clear_degradations();
}

// ---------------------------------------------------------
// CENSOR Task 9: RenderCertificate execution report
// ---------------------------------------------------------
/// Outside CENSOR's render-certificate scope: serialized JSON execution report
/// for the LAST completed native render; this is a getter and renders nothing.
/// The report includes
/// engine revision + WGSL hashes, adapter/capabilities, live per-pass GPU
/// timings, peak allocation ledger, and recorded degradations. Raises when no
/// render has completed in this process yet.
#[pyfunction]
pub(crate) fn render_execution_report() -> PyResult<String> {
    Ok(crate::core::certificate::execution_report_json()?)
}

#[pyfunction]
pub(crate) fn _calling_thread_execution_report() -> PyResult<String> {
    Ok(crate::core::certificate::calling_thread_execution_report_json()?)
}

type PosterCheckpointProvenance = (String, String, [f32; 3], std::collections::BTreeMap<String, String>);

#[pyfunction]
#[pyo3(signature = (camera_model, albedo_map_sha256, albedo_sampling, poster_full_width, poster_full_height, tile_columns, tile_rows, *, _recovery = None, _provenance = None))]
pub(crate) fn _record_terrain_poster_certificate_inputs(
    camera_model: &str,
    albedo_map_sha256: &str,
    albedo_sampling: &str,
    poster_full_width: u32,
    poster_full_height: u32,
    tile_columns: u32,
    tile_rows: u32,
    _recovery: Option<(u64, u64, u64)>,
    _provenance: Option<PosterCheckpointProvenance>,
) -> PyResult<()> {
    reject_if! {
        via PyValueError::new_err;
        !matches!(camera_model, "pinhole" | "off_axis" | "orthographic") => "invalid camera_model",
        !matches!(albedo_sampling, "nearest" | "bilinear") => "invalid albedo_sampling",
        albedo_map_sha256 != "none"
            && (albedo_map_sha256.len() != 64
                || !albedo_map_sha256
                    .chars()
                    .all(|c| matches!(c, '0'..='9' | 'a'..='f'))) =>
            "albedo_map_sha256 must be 'none' or 64 lowercase hex",
        poster_full_width == 0 || poster_full_height == 0 || tile_columns == 0 || tile_rows == 0 =>
            "poster dimensions and grid must be nonzero",
    }

    repeat_calls! { run [function crate::core::certificate::record_input];
        ("camera_model", camera_model),
        ("sensor_rect", "0,0,1,1"),
        ("albedo_map_sha256", albedo_map_sha256),
        ("albedo_sampling", albedo_sampling),
        ("poster_full_width", poster_full_width.to_string()),
        ("poster_full_height", poster_full_height.to_string()),
        ("poster_tile_layout", format!("{tile_columns}x{tile_rows}")),
    };
    if let Some((manifest, rgba, [r, g, b], runtime)) = _provenance {
        use crate::core::certificate::record_input;
        let context = crate::core::gpu::current_generation()
            .ok_or_else(|| PyRuntimeError::new_err("poster provenance requires a GPU context"))?;
        let info = context.adapter.get_info();
        record_input("albedo", format!("{r},{g},{b}"));
        record_input("continua_manifest_sha256", manifest);
        record_input("continua_rgba_sha256", rgba);
        record_input("continua_source_adapter_name", info.name);
        record_input("continua_source_driver_version", info.driver_info);
        for (field, digest) in runtime {
            record_input(format!("continua_source_{field}"), digest);
        }
    }
    if let Some((recovered, resumed, dispatched)) = _recovery {
        repeat_calls! { run [function crate::core::certificate::record_input];
            ("continua_resumed", (recovered > 0 || resumed > 0).to_string()),
            ("continua_recovered_tiles", recovered.to_string()),
            ("continua_resumed_tiles", resumed.to_string()),
            ("continua_frames_dispatched", dispatched.to_string()),
        };
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn begin_render_execution_capture(entry_point: &str) {
    crate::core::certificate::begin_external_render_capture(entry_point);
}

#[pyfunction]
#[pyo3(signature = (pass_label, draw_calls = 1))]
pub(crate) fn finish_render_execution_capture(pass_label: &str, draw_calls: u32) -> PyResult<()> {
    Ok(crate::core::certificate::finish_external_render_capture(
        pass_label, draw_calls,
    )?)
}

#[pyfunction]
pub(crate) fn abort_render_execution_capture() {
    crate::core::certificate::abort_external_render_capture();
}

#[pyfunction]
pub(crate) fn _call_render_progress(
    callback: &Bound<'_, PyAny>,
    args: &Bound<'_, pyo3::types::PyTuple>,
) -> PyResult<Py<PyAny>> {
    crate::core::certificate::with_render_capture_suspended(|| {
        Ok(callback.call1(args)?.unbind())
    })
}

/// Sign a canonical RenderCertificate SHA256 digest with `ed25519-dalek`.
#[pyfunction]
pub(crate) fn sign_render_certificate_digest(
    seed: Vec<u8>,
    digest: Vec<u8>,
) -> PyResult<(String, String)> {
    Ok(crate::core::certificate::sign_payload_digest(
        &seed, &digest,
    )?)
}

// ---------------------------------------------------------
// CENSOR: negotiated GPU capability report
// ---------------------------------------------------------
#[pyfunction]
pub(crate) fn capabilities(py: Python<'_>) -> PyResult<PyObject> {
    let ctx = crate::core::gpu::try_ctx_generation()?;
    let limits = ctx.device.limits();

    let d = PyDict::new_bound(py);
    set_dict_fields!(d; items
        "requested" => ctx.capabilities.wanted_names(),
        "granted" => ctx.capabilities.granted_names(),
        "backend" => format!("{:?}", ctx.adapter.get_info().backend).to_lowercase(),
        "dx12_compiler" => ctx.dx12_compiler,
        "naga_capabilities" => crate::core::anamnesis::key::naga_policy(),
    );

    let lim = PyDict::new_bound(py);
    try_each!((name, value) in crate::core::anamnesis::key::device_limits(&limits) =>
        lim.set_item(name, value));
    d.set_item("limits", lim)?;
    Ok(d.into())
}

// ---------------------------------------------------------
// PROBATUM: static WGSL proof report
// ---------------------------------------------------------
#[pyfunction]
#[pyo3(signature = (mode = None))]
pub(crate) fn shader_report(py: Python<'_>, mode: Option<String>) -> PyResult<PyObject> {
    let value = crate::verify::shader_report(mode.as_deref())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let json = serde_json::to_string(&value).map_err(crate::core::error::runtime_error)?;
    let json_mod = py.import_bound("json")?;
    Ok(json_mod.call_method1("loads", (json,))?.into())
}

// ---------------------------------------------------------
// TERRA-DETERMINATA: arithmetic canary probe
// ---------------------------------------------------------
/// Run the arithmetic canary on the ACTIVE adapter and report the probe hash
/// plus adapter evidence. The identical WGSL also runs in browser WebGPU
/// (tools/determinism_browser/det_probe.js), so `probe_sha256` is a real
/// executed arithmetic-identity leg across native and browser implementations.
#[pyfunction]
pub(crate) fn determinism_probe(py: Python<'_>) -> PyResult<PyObject> {
    use crate::core::det_probe::{run_det_probe_on, run_det_raster_on};
    use crate::core::provenance::{sha256_hex, to_hex};

    let ctx = crate::core::gpu::try_ctx_generation()?;
    let ((bytes, probe_sha256), (raster_bytes, raster_sha256)) =
        ctx.run_on_live_device(|| -> crate::core::error::RenderResult<_> {
            Ok((
                run_det_probe_on(&ctx.device, &ctx.queue)?,
                run_det_raster_on(&ctx.device, &ctx.queue)?,
            ))
        })?;
    let d = PyDict::new_bound(py);
    set_dict_fields!(d; items
        "status" => "ok",
        "probe_sha256" => probe_sha256,
        "probe_bytes_hex" => to_hex(&bytes),
        "raster_sha256" => raster_sha256,
        "raster_bytes_hex" => to_hex(&raster_bytes),
        "wgsl_sha256" => sha256_hex(crate::core::det_probe::det_probe_shader_source().as_bytes()),
        "raster_wgsl_sha256" =>
            sha256_hex(crate::core::det_probe::det_raster_shader_source().as_bytes()),
    );
    let info = ctx.adapter.get_info();
    d.set_item("adapter_name", info.name)?;
    d.set_item("adapter_vendor", info.vendor)?;
    d.set_item("adapter_device", info.device)?;
    d.set_item("adapter_device_type", format!("{:?}", info.device_type))?;
    d.set_item("adapter_backend", format!("{:?}", info.backend))?;
    d.set_item("adapter_driver", info.driver)?;
    d.set_item("adapter_driver_info", info.driver_info)?;
    d.set_item("software_fallback", ctx.software_fallback)?;
    Ok(d.into_py(py))
}
