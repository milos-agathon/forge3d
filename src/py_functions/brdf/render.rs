use super::*;
use crate::offscreen::brdf_tile::{render_tile_request, BrdfTileRenderRequest};

pub(super) fn parse_tile_model(model: &str) -> PyResult<u32> {
    match model.to_lowercase().as_str() {
        "lambert" => Ok(0),
        "phong" => Ok(1),
        "ggx" => Ok(4),
        "disney" => Ok(6),
        _ => Err(PyValueError::new_err(format!(
            "Invalid BRDF model '{model}'. Expected one of: lambert, phong, ggx, disney"
        ))),
    }
}

pub(super) fn render_brdf_tile_impl<'py>(
    py: Python<'py>,
    mut request: BrdfTileRenderRequest,
    mode: Option<&str>,
    certificate: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    request.roughness = request.roughness.clamp(0.0, 1.0);
    request.sphere_sectors = request.sphere_sectors.clamp(8, 1024);
    request.sphere_stacks = request.sphere_stacks.clamp(4, 512);

    if let Some(mode_str) = mode {
        let mapped = mode_str.to_lowercase();
        match mapped.as_str() {
            "full" | "ndf" | "g" | "dfg" | "spec" | "roughness" => {
                request.ndf_only = mapped == "ndf";
                request.g_only = mapped == "g";
                request.dfg_only = mapped == "dfg";
                request.spec_only = mapped == "spec";
                request.roughness_visualize = mapped == "roughness";
            }
            "lambert" | "flatness" => request.debug_lambert_only = true,
            "diffuse" | "diffuse_only" => request.debug_diffuse_only = true,
            "d" | "ndf_only" | "debug_d" => request.debug_d = true,
            "spec_no_nl" => {
                request.spec_only = true;
                request.debug_spec_no_nl = true;
            }
            "energy" | "kskd" => request.debug_energy = true,
            "angle_spec" | "angle_diffuse" | "angle_combined" | "angle" => {
                request.debug_angle_sweep = true;
                request.debug_angle_component = match mapped.as_str() {
                    "angle_spec" => 0,
                    "angle_diffuse" => 1,
                    _ => 2,
                };
            }
            "linear" | "srgb" => {
                request.debug_no_srgb = mapped == "linear";
                request.output_mode = u32::from(!request.debug_no_srgb);
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid mode '{}'. Expected one of: full, ndf, g, dfg, spec, roughness, lambert, d, spec_no_nl, energy, angle_spec, angle_diffuse, angle_combined, linear, srgb",
                    mode_str
                )));
            }
        }
        log::info!(
            "[M4/M2] Mode mapping applied: mode={} -> ndf_only={} g_only={} dfg_only={} spec_only={} roughness_visualize={} lambert_only={} diffuse_only={} debug_d={} spec_no_nl={} energy={} angle_sweep={} angle_comp={} no_srgb={} out_mode={}",
            mapped,
            request.ndf_only,
            request.g_only,
            request.dfg_only,
            request.spec_only,
            request.roughness_visualize,
            request.debug_lambert_only,
            request.debug_diffuse_only,
            request.debug_d,
            request.debug_spec_no_nl,
            request.debug_energy,
            request.debug_angle_sweep,
            request.debug_angle_component,
            request.debug_no_srgb,
            request.output_mode
        );
    }

    apply_if!(request.wi3_debug_mode != 0 && request.wi3_debug_roughness <= 0.0 =>
        request.wi3_debug_roughness = request.roughness);
    request.wi3_debug_roughness = request.wi3_debug_roughness.clamp(0.0, 1.0);

    let certificate_capture = crate::core::certificate::begin_render_capture("render_brdf_tile");
    let ctx = crate::core::gpu::try_ctx_generation()?;
    let buffer = ctx.run_on_live_device(|| {
        render_tile_request(ctx.device.as_ref(), ctx.queue.as_ref(), request)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to render BRDF tile: {}", e)))
    })?;

    let (width, height) = (request.width, request.height);
    let expected_size = (height * width * 4) as usize;
    reject_if!(buffer.len() != expected_size =>
        PyRuntimeError::new_err(format!(
            "Buffer size mismatch: got {} bytes, expected {}",
            buffer.len(),
            expected_size
        )));

    let array = ndarray::Array3::from_shape_vec((height as usize, width as usize, 4), buffer)
        .map_err(crate::core::error::runtime_context("Failed to reshape buffer to array"))?;

    // The `brdf.tile` pass (live gpu_ms) and `brdf_tile.shader` use are
    // recorded inside `offscreen::brdf_tile::render_brdf_tile` at the point
    // where the pipeline actually executes.
    crate::core::certificate::observe_gpu_generation(&ctx, false);
    certificate_capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate)?;

    Ok(array.into_pyarray_bound(py))
}
