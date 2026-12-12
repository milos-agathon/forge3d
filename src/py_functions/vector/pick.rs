use crate::core::gpu_types::labeled_encoder;
use super::*;

#[pyfunction]
#[pyo3(signature = (width, height, points_xy=None, polylines=None, base_pick_id=None, certificate=None, cache=None))]
pub(crate) fn vector_render_pick_map_py(
    py: Python<'_>,
    width: u32,
    height: u32,
    points_xy: Option<&Bound<'_, PyAny>>,
    polylines: Option<&Bound<'_, PyAny>>,
    base_pick_id: Option<u32>,
    certificate: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let _ = cache;
    let _certificate_capture =
        crate::core::certificate::begin_render_capture("vector_render_pick_map_py");
    let points = extract_xy_list(points_xy)?;
    let lines = extract_polylines(polylines)?;
    let point_defs = build_point_defs(&points, &[], &[]);
    let poly_defs = build_poly_defs(&lines, &[], &[]);
    let mut scene = upload_vector_scene(&point_defs, &poly_defs)?;
    let (pick_tex, pick_view) =
        create_pick_target(&scene.device, "vf.Vector.RenderPick.Pick", width, height)?;
    let mut encoder = labeled_encoder(&scene.device, "vf.Vector.RenderPick.Encoder");

    // CENSOR F-04: live per-pass timing for the certificate; falls back to a
    // 0.0 pass record when TIMESTAMP_QUERY is not granted.
    let mut timing = crate::core::gpu_timing::OneShotTiming::for_device(
        scene.device.clone(),
        scene.queue.clone(),
    );
    let pick_scope = timing.begin(&mut encoder, "vector.pick");
    encode_vector_pick(
        &mut scene,
        &mut encoder,
        &pick_view,
        [width, height],
        base_pick_id.unwrap_or(1),
        "vf.Vector.RenderPick.Pass",
        None,
    )?;
    timing.end(&mut encoder, pick_scope, 1);

    scene.flush_uploads();
    timing.submit(&scene.queue, encoder);
    crate::core::gpu::wait_for_device_idle(&scene.device);
    let result = read_u32_texture_to_py(
        py,
        &scene.device,
        &scene.queue,
        &pick_tex,
        width,
        height,
        "vf.Vector.RenderPick.Copy",
        "vf.Vector.RenderPick.Read",
        "map_async cancelled",
    )?;
    apply_if!(!timing.record_into_certificate() =>
        crate::core::certificate::record_pass("vector.pick", 0.0, 1));
    finish_vector_gpu(&scene.gpu)?;
    _certificate_capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (width, height, points_xy=None, point_rgba=None, point_size=None, polylines=None, polyline_rgba=None, stroke_width=None, base_pick_id=None, certificate=None, cache=None))]
pub(crate) fn vector_render_oit_and_pick_py(
    py: Python<'_>,
    width: u32,
    height: u32,
    points_xy: Option<&Bound<'_, PyAny>>,
    point_rgba: Option<&Bound<'_, PyAny>>,
    point_size: Option<&Bound<'_, PyAny>>,
    polylines: Option<&Bound<'_, PyAny>>,
    polyline_rgba: Option<&Bound<'_, PyAny>>,
    stroke_width: Option<&Bound<'_, PyAny>>,
    base_pick_id: Option<u32>,
    certificate: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let _ = cache;
    let _certificate_capture =
        crate::core::certificate::begin_render_capture("vector_render_oit_and_pick_py");
    #[cfg(not(feature = "weighted-oit"))]
    {
        let _ = (
            py,
            width,
            height,
            points_xy,
            point_rgba,
            point_size,
            polylines,
            polyline_rgba,
            stroke_width,
            base_pick_id,
            certificate,
        );
        Err(weighted_oit_not_enabled_err())
    }
    #[cfg(feature = "weighted-oit")]
    {
        let mut scene = upload_oit_scene(
            points_xy,
            point_rgba,
            point_size,
            polylines,
            polyline_rgba,
            stroke_width,
            false,
        )?;

        let labels = OitPickLabels {
            color_target: "vf.Vector.Combine.Final",
            pick_target: "vf.Vector.Combine.Pick",
            accumulation_encoder: "vf.Vector.Combine.AccumulationEncoder",
            post_encoder: "vf.Vector.Combine.PostEncoder",
            compose_pass: "vf.Vector.Combine.Compose",
            pick_pass: "vf.Vector.Combine.PickPass",
            passes: [
                ("vector.oit", 1),
                ("vector.oit.compose", 1),
                ("vector.pick", 1),
            ],
        };
        let frame = OitPickFrame::new(&scene, [width, height], &labels)?;
        let timing = frame.draw(
            &mut scene,
            [width, height],
            base_pick_id.unwrap_or(1),
            &labels,
        )?;

        let rgba = read_rgba_texture_to_py(
            py,
            &scene.device,
            &scene.queue,
            &frame.rgba,
            width,
            height,
            "vf.Vector.Combine.CopyFinal",
            "vf.Vector.Combine.FinalRead",
            "final map cancelled",
        )?;
        let ids = read_u32_texture_to_py(
            py,
            &scene.device,
            &scene.queue,
            &frame.ids,
            width,
            height,
            "vf.Vector.Combine.CopyPick",
            "vf.Vector.Combine.PickRead",
            "pick map cancelled",
        )?;
        timing.record_or_fallback(&labels.passes);
        finish_vector_gpu(&scene.gpu)?;
        _certificate_capture.finish();
        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok((rgba, ids))
    }
}
