#[cfg(feature = "weighted-oit")]
use crate::core::gpu_types::labeled_encoder;
use super::*;

#[pyfunction]
#[pyo3(signature = (width, height, points_xy=None, point_rgba=None, point_size=None, polylines=None, polyline_rgba=None, stroke_width=None, certificate=None, cache=None, *, linear_light=false))]
pub(crate) fn vector_render_oit_py(
    py: Python<'_>,
    width: u32,
    height: u32,
    points_xy: Option<&Bound<'_, PyAny>>,
    point_rgba: Option<&Bound<'_, PyAny>>,
    point_size: Option<&Bound<'_, PyAny>>,
    polylines: Option<&Bound<'_, PyAny>>,
    polyline_rgba: Option<&Bound<'_, PyAny>>,
    stroke_width: Option<&Bound<'_, PyAny>>,
    certificate: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
    linear_light: bool,
) -> PyResult<Py<PyAny>> {
    let _ = cache;
    let _certificate_capture =
        crate::core::certificate::begin_render_capture("vector_render_oit_py");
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
            certificate,
            linear_light,
        );
        Err(weighted_oit_not_enabled_err())
    }
    #[cfg(feature = "weighted-oit")]
    {
        let scene = upload_oit_scene(
            points_xy,
            point_rgba,
            point_size,
            polylines,
            polyline_rgba,
            stroke_width,
            linear_light,
        )?;

        render_oit_image(
            py,
            _certificate_capture,
            scene,
            [width, height],
            linear_light,
            None,
            certificate.as_ref(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (width, height, points_xy=None, point_rgba=None, point_size=None, polylines=None, polyline_rgba=None, stroke_width=None, edl_strength=1.5, edl_radius_px=1.0, certificate=None, cache=None, *, linear_light=false))]
pub(crate) fn vector_render_oit_edl_py(
    py: Python<'_>,
    width: u32,
    height: u32,
    points_xy: Option<&Bound<'_, PyAny>>,
    point_rgba: Option<&Bound<'_, PyAny>>,
    point_size: Option<&Bound<'_, PyAny>>,
    polylines: Option<&Bound<'_, PyAny>>,
    polyline_rgba: Option<&Bound<'_, PyAny>>,
    stroke_width: Option<&Bound<'_, PyAny>>,
    edl_strength: f32,
    edl_radius_px: f32,
    certificate: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
    linear_light: bool,
) -> PyResult<Py<PyAny>> {
    let _ = cache;
    let _certificate_capture =
        crate::core::certificate::begin_render_capture("vector_render_oit_edl_py");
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
            edl_strength,
            edl_radius_px,
            certificate,
            linear_light,
        );
        Err(weighted_oit_not_enabled_err())
    }
    #[cfg(feature = "weighted-oit")]
    {
        let scene = upload_oit_scene(
            points_xy,
            point_rgba,
            point_size,
            polylines,
            polyline_rgba,
            stroke_width,
            linear_light,
        )?;

        render_oit_image(
            py,
            _certificate_capture,
            scene,
            [width, height],
            linear_light,
            Some((edl_strength, edl_radius_px)),
            certificate.as_ref(),
        )
    }
}

#[cfg(feature = "weighted-oit")]
fn render_oit_image(
    py: Python<'_>,
    certificate_capture: crate::core::certificate::RenderCaptureGuard,
    mut scene: UploadedVectorScene,
    [width, height]: [u32; 2],
    linear_light: bool,
    edl_settings: Option<(f32, f32)>,
    certificate: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (target_label, accumulation_encoder, compose_encoder, compose_pass, copy_label, read_label) =
        if edl_settings.is_some() {
            (
                "vf.Vector.RenderOITEDL.Final",
                "vf.Vector.RenderOITEDL.AccumulationEncoder",
                "vf.Vector.RenderOITEDL.ComposeEncoder",
                "vf.Vector.RenderOITEDL.Compose",
                "vf.Vector.RenderOITEDL.Copy",
                "vf.Vector.RenderOITEDL.Read",
            )
        } else {
            (
                "vf.Vector.RenderOIT.Final",
                "vf.Vector.RenderOIT.AccumulationEncoder",
                "vf.Vector.RenderOIT.ComposeEncoder",
                "vf.Vector.RenderOIT.Compose",
                "vf.Vector.RenderOIT.Copy",
                "vf.Vector.RenderOIT.Read",
            )
        };
    let format = rgba_output_format(linear_light);
    let oit = crate::vector::oit::WeightedOIT::new(&scene.device, width, height, format)
        .map_err(vector_runtime_err)?;
    let (final_tex, final_view) =
        create_rgba_target_with_format(&scene.device, target_label, width, height, format)?;
    let edl = edl_settings
        .map(|settings| {
            create_rgba_target_with_format(
                &scene.device,
                "vf.Vector.RenderOITEDL.Output",
                width,
                height,
                format,
            )
            .map(|target| (settings, target))
        })
        .transpose()?;

    prepare_oit_scene(&mut scene, width, height);
    scene.flush_uploads();
    let pass_count = if edl.is_some() { 3 } else { 2 };
    let passes = [
        ("vector.oit", 1),
        ("vector.oit.compose", 1),
        ("vector.edl", 1),
    ];
    let passes = &passes[..pass_count];
    let mut timing = VectorPassTiming::new(scene.device.clone(), &scene.queue, pass_count as u32)?;
    let accumulation_timing = timing.reserve(passes[0].0, passes[0].1);
    let compose_timing = timing.reserve(passes[1].0, passes[1].1);
    let edl_timing = passes
        .get(2)
        .and_then(|&(label, draws)| timing.reserve(label, draws));
    submit_oit_accumulation(
        &mut scene,
        &oit,
        accumulation_encoder,
        timing.render_pass_writes(accumulation_timing),
    );
    let mut compose_encoder =
        labeled_encoder(&scene.device, compose_encoder);
    encode_oit_composition(
        &oit,
        &mut compose_encoder,
        &final_view,
        compose_pass,
        timing.render_pass_writes(compose_timing),
    );

    let (edl_pipeline, edl_bind_group);
    let output = if let Some(((strength, radius_px), (edl_tex, edl_view))) = &edl {
        let submission = scene.queue.submit(Some(compose_encoder.finish()));
        scene
            .device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        (edl_pipeline, edl_bind_group) = oit
            .create_edl_pipeline(
                &scene.device,
                &final_view,
                strength.max(0.0),
                radius_px.max(1.0),
            )
            .map_err(vector_runtime_err)?;
        let mut edl_encoder =
            labeled_encoder(&scene.device, "vf.Vector.RenderOITEDL.PostEncoder");
        {
            let mut pass = begin_vector_color_pass(
                &mut edl_encoder,
                edl_view,
                None,
                "vf.Vector.RenderOITEDL.Pass",
                timing.render_pass_writes(edl_timing),
            );
            crate::core::shader_registry::record_shader_use("vf.Vector.PointEDL");
            crate::core::gpu_types::draw_fullscreen(&mut pass, &edl_pipeline, &edl_bind_group);
        }
        timing.resolve(&mut edl_encoder);
        scene.queue.submit(Some(edl_encoder.finish()));
        crate::core::gpu::wait_for_device_idle(&scene.device);
        drop(final_tex);
        edl_tex
    } else {
        timing.resolve(&mut compose_encoder);
        scene.queue.submit(Some(compose_encoder.finish()));
        crate::core::gpu::wait_for_device_idle(&scene.device);
        &final_tex
    };
    let result = read_rgba_texture_to_py(
        py,
        &scene.device,
        &scene.queue,
        output,
        width,
        height,
        copy_label,
        read_label,
        "map_async cancelled",
    )?;
    timing.record_or_fallback(passes);
    finish_vector_gpu(&scene.gpu)?;
    certificate_capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate)?;
    Ok(result)
}
