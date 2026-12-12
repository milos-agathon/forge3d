use crate::core::gpu_types::labeled_encoder;
use super::coverage::{decode_coverage_scene, CoveragePolygonInput, CoveragePolylineInput};
use super::*;
use crate::vector::api::{PolygonDef, PolylineDef, VectorStyle};

fn point_to_ndc(point: [f32; 2], width: u32, height: u32) -> glam::Vec2 {
    let [width, height] = viewport_dims(width, height);
    glam::Vec2::new(2.0 * point[0] / width - 1.0, 1.0 - 2.0 * point[1] / height)
}

fn ablation_polygon(input: CoveragePolygonInput, width: u32, height: u32) -> PolygonDef {
    PolygonDef {
        exterior: crate::util::map_collect(
            input.exterior.into_iter(),
            |point| point_to_ndc(point, width, height),
        ),
        holes: crate::util::map_collect(input.holes.into_iter(), |ring| {
            crate::util::map_collect(ring.into_iter(), |point| point_to_ndc(point, width, height))
        }),
        style: VectorStyle {
            fill_color: [1.0; 4],
            ..VectorStyle::default()
        },
    }
}

fn ablation_polyline(input: CoveragePolylineInput, width: u32, height: u32) -> PolylineDef {
    PolylineDef {
        path: crate::util::map_collect(
            input.path.into_iter(),
            |point| point_to_ndc(point, width, height),
        ),
        style: VectorStyle {
            stroke_color: [1.0; 4],
            stroke_width: input.width,
            ..VectorStyle::default()
        },
    }
}

fn create_ablation_multisample_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> Result<crate::core::resource_tracker::TrackedTexture, RenderError> {
    use crate::core::gpu_types::extent_2d;
    crate::core::resource_tracker::tracked_create_texture(
        device,
        &crate::core::gpu_types::descriptor::render_attachment(
            "vf.Vector.LimesAblation.Msaa", extent_2d(width, height),
            sample_count, wgpu::TextureFormat::Rgba8Unorm,
        ),
    )
}

/// Render one torture-sheet layer through the pre-LIMES raster pipelines.
///
/// This deliberately uses the real lyon fill and smoothstep-feathered line
/// renderers. `sample_count=4` changes only raster sample count and resolves
/// into the same single-sample target, which makes the MSAA comparison a true
/// ablation rather than a NumPy simulation.
#[pyfunction(signature = (scene_json, sample_count, certificate=None))]
pub(crate) fn _vector_render_coverage_ablation_py(
    py: Python<'_>,
    scene_json: &str,
    sample_count: u32,
    certificate: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    reject_if!(!matches!(sample_count, 1 | 4) =>
        PyValueError::new_err("sample_count must be 1 (current) or 4 (MSAA ablation)"));
    let mut input = decode_coverage_scene(scene_json)?;
    reject_if!(input.layers.len() != 1 =>
        PyValueError::new_err("LIMES ablation accepts exactly one torture-sheet layer"));
    let layer = input.layers.pop().ok_or_else(|| {
        PyValueError::new_err("LIMES ablation requires one decoded torture-sheet layer")
    })?;
    if layer.polygon_grid.is_some() || (layer.polygons.is_empty() == layer.polylines.is_empty()) {
        return Err(PyValueError::new_err(
            "LIMES ablation layer must contain polygons XOR polylines and no compact grid",
        ));
    }

    let capture =
        crate::core::certificate::begin_render_capture("_vector_render_coverage_ablation_py");
    let gpu = crate::core::gpu::try_ctx_generation()?;
    let (device, queue) = (gpu.device.clone(), gpu.queue.clone());
    let (final_texture, final_view) = create_rgba_target(
        &device,
        "vf.Vector.LimesAblation.Final",
        input.width,
        input.height,
    )?;
    let multisample_texture = option_if!(
        sample_count == 4 => create_ablation_multisample_target(
            &device,
            input.width,
            input.height,
            sample_count,
        )?,
    );
    let multisample_view = multisample_texture
        .as_ref()
        .map(|texture| texture.default_view());
    let render_view = multisample_view.as_ref().unwrap_or(&final_view);
    let resolve_target = (sample_count == 4).then_some(&final_view);

    let mut encoder = labeled_encoder(&device, "vf.Vector.LimesAblation.Encoder");
    let mut timing =
        crate::core::gpu_timing::OneShotTiming::for_device(device.clone(), queue.clone());
    let timing_scope = timing.begin(&mut encoder, "vector.coverage.ablation");
    let draw_count;

    if !layer.polygons.is_empty() {
        let polygons = crate::util::map_vec(
            layer.polygons.into_iter(),
            |polygon| ablation_polygon(polygon, input.width, input.height),
        );
        let mut renderer = crate::vector::PolygonRenderer::new_with_sample_count(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            sample_count,
        )
        .map_err(vector_runtime_err)?;
        let packed =
            crate::util::try_map_vec(polygons.iter(), |polygon| renderer.tessellate_polygon(polygon))
            .map_err(vector_runtime_err)?;
        renderer
            .upload_polygons(&device, &queue, &packed)
            .map_err(vector_runtime_err)?;
        draw_count = packed.len() as u32;
        let total_indices = packed
            .iter()
            .map(|polygon| polygon.indices.len() as u32)
            .sum();
        {
            let mut pass = begin_vector_color_pass(
                &mut encoder,
                render_view,
                resolve_target,
                "vf.Vector.LimesAblation.Polygon",
                None,
            );
            renderer
                .render(
                    &mut pass,
                    &queue,
                    &glam::Mat4::IDENTITY.to_cols_array_2d(),
                    [1.0; 4],
                    [0.0; 4],
                    0.0,
                    total_indices,
                )
                .map_err(vector_runtime_err)?;
        }
    } else {
        let polylines = crate::util::map_vec(
            layer.polylines.into_iter(),
            |polyline| ablation_polyline(polyline, input.width, input.height),
        );
        let mut renderer = crate::vector::LineRenderer::new_with_sample_count(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            sample_count,
        )
        .map_err(vector_runtime_err)?;
        let instances = renderer
            .pack_polylines(&polylines)
            .map_err(vector_runtime_err)?;
        draw_count = instances.len() as u32;
        renderer
            .upload_lines(&device, &queue, &instances)
            .map_err(vector_runtime_err)?;
        {
            let mut pass = begin_vector_color_pass(
                &mut encoder,
                render_view,
                resolve_target,
                "vf.Vector.LimesAblation.Line",
                None,
            );
            renderer
                .render(
                    &mut pass,
                    &queue,
                    &glam::Mat4::IDENTITY.to_cols_array_2d(),
                    viewport_dims(input.width, input.height),
                    draw_count,
                    crate::vector::line::LineCap::Round,
                    crate::vector::line::LineJoin::Round,
                    4.0,
                )
                .map_err(vector_runtime_err)?;
        }
    }
    timing.end(&mut encoder, timing_scope, draw_count);

    timing.submit(&queue, encoder);
    crate::core::gpu::wait_for_device_idle(&device);

    let rgba = read_rgba_texture_to_py(
        py,
        &device,
        &queue,
        &final_texture,
        input.width,
        input.height,
        "vf.Vector.LimesAblation.Copy",
        "vf.Vector.LimesAblation.Read",
        "LIMES ablation readback cancelled",
    )?;
    apply_if!(!timing.record_into_certificate() =>
        crate::core::certificate::record_pass("vector.coverage.ablation", 0.0, draw_count));
    finish_vector_gpu(&gpu)?;
    capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
    Ok(rgba)
}
