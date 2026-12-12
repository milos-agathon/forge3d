use super::*;
#[cfg(feature = "weighted-oit")]
use crate::vector::api::{PointDef, PolylineDef, VectorStyle};

#[pyfunction]
#[pyo3(signature = (width, height, certificate=None, cache=None))]
pub(crate) fn vector_oit_and_pick_demo(
    py: Python<'_>,
    width: u32,
    height: u32,
    certificate: Option<Bound<'_, PyAny>>,
    cache: Option<Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, u32)> {
    let _ = cache;
    let _certificate_capture =
        crate::core::certificate::begin_render_capture("vector_oit_and_pick_demo");
    #[cfg(not(feature = "weighted-oit"))]
    {
        let _ = (py, width, height, certificate);
        Err(weighted_oit_not_enabled_err())
    }
    #[cfg(feature = "weighted-oit")]
    {
        let point_defs = vec![
            PointDef {
                position: glam::Vec2::new(-0.5, -0.5),
                style: VectorStyle {
                    fill_color: [1.0, 0.2, 0.2, 0.9],
                    stroke_color: [0.0, 0.0, 0.0, 1.0],
                    stroke_width: 1.0,
                    point_size: 24.0,
                },
            },
            PointDef {
                position: glam::Vec2::new(0.4, 0.2),
                style: VectorStyle {
                    fill_color: [0.2, 0.8, 1.0, 0.7],
                    stroke_color: [0.0, 0.0, 0.0, 1.0],
                    stroke_width: 1.0,
                    point_size: 32.0,
                },
            },
        ];
        let poly_defs = vec![PolylineDef {
            path: vec![
                glam::Vec2::new(-0.8, -0.8),
                glam::Vec2::new(0.8, 0.5),
                glam::Vec2::new(0.4, 0.8),
            ],
            style: VectorStyle {
                fill_color: [0.0, 0.0, 0.0, 0.0],
                stroke_color: [0.1, 0.9, 0.3, 0.6],
                stroke_width: 8.0,
                point_size: 4.0,
            },
        }];
        let mut scene = upload_vector_scene(&point_defs, &poly_defs)?;

        let labels = OitPickLabels {
            color_target: "vf.Vector.Demo.Final",
            pick_target: "vf.Vector.Demo.Pick",
            accumulation_encoder: "vf.Vector.Demo.AccumulationEncoder",
            post_encoder: "vf.Vector.Demo.PostEncoder",
            compose_pass: "vf.Vector.Demo.Compose",
            pick_pass: "vf.Vector.Demo.PickPass",
            passes: [
                ("vector.demo.oit", 2),
                ("vector.demo.compose", 1),
                ("vector.demo.pick", 2),
            ],
        };
        let frame = OitPickFrame::new(&scene, [width, height], &labels)?;
        let timing = frame.draw(&mut scene, [width, height], 1, &labels)?;

        let rgba = read_rgba_texture_to_py(
            py,
            &scene.device,
            &scene.queue,
            &frame.rgba,
            width,
            height,
            "vf.Vector.Demo.CopyFinal",
            "vf.Vector.Demo.FinalRead",
            "map_async cancelled",
        )?;
        let pick_id = read_single_u32_pixel(
            &scene.device,
            &scene.queue,
            &frame.ids,
            width / 2,
            height / 2,
            "vf.Vector.Demo.CopyPick",
            "vf.Vector.Demo.PickRead",
            "pick map cancelled",
        )?;
        timing.record_or_fallback(&labels.passes);
        finish_vector_gpu(&scene.gpu)?;
        _certificate_capture.finish();
        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok((rgba, pick_id))
    }
}
