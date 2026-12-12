use super::*;
use crate::vector::api::{PointDef, PolylineDef, VectorStyle};

pub(super) fn extract_xy_list(list: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<glam::Vec2>> {
    if let Some(obj) = list {
        Ok(crate::util::map_collect(
            obj.extract::<Vec<(f32, f32)>>()?.into_iter(),
            |(x, y)| glam::Vec2::new(x, y),
        ))
    } else {
        Ok(Vec::new())
    }
}

#[cfg(feature = "weighted-oit")]
pub(super) fn extract_rgba_list(list: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<[f32; 4]>> {
    if let Some(obj) = list {
        Ok(crate::util::map_collect(
            obj.extract::<Vec<(f32, f32, f32, f32)>>()?.into_iter(),
            |(r, g, b, a)| [r, g, b, a],
        ))
    } else {
        Ok(Vec::new())
    }
}

#[cfg(feature = "weighted-oit")]
pub(super) fn extract_f32_list(list: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<f32>> {
    select_value!(let Some(obj) = list => Ok(obj.extract()?); otherwise Ok(Vec::new()))
}

pub(super) fn extract_polylines(list: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<glam::Vec2>>> {
    if let Some(obj) = list {
        Ok(crate::util::map_collect(obj.extract::<Vec<Vec<(f32, f32)>>>()?.into_iter(), |path| {
            crate::util::map_collect(path.into_iter(), |(x, y)| glam::Vec2::new(x, y))
        }))
    } else {
        Ok(Vec::new())
    }
}

pub(super) fn build_point_defs(
    points: &[glam::Vec2],
    colors: &[[f32; 4]],
    sizes: &[f32],
) -> Vec<PointDef> {
    crate::util::map_collect(points.iter().enumerate(), |(index, position)| PointDef {
        position: *position,
        style: VectorStyle {
            fill_color: *colors.get(index).unwrap_or(&[1.0, 1.0, 1.0, 1.0]),
            stroke_color: [0.0, 0.0, 0.0, 1.0],
            stroke_width: 1.0,
            point_size: *sizes.get(index).unwrap_or(&8.0),
        },
    })
}

pub(super) fn build_poly_defs(
    lines: &[Vec<glam::Vec2>],
    colors: &[[f32; 4]],
    widths: &[f32],
) -> Vec<PolylineDef> {
    crate::util::map_collect(lines.iter().enumerate(), |(index, path)| PolylineDef {
        path: path.clone(),
        style: VectorStyle {
            fill_color: [0.0, 0.0, 0.0, 0.0],
            stroke_color: *colors.get(index).unwrap_or(&[0.2, 0.8, 0.2, 0.6]),
            stroke_width: *widths.get(index).unwrap_or(&2.0),
            point_size: 4.0,
        },
    })
}

#[cfg(feature = "weighted-oit")]
pub(super) fn upload_oit_scene(
    points_xy: Option<&Bound<'_, PyAny>>,
    point_rgba: Option<&Bound<'_, PyAny>>,
    point_size: Option<&Bound<'_, PyAny>>,
    polylines: Option<&Bound<'_, PyAny>>,
    polyline_rgba: Option<&Bound<'_, PyAny>>,
    stroke_width: Option<&Bound<'_, PyAny>>,
    linear_light: bool,
) -> PyResult<UploadedVectorScene> {
    let points = extract_xy_list(points_xy)?;
    let point_colors = extract_rgba_list(point_rgba)?;
    let point_sizes = extract_f32_list(point_size)?;
    let lines = extract_polylines(polylines)?;
    let line_colors = extract_rgba_list(polyline_rgba)?;
    let line_widths = extract_f32_list(stroke_width)?;
    let mut point_defs = build_point_defs(&points, &point_colors, &point_sizes);
    let mut poly_defs = build_poly_defs(&lines, &line_colors, &line_widths);
    decode_oit_styles(&mut point_defs, &mut poly_defs, linear_light);
    upload_vector_scene(&point_defs, &poly_defs)
}

#[cfg(feature = "weighted-oit")]
fn decode_oit_styles(points: &mut [PointDef], lines: &mut [PolylineDef], linear_light: bool) {
    use crate::core::color_composite::decode_straight_srgb;

    if linear_light {
        for point in points {
            point.style.fill_color = decode_straight_srgb(point.style.fill_color);
        }
        for line in lines {
            line.style.stroke_color = decode_straight_srgb(line.style.stroke_color);
        }
    }
}
