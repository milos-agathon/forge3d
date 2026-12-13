use crate::gis::error::{GisError, GisResult};

use super::math::{
    distance, geodesic_distance, geodesic_line_length, geodesic_point_along, line_length,
};
use super::model::{
    empty_geometry_error, polygon_topology_error, Coord, Geometry, GeometryParts, EPSILON,
    UNSUPPORTED_GEOMETRY_TYPE,
};
use super::validate::validate_geometry_or_error;

pub(super) fn validate_distance(distance: f64) -> GisResult<()> {
    reject_if! {
        !distance.is_finite() => GisError::invalid_argument("distance must be finite"),
        distance < 0.0 => GisError::invalid_argument("distance must be non-negative"),
    }
    Ok(())
}

pub(super) fn representative_for_geometry(
    geometry: &Geometry,
    geographic: bool,
) -> GisResult<Coord> {
    match geometry.parts() {
        GeometryParts::Empty => Err(empty_geometry_error()),
        GeometryParts::Points(points) => points.first().copied().ok_or_else(empty_geometry_error),
        GeometryParts::Lines(lines) => {
            validate_geometry_or_error(geometry)?;
            representative_for_lines(lines, geographic)
        }
        GeometryParts::Polygons(_) => Err(polygon_topology_error("polygon representative_point")),
        GeometryParts::Collection(items) => representative_for_collection(items, geographic),
    }
}

fn representative_for_collection(geometries: &[Geometry], geographic: bool) -> GisResult<Coord> {
    reject_if!(geometries.iter().any(|geometry| !geometry.is_empty() && geometry.is_polygonal()) =>
        polygon_topology_error("polygon representative_point"));
    let first = geometries
        .iter()
        .find(|geom| !geom.is_empty())
        .ok_or_else(empty_geometry_error)?;
    representative_for_geometry(first, geographic)
}

fn representative_for_lines(lines: &[Vec<Coord>], geographic: bool) -> GisResult<Coord> {
    let total = total_line_length(lines, geographic);
    reject_if!(total <= EPSILON => GisError::invalid_geometry("line length must be positive"));
    interpolate_lines(lines, total * 0.5, geographic)
}

pub(super) fn lines_for_interpolation(geometry: &Geometry) -> GisResult<&[Vec<Coord>]> {
    match geometry.parts() {
        GeometryParts::Lines(lines) => Ok(lines),
        GeometryParts::Empty => Err(empty_geometry_error()),
        _ => Err(GisError::InvalidGeometry(format!(
            "{UNSUPPORTED_GEOMETRY_TYPE}: interpolate_line requires LineString or MultiLineString, got {}",
            geometry.geometry_type()
        ))),
    }
}

pub(super) fn normalized_target_distance(
    distance: f64,
    normalized: bool,
    total: f64,
) -> GisResult<f64> {
    if normalized {
        reject_if!(
            distance > 1.0 => GisError::invalid_argument("normalized distance must be in [0.0, 1.0]")
        );
        Ok(distance * total)
    } else {
        reject_if!(distance > total + EPSILON =>
            GisError::invalid_argument("distance exceeds line length"));
        Ok(distance.min(total))
    }
}

/// Total length of the line set. MENSURA M-04: geographic (EPSG:4326) lines
/// measure in Karney geodesic metres, never Euclidean degrees; planar lines
/// measure in CRS units.
pub(super) fn total_line_length(lines: &[Vec<Coord>], geographic: bool) -> f64 {
    if geographic {
        lines.iter().map(|line| geodesic_line_length(line)).sum()
    } else {
        lines.iter().map(|line| line_length(line)).sum()
    }
}

pub(super) fn interpolate_lines(
    lines: &[Vec<Coord>],
    distance_along: f64,
    geographic: bool,
) -> GisResult<Coord> {
    let mut first = None;
    let mut last = None;
    for line in lines {
        apply_if!(let Some(point) = line.first().copied() => first.get_or_insert(point));
        apply_if!(let Some(point) = line.last().copied() => last = Some(point))
    }
    return_if!(distance_along <= EPSILON => first.ok_or_else(empty_geometry_error));
    let total = total_line_length(lines, geographic);
    return_if!(distance_along >= total - EPSILON => last.ok_or_else(empty_geometry_error));
    let mut traversed = 0.0;
    for line in lines {
        for segment in line.windows(2) {
            let segment_length = select_value! {
                geographic => geodesic_distance(segment[0], segment[1]);
                otherwise distance(segment[0], segment[1]),
            };
            continue_if!(segment_length <= EPSILON);
            if traversed + segment_length >= distance_along {
                if geographic {
                    // Solve the direct geodesic problem for the point the
                    // remaining metres along this segment's departure azimuth.
                    return Ok(geodesic_point_along(
                        segment[0],
                        segment[1],
                        distance_along - traversed,
                    ));
                }
                let t = (distance_along - traversed) / segment_length;
                return Ok(Coord {
                    x: segment[0].x + (segment[1].x - segment[0].x) * t,
                    y: segment[0].y + (segment[1].y - segment[0].y) * t,
                });
            }
            traversed += segment_length;
        }
    }
    last.ok_or_else(empty_geometry_error)
}
