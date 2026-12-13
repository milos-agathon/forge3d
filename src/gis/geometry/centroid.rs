use crate::gis::error::{GisError, GisResult};

use super::math::{distance, ring_signed_area_and_centroid, unwrap_dateline, wrap_lon};
use super::model::{
    empty_geometry_error, CentroidStats, Coord, Geometry, GeometryParts, EPSILON, };

pub(super) fn centroid_for_geometries(
    geometries: &[Geometry],
    geographic: bool,
) -> GisResult<Coord> {
    // MENSURA dateline handling: a geographic polygon spanning 179° → -179°
    // must be unwrapped before the shoelace runs, or the centroid lands on
    // the wrong side of the planet. Only applied when the data plausibly is
    // lon/lat degrees AND an antimeridian jump actually exists.
    if geographic {
        let mut unwrapped = geometries.to_vec();
        unwrap_dateline(&mut unwrapped);
        let centroid = centroid_for_unwrapped(&unwrapped)?;
        // Canonical output contract: the longitude is wrapped into
        // (-180, 180] even when no unwrap was needed, so a same-sheet input
        // (e.g. 175..185) still yields a canonical centroid.
        return Ok(Coord {
            x: wrap_lon(centroid.x),
            y: centroid.y,
        });
    }
    centroid_for_unwrapped(geometries)
}

fn centroid_for_unwrapped(geometries: &[Geometry]) -> GisResult<Coord> {
    let mut stats = CentroidStats::default();
    try_each!(geometry in geometries => accumulate_centroid(geometry, &mut stats));
    return_if! {
        stats.polygon_weight > EPSILON => Ok(Coord {
            x: stats.polygon_x / stats.polygon_weight,
            y: stats.polygon_y / stats.polygon_weight,
        }),
        stats.line_weight > EPSILON => Ok(Coord {
            x: stats.line_x / stats.line_weight,
            y: stats.line_y / stats.line_weight,
        }),
    }
    if stats.point_count > 0 {
        let count = stats.point_count as f64;
        return Ok(Coord {
            x: stats.point_x / count,
            y: stats.point_y / count,
        });
    }
    Err(GisError::InvalidGeometry(format!(
        "{}: geometry has no centroid",
        super::model::EMPTY_GEOMETRY
    )))
}

fn accumulate_centroid(geometry: &Geometry, stats: &mut CentroidStats) -> GisResult<()> {
    match geometry.parts() {
        GeometryParts::Empty => return Err(empty_geometry_error()),
        GeometryParts::Points(points) => {
            for point in points {
                stats.point_count += 1;
                stats.point_x += point.x;
                stats.point_y += point.y;
            }
        }
        GeometryParts::Lines(lines) => {
            for line in lines {
                accumulate_line_centroid(line, stats);
            }
        }
        GeometryParts::Polygons(polygons) => {
            try_each!(polygon in polygons => accumulate_polygon_centroid(polygon, stats));
        }
        GeometryParts::Collection(items) => {
            try_each!(item in items => accumulate_centroid(item, stats));
        }
    }
    Ok(())
}

fn accumulate_line_centroid(points: &[Coord], stats: &mut CentroidStats) {
    for segment in points.windows(2) {
        let length = distance(segment[0], segment[1]);
        continue_if!(length <= EPSILON);
        stats.line_weight += length;
        stats.line_x += ((segment[0].x + segment[1].x) * 0.5) * length;
        stats.line_y += ((segment[0].y + segment[1].y) * 0.5) * length;
    }
}

fn accumulate_polygon_centroid(rings: &[Vec<Coord>], stats: &mut CentroidStats) -> GisResult<()> {
    let mut total_area = 0.0;
    let mut total_x = 0.0;
    let mut total_y = 0.0;
    for (index, ring) in rings.iter().enumerate() {
        let (area, centroid) = ring_signed_area_and_centroid(ring)
            .ok_or_else(|| GisError::invalid_geometry("polygon ring has zero area"))?;
        let weight = if index == 0 { area.abs() } else { -area.abs() };
        total_area += weight;
        total_x += centroid.x * weight;
        total_y += centroid.y * weight;
    }
    reject_if!(total_area <= EPSILON => GisError::invalid_geometry("polygon area must be positive"));
    stats.polygon_weight += total_area;
    stats.polygon_x += total_x;
    stats.polygon_y += total_y;
    Ok(())
}
