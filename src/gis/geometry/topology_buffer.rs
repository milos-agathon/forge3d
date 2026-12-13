//! Optional geo-backed buffer implementation; never used for boolean overlay.

use crate::gis::error::{GisError, GisResult};

use super::model::Geometry;
#[cfg(not(feature = "geos-topology"))]
use super::model::BACKEND_UNAVAILABLE;
#[cfg(feature = "geos-topology")]
use super::model::{empty_geometry_error, Coord, EMPTY_GEOMETRY};

#[cfg(feature = "geos-topology")]
pub(super) fn buffer_topology(
    geometry: &Geometry,
    distance: f64,
    quad_segs: usize,
) -> GisResult<Geometry> {
    use geo::algorithm::buffer::{Buffer, BufferStyle, LineCap, LineJoin};

    let angle = std::f64::consts::FRAC_PI_2 / quad_segs as f64;
    let style = BufferStyle::new(distance)
        .line_cap(LineCap::Round(angle))
        .line_join(LineJoin::Round(angle));
    let output = geometry_to_geo(geometry)?.buffer_with_style(style);
    Ok(multi_polygon_from_geo(output))
}

#[cfg(not(feature = "geos-topology"))]
pub(super) fn buffer_topology(
    _geometry: &Geometry,
    _distance: f64,
    _quad_segs: usize,
) -> GisResult<Geometry> {
    Err(GisError::BackendUnavailable(format!(
        "{BACKEND_UNAVAILABLE}: geos-topology feature required for buffer_geometry"
    )))
}

cfg_items! { feature = "geos-topology";
    fn geometry_to_geo(geometry: &Geometry) -> GisResult<geo::Geometry<f64>> {
        Ok(match geometry {
            Geometry::Empty => return Err(empty_geometry_error()),
            Geometry::Point(p) => geo::Point::new(p.x, p.y).into(),
            Geometry::LineString(line) => line_to_geo(line).into(),
            Geometry::Polygon(rings) => polygon_to_geo(rings)?.into(),
            Geometry::MultiPoint(points) => {
                geo::MultiPoint(points.iter().map(|p| geo::Point::new(p.x, p.y)).collect()).into()
            }
            Geometry::MultiLineString(lines) => {
                geo::MultiLineString(lines.iter().map(|line| line_to_geo(line)).collect()).into()
            }
            Geometry::MultiPolygon(polygons) => geo::MultiPolygon(
                polygons
                    .iter()
                    .map(|rings| polygon_to_geo(rings))
                    .collect::<GisResult<_>>()?,
            )
            .into(),
            Geometry::Collection(items) => {
                geo::Geometry::GeometryCollection(geo::GeometryCollection::new_from(
                    items
                        .iter()
                        .map(geometry_to_geo)
                        .collect::<GisResult<_>>()?,
                ))
            }
        })
    }

    fn line_to_geo(points: &[Coord]) -> geo::LineString<f64> {
        points.iter().map(|p| (p.x, p.y)).collect()
    }

    fn polygon_to_geo(rings: &[Vec<Coord>]) -> GisResult<geo::Polygon<f64>> {
        let exterior = rings
            .first()
            .ok_or_else(|| GisError::InvalidGeometry(format!("{EMPTY_GEOMETRY}: Polygon is empty")))?;
        Ok(geo::Polygon::new(
            line_to_geo(exterior),
            rings[1..].iter().map(|ring| line_to_geo(ring)).collect(),
        ))
    }

    fn multi_polygon_from_geo(value: geo::MultiPolygon<f64>) -> Geometry {
        let polygons = value
            .iter()
            .map(|polygon| {
                std::iter::once(polygon.exterior())
                    .chain(polygon.interiors())
                    .map(|ring| {
                        ring.coords()
                            .map(|coord| Coord {
                                x: coord.x,
                                y: coord.y,
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        Geometry::from_polygons(polygons)
    }
}
