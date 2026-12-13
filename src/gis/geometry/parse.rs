use serde_json::{json, Map, Value};

use crate::gis::error::{GisError, GisResult};

use super::model::{Coord, Geometry, NormalizedInput, UNSUPPORTED_GEOMETRY_TYPE};

pub(super) fn normalize_input(
    source: &Value,
    allow_feature_collection: bool,
) -> GisResult<NormalizedInput> {
    let object = source
        .as_object()
        .ok_or_else(|| GisError::invalid_geometry("geometry input must be an object"))?;
    let source_type = object
        .get("type")
        .and_then(Value::as_str)
        .or_else(|| object.get("features").map(|_| "FeatureCollection"));
    match source_type {
        Some("FeatureCollection") => {
            reject_if!(!allow_feature_collection => GisError::InvalidGeometry(format!(
                "{UNSUPPORTED_GEOMETRY_TYPE}: FeatureCollection is not supported for this operation"
            )));
            let features = object
                .get("features")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    GisError::invalid_geometry("FeatureCollection requires a features array")
                })?;
            let mut geometries = Vec::with_capacity(features.len());
            push_each! { geometries, for feature in features => parse_feature_geometry(feature)? }
            // Feature-level CRS metadata participates in resolution: every
            // declared CRS (collection-level and per-feature) must agree, so a
            // mixed-CRS FeatureCollection raises `crs_mismatch` instead of
            // operating under the collection-level declaration alone.
            let crs = super::crs_resolve::merged_feature_collection_crs(
                extract_crs_metadata(source),
                features.iter().filter_map(extract_crs_metadata),
            )?;
            Ok(NormalizedInput {
                geometries,
                input_geometry_type: "FeatureCollection".to_string(),
                input_count: features.len(),
                crs,
            })
        }
        Some("Feature") => {
            let geometry = parse_feature_geometry(source)?;
            let input_count = geometry_member_count(&geometry);
            Ok(NormalizedInput {
                input_geometry_type: geometry.geometry_type().to_string(),
                geometries: vec![geometry],
                input_count,
                crs: extract_crs_metadata(source),
            })
        }
        Some(_) => {
            let geometry = parse_geometry(source)?;
            let input_count = geometry_member_count(&geometry);
            Ok(NormalizedInput {
                input_geometry_type: geometry.geometry_type().to_string(),
                geometries: vec![geometry],
                input_count,
                crs: extract_crs_metadata(source),
            })
        }
        None => Err(GisError::invalid_geometry(
            "GeoJSON object requires a type string",
        )),
    }
}

pub(super) fn raw_geometry_type(source: &Value) -> String {
    if let Some(kind) = source.get("type").and_then(Value::as_str) {
        return_if!(kind == "Feature" =>
            source.get("geometry").map(raw_geometry_type).unwrap_or_else(|| "Unknown".to_string()));
        return kind.to_string();
    }
    return_if!(source.get("features").is_some() => "FeatureCollection".to_string());
    "Unknown".to_string()
}

fn parse_feature_geometry(feature: &Value) -> GisResult<Geometry> {
    let object = feature
        .as_object()
        .ok_or_else(|| GisError::invalid_geometry("feature must be an object"))?;
    reject_if!(object.get("type").and_then(Value::as_str) != Some("Feature") =>
        GisError::invalid_geometry("features array entries must be Feature objects"));
    let geometry = object
        .get("geometry")
        .ok_or_else(|| GisError::invalid_geometry("Feature requires geometry"))?;
    parse_geometry(geometry)
}

fn parse_geometry(value: &Value) -> GisResult<Geometry> {
    return_if!(value.is_null() => Ok(Geometry::Empty));
    let (object, geometry_type) = geometry_object(value)?;
    let parse: fn(&Value) -> GisResult<Geometry> = match geometry_type {
        "Point" => |value| parse_position(value).map(Geometry::Point),
        "LineString" => |value| parse_position_array(value).map(Geometry::LineString),
        "MultiPoint" => |value| parse_position_array(value).map(Geometry::MultiPoint),
        "Polygon" => |value| {
            parse_paths(value, "Polygon coordinates must be an array").map(Geometry::Polygon)
        },
        "MultiLineString" => |value| {
            parse_paths(value, "MultiLineString coordinates must be an array")
                .map(Geometry::MultiLineString)
        },
        "MultiPolygon" => parse_multi_polygon,
        "GeometryCollection" => return parse_geometry_collection(object),
        other => {
            return Err(GisError::InvalidGeometry(format!(
                "{UNSUPPORTED_GEOMETRY_TYPE}: unsupported geometry type {other:?}"
            )))
        }
    };
    let coordinates = object
        .get("coordinates")
        .ok_or_else(|| GisError::invalid_geometry("geometry requires coordinates"))?;
    select_value!(coordinates.as_array().is_some_and(Vec::is_empty) =>
        Ok(Geometry::Empty); otherwise parse(coordinates))
}

pub(in crate::gis) fn geometry_object(value: &Value) -> GisResult<(&Map<String, Value>, &str)> {
    let object = value
        .as_object()
        .ok_or_else(|| GisError::invalid_geometry("geometry must be an object"))?;
    let geometry_type = object
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| GisError::invalid_geometry("geometry requires a type string"))?;
    Ok((object, geometry_type))
}

fn parse_paths(value: &Value, message: &str) -> GisResult<Vec<Vec<Coord>>> {
    parse_array(value, message, parse_position_array)
}

fn parse_multi_polygon(value: &Value) -> GisResult<Geometry> {
    parse_array(
        value,
        "MultiPolygon coordinates must be an array",
        |polygon| parse_paths(polygon, "MultiPolygon polygon coordinates must be arrays"),
    )
    .map(Geometry::MultiPolygon)
}

fn parse_array<T>(
    value: &Value,
    message: &str,
    parse: impl Fn(&Value) -> GisResult<T>,
) -> GisResult<Vec<T>> {
    let items = value
        .as_array()
        .ok_or_else(|| GisError::invalid_geometry(format_args!("{message}")))?;
    items.iter().map(parse).collect()
}

fn parse_geometry_collection(object: &Map<String, Value>) -> GisResult<Geometry> {
    let geometries = object
        .get("geometries")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            GisError::invalid_geometry("GeometryCollection requires a geometries array")
        })?;
    crate::util::map_collect::<_, _, GisResult<Vec<_>>>(geometries.iter(), parse_geometry)
        .map(Geometry::Collection)
}

fn parse_position_array(value: &Value) -> GisResult<Vec<Coord>> {
    parse_array(
        value,
        "coordinate sequence must be an array",
        parse_position,
    )
}

fn parse_position(value: &Value) -> GisResult<Coord> {
    let ([x, y], _) = read_position(value)?;
    Ok(Coord { x, y })
}

pub(in crate::gis) fn read_position(value: &Value) -> GisResult<([f64; 2], &[Value])> {
    let items = position_items(value, "position requires at least x and y")?;
    let x = finite_coordinate(&items[0], "x")?;
    let y = finite_coordinate(&items[1], "y")?;
    Ok(([x, y], items))
}

pub(in crate::gis) fn position_items<'a>(
    value: &'a Value,
    short_position: &str,
) -> GisResult<&'a [Value]> {
    let items = value
        .as_array()
        .ok_or_else(|| GisError::invalid_geometry("position must be an array"))?;
    reject_if!(items.len() < 2 => GisError::invalid_geometry(format_args!("{short_position}")));
    Ok(items)
}

fn finite_coordinate(value: &Value, axis: &str) -> GisResult<f64> {
    let number = value.as_f64().ok_or_else(|| {
        GisError::invalid_geometry(format_args!("coordinate {axis} must be numeric"))
    })?;
    reject_if!(!number.is_finite() =>
        GisError::invalid_geometry(format_args!("coordinate {axis} must be finite")));
    Ok(number)
}

fn extract_crs_metadata(source: &Value) -> Option<Value> {
    let info = source.get("info")?.as_object()?;
    let wkt = info.get("crs_wkt").cloned().unwrap_or(Value::Null);
    let authority = info.get("crs_authority").cloned().unwrap_or(Value::Null);
    return_if!(wkt.is_null() && authority.is_null() => None);
    Some(json!({
        "source_kind": "vector",
        "wkt": wkt,
        "authority": authority,
    }))
}

fn geometry_member_count(geometry: &Geometry) -> usize {
    match geometry {
        Geometry::Collection(geometries) => geometries.len(),
        _ => 1,
    }
}
