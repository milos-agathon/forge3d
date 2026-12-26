use serde_json::Value as JsonValue;
use std::collections::HashMap;

use super::geometry::{compute_normals, parse_geometry};
use super::{BuildingGeom, CityJsonError, CityJsonMeta, CityJsonResult};
use crate::import::building_materials::material_from_tags;
use crate::import::osm_buildings::{building_tags, infer_roof_type};

/// Parse a CityJSON file and extract building geometries.
pub fn parse_cityjson(data: &[u8]) -> CityJsonResult<(Vec<BuildingGeom>, CityJsonMeta)> {
    let root: JsonValue = serde_json::from_slice(data)
        .map_err(|e| CityJsonError::new(format!("JSON parse error: {e}")))?;

    let doc_type = root.get("type").and_then(|v| v.as_str()).unwrap_or("");
    reject_if!(
        doc_type != "CityJSON" => CityJsonError::new("Not a CityJSON file (missing type: CityJSON)")
    );

    let (scale, translate) = parse_transform(&root);
    let mut meta = CityJsonMeta {
        version: root
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("1.0")
            .to_string(),
        crs_epsg: parse_crs(&root),
        scale,
        translate,
        extent: parse_extent(&root),
        skipped_buildings: Vec::new(),
    };
    let vertices = parse_vertices(&root, &meta)?;
    let buildings = parse_city_objects(&root, &vertices, &mut meta)?;

    Ok((buildings, meta))
}

pub(crate) fn parse_transform(root: &JsonValue) -> ([f64; 3], [f64; 3]) {
    let components = |name: &str, fallback| {
        let values = root
            .get("transform")
            .and_then(|t| t.get(name))
            .and_then(JsonValue::as_array);
        std::array::from_fn(|i| {
            values
                .and_then(|v| v.get(i))
                .and_then(JsonValue::as_f64)
                .unwrap_or(fallback)
        })
    };
    (components("scale", 1.0), components("translate", 0.0))
}

/// The EPSG code of `urn:ogc:def:crs:EPSG::28992`, or of the URL form that
/// CityJSON 1.1 requires, `https://www.opengis.net/def/crs/EPSG/0/7415`.
pub(crate) fn parse_crs(root: &JsonValue) -> Option<u32> {
    let name = root.pointer("/metadata/referenceSystem")?.as_str()?;
    // A `crs-compound?1=…&2=…` URL ends in the code of the height system.
    if name.contains('?') {
        return None;
    }
    let mut parts = name.rsplit([':', '/']);
    let code = parts.next()?.parse().ok()?;
    parts
        .take(2)
        .any(|part| part.eq_ignore_ascii_case("EPSG"))
        .then_some(code)
}

fn parse_extent(root: &JsonValue) -> Option<[f64; 6]> {
    root.get("metadata")
        .and_then(|m| m.get("geographicalExtent"))
        .and_then(|e| e.as_array())
        .and_then(|arr| {
            return_if!(arr.len() < 6 => None);
            Some([
                arr[0].as_f64()?,
                arr[1].as_f64()?,
                arr[2].as_f64()?,
                arr[3].as_f64()?,
                arr[4].as_f64()?,
                arr[5].as_f64()?,
            ])
        })
}

fn parse_vertices(root: &JsonValue, meta: &CityJsonMeta) -> CityJsonResult<Vec<[f64; 3]>> {
    let verts_json = root
        .get("vertices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| CityJsonError::new("Missing 'vertices' array"))?;

    let mut vertices = Vec::with_capacity(verts_json.len());
    for (i, vertex) in verts_json.iter().enumerate() {
        let arr = vertex
            .as_array()
            .ok_or_else(|| CityJsonError::new(format!("Vertex {i} is not an array")))?;
        reject_if!(
            arr.len() < 3 => CityJsonError::new(format!("Vertex {i} has fewer than 3 components"))
        );

        let x = parse_number(&arr[0], format!("Vertex {i} X is not a number"))?;
        let y = parse_number(&arr[1], format!("Vertex {i} Y is not a number"))?;
        let z = parse_number(&arr[2], format!("Vertex {i} Z is not a number"))?;

        vertices.push([
            x * meta.scale[0] + meta.translate[0],
            y * meta.scale[1] + meta.translate[1],
            z * meta.scale[2] + meta.translate[2],
        ]);
    }

    Ok(vertices)
}

fn parse_city_objects(
    root: &JsonValue,
    vertices: &[[f64; 3]],
    meta: &mut CityJsonMeta,
) -> CityJsonResult<Vec<BuildingGeom>> {
    let objects = root
        .get("CityObjects")
        .and_then(|o| o.as_object())
        .ok_or_else(|| CityJsonError::new("Missing 'CityObjects' object"))?;

    let mut buildings = Vec::new();
    for (id, obj) in objects.iter() {
        let obj_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
        continue_if!(!obj_type.starts_with("Building"));

        let_or!(Some(geometries) = obj.get("geometry").and_then(JsonValue::as_array) => continue);
        let Some((lod, geometry)) = select_best_geometry(geometries) else {
            apply_if!(!geometries.is_empty() =>
                meta.skipped_buildings.push(HashMap::from([
                    ("id".to_string(), id.clone()),
                    ("reason".to_string(), "no supported geometry".to_string()),
                ])));
            continue;
        };
        apply_if!(let Some(building) = parse_building(id, obj, lod, geometry, vertices)? =>
            buildings.push(building));
    }

    Ok(buildings)
}

fn parse_building(
    id: &str,
    obj: &JsonValue,
    lod: u8,
    geometry: &JsonValue,
    vertices: &[[f64; 3]],
) -> CityJsonResult<Option<BuildingGeom>> {
    let mut building = BuildingGeom::new(id);

    if let Some(attrs) = obj.get("attributes").and_then(|a| a.as_object()) {
        for (key, value) in attrs.iter() {
            building.attributes.insert(key.clone(), value.clone());
            update_height_fields(&mut building, key, value);
        }
    }

    let tags = building_tags(obj.get("attributes"));
    building.roof_type = infer_roof_type(&tags);
    building.material = material_from_tags(&tags);
    building.lod = lod;
    parse_geometry(&mut building, geometry, vertices)?;

    return_if!(building.is_empty() => Ok(None));
    apply_if!(building.normals.is_none() =>
        building.normals = Some(compute_normals(&building.positions, &building.indices)));

    Ok(Some(building))
}

fn parse_number(value: &JsonValue, message: String) -> CityJsonResult<f64> {
    value
        .as_f64()
        .or_else(|| value.as_i64().map(|i| i as f64))
        .ok_or_else(|| CityJsonError::new(message))
}

fn update_height_fields(building: &mut BuildingGeom, key: &str, value: &JsonValue) {
    if (key == "measuredHeight" || key == "height" || key == "h_dak" || key == "h_max")
        && value.as_f64().is_some()
    {
        building.height = value.as_f64().map(|h| h as f32);
    }
    if (key == "groundHeight" || key == "h_maaiveld" || key == "h_min") && value.as_f64().is_some()
    {
        building.ground_height = value.as_f64().map(|h| h as f32);
    }
}

fn select_best_geometry(geometries: &[JsonValue]) -> Option<(u8, &JsonValue)> {
    geometries
        .iter()
        .filter(|geometry| {
            matches!(
                geometry.get("type").and_then(JsonValue::as_str),
                Some(
                    "Solid" | "MultiSolid" | "CompositeSolid" | "MultiSurface" | "CompositeSurface"
                )
            )
        })
        .map(|geometry| {
            let lod = geometry
                .get("lod")
                .and_then(JsonValue::as_str)
                .and_then(|s| s.chars().next())
                .and_then(|c| c.to_digit(10))
                .unwrap_or(1) as u8;
            (lod, geometry)
        })
        .max_by_key(|(lod, _)| *lod)
}
