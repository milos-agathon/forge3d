use crate::core::error::OrError as _;
use std::{collections::{BTreeMap, BTreeSet, HashMap}, fs, path::{Path, PathBuf}};

use serde_json::{json, Map, Number, Value};

use crate::gis::{affine::validate_bounds_tuple, crs, error::{GisError, GisResult}};
use crate::gis::geometry::{
    clip_polygonal_geometry_value, intersect_polygonal_geometry_values,
    prepare_polygonal_clip_mask, read_position, union_polygonal_geometry_values,
    validate_polygonal_geometry_value,
};
use crate::gis::raster_write::CrsSpec;
use crate::gis::types::{warnings_json, RasterBounds, RasterWarning, WARNING_MISSING_CRS};

pub const WARNING_EMPTY_FEATURE_SET: &str = "empty_feature_set";
pub const WARNING_EMPTY_GEOMETRY: &str = "empty_geometry";
pub const WARNING_EMPTY_OUTPUT: &str = "empty_output";
pub const WARNING_GEOMETRY_TYPE_CHANGED: &str = "geometry_type_changed";
pub const WARNING_INVALID_GEOMETRY: &str = "invalid_geometry";

#[derive(Debug, Clone, PartialEq)]
pub struct SchemaField {
    pub name: String,
    pub field_type: String,
    pub nullable: Option<bool>,
    pub width: Option<u32>,
    pub precision: Option<u32>,
}

#[cfg_attr(
    feature = "extension-module",
    pyo3::pyclass(module = "forge3d._forge3d", name = "VectorInfo")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct VectorInfo {
    pub path: String,
    pub driver: String,
    pub layer_name: Option<String>,
    pub layer_count: u32,
    pub geometry_type: String,
    pub feature_count: u64,
    pub schema: Vec<SchemaField>,
    pub crs_wkt: Option<String>,
    pub crs_authority: Option<HashMap<String, String>>,
    pub bounds: Option<(f64, f64, f64, f64)>,
    pub is_georeferenced: bool,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorReadOptions {
    pub layer: Option<String>,
    pub columns: Option<Vec<String>>,
    pub bbox: Option<(f64, f64, f64, f64)>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorReadResult {
    pub features: Vec<Value>,
    pub info: VectorInfo,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum VectorReprojectInput {
    Path(PathBuf),
    Features {
        features: Vec<Value>,
        info: Option<VectorInfo>,
        geojson_crs: Option<CrsSpec>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorReprojectResult {
    pub features: Vec<Value>,
    pub info: VectorInfo,
    pub src_crs: CrsSpec,
    pub dst_crs: CrsSpec,
    pub bounds: Option<(f64, f64, f64, f64)>,
    pub feature_count: u64,
    pub warnings: Vec<RasterWarning>,
}

pub fn read_vector(
    path: impl AsRef<Path>,
    options: VectorReadOptions,
) -> GisResult<VectorReadResult> {
    let path = path.as_ref();
    reject_if!(!path.exists() => GisError::NotFound(path.to_path_buf()));
    validate_vector_path(path)?;

    parse_geojson(path, &fs::read_to_string(path)?, options)
}

#[cfg(feature = "extension-module")]
pub(super) fn read_vector_bytes(
    path: &Path,
    bytes: Vec<u8>,
    options: VectorReadOptions,
) -> GisResult<VectorReadResult> {
    validate_vector_path(path)?;
    let text = String::from_utf8(bytes).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "stream did not contain valid UTF-8")
    })?;
    parse_geojson(path, &text, options)
}

fn parse_geojson(
    path: &Path,
    text: &str,
    options: VectorReadOptions,
) -> GisResult<VectorReadResult> {
    let root: Value = serde_json::from_str(text).map_err(|err| {
        GisError::InvalidArgument(format!("invalid_geometry: invalid GeoJSON document: {err}"))
    })?;
    let layer_name = geojson_layer_name(path, &root);
    if let Some(layer) = options.layer.as_deref() {
        reject_if!(Some(layer) != layer_name.as_deref() =>
            GisError::InvalidArgument(format!(
                "missing_layer: GeoJSON source has layer {layer_name:?}, not {layer:?}"
            )));
    }

    let mut warnings = Vec::new();
    let mut features = normalize_features(&root)?;
    let crs = geojson_crs(&root)?;

    if let Some(bbox) = options.bbox {
        let bbox = validate_bounds_tuple(bbox, false)?;
        features.retain(|feature| {
            feature_bounds(feature).is_some_and(|bounds| bounds_intersects(bounds, bbox))
        });
    }
    apply_if! {
        let Some(limit) = options.limit => features.truncate(limit),
        let Some(columns) = options.columns.as_ref() => features = filter_columns(features, columns),
    }

    let geometry_type = geometry_type_for_features(&features);
    let bounds = bounds_for_features(&features).map(RasterBounds::tuple);
    apply_if!(features.is_empty() =>
        warnings.push(RasterWarning::new(
            WARNING_EMPTY_FEATURE_SET,
            "vector source or filtered result has zero features",
            Some("features"),
        )));
    let (crs_wkt, crs_authority) = match crs {
        Some(spec) => (spec.wkt.clone(), crs::authority_map(&spec)),
        None => {
            warnings.push(RasterWarning::new(
                WARNING_MISSING_CRS,
                "vector source has no CRS metadata",
                Some("crs_wkt"),
            ));
            (None, None)
        }
    };

    let is_georeferenced = bounds.is_some() && (crs_wkt.is_some() || crs_authority.is_some());
    let info = VectorInfo {
        path: path.to_string_lossy().to_string(),
        driver: "GeoJSON".to_string(),
        layer_name,
        layer_count: 1,
        geometry_type,
        feature_count: features.len() as u64,
        schema: infer_schema(&features),
        crs_wkt,
        crs_authority,
        bounds,
        is_georeferenced,
        warnings: warnings.clone(),
    };
    Ok(VectorReadResult {
        features,
        info,
        warnings,
    })
}

pub(super) fn read_vector_layer(
    path: impl AsRef<Path>,
    layer: Option<String>,
) -> GisResult<VectorReadResult> {
    read_vector(
        path,
        VectorReadOptions {
            layer,
            columns: None,
            bbox: None,
            limit: None,
        },
    )
}

pub fn read_vector_info(path: impl AsRef<Path>, layer: Option<String>) -> GisResult<VectorInfo> {
    Ok(read_vector_layer(path, layer)?.info)
}

pub fn reproject_vector(
    input: VectorReprojectInput,
    dst_crs: CrsSpec,
    src_crs: Option<CrsSpec>,
) -> GisResult<VectorReprojectResult> {
    let (mut features, info, geojson_crs) = match input {
        VectorReprojectInput::Path(path) => {
            let result = read_vector_layer(&path, None)?;
            let geojson_crs = crs_spec_from_vector_info(&result.info)?;
            (result.features, Some(result.info), geojson_crs)
        }
        VectorReprojectInput::Features {
            features,
            info,
            geojson_crs,
        } => {
            let features = features
                .iter()
                .map(normalize_reproject_feature)
                .collect::<GisResult<Vec<_>>>()?;
            (features, info, geojson_crs)
        }
    };
    let metadata_crs = vector_metadata_crs(info.as_ref(), geojson_crs)?;
    let src_crs = resolve_vector_source_crs(src_crs, metadata_crs)?;

    let mut warnings = Vec::new();
    apply_if!(features.is_empty() =>
        warnings.push(RasterWarning::new(
            WARNING_EMPTY_FEATURE_SET,
            "vector source has zero features",
            Some("features"),
        )));

    try_each!(feature in &mut features =>
        reproject_feature(feature, &src_crs, &dst_crs, &mut warnings));
    // Reported after the transforms so an unsupported pair keeps raising its
    // transform error; an empty feature set transformed no position, so it
    // applied no datum operation.
    if !features.is_empty() {
        match crs::datum_step_warnings(&src_crs, &dst_crs) {
            Err(GisError::BackendUnavailable(_)) => {}
            other => warnings.extend(other?),
        }
    }

    let info = build_reprojected_vector_info(info.as_ref(), &features, &dst_crs, warnings.clone());
    Ok(VectorReprojectResult {
        bounds: info.bounds,
        feature_count: info.feature_count,
        features,
        info,
        src_crs,
        dst_crs,
        warnings,
    })
}

pub fn dissolve_vector(source: &Value, by: Option<Vec<String>>) -> GisResult<Value> {
    reject_if!(by.as_ref().is_some_and(Vec::is_empty) =>
        GisError::invalid_argument("dissolve_vector by sequence must not be empty"));
    let (source, source_crs) = resolve_dissolve_source(source)?;
    let by = by.unwrap_or_default();

    if source.features.is_empty() {
        let mut warnings = source.warnings.clone();
        warning_once(
            &mut warnings,
            WARNING_EMPTY_FEATURE_SET,
            "dissolve_vector source has zero features",
            Some("features"),
        );
        return Ok(source.result(
            Overlay::Dissolve,
            source_crs.as_ref(),
            Vec::new(),
            warnings,
            false,
        ));
    }

    try_each!(feature in &source.features =>
        validate_polygonal_geometry_value(feature_geometry(feature)?, "dissolve_vector"));

    let mut groups = BTreeMap::<String, DissolveGroup>::new();
    for feature in &source.features {
        let (key, properties) = dissolve_group_key(feature, &by)?;
        let feature_type = feature_geometry_type(feature);
        let group = groups.entry(key).or_insert_with(|| DissolveGroup {
            properties,
            geometries: Vec::new(),
            input_geometry_type: feature_type.clone(),
        });
        apply_if!(group.input_geometry_type != feature_type =>
            group.input_geometry_type = "Mixed".to_string());
        group.geometries.push(feature_geometry(feature)?.clone());
    }
    crate::gis::geometry::topology::require_topology_backend("dissolve_vector")?;

    // MENSURA M-04: geographic-vs-planar comes from the source CRS metadata, never
    // from coordinate ranges. A missing CRS (already surfaced as a `missing_crs`
    // warning above) defaults to planar rather than guessing geographic.
    let geographic = match &source_crs {
        Some(spec) => crate::gis::geometry::geographic_from_spec(spec)?,
        None => false,
    };
    let mut warnings = source.warnings.clone();
    let mut features = Vec::with_capacity(groups.len());
    for group in groups.into_values() {
        let_or! {
            Some(geometry) = union_polygonal_geometry_values(&group.geometries, "dissolve_vector", geographic)? =>
                continue,
        }
        let output_type = geometry_type_from_value(&geometry);
        apply_if!(output_type != group.input_geometry_type =>
            warning_once(
                &mut warnings,
                WARNING_GEOMETRY_TYPE_CHANGED,
                &format!(
                    "dissolve_vector output type changed from {} to {output_type}",
                    group.input_geometry_type
                ),
                Some("geometry"),
            ));
        features.push(dissolved_feature(geometry, group.properties)?);
    }

    apply_if!(features.is_empty() =>
        warning_once(
            &mut warnings,
            WARNING_EMPTY_OUTPUT,
            "dissolve_vector produced no output features",
            Some("features"),
        ));
    Ok(source.result(
        Overlay::Dissolve,
        source_crs.as_ref(),
        features,
        warnings,
        true,
    ))
}

pub fn clip_vector(
    source: &Value,
    clip_geometry: &Value,
    clip_crs: Option<Value>,
) -> GisResult<Value> {
    let (source, source_crs) = resolve_clip_source(source)?;
    let clip_crs = resolve_clip_crs(clip_geometry, clip_crs)?;
    require_overlay_crs_match(&source_crs, "source", &clip_crs, "clip")?;

    if source.features.is_empty() {
        let warnings = vec![RasterWarning::new(
            WARNING_EMPTY_FEATURE_SET,
            "clip_vector source has zero features",
            Some("features"),
        )];
        return Ok(source.result(
            Overlay::Clip,
            Some(&source_crs),
            Vec::new(),
            warnings,
            false,
        ));
    }

    // MENSURA M-04: geographic-vs-planar comes from the (validated, equal) source
    // and clip CRS — never from coordinate ranges. EPSG:4326 enables antimeridian
    // handling; a projected CRS forces planar clipping.
    let geographic = crate::gis::geometry::geographic_from_spec(&source_crs)?;
    let mask = prepare_polygonal_clip_mask(clip_geometry, geographic)?;
    let mut out_features = Vec::new();
    for feature in &source.features {
        let geometry = feature_geometry(feature)?;
        if let Some(clipped_geometry) = clip_polygonal_geometry_value(geometry, &mask, geographic)?
        {
            out_features.push(clipped_feature(feature, clipped_geometry)?);
        }
    }

    let warnings = if out_features.is_empty() {
        vec![RasterWarning::new(
            WARNING_EMPTY_OUTPUT,
            "clip_vector produced no output features",
            Some("features"),
        )]
    } else {
        Vec::new()
    };
    Ok(source.result(
        Overlay::Clip,
        Some(&source_crs),
        out_features,
        warnings,
        true,
    ))
}

pub fn intersect_vectors(left: &Value, right: &Value, suffixes: (&str, &str)) -> GisResult<Value> {
    let (left, left_crs) = resolve_clip_source(left)?;
    let (right, right_crs) = resolve_clip_source(right)?;
    require_overlay_crs_match(&left_crs, "left", &right_crs, "right")?;

    if left.features.is_empty() || right.features.is_empty() {
        let warnings = vec![RasterWarning::new(
            WARNING_EMPTY_FEATURE_SET,
            "intersect_vectors input has zero features",
            Some("features"),
        )];
        return Ok(left.result(
            Overlay::Intersect(&right),
            Some(&left_crs),
            Vec::new(),
            warnings,
            false,
        ));
    }

    try_each!(feature in left.features.iter().chain(right.features.iter()) =>
        validate_polygonal_geometry_value(feature_geometry(feature)?, "intersect_vectors"));
    crate::gis::geometry::topology::require_topology_backend("intersect_vectors")?;

    // MENSURA M-04: the (validated, equal) left/right CRS decides geographic vs
    // planar; coordinate ranges are never consulted.
    let geographic = crate::gis::geometry::geographic_from_spec(&left_crs)?;
    let mut out_features = Vec::new();
    for left_feature in &left.features {
        let left_geometry = feature_geometry(left_feature)?;
        for right_feature in &right.features {
            let right_geometry = feature_geometry(right_feature)?;
            apply_if! {
                let Some(geometry) = intersect_polygonal_geometry_values(left_geometry, right_geometry, geographic)? =>
                    out_features.push(intersection_feature(
                        left_feature,
                        right_feature,
                        geometry,
                        suffixes,
                    )?),
            }
        }
    }

    let warnings = if out_features.is_empty() {
        vec![RasterWarning::new(
            WARNING_EMPTY_OUTPUT,
            "intersect_vectors produced no output features",
            Some("features"),
        )]
    } else {
        Vec::new()
    };
    Ok(left.result(
        Overlay::Intersect(&right),
        Some(&left_crs),
        out_features,
        warnings,
        true,
    ))
}

pub fn load_boundary(
    path: impl AsRef<Path>,
    layer: Option<String>,
    where_clause: Option<String>,
    union: bool,
    dst_crs: Option<CrsSpec>,
) -> GisResult<Value> {
    let mut source = read_vector_layer(path, layer)?;
    let source_count = source.features.len();
    if let Some(predicate) = where_clause.as_deref() {
        let mut filtered = Vec::with_capacity(source.features.len());
        for feature in source.features.drain(..) {
            apply_if!(feature_matches_where(&feature, predicate)? => filtered.push(feature))
        }
        source.features = filtered;
        source.info.feature_count = source.features.len() as u64;
        source.info.geometry_type = geometry_type_for_features(&source.features);
        source.info.schema = infer_schema(&source.features);
        source.info.bounds = bounds_for_features(&source.features).map(RasterBounds::tuple);
        source.info.is_georeferenced = source.info.bounds.is_some()
            && (source.info.crs_wkt.is_some() || source.info.crs_authority.is_some());
    }
    if let Some(dst_crs) = dst_crs {
        let result = reproject_vector(
            VectorReprojectInput::Features {
                features: source.features,
                info: Some(source.info),
                geojson_crs: None,
            },
            dst_crs,
            None,
        )?;
        source = record_fields!(VectorReadResult; (from result; features, info, warnings));
    }
    let mut warnings = source.warnings.clone();

    if source.features.is_empty() {
        warning_once(
            &mut warnings,
            WARNING_EMPTY_FEATURE_SET,
            "load_boundary source has zero features",
            Some("features"),
        );
        return load_boundary_result_value(
            &source,
            None,
            warnings,
            source_count != 0,
            source_count,
            where_clause.as_deref(),
            union,
        );
    }

    try_each!(feature in &source.features =>
        validate_polygonal_geometry_value(feature_geometry(feature)?, "load_boundary"));

    let changed = source_count != source.features.len() || (union && source.features.len() > 1);
    let geometry = if source.features.len() == 1 {
        Some(feature_geometry(&source.features[0])?.clone())
    } else if union {
        crate::gis::geometry::topology::require_topology_backend("load_boundary")?;
        let geometries = crate::util::map_collect::<_, _, GisResult<Vec<_>>>(
            source.features.iter(),
            |feature| feature_geometry(feature).cloned(),
        )?;
        // MENSURA M-04: geographic-vs-planar from the loaded CRS metadata (planar
        // when the source declares none), never from coordinate ranges.
        let geographic = match crs_spec_from_vector_info(&source.info)? {
            Some(spec) => crate::gis::geometry::geographic_from_spec(&spec)?,
            None => false,
        };
        union_polygonal_geometry_values(&geometries, "load_boundary", geographic)?
    } else {
        Some(json!({
            "type": "GeometryCollection",
            "geometries": source
                .features
                .iter()
                .map(feature_geometry)
                .collect::<GisResult<Vec<_>>>()?,
        }))
    };

    if let Some(geometry) = geometry.as_ref() {
        let output_type = geometry_type_from_value(geometry);
        apply_if!(output_type != source.info.geometry_type =>
            warning_once(
                &mut warnings,
                WARNING_GEOMETRY_TYPE_CHANGED,
                &format!(
                    "load_boundary output type changed from {} to {output_type}",
                    source.info.geometry_type
                ),
                Some("geometry"),
            ));
    }

    load_boundary_result_value(
        &source,
        geometry,
        warnings,
        changed,
        source_count,
        where_clause.as_deref(),
        union,
    )
}

fn feature_matches_where(feature: &Value, expression: &str) -> GisResult<bool> {
    const OPERATORS: [&str; 7] = [">=", "<=", "!=", "==", "=", ">", "<"];
    let expression = expression.trim();
    let (operator, offset) = OPERATORS
        .iter()
        .find_map(|operator| expression.find(operator).map(|offset| (*operator, offset)))
        .or_message(
            GisError::InvalidArgument,
            "unsupported_option: load_boundary where must be a single comparison",
        )?;
    let field = expression[..offset].trim();
    let raw_expected = expression[offset + operator.len()..].trim();
    reject_if!(field.is_empty() || raw_expected.is_empty() => GisError::argument_message(
        "unsupported_option: load_boundary where comparison is incomplete",
    ));
    let expected = parse_where_literal(raw_expected)?;
    let actual = feature
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|properties| properties.get(field));
    Ok(match (actual, operator) {
        (Some(actual), "=" | "==") => json_values_equal(actual, &expected),
        (Some(actual), "!=") => !json_values_equal(actual, &expected),
        (Some(actual), ">" | ">=" | "<" | "<=") => {
            let_or! {
                Some(left) = actual.as_f64() => return Ok(false),
                Some(right) = expected.as_f64() => return Ok(false),
            }
            match operator {
                ">" => left > right,
                ">=" => left >= right,
                "<" => left < right,
                "<=" => left <= right,
                _ => unreachable!(),
            }
        }
        (None, "!=") => true,
        _ => false,
    })
}

fn parse_where_literal(value: &str) -> GisResult<Value> {
    return_if!((value.starts_with('\'') && value.ends_with('\''))
        || (value.starts_with('"') && value.ends_with('"')) =>
        Ok(Value::String(value[1..value.len() - 1].to_string())));
    match value.to_ascii_lowercase().as_str() {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        "null" | "none" => return Ok(Value::Null),
        _ => {}
    }
    let numeric = value.parse::<f64>().map_err(|_| {
        GisError::InvalidArgument(format!(
            "unsupported_option: invalid load_boundary where literal {value:?}"
        ))
    })?;
    Number::from_f64(numeric).map(Value::Number).or_message(
        GisError::InvalidArgument,
        "unsupported_option: load_boundary where literal must be finite",
    )
}

fn json_values_equal(left: &Value, right: &Value) -> bool {
    match (left.as_f64(), right.as_f64()) {
        (Some(left), Some(right)) => left == right,
        _ => left == right,
    }
}

struct OverlaySource {
    features: Vec<Value>,
    path: String,
    driver: String,
    layer_name: Option<String>,
    layer_count: u32,
    warnings: Vec<RasterWarning>,
}

enum Overlay<'a> {
    Dissolve,
    Clip,
    Intersect(&'a OverlaySource),
}

struct DissolveGroup {
    properties: Map<String, Value>,
    geometries: Vec<Value>,
    input_geometry_type: String,
}

/// Fold each feature's embedded `info` CRS metadata into `seed`. Every
/// declared CRS must agree with the collection-level metadata and with each
/// other, so a mixed-CRS FeatureCollection raises `crs_mismatch` instead of
/// reaching the topology backend under the collection-level declaration.
fn merge_feature_level_crs(
    features: &[Value],
    seed: Option<CrsSpec>,
    label: &str,
) -> GisResult<Option<CrsSpec>> {
    let mut crs = seed;
    for feature in features {
        apply_if!(let Some(info) = feature.get("info") =>
            crs = compatible_metadata_crs(crs, crs_spec_from_info_json(info)?, label)?);
    }
    Ok(crs)
}

fn resolve_clip_source(source: &Value) -> GisResult<(OverlaySource, CrsSpec)> {
    read_overlay_source(source, "clip_vector", |crs| {
        crs.ok_or_else(|| GisError::missing_crs("vector source has no CRS metadata"))
    })
}

fn resolve_dissolve_source(input: &Value) -> GisResult<(OverlaySource, Option<CrsSpec>)> {
    let (mut source, crs) = read_overlay_source(input, "dissolve_vector", Ok)?;
    let metadata_warnings = input
        .get("warnings")
        .or_else(|| input.get("info")?.get("warnings"));
    apply_if!(crs.is_none()
        || metadata_warnings.is_some_and(|v| json_warnings_contain(v, WARNING_MISSING_CRS)) =>
        warning_once(
            &mut source.warnings,
            WARNING_MISSING_CRS,
            "vector source has no CRS metadata",
            Some("crs_wkt"),
        ));
    Ok((source, crs))
}

fn read_overlay_source<C>(
    source: &Value,
    operation: &str,
    check_crs: impl FnOnce(Option<CrsSpec>) -> GisResult<C>,
) -> GisResult<(OverlaySource, C)> {
    if let Some(path) = source.as_str() {
        let result = read_vector_layer(path, None)?;
        let crs = check_crs(crs_spec_from_vector_info(&result.info)?)?;
        let source = OverlaySource {
            features: result.features,
            path: result.info.path,
            driver: result.info.driver,
            layer_name: result.info.layer_name,
            layer_count: result.info.layer_count,
            warnings: result.warnings,
        };
        return Ok((source, crs));
    }

    let object = source.as_object().ok_or_else(|| {
        GisError::invalid_geometry(format_args!(
            "{operation} source must be a path or FeatureCollection"
        ))
    })?;
    reject_if! {
        object.get("type").and_then(Value::as_str) != Some("FeatureCollection")
            && !object.contains_key("features") => GisError::invalid_geometry(format_args!(
            "{operation} source must be a FeatureCollection"
        )),
    }
    let features = normalize_features(source).map_err(invalid_argument_to_invalid_geometry)?;
    let info = object.get("info");
    let crs = geojson_metadata_crs(source, "source")?;
    let crs = check_crs(merge_feature_level_crs(&features, crs, "source")?)?;
    let source = OverlaySource {
        features,
        path: info
            .and_then(|v| json_string(v, "path"))
            .unwrap_or_default(),
        driver: info
            .and_then(|v| json_string(v, "driver"))
            .unwrap_or_else(|| "GeoJSON".to_string()),
        layer_name: info.and_then(|v| json_string(v, "layer_name")),
        layer_count: info.and_then(|v| json_u32(v, "layer_count")).unwrap_or(1),
        warnings: Vec::new(),
    };
    Ok((source, crs))
}

fn resolve_clip_crs(clip_geometry: &Value, explicit: Option<Value>) -> GisResult<CrsSpec> {
    let metadata_crs = geojson_metadata_crs(clip_geometry, "clip")?;
    let explicit_crs = explicit
        .as_ref()
        .map(crs_spec_from_json_value)
        .transpose()?
        .flatten();
    compatible_metadata_crs(explicit_crs, metadata_crs, "clip")?
        .ok_or_else(|| GisError::missing_crs("clip geometry has no CRS metadata; provide clip_crs"))
}

pub(super) fn geojson_metadata_crs(source: &Value, label: &str) -> GisResult<Option<CrsSpec>> {
    let info_crs = source.get("info").map(crs_spec_from_info_json).transpose()?.flatten();
    compatible_metadata_crs(info_crs, geojson_crs(source)?, label)
}

pub(super) fn require_overlay_crs_match(
    left: &CrsSpec,
    left_label: &str,
    right: &CrsSpec,
    right_label: &str,
) -> GisResult<()> {
    result_if!(
        crs::crs_equal(left, right) => (),
        GisError::crs_mismatch(format_args!(
            "{left_label} CRS {} does not match {right_label} CRS {}",
            crs::canonical_label(left)?,
            crs::canonical_label(right)?,
        )),
    )
}

pub(crate) fn compatible_metadata_crs(
    left: Option<CrsSpec>,
    right: Option<CrsSpec>,
    label: &str,
) -> GisResult<Option<CrsSpec>> {
    match (left, right) {
        (Some(left), Some(right)) => {
            result_if!(
                crs::crs_equal(&left, &right) => Some(left),
                GisError::crs_mismatch(format_args!(
                    "{label} CRS {} conflicts with {}",
                    crs::canonical_label(&left)?,
                    crs::canonical_label(&right)?
                )),
            )
        }
        (Some(crs), None) | (None, Some(crs)) => Ok(Some(crs)),
        (None, None) => Ok(None),
    }
}

fn crs_spec_from_json_value(value: &Value) -> GisResult<Option<CrsSpec>> {
    return_if!(value.is_null() => Ok(None));
    apply_if!(let Some(code) = value.as_u64() =>
        return crs::parse_crs_string(format!("EPSG:{code}")).map(Some));
    if let Some(code) = value.as_i64() {
        reject_if!(code < 0 => GisError::invalid_crs("EPSG code must be non-negative"));
        return crs::parse_crs_string(format!("EPSG:{code}")).map(Some);
    }
    apply_if!(let Some(text) = value.as_str() =>
        return crs::parse_crs_string(text.to_string()).map(Some));
    let object = value
        .as_object()
        .ok_or_else(|| GisError::invalid_crs("CRS must be a string, integer, dict, or None"))?;
    let name = object
        .get("name")
        .and_then(json_value_string)
        .ok_or_else(|| GisError::invalid_crs("CRS dict requires name"))?;
    let code = object
        .get("code")
        .and_then(json_value_string)
        .ok_or_else(|| GisError::invalid_crs("CRS dict requires code"))?;
    CrsSpec::from_parts(Some(name), Some(code), None).map(Some)
}

pub(crate) fn crs_spec_from_info_json(info: &Value) -> GisResult<Option<CrsSpec>> {
    crs_spec_from_authority_wkt(info.get("crs_authority"), info.get("crs_wkt"))
}

/// Parse `{name, code}` authority and/or WKT metadata values into a `CrsSpec`,
/// regardless of which JSON layout carried them (`VectorInfo`'s
/// `crs_authority`/`crs_wkt` or a geometry operation's `authority`/`wkt`).
pub(crate) fn crs_spec_from_authority_wkt(
    authority: Option<&Value>,
    wkt: Option<&Value>,
) -> GisResult<Option<CrsSpec>> {
    if let Some(authority) = authority.and_then(Value::as_object) {
        apply_if!(let (Some(name), Some(code)) = (
            authority.get("name").and_then(json_value_string),
            authority.get("code").and_then(json_value_string),
        ) => return CrsSpec::from_parts(Some(name), Some(code), None).map(Some));
    }
    if let Some(wkt) = wkt.and_then(Value::as_str) {
        return_if!(!wkt.trim().is_empty() =>
            CrsSpec::from_parts(None, None, Some(wkt.to_string())).map(Some));
    }
    Ok(None)
}

pub(crate) fn feature_geometry(feature: &Value) -> GisResult<&Value> {
    feature
        .get("geometry")
        .ok_or_else(|| GisError::invalid_geometry("Feature requires geometry"))
}

fn json_warnings_contain(value: &Value, code: &str) -> bool {
    value.as_array().is_some_and(|items| {
        items
            .iter()
            .any(|item| item.get("code").and_then(Value::as_str) == Some(code))
    })
}

fn dissolve_group_key(
    feature: &Value,
    fields: &[String],
) -> GisResult<(String, Map<String, Value>)> {
    return_if!(fields.is_empty() => Ok(("[]".to_string(), Map::new())));

    let properties = feature_properties(feature)?;
    let mut key_parts = Vec::with_capacity(fields.len());
    let mut out = Map::new();
    for field in fields {
        let value = properties.get(field).ok_or_else(|| {
            GisError::InvalidArgument(format!(
                "missing_field: dissolve field {field:?} is missing"
            ))
        })?;
        key_parts.push(json!([field, value.clone()]));
        out.insert(field.clone(), value.clone());
    }
    Ok((Value::Array(key_parts).to_string(), out))
}

fn dissolved_feature(geometry: Value, properties: Map<String, Value>) -> GisResult<Value> {
    Ok(json!({
        "type": "Feature",
        "properties": properties,
        "geometry": geometry,
    }))
}

fn clipped_feature(feature: &Value, geometry: Value) -> GisResult<Value> {
    let mut object = feature
        .as_object()
        .ok_or_else(|| GisError::invalid_geometry("feature must be an object"))?
        .clone();
    set_feature_geometry(&mut object, geometry)?;
    Ok(Value::Object(object))
}

fn set_feature_geometry(object: &mut Map<String, Value>, geometry: Value) -> GisResult<()> {
    let bounds = geometry_bounds(&geometry);
    object.insert("geometry".to_string(), geometry);
    update_bbox_member(object, bounds)
}

fn intersection_feature(
    left: &Value,
    right: &Value,
    geometry: Value,
    suffixes: (&str, &str),
) -> GisResult<Value> {
    let mut object = Map::new();
    repeat_calls! { run [method object => insert];
        ("type".to_string(), Value::String("Feature".to_string())),
        ("geometry".to_string(), geometry),
        ("properties".to_string(), Value::Object(merged_properties(left, right, suffixes)?)),
    };
    Ok(Value::Object(object))
}

fn merged_properties(
    left: &Value,
    right: &Value,
    suffixes: (&str, &str),
) -> GisResult<Map<String, Value>> {
    let left_props = feature_properties(left)?;
    let right_props = feature_properties(right)?;
    let left_keys = left_props.keys().cloned().collect::<BTreeSet<_>>();
    let right_keys = right_props.keys().cloned().collect::<BTreeSet<_>>();
    let mut out = Map::new();

    try_each!(key in left_keys.difference(&right_keys) =>
        insert_property(&mut out, key.clone(), left_props[key].clone()));
    try_each!(key in right_keys.difference(&left_keys) =>
        insert_property(&mut out, key.clone(), right_props[key].clone()));
    for key in left_keys.intersection(&right_keys) {
        repeat_calls! { run [function insert_property; before (&mut out) then (?)];
            (format!("{key}{}", suffixes.0), left_props[key].clone()),
            (format!("{key}{}", suffixes.1), right_props[key].clone()),
        };
    }
    Ok(out)
}

fn feature_properties(feature: &Value) -> GisResult<&Map<String, Value>> {
    feature
        .get("properties")
        .and_then(Value::as_object)
        .ok_or_else(|| GisError::invalid_geometry("Feature properties must be an object"))
}

fn insert_property(out: &mut Map<String, Value>, key: String, value: Value) -> GisResult<()> {
    reject_if!(out.contains_key(&key) =>
        GisError::InvalidArgument(format!(
            "property_collision: generated property key {key:?} already exists"
        )));
    out.insert(key, value);
    Ok(())
}

fn load_boundary_result_value(
    source: &VectorReadResult,
    geometry: Option<Value>,
    warnings: Vec<RasterWarning>,
    changed: bool,
    source_count: usize,
    where_clause: Option<&str>,
    union: bool,
) -> GisResult<Value> {
    Ok(json!({
        "geometry": geometry.clone().unwrap_or(Value::Null),
        "features": {
            "type": "FeatureCollection",
            "features": source.features.clone(),
        },
        "info": vector_info_json(&source.info),
        "operation": load_boundary_operation_json(
            &source.info,
            geometry.as_ref(),
            &warnings,
            changed,
            source_count,
            where_clause,
            union,
        ),
        "warnings": warnings_json(&warnings),
    }))
}

impl OverlaySource {
    fn result(
        &self,
        overlay: Overlay<'_>,
        crs: Option<&CrsSpec>,
        features: Vec<Value>,
        warnings: Vec<RasterWarning>,
        changed: bool,
    ) -> Value {
        let bounds = bounds_for_features(&features).map(RasterBounds::tuple);
        let info = VectorInfo {
            path: self.path.clone(),
            driver: self.driver.clone(),
            layer_name: self.layer_name.clone(),
            layer_count: self.layer_count,
            geometry_type: geometry_type_for_features(&features),
            feature_count: features.len() as u64,
            schema: infer_schema(&features),
            crs_wkt: crs.and_then(|spec| spec.wkt.clone()),
            crs_authority: crs.and_then(crs::authority_map),
            bounds,
            is_georeferenced: bounds.is_some() && crs.is_some(),
            warnings,
        };
        let left_type = geometry_type_for_features(&self.features);
        let left_count = self.features.len();
        let (name, input_type, input_count) = match overlay {
            Overlay::Dissolve => ("dissolve_vector", left_type, left_count),
            Overlay::Clip => ("clip_vector", left_type, left_count),
            Overlay::Intersect(right) => (
                "intersect_vectors",
                format!(
                    "{left_type}+{}",
                    geometry_type_for_features(&right.features)
                ),
                left_count + right.features.len(),
            ),
        };
        let warnings = warnings_json(&info.warnings);
        json!({
            "type": "FeatureCollection",
            "features": features,
            "info": vector_info_json(&info),
            "operation": {
                "name": name,
                "input_geometry_type": input_type,
                "output_geometry_type": info.geometry_type,
                "input_count": input_count,
                "output_count": info.feature_count,
                "changed": changed,
                "crs": crs.map(crs_json).unwrap_or(Value::Null),
                "warnings": warnings,
            },
            "warnings": warnings,
        })
    }
}

fn load_boundary_operation_json(
    info: &VectorInfo,
    geometry: Option<&Value>,
    warnings: &[RasterWarning],
    changed: bool,
    source_count: usize,
    where_clause: Option<&str>,
    union: bool,
) -> Value {
    let output_geometry_type = geometry
        .map(geometry_type_from_value)
        .unwrap_or_else(|| "Empty".to_string());
    json!({
        "name": "load_boundary",
        "input_geometry_type": info.geometry_type,
        "output_geometry_type": output_geometry_type,
        "input_count": source_count,
        "filtered_count": info.feature_count,
        "output_count": usize::from(geometry.is_some()),
        "changed": changed,
        "where": where_clause,
        "union": union,
        "crs": crs_json_from_info(info),
        "warnings": warnings_json(warnings),
    })
}

fn crs_json_from_info(info: &VectorInfo) -> Value {
    if info.crs_wkt.is_none() && info.crs_authority.is_none() {
        Value::Null
    } else {
        json!({
            "source_kind": "vector",
            "wkt": info.crs_wkt.clone(),
            "authority": info.crs_authority.clone(),
        })
    }
}

fn vector_info_json(info: &VectorInfo) -> Value {
    json!({
        "path": info.path.clone(),
        "driver": info.driver.clone(),
        "layer_name": info.layer_name.clone(),
        "layer_count": info.layer_count,
        "geometry_type": info.geometry_type.clone(),
        "feature_count": info.feature_count,
        "schema": info.schema.iter().map(schema_field_json).collect::<Vec<_>>(),
        "crs_wkt": info.crs_wkt.clone(),
        "crs_authority": info.crs_authority.clone(),
        "bounds": info.bounds,
        "is_georeferenced": info.is_georeferenced,
        "warnings": warnings_json(&info.warnings),
    })
}

fn schema_field_json(field: &SchemaField) -> Value {
    json!({
        "name": field.name.clone(),
        "type": field.field_type.clone(),
        "nullable": field.nullable,
        "width": field.width,
        "precision": field.precision,
    })
}

fn crs_json(crs: &CrsSpec) -> Value {
    json!({
        "source_kind": "vector",
        "wkt": crs.wkt.clone(),
        "authority": crs::authority_map(crs),
    })
}

fn json_string(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(json_value_string)
}

fn json_u32(value: &Value, key: &str) -> Option<u32> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn json_value_string(value: &Value) -> Option<String> {
    if value.is_null() {
        None
    } else if let Some(text) = value.as_str() {
        Some(text.to_string())
    } else {
        Some(value.to_string())
    }
}

#[cfg(feature = "extension-module")]
fn normalize_reproject_features(root: &Value) -> GisResult<Vec<Value>> {
    let kind = root.get("type").and_then(Value::as_str);
    if kind == Some("FeatureCollection") || (kind.is_none() && root.get("features").is_some()) {
        normalize_feature_array(root).map_err(invalid_argument_to_invalid_geometry)
    } else {
        normalize_features(root)
    }
}

fn normalize_reproject_feature(value: &Value) -> GisResult<Value> {
    normalize_feature(value).map_err(invalid_argument_to_invalid_geometry)
}

fn invalid_argument_to_invalid_geometry(err: GisError) -> GisError {
    match err {
        GisError::InvalidArgument(message) if message.contains(WARNING_INVALID_GEOMETRY) => {
            GisError::InvalidGeometry(message)
        }
        other => other,
    }
}

fn vector_metadata_crs(
    info: Option<&VectorInfo>,
    geojson_crs: Option<CrsSpec>,
) -> GisResult<Option<CrsSpec>> {
    let info_crs = info.map(crs_spec_from_vector_info).transpose()?.flatten();
    match (info_crs, geojson_crs) {
        (Some(info_crs), Some(geojson_crs)) => {
            result_if!(
                crs::crs_equal(&info_crs, &geojson_crs) => Some(info_crs),
                GisError::CrsMismatch(format!(
                    "CrsMismatch: input info CRS {} conflicts with GeoJSON CRS {}",
                    crs::canonical_label(&info_crs)?,
                    crs::canonical_label(&geojson_crs)?
                )),
            )
        }
        (Some(info_crs), None) => Ok(Some(info_crs)),
        (None, Some(geojson_crs)) => Ok(Some(geojson_crs)),
        (None, None) => Ok(None),
    }
}

fn resolve_vector_source_crs(
    explicit: Option<CrsSpec>,
    metadata: Option<CrsSpec>,
) -> GisResult<CrsSpec> {
    match (explicit, metadata) {
        (Some(explicit), Some(metadata)) => {
            result_if!(
                crs::crs_equal(&explicit, &metadata) => explicit,
                GisError::CrsMismatch(format!(
                    "CrsMismatch: explicit src_crs {} conflicts with input CRS metadata {}",
                    crs::canonical_label(&explicit)?,
                    crs::canonical_label(&metadata)?
                )),
            )
        }
        (Some(explicit), None) => Ok(explicit),
        (None, Some(metadata)) => Ok(metadata),
        (None, None) => Err(GisError::missing_crs(
            "vector source has no CRS metadata; provide src_crs",
        )),
    }
}

pub(crate) fn crs_spec_from_vector_info(info: &VectorInfo) -> GisResult<Option<CrsSpec>> {
    if let Some(authority) = info.crs_authority.as_ref() {
        let name = authority
            .get("name")
            .cloned()
            .ok_or_else(|| GisError::invalid_crs("vector CRS authority is missing name"))?;
        let code = authority
            .get("code")
            .cloned()
            .ok_or_else(|| GisError::invalid_crs("vector CRS authority is missing code"))?;
        return CrsSpec::from_parts(Some(name), Some(code), None).map(Some);
    }
    info.crs_wkt
        .clone()
        .map(|wkt| CrsSpec::from_parts(None, None, Some(wkt)))
        .transpose()
}

fn reproject_feature(
    feature: &mut Value,
    src: &CrsSpec,
    dst: &CrsSpec,
    warnings: &mut Vec<RasterWarning>,
) -> GisResult<()> {
    let object = feature
        .as_object_mut()
        .ok_or_else(|| GisError::invalid_geometry("feature must be an object"))?;
    reject_if!(object.get("type").and_then(Value::as_str) != Some("Feature") =>
        GisError::invalid_geometry("features must be Feature objects"));

    let geometry = object.get("geometry").unwrap_or(&Value::Null);
    let geometry = reproject_geometry(geometry, src, dst, warnings)?;
    set_feature_geometry(object, geometry)
}

fn reproject_geometry(
    geometry: &Value,
    src: &CrsSpec,
    dst: &CrsSpec,
    warnings: &mut Vec<RasterWarning>,
) -> GisResult<Value> {
    let warn_empty = |warnings: &mut Vec<RasterWarning>| {
        warning_once(
            warnings,
            WARNING_EMPTY_GEOMETRY,
            "vector feature has null or empty geometry",
            Some("geometry"),
        );
    };
    exit_if!(geometry.is_null() => warn_empty(warnings); return Ok(Value::Null));
    let (object, kind) = crate::gis::geometry::geometry_object(geometry)?;

    let (member, transformed) = if kind == "GeometryCollection" {
        let geometries = object
            .get("geometries")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                GisError::invalid_geometry("GeometryCollection requires a geometries array")
            })?;
        apply_if!(geometries.is_empty() => warn_empty(warnings));
        let transformed = geometries
            .iter()
            .map(|geometry| reproject_geometry(geometry, src, dst, warnings))
            .collect::<GisResult<Vec<_>>>()?;
        ("geometries", Value::Array(transformed))
    } else {
        let depth = coordinate_depth(kind).ok_or_else(|| {
            GisError::invalid_geometry(format_args!("unsupported geometry type {kind:?}"))
        })?;
        let coordinates = object
            .get("coordinates")
            .ok_or_else(|| GisError::invalid_geometry("geometry requires coordinates"))?;
        let transformed = if coordinates_are_empty(coordinates) {
            warn_empty(warnings);
            coordinates.clone()
        } else {
            reproject_position_nested(coordinates, depth, src, dst)?
        };
        ("coordinates", transformed)
    };
    let mut out = object.clone();
    out.insert(member.to_string(), transformed);
    let bounds = geometry_object_bounds(&out);
    update_bbox_member(&mut out, bounds)?;
    Ok(Value::Object(out))
}

fn coordinate_depth(kind: &str) -> Option<usize> {
    match kind {
        "Point" => Some(0),
        "LineString" | "MultiPoint" => Some(1),
        "Polygon" | "MultiLineString" => Some(2),
        "MultiPolygon" => Some(3),
        _ => None,
    }
}

fn reproject_position_nested(
    value: &Value,
    depth: usize,
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<Value> {
    return_if!(depth == 0 => reproject_position(value, src, dst));
    let items = value.as_array().ok_or_else(|| {
        GisError::invalid_geometry("coordinate nesting does not match geometry type")
    })?;
    reject_if!(
        items.is_empty() => GisError::invalid_geometry("nested coordinate arrays must not be empty")
    );
    crate::util::map_collect::<_, _, GisResult<Vec<_>>>(items.iter(), |item| {
        reproject_position_nested(item, depth - 1, src, dst)
    })
        .map(Value::Array)
}

fn reproject_position(position: &Value, src: &CrsSpec, dst: &CrsSpec) -> GisResult<Value> {
    let ([x, y], items) = read_position(position)?;
    let (x, y) = crs::transform_point(x, y, src, dst)?;
    let mut out = items.to_vec();
    out[0] = finite_json_number(x)?;
    out[1] = finite_json_number(y)?;
    Ok(Value::Array(out))
}

fn finite_json_number(value: f64) -> GisResult<Value> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| GisError::invalid_geometry("transformed coordinate is not finite"))
}

fn update_bbox_member(
    object: &mut Map<String, Value>,
    bounds: Option<RasterBounds>,
) -> GisResult<()> {
    return_if!(!object.contains_key("bbox") => Ok(()));
    match bounds {
        Some(bounds) => {
            object.insert("bbox".to_string(), bbox_value(bounds)?);
        }
        None => {
            object.remove("bbox");
        }
    }
    Ok(())
}

fn bbox_value(bounds: RasterBounds) -> GisResult<Value> {
    Ok(Value::Array(vec![
        finite_json_number(bounds.left)?,
        finite_json_number(bounds.bottom)?,
        finite_json_number(bounds.right)?,
        finite_json_number(bounds.top)?,
    ]))
}

fn build_reprojected_vector_info(
    base: Option<&VectorInfo>,
    features: &[Value],
    dst: &CrsSpec,
    warnings: Vec<RasterWarning>,
) -> VectorInfo {
    let bounds = bounds_for_features(features).map(RasterBounds::tuple);
    let crs_wkt = dst.wkt.clone();
    let crs_authority = crs::authority_map(dst);
    VectorInfo {
        path: base.map(|info| info.path.clone()).unwrap_or_default(),
        driver: base
            .map(|info| info.driver.clone())
            .unwrap_or_else(|| "GeoJSON".to_string()),
        layer_name: base.and_then(|info| info.layer_name.clone()),
        layer_count: base.map(|info| info.layer_count).unwrap_or(1),
        geometry_type: geometry_type_for_features(features),
        feature_count: features.len() as u64,
        schema: infer_schema(features),
        crs_wkt,
        crs_authority,
        bounds,
        is_georeferenced: bounds.is_some(),
        warnings,
    }
}

fn warning_once(
    warnings: &mut Vec<RasterWarning>,
    code: &'static str,
    message: &str,
    field: Option<&'static str>,
) {
    return_if!(warnings.iter().any(|warning| warning.code == code));
    warnings.push(RasterWarning::new(code, message, field));
}

fn validate_vector_path(path: &Path) -> GisResult<()> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("geojson" | "json") => Ok(()),
        Some("gpkg" | "shp" | "fgb" | "flatgeobuf") => Err(GisError::backend_unavailable(
            "gdal-vector feature required for this vector driver",
        )),
        _ => Err(GisError::unsupported_driver(format_args!(
            "C1 vector IO supports local GeoJSON only: {}",
            path.display()
        ))),
    }
}

fn geojson_layer_name(path: &Path, root: &Value) -> Option<String> {
    root.get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| path.file_stem()?.to_str().map(str::to_string))
}

pub(crate) fn geojson_crs(root: &Value) -> GisResult<Option<CrsSpec>> {
    let_or! {
        Some(crs_value) = root.get("crs") => return Ok(None),
        Some(properties) = crs_value.get("properties").and_then(Value::as_object) => return Ok(None),
        Some(name) = properties.get("name").and_then(Value::as_str) => return Ok(None),
    }
    apply_if!(let Some(spec) = crs_name_to_spec(name)? => return Ok(Some(spec)));
    Ok(None)
}

fn crs_name_to_spec(name: &str) -> GisResult<Option<CrsSpec>> {
    let trimmed = name.trim();
    return_if! {
        trimmed.is_empty() => Ok(None),
        trimmed.to_ascii_uppercase().starts_with("EPSG:") => parse_vector_crs_spec(trimmed),
    }
    for marker in ["EPSG::", "EPSG/0/", "EPSG/"] {
        if let Some((_, code)) = trimmed.rsplit_once(marker) {
            return_if!(code.chars().all(|ch| ch.is_ascii_digit()) =>
                parse_vector_crs_spec(&format!("EPSG:{code}")));
        }
    }
    Err(GisError::invalid_crs(format_args!(
        "unsupported GeoJSON CRS name {trimmed:?}"
    )))
}

fn parse_vector_crs_spec(value: &str) -> GisResult<Option<CrsSpec>> {
    CrsSpec::from_string(value.to_string())
        .map(Some)
        .map_err(|err| GisError::invalid_crs(format_args!("{}", err.message())))
}

pub(crate) fn normalize_features(root: &Value) -> GisResult<Vec<Value>> {
    match root.get("type").and_then(Value::as_str) {
        Some("FeatureCollection") => normalize_feature_array(root),
        Some("Feature") => normalize_feature(root).map(|feature| vec![feature]),
        Some(_) => geometry_to_feature(root).map(|feature| vec![feature]),
        None => Err(GisError::argument_message(
            "invalid_geometry: GeoJSON object requires a type string",
        )),
    }
}

fn normalize_feature_array(root: &Value) -> GisResult<Vec<Value>> {
    let features = root
        .get("features")
        .and_then(Value::as_array).or_message(
        GisError::InvalidArgument,
        "invalid_geometry: FeatureCollection requires a features array",
    )?;
    features.iter().map(normalize_feature).collect()
}

fn normalize_feature(value: &Value) -> GisResult<Value> {
    let object = value.as_object()
        .or_message(GisError::InvalidArgument, "invalid_geometry: feature must be an object")?;
    reject_if!(object.get("type").and_then(Value::as_str) != Some("Feature") =>
        GisError::argument_message(
            "invalid_geometry: features array entries must be Feature objects",
        ));
    let mut out = object.clone();
    apply_if! {
        !out.get("properties").is_some_and(Value::is_object) =>
            out.insert("properties".to_string(), Value::Object(Map::new())),
        !out.contains_key("geometry") => out.insert("geometry".to_string(), Value::Null),
    }
    Ok(Value::Object(out))
}

fn geometry_to_feature(value: &Value) -> GisResult<Value> {
    reject_if!(!value.is_object() =>
        GisError::argument_message("invalid_geometry: geometry must be an object"));
    let mut feature = Map::new();
    feature.insert("type".to_string(), Value::String("Feature".to_string()));
    feature.insert("geometry".to_string(), value.clone());
    feature.insert("properties".to_string(), Value::Object(Map::new()));
    Ok(Value::Object(feature))
}

fn filter_columns(features: Vec<Value>, columns: &[String]) -> Vec<Value> {
    let wanted = columns.iter().collect::<BTreeSet<_>>();
    crate::util::map_collect(features.into_iter(), |feature| {
        let mut object = match feature.as_object() {
            Some(object) => object.clone(),
            None => return feature,
        };
        let properties = object
            .get("properties")
            .and_then(Value::as_object)
            .map(|properties| {
                properties
                    .iter()
                    .filter(|(key, _)| wanted.contains(key))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect::<Map<String, Value>>()
            })
            .unwrap_or_default();
        object.insert("properties".to_string(), Value::Object(properties));
        Value::Object(object)
    })
}

fn infer_schema(features: &[Value]) -> Vec<SchemaField> {
    #[derive(Default)]
    struct State {
        present: usize,
        nullable: bool,
        types: BTreeSet<&'static str>,
    }

    let mut states = BTreeMap::<String, State>::new();
    for feature in features {
        let Some(properties) = feature.get("properties").and_then(Value::as_object) else {
            continue;
        };
        for (name, value) in properties {
            let state = states.entry(name.clone()).or_default();
            state.present += 1;
            apply_if!(value.is_null() =>
                state.nullable = true; otherwise state.types.insert(json_type_name(value)));
        }
    }

    crate::util::map_collect(states.into_iter(), |(name, state)| SchemaField {
        name,
        field_type: public_field_type(&state.types).to_string(),
        nullable: Some(state.nullable || state.present < features.len()),
        width: None,
        precision: None,
    })
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        Value::Number(_) => "float",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
        Value::Null => "null",
    }
}

fn public_field_type(types: &BTreeSet<&'static str>) -> &'static str {
    select_value! {
        types.is_empty() => "null",
        types.len() == 1 => types.iter().next().copied().unwrap_or("unknown"),
        types.len() == 2 && types.contains("integer") && types.contains("float") => "float";
        otherwise "mixed",
    }
}

fn geometry_type_for_features(features: &[Value]) -> String {
    return_if!(features.is_empty() => "Empty".to_string());
    let types = crate::util::map_collect::<_, _, BTreeSet<_>>(features.iter(), feature_geometry_type);
    if types.len() == 1 {
        types
            .into_iter()
            .next()
            .unwrap_or_else(|| "Unknown".to_string())
    } else {
        "Mixed".to_string()
    }
}

fn feature_geometry_type(feature: &Value) -> String {
    feature
        .get("geometry")
        .map(geometry_type_from_value)
        .unwrap_or_else(|| "Empty".to_string())
}

fn geometry_type_from_value(value: &Value) -> String {
    return_if!(value.is_null() => "Empty".to_string());
    let_or!(Some(kind) = value.get("type").and_then(Value::as_str) => return "Unknown".to_string());
    match kind {
        kind if coordinate_depth(kind).is_some() => {
            select_value!(value.get("coordinates").is_none_or(coordinates_are_empty) =>
                "Empty".to_string(); otherwise kind.to_string())
        }
        "GeometryCollection" => {
            if value
                .get("geometries")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
            {
                "Empty".to_string()
            } else {
                "GeometryCollection".to_string()
            }
        }
        _ => "Unknown".to_string(),
    }
}

fn coordinates_are_empty(value: &Value) -> bool {
    value.as_array().is_none_or(Vec::is_empty)
}

fn bounds_for_features(features: &[Value]) -> Option<RasterBounds> {
    features
        .iter()
        .filter_map(feature_bounds)
        .reduce(RasterBounds::union)
}

fn feature_bounds(feature: &Value) -> Option<RasterBounds> {
    geometry_bounds(feature.get("geometry")?)
}

fn geometry_bounds(geometry: &Value) -> Option<RasterBounds> {
    geometry_object_bounds(geometry.as_object()?)
}

fn geometry_object_bounds(geometry: &Map<String, Value>) -> Option<RasterBounds> {
    return_if!(geometry.get("type").and_then(Value::as_str) == Some("GeometryCollection") =>
        geometry
        .get("geometries")?
        .as_array()?
        .iter()
        .filter_map(geometry_bounds)
        .reduce(RasterBounds::union));
    let mut out = None;
    collect_coordinate_bounds(geometry.get("coordinates")?, &mut out);
    out
}

fn collect_coordinate_bounds(value: &Value, out: &mut Option<RasterBounds>) {
    let_or!(Some(items) = value.as_array() => return);
    if items.len() >= 2 {
        if let (Some(x), Some(y)) = (items[0].as_f64(), items[1].as_f64()) {
            apply_if!(x.is_finite() && y.is_finite() => RasterBounds::include_point(out, x, y));
            return;
        }
    }
    for item in items {
        collect_coordinate_bounds(item, out);
    }
}

fn bounds_intersects(left: RasterBounds, right: RasterBounds) -> bool {
    left.left <= right.right
        && left.right >= right.left
        && left.bottom <= right.top
        && left.top >= right.bottom
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn epsg(code: &str) -> CrsSpec {
        CrsSpec::from_string(format!("EPSG:{code}")).expect("valid test CRS")
    }

    fn coordinate(value: &Value, index: usize) -> f64 {
        value
            .as_array()
            .and_then(|items| items.get(index))
            .and_then(Value::as_f64)
            .expect("numeric coordinate")
    }

    #[test]
    fn reproject_position_preserves_extra_ordinates() {
        let src = epsg("4326");
        let dst = epsg("3857");

        let out = reproject_position(&json!([1.0, 1.0, 42.0, "kept"]), &src, &dst)
            .expect("position reprojects");

        assert!((coordinate(&out, 0) - 111_319.490_793_273_57).abs() < 1e-6);
        assert!((coordinate(&out, 1) - 111_325.142_866_385_1).abs() < 1e-6);
        assert_eq!(out[2], json!(42.0));
        assert_eq!(out[3], json!("kept"));
    }

    #[test]
    fn resolve_vector_source_crs_errors_when_missing() {
        let err = resolve_vector_source_crs(None, None).expect_err("missing CRS must fail");

        assert!(matches!(err, GisError::MissingCrs(_)));
        assert!(err.to_string().contains("missing_crs"));
    }

    #[test]
    fn resolve_vector_source_crs_rejects_conflict() {
        let err = resolve_vector_source_crs(Some(epsg("3857")), Some(epsg("4326")))
            .expect_err("conflicting source CRS must fail");

        assert!(matches!(err, GisError::CrsMismatch(_)));
    }

    #[test]
    fn reproject_geometry_collection_recurses() {
        let src = epsg("4326");
        let dst = epsg("3857");
        let geometry = json!({
            "type": "GeometryCollection",
            "geometries": [
                {"type": "Point", "coordinates": [1.0, 1.0]},
                {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}
            ]
        });
        let mut warnings = Vec::new();

        let out = reproject_geometry(&geometry, &src, &dst, &mut warnings)
            .expect("collection reprojects");

        assert!(
            (out["geometries"][0]["coordinates"][0].as_f64().unwrap() - 111_319.490_793_273_57)
                .abs()
                < 1e-6
        );
        assert!(
            (out["geometries"][1]["coordinates"][1][1].as_f64().unwrap() - 111_325.142_866_385_1)
                .abs()
                < 1e-6
        );
        assert!(warnings.is_empty());
    }

    #[test]
    fn same_crs_reprojection_is_copy_with_destination_metadata() {
        let crs = epsg("4326");
        let feature = json!({
            "type": "Feature",
            "id": "point-a",
            "properties": {"name": "alpha"},
            "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}
        });

        let result = reproject_vector(
            VectorReprojectInput::Features {
                features: vec![feature],
                info: None,
                geojson_crs: Some(crs.clone()),
            },
            crs,
            None,
        )
        .expect("same-CRS reprojection succeeds");

        assert_eq!(
            result.features[0]["geometry"]["coordinates"],
            json!([1.0, 2.0])
        );
        assert_eq!(result.info.crs_authority, crs::authority_map(&epsg("4326")));
        assert_eq!(result.feature_count, 1);
    }
}

#[cfg(feature = "extension-module")]
mod py {
    use super::*;
    use crate::gis::py_json::{
        json_to_py, list_or_tuple, optional_field, py_to_json, py_to_json_strict, supplied_field,
        warnings_to_py,
    };
    use pyo3::prelude::*;
    use pyo3::{types::{PyAny, PyDict, PyDictMethods, PyList}, IntoPy};

    crate::gis::py_json::metadata_accessors! {
        VectorInfo
        fields {
            path: String => clone,
            driver: String => clone,
            layer_name: Option<String> => clone,
            layer_count: u32,
            geometry_type: String => clone,
            feature_count: u64,
        }
        methods {
            #[getter]
            fn schema<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
                schema_to_py(py, &self.schema)
            }
        }
        fields {
            crs_wkt: Option<String> => clone,
            crs_authority: Option<HashMap<String, String>> => clone,
            bounds: Option<(f64, f64, f64, f64)>,
            is_georeferenced: bool,
        }
        methods {
            #[getter]
            fn warnings<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
                warnings_to_py(py, &self.warnings)
            }

            fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
                self.to_py_dict(py, true)
            }

            fn __repr__(&self) -> String {
                format!(
                    "VectorInfo(path={:?}, driver={:?}, layer_name={:?}, feature_count={})",
                    self.path, self.driver, self.layer_name, self.feature_count
                )
            }
        }
    }

    #[pyfunction(
        name = "read_vector",
        signature = (path, *, layer = None, columns = None, bbox = None, limit = None)
    )]
    pub fn read_vector_py(
        py: Python<'_>,
        path: String,
        layer: Option<String>,
        columns: Option<Vec<String>>,
        bbox: Option<(f64, f64, f64, f64)>,
        limit: Option<usize>,
    ) -> PyResult<PyObject> {
        let result = read_vector(
            path,
            VectorReadOptions {
                layer,
                columns,
                bbox,
                limit,
            },
        )?;
        vector_read_result_to_py(py, &result)
    }

    #[pyfunction(name = "geometry_type", signature = (source, *, layer = None))]
    pub fn geometry_type_py(source: &Bound<'_, PyAny>, layer: Option<String>) -> PyResult<String> {
        apply_if!(let Some(info) = vector_info_from_source(source, layer.clone())? =>
            return Ok(info.geometry_type));
        let value = py_to_json(source)?;
        Ok(geometry_type_for_source_json(&value))
    }

    #[pyfunction(name = "vector_schema", signature = (source, *, layer = None))]
    pub fn vector_schema_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        layer: Option<String>,
    ) -> PyResult<PyObject> {
        apply_if!(let Some(info) = vector_info_from_source(source, layer.clone())? =>
            return schema_to_py(py, &info.schema));
        let value = py_to_json(source)?;
        schema_to_py(py, &schema_for_source_json(&value))
    }

    #[pyfunction(name = "feature_count", signature = (source, *, layer = None))]
    pub fn feature_count_py(source: &Bound<'_, PyAny>, layer: Option<String>) -> PyResult<u64> {
        apply_if!(let Some(info) = vector_info_from_source(source, layer.clone())? =>
            return Ok(info.feature_count));
        let value = py_to_json(source)?;
        Ok(feature_count_for_source_json(&value))
    }

    #[pyfunction(name = "vector_crs", signature = (source, *, layer = None))]
    pub fn vector_crs_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        layer: Option<String>,
    ) -> PyResult<PyObject> {
        let info = vector_info_from_source(source, layer)?.unwrap_or_else(|| VectorInfo {
            path: String::new(),
            driver: "GeoJSON".to_string(),
            layer_name: None,
            layer_count: 1,
            geometry_type: "Unknown".to_string(),
            feature_count: 0,
            schema: Vec::new(),
            crs_wkt: None,
            crs_authority: None,
            bounds: None,
            is_georeferenced: false,
            warnings: vec![RasterWarning::new(
                WARNING_MISSING_CRS,
                "vector source has no CRS metadata",
                Some("crs_wkt"),
            )],
        });
        vector_crs_to_py(py, &info)
    }

    #[pyfunction(name = "vector_bounds", signature = (source, *, layer = None))]
    pub fn vector_bounds_py(
        source: &Bound<'_, PyAny>,
        layer: Option<String>,
    ) -> PyResult<(f64, f64, f64, f64)> {
        apply_if!(let Some(info) = vector_info_from_source(source, layer.clone())? =>
            return info.bounds.ok_or_else(|| {
                GisError::argument_message("empty_feature_set: vector source has no feature bounds")
                .into()
            }));
        let value = py_to_json(source)?;
        bounds_for_source_json(&value)
            .map(RasterBounds::tuple)
            .ok_or_else(|| {
                GisError::argument_message("empty_feature_set: vector source has no feature bounds")
                .into()
            })
    }

    #[pyfunction(name = "reproject_vector", signature = (input, dst_crs, src_crs = None))]
    pub fn reproject_vector_py(
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        dst_crs: &Bound<'_, PyAny>,
        src_crs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let dst_crs = crate::gis::extract_required_crs(Some(dst_crs))?;
        let src_crs = crate::gis::extract_crs(src_crs)?;
        let input = reproject_input_from_py(input)?;
        let result = reproject_vector(input, dst_crs, src_crs)?;
        vector_reproject_result_to_py(py, &result)
    }

    #[pyfunction(name = "dissolve_vector", signature = (source, *, by = None))]
    pub fn dissolve_vector_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let source = py_to_json_strict(source)?;
        let by = by_from_py(by)?;
        let result = dissolve_vector(&source, by)?;
        json_to_py(py, &result)
    }

    #[pyfunction(name = "clip_vector", signature = (source, clip_geometry, *, clip_crs = None))]
    pub fn clip_vector_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        clip_geometry: &Bound<'_, PyAny>,
        clip_crs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let source = py_to_json_strict(source)?;
        let clip_geometry = py_to_json_strict(clip_geometry)?;
        let clip_crs = clip_crs.map(py_to_json_strict).transpose()?;
        let result = clip_vector(&source, &clip_geometry, clip_crs)?;
        json_to_py(py, &result)
    }

    #[pyfunction(name = "intersect_vectors", signature = (left, right, *, suffixes = None))]
    pub fn intersect_vectors_py(
        py: Python<'_>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        suffixes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let left = py_to_json_strict(left)?;
        let right = py_to_json_strict(right)?;
        let suffixes = suffixes_from_py(suffixes)?;
        let result = intersect_vectors(&left, &right, (&suffixes.0, &suffixes.1))?;
        json_to_py(py, &result)
    }

    #[pyfunction(name = "load_boundary", signature = (path, *, layer = None, r#where = None, union = true, dst_crs = None))]
    pub fn load_boundary_py(
        py: Python<'_>,
        path: String,
        layer: Option<String>,
        r#where: Option<String>,
        union: bool,
        dst_crs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let dst_crs = crate::gis::extract_crs(dst_crs)?;
        let result = load_boundary(path, layer, r#where, union, dst_crs)?;
        json_to_py(py, &result)
    }

    fn vector_read_result_to_py(py: Python<'_>, result: &VectorReadResult) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; items
            "type" => "FeatureCollection",
            "features" => json_to_py(py, &Value::Array(result.features.clone()))?,
        );
        dict.set_item("info", result.info.to_py_dict(py, true)?)?;
        dict.set_item("vector_info", Py::new(py, result.info.clone())?)?;
        dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn vector_reproject_result_to_py(
        py: Python<'_>,
        result: &VectorReprojectResult,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; items
            "type" => "FeatureCollection",
            "features" => json_to_py(py, &Value::Array(result.features.clone()))?,
        );
        dict.set_item("info", result.info.to_py_dict(py, true)?)?;
        dict.set_item("vector_info", Py::new(py, result.info.clone())?)?;
        dict.set_item("src_crs", crs_spec_to_py(py, &result.src_crs, "crs")?)?;
        dict.set_item("dst_crs", crs_spec_to_py(py, &result.dst_crs, "crs")?)?;
        set_dict_fields!(dict, result; bounds, feature_count);
        dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn by_from_py(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(None));
        apply_if!(let Ok(field) = value.extract::<String>() => return Ok(Some(vec![field])));
        let items = strings_from_py(
            value,
            "by",
            "by must be None, a string, or a sequence of strings",
        )?;
        reject_if!(items.is_empty() =>
            GisError::invalid_argument("by sequence must not be empty").into());
        Ok(Some(items))
    }

    fn suffixes_from_py(value: Option<&Bound<'_, PyAny>>) -> PyResult<(String, String)> {
        let Some(value) = value.filter(|v| !v.is_none()) else {
            return Ok(("_left".to_string(), "_right".to_string()));
        };
        let items = strings_from_py(value, "suffixes", "suffixes must be a pair of strings")?;
        reject_if!(items.len() != 2 =>
            GisError::invalid_argument("suffixes must contain exactly two strings").into());
        Ok((items[0].clone(), items[1].clone()))
    }

    fn strings_from_py(
        value: &Bound<'_, PyAny>,
        field: &str,
        expected: &str,
    ) -> PyResult<Vec<String>> {
        list_or_tuple(
            value,
            |item| item.extract().map_err(|_| {
                GisError::invalid_argument(format_args!("{field} must contain only strings")).into()
            }),
            || GisError::invalid_argument(expected),
        )
    }

    fn crs_spec_to_py(py: Python<'_>, spec: &CrsSpec, source_kind: &str) -> PyResult<PyObject> {
        let inspection = crs::inspect_crs_spec(spec, source_kind);
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict, inspection;
            source_kind, missing, wkt, authority, axis_order, axis_order_policy
        );
        dict.set_item("warnings", warnings_to_py(py, &inspection.warnings)?)?;
        Ok(dict.into_py(py))
    }

    impl VectorInfo {
        pub(crate) fn to_py_dict(&self, py: Python<'_>, include_schema: bool) -> PyResult<PyObject> {
            let dict = PyDict::new_bound(py);
            set_dict_fields!(dict, ref self;
                path, driver, layer_name, layer_count, geometry_type, feature_count,
            );
            if include_schema {
                dict.set_item("schema", schema_to_py(py, &self.schema)?)?;
            }
            set_dict_fields!(dict, ref self; crs_wkt, crs_authority, bounds, is_georeferenced);
            dict.set_item("warnings", warnings_to_py(py, &self.warnings)?)?;
            Ok(dict.into_py(py))
        }
    }

    fn reproject_input_from_py(source: &Bound<'_, PyAny>) -> PyResult<VectorReprojectInput> {
        reject_if!(source.extract::<PyRef<'_, VectorInfo>>().is_ok() =>
            GisError::argument_message(
                "feature payload is required; VectorInfo alone cannot be reprojected",
            )
            .into());
        apply_if!(let Ok(path) = source.extract::<String>() =>
            return Ok(VectorReprojectInput::Path(PathBuf::from(path))));
        let dict = source.downcast::<PyDict>().map_err(|_| {
            GisError::argument_message(
                "input must be a vector path, read_vector result, or GeoJSON-like dict",
            )
        })?;
        reject_if!(is_info_dict(dict)? && !dict.contains("features")? =>
            GisError::argument_message(
                "feature payload is required; VectorInfo metadata alone cannot be reprojected",
            )
            .into());
        let info = reproject_info_from_dict(dict)?;
        let root = reproject_source_json(source)?;
        let geojson_crs = geojson_crs(&root)?;
        let features = normalize_reproject_features(&root)?;
        Ok(VectorReprojectInput::Features {
            features,
            info,
            geojson_crs,
        })
    }

    fn reproject_info_from_dict(dict: &Bound<'_, PyDict>) -> PyResult<Option<VectorInfo>> {
        for key in ["vector_info", "info"] {
            apply_if!(let Some(info) = dict.get_item(key)? =>
                return select_value!(info.is_none() =>
                    Ok(None); otherwise vector_info_from_info_value(&info).map(Some)));
        }
        Ok(None)
    }

    fn reproject_source_json(source: &Bound<'_, PyAny>) -> PyResult<Value> {
        if let Ok(dict) = source.downcast::<PyDict>() {
            let type_name = dict
                .get_item("type")?
                .map(|value| value.extract::<String>())
                .transpose()
                .ok()
                .flatten();
            if type_name.as_deref() == Some("FeatureCollection")
                || (type_name.is_none() && dict.contains("features")?)
            {
                let mut out = Map::new();
                for key in ["type", "features", "crs", "bbox"] {
                    apply_if!(let Some(value) = dict.get_item(key)? =>
                        out.insert(key.to_string(), py_to_json_strict(&value)?));
                }
                return Ok(Value::Object(out));
            }
        }
        py_to_json_strict(source)
    }

    fn vector_crs_to_py(py: Python<'_>, info: &VectorInfo) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; items
            "source_kind" => "vector",
            "missing" => info.crs_wkt.is_none() && info.crs_authority.is_none(),
            "wkt" => info.crs_wkt.clone(),
            "authority" => info.crs_authority.clone(),
            "axis_order" => info.crs_authority.as_ref().map(|_| "xy".to_string()),
            "axis_order_policy" => "traditional_gis_xy",
            "warnings" => warnings_to_py(
                    py,
                    &info
                        .warnings
                        .iter()
                        .filter(|warning| warning.code == WARNING_MISSING_CRS)
                        .cloned()
                        .collect::<Vec<_>>(),
                )?,
        );
        Ok(dict.into_py(py))
    }

    fn vector_info_from_source(
        source: &Bound<'_, PyAny>,
        layer: Option<String>,
    ) -> PyResult<Option<VectorInfo>> {
        apply_if!(let Ok(info) = source.extract::<PyRef<'_, VectorInfo>>() =>
            return Ok(Some(info.clone())));
        apply_if!(let Ok(path) = source.extract::<String>() =>
            return read_vector_info(path, layer).map(Some).map_err(Into::into));
        let_or!(Ok(dict) = source.downcast::<PyDict>() => return Ok(None));
        if let Some(vector_info) = dict.get_item("vector_info")? {
            apply_if!(let Ok(info) = vector_info.extract::<PyRef<'_, VectorInfo>>() =>
                return Ok(Some(info.clone())));
        }
        let info_value = select_value!(is_info_dict(dict)? =>
            Some(source.clone()); otherwise dict.get_item("info")?);
        match info_value {
            Some(value) => vector_info_from_info_value(&value).map(Some),
            None => Ok(None),
        }
    }

    fn is_info_dict(dict: &Bound<'_, PyDict>) -> PyResult<bool> {
        Ok(dict.contains("geometry_type")? && dict.contains("feature_count")?)
    }

    fn vector_info_from_info_value(value: &Bound<'_, PyAny>) -> PyResult<VectorInfo> {
        apply_if!(let Ok(info) = value.extract::<PyRef<'_, VectorInfo>>() => return Ok(info.clone()));
        let dict = value.downcast::<PyDict>()
            .or_message(GisError::InvalidArgument, "source info must be a VectorInfo or dict")?;
        let schema = dict
            .get_item("schema")?
            .map(|value| schema_from_py(&value))
            .transpose()?
            .unwrap_or_default();
        let warnings = dict
            .get_item("warnings")?
            .map(|value| warnings_from_py(&value))
            .transpose()?
            .unwrap_or_default();
        Ok(VectorInfo {
            path: optional_field::<String>(dict, "path")?.unwrap_or_default(),
            driver: optional_field::<String>(dict, "driver")?.unwrap_or_else(|| "GeoJSON".to_string()),
            layer_name: optional_field::<String>(dict, "layer_name")?,
            layer_count: supplied_field(dict, "layer_count")?.unwrap_or(1),
            geometry_type: optional_field::<String>(dict, "geometry_type")?
                .unwrap_or_else(|| "Unknown".to_string()),
            feature_count: supplied_field(dict, "feature_count")?.unwrap_or(0),
            schema,
            crs_wkt: optional_field::<String>(dict, "crs_wkt")?,
            crs_authority: supplied_field(dict, "crs_authority")?,
            bounds: optional_field(dict, "bounds")?,
            is_georeferenced: supplied_field(dict, "is_georeferenced")?.unwrap_or(false),
            warnings,
        })
    }

    fn geometry_type_for_source_json(value: &Value) -> String {
        match value.get("type").and_then(Value::as_str) {
            Some("FeatureCollection") => value
                .get("features")
                .and_then(Value::as_array)
                .map(|features| geometry_type_for_features(features))
                .unwrap_or_else(|| "Unknown".to_string()),
            Some("Feature") => feature_geometry_type(value),
            Some(_) => geometry_type_from_value(value),
            None => "Unknown".to_string(),
        }
    }

    fn schema_for_source_json(value: &Value) -> Vec<SchemaField> {
        match value.get("type").and_then(Value::as_str) {
            Some("FeatureCollection") => value
                .get("features")
                .and_then(Value::as_array)
                .map(|features| infer_schema(features))
                .unwrap_or_default(),
            Some("Feature") => infer_schema(std::slice::from_ref(value)),
            _ => Vec::new(),
        }
    }

    fn feature_count_for_source_json(value: &Value) -> u64 {
        match value.get("type").and_then(Value::as_str) {
            Some("FeatureCollection") => value
                .get("features")
                .and_then(Value::as_array)
                .map(|features| features.len() as u64)
                .unwrap_or(0),
            Some("Feature") | Some(_) => 1,
            None => 0,
        }
    }

    fn bounds_for_source_json(value: &Value) -> Option<RasterBounds> {
        match value.get("type").and_then(Value::as_str) {
            Some("FeatureCollection") => value
                .get("features")
                .and_then(Value::as_array)
                .and_then(|features| bounds_for_features(features)),
            Some("Feature") => feature_bounds(value),
            Some(_) => geometry_bounds(value),
            None => None,
        }
    }

    fn schema_to_py(py: Python<'_>, schema: &[SchemaField]) -> PyResult<PyObject> {
        let mut items = Vec::with_capacity(schema.len());
        for field in schema {
            let dict = PyDict::new_bound(py);
            dict.set_item("name", field.name.clone())?;
            dict.set_item("type", field.field_type.clone())?;
            set_dict_fields!(dict, field; nullable, width, precision);
            items.push(dict.into_py(py));
        }
        Ok(PyList::new_bound(py, items).into_py(py))
    }

    fn schema_from_py(value: &Bound<'_, PyAny>) -> PyResult<Vec<SchemaField>> {
        let list = value.downcast::<PyList>()
            .or_message(GisError::InvalidArgument, "schema must be a list of field dicts")?;
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            let dict = item.downcast::<PyDict>()
                .or_message(GisError::InvalidArgument, "schema entries must be dicts")?;
            out.push(SchemaField {
                name: required_string(dict, "name")?,
                field_type: required_string(dict, "type")?,
                nullable: optional_field(dict, "nullable")?,
                width: optional_field(dict, "width")?,
                precision: optional_field(dict, "precision")?,
            });
        }
        Ok(out)
    }

    fn warnings_from_py(value: &Bound<'_, PyAny>) -> PyResult<Vec<RasterWarning>> {
        let list = value.downcast::<PyList>()
            .or_message(GisError::InvalidArgument, "warnings must be a list of warning dicts")?;
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            let dict = item.downcast::<PyDict>()
                .or_message(GisError::InvalidArgument, "warning entries must be dicts")?;
            out.push(RasterWarning {
                code: required_string(dict, "code")?,
                message: required_string(dict, "message")?,
                field: optional_field::<String>(dict, "field")?,
            });
        }
        Ok(out)
    }

    fn required_string(dict: &Bound<'_, PyDict>, key: &'static str) -> PyResult<String> {
        dict.get_item(key)?
            .ok_or_else(|| GisError::InvalidArgument(format!("{key} is required")))?
            .extract::<String>()
            .map_err(Into::into)
    }
}

#[cfg(feature = "extension-module")]
pub use py::{
    clip_vector_py, dissolve_vector_py, feature_count_py, geometry_type_py, intersect_vectors_py,
    load_boundary_py, read_vector_py, reproject_vector_py, vector_bounds_py, vector_crs_py,
    vector_schema_py,
};
