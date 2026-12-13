use serde_json::Value;

use crate::gis::affine::{self, PixelWindow};
use crate::gis::{crs, error::{GisError, GisResult}, geometry::{geometry_object, position_items}};
use crate::gis::{raster_info, raster_values::{normalize_empty_nodata, validate_nodata_for_dtype}};
use crate::gis::{raster_write::{CrsSpec, RasterArray}, vector};
use crate::gis::types::{AffineTransform, RasterDType, RasterInfo, RasterWarning};

const MASK_POLARITY_EXPLICIT: &str = "mask_polarity_explicit";
const UNSUPPORTED_GEOMETRY_TYPE: &str = "unsupported_geometry_type";
const INVALID_GEOMETRY: &str = "invalid_geometry";
const EMPTY_GEOMETRY: &str = "empty_geometry";
const EMPTY_FEATURE_SET: &str = "empty_feature_set";
const EMPTY_RASTER: &str = "empty_raster";

#[derive(Debug, Clone)]
pub struct RasterizeOptions {
    pub value: f64,
    pub attribute: Option<String>,
    pub burn_values: Option<Vec<f64>>,
    pub merge_alg: MergeAlgorithm,
    pub dtype: RasterDType,
    pub fill: f64,
    pub all_touched: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeAlgorithm {
    Replace,
    Add,
}

impl MergeAlgorithm {
    pub fn parse(value: &str) -> GisResult<Self> {
        match value {
            "replace" => Ok(Self::Replace),
            "add" => Ok(Self::Add),
            _ => Err(GisError::invalid_argument(
                "merge_alg must be 'replace' or 'add'",
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Replace => "replace",
            Self::Add => "add",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RasterizeResult {
    pub values: Vec<f64>,
    pub info: RasterInfo,
    pub target_shape: (usize, usize),
    pub target_transform: AffineTransform,
    pub target_bounds: (f64, f64, f64, f64),
    pub dtype: RasterDType,
    pub fill: f64,
    pub burned_pixels: usize,
    pub all_touched: bool,
    pub merge_alg: MergeAlgorithm,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone)]
pub struct GeometryMaskOptions {
    pub invert: bool,
    pub all_touched: bool,
    pub mask_polarity: MaskPolarity,
}

#[derive(Debug, Clone)]
pub struct GeometryMaskResult {
    pub mask: Vec<bool>,
    pub info: RasterInfo,
    pub mask_polarity: MaskPolarity,
    pub true_count: usize,
    pub false_count: usize,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone)]
pub struct MaskRasterOptions {
    pub mask_polarity: RasterMaskPolarity,
    pub crop: bool,
    pub fill: Option<f64>,
    pub nodata: Option<Vec<Option<f64>>>,
}

#[derive(Debug, Clone)]
pub struct MaskRasterResult {
    pub array: RasterArray,
    pub mask: Vec<bool>,
    pub info: RasterInfo,
    pub mask_polarity: RasterMaskPolarity,
    pub fill: Option<f64>,
    pub valid_count: usize,
    pub crop_window: Option<PixelWindow>,
    pub nodata_per_band: Vec<Option<f64>>,
    pub warnings: Vec<RasterWarning>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskPolarity {
    TrueInside,
    TrueOutside,
}

impl MaskPolarity {
    pub fn parse(value: &str) -> GisResult<Self> {
        match value {
            "true_inside" => Ok(Self::TrueInside),
            "true_outside" => Ok(Self::TrueOutside),
            _ => Err(GisError::InvalidArgument(format!(
                "{MASK_POLARITY_EXPLICIT}: mask_polarity must be 'true_inside' or 'true_outside'"
            ))),
        }
    }

    enum_properties! {
        [TrueInside, TrueOutside];
        pub fn as_str(self) -> &'static str = ["true_inside", "true_outside"];
        fn flipped(self) -> Self = [Self::TrueOutside, Self::TrueInside];
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterMaskPolarity {
    TrueValid,
    TrueInside,
    TrueOutside,
}

impl RasterMaskPolarity {
    pub fn parse(value: Option<&str>) -> GisResult<Self> {
        match value {
            Some("true_valid") => Ok(Self::TrueValid),
            Some("true_inside") => Ok(Self::TrueInside),
            Some("true_outside") => Ok(Self::TrueOutside),
            _ => Err(GisError::InvalidArgument(format!(
                "{MASK_POLARITY_EXPLICIT}: mask_polarity must be explicit: 'true_valid', 'true_inside', or 'true_outside'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TrueValid => "true_valid",
            Self::TrueInside => "true_inside",
            Self::TrueOutside => "true_outside",
        }
    }
}

#[derive(Clone)]
struct TargetGrid {
    info: RasterInfo,
    transform: AffineTransform,
    bounds: (f64, f64, f64, f64),
    crs: CrsSpec,
}

#[derive(Clone)]
struct VectorSource {
    features: Vec<Value>,
    crs: CrsSpec,
}

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
}

type Ring = Vec<Point>;
type Polygon = Vec<Ring>;

pub fn parse_raster_dtype(value: &str) -> GisResult<RasterDType> {
    RasterDType::from_name(&value.to_ascii_lowercase()).ok_or_else(|| {
        GisError::unsupported_dtype(format_args!("unsupported raster dtype {value:?}"))
    })
}

pub fn rasterize_vectors(
    source: &Value,
    target_info: &RasterInfo,
    options: RasterizeOptions,
) -> GisResult<RasterizeResult> {
    validate_value_for_dtype(options.dtype, options.fill, "fill")?;
    validate_value_for_dtype(options.dtype, options.value, "value")?;
    reject_if!(options.attribute.is_some() && options.burn_values.is_some() =>
        GisError::invalid_argument("attribute and burn_values are mutually exclusive"));
    if let Some(values) = options.burn_values.as_ref() {
        reject_if!(values.is_empty() => GisError::invalid_argument("burn_values must not be empty"));
        try_each!(&value in values => validate_value_for_dtype(options.dtype, value, "burn_values"));
    }
    let (source, grid) = rasterization_inputs(source, target_info)?;
    if let Some(values) = options.burn_values.as_ref() {
        reject_if!(values.len() != 1 && values.len() != source.features.len() =>
            GisError::invalid_argument(format_args!(
                "burn_values length {} must be 1 or match feature count {}",
                values.len(),
                source.features.len()
            )));
    }
    let (values, coverage) = rasterize_source(&source, &grid, &options)?;
    let burned_pixels = coverage.iter().filter(|&&value| value).count();
    let info = output_info(&grid.info, options.dtype, grid.info.nodata_per_band.clone())?;
    Ok(RasterizeResult {
        values,
        info,
        target_shape: (grid.info.height as usize, grid.info.width as usize),
        target_transform: grid.transform,
        target_bounds: grid.bounds,
        dtype: options.dtype,
        fill: options.fill,
        burned_pixels,
        all_touched: options.all_touched,
        merge_alg: options.merge_alg,
        warnings: Vec::new(),
    })
}

pub fn geometry_mask(
    source: &Value,
    target_info: &RasterInfo,
    options: GeometryMaskOptions,
) -> GisResult<GeometryMaskResult> {
    let (source, grid) = rasterization_inputs(source, target_info)?;
    let mut mask = rasterize_bool(&source, &grid, options.all_touched)?;
    let polarity = select_value!(options.invert =>
        options.mask_polarity.flipped(); otherwise options.mask_polarity);
    apply_if!(polarity == MaskPolarity::TrueOutside =>
        mask.iter_mut().for_each(|value| *value = !*value));
    let true_count = mask.iter().filter(|&&value| value).count();
    let false_count = mask.len() - true_count;
    Ok(GeometryMaskResult {
        mask,
        info: output_info(&grid.info, RasterDType::UInt8, vec![None])?,
        mask_polarity: polarity,
        true_count,
        false_count,
        warnings: vec![RasterWarning::new(
            MASK_POLARITY_EXPLICIT,
            "mask polarity is explicit",
            Some("mask_polarity"),
        )],
    })
}

pub fn mask_raster(
    source_array: RasterArray,
    source_info: RasterInfo,
    mask: Vec<bool>,
    mask_shape: &[usize],
    options: MaskRasterOptions,
) -> GisResult<MaskRasterResult> {
    let dtype = source_array.dtype();
    let mut nodata = match options.nodata {
        Some(values) => values,
        None => normalize_nodata_len(source_info.nodata_per_band.clone(), source_array.bands)?,
    };
    try_each!(value in nodata.iter().flatten() => validate_nodata_for_dtype(dtype, *value));
    apply_if!(let Some(fill) = options.fill => validate_value_for_dtype(dtype, fill, "fill")?);

    let valid_mask = super::raster_values::expand_mask(mask, mask_shape, &source_array, true)
        .ok_or_else(|| {
            GisError::shape_mismatch(format_args!(
                "mask shape {:?} is not compatible with raster shape ({}, {}, {})",
                mask_shape, source_array.bands, source_array.height, source_array.width
            ))
        })?;
    let valid_count = valid_mask.iter().filter(|&&value| value).count();
    let mut values = raster_info::raster_to_f64(&source_array);
    apply_mask_values(
        &mut values,
        &valid_mask,
        &source_array,
        options.fill,
        &nodata,
    );

    let mut info = source_info_for_output(&source_info, &source_array, nodata.clone());
    let mut crop_window = None;
    let mut warnings = Vec::new();

    let (values, valid_mask, height, width) = if options.crop {
        match retained_window(&valid_mask, &source_array) {
            Some(window) => {
                crop_window = Some(window);
                update_info_for_window(&mut info, window)?;
                (
                    crop_values(&values, &source_array, window),
                    crop_values(&valid_mask, &source_array, window),
                    window.height as usize,
                    window.width as usize,
                )
            }
            None => {
                crop_window = Some(record_fields!(PixelWindow; (value 0;
                    col_off, row_off, width, height,
                )));
                assign_fields!(info; value 0 => width, height);
                info.bounds = None;
                warnings.push(RasterWarning::new(
                    EMPTY_RASTER,
                    "empty_raster: mask retains no pixels",
                    Some("mask"),
                ));
                (Vec::new(), Vec::new(), 0, 0)
            }
        }
    } else {
        (values, valid_mask, source_array.height, source_array.width)
    };

    let array = if height == 0 || width == 0 {
        source_array.clone()
    } else {
        raster_info::f64_to_raster_data(dtype, values, source_array.bands, height, width)?
    };
    apply_if!(nodata.len() != source_array.bands =>
        nodata = normalize_nodata_len(nodata, source_array.bands)?);
    Ok(MaskRasterResult {
        array,
        mask: valid_mask,
        info,
        mask_polarity: options.mask_polarity,
        fill: options.fill,
        valid_count,
        crop_window,
        nodata_per_band: nodata,
        warnings,
    })
}

fn rasterization_inputs(
    source: &Value,
    info: &RasterInfo,
) -> GisResult<(VectorSource, TargetGrid)> {
    reject_if!(info.width == 0 || info.height == 0 =>
        GisError::invalid_argument("target width and height must be positive"));
    let transform = affine::require_transform(info)?;
    let crs = crs::require_crs(info)
        .map_err(|_| GisError::missing_crs("target raster has no CRS metadata"))?;
    let bounds = affine::raster_bounds(info)?.tuple();
    let grid = TargetGrid {
        info: info.clone(),
        transform,
        bounds,
        crs,
    };
    let source = resolve_vector_source(source)?;
    vector::require_overlay_crs_match(&source.crs, "source", &grid.crs, "target")?;
    Ok((source, grid))
}

fn resolve_vector_source(source: &Value) -> GisResult<VectorSource> {
    let features = vector::normalize_features(source).map_err(invalid_arg_to_geometry)?;
    reject_if!(features.is_empty() =>
        GisError::InvalidGeometry(format!("{EMPTY_FEATURE_SET}: vector source has zero features")));
    let crs = vector::geojson_metadata_crs(source, "source")?
        .ok_or_else(|| GisError::missing_crs("vector source has no CRS metadata"))?;
    Ok(VectorSource { features, crs })
}

fn invalid_arg_to_geometry(error: GisError) -> GisError {
    match error {
        GisError::InvalidArgument(message) => GisError::InvalidGeometry(message),
        other => other,
    }
}

fn rasterize_source(
    source: &VectorSource,
    grid: &TargetGrid,
    options: &RasterizeOptions,
) -> GisResult<(Vec<f64>, Vec<bool>)> {
    let width = grid.info.width as usize;
    let height = grid.info.height as usize;
    let mut values = vec![options.fill; width * height];
    let mut burned = vec![false; width * height];
    for (feature_index, feature) in source.features.iter().enumerate() {
        let geometry = vector::feature_geometry(feature)?;
        let burn = burn_value(feature, feature_index, options)?;
        let polygons = parse_polygonal_geometry(geometry)?;
        let (row_start, row_end, col_start, col_end) = geometry_pixel_window(
            &polygons,
            grid.transform,
            height,
            width,
            options.all_touched,
        )
        .unwrap_or((0, height, 0, width));
        for (row, col) in crate::util::grid_indices(row_start..row_end, col_start..col_end) {
            if polygons.iter().any(|polygon| {
                pixel_hits_polygon(polygon, grid.transform, row, col, options.all_touched)
            }) {
                let index = row * width + col;
                let merged = match options.merge_alg {
                    MergeAlgorithm::Replace => burn,
                    MergeAlgorithm::Add => values[index] + burn,
                };
                validate_value_for_dtype(options.dtype, merged, "merged burn value")?;
                values[index] = merged;
                burned[index] = true;
            }
        }
    }
    Ok((values, burned))
}

fn rasterize_bool(
    source: &VectorSource,
    grid: &TargetGrid,
    all_touched: bool,
) -> GisResult<Vec<bool>> {
    let options = RasterizeOptions {
        value: 1.0,
        attribute: None,
        burn_values: None,
        merge_alg: MergeAlgorithm::Replace,
        dtype: RasterDType::UInt8,
        fill: 0.0,
        all_touched,
    };
    rasterize_source(source, grid, &options).map(|(_, coverage)| coverage)
}

fn burn_value(feature: &Value, feature_index: usize, options: &RasterizeOptions) -> GisResult<f64> {
    apply_if!(let Some(values) = options.burn_values.as_ref() =>
        return Ok(select_value!(values.len() == 1 => values[0]; otherwise values[feature_index])));
    let_or!(Some(attribute) = options.attribute.as_deref() => return Ok(options.value));
    let value = feature
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|properties| properties.get(attribute))
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            GisError::invalid_argument(format_args!(
                "attribute {attribute:?} must exist and be numeric"
            ))
        })?;
    validate_value_for_dtype(options.dtype, value, attribute)?;
    Ok(value)
}

/// Return a conservative, clamped pixel window for a geometry.
///
/// Transforming the vertices into pixel space is valid for north-up and
/// rotated/sheared affine grids. A one-cell guard keeps boundary and
/// `all_touched` semantics exact while avoiding the previous full-grid scan for
/// every feature. Singular transforms fall back to the caller's full-grid path.
fn geometry_pixel_window(
    polygons: &[Polygon],
    transform: AffineTransform,
    height: usize,
    width: usize,
    all_touched: bool,
) -> Option<(usize, usize, usize, usize)> {
    let mut min_col = f64::INFINITY;
    let mut min_row = f64::INFINITY;
    let mut max_col = f64::NEG_INFINITY;
    let mut max_row = f64::NEG_INFINITY;
    for point in polygons
        .iter()
        .flat_map(|polygon| polygon.iter())
        .flat_map(|ring| ring.iter())
    {
        let (col, row) = affine::inverse_apply(transform, point.x, point.y).ok()?;
        min_col = min_col.min(col);
        min_row = min_row.min(row);
        max_col = max_col.max(col);
        max_row = max_row.max(row);
    }
    if !min_col.is_finite() || !min_row.is_finite() || !max_col.is_finite() || !max_row.is_finite()
    {
        return None;
    }
    let guard = if all_touched { 1.0 } else { 0.5 };
    let col_start = ((min_col - guard).floor() as isize).clamp(0, width as isize) as usize;
    let row_start = ((min_row - guard).floor() as isize).clamp(0, height as isize) as usize;
    let col_end = ((max_col + guard).ceil() as isize).clamp(0, width as isize) as usize;
    let row_end = ((max_row + guard).ceil() as isize).clamp(0, height as isize) as usize;
    Some((row_start, row_end, col_start, col_end))
}

fn parse_polygonal_geometry(value: &Value) -> GisResult<Vec<Polygon>> {
    let (object, geometry_type) = geometry_object(value)?;
    match geometry_type {
        "Polygon" => Ok(vec![parse_polygon_coordinates(
            object.get("coordinates").ok_or_else(|| {
                GisError::InvalidGeometry(format!(
                    "{INVALID_GEOMETRY}: Polygon requires coordinates"
                ))
            })?,
        )?]),
        "MultiPolygon" => polygon_parts(
            object.get("coordinates").unwrap_or(&Value::Null),
            "MultiPolygon coordinates must be an array",
        )?
        .iter()
        .map(parse_polygon_coordinates)
        .collect(),
        other => Err(GisError::InvalidGeometry(format!(
            "{UNSUPPORTED_GEOMETRY_TYPE}: rasterize_vectors supports Polygon and MultiPolygon, got {other}"
        ))),
    }
}

fn polygon_parts<'a>(value: &'a Value, invalid_array: &str) -> GisResult<&'a [Value]> {
    let items = value
        .as_array()
        .ok_or_else(|| GisError::invalid_geometry(format_args!("{invalid_array}")))?;
    reject_if!(
        items.is_empty() => GisError::InvalidGeometry(format!("{EMPTY_GEOMETRY}: geometry is empty"))
    );
    Ok(items)
}

fn parse_polygon_coordinates(value: &Value) -> GisResult<Polygon> {
    polygon_parts(value, "Polygon coordinates must be an array")?
        .iter()
        .map(parse_ring)
        .collect()
}

fn parse_ring(value: &Value) -> GisResult<Ring> {
    let points = value
        .as_array()
        .ok_or_else(|| GisError::invalid_geometry("polygon ring must be an array"))?;
    reject_if!(points.len() < 4 =>
        GisError::invalid_geometry("polygon ring must contain at least four positions"));
    points.iter().map(parse_point).collect()
}

fn parse_point(value: &Value) -> GisResult<Point> {
    let items = position_items(value, "position requires x and y")?;
    let x = items[0]
        .as_f64()
        .ok_or_else(|| GisError::invalid_geometry("x coordinate must be numeric"))?;
    let y = items[1]
        .as_f64()
        .ok_or_else(|| GisError::invalid_geometry("y coordinate must be numeric"))?;
    reject_if!(!x.is_finite() || !y.is_finite() =>
        GisError::invalid_geometry("coordinates must be finite"));
    Ok(Point { x, y })
}

fn pixel_hits_polygon(
    polygon: &Polygon,
    transform: AffineTransform,
    row: usize,
    col: usize,
    all_touched: bool,
) -> bool {
    let center = affine::xy(transform, row as i64, col as i64)
        .map(|(x, y)| Point { x, y })
        .ok();
    return_if! {
        center.is_some_and(|point| point_in_polygon(point, polygon)) => true,
        !all_touched => false,
    }
    let corners = cell_corners(transform, row, col);
    return_if! {
        corners
            .iter()
            .any(|&corner| point_in_polygon(corner, polygon)) => true,
        polygon
            .iter()
            .flat_map(|ring| ring.iter())
            .any(|&point| point_in_cell(transform, point, row, col)) => true,
    }
    for ring in polygon {
        for segment in ring.windows(2) {
            return_if!(cell_edges(corners)
                .iter()
                .any(|edge| segments_intersect(segment[0], segment[1], edge.0, edge.1)) => true);
        }
    }
    false
}

fn cell_corners(transform: AffineTransform, row: usize, col: usize) -> [Point; 4] {
    let row = row as f64;
    let col = col as f64;
    [
        point_from_tuple(transform.apply(col, row)),
        point_from_tuple(transform.apply(col + 1.0, row)),
        point_from_tuple(transform.apply(col + 1.0, row + 1.0)),
        point_from_tuple(transform.apply(col, row + 1.0)),
    ]
}

fn point_from_tuple(value: (f64, f64)) -> Point {
    Point {
        x: value.0,
        y: value.1,
    }
}

fn cell_edges(corners: [Point; 4]) -> [(Point, Point); 4] {
    [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ]
}

fn point_in_cell(transform: AffineTransform, point: Point, row: usize, col: usize) -> bool {
    affine::inverse_apply(transform, point.x, point.y).is_ok_and(|(pixel_col, pixel_row)| {
        let col = col as f64;
        let row = row as f64;
        pixel_col >= col && pixel_col <= col + 1.0 && pixel_row >= row && pixel_row <= row + 1.0
    })
}

fn point_in_polygon(point: Point, polygon: &Polygon) -> bool {
    let_or!(Some(shell) = polygon.first() => return false);
    point_in_ring(point, shell)
        && !polygon
            .iter()
            .skip(1)
            .any(|ring| point_in_ring(point, ring))
}

fn point_in_ring(point: Point, ring: &Ring) -> bool {
    return_if! {
        ring
            .windows(2)
            .any(|segment| point_on_segment(point, segment[0], segment[1])) => true,
    }
    let mut inside = false;
    for segment in ring.windows(2) {
        let a = segment[0];
        let b = segment[1];
        if (a.y > point.y) != (b.y > point.y) {
            let x = (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x;
            apply_if!(point.x < x => inside = !inside)
        }
    }
    inside
}

fn point_on_segment(point: Point, a: Point, b: Point) -> bool {
    let cross = (point.y - a.y) * (b.x - a.x) - (point.x - a.x) * (b.y - a.y);
    return_if!(cross.abs() > 1.0e-10 => false);
    let dot = (point.x - a.x) * (b.x - a.x) + (point.y - a.y) * (b.y - a.y);
    return_if!(dot < 0.0 => false);
    let len_sq = (b.x - a.x).powi(2) + (b.y - a.y).powi(2);
    dot <= len_sq
}

fn segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool {
    let o1 = orientation(a, b, c);
    let o2 = orientation(a, b, d);
    let o3 = orientation(c, d, a);
    let o4 = orientation(c, d, b);
    return_if! {
        o1.abs() <= 1.0e-10 && point_on_segment(c, a, b) => true,
        o2.abs() <= 1.0e-10 && point_on_segment(d, a, b) => true,
        o3.abs() <= 1.0e-10 && point_on_segment(a, c, d) => true,
        o4.abs() <= 1.0e-10 && point_on_segment(b, c, d) => true,
    }
    (o1 > 0.0) != (o2 > 0.0) && (o3 > 0.0) != (o4 > 0.0)
}

fn orientation(a: Point, b: Point, c: Point) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn validate_value_for_dtype(dtype: RasterDType, value: f64, field: &str) -> GisResult<()> {
    result_if!(
        dtype.nodata_fits(value) => (),
        GisError::invalid_argument(format_args!(
            "{field} value {value} does not fit {}",
            dtype.name()
        )),
    )
}

fn normalize_nodata_len(
    values: Vec<Option<f64>>,
    band_count: usize,
) -> GisResult<Vec<Option<f64>>> {
    return_if!(values.len() == 1 && band_count > 1 => Ok(vec![values[0]; band_count]));
    normalize_empty_nodata(values, band_count)
}

fn apply_mask_values(
    values: &mut [f64],
    valid_mask: &[bool],
    array: &RasterArray,
    fill: Option<f64>,
    nodata: &[Option<f64>],
) {
    let pixels = array.height * array.width;
    for band in 0..array.bands {
        let fallback = fill.or_else(|| nodata.get(band).copied().flatten());
        let_or!(Some(fill_value) = fallback => continue);
        for pixel in 0..pixels {
            let index = band * pixels + pixel;
            apply_if!(!valid_mask[index] => values[index] = fill_value)
        }
    }
}

fn retained_window(mask: &[bool], array: &RasterArray) -> Option<PixelWindow> {
    let pixels = array.height * array.width;
    let mut min_row = array.height;
    let mut min_col = array.width;
    let mut max_row = 0usize;
    let mut max_col = 0usize;
    let mut found = false;
    for band in 0..array.bands {
        for row in 0..array.height {
            for col in 0..array.width {
                if mask[band * pixels + row * array.width + col] {
                    found = true;
                    min_row = min_row.min(row);
                    min_col = min_col.min(col);
                    max_row = max_row.max(row);
                    max_col = max_col.max(col);
                }
            }
        }
    }
    found.then(|| PixelWindow {
        col_off: min_col as i64,
        row_off: min_row as i64,
        width: (max_col - min_col + 1) as u32,
        height: (max_row - min_row + 1) as u32,
    })
}

fn crop_values<T: Copy>(values: &[T], array: &RasterArray, window: PixelWindow) -> Vec<T> {
    let mut out = Vec::with_capacity(array.bands * window.height as usize * window.width as usize);
    let pixels = array.height * array.width;
    for band in 0..array.bands {
        for row in window.row_off as usize..(window.row_off as usize + window.height as usize) {
            let start = band * pixels + row * array.width + window.col_off as usize;
            out.extend_from_slice(&values[start..start + window.width as usize]);
        }
    }
    out
}

pub(super) fn source_info_for_output(
    source_info: &RasterInfo,
    array: &RasterArray,
    nodata: Vec<Option<f64>>,
) -> RasterInfo {
    let mut info = source_info.clone();
    info.width = array.width as u32;
    info.height = array.height as u32;
    info.band_count = array.bands as u16;
    info.dtype_per_band = vec![array.dtype().name().to_string(); array.bands];
    info.nodata_per_band = nodata;
    info
}

fn output_info(
    source: &RasterInfo,
    dtype: RasterDType,
    nodata: Vec<Option<f64>>,
) -> GisResult<RasterInfo> {
    let mut info = source.clone();
    info.band_count = 1;
    info.dtype_per_band = vec![dtype.name().to_string()];
    info.nodata_per_band = normalize_nodata_len(nodata, 1)?;
    info.bounds = Some(affine::raster_bounds(&info)?.tuple());
    info.resolution = Some(affine::raster_resolution(&info)?);
    info.is_georeferenced =
        info.transform.is_some() && (info.crs_wkt.is_some() || info.crs_authority.is_some());
    Ok(info)
}

fn update_info_for_window(info: &mut RasterInfo, window: PixelWindow) -> GisResult<()> {
    assign_fields!(info; from window => width, height);
    if info.transform.is_some() {
        let transform = affine::window_transform(info, window)?;
        info.transform = Some(transform.tuple());
        info.bounds = Some(transform.bounds(window.width, window.height).tuple());
        info.resolution = Some(transform.resolution());
    }
    Ok(())
}

#[cfg(feature = "extension-module")]
mod py {
    use super::*;

    use crate::gis::{raster_write::RasterData, numpy_array, raster_data_to_py};
    use pyo3::prelude::*;
    use pyo3::{types::{PyAny, PyDict, PyDictMethods}, IntoPy};

    use crate::gis::py_json::{
        supplied_field,
        array_info, band_dtypes, band_nodata, memory_raster_info, optional_field, parse_nodata,
        py_to_json_strict, read_raster_info, warnings_to_py,
    };
    use crate::gis::raster_values::check_nodata_len;

    #[pyfunction(
        name = "rasterize_vectors",
        signature = (vectors, target_info, *, value = 1.0, attribute = None, burn_values = None, dtype = "uint8", fill = 0.0, all_touched = false, merge_alg = "replace")
    )]
    pub fn rasterize_vectors_py(
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        target_info: &Bound<'_, PyAny>,
        value: f64,
        attribute: Option<String>,
        burn_values: Option<&Bound<'_, PyAny>>,
        dtype: &str,
        fill: f64,
        all_touched: bool,
        merge_alg: &str,
    ) -> PyResult<PyObject> {
        let source = vector_source_to_json(vectors)?;
        let target_info = read_raster_info(target_info, info_from_dict)?;
        let result = super::rasterize_vectors(
            &source,
            &target_info,
            RasterizeOptions {
                value,
                attribute,
                burn_values: parse_burn_values(burn_values)?,
                merge_alg: MergeAlgorithm::parse(merge_alg)?,
                dtype: parse_raster_dtype(dtype)?,
                fill,
                all_touched,
            },
        )?;
        rasterize_result_to_py(py, &result)
    }

    fn parse_burn_values(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(None));
        apply_if!(let Ok(single) = value.extract::<f64>() => return Ok(Some(vec![single])));
        value.extract::<Vec<f64>>().map(Some).map_err(|_| {
            GisError::invalid_argument("burn_values must be a number or numeric sequence").into()
        })
    }

    #[pyfunction(
        name = "geometry_mask",
        signature = (geometries, target_info, *, invert = false, all_touched = false, mask_polarity = "true_inside")
    )]
    pub fn geometry_mask_py(
        py: Python<'_>,
        geometries: &Bound<'_, PyAny>,
        target_info: &Bound<'_, PyAny>,
        invert: bool,
        all_touched: bool,
        mask_polarity: &str,
    ) -> PyResult<PyObject> {
        let source = vector_source_to_json(geometries)?;
        let target_info = read_raster_info(target_info, info_from_dict)?;
        let result = super::geometry_mask(
            &source,
            &target_info,
            GeometryMaskOptions {
                invert,
                all_touched,
                mask_polarity: MaskPolarity::parse(mask_polarity)?,
            },
        )?;
        geometry_mask_result_to_py(py, &result)
    }

    #[pyfunction(
        name = "mask_raster",
        signature = (source, mask, *, mask_polarity = None, crop = false, fill = None, nodata = None)
    )]
    pub fn mask_raster_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        mask: &Bound<'_, PyAny>,
        mask_polarity: Option<String>,
        crop: bool,
        fill: Option<&Bound<'_, PyAny>>,
        nodata: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let (array, info) = raster_source_from_py(source)?;
        let (mask, mask_shape) = super::super::extract_typed_array::<bool>(mask)?;
        let fill = optional_f64(fill, "fill")?;
        let nodata = optional_nodata(nodata, array.bands, array.dtype())?;
        let result = super::mask_raster(
            array,
            info,
            mask,
            &mask_shape,
            MaskRasterOptions {
                mask_polarity: RasterMaskPolarity::parse(mask_polarity.as_deref())?,
                crop,
                fill,
                nodata,
            },
        )?;
        mask_raster_result_to_py(py, &result)
    }

    fn vector_source_to_json(value: &Bound<'_, PyAny>) -> PyResult<Value> {
        if let Ok(path) = value.extract::<String>() {
            let result = vector::read_vector_layer(path, None)?;
            return Ok(serde_json::json!({
                "type": "FeatureCollection",
                "features": result.features,
                "info": {
                    "crs_wkt": result.info.crs_wkt,
                    "crs_authority": result.info.crs_authority,
                },
            }));
        }
        py_to_json_strict(value)
    }

    fn info_from_dict(dict: &Bound<'_, PyDict>, width: u32, height: u32) -> PyResult<RasterInfo> {
        let band_count = supplied_field(dict, "band_count")?.unwrap_or(1);
        let transform = optional_field(dict, "transform")?;
        let dtype_per_band = band_dtypes(dict, band_count, "uint8")?;
        let nodata_per_band = band_nodata(dict, band_count)?;
        let mut info = memory_raster_info(dict, width, height, band_count)?;
        info.dtype_per_band = dtype_per_band;
        info.crs_wkt = optional_field(dict, "crs_wkt")?;
        info.crs_authority = optional_field(dict, "crs_authority")?;
        info.transform = transform;
        info.registration = crate::gis::types::PixelRegistration::from_py_dict(dict)?;
        info.bounds = optional_field(dict, "bounds")?;
        apply_if!(info.bounds.is_none() && info.transform.is_some() && width > 0 && height > 0 =>
            info.bounds = Some(affine::raster_bounds(&info)?.tuple()));
        info.resolution = optional_field(dict, "resolution")?;
        apply_if!(info.resolution.is_none() && info.transform.is_some() =>
            info.resolution = Some(affine::raster_resolution(&info)?));
        info.nodata_per_band = nodata_per_band;
        info.is_georeferenced =
            info.transform.is_some() && (info.crs_wkt.is_some() || info.crs_authority.is_some());
        Ok(info)
    }

    fn raster_source_from_py(value: &Bound<'_, PyAny>) -> PyResult<(RasterArray, RasterInfo)> {
        if let Ok(path) = value.extract::<String>() {
            let result = raster_info::read_raster(path, None, None, false)?;
            return Ok((result.array, result.info));
        }
        if let Ok(dict) = value.downcast::<PyDict>() {
            if let Some(array_value) = dict.get_item("array")? {
                let array = super::super::extract_raster_array(&array_value)?;
                let info = array_info(dict, &array, info_from_dict)?;
                validate_info_shape(&info, &array)?;
                return Ok((array, info));
            }
        }
        let array = super::super::extract_raster_array(value)?;
        let info = array.in_memory_info();
        Ok((array, info))
    }

    fn validate_info_shape(info: &RasterInfo, array: &RasterArray) -> PyResult<()> {
        reject_if!(info.width as usize != array.width || info.height as usize != array.height =>
            GisError::shape_mismatch(format_args!(
                "source info shape {}x{} does not match array shape {}x{}",
                info.width, info.height, array.width, array.height
            ))
            .into());
        Ok(())
    }

    fn optional_f64(value: Option<&Bound<'_, PyAny>>, field: &str) -> PyResult<Option<f64>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(None));
        value
            .extract::<f64>()
            .map(Some)
            .map_err(|_| GisError::invalid_argument(format_args!("{field} must be numeric")).into())
    }

    fn optional_nodata(
        value: Option<&Bound<'_, PyAny>>,
        bands: usize,
        dtype: RasterDType,
    ) -> PyResult<Option<Vec<Option<f64>>>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(None));
        let values = parse_nodata(value, bands)?;
        check_nodata_len(&values, bands)?;
        try_each!(item in values.iter().flatten() => validate_nodata_for_dtype(dtype, *item));
        Ok(Some(values))
    }

    fn rasterize_result_to_py(py: Python<'_>, result: &RasterizeResult) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; items
            "array" => values_to_py_2d(
                    py,
                    result.dtype,
                    result.values.clone(),
                    result.target_shape.0,
                    result.target_shape.1,
                )?,
            "info" => super::super::raster_info_to_py_dict(py, &result.info)?,
        );
        dict.set_item("target_shape", result.target_shape)?;
        dict.set_item("target_transform", result.target_transform.tuple())?;
        dict.set_item("target_bounds", result.target_bounds)?;
        dict.set_item("dtype", result.dtype.name())?;
        set_dict_fields!(dict, result; fill, burned_pixels, all_touched);
        dict.set_item("merge_alg", result.merge_alg.as_str())?;
        dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn geometry_mask_result_to_py(
        py: Python<'_>,
        result: &GeometryMaskResult,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        let height = result.info.height as usize;
        let width = result.info.width as usize;
        set_dict_fields!(dict; items
            "mask" => numpy_array(py, result.mask.clone(), [height, width])?,
            "info" => super::super::raster_info_to_py_dict(py, &result.info)?,
        );
        dict.set_item("mask_polarity", result.mask_polarity.as_str())?;
        set_dict_fields!(dict, result; true_count, false_count);
        dict.set_item("crop_window", py.None())?;
        dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn mask_raster_result_to_py(py: Python<'_>, result: &MaskRasterResult) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        let empty_crop = result
            .crop_window
            .is_some_and(|window| window.width == 0 || window.height == 0);
        if empty_crop {
            set_dict_fields!(dict; items
                "array" => raster_data_to_py(
                        py,
                        RasterData::empty(result.array.dtype()),
                        [result.array.bands, 0, 0],
                    )?,
                "mask" => numpy_array(py, Vec::<bool>::new(), [result.array.bands, 0, 0])?,
            );
        } else {
            set_dict_fields!(dict; items
                "array" => super::super::raster_array_to_py(py, &result.array)?,
                "mask" => super::super::bool_array_to_py(py, result.mask.clone(), &result.array)?,
            );
        }
        set_dict_fields!(dict; items
            "info" => super::super::raster_info_to_py_dict(py, &result.info)?,
            "mask_polarity" => result.mask_polarity.as_str(),
        );
        dict.set_item("fill", result.fill)?;
        dict.set_item("nodata", result.nodata_per_band.clone())?;
        dict.set_item("valid_count", result.valid_count)?;
        let true_count = result.mask.iter().filter(|&&value| value).count();
        set_dict_fields!(dict; items
            "true_count" => true_count,
            "false_count" => result.mask.len() - true_count,
            "crop_window" => result
                .crop_window
                .map(|window| (window.col_off, window.row_off, window.width, window.height)),
        );
        dict.set_item("nodata_per_band", result.nodata_per_band.clone())?;
        dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
        Ok(dict.into_py(py))
    }

    fn values_to_py_2d(
        py: Python<'_>,
        dtype: RasterDType,
        values: Vec<f64>,
        height: usize,
        width: usize,
    ) -> PyResult<PyObject> {
        let array = raster_info::f64_to_raster_data(dtype, values, 1, height, width)?;
        raster_data_to_py(py, array.data, [height, width])
    }
}

#[cfg(feature = "extension-module")]
pub use py::{geometry_mask_py, mask_raster_py, rasterize_vectors_py};
