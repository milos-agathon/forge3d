use crate::core::error::OrError as _;
use super::{
    py_json::supplied_field,
    align_raster_to, assign_crs, crs, raster_info, raster_read, raster_values, read_raster,
    read_raster_info, reproject_raster, resample_array, resample_raster, types, warnings_to_py,
    warp, write_raster, AffineTransform, CreationOptions, CrsSpec, CrsTransform, GisError,
    PixelWindow, RasterArray, RasterBounds, RasterData, RasterInfo, RasterWarning, RasterWindow,
    WriteRasterOptions,
};
use std::{collections::HashMap, path::Path};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyDictMethods, PyFloat, PyTuple};

#[pyfunction(name = "read_raster_info")]
pub fn read_raster_info_py(path: String) -> PyResult<RasterInfo> {
    read_raster_info(path).map_err(Into::into)
}

#[pyfunction(name = "read_raster", signature = (path, bands = None, window = None, masked = false))]
pub fn read_raster_py(
    py: Python<'_>,
    path: String,
    bands: Option<&Bound<'_, PyAny>>,
    window: Option<&Bound<'_, PyAny>>,
    masked: bool,
) -> PyResult<PyObject> {
    let bands = parse_read_bands_py(bands)?;
    let window = parse_read_window_py(window)?;
    let result = read_raster(path, bands, window, masked)?;
    read_result_to_py(py, &result)
}

py_signature! { raw
#[pyfunction(name = "write_raster")]
#[allow(clippy::too_many_arguments)]
pub fn write_raster_py(
    path: [String],
    array: [&Bound<'_, PyAny>],
    *,
    crs: [Option<&Bound<'_, PyAny>>] = [None],
    transform: [Option<(f64, f64, f64, f64, f64, f64)>] = [None],
    nodata: [Option<&Bound<'_, PyAny>>] = [None],
    driver: [&str] = ["GTiff"],
    overwrite: [bool] = [false],
    creation_options: [Option<&Bound<'_, PyAny>>] = [None],
    like_path: [Option<String>] = [None],
    like_info: [Option<&Bound<'_, PyAny>>] = [None],
    height_system: [Option<String>] = [None],
    registration: [Option<&str>] = [None],
) -> PyResult<RasterInfo> {
    if like_path.is_some() && like_info.is_some() {
        return Err(GisError::InvalidArgument(
            "exactly one of like_path or like_info may be supplied".to_string(),
        )
        .into());
    }

    let raster_array = extract_raster_array(array)?;
    let creation_options_explicit = creation_options.is_some();
    let creation_options = CreationOptions::from_map(&extract_creation_options(creation_options)?)?;
    let crs = extract_crs(crs)?;
    let transform = transform.map(crate::gis::affine::transform_from_tuple).transpose()?;
    let nodata = extract_nodata(nodata, raster_array.bands)?;
    let like_info = if let Some(path) = like_path {
        Some(read_raster_info(path)?)
    } else if let Some(info) = like_info {
        Some(info.extract::<PyRef<'_, RasterInfo>>()?.clone())
    } else {
        None
    };

    // MENSURA M-03: the vertical datum to persist. Explicit param wins;
    // otherwise inherit a like_info's datum; otherwise "unspecified".
    let height_system = match height_system {
        Some(hs) => {
            if !crate::gis::types::is_valid_height_system(&hs) {
                return Err(GisError::invalid_argument(format_args!(
                    "unsupported height_system {hs:?}"
                ))
                .into());
            }
            hs
        }
        None => like_info
            .as_ref()
            .map(|info| info.height_system.clone())
            .unwrap_or_else(|| crate::gis::types::HEIGHT_SYSTEM_UNSPECIFIED.to_string()),
    };

    let registration = match registration {
        Some(value) => crate::gis::types::PixelRegistration::parse(value)?,
        None => like_info
            .as_ref()
            .map(|info| info.registration)
            .unwrap_or_default(),
    };
    let options = WriteRasterOptions {
        crs,
        transform,
        nodata,
        driver: driver.to_string(),
        overwrite,
        creation_options,
        creation_options_explicit,
        like_info,
        height_system,
        registration,
    };
    write_raster(path, raster_array, options).map_err(Into::into)
}
}

#[pyfunction(name = "inspect_crs")]
pub fn inspect_crs_py(source: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    apply_if!(let Ok(info) = source.extract::<PyRef<'_, RasterInfo>>() =>
        return crs_inspection_to_py(
            source.py(),
            &crate::gis::crs::inspect_info_crs(&info, "raster")?,
        ));
    if let Ok(value) = source.extract::<String>() {
        if Path::new(&value).exists() {
            let info = read_raster_info(&value)?;
            return crs_inspection_to_py(
                source.py(),
                &crate::gis::crs::inspect_info_crs(&info, "path")?,
            );
        }
        reject_if!(looks_like_dataset_path(&value) => GisError::NotFound(value.into()).into());
        let spec = crate::gis::crs::parse_crs_string(value)?;
        return crs_inspection_to_py(
            source.py(),
            &crate::gis::crs::inspect_crs_spec(&spec, "crs"),
        );
    }
    let spec = extract_required_crs(Some(source))?;
    crs_inspection_to_py(
        source.py(),
        &crate::gis::crs::inspect_crs_spec(&spec, "crs"),
    )
}

#[pyfunction(name = "_crs_metadata")]
pub fn crs_metadata_py(value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let spec = extract_required_crs(Some(value))?;
    let (kind, order, unit) = crs::native_crs_metadata(&spec)?;
    let result = pyo3::types::PyDict::new_bound(value.py());
    result.set_item("kind", kind)?;
    result.set_item("axis_order", order)?;
    result.set_item("linear_unit_to_meters", unit)?;
    Ok(result.into())
}

#[pyfunction(name = "parse_crs")]
pub fn parse_crs_py(value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let spec = extract_required_crs(Some(value))?;
    crs_inspection_to_py(value.py(), &crate::gis::crs::inspect_crs_spec(&spec, "crs"))
}

#[pyfunction(name = "raster_crs")]
pub fn raster_crs_py(source: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let (info, source_kind) = extract_raster_info_source(source)?;
    crs_inspection_to_py(
        source.py(),
        &crate::gis::crs::inspect_info_crs(&info, source_kind)?,
    )
}

#[pyfunction(name = "create_crs_transformer", signature = (src_crs, dst_crs, *, always_xy = true))]
pub fn create_crs_transformer_py(
    src_crs: &Bound<'_, PyAny>,
    dst_crs: &Bound<'_, PyAny>,
    always_xy: bool,
) -> PyResult<CrsTransform> {
    CrsTransform::new(
        extract_required_crs(Some(src_crs))?,
        extract_required_crs(Some(dst_crs))?,
        always_xy,
    )
    .map_err(Into::into)
}

#[pyfunction(name = "transform_bounds", signature = (src_crs, dst_crs, bounds, *, densify = None))]
pub fn transform_bounds_py(
    src_crs: &Bound<'_, PyAny>,
    dst_crs: &Bound<'_, PyAny>,
    bounds: (f64, f64, f64, f64),
    densify: Option<u32>,
) -> PyResult<(f64, f64, f64, f64)> {
    let bounds = crate::gis::affine::validate_bounds_tuple(bounds, false)?;
    let src_crs = extract_required_crs(Some(src_crs))?;
    let dst_crs = extract_required_crs(Some(dst_crs))?;
    crate::gis::crs::transform_bounds_densified(bounds, &src_crs, &dst_crs, densify.unwrap_or(1))
        .map(|bounds| bounds.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "bounds")]
pub fn bounds_py(source: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64)> {
    let (info, _) = extract_raster_info_source(source)?;
    crate::gis::affine::raster_bounds(&info)
        .map(|bounds| bounds.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "raster_bounds")]
pub fn raster_bounds_py(source: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64)> {
    bounds_py(source)
}

#[pyfunction(name = "raster_transform")]
pub fn raster_transform_py(source: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let (info, _) = extract_raster_info_source(source)?;
    crate::gis::affine::raster_transform(&info)
        .map(|transform| transform.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "raster_resolution")]
pub fn raster_resolution_py(source: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let (info, _) = extract_raster_info_source(source)?;
    crate::gis::affine::raster_resolution(&info).map_err(Into::into)
}

#[pyfunction(name = "transform_from_origin")]
pub fn transform_from_origin_py(
    west: f64,
    north: f64,
    xsize: f64,
    ysize: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    crate::gis::affine::transform_from_origin(west, north, xsize, ysize)
        .map(|transform| transform.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "transform_from_bounds")]
pub fn transform_from_bounds_py(
    bounds: (f64, f64, f64, f64),
    width: u32,
    height: u32,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let bounds = crate::gis::affine::validate_bounds_tuple(bounds, false)?;
    crate::gis::affine::transform_from_bounds(bounds, width, height)
        .map(|transform| transform.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "array_bounds")]
pub fn array_bounds_py(
    height: u32,
    width: u32,
    transform: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    crate::gis::affine::array_bounds(height, width, extract_affine_transform(transform)?)
        .map(|bounds| bounds.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "validate_transform", signature = (transform, *, require_north_up = false))]
pub fn validate_transform_py(
    py: Python<'_>,
    transform: &Bound<'_, PyAny>,
    require_north_up: bool,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let transform = extract_affine_transform(transform)?;
    reject_if!(require_north_up && transform.is_rotated_or_sheared() =>
        GisError::transform_message("rotated_or_sheared_transform: north-up transform required")
        .into());
    let dict = PyDict::new_bound(py);
    dict.set_item("valid", true)?;
    dict.set_item("rotated_or_sheared", transform.is_rotated_or_sheared())?;
    dict.set_item("resolution", transform.resolution())?;
    dict.set_item(
        "warnings",
        warnings_to_py(py, &transform_warnings(transform))?,
    )?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "pixel_convention")]
pub fn pixel_convention_py(py: Python<'_>, transform: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let _ = extract_affine_transform(transform)?;
    let dict = PyDict::new_bound(py);
    dict.set_item("default_offset", "center")?;
    dict.set_item("corner_offset", "ul")?;
    dict.set_item(
        "warnings",
        warnings_to_py(
            py,
            &[RasterWarning::new(
                "pixel_convention_explicit",
                "xy uses pixel centers by default; affine coefficients map pixel corners",
                Some("transform"),
            )],
        )?,
    )?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "xy")]
pub fn xy_py(transform: &Bound<'_, PyAny>, row: i64, col: i64) -> PyResult<(f64, f64)> {
    crate::gis::affine::xy(extract_affine_transform(transform)?, row, col).map_err(Into::into)
}

#[pyfunction(name = "rowcol")]
pub fn rowcol_py(transform: &Bound<'_, PyAny>, x: f64, y: f64) -> PyResult<(i64, i64)> {
    crate::gis::affine::rowcol(extract_affine_transform(transform)?, x, y).map_err(Into::into)
}

#[pyfunction(name = "index")]
pub fn index_py(transform: &Bound<'_, PyAny>, x: f64, y: f64) -> PyResult<(i64, i64)> {
    rowcol_py(transform, x, y)
}

#[pyfunction(name = "assign_crs", signature = (source_or_path, crs, *, overwrite = false))]
pub fn assign_crs_py(
    source_or_path: &Bound<'_, PyAny>,
    crs: &Bound<'_, PyAny>,
    overwrite: bool,
) -> PyResult<RasterInfo> {
    apply_if!(let Ok(info) = source_or_path.extract::<PyRef<'_, RasterInfo>>() =>
        return assign_crs_to_info(&info, extract_required_crs(Some(crs))?, overwrite));
    let path = extract_path_or_info_path(source_or_path)?;
    let crs = extract_required_crs(Some(crs))?;
    assign_crs(path, crs, overwrite).map_err(Into::into)
}

#[pyfunction(name = "window_from_bounds", signature = (info_or_path, bounds, *, boundless = false))]
pub fn window_from_bounds_py(
    info_or_path: &Bound<'_, PyAny>,
    bounds: &Bound<'_, PyAny>,
    boundless: bool,
) -> PyResult<PyObject> {
    let py = bounds.py();
    let (info, _) = extract_raster_info_source(info_or_path)?;
    let (bounds, bounds_crs) = extract_bounds_arg(bounds)?;
    if let Some(bounds_crs) = bounds_crs {
        let raster_crs = crate::gis::crs::require_crs(&info)?;
        reject_if!(!crate::gis::crs::crs_equal(&raster_crs, &bounds_crs) =>
            GisError::crs_mismatch("bounds CRS does not match raster CRS").into());
    }
    let window = crate::gis::affine::window_from_bounds(&info, bounds, boundless)?;
    raster_window_to_py(py, &window)
}

#[pyfunction(name = "window_transform")]
pub fn window_transform_py(
    info_or_path: &Bound<'_, PyAny>,
    window: (i64, i64, u32, u32),
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let (info, _) = extract_raster_info_source(info_or_path)?;
    let window = PixelWindow {
        col_off: window.0,
        row_off: window.1,
        width: window.2,
        height: window.3,
    };
    crate::gis::affine::window_transform(&info, window)
        .map(|transform| transform.tuple())
        .map_err(Into::into)
}

#[pyfunction(name = "apply_nodata", signature = (array, nodata, *, mask = None))]
pub fn apply_nodata_py(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    nodata: &Bound<'_, PyAny>,
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let raster_array = extract_raster_array(array)?;
    let nodata = extract_nodata(Some(nodata), raster_array.bands)?;
    let explicit_mask = mask.map(|mask| extract_bool_mask(mask)).transpose()?;
    apply_if!(let Some(mask) = &explicit_mask => validate_mask_len(mask.len(), &raster_array)?);
    let mask = raster_info::valid_mask(&raster_array, &nodata, explicit_mask.as_deref());
    let valid_count = mask.iter().filter(|&&valid| valid).count();
    let warnings = if valid_count == 0 {
        vec![RasterWarning::new(
            "empty_raster",
            "nodata and masks leave no valid pixels",
            None,
        )]
    } else {
        Vec::new()
    };
    let dict = PyDict::new_bound(py);
    dict.set_item("array", raster_array_to_py(py, &raster_array)?)?;
    dict.set_item("mask", bool_array_to_py(py, mask, &raster_array)?)?;
    dict.set_item("mask_polarity", "true_valid")?;
    dict.set_item("valid_count", valid_count)?;
    dict.set_item("nodata_per_band", nodata)?;
    dict.set_item("warnings", warnings_to_py(py, &warnings)?)?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "read_raster_mask", signature = (path, band = None))]
pub fn read_raster_mask_py(
    py: Python<'_>,
    path: String,
    band: Option<usize>,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let loaded = raster_read::decode_raster(std::path::Path::new(&path), true)?;
    let mut mask = raster_info::valid_mask(
        &loaded.array,
        &loaded.info.nodata_per_band,
        loaded.explicit_mask.as_deref(),
    );
    if let Some(band) = band {
        reject_if!(band == 0 || band > loaded.array.bands =>
            GisError::argument_message("band is 1-based and must be within raster band count")
            .into());
        let band_index = band - 1;
        let pixels = loaded.array.width * loaded.array.height;
        mask = mask[band_index * pixels..(band_index + 1) * pixels].to_vec();
    }
    let shape = select_value! {
        band.is_some() => (1, loaded.array.height, loaded.array.width);
        otherwise (loaded.array.bands, loaded.array.height, loaded.array.width),
    };
    let mut flags = Vec::new();
    apply_if!(let Some(explicit) = &loaded.explicit_mask =>
        flags.push(
            select_value!(explicit.len() == loaded.array.width * loaded.array.height =>
                "per_dataset"; otherwise "per_band"),
        ));
    apply_if! {
        loaded.info.nodata_per_band.iter().any(Option::is_some) => flags.push("nodata"),
        flags.is_empty() => flags.push(if mask.iter().all(|&v| v) {
            "all_valid"
        } else {
            "nonfinite"
        }),
    }
    let dict = PyDict::new_bound(py);
    dict.set_item("mask", bool_array_to_py_shape(py, mask, shape)?)?;
    dict.set_item("mask_polarity", "true_valid")?;
    dict.set_item("mask_flags", flags)?;
    dict.set_item("nodata_per_band", loaded.info.nodata_per_band)?;
    dict.set_item(
        "warnings",
        warnings_to_py(
            py,
            &[RasterWarning::new(
                "mask_polarity_explicit",
                "mask values are true for valid pixels",
                Some("mask"),
            )],
        )?,
    )?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "resample_raster", signature = (source, shape_or_resolution, *, method = None))]
pub fn resample_raster_py(
    source: &Bound<'_, PyAny>,
    shape_or_resolution: &Bound<'_, PyAny>,
    method: Option<&str>,
) -> PyResult<PyObject> {
    let target = extract_resample_target(shape_or_resolution)?;
    let method = warp::ResamplingMethod::parse(method)?;
    let result = if source.hasattr("dtype")? {
        let mut array = extract_raster_array(source)?;
        if source.hasattr("mask")? {
            let ma = source.py().import_bound("numpy.ma")?;
            if ma.call_method1("isMaskedArray", (source,))?.is_truthy()? {
                let missing = ma.call_method1("getmaskarray", (source,))?;
                let (missing, _) = extract_typed_array::<bool>(&missing)?;
                if missing.iter().any(|&invalid| invalid) {
                    if let RasterData::F32(values) = &mut array.data {
                        for (value, invalid) in values.iter_mut().zip(missing) {
                            apply_if!(invalid => *value = f32::NAN)
                        }
                    } else {
                        // Integer arrays need a floating representation for absent output.
                        let mut values = raster_values::raster_to_f64(&array);
                        for (value, invalid) in values.iter_mut().zip(missing) {
                            apply_if!(invalid => *value = f64::NAN)
                        }
                        array.data = RasterData::F64(values);
                    }
                }
            }
        }
        resample_array(array, target, method)?
    } else {
        let source = extract_raster_source_arg(source)?;
        resample_raster(source.path, target, method)?
    };
    raster_operation_to_py(source.py(), &result)
}

#[pyfunction(name = "assert_grid_compatible", signature = (left, right, *, compare_nodata = true))]
pub fn assert_grid_compatible_py(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    compare_nodata: bool,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let (left, _) = extract_raster_info_source(left)?;
    let (right, _) = extract_raster_info_source(right)?;
    let diagnostics = warp::assert_grid_compatible(&left, &right, compare_nodata);
    let dict = PyDict::new_bound(py);
    dict.set_item("compatible", diagnostics.is_empty())?;
    dict.set_item("diagnostics", warnings_to_py(py, &diagnostics)?)?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "align_raster_grid", signature = (source, target_info, *, resampling = None))]
pub fn align_raster_grid_py(
    source: &Bound<'_, PyAny>,
    target_info: &Bound<'_, PyAny>,
    resampling: Option<&str>,
) -> PyResult<PyObject> {
    align_raster_to_py(source, target_info, resampling)
}

#[pyfunction(name = "align_raster_to", signature = (source, target_info, *, resampling = None))]
pub fn align_raster_to_py(
    source: &Bound<'_, PyAny>,
    target_info: &Bound<'_, PyAny>,
    resampling: Option<&str>,
) -> PyResult<PyObject> {
    let source_arg = extract_raster_source_arg(source)?;
    let (target, _) = extract_raster_info_source(target_info)?;
    let method = warp::ResamplingMethod::parse(resampling)?;
    reject_if!(source_arg.categorical && method != warp::ResamplingMethod::Nearest =>
        GisError::argument_message(
            "categorical_resampling_requires_nearest: categorical rasters require nearest resampling",
        )
        .into());
    let result = align_raster_to(source_arg.path, &target, method)?;
    raster_operation_to_py(source.py(), &result)
}

#[pyfunction(name = "reproject_raster", signature = (source, dst_crs, *, resampling = None, on_transform_error = None))]
pub fn reproject_raster_py(
    source: &Bound<'_, PyAny>,
    dst_crs: &Bound<'_, PyAny>,
    resampling: Option<&str>,
    on_transform_error: Option<&str>,
) -> PyResult<PyObject> {
    let path = extract_path_or_info_path(source)?;
    let dst_crs = extract_required_crs(Some(dst_crs))?;
    let method = warp::ResamplingMethod::parse(resampling)?;
    let policy = warp::TransformErrorPolicy::parse(on_transform_error)?;
    let result = reproject_raster(path, dst_crs, method, policy)?;
    raster_operation_to_py(source.py(), &result)
}

#[pyfunction(name = "web_mercator_bounds")]
pub fn web_mercator_bounds_py(
    bounds: (f64, f64, f64, f64),
    src_crs: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let bounds = crate::gis::affine::validate_bounds_tuple(bounds, true)?;
    let src_crs = extract_required_crs(Some(src_crs))?;
    crate::gis::crs::web_mercator_bounds(bounds, &src_crs)
        .map(|bounds| bounds.tuple())
        .map_err(Into::into)
}

fn projected_grid(
    source: &RasterInfo,
    src_crs: &CrsSpec,
    dst_crs: &CrsSpec,
    resolution: Option<&Bound<'_, PyAny>>,
) -> PyResult<(RasterBounds, u32, u32, AffineTransform)> {
    let source_bounds = crate::gis::affine::raster_bounds(source)?;
    let dst_bounds = crate::gis::crs::transform_bounds(source_bounds, src_crs, dst_crs)?;
    let (width, height) = if let Some(resolution) = resolution {
        match extract_resample_target(resolution)? {
            warp::ResampleTarget::Shape { height, width } => (width, height),
            warp::ResampleTarget::Resolution { x, y } => (
                ((dst_bounds.right - dst_bounds.left) / x).ceil().max(1.0) as u32,
                ((dst_bounds.top - dst_bounds.bottom) / y).ceil().max(1.0) as u32,
            ),
        }
    } else {
        (source.width, source.height)
    };
    let transform = crate::gis::affine::transform_from_bounds(dst_bounds, width, height)?;
    Ok((dst_bounds, width, height, transform))
}

fn set_crs_metadata(dict: &Bound<'_, PyDict>, src: &CrsSpec, dst: &CrsSpec) -> PyResult<()> {
    for (key, spec) in [("src_crs", src), ("dst_crs", dst)] {
        let inspection = crs::inspect_crs_spec(spec, "crs");
        dict.set_item(key, crs_inspection_to_py(dict.py(), &inspection)?)?;
    }
    Ok(())
}

#[pyfunction(name = "calculate_default_transform", signature = (src_info, dst_crs, *, resolution = None))]
pub fn calculate_default_transform_py(
    py: Python<'_>,
    src_info: &Bound<'_, PyAny>,
    dst_crs: &Bound<'_, PyAny>,
    resolution: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let (src_info, _) = extract_raster_info_source(src_info)?;
    let src_crs = crate::gis::crs::require_crs(&src_info)?;
    let dst_crs = extract_required_crs(Some(dst_crs))?;
    let (dst_bounds, width, height, transform) =
        projected_grid(&src_info, &src_crs, &dst_crs, resolution)?;
    let dict = PyDict::new_bound(py);
    dict.set_item("transform", transform.tuple())?;
    dict.set_item("width", width)?;
    dict.set_item("height", height)?;
    dict.set_item("bounds", dst_bounds.tuple())?;
    set_crs_metadata(&dict, &src_crs, &dst_crs)?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "warped_vrt_info", signature = (source, dst_crs, *, resampling = None, resolution = None))]
pub fn warped_vrt_info_py(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    dst_crs: &Bound<'_, PyAny>,
    resampling: Option<&str>,
    resolution: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let method = warp::ResamplingMethod::parse(resampling)?;
    let (source_info, _) = extract_raster_info_source(source)?;
    let src_crs = crate::gis::crs::require_crs(&source_info)?;
    let dst_crs = extract_required_crs(Some(dst_crs))?;
    let (dst_bounds, width, height, transform) =
        projected_grid(&source_info, &src_crs, &dst_crs, resolution)?;
    let mut info = RasterInfo::new(
        source_info.path.clone().into(),
        width,
        height,
        source_info.band_count,
    );
    info.driver = "VRT".to_string();
    info.dtype_per_band = source_info.dtype_per_band.clone();
    info.crs_wkt = dst_crs.wkt.clone();
    info.crs_authority = crate::gis::crs::authority_map(&dst_crs);
    info.transform = Some(transform.tuple());
    info.bounds = Some(dst_bounds.tuple());
    info.resolution = Some(transform.resolution());
    info.nodata_per_band = source_info.nodata_per_band.clone();
    info.height_system = source_info.height_system.clone();
    info.registration = source_info.registration;
    info.is_georeferenced = true;

    let dict = PyDict::new_bound(py);
    dict.set_item("info", raster_info_to_py_dict(py, &info)?)?;
    dict.set_item("driver", "VRT")?;
    dict.set_item("is_virtual", true)?;
    dict.set_item("materialized", false)?;
    dict.set_item("resampling", method.name())?;
    set_crs_metadata(&dict, &src_crs, &dst_crs)?;
    dict.set_item("warnings", warnings_to_py(py, &[])?)?;
    Ok(dict.into_py(py))
}

#[pyfunction(name = "read_raster_window", signature = (path, bounds_or_window, *, boundless = false, masked = false))]
pub fn read_raster_window_py(
    py: Python<'_>,
    path: String,
    bounds_or_window: &Bound<'_, PyAny>,
    boundless: bool,
    masked: bool,
) -> PyResult<PyObject> {
    read_raster_window_impl(py, path, bounds_or_window, boundless, masked)
}

fn parse_read_bands_py(bands: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u16>>> {
    let_or!(Some(bands) = bands.filter(|v| !v.is_none()) => return Ok(None));
    apply_if!(let Ok(band) = bands.extract::<i64>() => return Ok(Some(vec![band_to_u16(band)?])));
    let values = bands.extract::<Vec<i64>>()
        .or_message(GisError::InvalidArgument, "bands must be an int or sequence of ints")?;
    crate::util::map_collect::<_, _, PyResult<Vec<_>>>(values.into_iter(), band_to_u16)
        .map(Some)
}

fn band_to_u16(value: i64) -> PyResult<u16> {
    u16::try_from(value).map_err(|_| {
        GisError::argument_message("bands are 1-based positive integers").into()
    })
}

fn parse_read_window_py(window: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PixelWindow>> {
    let_or!(Some(window) = window.filter(|v| !v.is_none()) => return Ok(None));
    apply_if!(let Ok(values) = window.extract::<(i64, i64, i64, i64)>() =>
        return Ok(Some(pixel_window_from_i64(
            values.0, values.1, values.2, values.3,
        )?)));
    let dict = window.downcast::<PyDict>().or_message(
        GisError::InvalidArgument,
        "window must be (col_off, row_off, width, height) or a dict",
    )?;
    let col_off = read_window_dict_i64(dict, "col_off")?;
    let row_off = read_window_dict_i64(dict, "row_off")?;
    let width = read_window_dict_i64(dict, "width")?;
    let height = read_window_dict_i64(dict, "height")?;
    Ok(Some(pixel_window_from_i64(
        col_off, row_off, width, height,
    )?))
}

fn read_window_dict_i64(dict: &Bound<'_, PyDict>, key: &'static str) -> PyResult<i64> {
    let Some(value) = dict.get_item(key)? else {
        return Err(pyo3::PyErr::from(GisError::InvalidArgument(format!(
            "window dict must include '{key}'"
        ))));
    };
    value.extract::<i64>().map_err(|_| {
        pyo3::PyErr::from(GisError::InvalidArgument(format!(
            "window field '{key}' must be an integer"
        )))
    })
}

fn pixel_window_from_i64(
    col_off: i64,
    row_off: i64,
    width: i64,
    height: i64,
) -> PyResult<PixelWindow> {
    let width = u32::try_from(width)
        .or_message(GisError::InvalidArgument, "window width must be a positive integer")?;
    let height = u32::try_from(height)
        .or_message(GisError::InvalidArgument, "window height must be a positive integer")?;
    Ok(PixelWindow {
        col_off,
        row_off,
        width,
        height,
    })
}

fn looks_like_dataset_path(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    value.contains('\\')
        || value.contains('/')
        || lower.ends_with(".tif")
        || lower.ends_with(".tiff")
        || lower.ends_with(".geotiff")
        || lower.ends_with(".gpkg")
        || lower.ends_with(".geojson")
        || lower.ends_with(".shp")
        || value
            .as_bytes()
            .get(1..3)
            .is_some_and(|slice| slice[0] == b':' && matches!(slice[1], b'\\' | b'/'))
}

pub(crate) fn extract_crs(crs: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CrsSpec>> {
    let_or!(Some(crs) = crs.filter(|v| !v.is_none()) => return Ok(None));
    apply_if! {
        let Ok(value) = crs.extract::<u32>() => return CrsSpec::from_string(format!("EPSG:{value}"))
            .map(Some)
            .map_err(Into::into),
        let Ok(value) = crs.extract::<String>() =>
            return CrsSpec::from_string(value).map(Some).map_err(Into::into),
    }
    let dict = crs
        .downcast::<PyDict>()
        .map_err(|_| GisError::crs_message("crs must be a string, dict, or None"))?;
    if let Some(method) = dict.get_item("method")? {
        use crate::geo::projections::{
            aea::AlbersEqualArea, eqc::Equirectangular, lcc::LambertConformal2Sp, merc::MercatorA,
            stere::PolarStereographicA, tmerc::TransverseMercator, Ellipsoid, ProjectionDefinition,
        };
        let method = method
            .extract::<String>()
            .or_else(|_| method.extract::<u32>().map(|value| value.to_string()))?;
        let number = |key: &str| -> PyResult<f64> {
            dict.get_item(key)?
                .ok_or_else(|| {
                    GisError::InvalidCrs(format!("projection CRS requires {key}")).into()
                })
                .and_then(|v| v.extract())
        };
        let ellipsoid =
            || -> PyResult<Ellipsoid> { Ok(Ellipsoid::new(number("a")?, number("inv_f")?)) };
        let p = match method.as_str() {
            "eqc" | "1028" | "1029" | "planetocentric_eqc" => {
                let projection = Equirectangular {
                    ellipsoid: ellipsoid()?,
                    lat0_deg: number("lat0")?,
                    lon0_deg: number("lon0")?,
                    lat_ts_deg: number("lat_ts")?,
                    false_easting: number("false_easting")?,
                    false_northing: number("false_northing")?,
                };
                if method == "planetocentric_eqc" {
                    ProjectionDefinition::PlanetocentricEquirectangular(projection)
                } else {
                    ProjectionDefinition::Equirectangular(projection)
                }
            }
            "tmerc" | "9807" => ProjectionDefinition::TransverseMercator(TransverseMercator {
                ellipsoid: ellipsoid()?,
                lat0_deg: number("lat0")?,
                lon0_deg: number("lon0")?,
                k0: number("k0")?,
                false_easting: number("false_easting")?,
                false_northing: number("false_northing")?,
            }),
            "lcc_2sp" | "9802" => ProjectionDefinition::LambertConformal2Sp(LambertConformal2Sp {
                ellipsoid: ellipsoid()?,
                lat_f_deg: number("lat0")?,
                lon_f_deg: number("lon0")?,
                lat1_deg: number("lat1")?,
                lat2_deg: number("lat2")?,
                easting_f: number("false_easting")?,
                northing_f: number("false_northing")?,
            }),
            "aea" | "9822" => ProjectionDefinition::AlbersEqualArea(AlbersEqualArea {
                ellipsoid: ellipsoid()?,
                lat_f_deg: number("lat0")?,
                lon_f_deg: number("lon0")?,
                lat1_deg: number("lat1")?,
                lat2_deg: number("lat2")?,
                easting_f: number("false_easting")?,
                northing_f: number("false_northing")?,
            }),
            "stere_a" | "9810" | "planetocentric_stere_a" => {
                let projection = PolarStereographicA {
                    ellipsoid: ellipsoid()?,
                    lat0_deg: number("lat0")?,
                    lon0_deg: number("lon0")?,
                    k0: number("k0")?,
                    false_easting: number("false_easting")?,
                    false_northing: number("false_northing")?,
                };
                if method == "planetocentric_stere_a" {
                    ProjectionDefinition::PlanetocentricPolarStereographicA(projection)
                } else {
                    ProjectionDefinition::PolarStereographicA(projection)
                }
            }
            "merc_a" | "9804" => ProjectionDefinition::MercatorA(MercatorA {
                ellipsoid: ellipsoid()?,
                lon0_deg: number("lon0")?,
                k0: number("k0")?,
                false_easting: number("false_easting")?,
                false_northing: number("false_northing")?,
            }),
            "web_mercator" | "1024" => ProjectionDefinition::WebMercator,
            _ => {
                return Err(GisError::InvalidCrs(format!(
                    "unsupported projection method {method:?}"
                ))
                .into())
            }
        };
        return Ok(Some(CrsSpec::from_projection(p)));
    }
    for (key, _) in dict.iter() {
        let key = key
            .extract::<String>()
            .map_err(|_| GisError::crs_message("CRS dict keys must be strings"))?;
        reject_if!(!matches!(key.as_str(), "name" | "code" | "wkt") =>
            GisError::InvalidCrs(format!(
                "unsupported CRS dict key {key:?}; use name/code or wkt"
            ))
            .into());
    }
    let text = |key: &str| {
        dict.get_item(key)?
            .map(|value| py_value_to_string(&value))
            .transpose()
    };
    let authority = text("name")?;
    let code = text("code")?;
    let wkt = text("wkt")?;
    reject_if!(wkt.is_some()
        && !authority
            .as_deref()
            .is_some_and(|name| name.trim().eq_ignore_ascii_case("IAU")) =>
        GisError::crs_message("CRS dict wkt is only accepted alongside an IAU name/code")
        .into());
    CrsSpec::from_parts(authority, code, wkt)
        .map(Some)
        .map_err(Into::into)
}

pub(crate) fn extract_required_crs(crs: Option<&Bound<'_, PyAny>>) -> PyResult<CrsSpec> {
    extract_crs(crs)?.ok_or_else(|| GisError::missing_crs("CRS argument is required").into())
}

macro_rules! numpy_raster_storage {
    ($($data:ident, $sample:ty, $kind:ident, $name:literal, $bits:literal, $format:literal;)+) => {
        pub(super) fn extract_raster_array(array: &Bound<'_, PyAny>) -> PyResult<RasterArray> {
            let dtype_name = array
                .getattr("dtype")
                .and_then(|dtype| dtype.getattr("name"))
                .and_then(|name| name.extract::<String>())
                .map_err(|_| GisError::UnsupportedDType("expected a NumPy ndarray".to_string()))?;

            match dtype_name.as_str() {
                $($name => extract_typed_array::<$sample>(array)
                    .map(|(data, shape)| RasterArray::new(RasterData::$data(data), &shape))?,)+
                other => {
                    Err(GisError::UnsupportedDType(format!("unsupported NumPy dtype {other:?}")).into())
                }
            }
            .map_err(Into::into)
        }

        pub(super) fn raster_data_to_py(
            py: Python<'_>,
            data: RasterData,
            shape: impl numpy::ndarray::IntoDimension,
        ) -> PyResult<PyObject> {
            match data { $(RasterData::$data(data) => numpy_array(py, data, shape),)+ }
        }
    };
}

types::raster_sample_types!(numpy_raster_storage);

pub(super) fn extract_typed_array<T>(array: &Bound<'_, PyAny>) -> PyResult<(Vec<T>, Vec<usize>)>
where
    T: numpy::Element + Copy,
{
    let array: PyReadonlyArrayDyn<'_, T> = array.extract()?;
    let shape = array.shape().to_vec();
    let data = array.as_array().iter().copied().collect::<Vec<_>>();
    Ok((data, shape))
}

fn extract_creation_options(
    creation_options: Option<&Bound<'_, PyAny>>,
) -> PyResult<HashMap<String, String>> {
    let mut values = HashMap::new();
    let_or!(Some(options) = creation_options => return Ok(values));
    let dict = options
        .downcast::<PyDict>()
        .map_err(|_| GisError::argument_message("creation_options must be a dict"))?;
    for (key, value) in dict.iter() {
        let key = key.extract::<String>()
            .or_message(GisError::InvalidArgument, "creation option keys must be strings")?;
        let value = if value.is_none() {
            String::new()
        } else if let Ok(text) = value.extract::<String>() {
            text
        } else {
            value.str()?.to_str()?.to_string()
        };
        values.insert(key.to_ascii_lowercase(), value);
    }
    Ok(values)
}

fn py_value_to_string(value: &Bound<'_, PyAny>) -> PyResult<String> {
    select_value!(let Ok(text) = value.extract::<String>() =>
        Ok(text); otherwise Ok(value.str()?.to_str()?.to_string()))
}

fn extract_affine_transform(value: &Bound<'_, PyAny>) -> PyResult<AffineTransform> {
    apply_if!(let Ok(transform) = value.extract::<PyRef<'_, AffineTransform>>() =>
        return Ok(*transform));
    let values = value
        .extract::<(f64, f64, f64, f64, f64, f64)>()
        .or_message(GisError::InvalidTransform, "transform must be AffineTransform or 6-tuple")?;
    crate::gis::affine::transform_from_tuple(values).map_err(Into::into)
}

fn assign_crs_to_info(info: &RasterInfo, crs: CrsSpec, overwrite: bool) -> PyResult<RasterInfo> {
    reject_if!((info.crs_wkt.is_some() || info.crs_authority.is_some()) && !overwrite =>
        GisError::CrsAlreadyExists(
            "crs_exists: raster metadata already has CRS; pass overwrite=True to replace it"
                .to_string(),
        )
        .into());
    let mut out = info.clone();
    out.crs_wkt = crs.wkt.clone();
    out.crs_authority = crate::gis::crs::authority_map(&crs);
    out.is_georeferenced = out.transform.is_some();
    out.warnings
        .retain(|warning| warning.code != types::WARNING_MISSING_CRS);
    out.warnings.push(RasterWarning::crs_assignment());
    Ok(out)
}

fn transform_warnings(transform: AffineTransform) -> Vec<RasterWarning> {
    if transform.is_rotated_or_sheared() {
        vec![RasterWarning::rotated_or_sheared()]
    } else {
        Vec::new()
    }
}

pub(super) fn extract_bool_mask(mask: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    return_if!(mask.is_none() => Ok(Vec::new()));
    extract_typed_array::<bool>(mask).map(|(values, _)| values)
}

pub(super) fn validate_mask_len(len: usize, array: &RasterArray) -> PyResult<()> {
    reject_if!(len != array.bands * array.height * array.width =>
        GisError::InvalidShape(format!(
            "mask has {len} values but raster array has {}",
            array.bands * array.height * array.width
        ))
        .into());
    Ok(())
}

fn extract_nodata(
    nodata: Option<&Bound<'_, PyAny>>,
    band_count: usize,
) -> PyResult<Vec<Option<f64>>> {
    let_or!(Some(nodata) = nodata => return Ok(vec![None; band_count]));
    return_if!(nodata.is_none() => Ok(vec![None; band_count]));
    apply_if!(let Ok(value) = nodata.extract::<f64>() => return Ok(vec![Some(value); band_count]));
    if let Ok(values) = nodata.extract::<Vec<Option<f64>>>() {
        reject_if!(values.len() != band_count =>
            GisError::InvalidNodata(format!(
                "nodata length {} does not match band count {band_count}",
                values.len()
            ))
            .into());
        return Ok(values);
    }
    let values = nodata.extract::<Vec<f64>>()
        .or_message(GisError::InvalidNodata, "nodata must be a scalar or per-band list")?;
    reject_if!(values.len() != band_count =>
        GisError::InvalidNodata(format!(
            "nodata length {} does not match band count {band_count}",
            values.len()
        ))
        .into());
    Ok(values.into_iter().map(Some).collect())
}

fn extract_path_or_info_path(value: &Bound<'_, PyAny>) -> PyResult<String> {
    apply_if!(let Ok(info) = value.extract::<PyRef<'_, RasterInfo>>() => return Ok(info.path.clone()));
    value.extract::<String>().map_err(|_| {
        GisError::argument_message("source must be a path or RasterInfo").into()
    })
}

struct RasterSourceArg {
    path: String,
    categorical: bool,
}

fn extract_raster_source_arg(value: &Bound<'_, PyAny>) -> PyResult<RasterSourceArg> {
    apply_if! {
        let Ok(info) = value.extract::<PyRef<'_, RasterInfo>>() => return Ok(RasterSourceArg {
            path: info.path.clone(),
            categorical: false,
        }),
        let Ok(path) = value.extract::<String>() => return Ok(RasterSourceArg {
            path,
            categorical: false,
        }),
    }
    let dict = value.downcast::<PyDict>()
        .or_message(GisError::InvalidArgument, "source must be a path, RasterInfo, or source dict")?;
    let path_value = dict
        .get_item("path")?
        .ok_or_else(|| GisError::argument_message("source dict must include 'path'"))?;
    let path = py_value_to_string(&path_value)?;
    let categorical = supplied_field(dict, "categorical")?.unwrap_or(false);
    Ok(RasterSourceArg { path, categorical })
}

fn extract_raster_info_source(value: &Bound<'_, PyAny>) -> PyResult<(RasterInfo, &'static str)> {
    apply_if!(let Ok(info) = value.extract::<PyRef<'_, RasterInfo>>() =>
        return Ok((info.clone(), "raster")));
    let path = value.extract::<String>()
        .or_message(GisError::InvalidArgument, "source must be a path or RasterInfo")?;
    Ok((read_raster_info(path)?, "path"))
}

fn extract_bounds_arg(value: &Bound<'_, PyAny>) -> PyResult<(RasterBounds, Option<CrsSpec>)> {
    apply_if!(let Ok(values) = value.extract::<(f64, f64, f64, f64)>() =>
        return Ok((
            crate::gis::affine::validate_bounds_tuple(values, false)?,
            None,
        )));
    let dict = value
        .downcast::<PyDict>()
        .map_err(|_| GisError::InvalidBounds("bounds must be a 4-tuple or dict".to_string()))?;
    let bounds_value = dict
        .get_item("bounds")?
        .ok_or_else(|| GisError::InvalidBounds("bounds dict must include 'bounds'".to_string()))?;
    let bounds = bounds_value.extract::<(f64, f64, f64, f64)>()?;
    let crs = dict
        .get_item("crs")?
        .map(|value| extract_required_crs(Some(&value)))
        .transpose()?;
    Ok((
        crate::gis::affine::validate_bounds_tuple(bounds, false)?,
        crs,
    ))
}

fn extract_resample_target(value: &Bound<'_, PyAny>) -> PyResult<warp::ResampleTarget> {
    if let Ok(dict) = value.downcast::<PyDict>() {
        let shape = dict.get_item("shape")?;
        let resolution = dict.get_item("resolution")?;
        reject_if!(shape.is_some() && resolution.is_some() =>
            GisError::argument_message(
                "ambiguous_target: target dict must not include both 'shape' and 'resolution'",
            )
            .into());
        if let Some(shape) = shape {
            let shape = shape.extract::<(u32, u32)>()?;
            return Ok(warp::ResampleTarget::Shape {
                height: shape.0,
                width: shape.1,
            });
        }
        if let Some(resolution) = resolution {
            apply_if!(let Ok(value) = resolution.extract::<f64>() =>
                return Ok(warp::ResampleTarget::Resolution { x: value, y: value }));
            let resolution = resolution.extract::<(f64, f64)>()?;
            return Ok(warp::ResampleTarget::Resolution {
                x: resolution.0,
                y: resolution.1,
            });
        }
        return Err(GisError::argument_message("target dict must include 'shape' or 'resolution'")
        .into());
    }
    if let Ok(tuple) = value.downcast::<PyTuple>() {
        reject_if!(tuple.len() != 2 =>
            GisError::argument_message("shape_or_resolution tuple must contain exactly two values")
            .into());
        let first = tuple.get_item(0)?;
        let second = tuple.get_item(1)?;
        return_if!(first.is_instance_of::<PyFloat>() || second.is_instance_of::<PyFloat>() =>
            Ok(warp::ResampleTarget::Resolution {
                x: first.extract::<f64>()?,
                y: second.extract::<f64>()?,
            }));
        let shape = value.extract::<(u32, u32)>()?;
        return Ok(warp::ResampleTarget::Shape {
            height: shape.0,
            width: shape.1,
        });
    }
    apply_if! {
        let Ok(shape) = value.extract::<(u32, u32)>() => return Ok(warp::ResampleTarget::Shape {
            height: shape.0,
            width: shape.1,
        }),
        let Ok(resolution) = value.extract::<f64>() => return Ok(warp::ResampleTarget::Resolution {
            x: resolution,
            y: resolution,
        }),
    }
    let resolution = value.extract::<(f64, f64)>().or_message(
        GisError::InvalidArgument,
        "shape_or_resolution must be (height, width), a resolution scalar, or a dict",
    )?;
    Ok(warp::ResampleTarget::Resolution {
        x: resolution.0,
        y: resolution.1,
    })
}

fn crs_inspection_to_py(py: Python<'_>, inspection: &crs::CrsInspection) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let dict = PyDict::new_bound(py);
    set_dict_fields!(dict, ref inspection;
        source_kind, missing, wkt, authority, axis_order, axis_order_policy,
    );
    dict.set_item("warnings", warnings_to_py(py, &inspection.warnings)?)?;
    Ok(dict.into_py(py))
}

fn raster_window_to_py(py: Python<'_>, window: &RasterWindow) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let dict = PyDict::new_bound(py);
    dict.set_item(
        "window",
        field_values!(tuple window.window; col_off, row_off, width, height),
    )?;
    dict.set_item("clipped_bounds", window.clipped_bounds.tuple())?;
    dict.set_item("output_transform", window.output_transform.tuple())?;
    dict.set_item("output_shape", window.output_shape)?;
    Ok(dict.into_py(py))
}

fn raster_operation_to_py(
    py: Python<'_>,
    result: &warp::RasterOperationResult,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let dict = PyDict::new_bound(py);
    dict.set_item("array", raster_array_to_py(py, &result.array)?)?;
    dict.set_item("info", raster_info_to_py_dict(py, &result.info)?)?;
    dict.set_item("resampling", result.resampling.clone())?;
    dict.set_item("diagnostics", warnings_to_py(py, &result.diagnostics)?)?;
    Ok(dict.into_py(py))
}

fn read_result_to_py(py: Python<'_>, result: &raster_info::RasterReadResult) -> PyResult<PyObject> {
    use pyo3::{IntoPy, ToPyObject};

    let dict = PyDict::new_bound(py);
    dict.set_item("array", raster_array_to_py(py, &result.array)?)?;
    dict.set_item("info", raster_info_to_py_dict(py, &result.info)?)?;
    dict.set_item(
        "bands",
        PyTuple::new_bound(py, result.bands.iter().map(|band| band.to_object(py))),
    )?;
    dict.set_item(
        "window",
        result
            .window
            .map(|window| (window.col_off, window.row_off, window.width, window.height)),
    )?;
    dict.set_item(
        "window_transform",
        result.window_transform.map(AffineTransform::tuple),
    )?;
    match &result.mask {
        Some(mask) => {
            dict.set_item(
                "mask",
                bool_array_to_py_shape(
                    py,
                    mask.clone(),
                    (result.array.bands, result.array.height, result.array.width),
                )?,
            )?;
            dict.set_item("mask_polarity", "true_valid")?;
        }
        None => {
            dict.set_item("mask", py.None())?;
            dict.set_item("mask_polarity", py.None())?;
        }
    }
    dict.set_item("nodata_per_band", result.nodata_per_band.clone())?;
    dict.set_item("warnings", warnings_to_py(py, &result.warnings)?)?;
    Ok(dict.into_py(py))
}

pub(super) fn raster_array_to_py(py: Python<'_>, array: &RasterArray) -> PyResult<PyObject> {
    raster_data_to_py(
        py,
        array.data.clone(),
        [array.bands, array.height, array.width],
    )
}

pub(super) fn numpy_array<T: numpy::Element>(
    py: Python<'_>,
    data: Vec<T>,
    shape: impl numpy::ndarray::IntoDimension,
) -> PyResult<PyObject> {
    Ok(PyArray1::from_vec_bound(py, data)
        .reshape(shape)?
        .into_py(py))
}

pub(super) fn bool_array_to_py(
    py: Python<'_>,
    mask: Vec<bool>,
    array: &RasterArray,
) -> PyResult<PyObject> {
    bool_array_to_py_shape(py, mask, (array.bands, array.height, array.width))
}

fn bool_array_to_py_shape(
    py: Python<'_>,
    mask: Vec<bool>,
    shape: (usize, usize, usize),
) -> PyResult<PyObject> {
    numpy_array(py, mask, shape)
}

fn read_raster_window_impl(
    py: Python<'_>,
    path: String,
    bounds_or_window: &Bound<'_, PyAny>,
    boundless: bool,
    masked: bool,
) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let loaded = raster_read::decode_raster(std::path::Path::new(&path), masked)?;
    let window = if let Ok(values) = bounds_or_window.extract::<(i64, i64, u32, u32)>() {
        PixelWindow {
            col_off: values.0,
            row_off: values.1,
            width: values.2,
            height: values.3,
        }
    } else {
        let (bounds, bounds_crs) = extract_bounds_arg(bounds_or_window)?;
        if let Some(bounds_crs) = bounds_crs {
            let raster_crs = crate::gis::crs::require_crs(&loaded.info)?;
            reject_if!(!crate::gis::crs::crs_equal(&raster_crs, &bounds_crs) =>
                GisError::crs_mismatch("bounds CRS does not match raster CRS").into());
        }
        crate::gis::affine::window_from_bounds(&loaded.info, bounds, boundless)?.window
    };
    reject_if! {
        window.width == 0 || window.height == 0 => GisError::InvalidBounds(
            "window width and height must be positive".to_string(),
        )
        .into(),
        !boundless
            && (window.col_off < 0
                || window.row_off < 0
                || window.col_off + window.width as i64 > loaded.info.width as i64
                || window.row_off + window.height as i64 > loaded.info.height as i64) =>
            GisError::InvalidBounds(
                "window is outside raster extent; pass boundless=True to allow padding".to_string(),
            )
            .into(),
    }
    let output_transform = crate::gis::affine::window_transform(&loaded.info, window)?;
    let array = raster_info::copy_window(&loaded.array, &loaded.info.nodata_per_band, window)?;
    let info = warp::operation_info(
        &loaded.info,
        window.width,
        window.height,
        Some(output_transform),
        None,
        &array,
    )?;
    let dict = PyDict::new_bound(py);
    dict.set_item("array", raster_array_to_py(py, &array)?)?;
    dict.set_item(
        "window",
        (window.col_off, window.row_off, window.width, window.height),
    )?;
    dict.set_item("window_transform", output_transform.tuple())?;
    dict.set_item("info", raster_info_to_py_dict(py, &info)?)?;
    if masked {
        dict.set_item(
            "mask",
            bool_array_to_py(
                py,
                loaded.selected_validity(&array, &info.nodata_per_band, None, Some(window)),
                &array,
            )?,
        )?;
        dict.set_item("mask_polarity", "true_valid")?;
    } else {
        dict.set_item("mask", py.None())?;
        dict.set_item("mask_polarity", py.None())?;
    }
    Ok(dict.into_py(py))
}

pub(super) fn raster_info_to_py_dict(py: Python<'_>, info: &RasterInfo) -> PyResult<PyObject> {
    use pyo3::IntoPy;

    let dict = PyDict::new_bound(py);
    set_dict_fields!(dict, ref info;
        path, driver, width, height, band_count, dtype_per_band, crs_wkt, crs_authority,
        transform, bounds, resolution, nodata_per_band, block_size, tiling, compression,
        is_georeferenced,
    );
    dict.set_item("registration", info.registration.name())?;
    dict.set_item("height_system", &info.height_system)?;
    dict.set_item("warnings", warnings_to_py(py, &info.warnings)?)?;
    Ok(dict.into_py(py))
}
