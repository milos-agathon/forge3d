#[cfg(feature = "extension-module")]
pub use py::{classify_raster_py, normalize_raster_py};

#[cfg(feature = "extension-module")]
mod py {
    use pyo3::prelude::*;
    use pyo3::{types::{PyAny, PyDict, PyDictMethods, PyList}, IntoPy};

    use crate::gis::error::GisError;
    use crate::gis::py_json::{
        array_info, band_dtypes, band_nodata, memory_raster_info, optional_field, parse_nodata,
    };
    use crate::gis::raster_info::{self, LoadedRaster as RasterSource};
    use crate::gis::raster_values::{normalize_empty_nodata, validate_nodata_for_dtype};
    use crate::gis::{raster_read::decode_raster, raster_write::{RasterArray, RasterData}};
    use crate::gis::rasterize::{parse_raster_dtype, source_info_for_output};
    use crate::gis::types::{RasterDType, RasterInfo, RasterWarning};

    const EMPTY_RASTER: &str = "empty_raster";
    const UNSUPPORTED_OPTION: &str = "unsupported_option";

    struct Stats {
        valid: Vec<bool>,
        values: Vec<f64>,
        valid_count: usize,
        nodata_count: usize,
        min: f64,
        max: f64,
        mean: f64,
        std: f64,
    }

    #[pyfunction(
        name = "normalize_raster",
        signature = (source, *, method = "minmax", valid_mask = None, nodata = None, clip = None)
    )]
    pub fn normalize_raster_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        method: &str,
        valid_mask: Option<&Bound<'_, PyAny>>,
        nodata: Option<&Bound<'_, PyAny>>,
        clip: Option<(f64, f64)>,
    ) -> PyResult<PyObject> {
        reject_if!(method != "minmax" =>
            GisError::InvalidArgument(format!(
                "{UNSUPPORTED_OPTION}: normalize_raster supports only method='minmax'"
            ))
            .into());
        let clip = validate_clip(clip)?;
        let source = raster_source_from_py(source)?;
        let nodata = nodata_or_source(nodata, &source)?;
        let mask = valid_mask_from_py(valid_mask, &source.array)?;
        let stats = stats(&source, &nodata, mask.as_deref(), clip)?;

        let mut out = Vec::with_capacity(stats.values.len());
        let span = stats.max - stats.min;
        for (index, value) in stats.values.iter().enumerate() {
            if stats.valid[index] {
                out.push(if span == 0.0 {
                    0.0
                } else {
                    ((value - stats.min) / span) as f32
                });
            } else {
                out.push(f32::NAN);
            }
        }
        let array = RasterArray::new(
            RasterData::F32(out),
            &[source.array.bands, source.array.height, source.array.width],
        )?;
        let info = source_info_for_output(&source.info, &array, vec![Some(f64::NAN); array.bands]);
        result_to_py(py, &array, &info, "minmax", &stats, None)
    }

    #[pyfunction(
        name = "classify_raster",
        signature = (source, *, bins = None, labels = None, right = false, valid_mask = None, nodata = None, dtype = "uint16")
    )]
    pub fn classify_raster_py(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        bins: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
        right: bool,
        valid_mask: Option<&Bound<'_, PyAny>>,
        nodata: Option<&Bound<'_, PyAny>>,
        dtype: &str,
    ) -> PyResult<PyObject> {
        let bins = parse_bins(bins)?;
        let labels = parse_labels(labels, bins.len() + 1)?;
        let dtype = parse_class_dtype(dtype, bins.len() + 1)?;
        let source = raster_source_from_py(source)?;
        let nodata = nodata_or_source(nodata, &source)?;
        let mask = valid_mask_from_py(valid_mask, &source.array)?;
        let stats = stats(&source, &nodata, mask.as_deref(), None)?;

        let mut counts = vec![0usize; bins.len() + 2];
        let ids = crate::util::map_vec(stats.values.iter().enumerate(), |(index, value)| {
            let id = select_value!(stats.valid[index] =>
                digitize(*value, &bins, right) + 1; otherwise 0);
            counts[id] += 1;
            id as u32
        });
        let array = class_array(
            dtype,
            ids,
            source.array.bands,
            source.array.height,
            source.array.width,
        )?;
        let info = source_info_for_output(&source.info, &array, vec![Some(0.0); array.bands]);
        let table = class_table_py(py, &bins, &labels, right, &counts)?;
        result_to_py(py, &array, &info, "explicit_bins", &stats, Some(table))
    }

    fn validate_clip(clip: Option<(f64, f64)>) -> PyResult<Option<(f64, f64)>> {
        match clip {
            Some((lo, hi)) if lo.is_finite() && hi.is_finite() && lo < hi => Ok(Some((lo, hi))),
            Some(_) => Err(GisError::invalid_argument(
                "clip must be finite and ordered as (min, max)",
            )
            .into()),
            None => Ok(None),
        }
    }

    fn raster_source_from_py(value: &Bound<'_, PyAny>) -> PyResult<RasterSource> {
        apply_if!(let Ok(path) = value.extract::<String>() =>
            return Ok(decode_raster(std::path::Path::new(&path), true)?));
        if let Ok(info) = value.extract::<PyRef<'_, RasterInfo>>() {
            reject_if!(info.path.is_empty() =>
                GisError::invalid_argument("RasterInfo source must include a path").into());
            return Ok(decode_raster(std::path::Path::new(&info.path), true)?);
        }
        if let Ok(dict) = value.downcast::<PyDict>() {
            let Some(array_value) = dict.get_item("array")? else {
                return Err(GisError::invalid_argument("source dict must include array").into());
            };
            let array = extract_source_array(&array_value)?;
            let info = array_info(dict, &array, info_from_dict)?;
            validate_info_shape(&info, &array)?;
            let explicit_mask = valid_mask_from_py(dict.get_item("mask")?.as_ref(), &array)?;
            return Ok(RasterSource {
                array,
                info,
                explicit_mask,
            });
        }
        let array = extract_source_array(value)?;
        let info = array.in_memory_info();
        Ok(RasterSource {
            array,
            info,
            explicit_mask: None,
        })
    }

    fn extract_source_array(value: &Bound<'_, PyAny>) -> PyResult<RasterArray> {
        let dtype_name = value
            .getattr("dtype")
            .and_then(|dtype| dtype.getattr("name"))
            .and_then(|name| name.extract::<String>())
            .map_err(|_| GisError::unsupported_dtype("source must be a supported NumPy ndarray"))?;
        match dtype_name.as_str() {
            "uint8" | "int16" | "uint16" | "int32" | "uint32" | "float32" | "float64" => {
                super::super::extract_raster_array(value)
            }
            other => Err(GisError::unsupported_dtype(format_args!(
                "unsupported source dtype {other:?}"
            ))
            .into()),
        }
    }

    fn info_from_dict(dict: &Bound<'_, PyDict>, width: u32, height: u32) -> PyResult<RasterInfo> {
        let band_count = optional_field(dict, "band_count")?.unwrap_or(1);
        let mut info = memory_raster_info(dict, width, height, band_count)?;
        info.dtype_per_band = band_dtypes(dict, band_count, "uint8")?;
        info.nodata_per_band = band_nodata(dict, band_count)?;
        info.crs_wkt = optional_field(dict, "crs_wkt")?;
        info.crs_authority = optional_field(dict, "crs_authority")?;
        info.transform = optional_field(dict, "transform")?;
        info.registration = crate::gis::types::PixelRegistration::from_py_dict(dict)?;
        info.bounds = optional_field(dict, "bounds")?;
        info.resolution = optional_field(dict, "resolution")?;
        info.warnings = warnings_from_py(dict.get_item("warnings")?)?;
        info.is_georeferenced =
            info.transform.is_some() && (info.crs_wkt.is_some() || info.crs_authority.is_some());
        Ok(info)
    }

    fn validate_info_shape(info: &RasterInfo, array: &RasterArray) -> PyResult<()> {
        reject_if!(info.width as usize != array.width
            || info.height as usize != array.height
            || info.band_count as usize != array.bands => GisError::shape_mismatch(format_args!(
            "source info shape ({}, {}, {}) does not match array shape ({}, {}, {})",
            info.band_count, info.height, info.width, array.bands, array.height, array.width
        ))
        .into());
        Ok(())
    }

    fn nodata_or_source(
        value: Option<&Bound<'_, PyAny>>,
        source: &RasterSource,
    ) -> PyResult<Vec<Option<f64>>> {
        let values = match value {
            Some(value) if !value.is_none() => parse_nodata(value, source.array.bands)?,
            _ => source.info.nodata_per_band.clone(),
        };
        let nodata = normalize_empty_nodata(values, source.array.bands)?;
        try_each!(item in nodata.iter().flatten() =>
            validate_nodata_for_dtype(source.array.dtype(), *item));
        Ok(nodata)
    }

    fn valid_mask_from_py(
        value: Option<&Bound<'_, PyAny>>,
        array: &RasterArray,
    ) -> PyResult<Option<Vec<bool>>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(None));
        let (mask, shape) = super::super::extract_typed_array::<bool>(value)?;
        super::super::raster_values::expand_mask(mask, &shape, array, false)
            .map(Some)
            .ok_or_else(|| {
                GisError::shape_mismatch(format_args!(
                    "valid_mask shape {:?} is not compatible with raster shape ({}, {}, {})",
                    shape, array.bands, array.height, array.width
                ))
                .into()
            })
    }

    fn stats(
        source: &RasterSource,
        nodata: &[Option<f64>],
        explicit_mask: Option<&[bool]>,
        clip: Option<(f64, f64)>,
    ) -> PyResult<Stats> {
        let array = &source.array;
        let mut values = raster_info::raster_to_f64(array);
        let pixels = array.height * array.width;
        let mut valid = vec![false; values.len()];
        let mut observed = Vec::new();
        for band in 0..array.bands {
            let nodata = nodata.get(band).copied().flatten();
            let covered = source
                .explicit_mask
                .as_deref()
                .map(|mask| crate::gis::raster_values::mask_plane(mask, band, pixels));
            for pixel in 0..pixels {
                let index = band * pixels + pixel;
                let is_valid = covered.is_none_or(|mask| mask[pixel])
                    && explicit_mask.is_none_or(|mask| mask[index])
                    && crate::gis::raster_values::sample_valid(
                        values[index],
                        nodata,
                        array.dtype(),
                    );
                if is_valid {
                    apply_if!(let Some((lo, hi)) = clip =>
                        values[index] = values[index].clamp(lo, hi));
                    valid[index] = true;
                    observed.push(values[index]);
                }
            }
        }
        reject_if!(observed.is_empty() =>
            GisError::InvalidArgument(format!("{EMPTY_RASTER}: no valid raster cells remain")).into());
        let valid_count = observed.len();
        let nodata_count = values.len() - valid_count;
        let min = observed.iter().copied().fold(f64::INFINITY, f64::min);
        let max = observed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = observed.iter().sum::<f64>() / valid_count as f64;
        let variance = observed
            .iter()
            .map(|value| {
                let delta = value - mean;
                delta * delta
            })
            .sum::<f64>()
            / valid_count as f64;
        Ok(Stats {
            valid,
            values,
            valid_count,
            nodata_count,
            min,
            max,
            mean,
            std: variance.sqrt(),
        })
    }

    fn parse_bins(value: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<f64>> {
        let_or!(Some(value) = value => return Err(invalid_bins()));
        reject_if!(value.is_none() => invalid_bins());
        let bins = if let Ok(values) = value.extract::<Vec<f64>>() {
            values
        } else if let Ok((values, shape)) = super::super::extract_typed_array::<f64>(value) {
            reject_if!(shape.len() != 1 => invalid_bins());
            values
        } else {
            return Err(invalid_bins());
        };
        reject_if! {
            bins.is_empty()
                || bins.iter().any(|value| !value.is_finite())
                || bins.windows(2).any(|pair| pair[0] >= pair[1]) => invalid_bins(),
        }
        Ok(bins)
    }

    fn invalid_bins() -> PyErr {
        GisError::invalid_argument("bins must be a finite strictly increasing sequence").into()
    }

    fn parse_labels(value: Option<&Bound<'_, PyAny>>, expected: usize) -> PyResult<Vec<String>> {
        let labels = match value {
            Some(value) if !value.is_none() => value
                .extract::<Vec<String>>()
                .map_err(|_| GisError::invalid_argument("labels must be a sequence of strings"))?,
            _ => crate::util::map_collect(1..=expected, |class_id| format!("class_{class_id}")),
        };
        reject_if!(labels.len() != expected =>
            GisError::invalid_argument(format_args!(
                "labels length {} does not match class count {expected}",
                labels.len()
            ))
            .into());
        Ok(labels)
    }

    fn parse_class_dtype(value: &str, max_class_id: usize) -> PyResult<RasterDType> {
        let dtype = parse_raster_dtype(value)
            .ok()
            .filter(|dtype| !dtype.is_float())
            .ok_or_else(|| {
                GisError::unsupported_dtype(
                    "classify_raster dtype must be uint8, uint16, int16, uint32, or int32",
                )
            })?;
        reject_if!(!dtype.nodata_fits(max_class_id as f64) =>
            GisError::unsupported_dtype(format_args!(
                "dtype {} cannot store class id {max_class_id}",
                dtype.name()
            ))
            .into());
        Ok(dtype)
    }

    fn digitize(value: f64, bins: &[f64], right: bool) -> usize {
        if right {
            bins.iter().take_while(|&&bin| value > bin).count()
        } else {
            bins.iter().take_while(|&&bin| value >= bin).count()
        }
    }

    fn class_array(
        dtype: RasterDType,
        ids: Vec<u32>,
        bands: usize,
        height: usize,
        width: usize,
    ) -> PyResult<RasterArray> {
        let shape = [bands, height, width];
        let data = match dtype {
            RasterDType::UInt8 => RasterData::U8(ids.into_iter().map(|id| id as u8).collect()),
            RasterDType::UInt16 => RasterData::U16(ids.into_iter().map(|id| id as u16).collect()),
            RasterDType::Int16 => RasterData::I16(ids.into_iter().map(|id| id as i16).collect()),
            RasterDType::UInt32 => RasterData::U32(ids),
            RasterDType::Int32 => RasterData::I32(ids.into_iter().map(|id| id as i32).collect()),
            RasterDType::Float32 | RasterDType::Float64 => unreachable!(),
        };
        RasterArray::new(data, &shape).map_err(Into::into)
    }

    fn result_to_py(
        py: Python<'_>,
        array: &RasterArray,
        info: &RasterInfo,
        method: &str,
        stats: &Stats,
        class_table: Option<PyObject>,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("array", super::super::raster_array_to_py(py, array)?)?;
        dict.set_item("info", super::super::raster_info_to_py_dict(py, info)?)?;
        dict.set_item("method", method)?;
        set_dict_fields!(dict, stats; valid_count, nodata_count, min, max, mean, std);
        match class_table {
            Some(table) => dict.set_item("class_table", table)?,
            None => dict.set_item("class_table", py.None())?,
        }
        dict.set_item(
            "warnings",
            super::super::warnings_to_py(py, &info.warnings)?,
        )?;
        Ok(dict.into_py(py))
    }

    fn class_table_py(
        py: Python<'_>,
        bins: &[f64],
        labels: &[String],
        right: bool,
        counts: &[usize],
    ) -> PyResult<PyObject> {
        let mut rows = Vec::with_capacity(labels.len() + 1);
        rows.push(class_row_py(
            py, 0, "nodata", None, None, false, counts[0], true,
        )?);
        for class_id in 1..=labels.len() {
            let left = option_if!(unless class_id == 1 => bins[class_id - 2]);
            let right_bound = bins.get(class_id - 1).copied();
            rows.push(class_row_py(
                py,
                class_id,
                &labels[class_id - 1],
                left,
                right_bound,
                right,
                counts[class_id],
                false,
            )?);
        }
        Ok(PyList::new_bound(py, rows).into_py(py))
    }

    fn class_row_py(
        py: Python<'_>,
        class_id: usize,
        label: &str,
        left: Option<f64>,
        right: Option<f64>,
        right_inclusive: bool,
        count: usize,
        nodata: bool,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict; class_id, label, left, right, right_inclusive, count, nodata);
        Ok(dict.into_py(py))
    }

    fn warnings_from_py(value: Option<Bound<'_, PyAny>>) -> PyResult<Vec<RasterWarning>> {
        let_or!(Some(value) = value.filter(|v| !v.is_none()) => return Ok(Vec::new()));
        let_or!(Ok(list) = value.downcast::<PyList>() => return Ok(Vec::new()));
        let mut warnings = Vec::with_capacity(list.len());
        for item in list.iter() {
            let_or! {
                Ok(dict) = item.downcast::<PyDict>() => continue,
                Some(code) = optional_field(dict, "code")? => continue,
            }
            warnings.push(RasterWarning {
                code,
                message: optional_field(dict, "message")?.unwrap_or_default(),
                field: optional_field(dict, "field")?,
            });
        }
        Ok(warnings)
    }
}
