//! Pixel-value utilities shared by the raster readers, warp, rasterize, and
//! thematic paths: band-first f64 round-trips, window copies, validity masks,
//! and chunky-to-planar deinterleaving.

use crate::gis::{affine::PixelWindow, error::{GisError, GisResult}, types::RasterDType};
use crate::gis::raster_write::{RasterArray, RasterData};

/// Expand a spatial mask across bands, retaining an already band-shaped mask.
pub(super) fn expand_mask(
    mask: Vec<bool>,
    shape: &[usize],
    array: &RasterArray,
    broadcast_single_band: bool,
) -> Option<Vec<bool>> {
    let pixels = array.width * array.height;
    if shape == [array.height, array.width]
        || (broadcast_single_band && shape == [1, array.height, array.width])
    {
        let mut out = Vec::with_capacity(array.bands * pixels);
        for _ in 0..array.bands {
            out.extend(mask.iter().copied());
        }
        Some(out)
    } else if shape == [array.bands, array.height, array.width] {
        Some(mask)
    } else {
        None
    }
}

pub(crate) fn copy_window(
    source: &RasterArray,
    nodata: &[Option<f64>],
    window: PixelWindow,
) -> GisResult<RasterArray> {
    let source_values = raster_to_f64(source);
    let out_width = window.width as usize;
    let out_height = window.height as usize;
    let mut out = vec![0.0; source.bands * out_width * out_height];
    for band in 0..source.bands {
        let fill = nodata.get(band).copied().flatten().unwrap_or(0.0);
        for (out_row, out_col) in crate::util::grid_indices(0..out_height, 0..out_width) {
            let src_col = window.col_off + out_col as i64;
            let src_row = window.row_off + out_row as i64;
            let out_index = band * out_width * out_height + out_row * out_width + out_col;
            out[out_index] = if src_col >= 0
                && src_row >= 0
                && src_col < source.width as i64
                && src_row < source.height as i64
            {
                source_values[band * source.width * source.height
                    + src_row as usize * source.width
                    + src_col as usize]
            } else {
                fill
            };
        }
    }
    f64_to_raster_data(source.dtype(), out, source.bands, out_height, out_width)
}

pub(super) fn validate_nodata_for_dtype(dtype: RasterDType, value: f64) -> GisResult<()> {
    result_if!(
        dtype.nodata_fits(value) => (),
        GisError::InvalidNodata(format!(
            "invalid_nodata: nodata value {value} does not fit {}",
            dtype.name()
        )),
    )
}

pub(super) fn check_nodata_len(values: &[Option<f64>], bands: usize) -> GisResult<()> {
    result_if!(
        values.len() == bands => (),
        GisError::InvalidNodata(format!(
            "invalid_nodata: nodata length {} does not match band count {bands}",
            values.len()
        )),
    )
}

pub(super) fn normalize_empty_nodata(
    values: Vec<Option<f64>>,
    bands: usize,
) -> GisResult<Vec<Option<f64>>> {
    return_if!(values.is_empty() => Ok(vec![None; bands]));
    check_nodata_len(&values, bands)?;
    Ok(values)
}

pub(super) fn nodata_values_differ(values: &[Option<f64>]) -> bool {
    values.first().is_some_and(|first| {
        values
            .iter()
            .skip(1)
            .any(|value| !nodata_eq(*first, *value))
    })
}

pub(super) fn nodata_eq(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left == right || (left.is_nan() && right.is_nan()),
        (None, None) => true,
        _ => false,
    }
}

/// A file may store one validity plane for the dataset or one for each band.
pub(crate) fn mask_plane(mask: &[bool], band: usize, pixels: usize) -> &[bool] {
    let start = select_value!(mask.len() == pixels => 0; otherwise band * pixels);
    &mask[start..start + pixels]
}

pub(crate) fn valid_mask(
    array: &RasterArray,
    nodata: &[Option<f64>],
    explicit_mask: Option<&[bool]>,
) -> Vec<bool> {
    let pixels = array.height * array.width;
    valid_mask_where(array, nodata, |band, pixel| {
        explicit_mask.is_none_or(|mask| mask_plane(mask, band, pixels)[pixel])
    })
}

pub(crate) fn valid_mask_where(
    array: &RasterArray,
    nodata: &[Option<f64>],
    covered: impl Fn(usize, usize) -> bool,
) -> Vec<bool> {
    let values = raster_to_f64(array);
    let pixels = array.height * array.width;
    let mut mask = Vec::with_capacity(values.len());
    for band in 0..array.bands {
        let nodata = nodata.get(band).copied().flatten();
        for pixel in 0..pixels {
            let index = band * pixels + pixel;
            let value = values[index];
            mask.push(covered(band, pixel) && sample_valid(value, nodata, array.dtype()));
        }
    }
    mask
}

pub(crate) fn raster_to_f64(array: &RasterArray) -> Vec<f64> {
    array.data.to_f64()
}

pub(crate) fn f64_to_raster_data(
    dtype: RasterDType,
    values: Vec<f64>,
    bands: usize,
    height: usize,
    width: usize,
) -> GisResult<RasterArray> {
    let shape = [bands, height, width];
    let data = match dtype {
        RasterDType::UInt8 => RasterData::U8(
            values
                .iter()
                .map(|&value| value.round().clamp(0.0, u8::MAX as f64) as u8)
                .collect(),
        ),
        RasterDType::Int16 => RasterData::I16(
            values
                .iter()
                .map(|&value| value.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16)
                .collect(),
        ),
        RasterDType::UInt16 => RasterData::U16(
            values
                .iter()
                .map(|&value| value.round().clamp(0.0, u16::MAX as f64) as u16)
                .collect(),
        ),
        RasterDType::Int32 => RasterData::I32(
            values
                .iter()
                .map(|&value| value.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32)
                .collect(),
        ),
        RasterDType::UInt32 => RasterData::U32(
            values
                .iter()
                .map(|&value| value.round().clamp(0.0, u32::MAX as f64) as u32)
                .collect(),
        ),
        RasterDType::Float32 => RasterData::F32(values.iter().map(|&value| value as f32).collect()),
        RasterDType::Float64 => RasterData::F64(values),
    };
    RasterArray::new(data, &shape)
}

pub(crate) fn sample_valid(value: f64, nodata: Option<f64>, dtype: RasterDType) -> bool {
    let marker = nodata.map(|v| {
        if dtype == RasterDType::Float32 {
            f64::from(v as f32)
        } else {
            v
        }
    });
    value.is_finite() && marker != Some(value)
}

pub(crate) fn deinterleave<T: Copy>(data: Vec<T>, bands: usize) -> Vec<T> {
    return_if!(bands <= 1 => data);
    let pixels = data.len() / bands;
    let mut out = Vec::with_capacity(data.len());
    for band in 0..bands {
        push_each! { out, for pixel in 0..pixels => data[pixel * bands + band] }
    }
    out
}
