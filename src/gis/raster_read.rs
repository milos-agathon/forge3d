//! Full-image raster decoding: the whole-file read path plus the raw
//! uncompressed-strip fallback (with its byte-order conversion helpers) used
//! when the `tiff` crate's `read_image` rejects a file the metadata says we
//! can still assemble.

use crate::core::error::OrError as _;
use std::{fs::File, io::{BufReader, Read, Seek, SeekFrom}, path::Path};

use tiff::{decoder::{Decoder, DecodingResult}, tags::Tag};

use crate::gis::{error::{GisError, GisResult}, raster_info::{read_raster_info, LoadedRaster}};
use crate::gis::{raster_values::deinterleave, raster_write::{RasterArray, RasterData}};
use crate::gis::types::{RasterDType, RasterInfo};

pub(crate) fn read_raster_data(path: impl AsRef<Path>) -> GisResult<LoadedRaster> {
    decode_raster(path.as_ref(), false)
}

pub(crate) fn read_sampling_raster(path: impl AsRef<Path>) -> GisResult<LoadedRaster> {
    let mut loaded = decode_raster(path.as_ref(), true)?;
    apply_if!(let Some(mask) = loaded.explicit_mask.take() =>
        apply_sampling_mask(&mut loaded.array, &loaded.info.nodata_per_band, &mask)?);
    Ok(loaded)
}

pub(crate) struct CategoricalTiff {
    pub values: Vec<i64>,
    pub width: usize,
    pub height: usize,
    pub nodata: Option<i64>,
    pub explicit_mask: Option<Vec<bool>>,
}

pub(crate) fn read_categorical_tiff(path: &Path) -> GisResult<CategoricalTiff> {
    let info = read_raster_info(path)?;
    reject_if!(info.band_count != 1 =>
        GisError::InvalidShape("categorical overlays require one TIFF band".into()));
    let width = info.width as usize;
    let height = info.height as usize;
    let (values, nodata, explicit_mask) = if info.dtype_per_band[0] == "int64" {
        let mut decoder = Decoder::new(BufReader::new(File::open(path)?))?;
        let DecodingResult::I64(values) = decoder.read_image()? else {
            return Err(GisError::raster_message("expected signed 64-bit TIFF samples"));
        };
        let nodata = super::raster_tags::signed64_nodata(&mut decoder)?;
        let mask = super::raster_mask::read_explicit_mask(path, &mut decoder, 1)?;
        (values, nodata, mask)
    } else {
        let loaded = decode_raster(path, true)?;
        let values = match loaded.array.data {
            RasterData::U8(values) => values.into_iter().map(i64::from).collect(),
            RasterData::U16(values) => values.into_iter().map(i64::from).collect(),
            RasterData::I16(values) => values.into_iter().map(i64::from).collect(),
            RasterData::U32(values) => values.into_iter().map(i64::from).collect(),
            RasterData::I32(values) => values.into_iter().map(i64::from).collect(),
            _ => return Err(GisError::UnsupportedDType("categorical overlays require an integer TIFF band".into())),
        };
        let nodata = loaded.info.nodata_per_band[0].and_then(integral_i64_marker);
        (values, nodata, loaded.explicit_mask)
    };
    reject_if!(width.checked_mul(height) != Some(values.len())
        || explicit_mask.as_ref().is_some_and(|mask| mask.len() != values.len()) =>
        GisError::InvalidShape("categorical TIFF shape differs from its samples or mask".into()));
    Ok(CategoricalTiff { values, width, height, nodata, explicit_mask })
}

pub(crate) fn integral_i64_marker(value: f64) -> Option<i64> {
    (value.fract() == 0.0 && (i64::MIN as f64..-(i64::MIN as f64)).contains(&value))
        .then_some(value as i64)
}

// Decode whole images and strip windows with the same sample type table.
// The caller supplies its own diagnostic for an unsupported first chunk.
macro_rules! tiff_samples {
    ($($data:ident, $sample:ty, $kind:ident, $name:literal, $bits:literal, $format:literal;)+) => {
        pub(super) fn decoded_array(
            first: DecodingResult,
            rest: impl Iterator<Item = DecodingResult>,
            shape: [usize; 3],
            unsupported: impl FnOnce() -> GisError,
        ) -> GisResult<RasterArray> {
            let data = match first {
                $(DecodingResult::$data(mut values) => {
                    for chunk in rest {
                        let DecodingResult::$data(more) = chunk else {
                            return Err(GisError::raster_message(
                                "invalid_raster: strips report mixed dtypes",
                            ));
                        };
                        values.extend(more);
                    }
                    RasterData::$data(deinterleave(values, shape[0]))
                },)+
                _ => return Err(unsupported()),
            };
            RasterArray::new(data, &shape)
        }

        #[cfg(any(test, feature = "cog_streaming"))]
        pub(super) fn decoded_samples(chunk: DecodingResult) -> Option<(RasterDType, Vec<f64>)> {
            match chunk {
                $(DecodingResult::$data(values) =>
                    Some((RasterDType::$kind, values.into_iter().map(f64::from).collect())),)+
                _ => None,
            }
        }
    };
}

super::types::raster_sample_types!(tiff_samples);

pub(crate) fn decode_raster(path: &Path, with_mask: bool) -> GisResult<LoadedRaster> {
    let info = read_raster_info(path)?;
    let file = File::open(path)?;
    let mut decoder = Decoder::new(BufReader::new(file))?;
    let image = match decoder.read_image() {
        Ok(image) => image,
        Err(err) => read_uncompressed_strips(path, &info).map_err(|_| GisError::from(err))?,
    };
    let bands = info.band_count as usize;
    let shape = [bands, info.height as usize, info.width as usize];
    let array = decoded_array(image, std::iter::empty(), shape, || {
        GisError::UnsupportedDType("unsupported TIFF dtype for raster operation".to_string())
    })?;
    let explicit_mask = select_value!(with_mask =>
        super::raster_mask::read_explicit_mask(path, &mut decoder, bands)?; otherwise None);
    Ok(LoadedRaster { array, info, explicit_mask })
}

fn apply_sampling_mask(
    array: &mut RasterArray,
    nodata: &[Option<f64>],
    mask: &[bool],
) -> GisResult<()> {
    return_if!(mask.iter().all(|v| *v) => Ok(()));
    let dtype = array.dtype();
    let output_type = if dtype.is_float()
        || nodata
            .iter()
            .all(|m| m.is_some_and(|v| dtype.nodata_fits(v)))
    {
        dtype
    } else {
        RasterDType::Float64
    };
    let plane = array.width * array.height;
    let mut values = super::raster_values::raster_to_f64(array);
    for (band, samples) in values.chunks_exact_mut(plane).enumerate() {
        let covered = super::raster_values::mask_plane(mask, band, plane);
        let fill = nodata[band].unwrap_or(f64::NAN);
        for (value, valid) in samples.iter_mut().zip(covered) {
            apply_if!(!valid => *value = fill)
        }
    }
    *array = super::raster_values::f64_to_raster_data(
        output_type,
        values,
        array.bands,
        array.height,
        array.width,
    )?;
    Ok(())
}

fn read_uncompressed_strips(path: &Path, info: &RasterInfo) -> GisResult<DecodingResult> {
    if info.tiling.as_deref() != Some("striped") || info.compression.as_deref() != Some("NONE") {
        return Err(GisError::raster_message(
            "raw strip fallback only supports uncompressed striped TIFFs",
        ));
    }
    let dtype = dtype_name_to_dtype(
        info.dtype_per_band.first()
            .or_message(GisError::InvalidRaster, "raster has no dtype metadata")?,
    )?;
    reject_if! {
        info
            .dtype_per_band
            .iter()
            .any(|name| dtype_name_to_dtype(name).ok() != Some(dtype)) =>
            GisError::UnsupportedDType("mixed per-band TIFF dtypes are not supported".to_string()),
    }

    let mut decoder = Decoder::new(BufReader::new(File::open(path)?))?;
    let planar_config = decoder
        .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)?
        .unwrap_or(1);
    reject_if!(planar_config != 1 =>
        GisError::raster_message("raw strip fallback only supports chunky planar configuration"));
    let offsets = decoder
        .find_tag_unsigned_vec::<u64>(Tag::StripOffsets)?
        .ok_or_else(|| GisError::raster_message("TIFF StripOffsets tag is missing"))?;
    let byte_counts = decoder
        .find_tag_unsigned_vec::<u64>(Tag::StripByteCounts)?
        .or_message(GisError::InvalidRaster, "TIFF StripByteCounts tag is missing")?;
    reject_if!(offsets.len() != byte_counts.len() =>
        GisError::raster_message("TIFF strip offset/count metadata length mismatch"));

    let (bits_per_sample, _) = dtype.tiff_tags();
    let expected_bytes = (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|value| value.checked_mul(info.band_count as usize))
        .and_then(|value| value.checked_mul(usize::from(bits_per_sample / 8)))
        .ok_or_else(|| GisError::raster_message("raster byte size is too large"))?;
    let little_endian = read_tiff_little_endian(path)?;
    let mut file = File::open(path)?;
    let mut bytes = Vec::with_capacity(expected_bytes);
    for (offset, byte_count) in offsets.into_iter().zip(byte_counts) {
        let byte_count = usize::try_from(byte_count)
            .or_message(GisError::InvalidRaster, "TIFF strip byte count exceeds usize range")?;
        let start_len = bytes.len();
        bytes.resize(start_len + byte_count, 0);
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes[start_len..])?;
    }
    reject_if!(bytes.len() != expected_bytes =>
        GisError::InvalidRaster(format!(
            "TIFF strip data has {} bytes, expected {expected_bytes}",
            bytes.len()
        )));

    macro_rules! samples {
        ($ty:ty) => {
            bytes_to_array(&bytes, |chunk| {
                if little_endian {
                    <$ty>::from_le_bytes(chunk)
                } else {
                    <$ty>::from_be_bytes(chunk)
                }
            })?
        };
    }
    Ok(match dtype {
        RasterDType::UInt8 => DecodingResult::U8(bytes),
        RasterDType::Int16 => DecodingResult::I16(samples!(i16)),
        RasterDType::UInt16 => DecodingResult::U16(samples!(u16)),
        RasterDType::Int32 => DecodingResult::I32(samples!(i32)),
        RasterDType::UInt32 => DecodingResult::U32(samples!(u32)),
        RasterDType::Float32 => DecodingResult::F32(samples!(f32)),
        RasterDType::Float64 => DecodingResult::F64(samples!(f64)),
    })
}

fn dtype_name_to_dtype(name: &str) -> GisResult<RasterDType> {
    RasterDType::from_name(name)
        .ok_or_else(|| GisError::UnsupportedDType(format!("unsupported TIFF dtype {name:?}")))
}

fn read_tiff_little_endian(path: &Path) -> GisResult<bool> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 2];
    file.read_exact(&mut header)?;
    match &header {
        b"II" => Ok(true),
        b"MM" => Ok(false),
        _ => Err(GisError::raster_message("TIFF byte order marker is invalid")),
    }
}

fn bytes_to_array<const N: usize, T>(
    bytes: &[u8],
    convert: impl Fn([u8; N]) -> T,
) -> GisResult<Vec<T>> {
    reject_if!(!bytes.chunks_exact(N).remainder().is_empty() =>
        GisError::raster_message("TIFF strip byte count is not aligned to sample size"));
    Ok(crate::util::map_collect(bytes.chunks_exact(N), |chunk| {
        let mut array = [0u8; N];
        array.copy_from_slice(chunk);
        convert(array)
    }))
}
