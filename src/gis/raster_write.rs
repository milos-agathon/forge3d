use crate::core::error::OrError as _;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use tiff::{encoder::{colortype, DirectoryEncoder, TiffEncoder, TiffKind, TiffValue}, tags::Tag};
use tiff::encoder::compression::{Compression, Deflate, Lzw, Packbits, Uncompressed};

use crate::gis::{crs::{looks_like_wkt, validate_wkt_structure}, error::{GisError, GisResult}};
use crate::gis::{raster_info::read_raster_info, raster_tags::FORGE3D_NODATA_PREFIX};
use crate::gis::affine::transform_from_tuple;
use crate::gis::types::{raster_sample_types, AffineTransform, RasterDType, RasterInfo};

/// Private TIFF ASCII tag (32768–65535 range) carrying the MENSURA vertical
/// datum, so `height_system` survives a GeoTIFF write→read round trip.
pub(crate) const FORGE3D_HEIGHT_SYSTEM_TAG: u16 = 65001;

macro_rules! raster_data {
    ($($data:ident, $sample:ty, $kind:ident, $name:literal, $bits:literal, $format:literal;)+) => {
        #[derive(Debug, Clone)]
        pub enum RasterData {
            $($data(Vec<$sample>),)+
        }

        impl RasterData {
            pub fn dtype(&self) -> RasterDType {
                match self { $(Self::$data(_) => RasterDType::$kind,)+ }
            }

            pub(super) fn to_f64(&self) -> Vec<f64> {
                match self {
                    $(Self::$data(values) => values.iter().copied().map(f64::from).collect(),)+
                }
            }

            fn len(&self) -> usize {
                match self { $(Self::$data(values) => values.len(),)+ }
            }

            #[cfg(feature = "extension-module")]
            pub(super) fn empty(dtype: RasterDType) -> Self {
                match dtype { $(RasterDType::$kind => Self::$data(Vec::new()),)+ }
            }
        }
    };
}

raster_sample_types!(raster_data);

#[derive(Debug, Clone)]
pub struct RasterArray {
    pub data: RasterData,
    pub bands: usize,
    pub height: usize,
    pub width: usize,
}

impl RasterArray {
    #[cfg(feature = "extension-module")]
    pub(super) fn in_memory_info(&self) -> RasterInfo {
        let mut info = RasterInfo::new(
            "".into(),
            self.width as u32,
            self.height as u32,
            self.bands as u16,
        );
        info.driver = "memory".to_string();
        info.dtype_per_band = vec![self.dtype().name().to_string(); self.bands];
        info.nodata_per_band = vec![None; self.bands];
        info
    }

    pub fn new(data: RasterData, shape: &[usize]) -> GisResult<Self> {
        let (bands, height, width) = validate_shape(shape)?;
        let expected_len = bands
            .checked_mul(height)
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| GisError::InvalidShape("array shape is too large".to_string()))?;
        let actual_len = data.len();
        reject_if!(actual_len != expected_len =>
            GisError::InvalidShape(format!(
                "array length {actual_len} does not match shape {shape:?}"
            )));
        Ok(Self {
            data,
            bands,
            height,
            width,
        })
    }

    pub fn dtype(&self) -> RasterDType {
        self.data.dtype()
    }
}

#[derive(Debug, Clone)]
pub struct WriteRasterOptions {
    pub crs: Option<CrsSpec>,
    pub transform: Option<AffineTransform>,
    pub nodata: Vec<Option<f64>>,
    pub driver: String,
    pub overwrite: bool,
    pub creation_options: CreationOptions,
    pub creation_options_explicit: bool,
    pub like_info: Option<RasterInfo>,
    /// MENSURA M-03: vertical datum persisted as a private GeoTIFF ASCII tag
    /// (see `FORGE3D_HEIGHT_SYSTEM_TAG`). "unspecified" is not written.
    pub height_system: String,
    pub registration: crate::gis::types::PixelRegistration,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CrsSpec {
    pub authority: Option<(String, String)>,
    pub wkt: Option<String>,
    pub projection: Option<crate::geo::projections::ProjectionDefinition>,
}

impl CrsSpec {
    pub fn from_string(value: String) -> GisResult<Self> {
        let trimmed = value.trim();
        reject_if!(trimmed.is_empty() => GisError::crs_message("CRS string cannot be empty"));
        if let Some((authority, code)) = parse_authority_code(trimmed) {
            let (authority, code) = validate_authority_code(authority, code)?;
            return Ok(Self {
                authority: Some((authority, code)),
                wkt: None,
                projection: None,
            });
        }
        return_if!(looks_like_wkt(trimmed) =>
            Ok(Self {
                authority: None,
                wkt: Some(validate_wkt_literal(trimmed)?),
                projection: None,
            }));
        Err(GisError::crs_message(
            "CRS must be an authority string such as EPSG:4326, a WKT string, or a CRS dict",
        ))
    }

    pub fn from_parts(
        authority: Option<String>,
        code: Option<String>,
        wkt: Option<String>,
    ) -> GisResult<Self> {
        let iau_with_wkt = authority
            .as_deref()
            .is_some_and(|name| name.trim().eq_ignore_ascii_case("IAU"))
            && wkt.is_some();
        let authority_pair = match (authority, code) {
            (Some(_), Some(code)) if iau_with_wkt => {
                let code = code.trim().to_string();
                let numeric = code.parse::<u32>()
                    .or_message(GisError::InvalidCrs, "CRS authority code must be numeric")?;
                if crate::geo::projections::iau_is_mars_ographic(numeric) {
                    return Err(GisError::InvalidCrs(format!(
                        "unsupported IAU:{code} Mars planetographic/ographic west-positive CRS; \
                         SELENE supports planetocentric +East only"
                    )));
                }
                Some(("IAU".to_string(), code))
            }
            (Some(authority), Some(code)) => Some(validate_authority_code(&authority, &code)?),
            (None, None) => None,
            _ => {
                return Err(GisError::crs_message("CRS dict must include both name and code"))
            }
        };
        let wkt = wkt
            .map(|value| {
                let trimmed = value.trim();
                select_value! {
                    iau_with_wkt => validate_wkt_structure(trimmed),
                    looks_like_wkt(trimmed) => validate_wkt_literal(trimmed);
                    otherwise Err(GisError::InvalidCrs(
                        "CRS WKT dict entry does not look like WKT".to_string(),
                    )),
                }
            })
            .transpose()?;
        if iau_with_wkt {
            let (Some(authority_pair), Some(wkt)) = (authority_pair.as_ref(), wkt.as_deref())
            else {
                return Err(GisError::crs_message("IAU CRS dict must include both name/code and WKT"));
            };
            validate_iau_wkt_body(authority_pair, wkt)?;
        }
        reject_if! {
            via GisError::InvalidCrs;
            authority_pair.is_none() && wkt.is_none() =>
                "CRS dict must include name/code or WKT".to_string(),
            authority_pair.is_some() && wkt.is_some() && !iau_with_wkt =>
                "CRS dict must use either name/code or WKT, not both".to_string(),
        }
        Ok(Self {
            authority: authority_pair,
            wkt,
            projection: None,
        })
    }

    pub fn from_projection(projection: crate::geo::projections::ProjectionDefinition) -> Self {
        Self {
            authority: None,
            wkt: None,
            projection: Some(projection),
        }
    }

    pub(crate) fn from_raster_info(info: &RasterInfo) -> Option<Self> {
        let authority = info.crs_authority.as_ref().and_then(|authority| {
            Some((
                authority.get("name")?.to_ascii_uppercase(),
                authority.get("code")?.to_string(),
            ))
        });
        option_if!(
            unless authority.is_none() && info.crs_wkt.is_none() => Self {
                authority,
                wkt: info.crs_wkt.clone(),
                projection: None,
            },
        )
    }

    fn equivalent_to_info(&self, info: &RasterInfo) -> bool {
        let info_spec = Self::from_raster_info(info);
        match info_spec {
            Some(info_spec) => self.equivalent_to(&info_spec),
            None => false,
        }
    }

    pub(crate) fn equivalent_to(&self, other: &Self) -> bool {
        self == other
            || self.same_supported_iau_authority(other)
            || (self.has_epsg_4326_authority() && other.has_wgs84_wkt())
            || (other.has_epsg_4326_authority() && self.has_wgs84_wkt())
    }

    fn same_supported_iau_authority(&self, other: &Self) -> bool {
        let_or! {
            (Some((left_name, left_code)), Some((right_name, right_code))) = (&self.authority, &other.authority) =>
                return false,
        }
        left_name.eq_ignore_ascii_case("IAU")
            && right_name.eq_ignore_ascii_case("IAU")
            && left_code == right_code
            && left_code
                .parse()
                .ok()
                .is_some_and(|code| crate::geo::projections::iau_body(code).is_some())
    }

    fn has_epsg_4326_authority(&self) -> bool {
        self.authority.as_ref().is_some_and(|(authority, code)| {
            authority.eq_ignore_ascii_case("EPSG") && code == "4326"
        })
    }

    fn has_wgs84_wkt(&self) -> bool {
        self.wkt
            .as_deref()
            .is_some_and(|wkt| validate_wkt_literal(wkt).is_ok())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionChoice {
    None,
    Lzw,
    Deflate,
    Packbits,
}

settings_with_defaults! {
    #[derive(Debug, Clone)]
    pub struct CreationOptions {
        pub compression: CompressionChoice = CompressionChoice::None,
        pub bigtiff: bool = false,
    }
}

impl CreationOptions {
    pub fn from_map(values: &HashMap<String, String>) -> GisResult<Self> {
        let mut options = Self::default();
        for (key, value) in values {
            match key.as_str() {
                "compress" => {
                    options.compression = match value.to_ascii_uppercase().as_str() {
                        "" | "NONE" | "UNCOMPRESSED" => CompressionChoice::None,
                        "LZW" => CompressionChoice::Lzw,
                        "DEFLATE" | "ZLIB" => CompressionChoice::Deflate,
                        "PACKBITS" => CompressionChoice::Packbits,
                        other => {
                            return Err(GisError::InvalidArgument(format!(
                                "unsupported compress value {other:?}"
                            )))
                        }
                    };
                }
                "tiled" => {
                    reject_if!(parse_bool(value)? => GisError::argument_message(
                        "tiled GeoTIFF output is not supported in G-002a1",
                    ));
                }
                "blockxsize" | "blockysize" | "predictor" => {
                    return Err(GisError::InvalidArgument(format!(
                        "creation option {key:?} is not supported in G-002a1"
                    )));
                }
                "bigtiff" => {
                    options.bigtiff = parse_bool(value)?;
                    reject_if!(options.bigtiff =>
                        GisError::argument_message("BigTIFF output is not supported in G-002a1"));
                }
                unknown => {
                    return Err(GisError::UnsupportedCreationOption(format!(
                        "unsupported creation option {unknown:?}"
                    )));
                }
            }
        }
        Ok(options)
    }
}

pub fn write_raster(
    path: impl AsRef<Path>,
    array: RasterArray,
    mut options: WriteRasterOptions,
) -> GisResult<RasterInfo> {
    let path = path.as_ref();
    validate_driver(&options.driver)?;
    validate_output_path(path, options.overwrite)?;
    apply_like_info(&array, &mut options)?;
    validate_nodata(&array, &options.nodata)?;

    write_verified_tiff(
        path, (array.bands, array.height, array.width), array.dtype().name(), &options,
        |write_path| write_tiff(write_path, &array, &options),
    )
}

/// Write a companion raster with signed IDs and independent validity.
/// Keep wide class IDs out of the continuous raster operations that use f64.
pub(crate) fn write_wide_class_ids(
    path: &Path,
    ids: &[Option<i64>],
    width: u32,
    height: u32,
    options: WriteRasterOptions,
) -> GisResult<RasterInfo> {
    validate_driver(&options.driver)?;
    validate_output_path(path, options.overwrite)?;
    if width == 0 || height == 0 || (width as usize).checked_mul(height as usize) != Some(ids.len()) {
        return Err(GisError::InvalidShape("class ID count differs from the snapshot dimensions".into()));
    }
    reject_if!(options.like_info.is_some() || options.nodata.iter().any(Option::is_some)
        || options.creation_options.compression != CompressionChoice::None =>
        GisError::InvalidArgument("signed 64-bit class snapshots use explicit validity and uncompressed storage".into()));
    let interleaved = ids.iter().flat_map(|id| [id.unwrap_or_default(), i64::from(id.is_some())]).collect::<Vec<_>>();
    write_verified_tiff(path, (2, height as usize, width as usize), "int64", &options, |write_path| {
        let file = File::create(write_path).map_err(|err| GisError::WriteFailed(err.to_string()))?;
        let mut encoder = TiffEncoder::new(file).map_err(|err| GisError::WriteFailed(err.to_string()))?;
        write_manual_interleaved(&mut encoder, (width, height), 2, (64, 2), &options, &interleaved)
    })
}

fn write_verified_tiff(
    path: &Path,
    shape: (usize, usize, usize),
    dtype: &str,
    options: &WriteRasterOptions,
    write: impl FnOnce(&Path) -> GisResult<()>,
) -> GisResult<RasterInfo> {
    let target_path = path.to_path_buf();
    let write_path = select_value!(options.overwrite =>
        temporary_sibling_path(path); otherwise target_path.clone());

    if let Err(err) = write(&write_path) {
        let _ = fs::remove_file(&write_path);
        return Err(err);
    }

    let mut info = value_or!(
        read_raster_info(&write_path)
            .map_err(|err| GisError::PostWriteValidationFailed(err.to_string()))
            .and_then(|info| {
                validate_post_write(&info, shape, dtype, options, &write_path)?;
                Ok(info)
            }), info, err => {
            let _ = fs::remove_file(&write_path);
            return Err(err);
        },
    );

    if options.overwrite {
        replace_file(&write_path, &target_path).inspect_err(|_| {
            let _ = fs::remove_file(&write_path);
        })?;
        info = read_raster_info(&target_path)
            .map_err(|err| GisError::PostWriteValidationFailed(err.to_string()))?;
        validate_post_write(&info, shape, dtype, options, &target_path)?;
    }

    Ok(info)
}

fn validate_shape(shape: &[usize]) -> GisResult<(usize, usize, usize)> {
    match shape {
        [height, width] if *height > 0 && *width > 0 => Ok((1, *height, *width)),
        [first, second, third] if *first > 0 && *second > 0 && *third > 0 => {
            Ok((*first, *second, *third))
        }
        _ => Err(GisError::InvalidShape(
            "expected shape (height, width) or (bands, height, width)".to_string(),
        )),
    }
}

fn validate_driver(driver: &str) -> GisResult<()> {
    result_if!(
        driver.eq_ignore_ascii_case("GTiff") || driver.eq_ignore_ascii_case("GeoTIFF") => (),
        GisError::UnsupportedDriver(format!(
            "only GTiff is supported, got {driver:?}"
        )),
    )
}

fn validate_output_path(path: &Path, overwrite: bool) -> GisResult<()> {
    if let Some(parent) = path.parent() {
        reject_if!(!parent.as_os_str().is_empty() && !parent.exists() =>
            GisError::NotFound(parent.to_path_buf()));
    }
    reject_if!(path.exists() && !overwrite => GisError::AlreadyExists(path.to_path_buf()));
    Ok(())
}

fn apply_like_info(array: &RasterArray, options: &mut WriteRasterOptions) -> GisResult<()> {
    let_or!(Some(like) = options.like_info.clone() => return Ok(()));

    reject_if!(like.transform.is_some()
        && (like.width as usize != array.width || like.height as usize != array.height) =>
        GisError::ShapeMismatch(format!(
            "like raster shape is {}x{}, output shape is {}x{}",
            like.width, like.height, array.width, array.height
        )));

    if let Some(tuple) = like.transform {
        let inherited = transform_from_tuple(tuple)?;
        if let Some(explicit) = options.transform {
            reject_if!(!affine_eq(explicit, inherited) =>
                GisError::argument_message("explicit transform conflicts with like_* transform"));
        } else {
            options.transform = Some(inherited);
        }
    }

    let like_crs = CrsSpec::from_raster_info(&like);
    if options.crs.is_none() {
        options.crs = like_crs;
    } else if like_crs.is_some()
        && !options
            .crs
            .as_ref()
            .is_some_and(|crs| crs.equivalent_to_info(&like))
    {
        return Err(GisError::argument_message("explicit CRS conflicts with like_* CRS"));
    }

    if options.nodata.iter().all(Option::is_none)
        && like.nodata_per_band.iter().any(Option::is_some)
    {
        if like.nodata_per_band.len() == array.bands {
            options.nodata = like.nodata_per_band.clone();
        } else if let Some(value) = like.nodata_per_band.first().copied().flatten() {
            options.nodata = vec![Some(value); array.bands];
        }
    }

    if !options.creation_options_explicit {
        apply_if!(let Some(compression) = like.compression.as_deref() =>
            options.creation_options.compression = compression_choice_from_name(compression)?);
    }

    Ok(())
}

fn affine_eq(left: AffineTransform, right: AffineTransform) -> bool {
    let left = left.tuple();
    let right = right.tuple();
    [left.0, left.1, left.2, left.3, left.4, left.5]
        .iter()
        .zip([right.0, right.1, right.2, right.3, right.4, right.5])
        .all(|(a, b)| (a - b).abs() <= 1e-12)
}

fn validate_nodata(array: &RasterArray, nodata: &[Option<f64>]) -> GisResult<()> {
    reject_if!(nodata.len() != array.bands =>
        GisError::InvalidNodata(format!(
            "nodata length {} does not match band count {}",
            nodata.len(),
            array.bands
        )));
    let dtype = array.dtype();
    for value in nodata.iter().flatten() {
        reject_if!(!dtype.nodata_fits(*value) =>
            GisError::InvalidNodata(format!(
                "nodata value {value:?} is incompatible with dtype {}",
                dtype.name()
            )));
    }
    Ok(())
}

fn write_tiff(path: &Path, array: &RasterArray, options: &WriteRasterOptions) -> GisResult<()> {
    let file = File::create(path).map_err(|err| GisError::WriteFailed(err.to_string()))?;
    let mut encoder =
        TiffEncoder::new(file).map_err(|err| GisError::WriteFailed(err.to_string()))?;
    match options.creation_options.compression {
        CompressionChoice::None => {
            write_tiff_with_compression::<Uncompressed>(&mut encoder, array, options)
        }
        CompressionChoice::Lzw => write_tiff_with_compression::<Lzw>(&mut encoder, array, options),
        CompressionChoice::Deflate => {
            write_tiff_with_compression::<Deflate>(&mut encoder, array, options)
        }
        CompressionChoice::Packbits => {
            write_tiff_with_compression::<Packbits>(&mut encoder, array, options)
        }
    }
}

fn write_tiff_with_compression<D>(
    encoder: &mut TiffEncoder<File>,
    array: &RasterArray,
    options: &WriteRasterOptions,
) -> GisResult<()>
where
    D: Compression + Default,
{
    macro_rules! write_bands {
        ($data:expr, $gray:ident $(, $rgb:ident, $rgba:ident)?) => {
            match array.bands {
                1 => write_image::<colortype::$gray, _, D>(encoder, array, options, $data),
                $(
                    3 => write_image::<colortype::$rgb, _, D>(
                        encoder, array, options, &interleave_bhw($data, array),
                    ),
                    4 => write_image::<colortype::$rgba, _, D>(
                        encoder, array, options, &interleave_bhw($data, array),
                    ),
                )?
                _ => write_manual_if_uncompressed(encoder, array, options, $data),
            }
        };
    }

    match &array.data {
        RasterData::U8(data) => write_bands!(data, Gray8, RGB8, RGBA8),
        RasterData::I16(data) => write_bands!(data, GrayI16),
        RasterData::U16(data) => write_bands!(data, Gray16, RGB16, RGBA16),
        RasterData::I32(data) => write_bands!(data, GrayI32),
        RasterData::U32(data) => write_bands!(data, Gray32, RGB32, RGBA32),
        RasterData::F32(data) => write_bands!(data, Gray32Float, RGB32Float, RGBA32Float),
        RasterData::F64(data) => write_bands!(data, Gray64Float, RGB64Float, RGBA64Float),
    }
}

fn write_image<C, T, D>(
    encoder: &mut TiffEncoder<File>,
    array: &RasterArray,
    options: &WriteRasterOptions,
    data: &[T],
) -> GisResult<()>
where
    C: colortype::ColorType<Inner = T>,
    T: TiffValue + Copy,
    [T]: TiffValue,
    D: Compression + Default,
{
    let mut image = encoder
        .new_image_with_compression::<C, D>(array.width as u32, array.height as u32, D::default())
        .map_err(|err| GisError::WriteFailed(err.to_string()))?;
    write_geotiff_tags(image.encoder(), options)?;
    image
        .write_data(data)
        .map_err(|err| GisError::WriteFailed(err.to_string()))
}

fn write_manual_if_uncompressed<T>(
    encoder: &mut TiffEncoder<File>,
    array: &RasterArray,
    options: &WriteRasterOptions,
    data: &[T],
) -> GisResult<()>
where
    T: TiffValue + Copy,
    [T]: TiffValue,
{
    reject_if!(options.creation_options.compression != CompressionChoice::None =>
        GisError::argument_message(
            "non-standard band counts only support uncompressed output in G-002a1",
        ));
    let band_count = u16::try_from(array.bands)
        .map_err(|_| GisError::InvalidShape("band count exceeds u16 range".to_string()))?;
    write_manual_interleaved(
        encoder, (array.width as u32, array.height as u32), band_count,
        array.dtype().tiff_tags(), options,
        &interleave_bhw(data, array),
    )
}

fn write_manual_interleaved<T>(
    encoder: &mut TiffEncoder<File>,
    (width, height): (u32, u32),
    band_count: u16,
    (bits, sample_format): (u16, u16),
    options: &WriteRasterOptions,
    interleaved: &[T],
) -> GisResult<()>
where
    T: TiffValue + Copy,
    [T]: TiffValue,
{
    let mut directory = encoder
        .new_directory()
        .map_err(|err| GisError::WriteFailed(err.to_string()))?;
    let strip_offset = directory
        .write_data(interleaved)
        .map_err(|err| GisError::WriteFailed(err.to_string()))?;
    let strip_offset = u32::try_from(strip_offset)
        .or_message(GisError::WriteFailed, "TIFF strip offset exceeds classic TIFF range")?;
    let byte_count = interleaved
        .len()
        .checked_mul(std::mem::size_of::<T>())
        .and_then(|value| u32::try_from(value).ok())
        .or_message(GisError::WriteFailed, "TIFF strip byte count exceeds classic TIFF range")?;
    let bits = vec![bits; band_count as usize];
    let sample_formats = vec![sample_format; band_count as usize];

    write_tag(&mut directory, Tag::ImageWidth, width)?;
    write_tag(&mut directory, Tag::ImageLength, height)?;
    write_tag(&mut directory, Tag::BitsPerSample, bits.as_slice())?;
    write_tag(&mut directory, Tag::Compression, 1u16)?;
    write_tag(&mut directory, Tag::PhotometricInterpretation, 1u16)?;
    write_tag(&mut directory, Tag::StripOffsets, strip_offset)?;
    write_tag(&mut directory, Tag::SamplesPerPixel, band_count)?;
    write_tag(&mut directory, Tag::RowsPerStrip, height)?;
    write_tag(&mut directory, Tag::StripByteCounts, byte_count)?;
    write_tag(&mut directory, Tag::PlanarConfiguration, 1u16)?;
    write_tag(&mut directory, Tag::SampleFormat, sample_formats.as_slice())?;
    write_geotiff_tags(&mut directory, options)?;
    directory
        .finish()
        .map_err(|err| GisError::WriteFailed(err.to_string()))
}

fn write_tag<W, K, V>(
    directory: &mut DirectoryEncoder<'_, W, K>,
    tag: Tag,
    value: V,
) -> GisResult<()>
where
    W: std::io::Write + std::io::Seek,
    K: TiffKind,
    V: TiffValue,
{
    directory
        .write_tag(tag, value)
        .map_err(|err| GisError::WriteFailed(err.to_string()))
}

fn write_geotiff_tags<W, K>(
    directory: &mut DirectoryEncoder<'_, W, K>,
    options: &WriteRasterOptions,
) -> GisResult<()>
where
    W: std::io::Write + std::io::Seek,
    K: TiffKind,
{
    if let Some(transform) = options.transform {
        let transform = options.registration.shift_origin(transform, 1.0)?;
        if transform_requires_matrix(transform) {
            let matrix = [
                transform.a,
                transform.b,
                0.0,
                transform.c,
                transform.d,
                transform.e,
                0.0,
                transform.f,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ];
            write_tag(directory, Tag::ModelTransformationTag, &matrix[..])?;
        } else {
            let pixel_scale = [transform.a.abs(), transform.e.abs(), 0.0];
            let tiepoint = [0.0, 0.0, 0.0, transform.c, transform.f, 0.0];
            write_tag(directory, Tag::ModelPixelScaleTag, &pixel_scale[..])?;
            write_tag(directory, Tag::ModelTiepointTag, &tiepoint[..])?;
        }
    }

    if let Some(crs) = &options.crs {
        let crs_ascii = crs_ascii_for_crs(crs);
        apply_if!(let Some(crs_ascii) = &crs_ascii =>
            write_tag(directory, Tag::GeoAsciiParamsTag, crs_ascii.as_str())?);
    }
    let geo_tags = options
        .crs
        .as_ref()
        .map(geokeys_for_crs)
        .transpose()?
        .flatten();
    if let Some(mut tags) = geo_tags {
        // The CRS builders encode the GeoTIFF default as an inline short.
        apply_if! {
            let Some(entry) = tags.directory[4..]
                .chunks_exact_mut(4)
                .find(|entry| entry[0] == 1025) => entry[3] = options.registration.geokey(),
        }
        apply_if!(!tags.doubles.is_empty() =>
            write_tag(directory, Tag::GeoDoubleParamsTag, &tags.doubles[..])?);
        write_tag(directory, Tag::GeoKeyDirectoryTag, &tags.directory[..])?;
    } else if options.registration == crate::gis::types::PixelRegistration::Point {
        let mut keys = GeoKeyTags::empty();
        keys.short(1025, options.registration.geokey());
        write_tag(directory, Tag::GeoKeyDirectoryTag, &keys.directory[..])?;
    }

    if let Some(nodata) = uniform_nodata(&options.nodata) {
        let value = select_value!(nodata.is_nan() =>
            "nan".to_string(); otherwise format!("{nodata}"));
        write_tag(directory, Tag::GdalNodata, value.as_str())?;
    } else if options.nodata.iter().any(Option::is_some) {
        let encoded = format!(
            "{FORGE3D_NODATA_PREFIX}{}",
            options
                .nodata
                .iter()
                .map(|value| match value {
                    Some(value) if value.is_nan() => "nan".to_string(),
                    Some(value) => format!("{value}"),
                    None => "none".to_string(),
                })
                .collect::<Vec<_>>()
                .join(",")
        );
        write_tag(directory, Tag::ImageDescription, encoded.as_str())?;
    }

    // MENSURA M-03: persist a declared vertical datum. "unspecified" is the
    // absent state and is never written (an absent tag reads back as such).
    apply_if! {
        crate::gis::types::is_valid_height_system(&options.height_system)
            && options.height_system != crate::gis::types::HEIGHT_SYSTEM_UNSPECIFIED => write_tag(
            directory,
            Tag::Unknown(FORGE3D_HEIGHT_SYSTEM_TAG),
            options.height_system.as_str(),
        )?,
    }

    Ok(())
}

fn transform_requires_matrix(transform: AffineTransform) -> bool {
    transform.is_rotated_or_sheared() || transform.a < 0.0 || transform.e > 0.0
}

struct GeoKeyTags {
    directory: Vec<u16>,
    doubles: Vec<f64>,
}

impl GeoKeyTags {
    fn empty() -> Self {
        Self {
            directory: vec![1, 1, 0, 0],
            doubles: Vec::new(),
        }
    }

    fn model(model_type: u16) -> Self {
        let mut keys = Self::empty();
        keys.short(1024, model_type);
        keys.short(1025, 1);
        keys
    }

    fn entry(&mut self, key: u16, location: u16, count: u16, value: u16) {
        self.directory.extend([key, location, count, value]);
        self.directory[3] = self.directory[3].saturating_add(1);
    }

    fn short(&mut self, key: u16, value: u16) {
        self.entry(key, 0, 1, value);
    }

    fn citation(&mut self, key: u16, count: u16, offset: u16) {
        self.entry(key, Tag::GeoAsciiParamsTag.to_u16(), count, offset);
    }

    fn wkt(&mut self, count: Option<u16>, offset: u16) {
        apply_if!(let Some(count) = count => self.citation(1026, count, offset))
    }

    fn double(&mut self, key: u16, value: f64) -> GisResult<()> {
        let offset = u16::try_from(self.doubles.len()).map_err(|_| {
            GisError::crs_message("too many GeoTIFF double parameters for planetary CRS")
        })?;
        self.doubles.push(value);
        self.entry(key, Tag::GeoDoubleParamsTag.to_u16(), 1, offset);
        Ok(())
    }
}

fn crs_ascii_for_crs(crs: &CrsSpec) -> Option<String> {
    let iau = crs
        .authority
        .as_ref()
        .filter(|(authority, _)| authority.eq_ignore_ascii_case("IAU"))
        .map(|(_, code)| format!("IAU:{code}|"));
    match (iau, crs.wkt.as_ref()) {
        (Some(iau), Some(wkt)) => Some(format!("{iau}{wkt}|")),
        (Some(iau), None) => Some(iau),
        (None, Some(wkt)) => Some(format!("{wkt}|")),
        (None, None) => None,
    }
}

fn geokeys_for_crs(crs: &CrsSpec) -> GisResult<Option<GeoKeyTags>> {
    let iau_count = crs
        .authority
        .as_ref()
        .filter(|(authority, _)| authority.eq_ignore_ascii_case("IAU"))
        .map(|(_, code)| format!("IAU:{code}|").len())
        .map(|value| {
            u16::try_from(value)
                .or_message(GisError::InvalidCrs, "IAU citation is too large for GeoTIFF ASCII key")
        })
        .transpose()?;
    let wkt_count = crs
        .wkt
        .as_ref()
        .map(|wkt| wkt.len() + 1)
        .map(|value| {
            u16::try_from(value)
                .or_message(GisError::InvalidCrs, "CRS WKT is too large for GeoTIFF ASCII key")
        })
        .transpose()?;
    let wkt_offset = iau_count.unwrap_or(0);

    if let Some((authority, code)) = &crs.authority {
        let normalized_authority = authority.trim().to_ascii_uppercase();
        if normalized_authority == "IAU" {
            let numeric: u32 = code
                .parse()
                .map_err(|_| GisError::InvalidCrs(format!("invalid IAU code {code:?}")))?;
            let Some(body) = crate::geo::projections::iau_body(numeric) else {
                let wkt = crs.wkt.as_deref().ok_or_else(|| {
                    GisError::InvalidCrs(format!(
                        "unsupported IAU code {code} cannot be written without a defining WKT"
                    ))
                })?;
                let upper = wkt.trim_start().to_ascii_uppercase();
                let model_type = if upper.starts_with("PROJCRS[") || upper.starts_with("PROJCS[") {
                    1
                } else if upper.starts_with("GEOGCRS[") || upper.starts_with("GEOGCS[") {
                    2
                } else {
                    return Err(GisError::InvalidCrs(format!(
                        "unsupported IAU code {code} has an unclassifiable WKT"
                    )));
                };
                let mut keys = GeoKeyTags::model(model_type);
                keys.wkt(wkt_count, wkt_offset);
                let (crs_key, citation_key) = select_value!(model_type == 1 =>
                    (3072, 3073); otherwise (2048, 2049));
                keys.short(crs_key, 32767);
                keys.citation(citation_key, iau_count.unwrap_or(0), 0);
                return Ok(Some(keys));
            };

            use crate::geo::projections::{
                iau_ellipsoid, iau_geographic, iau_projection, ProjectionDefinition,
            };
            let ellipsoid = iau_ellipsoid(body, numeric)
                .ok_or_else(|| GisError::InvalidCrs(format!("unsupported IAU code {code}")))?;
            let geographic = iau_geographic(body, numeric);
            let mut keys = GeoKeyTags::model(if geographic { 2 } else { 1 });
            keys.wkt(wkt_count, wkt_offset);
            keys.short(2048, 32767);
            keys.citation(2049, iau_count.unwrap_or(0), 0);
            keys.short(2050, 32767);
            keys.short(2051, 8901);
            keys.short(2054, 9102);
            keys.short(2056, 32767);
            keys.double(2057, ellipsoid.a)?;
            keys.double(2058, ellipsoid.b())?;
            if !geographic {
                let (method, parameters) = match iau_projection(body, numeric) {
                    Some(ProjectionDefinition::PlanetocentricEquirectangular(p)) => (
                        17,
                        [
                            (3078, p.lat_ts_deg),
                            (3082, p.false_easting),
                            (3083, p.false_northing),
                            (3088, p.lon0_deg),
                            (3089, p.lat0_deg),
                        ],
                    ),
                    Some(ProjectionDefinition::PlanetocentricPolarStereographicA(p)) => (
                        15,
                        [
                            (3081, p.lat0_deg),
                            (3082, p.false_easting),
                            (3083, p.false_northing),
                            (3092, p.k0),
                            (3095, p.lon0_deg),
                        ],
                    ),
                    _ => return Err(GisError::InvalidCrs(format!("unsupported IAU code {code}"))),
                };
                keys.short(3072, 32767);
                keys.citation(3073, iau_count.unwrap_or(0), 0);
                keys.short(3074, 32767);
                keys.short(3075, method);
                keys.short(3076, 9001);
                try_each!((key, value) in parameters => keys.double(key, value));
            }
            return Ok(Some(keys));
        }
        let (authority, code) = validate_authority_code(authority, code)?;
        reject_if!(authority == "FORGE3D" =>
            GisError::crs_message("FORGE3D body-fixed 3D frames cannot label a 2D raster"));
        let code: u16 = code
            .parse()
            .map_err(|_| GisError::InvalidCrs(format!("invalid EPSG code {code:?}")))?;
        let mut keys = if code == 4326 {
            let mut keys = GeoKeyTags::model(2);
            keys.short(2048, code);
            keys.short(2054, 9102);
            keys
        } else {
            let mut keys = GeoKeyTags::model(1);
            keys.short(3072, code);
            keys.short(3076, 9001);
            keys
        };
        keys.wkt(wkt_count, 0);
        return Ok(Some(keys));
    }

    let_or!(Some(count) = wkt_count => return Ok(None));
    let model_type = if crs
        .wkt
        .as_deref()
        .is_some_and(|wkt| wkt.to_ascii_uppercase().contains("PROJ"))
    {
        1
    } else {
        2
    };
    let mut keys = GeoKeyTags::model(model_type);
    keys.citation(1026, count, 0);
    Ok(Some(keys))
}

fn parse_authority_code(crs: &str) -> Option<(&str, &str)> {
    let trimmed = crs.trim();
    let (authority, code) = trimmed.split_once(':')?;
    return_if!(authority.is_empty() || code.is_empty() || !code.chars().all(|ch| ch.is_ascii_digit()) =>
        None);
    Some((authority, code))
}

fn validate_authority_code(authority: &str, code: &str) -> GisResult<(String, String)> {
    let authority = authority.trim().to_ascii_uppercase();
    let code = code.trim().to_string();
    reject_if!(code.is_empty() || !code.chars().all(|ch| ch.is_ascii_digit()) =>
        GisError::crs_message("CRS authority code must be numeric"));
    if authority == "IAU" {
        let numeric: u32 = code
            .parse()
            .map_err(|_| GisError::InvalidCrs(format!("IAU code {code} is not a valid number")))?;
        if crate::geo::projections::iau_is_mars_ographic(numeric) {
            return Err(GisError::InvalidCrs(format!(
                "unsupported IAU:{code} Mars planetographic/ographic west-positive CRS; \
                 SELENE supports planetocentric +East only"
            )));
        }
        return_if!(crate::geo::projections::iau_body(numeric).is_some() => Ok((authority, code)));
        return Err(GisError::InvalidCrs(format!("unsupported IAU code {code}")));
    }
    return_if!(authority == "FORGE3D" =>
        match code.as_str() {
            "301" | "499" => Ok((authority, code)),
            _ => Err(GisError::InvalidCrs(format!(
                "unsupported FORGE3D body-fixed code {code}"
            ))),
        });
    reject_if!(authority != "EPSG" =>
        GisError::crs_message("CRS authority must be EPSG, IAU, or FORGE3D with a numeric code"));
    // MENSURA: projected-CRS support is defined by the one authoritative
    // projection table (`crate::geo::projections::epsg_projection_definition`);
    // this check delegates to it so the two never drift. Geographic-family
    // codes (4000-4999, incl. 4326 and 4979) parse so downstream code can reject
    // them with a precise diagnostic (e.g. geometry_measure's degree guard).
    let numeric: u32 = code
        .parse()
        .map_err(|_| GisError::InvalidCrs(format!("EPSG code {code} is not a valid number")))?;
    let supported = (4000..5000).contains(&numeric)
        || crate::geo::projections::epsg_projection_definition(numeric).is_some();
    if supported {
        Ok((authority, code))
    } else {
        Err(GisError::InvalidCrs(format!(
            "unsupported EPSG code {code}; the built-in projection engine supports EPSG:4326, \
             the WGS84 UTM zones (EPSG:326zz/327zz), and a curated set of projected CRSs \
             (3857, 3395, 2154, 5070, 5041, 5042)"
        )))
    }
}

fn validate_wkt_literal(value: &str) -> GisResult<String> {
    let trimmed = validate_wkt_structure(value)?;
    let upper = trimmed.to_ascii_uppercase();
    // G-002a1 has no general Earth CRS parser; validate only the WGS84-style WKT subset used here.
    reject_if!(!(upper.contains("WGS 84") || upper.contains("WGS_1984"))
        || !(upper.contains("DATUM[") || upper.contains("ENSEMBLE[")) => GisError::crs_message(
        "G-002a1 only validates WGS 84 WKT; use EPSG:4326 or EPSG:3857 for authority CRS",
    ));
    Ok(trimmed)
}

fn validate_iau_wkt_body(authority: &(String, String), wkt: &str) -> GisResult<()> {
    let code = authority
        .1
        .parse::<u32>()
        .map_err(|_| GisError::crs_message("IAU authority code must be numeric"))?;
    let expected = crate::geo::projections::iau_body(code).or(match code / 100 {
        301 => Some(&crate::geo::body::MOON),
        499 => Some(&crate::geo::body::MARS),
        _ => None,
    });
    let_or!(Some(expected) = expected => return Ok(()));
    let upper = wkt.to_ascii_uppercase();
    let names_moon = upper.contains("MOON") || upper.contains("LUNAR");
    let names_mars = upper.contains("MARS") || upper.contains("MARTIAN");
    let names_earth =
        upper.contains("EARTH") || upper.contains("WGS 84") || upper.contains("WGS_1984");
    let names_expected = select_value!(expected == &crate::geo::body::MOON =>
        names_moon; otherwise names_mars);
    let names_other = select_value!(expected == &crate::geo::body::MOON =>
        names_mars; otherwise names_moon);
    reject_if!(!names_expected || names_other || names_earth =>
        GisError::InvalidCrs(format!(
            "IAU:{} WKT names a different planetary body than {}",
            authority.1, expected.name
        )));
    if crate::geo::projections::iau_body(code).is_some() {
        let projected = crate::geo::projections::iau_projection(expected, code).is_some();
        let geographic = crate::geo::projections::iau_geographic(expected, code);
        let wkt_projected =
            upper.trim_start().starts_with("PROJCRS[") || upper.trim_start().starts_with("PROJCS[");
        let wkt_geographic =
            upper.trim_start().starts_with("GEOGCRS[") || upper.trim_start().starts_with("GEOGCS[");
        reject_if!((projected && !wkt_projected) || (geographic && !wkt_geographic) =>
            GisError::InvalidCrs(format!(
                "IAU:{} WKT kind does not match the authority code",
                authority.1
            )));
    }
    Ok(())
}

fn uniform_nodata(values: &[Option<f64>]) -> Option<f64> {
    let first = values.iter().copied().flatten().next()?;
    option_if!(
        values.iter().all(|value| {
            value.is_some_and(|candidate| candidate == first || (candidate.is_nan() && first.is_nan()))
        }) => first,
    )
}

fn interleave_bhw<T: Copy>(data: &[T], array: &RasterArray) -> Vec<T> {
    let pixels = array.height * array.width;
    let mut interleaved = Vec::with_capacity(data.len());
    for pixel in 0..pixels {
        push_each! { interleaved, for band in 0..array.bands => data[band * pixels + pixel] }
    }
    interleaved
}

fn validate_post_write(
    info: &RasterInfo,
    (bands, height, width): (usize, usize, usize),
    expected_dtype: &str,
    options: &WriteRasterOptions,
    expected_path: &Path,
) -> GisResult<()> {
    reject_if!(Path::new(&info.path) != expected_path =>
        GisError::PostWriteValidationFailed(format!(
            "post-write path is {:?}, expected {}",
            info.path,
            expected_path.display()
        )));
    reject_if!(info.driver != "GTiff" =>
        GisError::PostWriteValidationFailed(format!(
            "post-write driver is {:?}, expected GTiff",
            info.driver
        )));
    if (info.band_count as usize, info.height as usize, info.width as usize) != (bands, height, width) {
        return Err(GisError::PostWriteValidationFailed(format!(
            "post-write dimensions are {}x{}x{}, expected {}x{}x{}",
            info.band_count, info.height, info.width, bands, height, width
        )));
    }
    reject_if!(info.dtype_per_band.iter().any(|dtype| dtype != expected_dtype) =>
        GisError::PostWriteValidationFailed(format!(
            "post-write dtype {:?} does not match {}",
            info.dtype_per_band,
            expected_dtype
        )));
    reject_if!(info.registration != options.registration => GisError::PostWriteValidationFailed(
        "post-write registration differs from requested registration".to_string(),
    ));
    reject_if!(info.dtype_per_band.len() != bands =>
        GisError::PostWriteValidationFailed(format!(
            "post-write dtype count {} does not match band count {}",
            info.dtype_per_band.len(),
            bands
        )));
    if let Some(expected) = &options.crs {
        reject_if!(!expected.equivalent_to_info(info) =>
            GisError::PostWriteValidationFailed("post-write CRS differs from requested CRS".to_string()));
    }
    if let Some(expected) = options.transform {
        let Some(actual) = info.transform else {
            return Err(GisError::PostWriteValidationFailed(
                "post-write file is missing transform".to_string(),
            ));
        };
        let actual = transform_from_tuple(actual)?;
        reject_if!(!affine_eq(expected, actual) => GisError::PostWriteValidationFailed(
            "post-write transform differs from requested transform".to_string(),
        ));
    }
    reject_if!(options.nodata.iter().any(Option::is_some)
        && !nodata_values_eq(&options.nodata, &info.nodata_per_band) =>
        GisError::PostWriteValidationFailed(format!(
            "post-write nodata {:?} does not match requested {:?}",
            info.nodata_per_band, options.nodata
        )));
    let expected_compression = compression_choice_name(options.creation_options.compression);
    reject_if!(info.compression.as_deref() != Some(expected_compression) =>
        GisError::PostWriteValidationFailed(format!(
            "post-write compression {:?} does not match requested {expected_compression}",
            info.compression
        )));
    Ok(())
}

fn nodata_values_eq(left: &[Option<f64>], right: &[Option<f64>]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| super::raster_values::nodata_eq(*left, *right))
}

fn compression_choice_name(compression: CompressionChoice) -> &'static str {
    match compression {
        CompressionChoice::None => "NONE",
        CompressionChoice::Lzw => "LZW",
        CompressionChoice::Deflate => "DEFLATE",
        CompressionChoice::Packbits => "PACKBITS",
    }
}

fn compression_choice_from_name(compression: &str) -> GisResult<CompressionChoice> {
    match compression.to_ascii_uppercase().as_str() {
        "NONE" | "UNCOMPRESSED" => Ok(CompressionChoice::None),
        "LZW" => Ok(CompressionChoice::Lzw),
        "DEFLATE" | "ZLIB" => Ok(CompressionChoice::Deflate),
        "PACKBITS" => Ok(CompressionChoice::Packbits),
        other => Err(GisError::UnsupportedCreationOption(format!(
            "unsupported like_* compression value {other:?}"
        ))),
    }
}

fn parse_bool(value: &str) -> GisResult<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "false" | "0" | "no" | "off" => Ok(false),
        "true" | "1" | "yes" | "on" => Ok(true),
        other => Err(GisError::InvalidArgument(format!(
            "invalid boolean creation option value {other:?}"
        ))),
    }
}

fn temporary_sibling_path(path: &Path) -> PathBuf {
    let file_stem = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("raster");
    let extension = path
        .extension()
        .and_then(|name| name.to_str())
        .unwrap_or("tif");
    let tmp_name = format!(".{file_stem}.tmp-{}.{}", std::process::id(), extension);
    path.with_file_name(tmp_name)
}

fn replace_file(source: &Path, target: &Path) -> GisResult<()> {
    replace_file_impl(source, target)
}

#[cfg(windows)]
fn replace_file_impl(source: &Path, target: &Path) -> GisResult<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let source_wide = source
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let target_wide = target
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let ok = unsafe {
        MoveFileExW(
            source_wide.as_ptr(),
            target_wide.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    result_if!(
        unless ok == 0 => (),
        GisError::WriteFailed(
            std::io::Error::last_os_error().to_string(),
        ),
    )
}

#[cfg(not(windows))]
fn replace_file_impl(source: &Path, target: &Path) -> GisResult<()> {
    fs::rename(source, target).map_err(|err| GisError::WriteFailed(err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_key(directory: &[u16], key: u16, value: u16) -> bool {
        directory[4..]
            .chunks_exact(4)
            .any(|entry| entry[0] == key && entry[1] == 0 && entry[3] == value)
    }

    #[test]
    fn iau_geokeys_declare_angular_and_projected_units() {
        let geographic = CrsSpec::from_string("IAU:30100".to_string()).unwrap();
        let projected = CrsSpec::from_string("IAU:30115".to_string()).unwrap();
        let polar = CrsSpec::from_string("IAU:30130".to_string()).unwrap();
        let geographic_tags = geokeys_for_crs(&geographic).unwrap().unwrap();
        let projected_tags = geokeys_for_crs(&projected).unwrap().unwrap();
        let polar_tags = geokeys_for_crs(&polar).unwrap().unwrap();
        assert!(contains_key(&geographic_tags.directory, 2054, 9102));
        assert!(contains_key(&geographic_tags.directory, 2056, 32767));
        assert!(contains_key(&projected_tags.directory, 3075, 17));
        assert!(contains_key(&projected_tags.directory, 3076, 9001));
        assert!(polar_tags.directory[4..]
            .chunks_exact(4)
            .any(|entry| entry[0] == 3095 && entry[1] == 34736));
        assert_eq!(geographic_tags.doubles, [1_737_400.0, 1_737_400.0]);
        assert_eq!(
            projected_tags.doubles,
            [1_737_400.0, 1_737_400.0, 0.0, 0.0, 0.0, 180.0, 0.0]
        );
    }

    #[test]
    fn iau_ascii_keeps_authority_before_optional_wkt() {
        let mut supported = CrsSpec::from_string("IAU:30115".to_string()).unwrap();
        supported.wkt = Some("PROJCRS[\"Moon\"]".to_string());
        assert_eq!(
            crs_ascii_for_crs(&supported).as_deref(),
            Some("IAU:30115|PROJCRS[\"Moon\"]|")
        );
        let tags = geokeys_for_crs(&supported).unwrap().unwrap();
        let entries = tags.directory[4..].chunks_exact(4).collect::<Vec<_>>();
        assert!(entries
            .iter()
            .any(|entry| entry[0] == 2049 && entry[2] == 10 && entry[3] == 0));
        assert!(entries
            .iter()
            .any(|entry| entry[0] == 1026 && entry[3] == 10));

        let unknown = CrsSpec {
            authority: Some(("IAU".to_string(), "30199".to_string())),
            wkt: None,
            projection: None,
        };
        assert!(geokeys_for_crs(&unknown).is_err());
        let unknown_with_wkt = CrsSpec {
            wkt: Some("PROJCRS[\"Unknown lunar projection\"]".to_string()),
            ..unknown
        };
        let tags = geokeys_for_crs(&unknown_with_wkt).unwrap().unwrap();
        assert!(contains_key(&tags.directory, 3072, 32767));
        assert!(tags.directory[4..]
            .chunks_exact(4)
            .any(|entry| entry[0] == 3073 && entry[1] == 34737 && entry[3] == 0));
    }
}
