//! Raster metadata (`RasterInfo`) and the public `read_raster` entry point.
//! Full-image decoding lives in `raster_read`, windowed strip/tile decoding in
//! `raster_window`, TIFF tag/CRS readers in `raster_tags`, and shared
//! pixel-value utilities in `raster_values`; the moved items are re-exported
//! here so `raster_info::` remains the stable crate-internal path.

use std::{collections::HashSet, fs::File, io::BufReader, path::{Path, PathBuf}};

use tiff::decoder::{ChunkType, Decoder};

use crate::gis::{affine::PixelWindow, error::{GisError, GisResult}, raster_write::RasterArray};
use crate::gis::raster_tags::{
    compression_name, dtype_per_band, nodata_per_band, read_crs, read_geokey_model, read_transform,
    sample_count,
};
use crate::gis::raster_values::nodata_values_differ;
use crate::gis::types::{
    AffineTransform, RasterInfo, RasterWarning, WARNING_METADATA_UNAVAILABLE, WARNING_MISSING_CRS,
    WARNING_MISSING_TRANSFORM, WARNING_NOT_GEOREFERENCED, WARNING_PER_BAND_NODATA_MISMATCH,
};

pub(crate) use crate::gis::raster_read::read_raster_data;
pub(crate) use crate::gis::raster_tags::GeoKeyModel;
pub(crate) use crate::gis::raster_values::{
    copy_window, f64_to_raster_data, raster_to_f64, valid_mask,
};
#[cfg(feature = "cog_streaming")]
pub(crate) use crate::gis::raster_window::read_window_from_decoder;

#[derive(Debug, Clone)]
pub(crate) struct LoadedRaster {
    pub(crate) array: RasterArray,
    pub(crate) info: RasterInfo,
    /// True-valid bits in one shared plane or in band-first order, independent of stored samples.
    pub(crate) explicit_mask: Option<Vec<bool>>,
}

impl LoadedRaster {
    /// Intersect source mask bits with stored sample validity on the returned grid.
    pub(crate) fn selected_validity(
        &self,
        array: &RasterArray,
        nodata: &[Option<f64>],
        bands: Option<&[u16]>,
        window: Option<PixelWindow>,
    ) -> Vec<bool> {
        let (left, top) = window.map_or((0, 0), |w| (w.col_off, w.row_off));
        bind_fields!(self.array; width, height);
        return_if! {
            self.explicit_mask.is_none()
                && left >= 0
                && top >= 0
                && left <= width as i64 - array.width as i64
                && top <= height as i64 - array.height as i64 => valid_mask(array, nodata, None),
        }
        let plane = width * height;
        super::raster_values::valid_mask_where(array, nodata, |band, pixel| {
            let x = left.saturating_add((pixel % array.width) as i64);
            let y = top.saturating_add((pixel / array.width) as i64);
            return_if!(x < 0 || y < 0 || x >= width as i64 || y >= height as i64 => false);
            self.explicit_mask.as_ref().is_none_or(|mask| {
                let source_band = bands.map_or(band, |selected| usize::from(selected[band]) - 1);
                super::raster_values::mask_plane(mask, source_band, plane)
                    [y as usize * width + x as usize]
            })
        })
    }
}

#[derive(Debug, Clone)]
pub struct RasterReadResult {
    pub array: RasterArray,
    pub info: RasterInfo,
    pub bands: Vec<u16>,
    pub window: Option<PixelWindow>,
    pub window_transform: Option<AffineTransform>,
    pub mask: Option<Vec<bool>>,
    pub nodata_per_band: Vec<Option<f64>>,
    pub warnings: Vec<RasterWarning>,
}

pub fn read_raster_info(path: impl AsRef<Path>) -> GisResult<RasterInfo> {
    let path = path.as_ref();
    reject_if!(!path.exists() => GisError::NotFound(path.to_path_buf()));
    validate_tiff_path(path)?;
    let file = File::open(path)?;
    let mut decoder = Decoder::new(BufReader::new(file))?;
    raster_info_from_decoder(&mut decoder, path.to_path_buf())
}

/// Horizontal coordinate model declared by a local GeoTIFF's GeoKeys; see
/// [`read_geokey_model`]. `RasterInfo` keeps only the CRS authority code, which
/// does not say whether coordinates are degrees or projected map units.
pub(crate) fn read_geokey_model_from_path(
    path: impl AsRef<Path>,
) -> GisResult<Option<GeoKeyModel>> {
    let path = path.as_ref();
    validate_tiff_path(path)?;
    let file = File::open(path)?;
    let mut decoder = Decoder::new(BufReader::new(file))?;
    read_geokey_model(&mut decoder)
}

/// Build a `RasterInfo` from an already-open decoder over any `Read + Seek`
/// source (a local file or a range-backed remote reader). Only the TIFF header
/// and metadata are read here; no pixel data is decoded.
pub(crate) fn raster_info_from_decoder<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    path_label: PathBuf,
) -> GisResult<RasterInfo> {
    let (width, height) = decoder.dimensions()?;
    let band_count = sample_count(decoder)?;
    let mut info = RasterInfo::new(path_label, width, height, band_count);

    info.dtype_per_band = dtype_per_band(decoder, band_count)?;
    info.nodata_per_band = nodata_per_band(decoder, band_count)?;
    // MENSURA M-03: read back the persisted vertical datum, if any. An ABSENT
    // tag leaves the honest "unspecified" default; a PRESENT tag that fails to
    // decode or names an unknown height system is rejected — silently coercing
    // a declared-but-unrecognized vertical datum to "unspecified" would erase
    // the declaration and invite an orthometric/ellipsoidal mix-up downstream.
    if let Some(value) = decoder.find_tag(tiff::tags::Tag::Unknown(
        crate::gis::raster_write::FORGE3D_HEIGHT_SYSTEM_TAG,
    ))? {
        let raw = value.into_string().map_err(|err| {
            GisError::InvalidRaster(format!(
                "invalid_height_system: persisted height-system tag {} is not a readable \
                 ASCII value: {err}",
                crate::gis::raster_write::FORGE3D_HEIGHT_SYSTEM_TAG
            ))
        })?;
        let tag = raw.trim_matches(char::from(0)).trim();
        if !crate::gis::types::is_valid_height_system(tag) {
            return Err(GisError::InvalidRaster(format!(
                "invalid_height_system: persisted height-system tag value {tag:?} is not a \
                 recognized vertical datum; expected one of unspecified, ellipsoidal, \
                 orthometric_egm96, chart_datum"
            )));
        }
        info.height_system = tag.to_string();
    }
    info.block_size = Some(vec![decoder.chunk_dimensions(); band_count as usize]);
    info.tiling = Some(match decoder.get_chunk_type() {
        ChunkType::Strip => "striped".to_string(),
        ChunkType::Tile => "tiled".to_string(),
    });
    match compression_name(decoder) {
        Ok(Some(compression)) => info.compression = Some(compression),
        Ok(None) | Err(_) => info.warnings.push(RasterWarning::new(
            WARNING_METADATA_UNAVAILABLE,
            "TIFF compression metadata is unavailable",
            Some("compression"),
        )),
    }

    info.registration = crate::gis::raster_tags::read_registration(decoder)?;
    if let Some(transform) = read_transform(decoder)? {
        let transform = info.registration.shift_origin(transform, -1.0)?;
        info.set_transform_metadata(transform);
    } else {
        info.warnings.push(RasterWarning::new(
            WARNING_MISSING_TRANSFORM,
            "raster has no GeoTIFF transform metadata",
            Some("transform"),
        ));
    }

    let crs = read_crs(decoder)?;
    if let Some((wkt, authority)) = crs {
        info.crs_wkt = wkt;
        info.crs_authority = authority;
    }
    if info.crs_wkt.is_none() && info.crs_authority.is_some() {
        // G-002a1 uses a TIFF-only backend and does not synthesize full WKT from GeoKeys.
        info.warnings.push(RasterWarning::new(
            WARNING_METADATA_UNAVAILABLE,
            "CRS authority was read, but this TIFF-only backend could not extract full CRS WKT",
            Some("crs_wkt"),
        ));
    }
    let has_crs = info.crs_wkt.is_some() || info.crs_authority.is_some();
    apply_if!(!has_crs => info.warnings.push(RasterWarning::new(
        WARNING_MISSING_CRS,
        "raster has no CRS metadata",
        Some("crs_wkt"),
    )));
    info.warn_for_mixed_nodata();

    info.is_georeferenced = has_crs && info.transform.is_some();
    apply_if!(!info.is_georeferenced =>
        info.warnings.push(RasterWarning::new(
            WARNING_NOT_GEOREFERENCED,
            "raster is not fully georeferenced",
            None,
        )));

    Ok(info)
}

pub fn read_raster(
    path: impl AsRef<Path>,
    bands: Option<Vec<u16>>,
    window: Option<PixelWindow>,
    masked: bool,
) -> GisResult<RasterReadResult> {
    let loaded = super::raster_read::decode_raster(path.as_ref(), masked)?;
    let selected_bands = validate_bands(bands, loaded.info.band_count)?;
    let window = window
        .map(|window| validate_read_window(window, loaded.info.width, loaded.info.height))
        .transpose()?;
    let windowed = match window {
        Some(window) => copy_window(&loaded.array, &loaded.info.nodata_per_band, window)?,
        None => loaded.array.clone(),
    };
    let array = select_bands(&windowed, &selected_bands)?;
    let nodata_per_band = select_band_metadata(&loaded.info.nodata_per_band, &selected_bands);
    let mut result =
        raster_read_result(&loaded.info, array, selected_bands, window, nodata_per_band)?;
    if masked {
        let mask = loaded.selected_validity(
            &result.array,
            &result.nodata_per_band,
            Some(&result.bands),
            window,
        );
        apply_if!(mask.iter().all(|valid| !*valid) =>
            push_warning_if_absent(
                &mut result.warnings,
                "empty_raster",
                "nodata and masks leave no valid pixels",
                None,
            ));
        result.mask = Some(mask);
    }
    Ok(result)
}

fn validate_bands(bands: Option<Vec<u16>>, band_count: u16) -> GisResult<Vec<u16>> {
    let bands = bands.unwrap_or_else(|| (1..=band_count).collect());
    reject_if!(bands.is_empty() => GisError::argument_message("bands must not be empty"));
    let mut seen = HashSet::with_capacity(bands.len());
    for band in &bands {
        reject_if! {
            via GisError::InvalidArgument;
            *band == 0 || *band > band_count => format!(
                "band {band} is out of range; bands are 1-based and raster has {band_count} bands"
            ),
            !seen.insert(*band) => "duplicate band selections are not supported".to_string(),
        }
    }
    Ok(bands)
}

pub(crate) fn validate_read_window(
    window: PixelWindow,
    source_width: u32,
    source_height: u32,
) -> GisResult<PixelWindow> {
    reject_if! {
        window.width == 0 || window.height == 0 =>
            GisError::argument_message("window width and height must be positive"),
        window.col_off < 0
            || window.row_off < 0
            || window.col_off + window.width as i64 > source_width as i64
            || window.row_off + window.height as i64 > source_height as i64 =>
            GisError::argument_message(
                "window must be inside raster extent; read_raster does not support boundless windows",
            ),
    }
    Ok(window)
}

fn select_bands(source: &RasterArray, bands: &[u16]) -> GisResult<RasterArray> {
    return_if! {
        bands.len() == source.bands
            && bands
                .iter()
                .enumerate()
                .all(|(i, band)| *band as usize == i + 1) => Ok(source.clone()),
    }
    let source_values = raster_to_f64(source);
    let pixels = source.height * source.width;
    let mut out = Vec::with_capacity(bands.len() * pixels);
    for band in bands {
        let band_index = (*band as usize) - 1;
        let start = band_index * pixels;
        out.extend_from_slice(&source_values[start..start + pixels]);
    }
    f64_to_raster_data(
        source.dtype(),
        out,
        bands.len(),
        source.height,
        source.width,
    )
}

fn select_band_metadata<T: Clone>(values: &[T], bands: &[u16]) -> Vec<T> {
    crate::util::filter_map_collect(bands.iter(), |band| {
        values.get((*band as usize).saturating_sub(1)).cloned()
    })
}

pub(super) fn raster_read_result(
    source: &RasterInfo,
    array: RasterArray,
    bands: Vec<u16>,
    window: Option<PixelWindow>,
    nodata_per_band: Vec<Option<f64>>,
) -> GisResult<RasterReadResult> {
    let window_transform = match window {
        Some(window) if source.transform.is_some() => {
            Some(crate::gis::affine::window_transform(source, window)?)
        }
        _ => None,
    };
    let mut info = source.clone();
    if let Some(window) = window {
        assign_fields!(info; from window => width, height);
        if let Some(transform) = window_transform {
            info.transform = Some(transform.tuple());
            info.bounds = Some(transform.bounds(window.width, window.height).tuple());
            info.resolution = Some(transform.resolution());
        } else {
            assign_fields!(info; value None => transform, bounds, resolution);
        }
    }
    info.band_count = array.bands as u16;
    info.dtype_per_band = select_band_metadata(&source.dtype_per_band, &bands);
    apply_if!(info.dtype_per_band.len() != array.bands =>
        info.dtype_per_band = vec![array.dtype().name().to_string(); array.bands]);
    info.nodata_per_band = nodata_per_band.clone();
    info.block_size = source
        .block_size
        .as_ref()
        .map(|values| select_band_metadata(values, &bands));
    info.warnings
        .retain(|warning| warning.code != WARNING_PER_BAND_NODATA_MISMATCH);
    info.warn_for_mixed_nodata();
    set_georeference_warnings(
        &mut info,
        "crs_wkt",
        "raster has no GeoTIFF transform metadata",
    );
    let warnings = info.warnings.clone();
    Ok(RasterReadResult {
        array,
        info,
        bands,
        window,
        window_transform,
        mask: None,
        nodata_per_band,
        warnings,
    })
}

impl RasterInfo {
    pub(super) fn set_transform_metadata(&mut self, transform: AffineTransform) {
        apply_if!(transform.is_rotated_or_sheared() =>
            self.warnings.push(RasterWarning::rotated_or_sheared()));
        self.transform = Some(transform.tuple());
        self.bounds = Some(transform.bounds(self.width, self.height).tuple());
        self.resolution = Some(transform.resolution());
    }

    pub(super) fn warn_for_mixed_nodata(&mut self) {
        apply_if!(nodata_values_differ(&self.nodata_per_band) =>
            self.warnings.push(RasterWarning::new(
                WARNING_PER_BAND_NODATA_MISMATCH,
                "bands advertise different nodata values",
                Some("nodata_per_band"),
            )));
    }
}

pub(super) fn set_georeference_warnings(
    info: &mut RasterInfo,
    crs_field: &'static str,
    missing_transform_message: &'static str,
) {
    let has_crs = info.crs_wkt.is_some() || info.crs_authority.is_some();
    info.is_georeferenced = has_crs && info.transform.is_some();
    apply_if! {
        !has_crs => push_warning_if_absent(
            &mut info.warnings,
            WARNING_MISSING_CRS,
            "raster has no CRS metadata",
            Some(crs_field),
        ),
        info.transform.is_none() => push_warning_if_absent(
            &mut info.warnings,
            WARNING_MISSING_TRANSFORM,
            missing_transform_message,
            Some("transform"),
        ),
        !info.is_georeferenced => push_warning_if_absent(
            &mut info.warnings,
            WARNING_NOT_GEOREFERENCED,
            "raster is not fully georeferenced",
            None,
        ),
    }
}

fn push_warning_if_absent(
    warnings: &mut Vec<RasterWarning>,
    code: &'static str,
    message: impl Into<String>,
    field: Option<&'static str>,
) {
    return_if!(warnings.iter().any(|warning| warning.code == code));
    warnings.push(RasterWarning::new(code, message, field));
}

fn validate_tiff_path(path: &Path) -> GisResult<()> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("tif" | "tiff") => Ok(()),
        _ => Err(GisError::UnsupportedDriver(format!(
            "G-002a1 read_raster_info supports local TIFF/GeoTIFF only: {}",
            path.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::gis::raster_write::{
        write_raster, CreationOptions, CrsSpec, RasterData, WriteRasterOptions,
    };

    fn temp_tif(name: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "forge3d_{name}_{}_{}.tif",
            std::process::id(),
            stamp
        ))
    }

    #[test]
    fn read_raster_selects_window_band_metadata_and_true_valid_mask() {
        let path = temp_tif("read_raster");
        let array = RasterArray::new(
            RasterData::U8(vec![
                0, 1, 2, 3, 4, 5, 10, 99, 12, 13, 14, 99, 20, 21, 22, 23, 24, 25,
            ]),
            &[3, 2, 3],
        )
        .expect("test raster shape");
        write_raster(
            &path,
            array,
            WriteRasterOptions {
                crs: Some(CrsSpec::from_string("EPSG:4326".to_string()).expect("valid crs")),
                transform: Some(
                    AffineTransform::new([2.0, 0.0, 10.0, 0.0, -3.0, 50.0])
                        .expect("valid transform"),
                ),
                nodata: vec![Some(0.0), Some(99.0), None],
                driver: "GTiff".to_string(),
                overwrite: true,
                creation_options: CreationOptions::default(),
                creation_options_explicit: false,
                like_info: None,
                height_system: crate::gis::types::HEIGHT_SYSTEM_UNSPECIFIED.to_string(),
                registration: Default::default(),
            },
        )
        .expect("write test raster");

        let result = read_raster(
            &path,
            Some(vec![2]),
            Some(PixelWindow {
                col_off: 1,
                row_off: 0,
                width: 2,
                height: 2,
            }),
            true,
        )
        .expect("read raster");

        assert_eq!(result.bands, vec![2]);
        assert_eq!(result.info.width, 2);
        assert_eq!(result.info.height, 2);
        assert_eq!(result.info.band_count, 1);
        assert_eq!(result.info.dtype_per_band, vec!["uint8"]);
        assert_eq!(result.nodata_per_band, vec![Some(99.0)]);
        assert_eq!(
            result.window_transform.map(AffineTransform::tuple),
            Some((2.0, 0.0, 12.0, 0.0, -3.0, 50.0))
        );
        assert_eq!(result.mask, Some(vec![false, true, true, false]));
        match result.array.data {
            RasterData::U8(values) => assert_eq!(values, vec![99, 12, 14, 99]),
            other => panic!("unexpected dtype: {:?}", other),
        }

        let _ = fs::remove_file(path);
    }

    #[test]
    fn read_raster_info_preserves_projected_epsg_outside_legacy_three_code_subset() {
        let path = temp_tif("epsg_2154_metadata");
        let array = RasterArray::new(RasterData::U8(vec![1, 2, 3, 4]), &[1, 2, 2])
            .expect("test raster shape");
        write_raster(
            &path,
            array,
            WriteRasterOptions {
                crs: Some(CrsSpec::from_string("EPSG:2154".to_string()).expect("valid crs")),
                transform: Some(
                    AffineTransform::new([2.0, 0.0, 700_000.0, 0.0, -2.0, 6_600_000.0])
                        .expect("valid transform"),
                ),
                nodata: vec![None],
                driver: "GTiff".to_string(),
                overwrite: true,
                creation_options: CreationOptions::default(),
                creation_options_explicit: false,
                like_info: None,
                height_system: crate::gis::types::HEIGHT_SYSTEM_UNSPECIFIED.to_string(),
                registration: Default::default(),
            },
        )
        .expect("write metadata fixture");

        let info = read_raster_info(&path).expect("read arbitrary authority metadata");
        assert_eq!(
            info.crs_authority,
            Some(std::collections::HashMap::from([
                ("name".to_string(), "EPSG".to_string()),
                ("code".to_string(), "2154".to_string()),
            ]))
        );
        assert!(
            info.crs_wkt.is_none(),
            "metadata reader must not synthesize WKT"
        );

        let _ = fs::remove_file(path);
    }
}
