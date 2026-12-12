//! GeoTIFF tag and GeoKey readers: per-band dtype/nodata metadata,
//! compression names, the affine transform, and CRS extraction (EPSG GeoKeys
//! and embedded WKT). Pure metadata — no pixel data is decoded here.

use std::collections::HashMap;

use tiff::{decoder::Decoder, tags::Tag};

use crate::gis::{crs::{looks_like_wkt, validate_wkt_structure}, error::{GisError, GisResult}};
use crate::gis::types::{AffineTransform, RasterDType};

pub(super) const FORGE3D_NODATA_PREFIX: &str = "forge3d:nodata_per_band=";

pub(crate) fn sample_count<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<u16> {
    apply_if!(let Some(samples) = decoder.find_tag_unsigned::<u16>(Tag::SamplesPerPixel)? =>
        return Ok(samples));
    Ok(1)
}

pub(crate) fn dtype_per_band<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    band_count: u16,
) -> GisResult<Vec<String>> {
    let bits = decoder
        .find_tag_unsigned_vec::<u16>(Tag::BitsPerSample)?
        .unwrap_or_else(|| vec![8; band_count as usize]);
    let sample_formats = decoder
        .find_tag_unsigned_vec::<u16>(Tag::SampleFormat)?
        .unwrap_or_else(|| vec![1; band_count as usize]);

    let mut dtypes = Vec::with_capacity(band_count as usize);
    for index in 0..band_count as usize {
        let bit_depth = bits.get(index).copied().unwrap_or_else(|| bits[0]);
        let sample_format = sample_formats.get(index).copied().unwrap_or(1);
        let dtype = select_value!((bit_depth, sample_format) == (64, 2) =>
            "int64"; otherwise dtype_from_tags(bit_depth, sample_format)?.name());
        dtypes.push(dtype.to_string());
    }
    Ok(dtypes)
}

fn dtype_from_tags(bits: u16, sample_format: u16) -> GisResult<RasterDType> {
    RasterDType::from_tiff_tags(bits, sample_format).ok_or_else(|| {
        GisError::UnsupportedDType(format!(
            "unsupported TIFF dtype bits_per_sample={bits}, sample_format={sample_format}"
        ))
    })
}

pub(crate) fn nodata_per_band<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    band_count: u16,
) -> GisResult<Vec<Option<f64>>> {
    if let Some(value) = decoder.find_tag(Tag::ImageDescription)? {
        let description = value
            .into_string()
            .map_err(|err| GisError::InvalidRaster(err.to_string()))?;
        apply_if!(let Some(values) = parse_forge3d_nodata(&description, band_count)? =>
            return Ok(values));
    }

    match decoder.find_tag(Tag::GdalNodata)? {
        Some(value) => {
            let raw = value
                .into_string()
                .map_err(|err| GisError::InvalidRaster(err.to_string()))?;
            let parsed = parse_nodata_string(&raw)?;
            Ok(vec![parsed; band_count as usize])
        }
        None => Ok(vec![None; band_count as usize]),
    }
}

pub(crate) fn signed64_nodata<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<Option<i64>> {
    let_or!(Some(value) = decoder.find_tag(Tag::GdalNodata)? => return Ok(None));
    let raw = value.into_string().map_err(|err| GisError::InvalidRaster(err.to_string()))?;
    let marker = raw.trim_matches('\0').trim();
    return_if!(marker.is_empty() => Ok(None));
    marker.parse().map(Some).map_err(|_| {
        GisError::InvalidRaster(format!("invalid signed 64-bit GDAL_NODATA marker {marker:?}"))
    })
}

fn parse_forge3d_nodata(raw: &str, band_count: u16) -> GisResult<Option<Vec<Option<f64>>>> {
    let_or! {
        Some(rest) = raw
            .trim_matches(char::from(0))
            .strip_prefix(FORGE3D_NODATA_PREFIX) => return Ok(None),
    }
    let values = crate::util::map_collect::<_, _, GisResult<Vec<_>>>(rest.split(','), |part| {
        let part = part.trim();
        select_value! {
            part.eq_ignore_ascii_case("none") || part.is_empty() => Ok(None),
            part.eq_ignore_ascii_case("nan") => Ok(Some(f64::NAN));
            otherwise part.parse::<f64>().map(Some).map_err(|_| {
                GisError::InvalidRaster(format!(
                    "invalid forge3d per-band nodata value: {part:?}"
                ))
            }),
        }
    })?;
    reject_if!(values.len() != band_count as usize =>
        GisError::InvalidRaster(format!(
            "forge3d per-band nodata count {} does not match band count {band_count}",
            values.len()
        )));
    Ok(Some(values))
}

fn parse_nodata_string(raw: &str) -> GisResult<Option<f64>> {
    let trimmed = raw.trim_matches(char::from(0)).trim();
    return_if! {
        trimmed.is_empty() => Ok(None),
        trimmed.eq_ignore_ascii_case("nan") => Ok(Some(f64::NAN)),
    }
    trimmed
        .parse::<f64>()
        .map(Some)
        .map_err(|_| GisError::InvalidRaster(format!("invalid GDAL_NODATA tag value: {trimmed:?}")))
}

pub(crate) fn compression_name<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<Option<String>> {
    Ok(decoder
        .find_tag_unsigned::<u16>(Tag::Compression)?
        .map(|value| match value {
            1 => "NONE".to_string(),
            5 => "LZW".to_string(),
            8 | 32946 => "DEFLATE".to_string(),
            32773 => "PACKBITS".to_string(),
            other => format!("UNKNOWN({other})"),
        }))
}

pub(crate) fn read_registration<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<crate::gis::types::PixelRegistration> {
    use crate::gis::types::PixelRegistration;
    let Some(value) = decoder.find_tag(Tag::GeoKeyDirectoryTag)? else {
        return Ok(PixelRegistration::Area);
    };
    let directory = value.into_u16_vec()
        .map_err(|err| GisError::InvalidCrs(err.to_string()))?;
    registration_from_geokeys(&directory)
}

pub(crate) fn registration_from_geokeys(
    directory: &[u16],
) -> GisResult<crate::gis::types::PixelRegistration> {
    use crate::gis::types::PixelRegistration;
    let invalid = || GisError::crs_message("invalid GeoKeyDirectoryTag");
    let count = usize::from(*directory.get(3).ok_or_else(invalid)?);
    let entries = directory.get(4..4 + 4 * count).ok_or_else(invalid)?;
    let mut registration = None;
    for entry in entries.chunks_exact(4).filter(|entry| entry[0] == 1025) {
        let value = match entry {
            [1025, 0, 1, 1] => PixelRegistration::Area,
            [1025, 0, 1, 2] => PixelRegistration::Point,
            _ => return Err(GisError::InvalidRaster(format!("invalid GTRasterTypeGeoKey: {entry:?}"))),
        };
        reject_if!(registration.replace(value).is_some() =>
            GisError::raster_message("duplicate GTRasterTypeGeoKey"));
    }
    Ok(registration.unwrap_or_default())
}

pub(crate) fn read_transform<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<Option<AffineTransform>> {
    if let Some(values) = decoder.find_tag(Tag::ModelTransformationTag)? {
        let values = values
            .into_f64_vec()
            .map_err(|err| GisError::InvalidTransform(err.to_string()))?;
        reject_if! {
            via GisError::InvalidTransform;
            values.len() != 16 =>
                format!("ModelTransformationTag must contain exactly 16 doubles, found {}", values.len()),
            values.iter().any(|value| !value.is_finite()) =>
                "ModelTransformationTag coefficients must be finite".to_string(),
            values[2] != 0.0
                || values[6] != 0.0
                || values[8] != 0.0
                || values[9] != 0.0
                || values[12] != 0.0
                || values[13] != 0.0
                || values[14] != 0.0
                || values[15] != 1.0 =>
                "ModelTransformationTag is not a finite 2D affine transform".to_string(),
        }
        let transform = AffineTransform::new([
            values[0], values[1], values[3], values[4], values[5], values[7],
        ])?;
        return Ok(Some(transform));
    }

    // Read both tags before deciding absence. A single tag is malformed
    // metadata, not the legacy local-coordinate fallback.
    repeat_calls! {
        bind [method decoder => find_tag;
            then (
                ?
                .map(|value| {
                    value
                        .into_f64_vec()
                        .map_err(|err| GisError::InvalidTransform(err.to_string()))
                })
                .transpose()?
            )
        ];
        pixel_scale => (Tag::ModelPixelScaleTag),
        tiepoints => (Tag::ModelTiepointTag),
    };
    let (pixel_scale, tiepoints) = match (pixel_scale, tiepoints) {
        (None, None) => return Ok(None),
        (Some(_), None) => {
            return Err(GisError::transform_message(
                "ModelPixelScaleTag is present but ModelTiepointTag is missing",
            ))
        }
        (None, Some(_)) => {
            return Err(GisError::transform_message(
                "ModelTiepointTag is present but ModelPixelScaleTag is missing",
            ))
        }
        (Some(pixel_scale), Some(tiepoints)) => (pixel_scale, tiepoints),
    };
    // The viewer supports exactly one 2D scale/tiepoint transform. Accepting
    // truncated or additional records would silently discard metadata and
    // make the selected placement ambiguous.
    reject_if!(pixel_scale.len() != 3 || tiepoints.len() != 6 => GisError::InvalidTransform(format!(
            "GeoTIFF pixel scale/tiepoint tags must contain exactly 3 and 6 doubles, found {} and {}",
            pixel_scale.len(),
            tiepoints.len()
        )));
    let scale_x = pixel_scale[0];
    let scale_y = pixel_scale[1];
    let raster_i = tiepoints[0];
    let raster_j = tiepoints[1];
    let model_x = tiepoints[3];
    let model_y = tiepoints[4];
    reject_if! {
        via GisError::InvalidTransform;
        pixel_scale.iter().any(|value| !value.is_finite())
            || tiepoints.iter().any(|value| !value.is_finite()) =>
            "GeoTIFF pixel scale/tiepoint coefficients must be finite".to_string(),
        scale_x <= 0.0 || scale_y <= 0.0 =>
            "GeoTIFF pixel scales must be positive (no mirrored or south-up transforms)".to_string(),
    }
    let transform = AffineTransform::new([
        scale_x,
        0.0,
        model_x - raster_i * scale_x,
        0.0,
        -scale_y,
        model_y + raster_j * scale_y,
    ])?;
    Ok(Some(transform))
}

pub(crate) fn read_crs<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<Option<(Option<String>, Option<HashMap<String, String>>)>> {
    let geo_ascii = decoder
        .find_tag(Tag::GeoAsciiParamsTag)?
        .map(|value| {
            value
                .into_string()
                .map_err(|err| GisError::InvalidCrs(err.to_string()))
        })
        .transpose()?;
    let directory = match decoder.find_tag(Tag::GeoKeyDirectoryTag)? {
        Some(value) => value
            .into_u16_vec()
            .map_err(|err| GisError::InvalidCrs(err.to_string()))?,
        None => {
            return Ok(match geo_ascii.as_deref() {
                Some(ascii) => {
                    let authority = iau_authority_from_ascii(ascii)?;
                    let wkt = validated_wkt_from_ascii(ascii)?;
                    option_if!(authority.is_some() || wkt.is_some() => (wkt, authority))
                }
                None => None,
            })
        }
    };
    reject_if!(
        directory.len() < 4 => GisError::crs_message("GeoKeyDirectoryTag is too short")
    );
    let entry_count = directory[3] as usize;
    reject_if!(directory.len() < 4 + entry_count * 4 =>
        GisError::crs_message("GeoKeyDirectoryTag entry count exceeds tag length"));

    let mut geographic_epsg = None;
    let mut projected_epsg = None;
    let mut iau_geographic_authority = None;
    let mut iau_projected_authority = None;
    let mut wkt = match geo_ascii.as_deref() {
        Some(ascii) => validated_wkt_from_ascii(ascii)?,
        None => None,
    };
    for entry in directory[4..4 + entry_count * 4].chunks_exact(4) {
        let key = entry[0];
        let tag_location = entry[1];
        let count = entry[2];
        let value_offset = entry[3];
        if tag_location == Tag::GeoAsciiParamsTag.to_u16() {
            if let Some(ascii) = &geo_ascii {
                if matches!(key, 1026 | 2049 | 3073) {
                    if let Some(value) = extract_ascii_range(ascii, value_offset, count) {
                        apply_if!(looks_like_wkt(&value) => wkt = Some(validate_wkt_structure(&value)?));
                        if let Some(authority) = iau_authority_from_ascii(&value)? {
                            apply_if!(key == 2049 =>
                                iau_geographic_authority = Some(authority);
                                otherwise iau_projected_authority = Some(authority));
                        }
                    }
                }
            }
            continue;
        }
        continue_if!(tag_location != 0 || count != 1);
        match key {
            2048 if value_offset != 0 && value_offset != 32767 => {
                geographic_epsg = Some(value_offset)
            }
            3072 if value_offset != 0 && value_offset != 32767 => {
                projected_epsg = Some(value_offset)
            }
            _ => {}
        }
    }

    let epsg = projected_epsg.or(geographic_epsg);
    if let Some(code) = epsg {
        // Metadata inspection does not imply reprojection support. Preserve any
        // finite GeoKey authority code verbatim; operations that transform
        // coordinates validate their supported CRS pairs at their own boundary.
        return Ok(Some((wkt, Some(authority_fields("EPSG", code)))));
    }
    apply_if! {
        let Some(authority) = iau_projected_authority.or(iau_geographic_authority) =>
            return Ok(Some((wkt, Some(authority)))),
        let Some(authority) = geo_ascii
            .as_deref()
            .map(iau_authority_from_ascii)
            .transpose()?
            .flatten() => return Ok(Some((wkt, Some(authority)))),
    }

    Ok(wkt.map(|wkt| (Some(wkt), None)))
}

/// Horizontal coordinate model declared by a GeoTIFF's GeoKeys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeoKeyModel {
    Projected,
    Geographic,
    Geocentric,
}

/// Read `GTModelTypeGeoKey` (1024), falling back to which CRS key is present:
/// a `ProjectedCSTypeGeoKey` (3072) means projected and a lone
/// `GeographicTypeGeoKey` (2048) means geographic. Returns `None` when there is
/// no GeoKey directory or it declares neither. Malformed directories also
/// return `None`; `read_crs` is the reader that rejects them.
pub(crate) fn read_geokey_model<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
) -> GisResult<Option<GeoKeyModel>> {
    let_or!(Some(value) = decoder.find_tag(Tag::GeoKeyDirectoryTag)? => return Ok(None));
    let directory = value
        .into_u16_vec()
        .map_err(|err| GisError::InvalidCrs(err.to_string()))?;
    let entry_count = directory.get(3).copied().unwrap_or(0) as usize;
    let_or!(Some(entries) = directory.get(4..4 + entry_count * 4) => return Ok(None));
    let mut model = None;
    let mut projected_key = false;
    let mut geographic_key = false;
    for entry in entries.chunks_exact(4) {
        continue_if!(entry[1] != 0 || entry[2] != 1);
        match (entry[0], entry[3]) {
            (1024, 1) => model = Some(GeoKeyModel::Projected),
            (1024, 2) => model = Some(GeoKeyModel::Geographic),
            (1024, 3) => model = Some(GeoKeyModel::Geocentric),
            (2048, code) if code != 0 => geographic_key = true,
            (3072, code) if code != 0 => projected_key = true,
            _ => {}
        }
    }
    Ok(model.or(select_value! {
        projected_key => Some(GeoKeyModel::Projected),
        geographic_key => Some(GeoKeyModel::Geographic);
        otherwise None,
    }))
}

fn authority_fields(name: &str, code: impl ToString) -> HashMap<String, String> {
    HashMap::from([
        ("name".to_owned(), name.to_owned()),
        ("code".to_owned(), code.to_string()),
    ])
}

fn iau_authority_from_ascii(ascii: &str) -> GisResult<Option<HashMap<String, String>>> {
    let segments = ascii
        .trim_matches(char::from(0))
        .trim()
        .split('|')
        .map(str::trim);
    for segment in segments.clone() {
        if let Some((name, code)) = segment.split_once(':') {
            return_if!(name.eq_ignore_ascii_case("IAU")
                && !code.is_empty()
                && code.bytes().all(|ch| ch.is_ascii_digit()) =>
                Ok(Some(authority_fields("IAU", code))));
        }
    }

    for segment in segments {
        let upper = segment.to_ascii_uppercase();
        let moon = upper.contains("MOON (2015)");
        let ographic = upper.contains("/ OGRAPHIC");
        if !(moon || upper.contains("MARS (2015)")) || !(ographic || upper.contains("/ OCENTRIC")) {
            continue;
        }
        // An explicit numeric IAU citation already took precedence above.
        return_if!(segment.contains(':') => Ok(None));
        let (eqc_180, eqc, north, south, geographic) = select_value! {
            ographic => (49916, 49911, 49931, 49936, 49901),
            moon => (30115, 30110, 30130, 30135, 30100),
            upper.contains(" - SPHERE") => (49915, 49910, 49930, 49935, 49900);
            otherwise (49917, 49912, 49932, 49937, 49902),
        };
        let code = if upper.contains("EQUIRECTANGULAR, CLON = 180") {
            eqc_180
        } else if upper.contains("EQUIRECTANGULAR") {
            eqc
        } else if upper.contains("NORTH POLAR") {
            north
        } else if upper.contains("SOUTH POLAR") {
            south
        } else if upper.starts_with("GCS NAME =") {
            geographic
        } else {
            return Err(GisError::InvalidCrs(format!(
                "unsupported IAU planetary citation {segment:?}"
            )));
        };
        return Ok(Some(authority_fields("IAU", code)));
    }
    Ok(None)
}

fn extract_ascii_range(ascii: &str, offset: u16, count: u16) -> Option<String> {
    let start = offset as usize;
    let end = start.checked_add(count as usize)?;
    let bytes = ascii.as_bytes();
    return_if!(start >= bytes.len() || end > bytes.len() => None);
    Some(
        String::from_utf8_lossy(&bytes[start..end])
            .trim_matches(char::from(0))
            .trim_matches('|')
            .trim()
            .to_string(),
    )
}

fn extract_wkt_from_ascii(ascii: &str) -> Option<String> {
    ascii
        .split('|')
        .map(str::trim)
        .find(|value| looks_like_wkt(value))
        .map(str::to_string)
}

fn validated_wkt_from_ascii(ascii: &str) -> GisResult<Option<String>> {
    extract_wkt_from_ascii(ascii)
        .map(|wkt| validate_wkt_structure(&wkt))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::{
        iau_authority_from_ascii, read_crs, read_geokey_model, read_transform, GeoKeyModel,
    };
    use std::io::Cursor;
    use tiff::decoder::Decoder;
    use tiff::encoder::{colortype, TiffEncoder};
    use tiff::tags::Tag;

    #[test]
    fn unsupported_iau_citation_is_preserved_for_metadata_only_reads() {
        let authority = iau_authority_from_ascii(
            "IAU:30199|GCS Name = IAU:30199|Ellipsoid = Moon_2000_IAU_IAG|",
        )
        .unwrap()
        .expect("numeric IAU citation");
        assert_eq!(authority.get("name").map(String::as_str), Some("IAU"));
        assert_eq!(authority.get("code").map(String::as_str), Some("30199"));
    }

    #[test]
    fn gdal_iau_2015_citations_resolve_to_curated_codes() {
        let cases = [
            ("GCS Name = Moon (2015) - Sphere / Ocentric|", "30100"),
            (
                "Moon (2015) - Sphere / Ocentric / Equirectangular, clon = 180|",
                "30115",
            ),
            (
                "Mars (2015) / Ocentric / Equirectangular, clon = 0|",
                "49912",
            ),
            ("Mars (2015) - Sphere / Ocentric / North Polar|", "49930"),
            ("Mars (2015) / Ocentric / South Polar|", "49937"),
            ("Mars (2015) / Ographic / North Polar|", "49931"),
        ];
        for (citation, expected) in cases {
            let authority = iau_authority_from_ascii(citation).unwrap().unwrap();
            assert_eq!(authority.get("code").map(String::as_str), Some(expected));
        }
        assert!(iau_authority_from_ascii("Mars (2015) / Ocentric / Orthographic|").is_err());
    }

    #[test]
    fn iau_citation_uses_geokey_ascii_offset() {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
            let mut image = encoder.new_image::<colortype::Gray8>(1, 1).unwrap();
            image
                .encoder()
                .write_tag(Tag::GeoAsciiParamsTag, "unrelated|IAU:30115|")
                .unwrap();
            let geokeys = [1_u16, 1, 0, 1, 3073, 34737, 10, 10];
            image
                .encoder()
                .write_tag(Tag::GeoKeyDirectoryTag, &geokeys[..])
                .unwrap();
            image.write_data(&[0]).unwrap();
        }
        bytes.set_position(0);
        let mut decoder = Decoder::new(bytes).unwrap();
        let (_, authority) = read_crs(&mut decoder).unwrap().unwrap();
        let authority = authority.unwrap();
        assert_eq!(authority.get("name").map(String::as_str), Some("IAU"));
        assert_eq!(authority.get("code").map(String::as_str), Some("30115"));
    }

    #[test]
    fn geoascii_only_iau_preserves_defining_wkt() {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
            let mut image = encoder.new_image::<colortype::Gray8>(1, 1).unwrap();
            image
                .encoder()
                .write_tag(
                    Tag::GeoAsciiParamsTag,
                    "PROJCRS[\"Unknown lunar projection\"]|IAU:30199|",
                )
                .unwrap();
            image.write_data(&[0]).unwrap();
        }
        bytes.set_position(0);
        let mut decoder = Decoder::new(bytes).unwrap();
        let (wkt, authority) = read_crs(&mut decoder).unwrap().unwrap();
        assert_eq!(
            wkt.as_deref(),
            Some("PROJCRS[\"Unknown lunar projection\"]")
        );
        assert_eq!(
            authority.unwrap().get("code").map(String::as_str),
            Some("30199")
        );
    }

    #[test]
    fn projected_iau_citation_wins_over_base_geodetic_citation() {
        let projected = "Mars (2015) / Ocentric / Equirectangular, clon = 0|";
        let geographic = "GCS Name = Mars (2015) / Ocentric|";
        let ascii = format!("{projected}{geographic}");
        let projected_count = u16::try_from(projected.len()).unwrap();
        let geographic_count = u16::try_from(geographic.len()).unwrap();
        let geokeys = [
            1_u16,
            1,
            0,
            2,
            1026,
            34737,
            projected_count,
            0,
            2049,
            34737,
            geographic_count,
            projected_count,
        ];
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
            let mut image = encoder.new_image::<colortype::Gray8>(1, 1).unwrap();
            image
                .encoder()
                .write_tag(Tag::GeoAsciiParamsTag, ascii.as_str())
                .unwrap();
            image
                .encoder()
                .write_tag(Tag::GeoKeyDirectoryTag, &geokeys[..])
                .unwrap();
            image.write_data(&[0]).unwrap();
        }
        bytes.set_position(0);
        let mut decoder = Decoder::new(bytes).unwrap();
        let (_, authority) = read_crs(&mut decoder).unwrap().unwrap();
        let authority = authority.unwrap();
        assert_eq!(authority.get("code").map(String::as_str), Some("49912"));
    }

    fn decoder_with_tags(
        pixel_scale: Option<&[f64]>,
        tiepoint: Option<&[f64]>,
        matrix: Option<&[f64]>,
        epsg: Option<u16>,
    ) -> Decoder<Cursor<Vec<u8>>> {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
            let mut image = encoder.new_image::<colortype::Gray8>(1, 1).unwrap();
            if let Some(values) = pixel_scale {
                image
                    .encoder()
                    .write_tag(Tag::ModelPixelScaleTag, values)
                    .unwrap();
            }
            if let Some(values) = tiepoint {
                image
                    .encoder()
                    .write_tag(Tag::ModelTiepointTag, values)
                    .unwrap();
            }
            if let Some(values) = matrix {
                image
                    .encoder()
                    .write_tag(Tag::ModelTransformationTag, values)
                    .unwrap();
            }
            if let Some(code) = epsg {
                let geokeys = [1_u16, 1, 0, 1, 3072, 0, 1, code];
                image
                    .encoder()
                    .write_tag(Tag::GeoKeyDirectoryTag, &geokeys[..])
                    .unwrap();
            }
            image.write_data(&[0]).unwrap();
        }
        bytes.set_position(0);
        Decoder::new(bytes).unwrap()
    }

    fn valid_matrix() -> [f64; 16] {
        [
            2.0,
            0.0,
            0.0,
            500_000.0,
            0.0,
            -3.0,
            0.0,
            5_500_000.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }

    #[test]
    fn transform_absence_is_the_only_local_fallback() {
        let mut decoder = decoder_with_tags(None, None, None, None);
        assert_eq!(read_transform(&mut decoder).unwrap(), None);
    }

    #[test]
    fn paired_scale_and_tiepoint_produce_north_up_affine() {
        let mut decoder = decoder_with_tags(
            Some(&[2.0, 3.0, 0.0]),
            Some(&[0.0, 0.0, 0.0, 500_000.0, 5_500_000.0, 0.0]),
            None,
            None,
        );
        assert_eq!(
            read_transform(&mut decoder).unwrap().unwrap().tuple(),
            (2.0, 0.0, 500_000.0, 0.0, -3.0, 5_500_000.0)
        );
    }

    #[test]
    fn partial_scale_or_tiepoint_metadata_is_rejected() {
        let mut scale_only = decoder_with_tags(Some(&[1.0, 1.0, 0.0]), None, None, None);
        assert!(read_transform(&mut scale_only).is_err());
        let mut tiepoint_only =
            decoder_with_tags(None, Some(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), None, None);
        assert!(read_transform(&mut tiepoint_only).is_err());
    }

    #[test]
    fn every_rejected_scale_tiepoint_shape_leaves_resource_ledger_exactly_stable() {
        let before = crate::core::resource_tracker::ledger_snapshot();
        let cases: &[(Option<&[f64]>, Option<&[f64]>)] = &[
            (Some(&[1.0, 1.0]), Some(&[0.0; 6])),
            (Some(&[1.0, 1.0, 0.0, 9.0]), Some(&[0.0; 6])),
            (Some(&[1.0, 1.0, 0.0]), Some(&[0.0; 5])),
            (Some(&[1.0, 1.0, 0.0]), Some(&[0.0; 12])),
            (Some(&[f64::NAN, 1.0, 0.0]), Some(&[0.0; 6])),
            (Some(&[-1.0, 1.0, 0.0]), Some(&[0.0; 6])),
            (Some(&[1.0, 0.0, 0.0]), Some(&[0.0; 6])),
        ];
        for (pixel_scale, tiepoint) in cases {
            let mut decoder = decoder_with_tags(*pixel_scale, *tiepoint, None, None);
            assert!(read_transform(&mut decoder).is_err());
            let after = crate::core::resource_tracker::ledger_snapshot();
            assert_eq!(
                after.current_host_visible_bytes,
                before.current_host_visible_bytes
            );
            assert_eq!(
                after.current_device_local_bytes,
                before.current_device_local_bytes
            );
            assert_eq!(after.by_label, before.by_label);
        }
    }

    #[test]
    fn transformation_length_must_be_exactly_sixteen() {
        for len in [15, 17] {
            let values = vec![0.0; len];
            let mut decoder = decoder_with_tags(None, None, Some(&values), None);
            assert!(
                read_transform(&mut decoder).is_err(),
                "accepted length {len}"
            );
        }
    }

    #[test]
    fn malformed_transformations_are_rejected_but_orientation_is_metadata() {
        let mut rejected_cases = Vec::new();
        let mut non_finite = valid_matrix();
        non_finite[0] = f64::NAN;
        rejected_cases.push(non_finite);
        let mut zero_span = valid_matrix();
        zero_span[0] = 0.0;
        rejected_cases.push(zero_span);

        for matrix in rejected_cases {
            let mut decoder = decoder_with_tags(None, None, Some(&matrix), None);
            assert!(read_transform(&mut decoder).is_err(), "accepted {matrix:?}");
        }

        let mut accepted_cases = Vec::new();
        let mut mirrored = valid_matrix();
        mirrored[0] = -2.0;
        accepted_cases.push(mirrored);
        let mut south_up = valid_matrix();
        south_up[5] = 3.0;
        accepted_cases.push(south_up);
        let mut rotated = valid_matrix();
        rotated[1] = 0.25;
        accepted_cases.push(rotated);
        let mut sheared = valid_matrix();
        sheared[4] = 0.25;
        accepted_cases.push(sheared);

        for matrix in accepted_cases {
            let mut decoder = decoder_with_tags(None, None, Some(&matrix), None);
            assert!(read_transform(&mut decoder).is_ok(), "rejected {matrix:?}");
        }
    }

    #[test]
    fn valid_transform_without_crs_is_unlabeled_cartesian() {
        let matrix = valid_matrix();
        let mut decoder = decoder_with_tags(None, None, Some(&matrix), None);
        assert!(read_transform(&mut decoder).unwrap().is_some());
        assert!(read_crs(&mut decoder).unwrap().is_none());
    }

    #[test]
    fn arbitrary_epsg_authority_is_preserved_without_invented_wkt() {
        let matrix = valid_matrix();
        let mut decoder = decoder_with_tags(None, None, Some(&matrix), Some(32633));
        assert!(read_transform(&mut decoder).unwrap().is_some());
        let (wkt, authority) = read_crs(&mut decoder).unwrap().unwrap();
        assert!(wkt.is_none());
        let authority = authority.unwrap();
        assert_eq!(authority.get("name").map(String::as_str), Some("EPSG"));
        assert_eq!(authority.get("code").map(String::as_str), Some("32633"));
    }

    fn decoder_with_geokeys(geokeys: Option<&[u16]>) -> Decoder<Cursor<Vec<u8>>> {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = TiffEncoder::new(&mut bytes).unwrap();
            let mut image = encoder.new_image::<colortype::Gray8>(1, 1).unwrap();
            if let Some(geokeys) = geokeys {
                image
                    .encoder()
                    .write_tag(Tag::GeoKeyDirectoryTag, geokeys)
                    .unwrap();
            }
            image.write_data(&[0]).unwrap();
        }
        bytes.set_position(0);
        Decoder::new(bytes).unwrap()
    }

    #[test]
    fn geokey_model_prefers_model_type_then_crs_key() {
        let cases: [(&[u16], Option<GeoKeyModel>); 6] = [
            // GDAL EPSG:4326: model type 2 plus GeographicTypeGeoKey.
            (
                &[1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326],
                Some(GeoKeyModel::Geographic),
            ),
            (
                &[1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, 32610],
                Some(GeoKeyModel::Projected),
            ),
            (&[1, 1, 0, 1, 1024, 0, 1, 3], Some(GeoKeyModel::Geocentric)),
            // No model type: a lone geographic key is geographic ...
            (&[1, 1, 0, 1, 2048, 0, 1, 4326], Some(GeoKeyModel::Geographic)),
            // ... but a projected key wins over its base geographic CRS.
            (
                &[1, 1, 0, 2, 2048, 0, 1, 4326, 3072, 0, 1, 32610],
                Some(GeoKeyModel::Projected),
            ),
            (&[1, 1, 0, 1, 1025, 0, 1, 1], None),
        ];
        for (geokeys, expected) in cases {
            let mut decoder = decoder_with_geokeys(Some(geokeys));
            assert_eq!(read_geokey_model(&mut decoder).unwrap(), expected, "{geokeys:?}");
        }
        let mut decoder = decoder_with_geokeys(None);
        assert_eq!(read_geokey_model(&mut decoder).unwrap(), None);
        let mut decoder = decoder_with_geokeys(Some(&[1, 1, 0, 9, 1024, 0, 1, 2]));
        assert_eq!(read_geokey_model(&mut decoder).unwrap(), None);
    }
}
