//! COPC chunk decoding: uncompressed point parsing and LAZ decompression.

use super::error::{PointCloudError, PointCloudResult};
use super::{CopcHeader, PointData};

/// Decode a chunk of point data, dispatching to LAZ decompression if needed.
pub(crate) fn decode_chunk(
    data: &[u8],
    point_count: u32,
    header: &CopcHeader,
    laz_vlr_data: Option<&[u8]>,
) -> PointCloudResult<PointData> {
    if point_count == 0 {
        return Ok(PointData::default());
    }
    // A compressed chunk can be larger than its raw records, particularly
    // for a small leaf. Use the file's encoding, not the chunk length.
    if header.point_format & 0x80 != 0 || laz_vlr_data.is_some() {
        decompress_laz_chunk(data, point_count, header, laz_vlr_data)
    } else {
        parse_uncompressed_points(data, point_count, header)
    }
}

/// Read the same LAS point formats and scale/offset rules as the sequential reader.
pub(crate) fn parse_uncompressed_points(
    data: &[u8],
    point_count: u32,
    header: &CopcHeader,
) -> PointCloudResult<PointData> {
    let invalid = |e: las::Error| PointCloudError::InvalidCopc(e.to_string());
    let format = las::point::Format::new(header.point_format & 0x3f).map_err(invalid)?;
    let stride = usize::from(header.point_record_length);
    let count = point_count as usize;
    if stride < usize::from(format.len()) || count > data.len() / stride {
        return Err(PointCloudError::InvalidCopc(
            "Truncated LAS point records".into(),
        ));
    }
    let axis = |i| las::Transform {
        scale: header.scale[i],
        offset: header.offset[i],
    };
    let transforms = las::Vector {
        x: axis(0),
        y: axis(1),
        z: axis(2),
    };
    let mut points = PointData::default();
    points.positions.reserve(3 * count);
    for record in data.chunks_exact(stride).take(count) {
        let raw = las::raw::Point::read_from(record, &format).map_err(invalid)?;
        points.push_las(las::Point::new(raw, &transforms));
    }
    Ok(points)
}

#[cfg(not(feature = "copc_laz"))]
fn decompress_laz_chunk(
    _: &[u8],
    _: u32,
    _: &CopcHeader,
    _: Option<&[u8]>,
) -> PointCloudResult<PointData> {
    Err(PointCloudError::InvalidLaz(
        "LAZ decompression requires the 'copc_laz' Cargo feature. \
         Rebuild with: maturin develop --release --features copc_laz"
            .into(),
    ))
}

/// A COPC node starts at the first point of a LAS 1.4 layered chunk.
/// The file-level decoder expects a separate chunk table before that point.
#[cfg(feature = "copc_laz")]
fn decompress_laz_chunk(
    compressed: &[u8],
    point_count: u32,
    header: &CopcHeader,
    laz_vlr_data: Option<&[u8]>,
) -> PointCloudResult<PointData> {
    use laz::record::{LayeredPointRecordDecompressor, RecordDecompressor};

    let vlr_bytes = laz_vlr_data.ok_or_else(|| {
        PointCloudError::InvalidLaz("Data is LAZ-compressed but no laszip VLR found in file".into())
    })?;
    let invalid = |e: laz::LasZipError| PointCloudError::InvalidLaz(e.to_string());
    let vlr = laz::LazVlr::read_from(vlr_bytes).map_err(invalid)?;
    let mut decompressor = LayeredPointRecordDecompressor::new(std::io::Cursor::new(compressed));
    decompressor.set_fields_from(vlr.items()).map_err(invalid)?;
    let stride = decompressor.record_size();
    if stride == 0
        || stride != usize::from(header.point_record_length)
        || compressed.get(stride..stride + 4) != Some(point_count.to_le_bytes().as_slice())
        || u64::from(point_count) > header.point_count
    {
        return Err(PointCloudError::InvalidLaz(
            "Chunk point count or record length disagrees with the COPC index".into(),
        ));
    }
    let mut decompressed = vec![0; point_count as usize * stride];
    decompressor
        .decompress_many(&mut decompressed)
        .map_err(|e| PointCloudError::InvalidLaz(format!("LAZ decompression failed: {}", e)))?;

    parse_uncompressed_points(&decompressed, point_count, header)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(point_format: u8, record_len: u16) -> CopcHeader {
        CopcHeader {
            point_count: 1,
            point_format,
            point_record_length: record_len,
            scale: [0.01, 0.01, 0.01],
            offset: [100.0, 200.0, 300.0],
            min_bounds: [0.0; 3],
            max_bounds: [0.0; 3],
            num_vlrs: 0,
        }
    }

    fn write_xyz(record: &mut [u8], x: i32, y: i32, z: i32) {
        record[0..4].copy_from_slice(&x.to_le_bytes());
        record[4..8].copy_from_slice(&y.to_le_bytes());
        record[8..12].copy_from_slice(&z.to_le_bytes());
    }

    fn write_rgb16(record: &mut [u8], offset: usize, r: u16, g: u16, b: u16) {
        record[offset..offset + 2].copy_from_slice(&r.to_le_bytes());
        record[offset + 2..offset + 4].copy_from_slice(&g.to_le_bytes());
        record[offset + 4..offset + 6].copy_from_slice(&b.to_le_bytes());
    }

    #[test]
    fn parses_legacy_format3_attributes_and_rgb() {
        let mut record = vec![0u8; 34];
        write_xyz(&mut record, 100, 200, 300);
        record[12..14].copy_from_slice(&42u16.to_le_bytes());
        record[15] = 2;
        write_rgb16(&mut record, 28, 0xffff, 0x8000, 0x0000);

        let data = parse_uncompressed_points(&record, 1, &header(3, 34)).unwrap();

        assert_eq!(data.positions, vec![101.0, 202.0, 303.0]);
        assert_eq!(data.intensities, Some(vec![42]));
        assert_eq!(data.classifications, Some(vec![2]));
        assert_eq!(data.colors, Some(vec![255, 128, 0]));
    }

    #[test]
    fn parses_las14_format7_classification_and_rgb_offsets() {
        let mut record = vec![0u8; 36];
        write_xyz(&mut record, 1, 2, 3);
        record[12..14].copy_from_slice(&7u16.to_le_bytes());
        record[16] = 6;
        write_rgb16(&mut record, 30, 0x4000, 0x2000, 0xffff);

        let data = parse_uncompressed_points(&record, 1, &header(7, 36)).unwrap();

        assert_eq!(data.intensities, Some(vec![7]));
        assert_eq!(data.classifications, Some(vec![6]));
        assert_eq!(data.colors, Some(vec![64, 32, 255]));
    }
}
