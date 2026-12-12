//! PNTS (Point Cloud) payload parser

use super::{error::{Tiles3dError, Tiles3dResult}, byte_offset, tile_bytes, TileTables};
use crate::util::decode_chunks;
#[cfg(test)]
use bytemuck::Zeroable;
use std::path::Path;

tile_header!(
    PntsHeader,
    "PNTS file header (28 bytes)",
    r#"Magic bytes "pnts""#
);

/// Decoded PNTS payload
#[derive(Debug)]
pub struct PntsPayload {
    /// Header information
    pub header: PntsHeader,
    /// Number of points
    pub points_length: u32,
    /// Point positions (3 f64 values per point, relative to RTC_CENTER if present).
    /// The PNTS `POSITION` payload is f32 by specification, but decoding it
    /// into f64 prevents later Earth-scale metadata from being narrowed.
    pub positions: Vec<f64>,
    /// RGB colors (3 u8 per point, optional)
    pub colors: Option<Vec<u8>>,
    /// RGBA colors (4 u8 per point, optional)
    pub colors_rgba: Option<Vec<u8>>,
    /// Normals (3 floats per point, optional)
    pub normals: Option<Vec<f32>>,
    /// Batch IDs (optional)
    pub batch_ids: Option<Vec<u32>>,
    /// RTC (Relative-To-Center) offset, if present
    pub rtc_center: Option<[f64; 3]>,
    /// Quantized volume offset (for POSITION_QUANTIZED)
    pub quantized_volume_offset: Option<[f64; 3]>,
    /// Quantized volume scale (for POSITION_QUANTIZED)
    pub quantized_volume_scale: Option<[f64; 3]>,
    /// Feature table JSON (for additional properties)
    pub feature_table: serde_json::Value,
    /// Batch table JSON (optional)
    pub batch_table: Option<serde_json::Value>,
}

impl PntsPayload {
    /// Get number of points
    pub fn point_count(&self) -> usize {
        self.points_length as usize
    }

    /// Check if colors are available
    pub fn has_colors(&self) -> bool {
        self.colors.is_some() || self.colors_rgba.is_some()
    }

    /// Check if normals are available
    pub fn has_normals(&self) -> bool {
        self.normals.is_some()
    }

    /// Get world-space positions (applies RTC_CENTER if present)
    pub fn world_positions(&self) -> Vec<f64> {
        if let Some(rtc) = self.rtc_center {
            crate::util::flat_map_collect(self.positions.chunks(3), |p| {
                [p[0] + rtc[0], p[1] + rtc[1], p[2] + rtc[2]]
            })
        } else {
            self.positions.clone()
        }
    }

    /// Convert absolute PNTS positions to GPU-ready anchor-relative data.
    /// This is deliberately the only path from decoded world coordinates to
    /// f32 render vertices.
    pub fn render_positions(&self, anchor: &crate::camera::Anchor) -> Vec<f32> {
        crate::util::flat_map_collect(self.world_positions().chunks_exact(3), |point| {
            let relative = anchor.to_render_f32(crate::geo::units::SceneCoord::scene(
                glam::DVec3::new(point[0], point[1], point[2]),
            ));
            [relative.x, relative.y, relative.z]
        })
    }
}

/// Decode a PNTS file from bytes
pub fn decode_pnts(data: &[u8]) -> Tiles3dResult<PntsPayload> {
    let (header, tables) = PntsHeader::read(data, b"pnts", Tiles3dError::InvalidPnts)?;
    let TileTables { feature_table, feature_binary, batch_table, .. } = tables;

    // Extract points length
    let points_length = feature_table
        .get("POINTS_LENGTH")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| Tiles3dError::InvalidPnts("Missing POINTS_LENGTH".into()))?
        as u32;

    let rtc_center = table_vec3(&feature_table, "RTC_CENTER");
    let positions = extract_positions(&feature_table, feature_binary, points_length)?;
    let quantized_volume_offset = table_vec3(&feature_table, "QUANTIZED_VOLUME_OFFSET");
    let quantized_volume_scale = table_vec3(&feature_table, "QUANTIZED_VOLUME_SCALE");

    // Extract colors (RGB or RGBA)
    let colors = extract_colors(&feature_table, feature_binary, points_length, "RGB", 3);
    let colors_rgba = extract_colors(&feature_table, feature_binary, points_length, "RGBA", 4);

    // Extract normals
    let normals = extract_normals(&feature_table, feature_binary, points_length);

    // Extract batch IDs
    let batch_ids = extract_batch_ids(&feature_table, feature_binary, points_length);

    Ok(PntsPayload {
        header,
        points_length,
        positions,
        colors,
        colors_rgba,
        normals,
        batch_ids,
        rtc_center,
        quantized_volume_offset,
        quantized_volume_scale,
        feature_table,
        batch_table,
    })
}

/// Load and decode a PNTS file from path
pub fn load_pnts<P: AsRef<Path>>(path: P) -> Tiles3dResult<PntsPayload> {
    let data = std::fs::read(path)?;
    decode_pnts(&data)
}

fn table_vec3(table: &serde_json::Value, name: &str) -> Option<[f64; 3]> {
    let_or!([x, y, z] = table.get(name)?.as_array()?.as_slice() => return None);
    Some([x.as_f64()?, y.as_f64()?, z.as_f64()?])
}

fn quantized_volume_components(table: &serde_json::Value, name: &str, fallback: f64) -> [f64; 3] {
    let values = table.get(name).and_then(serde_json::Value::as_array);
    std::array::from_fn(|index| {
        values
            .and_then(|array| array.get(index))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(fallback)
    })
}

fn extract_positions(ft: &serde_json::Value, bin: &[u8], count: u32) -> Tiles3dResult<Vec<f64>> {
    // Try POSITION first (float32 x 3)
    if let Some(position) = ft.get("POSITION") {
        let bytes = tile_bytes(bin, byte_offset(position), count as usize, 3 * 4)
            .ok_or_else(|| Tiles3dError::InvalidPnts("POSITION buffer overrun".into()))?;
        return Ok(crate::util::map_collect(decode_chunks(bytes, f32::from_le_bytes), f64::from));
    }

    // Try POSITION_QUANTIZED (uint16 x 3, needs dequantization)
    if let Some(position) = ft.get("POSITION_QUANTIZED") {
        let bytes = tile_bytes(bin, byte_offset(position), count as usize, 3 * 2)
            .ok_or_else(|| Tiles3dError::InvalidPnts("POSITION_QUANTIZED buffer overrun".into()))?;
        let vol_offset = quantized_volume_components(ft, "QUANTIZED_VOLUME_OFFSET", 0.0);
        let vol_scale = quantized_volume_components(ft, "QUANTIZED_VOLUME_SCALE", 1.0);
        return Ok(decode_chunks(bytes, u16::from_le_bytes)
            .enumerate()
            .map(|(index, quantized)| {
                let axis = index % 3;
                let normalized = f64::from(quantized) / 65535.0;
                vol_offset[axis] + normalized * vol_scale[axis]
            })
            .collect());
    }

    Err(Tiles3dError::InvalidPnts(
        "No POSITION or POSITION_QUANTIZED found".into(),
    ))
}

fn extract_colors(
    ft: &serde_json::Value,
    bin: &[u8],
    count: u32,
    semantic: &str,
    components: usize,
) -> Option<Vec<u8>> {
    Some(tile_bytes(bin, byte_offset(ft.get(semantic)?), count as usize, components)?.to_vec())
}

fn extract_normals(ft: &serde_json::Value, bin: &[u8], count: u32) -> Option<Vec<f32>> {
    // Try NORMAL (float32 x 3)
    if let Some(normal) = ft.get("NORMAL") {
        let bytes = tile_bytes(bin, byte_offset(normal), count as usize, 3 * 4)?;
        return Some(decode_chunks(bytes, f32::from_le_bytes).collect());
    }

    // Try NORMAL_OCT16P (oct-encoded uint8 x 2)
    let normal = ft.get("NORMAL_OCT16P")?;
    let bytes = tile_bytes(bin, byte_offset(normal), count as usize, 2)?;
    let mut normals = Vec::with_capacity(count as usize * 3);
    for [x, y] in decode_chunks(bytes, std::convert::identity) {
        let (nx, ny, nz) = decode_oct16p(x, y);
        normals.extend_from_slice(&[nx, ny, nz]);
    }
    Some(normals)
}

fn extract_batch_ids(ft: &serde_json::Value, bin: &[u8], count: u32) -> Option<Vec<u32>> {
    let batch_info = ft.get("BATCH_ID")?;
    let offset = byte_offset(batch_info);
    let bytes = |width| tile_bytes(bin, offset, count as usize, width);
    let component_type = batch_info
        .get("componentType")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("UNSIGNED_SHORT");

    match component_type {
        "UNSIGNED_BYTE" => Some(bytes(1)?.iter().copied().map(u32::from).collect()),
        "UNSIGNED_SHORT" => Some(
            crate::util::map_collect(decode_chunks(bytes(2)?, u16::from_le_bytes), u32::from),
        ),
        "UNSIGNED_INT" => Some(decode_chunks(bytes(4)?, u32::from_le_bytes).collect()),
        _ => None,
    }
}

/// Decode oct16p encoded normal
fn decode_oct16p(x: u8, y: u8) -> (f32, f32, f32) {
    let fx = (x as f32 / 255.0) * 2.0 - 1.0;
    let fy = (y as f32 / 255.0) * 2.0 - 1.0;
    let fz = 1.0 - fx.abs() - fy.abs();

    let (fx, fy) = if fz < 0.0 {
        let sign_x = if fx >= 0.0 { 1.0 } else { -1.0 };
        let sign_y = if fy >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - fy.abs()) * sign_x, (1.0 - fx.abs()) * sign_y)
    } else {
        (fx, fy)
    };

    let len = (fx * fx + fy * fy + fz * fz).sqrt();
    (fx / len, fy / len, fz / len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtc_world_positions_preserve_earth_scale_offsets_in_f64() {
        let payload = PntsPayload {
            header: PntsHeader::zeroed(),
            points_length: 1,
            positions: vec![0.000_25, 0.0, 0.0],
            colors: None,
            colors_rgba: None,
            normals: None,
            batch_ids: None,
            rtc_center: Some([6_378_137.0, 0.0, 0.0]),
            quantized_volume_offset: None,
            quantized_volume_scale: None,
            feature_table: serde_json::Value::Null,
            batch_table: None,
        };
        let world = payload.world_positions();
        assert!((world[0] - 6_378_137.000_25).abs() < 1e-9);

        let mut anchor = crate::camera::Anchor::new();
        anchor.rebase_if_needed(glam::DVec3::new(6_378_137.0, 0.0, 0.0));
        let render = payload.render_positions(&anchor);
        assert!((render[0] - 0.000_25).abs() < 1e-6);
    }
}
