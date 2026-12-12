//! B3DM (Batched 3D Model) payload parser

use super::{error::{Tiles3dError, Tiles3dResult}, byte_offset, tile_bytes, TileTables};
use crate::util::{bytes_at, decode_chunks};
use std::path::Path;

tile_header!(
    B3dmHeader,
    "B3DM file header (28 bytes)",
    r#"Magic bytes "b3dm""#
);

/// Decoded B3DM payload
#[derive(Debug)]
pub struct B3dmPayload {
    /// Header information
    pub header: B3dmHeader,
    /// Feature table JSON (parsed)
    pub feature_table: serde_json::Value,
    /// Batch table JSON (parsed, if present)
    pub batch_table: Option<serde_json::Value>,
    /// Vertex positions (3 floats per vertex)
    pub positions: Vec<f32>,
    /// Vertex normals (3 floats per vertex, optional)
    pub normals: Option<Vec<f32>>,
    /// Vertex colors (4 u8 per vertex, RGBA, optional)
    pub colors: Option<Vec<u8>>,
    /// Triangle indices
    pub indices: Vec<u32>,
    /// Batch IDs per vertex (optional)
    pub batch_ids: Option<Vec<u32>>,
}

impl B3dmPayload {
    /// Number of vertices
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    /// Number of triangles
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Decode a B3DM file from bytes
pub fn decode_b3dm(data: &[u8]) -> Tiles3dResult<B3dmPayload> {
    let (header, tables) = B3dmHeader::read(data, b"b3dm", Tiles3dError::InvalidB3dm)?;
    let TileTables { feature_table, batch_table, remaining, .. } = tables;

    // Skip batch table binary. The remaining data is glTF (binary or embedded).
    let gltf_data = remaining
        .get(header.batch_table_binary_byte_length as usize..)
        .ok_or_else(|| Tiles3dError::InvalidB3dm("Batch table binary buffer overrun".into()))?;

    // Parse glTF and extract geometry
    let (positions, normals, colors, indices, batch_ids) = parse_gltf_geometry(gltf_data)?;

    Ok(B3dmPayload {
        header,
        feature_table,
        batch_table,
        positions,
        normals,
        colors,
        indices,
        batch_ids,
    })
}

/// Load and decode a B3DM file from path
pub fn load_b3dm<P: AsRef<Path>>(path: P) -> Tiles3dResult<B3dmPayload> {
    let data = std::fs::read(path)?;
    decode_b3dm(&data)
}

/// Parse glTF geometry (simplified - handles common cases)
fn parse_gltf_geometry(
    data: &[u8],
) -> Tiles3dResult<(
    Vec<f32>,
    Option<Vec<f32>>,
    Option<Vec<u8>>,
    Vec<u32>,
    Option<Vec<u32>>,
)> {
    reject_if!(data.len() < 12 => Tiles3dError::InvalidGltf("glTF data too small".into()));

    // Check for binary glTF (GLB)
    let is_glb = data.len() >= 4 && &data[0..4] == b"glTF";

    if is_glb {
        parse_glb_geometry(data)
    } else {
        // Embedded JSON glTF - try to parse as JSON
        Err(Tiles3dError::Unsupported(
            "Embedded JSON glTF not yet supported, use GLB".into(),
        ))
    }
}

/// Parse GLB (binary glTF) geometry
fn parse_glb_geometry(
    data: &[u8],
) -> Tiles3dResult<(
    Vec<f32>,
    Option<Vec<f32>>,
    Option<Vec<u8>>,
    Vec<u32>,
    Option<Vec<u32>>,
)> {
    reject_if!(data.len() < 12 => Tiles3dError::InvalidGltf("GLB header too small".into()));

    let version = u32::from_le_bytes(bytes_at(data, 4));
    reject_if!(
        version != 2 => Tiles3dError::InvalidGltf(format!("Unsupported glTF version: {}", version))
    );

    let mut offset = 12usize;
    let mut json_chunk: Option<serde_json::Value> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    // Parse chunks
    while offset + 8 <= data.len() {
        let chunk_length = u32::from_le_bytes(bytes_at(data, offset)) as usize;
        let chunk_type = u32::from_le_bytes(bytes_at(data, offset + 4));
        offset += 8;

        break_if!(offset + chunk_length > data.len());

        match chunk_type {
            0x4E4F534A => {
                // "JSON"
                let json_str = std::str::from_utf8(&data[offset..offset + chunk_length])
                    .map_err(|e| Tiles3dError::InvalidGltf(format!("Invalid UTF-8: {}", e)))?;
                json_chunk = Some(serde_json::from_str(json_str)?);
            }
            0x004E4942 => {
                // "BIN\0"
                bin_chunk = Some(&data[offset..offset + chunk_length]);
            }
            _ => {}
        }
        offset += chunk_length;
    }

    let json = json_chunk.ok_or_else(|| Tiles3dError::InvalidGltf("No JSON chunk".into()))?;
    let bin = bin_chunk.unwrap_or(&[]);

    extract_mesh_data(&json, bin)
}

/// Extract mesh data from glTF JSON and binary buffer
fn extract_mesh_data(
    json: &serde_json::Value,
    bin: &[u8],
) -> Tiles3dResult<(
    Vec<f32>,
    Option<Vec<f32>>,
    Option<Vec<u8>>,
    Vec<u32>,
    Option<Vec<u32>>,
)> {
    let meshes = json
        .get("meshes")
        .and_then(|m| m.as_array())
        .ok_or_else(|| Tiles3dError::InvalidGltf("No meshes".into()))?;

    reject_if!(meshes.is_empty() => Tiles3dError::InvalidGltf("Empty meshes array".into()));

    let accessors = json.get("accessors").and_then(|a| a.as_array());
    let buffer_views = json.get("bufferViews").and_then(|b| b.as_array());

    let mut all_positions = Vec::new();
    let mut all_normals: Option<Vec<f32>> = None;
    let mut all_colors: Option<Vec<u8>> = None;
    let mut all_indices = Vec::new();
    let mut all_batch_ids: Option<Vec<u32>> = None;

    for mesh in meshes {
        let primitives = mesh
            .get("primitives")
            .and_then(|p| p.as_array())
            .ok_or_else(|| Tiles3dError::InvalidGltf("No primitives".into()))?;

        for prim in primitives {
            let attributes = prim
                .get("attributes")
                .and_then(|a| a.as_object())
                .ok_or_else(|| Tiles3dError::InvalidGltf("No attributes".into()))?;

            let base_vertex = (all_positions.len() / 3) as u32;

            // POSITION (required)
            if let Some(pos_idx) = attributes.get("POSITION").and_then(|p| p.as_u64()) {
                let positions = read_accessor_f32(pos_idx as usize, accessors, buffer_views, bin)?;
                all_positions.extend(positions);
            }

            // NORMAL (optional)
            if let Some(norm_idx) = attributes.get("NORMAL").and_then(|n| n.as_u64()) {
                let normals = read_accessor_f32(norm_idx as usize, accessors, buffer_views, bin)?;
                all_normals.get_or_insert_with(Vec::new).extend(normals);
            }

            // COLOR_0 (optional)
            if let Some(color_idx) = attributes.get("COLOR_0").and_then(|c| c.as_u64()) {
                apply_if! {
                    let Ok(colors) = read_accessor_u8(color_idx as usize, accessors, buffer_views, bin) =>
                        all_colors.get_or_insert_with(Vec::new).extend(colors),
                }
            }

            // _BATCHID (optional, 3D Tiles specific)
            if let Some(batch_idx) = attributes.get("_BATCHID").and_then(|b| b.as_u64()) {
                apply_if! {
                    let Ok(batch_ids) = read_accessor_u32(batch_idx as usize, accessors, buffer_views, bin) =>
                        all_batch_ids.get_or_insert_with(Vec::new).extend(batch_ids),
                }
            }

            // Indices
            if let Some(idx_accessor) = prim.get("indices").and_then(|i| i.as_u64()) {
                let indices =
                    read_accessor_u32(idx_accessor as usize, accessors, buffer_views, bin)?;
                all_indices.extend(indices.iter().map(|i| i + base_vertex));
            }
        }
    }

    reject_if!(all_positions.is_empty() => Tiles3dError::InvalidGltf("No positions extracted".into()));

    Ok((
        all_positions,
        all_normals,
        all_colors,
        all_indices,
        all_batch_ids,
    ))
}

struct AccessorLayout<'a> {
    json: &'a serde_json::Value,
    count: usize,
    start: usize,
}

impl<'a> AccessorLayout<'a> {
    fn read(
        index: usize,
        accessors: Option<&'a Vec<serde_json::Value>>,
        buffer_views: Option<&Vec<serde_json::Value>>,
    ) -> Tiles3dResult<Self> {
        let accessors =
            accessors.ok_or_else(|| Tiles3dError::InvalidGltf("No accessors".into()))?;
        let json = accessors
            .get(index)
            .ok_or_else(|| Tiles3dError::InvalidGltf("Accessor out of range".into()))?;
        let view_index = json
            .get("bufferView")
            .and_then(|view| view.as_u64())
            .unwrap_or(0) as usize;
        let count = json
            .get("count")
            .and_then(|count| count.as_u64())
            .unwrap_or(0) as usize;
        let views =
            buffer_views.ok_or_else(|| Tiles3dError::InvalidGltf("No bufferViews".into()))?;
        let view = views
            .get(view_index)
            .ok_or_else(|| Tiles3dError::InvalidGltf("BufferView out of range".into()))?;
        Ok(Self {
            json,
            count,
            start: byte_offset(view)
                .checked_add(byte_offset(json))
                .ok_or_else(buffer_overrun)?,
        })
    }

    fn component_kind(&self) -> &str {
        self.json
            .get("type")
            .and_then(|value| value.as_str())
            .unwrap_or("SCALAR")
    }

    fn bytes<'b>(&self, bin: &'b [u8], width: usize) -> Tiles3dResult<&'b [u8]> {
        tile_bytes(bin, self.start, self.count, width).ok_or_else(buffer_overrun)
    }
}

fn buffer_overrun() -> Tiles3dError {
    Tiles3dError::InvalidGltf("Buffer overrun".into())
}

fn read_accessor_f32(
    idx: usize,
    accessors: Option<&Vec<serde_json::Value>>,
    buffer_views: Option<&Vec<serde_json::Value>>,
    bin: &[u8],
) -> Tiles3dResult<Vec<f32>> {
    let layout = AccessorLayout::read(idx, accessors, buffer_views)?;
    let components = match layout.component_kind() {
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => 1,
    };
    Ok(decode_chunks(layout.bytes(bin, components * 4)?, f32::from_le_bytes).collect())
}

fn read_accessor_u8(
    idx: usize,
    accessors: Option<&Vec<serde_json::Value>>,
    buffer_views: Option<&Vec<serde_json::Value>>,
    bin: &[u8],
) -> Tiles3dResult<Vec<u8>> {
    let layout = AccessorLayout::read(idx, accessors, buffer_views)?;
    let components = select_value!(layout.component_kind() == "VEC3" => 3; otherwise 4);
    Ok(layout.bytes(bin, components)?.to_vec())
}

fn read_accessor_u32(
    idx: usize,
    accessors: Option<&Vec<serde_json::Value>>,
    buffer_views: Option<&Vec<serde_json::Value>>,
    bin: &[u8],
) -> Tiles3dResult<Vec<u32>> {
    let layout = AccessorLayout::read(idx, accessors, buffer_views)?;
    let component_type = layout
        .json
        .get("componentType")
        .and_then(|value| value.as_u64())
        .unwrap_or(5125);
    match component_type {
        5121 => Ok(layout.bytes(bin, 1)?.iter().copied().map(u32::from).collect()),
        5123 => Ok(decode_chunks(layout.bytes(bin, 2)?, u16::from_le_bytes)
            .map(u32::from)
            .collect()),
        5125 => Ok(decode_chunks(layout.bytes(bin, 4)?, u32::from_le_bytes).collect()),
        _ => Err(Tiles3dError::InvalidGltf(format!("Unsupported component type: {component_type}"))),
    }
}
