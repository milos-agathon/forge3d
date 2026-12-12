//! P5: 3D Tiles support for forge3d
//!
//! This module provides parsing, traversal, and rendering of OGC 3D Tiles datasets.
//! Supports tileset.json, b3dm (batched 3D model), and pnts (point cloud) payloads.

macro_rules! tile_header {
    ($name:ident, $doc:literal, $magic_doc:literal) => {
        #[doc = $doc]
        #[repr(C)]
        #[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        pub struct $name {
            #[doc = $magic_doc]
            pub magic: [u8; 4],
            /// Version (should be 1)
            pub version: u32,
            /// Total byte length of the file
            pub byte_length: u32,
            /// Feature table JSON byte length
            pub feature_table_json_byte_length: u32,
            /// Feature table binary byte length
            pub feature_table_binary_byte_length: u32,
            /// Batch table JSON byte length
            pub batch_table_json_byte_length: u32,
            /// Batch table binary byte length
            pub batch_table_binary_byte_length: u32,
        }

        impl $name {
            fn read<'a>(
                data: &'a [u8],
                magic: &[u8; 4],
                invalid: fn(String) -> Tiles3dError,
            ) -> Tiles3dResult<(Self, super::TileTables<'a>)> {
                if data.len() < 28 {
                    return Err(invalid("File too small for header".into()));
                }
                let header: Self = *bytemuck::from_bytes(&data[..28]);
                if &header.magic != magic {
                    return Err(invalid(format!("Invalid magic: {:?}", header.magic)));
                }
                if header.version != 1 {
                    return Err(invalid(format!("Unsupported version: {}", header.version)));
                }
                let tables = super::read_tile_tables(
                    data,
                    [
                        header.feature_table_json_byte_length,
                        header.feature_table_binary_byte_length,
                        header.batch_table_json_byte_length,
                    ],
                    invalid,
                )?;
                Ok((header, tables))
            }
        }
    };
}

mod b3dm;
mod bounds;
mod error;
mod pnts;
mod renderer;
mod sse;
mod tile;
mod tileset;
mod traversal;

pub use b3dm::{decode_b3dm, load_b3dm, B3dmHeader, B3dmPayload};
pub use bounds::{BoundingBox, BoundingRegion, BoundingSphere, BoundingVolume};
pub use error::{Tiles3dError, Tiles3dResult};
pub use pnts::{decode_pnts, load_pnts, PntsHeader, PntsPayload};
pub use renderer::Tiles3dRenderer;
pub use sse::{
    compute_sse, compute_sse_surface, compute_sse_with_matrix, distance_to_surface, should_refine,
};
pub use tile::{Tile, TileContent, TileRefine};
pub use tileset::Tileset;
pub use traversal::TilesetTraverser;

fn byte_offset(entry: &serde_json::Value) -> usize {
    entry
        .get("byteOffset")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize
}

fn tile_bytes(bin: &[u8], start: usize, count: usize, width: usize) -> Option<&[u8]> {
    bin.get(start..start.checked_add(count.checked_mul(width)?)?)
}

struct TileTables<'a> {
    feature_table: serde_json::Value,
    feature_binary: &'a [u8],
    batch_table: Option<serde_json::Value>,
    remaining: &'a [u8],
}

fn read_tile_tables(
    data: &[u8],
    [feature_json, feature_binary, batch_json]: [u32; 3],
    invalid: fn(String) -> Tiles3dError,
) -> Tiles3dResult<TileTables<'_>> {
    let mut offset = 28;
    let feature_table = read_tile_table(data, &mut offset, feature_json, "feature", invalid)?
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));

    // Feature table binary starts here.
    let feature_binary = tile_bytes(data, offset, feature_binary as usize, 1)
        .ok_or_else(|| invalid("Feature table binary buffer overrun".into()))?;
    offset += feature_binary.len();

    let batch_table = read_tile_table(data, &mut offset, batch_json, "batch", invalid)?;
    Ok(TileTables {
        feature_table,
        feature_binary,
        batch_table,
        remaining: &data[offset..],
    })
}

fn read_tile_table(
    data: &[u8],
    offset: &mut usize,
    length: u32,
    table: &str,
    invalid: fn(String) -> Tiles3dError,
) -> Tiles3dResult<Option<serde_json::Value>> {
    let bytes = tile_bytes(data, *offset, length as usize, 1)
        .ok_or_else(|| invalid(format!("Table buffer overrun: {table} JSON")))?;
    let value = if length > 0 {
        let json = std::str::from_utf8(bytes)
            .map_err(|error| invalid(format!("Invalid UTF-8 in {table} table: {error}")))?;
        Some(serde_json::from_str(json)?)
    } else {
        None
    };
    *offset += bytes.len();
    Ok(value)
}
