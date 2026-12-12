use crate::core::error::string_context;
use super::types::*;
use std::{collections::HashMap, io::{Cursor, Read, Seek, SeekFrom}};

/// Helper to read little-endian u32
fn read_u32_le(reader: &mut Cursor<&[u8]>) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes).map_err(string_context("Failed to read u32"))?;
    Ok(u32::from_le_bytes(bytes))
}

/// Helper to read little-endian u64
fn read_u64_le(reader: &mut Cursor<&[u8]>) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes).map_err(string_context("Failed to read u64"))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Parse KTX2 header
pub fn parse_header(reader: &mut Cursor<&[u8]>) -> Result<Ktx2Header, String> {
    // Check magic number
    let mut magic = [0u8; 12];
    reader.read_exact(&mut magic).map_err(string_context("Failed to read KTX2 magic"))?;

    reject_if!(magic != KTX2_MAGIC => "Invalid KTX2 magic number".to_string());

    let header = Ktx2Header {
        vk_format: read_u32_le(reader)?,
        type_size: read_u32_le(reader)?,
        pixel_width: read_u32_le(reader)?,
        pixel_height: read_u32_le(reader)?,
        pixel_depth: read_u32_le(reader)?,
        layer_count: read_u32_le(reader)?,
        face_count: read_u32_le(reader)?,
        level_count: read_u32_le(reader)?,
        supercompression_scheme: read_u32_le(reader)?,
        dfd_byte_offset: read_u32_le(reader)?,
        dfd_byte_length: read_u32_le(reader)?,
        kvd_byte_offset: read_u32_le(reader)?,
        kvd_byte_length: read_u32_le(reader)?,
        sgd_byte_offset: read_u64_le(reader)?,
        sgd_byte_length: read_u64_le(reader)?,
    };
    reject_if! {
        header.pixel_width == 0 || header.pixel_height == 0 => "Invalid texture dimensions".to_string(),
        header.level_count == 0 => "Invalid mip level count".to_string(),
    }
    Ok(header)
}

/// Parse level indices
pub fn parse_level_indices(
    reader: &mut Cursor<&[u8]>,
    header: &Ktx2Header,
) -> Result<Vec<Ktx2LevelIndex>, String> {
    let mut indices = Vec::with_capacity(header.level_count as usize);

    push_each!(indices, for _ in 0..header.level_count => Ktx2LevelIndex {
        byte_offset: read_u64_le(reader)?,
        byte_length: read_u64_le(reader)?,
        uncompressed_byte_length: read_u64_le(reader)?,
    });

    Ok(indices)
}

/// Parse data format descriptor
pub fn parse_data_format_descriptor(
    reader: &mut Cursor<&[u8]>,
    header: &Ktx2Header,
) -> Result<Ktx2DataFormatDescriptor, String> {
    // Seek to DFD offset
    reader.seek(SeekFrom::Start(header.dfd_byte_offset as u64))
        .map_err(string_context("Failed to seek to DFD"))?;

    // Read DFD header
    Ok(Ktx2DataFormatDescriptor {
        vendor_id: read_u32_le(reader)?,
        descriptor_type: read_u32_le(reader)?,
        version_number: read_u32_le(reader)?,
        descriptor_block_size: read_u32_le(reader)?,
        // Channel metadata is currently ignored by the loader; keep it empty.
        channels: Vec::new(),
    })
}

/// Parse key-value data
pub fn parse_key_value_data(
    reader: &mut Cursor<&[u8]>,
    header: &Ktx2Header,
) -> Result<HashMap<String, Vec<u8>>, String> {
    // Seek to KVD offset
    reader.seek(SeekFrom::Start(header.kvd_byte_offset as u64))
        .map_err(string_context("Failed to seek to KVD"))?;

    let mut kvd = HashMap::new();
    let mut bytes_read = 0u32;

    while bytes_read < header.kvd_byte_length {
        // Read key-value pair length
        let kv_length = read_u32_le(reader)?;
        bytes_read += 4;

        break_if!(kv_length == 0 || bytes_read + kv_length > header.kvd_byte_length);

        // Read key-value data
        let mut kv_data = vec![0u8; kv_length as usize];
        reader.read_exact(&mut kv_data).map_err(string_context("Failed to read KVD entry"))?;

        // Parse key (null-terminated string)
        if let Some(null_pos) = kv_data.iter().position(|&b| b == 0) {
            let key = String::from_utf8_lossy(&kv_data[..null_pos]).to_string();
            let value = kv_data[null_pos + 1..].to_vec();
            kvd.insert(key, value);
        }

        bytes_read += kv_length;

        // Align to 4-byte boundary
        let padding = (4 - (kv_length % 4)) % 4;
        if padding > 0 {
            reader.seek(SeekFrom::Current(padding as i64))
                .map_err(string_context("Failed to skip KVD padding"))?;
            bytes_read += padding;
        }
    }

    Ok(kvd)
}
