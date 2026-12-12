//! PNG encoding utilities for writing tightly packed RGBA buffers.
//!
//! Centralizes output validation for GPU readback pipelines.

use anyhow::{ensure, Context, Result};
use image::{codecs::png::{CompressionType, FilterType, PngEncoder}, ColorType, ImageEncoder};
use std::{fs::File, io::BufWriter, path::Path};

const FAST: (CompressionType, FilterType) = (CompressionType::Fast, FilterType::NoFilter);
const SMALL: (CompressionType, FilterType) = (CompressionType::Default, FilterType::Adaptive);

/// Write PNG with fast compression (5–10× faster, larger files).
///
/// Uses compression level 1 with no filtering for maximum encoding speed.
pub fn write_png_rgba8(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_rgba_png(path, data, width, height, ColorType::Rgba8, FAST)
}

/// Write PNG with default compression (slower, smaller files).
///
/// Uses default zlib compression with adaptive filtering for better file size.
pub fn write_png_rgba8_small(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_rgba_png(path, data, width, height, ColorType::Rgba8, SMALL)
}

/// Write a tightly packed big-endian RGBA16 PNG with fast compression.
pub fn write_png_rgba16(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_rgba_png(path, data, width, height, ColorType::Rgba16, FAST)
}

/// Write a tightly packed big-endian RGBA16 PNG with default compression.
pub fn write_png_rgba16_small(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_rgba_png(path, data, width, height, ColorType::Rgba16, SMALL)
}

fn write_rgba_png(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    (compression, filter): (CompressionType, FilterType),
) -> Result<()> {
    let expected =
        compute_expected_buffer_size(width, height, usize::from(color.bytes_per_pixel()))?;
    let bit_depth = color.bits_per_pixel() / u16::from(color.channel_count());
    ensure!(
        data.len() == expected,
        "PNG writer requires tight RGBA{bit_depth} buffer: expected {expected} bytes, got {}",
        data.len()
    );
    let file = File::create(path)
        .with_context(|| format!("failed to create output PNG at {}", path.display()))?;
    let encoder = PngEncoder::new_with_quality(BufWriter::new(file), compression, filter);
    encoder
        .write_image(data, width, height, color.into())
        .with_context(|| format!("failed to encode RGBA{bit_depth} PNG"))?;
    Ok(())
}

/// Compute expected buffer size with overflow checking.
fn compute_expected_buffer_size(width: u32, height: u32, bytes_per_pixel: usize) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .ok_or_else(|| anyhow::anyhow!("image dimensions overflow when computing buffer size"))
}
