//! PNG encoding utilities for writing tightly packed RGBA buffers.
//!
//! Centralizes output validation for GPU readback pipelines.

use anyhow::{ensure, Context, Result};
use image::{codecs::png::{CompressionType, FilterType, PngEncoder}, ColorType, ImageEncoder};
use std::{io::{self, Write}, path::Path};

use crate::io::StagedOutput;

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

// The encoder writes IEND in Drop and discards its error. A later flush may succeed.
struct PngWriter<W>(W, Option<io::ErrorKind>);

impl<W: Write> Write for PngWriter<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let result = self.0.write(data);
        match &result {
            Ok(0) if !data.is_empty() => self.1 = Some(io::ErrorKind::WriteZero),
            Err(e) if e.kind() != io::ErrorKind::Interrupted => self.1 = Some(e.kind()),
            _ => {}
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(error) = self.1 {
            return Err(error.into());
        }
        self.0.flush()
    }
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
    let (output, writer) = StagedOutput::open(path)
        .with_context(|| format!("failed to create output PNG at {}", path.display()))?;
    let mut writer = PngWriter(writer, None);
    let encoder = PngEncoder::new_with_quality(&mut writer, compression, filter);
    encoder
        .write_image(data, width, height, color.into())
        .with_context(|| format!("failed to encode RGBA{bit_depth} PNG"))?;
    writer.flush().with_context(|| format!("failed to flush PNG at {}", path.display()))?;
    drop(writer);
    output.publish().with_context(|| format!("failed to publish PNG at {}", path.display()))
}

/// Compute expected buffer size with overflow checking.
fn compute_expected_buffer_size(width: u32, height: u32, bytes_per_pixel: usize) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .ok_or_else(|| anyhow::anyhow!("image dimensions overflow when computing buffer size"))
}

#[test]
fn failed_png_save_preserves_previous_file() -> Result<()> {
    let dir = crate::io::OutputDirectory::new(&std::env::temp_dir().join("image.png"))?;
    let path = dir.path().join("frame.png");
    let pixel = [10, 20, 30, 255];
    write_png_rgba8(&path, &pixel, 1, 1)?;
    let previous = std::fs::read(&path)?;
    assert_eq!(image::load_from_memory(&previous)?.to_rgba8().as_raw(), &pixel);
    let mut short = vec![0; previous.len() - 1];
    let mut writer = PngWriter(short.as_mut_slice(), None);
    let result = PngEncoder::new_with_quality(&mut writer, FAST.0, FAST.1)
        .write_image(&pixel, 1, 1, ColorType::Rgba8.into());
    assert!(result.is_err() || writer.flush().is_err());
    assert!(write_png_rgba8(&path, &[], 0, 1).is_err());
    assert_eq!(std::fs::read(&path)?, previous);
    #[cfg(target_os = "linux")]
    assert!(write_png_rgba8(Path::new("/dev/full"), &pixel, 1, 1).is_err());
    Ok(())
}
