//! PNG encoding utilities for writing tightly packed RGBA buffers.
//!
//! Centralizes output validation for GPU readback pipelines.

use anyhow::{ensure, Context, Result};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ColorType, ImageEncoder};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PngColour {
    Data,
    Srgb,
    Linear,
    Gamma(f32),
}

impl PngColour {
    pub(crate) fn encoding(self) -> String {
        match self {
            Self::Data => "data".into(),
            Self::Srgb => "srgb".into(),
            Self::Linear => "linear".into(),
            Self::Gamma(gamma) => format!("gamma-{gamma}"),
        }
    }

    pub(crate) fn from_linear_render_target(format: wgpu::TextureFormat) -> Self {
        if format.is_srgb() {
            Self::Srgb
        } else {
            Self::Linear
        }
    }

    fn chunks(self) -> io::Result<Vec<u8>> {
        let (transfer, gamma): (Option<u8>, Option<u32>) = match self {
            Self::Data => return Ok(Vec::new()),
            Self::Srgb => (Some(13), Some(45455)),
            Self::Linear => (Some(8), Some(100000)),
            Self::Gamma(value) => {
                if !value.is_finite() || value <= 0.0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Invalid PNG power transfer",
                    ));
                }
                let stored = (100000.0 / f64::from(value)).round();
                // PNG four-byte unsigned integers are limited to 2^31 - 1.
                let gamma = (1.0..=f64::from(i32::MAX))
                    .contains(&stored)
                    .then_some(stored as u32);
                ((value == 2.2).then_some(4), gamma)
            }
        };
        let mut chunks = Vec::new();
        if let Some(transfer) = transfer {
            append_chunk(&mut chunks, b"cICP", &[1, transfer, 0, 1]);
        }
        if let Some(gamma) = gamma {
            append_chunk(&mut chunks, b"gAMA", &gamma.to_be_bytes());
            let coordinates = [31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000];
            let chromaticities: Vec<u8> =
                coordinates.into_iter().flat_map(u32::to_be_bytes).collect();
            append_chunk(&mut chunks, b"cHRM", &chromaticities);
        }
        if self == Self::Srgb {
            append_chunk(&mut chunks, b"sRGB", &[1]);
        }
        let profile: Option<Cow<'_, [u8]>> = match self {
            Self::Linear => Some(Cow::Borrowed(include_bytes!(
                "../../python/forge3d/data/icc/linear.icc"
            ))),
            Self::Gamma(2.2) => Some(Cow::Borrowed(include_bytes!(
                "../../python/forge3d/data/icc/gamma-2.2.icc"
            ))),
            Self::Gamma(value) => Some(Cow::Owned(power_icc_profile(value))),
            _ => None,
        };
        if let Some(profile) = profile {
            let mut encoder = flate2::write::ZlibEncoder::new(
                b"ICC profile\0\0".to_vec(),
                flate2::Compression::default(),
            );
            encoder.write_all(&profile)?;
            append_chunk(&mut chunks, b"iCCP", &encoder.finish()?);
        }
        Ok(chunks)
    }
}

fn power_icc_profile(gamma: f32) -> Vec<u8> {
    let mut profile = include_bytes!("../../python/forge3d/data/icc/power.icc").to_vec();
    let gamma = f64::from(gamma);
    let fixed = (gamma * 65536.0).round();
    // ICC function type 1 matches white and its slope. Beyond this gamma,
    // every non-white 16-bit input rounds to black.
    let (exponent, scale) = if fixed > f64::from(i32::MAX) {
        let max_sample = f64::from(u16::MAX);
        let gamma = gamma.min((0.5 / max_sample).ln() / (-1.0 / max_sample).ln_1p());
        (
            i32::MAX,
            (gamma * 65536.0_f64.powi(2) / f64::from(i32::MAX)).round() as i32,
        )
    } else {
        ((fixed as i32).max(1), 65536)
    };
    let offset = profile.len() - 12;
    for (parameter, value) in
        profile[offset..]
            .chunks_exact_mut(4)
            .zip([exponent, scale, 65536 - scale])
    {
        parameter.copy_from_slice(&value.to_be_bytes());
    }
    profile
}

fn append_chunk(output: &mut Vec<u8>, name: &[u8; 4], payload: &[u8]) {
    let mut crc = flate2::Crc::new();
    crc.update(name);
    crc.update(payload);
    output.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    output.extend_from_slice(name);
    output.extend_from_slice(payload);
    output.extend_from_slice(&crc.sum().to_be_bytes());
}

/// Insert colour chunks after the PNG signature and fixed-length IHDR, while
/// the existing encoder streams the original critical chunks to disk.
struct ColourWriter<W> {
    writer: W,
    through_ihdr: usize,
    chunks: Vec<u8>,
}

impl<W: Write> Write for ColourWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.through_ihdr > 0 && !self.chunks.is_empty() {
            let count = self
                .writer
                .write(&bytes[..bytes.len().min(self.through_ihdr)])?;
            self.through_ihdr -= count;
            return Ok(count);
        }
        if !self.chunks.is_empty() {
            self.writer.write_all(&self.chunks)?;
            self.chunks.clear();
        }
        self.writer.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Number of channels in RGBA8 format.
const RGBA8_CHANNELS: usize = 4;
const RGBA16_BYTES_PER_PIXEL: usize = 8;

/// Save caller-owned RGBA data without a display-colour declaration.
pub fn write_png_rgba8(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_png_rgba8_encoded(path, data, width, height, PngColour::Data)
}

/// Save caller-owned RGBA data using default compression.
pub fn write_png_rgba8_small(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_png_rgba8_small_encoded(path, data, width, height, PngColour::Data)
}

/// Save caller-owned RGBA16 data without a display-colour declaration.
pub fn write_png_rgba16(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_png_rgba16_encoded(path, data, width, height, PngColour::Data)
}

/// Save caller-owned RGBA16 data using default compression.
pub fn write_png_rgba16_small(path: &Path, data: &[u8], width: u32, height: u32) -> Result<()> {
    write_png_rgba16_small_encoded(path, data, width, height, PngColour::Data)
}

/// Preserve the image crate's default compression and filter for Scene PNGs.
pub(crate) fn write_png_rgba8_default(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<()> {
    write_png_rgba8_with_settings(
        path,
        data,
        width,
        height,
        colour,
        CompressionType::default(),
        FilterType::default(),
    )
}

pub(crate) fn is_png_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
}

/// Save a rendered image using its path's format and return whether it was PNG.
pub(crate) fn write_rgba8_image(
    path: &Path,
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<bool> {
    if is_png_path(path) {
        write_png_rgba8_default(path, &pixels, width, height, colour)?;
        return Ok(true);
    }
    image::RgbaImage::from_raw(width, height, pixels)
        .context("Invalid image buffer")?
        .save(path)?;
    Ok(false)
}

/// Write PNG with fast compression (5–10× faster, larger files).
///
/// Uses compression level 1 with no filtering for maximum encoding speed.
pub fn write_png_rgba8_encoded(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<()> {
    write_png_rgba8_with_settings(
        path,
        data,
        width,
        height,
        colour,
        CompressionType::Fast,
        FilterType::NoFilter,
    )
}

/// Write PNG with default compression (slower, smaller files).
///
/// Uses default zlib compression with adaptive filtering for better file size.
pub fn write_png_rgba8_small_encoded(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<()> {
    write_png_rgba8_with_settings(
        path,
        data,
        width,
        height,
        colour,
        CompressionType::Default,
        FilterType::Adaptive,
    )
}

/// Write a tightly packed big-endian RGBA16 PNG with fast compression.
pub fn write_png_rgba16_encoded(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<()> {
    write_png_rgba16_with_settings(
        path,
        data,
        width,
        height,
        colour,
        CompressionType::Fast,
        FilterType::NoFilter,
    )
}

/// Write a tightly packed big-endian RGBA16 PNG with default compression.
pub fn write_png_rgba16_small_encoded(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
) -> Result<()> {
    write_png_rgba16_with_settings(
        path,
        data,
        width,
        height,
        colour,
        CompressionType::Default,
        FilterType::Adaptive,
    )
}

/// Core PNG writer with configurable compression and filter settings.
fn write_png_rgba8_with_settings(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
    compression: CompressionType,
    filter: FilterType,
) -> Result<()> {
    let expected = compute_expected_buffer_size(width, height, RGBA8_CHANNELS)?;

    ensure!(
        data.len() == expected,
        "PNG writer requires tight RGBA8 buffer: expected {} bytes, got {}",
        expected,
        data.len()
    );

    write_png(
        path,
        data,
        width,
        height,
        ColorType::Rgba8,
        colour,
        (compression, filter),
    )
}

fn write_png_rgba16_with_settings(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    colour: PngColour,
    compression: CompressionType,
    filter: FilterType,
) -> Result<()> {
    let expected = compute_expected_buffer_size(width, height, RGBA16_BYTES_PER_PIXEL)?;

    ensure!(
        data.len() == expected,
        "PNG writer requires tight RGBA16 buffer: expected {} bytes, got {}",
        expected,
        data.len()
    );

    write_png(
        path,
        data,
        width,
        height,
        ColorType::Rgba16,
        colour,
        (compression, filter),
    )
}

fn write_png(
    path: &Path,
    data: &[u8],
    width: u32,
    height: u32,
    sample_type: ColorType,
    colour: PngColour,
    (compression, filter): (CompressionType, FilterType),
) -> Result<()> {
    let chunks = colour.chunks()?;
    let file = File::create(path)
        .with_context(|| format!("failed to create output PNG at {}", path.display()))?;
    let mut writer = ColourWriter {
        writer: BufWriter::new(file),
        through_ihdr: 8 + 12 + 13,
        chunks,
    };
    PngEncoder::new_with_quality(&mut writer, compression, filter)
        .write_image(data, width, height, sample_type.into())
        .context("failed to encode PNG")?;
    writer.flush().context("failed to flush PNG")?;
    Ok(())
}

/// Compute expected buffer size with overflow checking.
fn compute_expected_buffer_size(width: u32, height: u32, bytes_per_pixel: usize) -> Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .ok_or_else(|| anyhow::anyhow!("image dimensions overflow when computing buffer size"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageDecoder;
    use std::io::Cursor;

    fn critical_chunks(mut bytes: &[u8]) -> Vec<&[u8]> {
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        bytes = &bytes[8..];
        let mut critical = Vec::new();
        while !bytes.is_empty() {
            let size = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
            let end = size + 8;
            let mut crc = flate2::Crc::new();
            crc.update(&bytes[4..end]);
            assert_eq!(
                u32::from_be_bytes(bytes[end..end + 4].try_into().unwrap()),
                crc.sum()
            );
            if bytes[4].is_ascii_uppercase() {
                critical.push(&bytes[..end + 4]);
            } else {
                assert_eq!(critical.len(), 1, "colour chunks must precede IDAT");
            }
            bytes = &bytes[end + 4..];
        }
        critical
    }

    #[test]
    fn metadata_only_preserves_native_rgba8_and_rgba16_png() {
        let rgba8 = [15, 52, 219, 255];
        let gamma_tie = 200_000.0_f32;
        let gamma_above = f32::from_bits(gamma_tie.to_bits() + 1);
        let rgba16: Vec<u8> = [0x0010u16, 0xABCD, 0x0304, 65535]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        for (samples, colour_type) in [
            (rgba8.as_slice(), ColorType::Rgba8),
            (rgba16.as_slice(), ColorType::Rgba16),
        ] {
            let mut original = Vec::new();
            PngEncoder::new(&mut original)
                .write_image(samples, 1, 1, colour_type.into())
                .unwrap();
            for colour in [
                PngColour::Data,
                PngColour::Srgb,
                PngColour::Linear,
                PngColour::Gamma(2.2),
                PngColour::Gamma(1.8),
                PngColour::Gamma(100_000.0),
                PngColour::Gamma(40_000.0),
                PngColour::Gamma(gamma_tie),
                PngColour::Gamma(gamma_above),
                PngColour::Gamma(f32::MIN_POSITIVE),
                PngColour::Gamma(f32::MAX),
            ] {
                let chunks = colour.chunks().unwrap();
                match colour {
                    PngColour::Gamma(40_000.0) => assert_eq!(&chunks[4..12], b"gAMA\0\0\0\x03"),
                    PngColour::Gamma(gamma) if gamma == gamma_tie => {
                        assert_eq!(&chunks[4..12], b"gAMA\0\0\0\x01");
                    }
                    PngColour::Gamma(gamma) if gamma > gamma_tie || gamma == f32::MIN_POSITIVE => {
                        assert_eq!(&chunks[4..8], b"iCCP");
                    }
                    _ => {}
                }
                let mut writer = ColourWriter {
                    writer: Vec::new(),
                    through_ihdr: 33,
                    chunks,
                };
                PngEncoder::new(&mut writer)
                    .write_image(samples, 1, 1, colour_type.into())
                    .unwrap();
                let tagged = writer.writer;
                assert_eq!(critical_chunks(&tagged), critical_chunks(&original));
                assert_eq!(
                    image::load_from_memory(&tagged).unwrap().as_bytes(),
                    samples
                );
                assert_eq!(tagged == original, colour == PngColour::Data);
                if let PngColour::Gamma(gamma) = colour {
                    let mut decoder =
                        image::codecs::png::PngDecoder::new(Cursor::new(&tagged)).unwrap();
                    let profile = decoder.icc_profile().unwrap().unwrap();
                    if gamma == 1.8 {
                        assert_eq!(&profile[profile.len() - 24..profile.len() - 20], b"para");
                        assert_eq!(
                            &profile[profile.len() - 12..profile.len() - 8],
                            &117965i32.to_be_bytes()
                        );
                    }
                }
            }
        }
    }
}
