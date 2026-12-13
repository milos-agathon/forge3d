//! EXR encoding utilities for HDR output.
//!
//! Centralizes channel naming and validation for EXR write paths.

use crate::core::error::OrError as _;
use anyhow::{ensure, Context, Result};
use exr::prelude::*;
use std::path::Path;

#[derive(Debug)]
pub struct ExrChannelData {
    pub name: String,
    pub data: Vec<f32>,
    pub quantize_linearly: bool,
}

fn named_channels<const N: usize>(
    prefix: &str,
    planes: [Vec<f32>; N],
) -> Result<Vec<ExrChannelData>> {
    let prefix = prefix.trim();
    ensure!(!prefix.is_empty(), "EXR channel prefix must be non-empty");
    let components: &[(&str, bool)] = match N {
        1 if prefix.eq_ignore_ascii_case("depth") => &[("Z", true)],
        1 => &[("", true)],
        3 if prefix.eq_ignore_ascii_case("normal") => &[("X", true), ("Y", true), ("Z", true)],
        3 => &[("R", false), ("G", false), ("B", false)],
        4 => &[("R", false), ("G", false), ("B", false), ("A", true)],
        _ => anyhow::bail!("unsupported EXR channel count: {}", N),
    };
    Ok(crate::util::map_collect(
        components.iter().zip(planes),
        |(&(suffix, quantize_linearly), data)| ExrChannelData {
            name: select_value!(suffix.is_empty() =>
                prefix.to_owned(); otherwise format!("{prefix}.{suffix}")),
            data,
            quantize_linearly,
        },
    ))
}

fn pixel_count(width: u32, height: u32) -> Result<usize> {
    (width as usize).checked_mul(height as usize).or_failure("image dimensions overflow")
}

fn split_channels<const N: usize>(data: &[f32], stride: usize, pixels: usize) -> [Vec<f32>; N] {
    let mut planes = std::array::from_fn(|_| Vec::with_capacity(pixels));
    for pixel in data.chunks_exact(stride) {
        push_each! { plane, for (plane, &value) in planes.iter_mut().zip(pixel) => value }
    }
    planes
}

pub(crate) fn rgba_channels<const N: usize>(
    prefix: &str,
    data: &[f32],
) -> Result<Vec<ExrChannelData>> {
    let pixels = data.len() / 4;
    ensure!(
        data.len() == pixels * 4,
        "expected RGBA buffer for EXR export"
    );
    named_channels(prefix, split_channels::<N>(data, 4, pixels))
}

pub(crate) fn scalar_channels(prefix: &str, data: &[f32]) -> Result<Vec<ExrChannelData>> {
    named_channels(prefix, [data.to_vec()])
}

fn to_any_channel(
    channel: ExrChannelData,
    expected_pixels: usize,
) -> Result<AnyChannel<FlatSamples>> {
    ensure!(
        channel.data.len() == expected_pixels,
        "channel {} expected {} samples, got {}",
        channel.name,
        expected_pixels,
        channel.data.len()
    );
    let name = Text::new_or_none(&channel.name)
        .ok_or_else(|| anyhow::anyhow!("invalid EXR channel name: {}", channel.name))?;
    Ok(AnyChannel {
        name,
        sample_data: FlatSamples::F32(channel.data),
        quantize_linearly: channel.quantize_linearly,
        sampling: Vec2(1, 1),
    })
}

pub fn write_exr_f32_channels(
    path: &Path,
    width: u32,
    height: u32,
    channels: Vec<ExrChannelData>,
) -> Result<()> {
    ensure!(width > 0 && height > 0, "EXR dimensions must be positive");
    ensure!(!channels.is_empty(), "EXR requires at least one channel");

    let expected_pixels = pixel_count(width, height)?;
    let mut list = SmallVec::<[AnyChannel<FlatSamples>; 4]>::new();
    push_each! { list, for channel in channels => to_any_channel(channel, expected_pixels)? }

    let channels = AnyChannels::sort(list);
    let image = Image::from_channels((width as usize, height as usize), channels);
    image
        .write()
        .to_file(path)
        .with_context(|| format!("failed to write EXR to {}", path.display()))?;
    Ok(())
}

fn write_interleaved<const N: usize>(
    path: &Path,
    width: u32,
    height: u32,
    data: &[f32],
    prefix: &str,
    stride: usize,
) -> Result<()> {
    let pixels = pixel_count(width, height)?;
    let expected = pixels * stride;
    let format = if stride == 4 { "RGBA" } else { "RGB" };
    ensure!(
        data.len() == expected,
        "expected {format} buffer with {expected} floats, got {}",
        data.len()
    );
    let channels = named_channels(prefix, split_channels::<N>(data, stride, pixels))?;
    write_exr_f32_channels(path, width, height, channels)
}

pub fn write_exr_rgba_f32(
    path: &Path,
    width: u32,
    height: u32,
    data: &[f32],
    prefix: &str,
) -> Result<()> {
    write_interleaved::<4>(path, width, height, data, prefix, 4)
}

pub fn write_exr_rgb_f32_from_rgba(
    path: &Path,
    width: u32,
    height: u32,
    data: &[f32],
    prefix: &str,
) -> Result<()> {
    write_interleaved::<3>(path, width, height, data, prefix, 4)
}

pub fn write_exr_rgb_f32(
    path: &Path,
    width: u32,
    height: u32,
    data: &[f32],
    prefix: &str,
) -> Result<()> {
    write_interleaved::<3>(path, width, height, data, prefix, 3)
}

pub fn write_exr_scalar_f32(
    path: &Path,
    width: u32,
    height: u32,
    data: &[f32],
    prefix: &str,
) -> Result<()> {
    let expected_pixels = pixel_count(width, height)?;
    ensure!(
        data.len() == expected_pixels,
        "expected scalar buffer with {} floats, got {}",
        expected_pixels,
        data.len()
    );
    let channels = scalar_channels(prefix, data)?;
    write_exr_f32_channels(path, width, height, channels)
}
