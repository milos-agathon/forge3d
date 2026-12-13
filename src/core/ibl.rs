// src/core/ibl.rs
// Image-based lighting precompute pipeline and runtime bindings
// Provides compute-based irradiance/specular integration with disk caching
// RELEVANT FILES: src/ibl_wrapper.rs, src/shaders/ibl_equirect.wgsl, src/shaders/ibl_prefilter.wgsl, src/shaders/ibl_brdf.wgsl, src/shaders/lighting.wgsl, src/terrain_renderer.rs

use crate::core::error::string_context;
use std::fs::{self, File};
use std::{io::{BufReader, BufWriter, Read, Write}, path::{Path, PathBuf}, time::SystemTime};

use bytemuck::{Pod, Zeroable};
use half::f16;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use serde_json;
use sha2::{Digest, Sha256};

use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

use crate::core::gpu_types::descriptor::CUBE_FACE_COUNT;
const CACHE_MAGIC: &[u8; 8] = b"IBLCACHE";
const CACHE_VERSION: u32 = 1;
const COPY_ALIGNMENT: usize = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;

/// Resize HDR image data using simple box filtering (nearest neighbor for downsampling)
fn resize_hdr_data(
    src_data: &[f32],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    channels: usize,
) -> Vec<f32> {
    let src_w = src_width as usize;
    let src_h = src_height as usize;
    let dst_w = dst_width as usize;
    let dst_h = dst_height as usize;

    let mut dst_data = Vec::with_capacity(dst_w * dst_h * channels);

    for (y, x) in crate::util::grid_indices(0..dst_h, 0..dst_w) {
        // Map destination pixel to source coordinates
        let src_x = (x * src_w) / dst_w;
        let src_y = (y * src_h) / dst_h;
        let src_idx = (src_y * src_w + src_x) * channels;

        // Copy pixel channels
        push_each! { dst_data, for c in 0..channels => src_data[src_idx + c] }
    }

    dst_data
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IBLQuality {
    Low,
    #[default]
    Medium,
    High,
    Ultra,
}

#[cfg(feature = "extension-module")]
impl IBLQuality {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [Self::Low, Self::Medium, Self::High, Self::Ultra]
            .into_iter()
            .find(|quality| quality.name() == name)
    }
}

impl IBLQuality {
    enum_properties! {
        [Low, Medium, High, Ultra];
        pub fn irradiance_size(self) -> u32 = [64, 128, 256, 256];
        pub fn specular_size(self) -> u32 = [128, 256, 512, 1024];
        pub fn specular_mip_levels(self) -> u32 = [5, 6, 7, 8];
    }

    pub fn brdf_size(self) -> u32 {
        512
    }

    pub fn base_environment_size(self) -> u32 {
        self.specular_size()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrefilterUniforms {
    env_size: u32,
    src_width: u32,
    src_height: u32,
    face_count: u32,
    mip_level: u32,
    max_mip_levels: u32,
    sample_count: u32,
    brdf_size: u32,
    roughness: f32,
    intensity: f32,
    pad0: f32,
    pad1: f32,
}

impl PrefilterUniforms {
    fn new(base_resolution: u32, quality: IBLQuality) -> Self {
        Self {
            env_size: base_resolution,
            src_width: 0,
            src_height: 0,
            face_count: CUBE_FACE_COUNT,
            mip_level: 0,
            max_mip_levels: quality.specular_mip_levels(),
            sample_count: 1024,
            brdf_size: quality.brdf_size(),
            roughness: 0.0,
            intensity: 1.0,
            pad0: 0.0,
            pad1: 0.0,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct IblCacheMetadata {
    version: u32,
    hdr_path: String,
    hdr_width: u32,
    hdr_height: u32,
    quality: String,
    base_resolution: u32,
    irradiance_size: u32,
    specular_size: u32,
    specular_mips: u32,
    brdf_size: u32,
    created_unix_secs: u64,
    sha256: String,
}

#[derive(Debug, Clone)]
struct IblCacheConfig {
    dir: PathBuf,
    hdr_path: String,
    hdr_width: u32,
    hdr_height: u32,
    cache_key: Option<String>,
}

fn align_to(value: usize, alignment: usize) -> usize {
    ((value + alignment - 1) / alignment) * alignment
}

fn pad_image_rows(data: &[u8], width: u32, height: u32, bytes_per_pixel: usize) -> (Vec<u8>, u32) {
    let tight_bpr = bytes_per_pixel * width as usize;
    let padded_bpr = align_to(tight_bpr, COPY_ALIGNMENT);
    return_if!(padded_bpr == tight_bpr => (data.to_vec(), tight_bpr as u32));

    let mut padded = vec![0u8; padded_bpr * height as usize];
    for row in 0..height as usize {
        let src = row * tight_bpr;
        let dst = row * padded_bpr;
        padded[dst..dst + tight_bpr].copy_from_slice(&data[src..src + tight_bpr]);
    }

    (padded, padded_bpr as u32)
}

fn strip_image_padding(padded: &[u8], width: u32, height: u32, bytes_per_pixel: usize) -> Vec<u8> {
    let tight_bpr = bytes_per_pixel * width as usize;
    let padded_bpr = align_to(tight_bpr, COPY_ALIGNMENT);
    return_if!(padded_bpr == tight_bpr => padded.to_vec());

    let mut tight = vec![0u8; tight_bpr * height as usize];
    for row in 0..height as usize {
        let src = row * padded_bpr;
        let dst = row * tight_bpr;
        tight[dst..dst + tight_bpr].copy_from_slice(&padded[src..src + tight_bpr]);
    }

    tight
}

pub struct IBLRenderer {
    quality: IBLQuality,
    base_resolution: u32,

    equirect_layout: wgpu::BindGroupLayout,
    convolve_layout: wgpu::BindGroupLayout,
    brdf_layout: wgpu::BindGroupLayout,
    pbr_layout: wgpu::BindGroupLayout,

    equirect_pipeline: wgpu::ComputePipeline,
    irradiance_pipeline: wgpu::ComputePipeline,
    specular_pipeline: wgpu::ComputePipeline,
    brdf_pipeline: wgpu::ComputePipeline,

    uniforms: PrefilterUniforms,
    uniform_buffer: TrackedBuffer,

    environment_equirect: Option<TrackedTexture>,
    environment_cubemap: Option<TrackedTexture>,
    environment_view: Option<wgpu::TextureView>,
    irradiance_map: Option<TrackedTexture>,
    irradiance_view: Option<wgpu::TextureView>,
    specular_map: Option<TrackedTexture>,
    specular_view: Option<wgpu::TextureView>,
    brdf_lut: Option<TrackedTexture>,
    brdf_view: Option<wgpu::TextureView>,

    // M7: Optional overrides for budget fitting
    specular_size_override: Option<u32>,
    irradiance_size_override: Option<u32>,
    brdf_size_override: Option<u32>,

    env_sampler: wgpu::Sampler,
    equirect_sampler: wgpu::Sampler,
    cache: Option<IblCacheConfig>,
    pbr_bind_group: Option<wgpu::BindGroup>,
    is_initialized: bool,
}

mod brdf_lut;
mod cache;
mod constructor;
mod environment;
mod image_io;
mod irradiance;
mod prefilter;
mod runtime;

fn read_blob(reader: &mut BufReader<File>) -> Result<Vec<u8>, String> {
    let mut len_bytes = [0u8; 8];
    reader.read_exact(&mut len_bytes).map_err(string_context("Failed to read blob length"))?;
    let len = u64::from_le_bytes(len_bytes) as usize;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(string_context("Failed to read blob"))?;
    Ok(buf)
}

fn write_blob(writer: &mut BufWriter<File>, data: &[u8]) -> Result<(), String> {
    writer.write_all(&(data.len() as u64).to_le_bytes())
        .map_err(string_context("Failed to write blob length"))?;
    writer.write_all(data).map_err(string_context("Failed to write blob"))?;
    Ok(())
}

fn cubemap_data_len(base_size: u32, mip_levels: u32, bytes_per_pixel: usize) -> usize {
    let mut total = 0usize;
    for mip in 0..mip_levels {
        let size = (base_size >> mip).max(1);
        total += bytes_per_pixel * (size * size * CUBE_FACE_COUNT) as usize;
    }
    total
}
