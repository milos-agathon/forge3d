use super::types::*;
use crate::core::error::{RenderError, RenderResult};
use crate::core::resource_tracker::{StorageBufferUsage, TrackedBuffer};
use crate::path_tracing::{alias_table::AliasTable, lighting::{GpuAreaLight, GpuDirectionalLight}};
use std::f32::consts::PI;
use wgpu::Device;

/// Create a GPU storage buffer of `Reservoir` elements initialized to default
pub fn create_reservoir_buffer(device: &Device, count: usize) -> RenderResult<TrackedBuffer> {
    let data = vec![Reservoir::default(); count.max(1)];
    let bytes = bytemuck::cast_slice(&data);
    StorageBufferUsage::COPY_SRC_DST.initialize(device, "restir-reservoir-buffer", bytes)
}

/// Create a GPU storage buffer with provided `LightSample` elements
pub fn create_light_samples_buffer(
    device: &Device,
    samples: &[LightSample],
) -> Result<TrackedBuffer, RenderError> {
    let bytes = bytemuck::cast_slice(samples);
    StorageBufferUsage::COPY_DST.initialize(device, "restir-light-samples-buffer", bytes)
}

/// Create an empty light samples buffer (0 elements)
pub fn empty_light_samples_buffer(device: &Device) -> Result<TrackedBuffer, RenderError> {
    // Allocate 64 bytes (minimum one WGSL LightSample with vec3 padding) to satisfy binding size
    let zeros: [u32; 16] = [0; 16];
    StorageBufferUsage::COPY_DST
        .initialize(device, "restir-light-samples-buffer", bytemuck::cast_slice(&zeros))
}

/// Create a GPU storage buffer with AliasEntry items for light sampling on GPU
pub fn create_alias_entries_buffer(
    device: &Device,
    entries: &[crate::path_tracing::alias_table::AliasEntry],
) -> Result<TrackedBuffer, RenderError> {
    let bytes = bytemuck::cast_slice(entries);
    StorageBufferUsage::COPY_DST.initialize(device, "restir-alias-entries-buffer", bytes)
}

/// Create an empty alias entries buffer (0 elements)
pub fn empty_alias_entries_buffer(device: &Device) -> Result<TrackedBuffer, RenderError> {
    // Allocate at least 64 bytes to avoid small binding size issues
    let zeros: [u32; 16] = [0; 16];
    StorageBufferUsage::COPY_DST
        .initialize(device, "restir-alias-entries-buffer", bytemuck::cast_slice(&zeros))
}

/// Build LightSample array and alias entries from area + directional lights, and upload to GPU buffers
pub fn build_light_samples_and_alias(
    device: &Device,
    area_lights: &[GpuAreaLight],
    directional_lights: &[GpuDirectionalLight],
) -> Result<(TrackedBuffer, TrackedBuffer, TrackedBuffer), RenderError> {
    fn luminance(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    let mut samples: Vec<LightSample> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();

    // Pack area lights (light_index = per-type index)
    for (i, a) in area_lights.iter().enumerate() {
        let idx = i as u32;
        let lum = luminance(a.color);
        let area = PI * a.radius * a.radius;
        let imp = select_value!(a.importance > 0.0 => a.importance; otherwise 1.0);
        let w = (a.intensity * lum * area * imp).max(0.0);
        weights.push(w);

        samples.push(LightSample {
            position: a.position,
            light_index: idx,
            // Area lights do not use a delta direction here; keep a fixed up-vector.
            direction: [0.0, 1.0, 0.0],
            // Store photometric intensity proxy
            intensity: (a.intensity * lum).max(0.0),
            light_type: 2, // 2 = area
            // params.x = radius
            params: [a.radius, 0.0, 0.0],
            _pad: [0; 4],
        });
    }

    // Pack directional lights (light_index = per-type index)
    for (i, d) in directional_lights.iter().enumerate() {
        let idx = i as u32;
        let lum = luminance(d.color);
        let imp = select_value!(d.importance > 0.0 => d.importance; otherwise 1.0);
        let w = (d.intensity * lum * imp).max(0.0);
        weights.push(w);

        // Directional lights travel along +direction; shading uses wi = -direction
        let dir = d.direction;
        let wi = [-dir[0], -dir[1], -dir[2]];
        samples.push(LightSample {
            position: [0.0, 0.0, 0.0],
            light_index: idx,
            direction: wi,
            intensity: (d.intensity * lum).max(0.0),
            light_type: 1, // 1 = directional
            params: [0.0, 0.0, 0.0],
            _pad: [0; 4],
        });
    }

    // If no lights, return empty buffers
    return_if!(samples.is_empty() =>
        Ok((
            empty_light_samples_buffer(device)?,
            empty_alias_entries_buffer(device)?,
            empty_light_probs_buffer(device)?,
        )));

    let table = AliasTable::new(&weights);
    let light_buf = create_light_samples_buffer(device, &samples)?;
    let alias_buf = create_alias_entries_buffer(device, table.entries())?;
    // Build normalized probabilities
    let sum_w: f32 = weights.iter().copied().sum();
    let probs: Vec<f32> = if sum_w > 0.0 {
        weights.iter().map(|w| w / sum_w).collect()
    } else {
        let n = weights.len() as f32;
        weights.iter().map(|_| 1.0f32 / n).collect()
    };
    let probs_buf = create_light_probs_buffer(device, &probs)?;
    Ok((light_buf, alias_buf, probs_buf))
}

/// Create GPU buffer for per-light probabilities
pub fn create_light_probs_buffer(device: &Device, probs: &[f32]) -> RenderResult<TrackedBuffer> {
    let bytes = bytemuck::cast_slice(probs);
    StorageBufferUsage::COPY_DST.initialize(device, "restir-light-probs-buffer", bytes)
}

pub fn empty_light_probs_buffer(device: &Device) -> Result<TrackedBuffer, RenderError> {
    // Allocate at least 64 bytes to avoid small binding size issues
    let zeros: [u32; 16] = [0; 16];
    StorageBufferUsage::COPY_DST
        .initialize(device, "restir-light-probs-buffer", bytemuck::cast_slice(&zeros))
}

/// Create diagnostics flags buffer for spatial reuse visualization (one u32 per pixel)
pub fn create_diag_flags_buffer(
    device: &Device,
    pixel_count: usize,
) -> Result<TrackedBuffer, RenderError> {
    let zeros: Vec<u32> = vec![0u32; pixel_count];
    StorageBufferUsage::COPY_DST
        .initialize(device, "restir-diag-flags-buffer", bytemuck::cast_slice(&zeros))
}

/// Create debug AOV buffer (vec4 per pixel) for color-coded diagnostics
pub fn create_debug_aov_buffer(device: &Device, pixel_count: usize) -> RenderResult<TrackedBuffer> {
    let zeros: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 0.0]; pixel_count];
    StorageBufferUsage::COPY_SRC_DST
        .initialize(device, "restir-debug-aov-buffer", bytemuck::cast_slice(&zeros))
}

/// Create ReSTIR G-buffer (vec4 per pixel): normal.xyz, roughness
pub fn create_restir_gbuffer(device: &Device, pixel_count: usize) -> RenderResult<TrackedBuffer> {
    let zeros: Vec<[f32; 4]> = vec![[0.0, 0.0, 1.0, 1.0]; pixel_count];
    StorageBufferUsage::COPY_SRC_DST
        .initialize(device, "restir-gbuffer-nrm-rough", bytemuck::cast_slice(&zeros))
}

/// Create ReSTIR G-buffer for world position (vec4 per pixel): position.xyz, 1.0
pub fn create_restir_gbuffer_pos(
    device: &Device,
    pixel_count: usize,
) -> Result<TrackedBuffer, RenderError> {
    let zeros: Vec<[f32; 4]> = vec![[0.0, 0.0, 0.0, 1.0]; pixel_count];
    StorageBufferUsage::COPY_SRC_DST
        .initialize(device, "restir-gbuffer-pos", bytemuck::cast_slice(&zeros))
}
