// src/path_tracing/compute.rs
// Minimal GPU compute path tracer implementation (A1) using WGSL kernel and wgpu.
// This exists to create the compute pipeline, allocate buffers/textures, dispatch, and read back RGBA and AOVs.
// RELEVANT FILES:src/path_tracing/mod.rs,src/shaders/pt_kernel.wgsl,python/forge3d/path_tracing.py,src/lib.rs

use half::f16;

use crate::{
    core::{error::RenderError, gpu::{align_copy_bpr, try_ctx}, resource_tracker::TrackedTexture},
    path_tracing::{aov::{AovFrames, AovKind}, mesh::create_empty_mesh_buffers},
};

pub use super::compute_types::{Sphere, Uniforms};

mod dispatch;
pub(super) mod readback;
mod render;
mod setup;

struct DispatchResources {
    pipeline: wgpu::ComputePipeline,
    bg0: wgpu::BindGroup,
    bg1: wgpu::BindGroup,
    bg2: wgpu::BindGroup,
    bg3: wgpu::BindGroup,
    bg4: wgpu::BindGroup,
    out_tex: TrackedTexture,
    aov_frames: AovFrames,
}

pub struct PathTracerGPU;
