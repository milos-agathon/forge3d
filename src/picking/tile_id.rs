// src/picking/tile_id.rs
// Small-tile ID buffer rendering for efficient hover/pick operations
// Part of Plan 2: Standard GPU Ray Picking + Hover Support

use super::id_buffer::{IdPassKind, IdPassResources};
use crate::core::error::RenderResult;
use wgpu::{BindGroup, Device, RenderPipeline, TextureView};

/// Default tile size for ID buffer rendering
pub const DEFAULT_TILE_SIZE: u32 = 64;

/// Uniforms for tile ID rendering
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TileIdUniforms {
    /// View-projection matrix
    pub view_proj: [[f32; 4]; 4],
    /// Tile viewport offset (in pixels from full-res origin)
    pub tile_offset: [f32; 2],
    /// Tile size in pixels
    pub tile_size: [f32; 2],
    /// Full resolution dimensions
    pub full_resolution: [f32; 2],
    /// Depth bias for z-fighting prevention
    pub depth_bias: f32,
    /// Padding
    pub _pad: f32,
}

/// WGSL shader for tile ID buffer rendering
pub const TILE_ID_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    tile_offset: vec2<f32>,
    tile_size: vec2<f32>,
    full_resolution: vec2<f32>,
    depth_bias: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) feature_id: u32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) feature_id: u32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    var pos = in.position;
    pos.y += u.depth_bias;
    
    // Standard clip-space transform
    var clip = u.view_proj * vec4<f32>(pos, 1.0);
    
    // Adjust clip coordinates to render only the tile region
    // NDC range is [-1, 1], we need to map tile_offset/full_resolution to this
    let ndc_offset = (u.tile_offset / u.full_resolution) * 2.0 - 1.0;
    let ndc_scale = u.tile_size / u.full_resolution;
    
    // Remap to tile viewport
    clip.x = (clip.x / clip.w - ndc_offset.x) / ndc_scale.x * clip.w;
    clip.y = (clip.y / clip.w + ndc_offset.y) / ndc_scale.y * clip.w;
    
    out.clip_pos = clip;
    out.feature_id = in.feature_id;
    
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) u32 {
    return in.feature_id;
}
"#;

/// Tile ID buffer pass for efficient hover picking
pub struct TileIdPass {
    resources: IdPassResources,
    tile_size: u32,
}

impl TileIdPass {
    /// Create a new tile ID pass
    pub fn new(device: &Device, tile_size: u32) -> RenderResult<Self> {
        let tile_size = tile_size.max(16).min(256);
        Ok(Self {
            resources: IdPassResources::new(
                device,
                tile_size,
                tile_size,
                IdPassKind::Tile,
                TILE_ID_SHADER,
                std::mem::size_of::<TileIdUniforms>() as u64,
            )?,
            tile_size,
        })
    }

    field_getters! {
        /// Get the tile size
        pub fn tile_size(&self) -> u32 = tile_size;

        /// Get the ID texture for readback
        pub fn id_texture(&self) -> &wgpu::Texture = &resources.id_texture;

        /// Get the ID texture view
        pub fn id_view(&self) -> &TextureView = &resources.id_view;

        /// Get the depth view
        pub fn depth_view(&self) -> &TextureView = &resources.depth_view;

        /// Get the pipeline
        pub fn pipeline(&self) -> &RenderPipeline = &resources.pipeline;

        /// Get the bind group
        pub fn bind_group(&self) -> &BindGroup = &resources.bind_group;

        /// Get the uniform buffer
        pub fn uniform_buffer(&self) -> &wgpu::Buffer = &resources.uniform_buffer;
    }

    /// Begin a tile render pass
    pub fn begin_pass<'a>(&'a self, encoder: &'a mut wgpu::CommandEncoder) -> wgpu::RenderPass<'a> {
        self.resources
            .begin_pass(encoder, "tile_id_render_pass", wgpu::StoreOp::Discard)
    }
}

crate::core::record_with_constructor! {
    /// Vertex format for tile ID rendering
    #[repr(C)]
    #[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct TileIdVertex {
        pub position: [f32; 3],
        pub feature_id: u32,
    }
    /// Create a new tile ID vertex
    pub fn new(fields);
}
