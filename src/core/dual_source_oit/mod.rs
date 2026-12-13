//! B16: Dual-source blending Order Independent Transparency
//! High-quality OIT using dual-source color blending with WBOIT fallback

use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};
use bytemuck::{Pod, Zeroable};

mod constructor;
mod controls;
mod pass;
mod pipeline;

/// Dual-source OIT rendering mode
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualSourceOITMode {
    Disabled,
    DualSource,
    WBOITFallback,
    Automatic,
}

impl DualSourceOITMode {
    fn supported(dual_source_supported: bool) -> Self {
        select_value!(dual_source_supported => Self::DualSource; otherwise Self::WBOITFallback)
    }
}

/// Quality settings for dual-source OIT
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualSourceOITQuality {
    Low,
    Medium,
    High,
    Ultra,
}

settings_with_defaults! {
    /// Dual-source OIT uniforms matching WGSL layout
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct DualSourceOITUniforms {
        pub alpha_correction: f32 = 1.0,
        pub depth_weight_scale: f32 = 1.0,
        pub max_fragments: f32 = 8.0,
        pub premultiply_factor: f32 = 1.0,
    }
}

settings_with_defaults! {
    /// Composition uniforms for final blending
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct DualSourceComposeUniforms {
        pub use_dual_source: u32 = 0,
        pub tone_mapping_mode: u32 = 1,
        pub exposure: f32 = 0.0,
        pub gamma: f32 = 2.2,
    }
}

/// Dual-source OIT renderer state
pub struct DualSourceOITRenderer {
    mode: DualSourceOITMode,
    quality: DualSourceOITQuality,
    enabled: bool,
    width: u32,
    height: u32,
    dual_source_supported: bool,
    _max_dual_source_targets: u32,
    uniforms_buffer: TrackedBuffer,
    compose_uniforms_buffer: TrackedBuffer,
    dual_source_color_texture: Option<TrackedTexture>,
    dual_source_color_view: Option<wgpu::TextureView>,
    wboit_color_accum: Option<TrackedTexture>,
    wboit_reveal_accum: Option<TrackedTexture>,
    wboit_color_view: Option<wgpu::TextureView>,
    wboit_reveal_view: Option<wgpu::TextureView>,
    dual_source_shader: wgpu::ShaderModule,
    _compose_shader: wgpu::ShaderModule,
    dual_source_bind_group_layout: wgpu::BindGroupLayout,
    _compose_bind_group_layout: wgpu::BindGroupLayout,
    dual_source_pipeline: Option<wgpu::RenderPipeline>,
    compose_pipeline: wgpu::RenderPipeline,
    _dual_source_bind_group: Option<wgpu::BindGroup>,
    compose_bind_group: Option<wgpu::BindGroup>,
    _sampler: wgpu::Sampler,
    frame_stats: DualSourceOITStats,
    uniforms: DualSourceOITUniforms,
    compose_uniforms: DualSourceComposeUniforms,
}

/// Performance and quality statistics
#[derive(Debug, Clone, Copy, Default)]
pub struct DualSourceOITStats {
    pub frames_rendered: u64,
    pub dual_source_frames: u64,
    pub wboit_fallback_frames: u64,
    pub average_fragment_count: f32,
    pub peak_fragment_count: f32,
    pub quality_score: f32,
}
