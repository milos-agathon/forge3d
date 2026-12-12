//! Blend state configurations for Order Independent Transparency.
//!
//! Provides blend states for accumulation and reveal buffers used in weighted OIT.

use crate::core::gpu_types::descriptor::{blend_add, blended_color_target};

/// Get MRT color target states for OIT accumulation pass.
pub fn get_mrt_color_targets() -> [Option<wgpu::ColorTargetState>; 2] {
    [Some(accum_target_state()), Some(reveal_target_state())]
}

/// Get blend state for color accumulation buffer.
///
/// Uses additive blending for weighted color accumulation.
pub fn get_accum_blend_state() -> wgpu::BlendState {
    blend_add(wgpu::BlendFactor::One, wgpu::BlendFactor::One)
}

/// Get blend state for reveal accumulation buffer.
///
/// Uses multiplicative blending for alpha reveal tracking.
///
/// The reveal attachment is R16Float, so the source value lives in the color
/// component rather than an alpha channel. Use OneMinusSrc, not
/// OneMinusSrcAlpha, to multiply the destination by (1 - alpha).
pub fn get_reveal_blend_state() -> wgpu::BlendState {
    blend_add(wgpu::BlendFactor::Zero, wgpu::BlendFactor::OneMinusSrc)
}

/// Get ColorTargetState for accumulation buffer (Rgba16Float format).
pub fn accum_target_state() -> wgpu::ColorTargetState {
    blended_color_target(
        wgpu::TextureFormat::Rgba16Float,
        get_accum_blend_state(),
    )
}

/// Get ColorTargetState for reveal buffer (R16Float format).
pub fn reveal_target_state() -> wgpu::ColorTargetState {
    blended_color_target(
        wgpu::TextureFormat::R16Float,
        get_reveal_blend_state(),
    )
}

/// Calculate OIT weight for a fragment based on depth and alpha.
///
/// Uses the McGuire & Mara weight function:
/// `w = alpha * clamp(0.03 / (1e-5 + pow(z/200, 4)), 1e-2, 3e3)`
pub fn calculate_weight(depth: f32, alpha: f32) -> f32 {
    let z_norm = depth / 200.0;
    alpha * (0.03 / (1e-5 + z_norm.powi(4))).clamp(1e-2, 3e3)
}
