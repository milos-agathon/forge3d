// src/viewer/terrain/post_process.rs
// Full-screen post-process pass for lens effects (distortion, CA, vignette)

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, draw_fullscreen};
use super::pbr_renderer::LensEffectsConfig;
use crate::core::resource_tracker::{
    tracked_updatable_uniform_buffer, tracked_create_texture, TrackedBuffer, TrackedTexture,
};
use std::sync::Arc;
use wgpu::{Device, TextureFormat};

/// Post-process uniforms for lens effects
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PostProcessUniforms {
    /// Screen dimensions: width, height, 1/width, 1/height
    pub screen_dims: [f32; 4],
    /// Lens params: distortion, chromatic_aberration, vignette_strength, vignette_radius
    pub lens_params: [f32; 4],
    /// Lens params 2: vignette_softness, _, _, _
    pub lens_params2: [f32; 4],
}

/// Full-screen post-process pass manager
/// Linear-HDR value that the canonical-media resolve
/// (`pow(aces_tonemap(x), 1/2.2)`) maps to `display`.
///
/// The legacy viewer clears to `background_color` as a display value that
/// bypasses the in-shader tonemap. On the media path the clear goes through
/// the resolve, so clearing with the raw colour lifts a near-black background
/// to grey. Clearing with this inverse keeps the background identical while
/// media in front of it still adds in-scatter.
pub(crate) fn linear_hdr_for_display(display: [f32; 3]) -> [f32; 3] {
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;
    // The ACES fit saturates at 1.0; stay just below so the root is finite.
    const MAX_TONEMAPPED: f32 = 1.0 - f32::EPSILON;
    display.map(|value| {
        let y = value.clamp(0.0, 1.0).powf(2.2).min(MAX_TONEMAPPED);
        // y = x(Ax + B) / (x(Cx + D) + E)  =>  (A - yC)x^2 + (B - yD)x - yE = 0
        let qa = A - y * C;
        let qb = B - y * D;
        let qc = -y * E;
        (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)
    })
}

pub(super) fn create_effect_target(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
) -> crate::core::error::RenderResult<(TrackedTexture, wgpu::TextureView)> {
    use crate::core::gpu_types::texture_2d_descriptor;
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let descriptor = texture_2d_descriptor(label, width, height, format, usage);
    let texture = tracked_create_texture(device, &descriptor)?;
    let view = texture.default_view();
    Ok((texture, view))
}

pub(super) struct FullscreenPassLabels {
    pub layout: &'static str,
    pub shader: &'static str,
    pub pipeline: &'static str,
    pub sampler: &'static str,
}

pub(super) fn create_fullscreen_pass(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
    labels: FullscreenPassLabels,
    shader_source: &str,
    fragment_entry: &str,
    surface_format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::Sampler) {
    use crate::core::{gpu_types::descriptor, shader_registry::create_labeled_shader_module};

    let pipeline_layout = device.pipeline_layout(labels.layout, &[bind_group_layout]);
    let shader = create_labeled_shader_module(device, labels.shader, shader_source);
    let pipeline = descriptor::fullscreen_pipeline(
        device, labels.pipeline,
        Some(&pipeline_layout), &shader,
        "vs_main", fragment_entry,
        surface_format,
    );
    let sampler = device.linear_sampler(labels.sampler, wgpu::FilterMode::Nearest);
    (pipeline, sampler)
}

pub(super) fn color_effect_layout(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    use crate::core::gpu_types::layout;
    use wgpu::ShaderStages;

    device.bind_group_layout(label, &[
        layout::filterable_texture_2d(0, ShaderStages::FRAGMENT),
        layout::filtering_sampler(1, ShaderStages::FRAGMENT),
        layout::uniform(2, ShaderStages::FRAGMENT),
    ])
}

pub struct PostProcessPass {
    device: Arc<wgpu::Device>,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: TrackedBuffer,
    // Intermediate texture for ping-pong rendering
    intermediate_texture: Option<TrackedTexture>,
    pub intermediate_view: Option<wgpu::TextureView>,
    current_size: (u32, u32),
    current_format: Option<wgpu::TextureFormat>,
}

impl PostProcessPass {
    pub fn new(device: Arc<Device>, surface_format: TextureFormat) -> anyhow::Result<Self> {
        let bind_group_layout = color_effect_layout(&device, "post_process.bind_group_layout");

        let (pipeline, sampler) = create_fullscreen_pass(
            &device,
            &bind_group_layout,
            FullscreenPassLabels {
                layout: "post_process.pipeline_layout",
                shader: "post_process.shader",
                pipeline: "post_process.pipeline",
                sampler: "post_process.sampler",
            },
            POST_PROCESS_SHADER,
            "fs_main",
            surface_format,
        );

        // Create uniform buffer
        let uniform_buffer = tracked_updatable_uniform_buffer(
            &device,
            "post_process.uniforms",
            bytemuck::cast_slice(&[PostProcessUniforms {
                screen_dims: [1.0, 1.0, 1.0, 1.0],
                lens_params: [0.0, 0.0, 0.0, 0.7],
                lens_params2: [0.3, 0.0, 0.0, 0.0],
            }]),
        )?;

        Ok(Self {
            device,
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
            intermediate_texture: None,
            intermediate_view: None,
            current_size: (0, 0),
            current_format: None,
        })
    }

    /// Ensure intermediate texture is allocated at the correct size
    fn ensure_intermediate_texture(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> anyhow::Result<()> {
        if self.current_size != (width, height)
            || self.current_format != Some(format)
            || self.intermediate_texture.is_none()
        {
            let (texture, view) =
                create_effect_target(&self.device, "post_process.intermediate", (width, height), format)?;
            self.intermediate_view = Some(view);
            self.intermediate_texture = Some(texture);
            self.current_size = (width, height);
            self.current_format = Some(format);
        }
        Ok(())
    }

    /// Get the intermediate texture view for rendering the scene to
    pub fn get_intermediate_view(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> anyhow::Result<&wgpu::TextureView> {
        self.ensure_intermediate_texture(width, height, format)?;
        Ok(self.intermediate_view.as_ref().unwrap())
    }

    pub fn apply_from_input(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        viewport: (u32, u32),
        lens: &LensEffectsConfig,
    ) {
        self.apply_from_input_internal(encoder, queue, input_view, output_view, viewport, lens, false);
    }

    /// Resolve a linear-HDR input into the display/output format. This is the
    /// single authoritative tonemap on the canonical-media viewer path.
    pub fn apply_from_linear_hdr(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        viewport: (u32, u32),
        lens: &LensEffectsConfig,
    ) {
        self.apply_from_input_internal(encoder, queue, input_view, output_view, viewport, lens, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_from_input_internal(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        viewport: (u32, u32),
        lens: &LensEffectsConfig,
        tonemap_linear_hdr: bool,
    ) {
        let (width, height) = viewport;
        let LensEffectsConfig {
            enabled,
            mut distortion,
            mut chromatic_aberration,
            mut vignette_strength,
            vignette_radius,
            vignette_softness,
        } = *lens;
        if tonemap_linear_hdr && !enabled {
            distortion = 0.0;
            chromatic_aberration = 0.0;
            vignette_strength = 0.0;
        }
        let uniforms = PostProcessUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            lens_params: [
                distortion,
                chromatic_aberration,
                vignette_strength,
                vignette_radius,
            ],
            lens_params2: [
                vignette_softness,
                if tonemap_linear_hdr { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        self.encode(encoder, input_view, output_view, wgpu::LoadOp::Clear(wgpu::Color::BLACK));
    }

    /// Apply post-process effects and render to final target
    pub fn apply(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        output_view: &wgpu::TextureView,
        viewport: (u32, u32),
        lens: &LensEffectsConfig,
    ) {
        let (width, height) = viewport;
        let LensEffectsConfig {
            distortion,
            chromatic_aberration,
            vignette_strength,
            vignette_radius,
            vignette_softness,
            ..
        } = *lens;
        let uniforms = PostProcessUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            lens_params: [
                distortion,
                chromatic_aberration,
                vignette_strength,
                vignette_radius,
            ],
            lens_params2: [vignette_softness, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        // Create bind group with intermediate texture as input
        let input_view = self
            .intermediate_view
            .as_ref()
            .expect("Intermediate texture not allocated");
        self.encode(encoder, input_view, output_view, wgpu::LoadOp::Load);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
    ) {
        use crate::core::gpu_types::binding;
        let bind_group = self.device.bind_group("post_process.bind_group", &self.bind_group_layout, &[
            binding::texture(0, input_view),
            binding::sampler(1, &self.sampler),
            binding::resource(2, self.uniform_buffer.as_entire_binding()),
        ]);

        let mut pass = encoder.single_color_pass("post_process.render_pass", output_view, load);

        draw_fullscreen(&mut pass, &self.pipeline, &bind_group);
    }
}

/// Post-process shader with full-screen triangle, distortion, CA, and vignette
const POST_PROCESS_SHADER: &str = r#"
// Post-process shader for lens effects

struct Uniforms {
    screen_dims: vec4<f32>,    // width, height, 1/width, 1/height
    lens_params: vec4<f32>,    // distortion, chromatic_aberration, vignette_strength, vignette_radius
    lens_params2: vec4<f32>,   // vignette_softness, tonemap_linear_hdr, _, _
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Full-screen triangle vertex shader
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Generate full-screen triangle covering [-1,1] clip space
    // Vertex 0: (-1, -1), Vertex 1: (3, -1), Vertex 2: (-1, 3)
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32(vertex_index >> 1u) * 4 - 1);
    
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // UV: (0,1) at top-left, (1,0) at bottom-right
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

// Barrel distortion (Brown-Conrady model, simplified)
fn apply_distortion(uv: vec2<f32>, k: f32) -> vec2<f32> {
    let centered = uv - 0.5;
    let r2 = dot(centered, centered);
    let factor = 1.0 + k * r2;
    return centered * factor + 0.5;
}

// Clamp UV to valid texture range
fn clamp_uv(uv: vec2<f32>) -> vec2<f32> {
    return clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
}

fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let distortion = u.lens_params.x;
    let ca_strength = u.lens_params.y;
    let vignette_strength = u.lens_params.z;
    let vignette_radius = u.lens_params.w;
    let vignette_softness = u.lens_params2.x;
    
    var uv = in.uv;
    
    // Apply barrel distortion
    if abs(distortion) > 0.001 {
        uv = apply_distortion(uv, distortion);
    }
    
    var color: vec3<f32>;
    
    // Apply chromatic aberration (radial RGB split)
    if ca_strength > 0.001 {
        let centered = uv - 0.5;
        let r_uv = clamp_uv(centered * (1.0 + ca_strength) + 0.5);
        let g_uv = clamp_uv(uv);
        let b_uv = clamp_uv(centered * (1.0 - ca_strength) + 0.5);
        
        color = vec3<f32>(
            textureSample(input_tex, samp, r_uv).r,
            textureSample(input_tex, samp, g_uv).g,
            textureSample(input_tex, samp, b_uv).b
        );
    } else {
        color = textureSample(input_tex, samp, clamp_uv(uv)).rgb;
    }
    
    // Apply vignette
    if vignette_strength > 0.001 {
        let center_dist = length(in.uv - vec2<f32>(0.5));
        let vignette = 1.0 - smoothstep(
            vignette_radius - vignette_softness,
            vignette_radius + vignette_softness,
            center_dist * 2.0
        );
        color = color * mix(1.0, vignette, vignette_strength);
    }


    if u.lens_params2.y > 0.5 {
        color = pow(aces_tonemap(max(color, vec3<f32>(0.0))), vec3<f32>(1.0 / 2.2));
    }
    
    return vec4<f32>(color, 1.0);
}
"#;

#[cfg(test)]
mod linear_hdr_for_display_tests {
    use super::linear_hdr_for_display;

    fn resolve(x: f32) -> f32 {
        let aces = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        aces.clamp(0.0, 1.0).powf(1.0 / 2.2)
    }

    #[test]
    fn resolve_returns_the_display_background() {
        for display in [0.0_f32, 0.004, 0.009, 0.05, 0.5, 0.9] {
            let linear = linear_hdr_for_display([display; 3])[0];
            assert!(linear.is_finite() && linear >= 0.0, "{display} -> {linear}");
            assert!((resolve(linear) - display).abs() < 1e-4, "{display} -> {}", resolve(linear));
        }
    }

    #[test]
    fn white_background_stays_finite() {
        assert!(linear_hdr_for_display([1.0; 3])[0].is_finite());
    }
}

#[cfg(test)]
mod tests {
    use super::POST_PROCESS_SHADER;

    #[test]
    fn canonical_media_resolve_contains_one_authoritative_tonemap_call() {
        assert!(POST_PROCESS_SHADER.contains("u.lens_params2.y > 0.5"));
        assert_eq!(
            POST_PROCESS_SHADER
                .matches("color = pow(aces_tonemap")
                .count(),
            1
        );
    }
}
