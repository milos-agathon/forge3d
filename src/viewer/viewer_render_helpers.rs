// src/viewer/viewer_render_helpers.rs
// GPU render helper functions for the interactive viewer
// RELEVANT FILES: src/viewer/mod.rs

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, labeled_encoder};
use crate::core::{resource_tracker::tracked_updatable_uniform_buffer, gpu_types::draw_fullscreen};
use crate::renderer::readback::read_texture_tight;

/// Arguments for render_view_to_rgba8_ex
pub struct RenderViewArgs<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub comp_pl: &'a wgpu::RenderPipeline,
    pub comp_bgl: &'a wgpu::BindGroupLayout,
    pub sky_view: &'a wgpu::TextureView,
    pub depth_view: &'a wgpu::TextureView,
    pub fog_view: &'a wgpu::TextureView,
    pub surface_format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    pub far: f32,
    pub src_view: &'a wgpu::TextureView,
    pub mode: u32,
}

/// Render a texture view through the compositor pipeline and return as RGBA8 bytes
pub fn render_view_to_rgba8_ex(args: RenderViewArgs) -> anyhow::Result<Vec<u8>> {
    use crate::core::gpu_types::{descriptor, binding};
    use anyhow::Context;
    let RenderViewArgs {
        device,
        queue,
        comp_pl,
        comp_bgl,
        sky_view,
        depth_view,
        fog_view,
        surface_format,
        width,
        height,
        far,
        src_view,
        mode,
    } = args;

    // Uniform for mode and far
    let params: [f32; 4] = [mode as f32, far, 0.0, 0.0];
    let ub =
        tracked_updatable_uniform_buffer(device, "p51.comp.params", bytemuck::cast_slice(&params))?;
    // Sampler
    let comp_sampler = device.create_sampler(&descriptor::labeled_sampler("p51.comp.sampler"));
    // Bind group
    let bg = device.bind_group("p51.comp.bg", comp_bgl, &[
        binding::texture(0, src_view),
        binding::sampler(1, &comp_sampler),
        binding::resource(2, ub.as_entire_binding()),
        binding::texture(3, sky_view),
        binding::texture(4, depth_view),
        binding::texture(5, fog_view),
    ]);
    // Offscreen texture
    let tex = device.tracked_readback_target("p51.offscreen", [width, height], surface_format)?;
    let view = tex.default_view();
    let mut enc = labeled_encoder(device, "p51.comp.encoder");
    {
        let mut pass = enc.single_color_pass(
            "p51.comp.pass", &view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        );
        draw_fullscreen(&mut pass, comp_pl, &bg);
    }
    queue.submit(std::iter::once(enc.finish()));
    // Read back and format
    let mut data = read_texture_tight(device, queue, &tex, (width, height), surface_format)
        .context("read back offscreen")?;
    match surface_format {
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
            for px in data.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
        }
        _ => {}
    }
    for px in data.chunks_exact_mut(4) {
        px[3] = 255;
    }
    Ok(data)
}
