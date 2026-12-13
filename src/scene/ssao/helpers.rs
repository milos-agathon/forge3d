fn create_ssao_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> Result<(TrackedTexture, wgpu::TextureView), RenderError> {
    // AO textures are single-channel float; match ssao.wgsl's r32float storage textures.
    let texture = device.tracked_sampled_storage_readback(
        label, [width, height], wgpu::TextureFormat::R32Float,
    )?;
    let view = texture.default_view();
    Ok((texture, view))
}

fn compute_ssao_proj_scale(height: u32, projection: &glam::Mat4) -> f32 {
    (0.5 * height.max(1) as f32 * projection.y_axis.y.abs()).max(1e-4)
}
