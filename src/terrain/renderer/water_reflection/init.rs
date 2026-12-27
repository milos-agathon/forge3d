use crate::core::{gpu_types::{DeviceSetup as _, QueueUpload as _}, error::RenderResult};
use super::uniforms::WaterReflectionUniforms;
use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

pub(in crate::terrain::renderer) struct WaterReflectionInitResources {
    pub(in crate::terrain::renderer) water_reflection_uniform_buffer: TrackedBuffer,
    pub(in crate::terrain::renderer) water_reflection_texture: TrackedTexture,
    pub(in crate::terrain::renderer) water_reflection_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) water_reflection_sampler: wgpu::Sampler,
    pub(in crate::terrain::renderer) water_reflection_depth_texture: TrackedTexture,
    pub(in crate::terrain::renderer) water_reflection_depth_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) water_reflection_size: (u32, u32),
    pub(in crate::terrain::renderer) water_reflection_fallback_view: wgpu::TextureView,
}

pub(in crate::terrain::renderer) fn create_water_reflection_init_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color_format: wgpu::TextureFormat,
) -> RenderResult<WaterReflectionInitResources> {
    let water_reflection_uniform_buffer = device.tracked_updatable_uniform(
        "terrain.water_reflection.uniform_buffer", &WaterReflectionUniforms::disabled(),
    )?;

    // A view must be bindable even when the reflection pass is disabled.
    // Allocate the half-resolution attachments only on an enabled draw.
    let water_reflection_resolution = 1u32;
    let water_reflection_texture = device.tracked_sampled_target(
        "terrain.water_reflection.texture",
        [water_reflection_resolution, water_reflection_resolution], color_format,
    )?;
    let water_reflection_view =
        water_reflection_texture.default_view();

    let water_reflection_depth_texture = device.tracked_attachment(
        "terrain.water_reflection.depth",
        [water_reflection_resolution, water_reflection_resolution], wgpu::TextureFormat::Depth32Float,
    )?;
    let water_reflection_depth_view =
        water_reflection_depth_texture.default_view();

    let water_reflection_sampler = device.deterministic_sampler(
        "terrain.water_reflection.sampler", wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest,
    );

    let water_reflection_fallback_texture =
        device.tracked_sampled_upload("terrain.water_reflection.fallback", [1, 1], color_format)?;
    let texel_bytes = color_format.block_copy_size(None).ok_or_else(|| {
        crate::core::error::RenderError::render(format!(
            "water reflection fallback format {color_format:?} has no single-texel copy size"
        ))
    })?;
    let transparent_texel = vec![0u8; texel_bytes as usize];
    queue.write_image_2d(&water_reflection_fallback_texture, &transparent_texel, texel_bytes, 1, 1);
    let water_reflection_fallback_view =
        water_reflection_fallback_texture.default_view();

    Ok(WaterReflectionInitResources {
        water_reflection_uniform_buffer,
        water_reflection_texture,
        water_reflection_view,
        water_reflection_sampler,
        water_reflection_depth_texture,
        water_reflection_depth_view,
        water_reflection_size: (water_reflection_resolution, water_reflection_resolution),
        water_reflection_fallback_view,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn rgba16float_fallback_upload_is_valid() {
        let context = crate::core::gpu::try_ctx().expect("physical GPU required");
        assert!(!context.software_fallback, "physical GPU required");
        context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let _resources = super::create_water_reflection_init_resources(
            &context.device,
            &context.queue,
            wgpu::TextureFormat::Rgba16Float,
        )
        .unwrap();
        context.queue.submit(std::iter::empty());
        context.device.poll(wgpu::Maintain::Wait);
        assert!(pollster::block_on(context.device.pop_error_scope()).is_none());
    }
}
