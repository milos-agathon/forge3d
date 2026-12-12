use super::types::{HdrFormat, HdrTexture, HdrTextureConfig};
use crate::core::{error::{RenderError, RenderResult}, resource_tracker::tracked_create_texture};
use crate::core::{memory_tracker::{global_tracker, MemoryMetrics}, texture_layout::TransferLayout};

pub fn create_texture_rgba32f(data: &[f32], config: HdrTextureConfig) -> RenderResult<HdrTexture> {
    reject_if!(config.format != HdrFormat::Rgba32Float =>
        RenderError::upload("create_texture_rgba32f requires Rgba32Float format"));

    create_hdr_texture_internal(bytemuck::cast_slice(data), config)
}

pub fn create_texture_rgba16f(data: &[u16], config: HdrTextureConfig) -> RenderResult<HdrTexture> {
    reject_if!(config.format != HdrFormat::Rgba16Float =>
        RenderError::upload("create_texture_rgba16f requires Rgba16Float format"));

    create_hdr_texture_internal(bytemuck::cast_slice(data), config)
}

pub fn create_texture_rgb32f_with_alpha(
    rgb_data: &[f32],
    alpha: f32,
    config: HdrTextureConfig,
) -> RenderResult<HdrTexture> {
    reject_if!(config.format != HdrFormat::Rgba32Float =>
        RenderError::upload("create_texture_rgb32f_with_alpha requires Rgba32Float format"));

    let pixel_count = (config.width * config.height) as usize;
    reject_if!(rgb_data.len() != pixel_count * 3 =>
        RenderError::upload(format!(
            "RGB data length mismatch: expected {} ({}x{}x3), got {}",
            pixel_count * 3,
            config.width,
            config.height,
            rgb_data.len()
        )));

    let mut rgba_data = Vec::with_capacity(pixel_count * 4);
    for i in 0..pixel_count {
        let base = i * 3;
        rgba_data.push(rgb_data[base]);
        rgba_data.push(rgb_data[base + 1]);
        rgba_data.push(rgb_data[base + 2]);
        rgba_data.push(alpha);
    }

    create_texture_rgba32f(&rgba_data, config)
}

fn create_hdr_texture_internal(data: &[u8], config: HdrTextureConfig) -> RenderResult<HdrTexture> {
    use crate::core::gpu_types::extent_2d;
    validate_config(&config)?;

    let g = crate::core::gpu::try_ctx()?;
    let format = config.format.to_wgpu();

    let texture_size =
        crate::core::texture_layout::resident_2d_size(config.width, config.height, format);
    let tracker = global_tracker();
    let current_metrics = tracker.get_metrics();
    check_hdr_budget(texture_size, &current_metrics)?;

    let mip_level_count = if config.generate_mipmaps {
        (config.width.max(config.height) as f32).log2().floor() as u32 + 1
    } else {
        1
    };

    let texture = tracked_create_texture(
        &g.device,
        &crate::core::gpu_types::descriptor::mip_chain(
            config.label.as_deref(), extent_2d(config.width, config.height),
            mip_level_count, format,
            config.usage,
        ),
    )?;

    upload_texture_data(
        &g.queue,
        &texture,
        data,
        config.width,
        config.height,
        config.format,
    )?;

    let view = texture.default_view();

    Ok(HdrTexture {
        texture,
        view,
        format: config.format,
        width: config.width,
        height: config.height,
    })
}

fn upload_texture_data(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    data: &[u8],
    width: u32,
    height: u32,
    format: HdrFormat,
) -> RenderResult<()> {
    use crate::core::gpu_types::extent_2d;
    let layout = TransferLayout::queue_write(
        format.to_wgpu(),
        wgpu::TextureAspect::All,
        extent_2d(width, height),
    )
    .map_err(RenderError::upload)?;
    let expected_size = layout.payload_bytes as usize;

    reject_if!(data.len() != expected_size =>
        RenderError::upload(format!(
            "Data size mismatch: expected {} bytes, got {}",
            expected_size,
            data.len()
        )));

    queue.write_texture(
        texture.as_image_copy(),
        data,
        layout.image_data_layout(),
        extent_2d(width, height),
    );

    Ok(())
}

pub(super) fn check_hdr_budget(texture_size: u64, metrics: &MemoryMetrics) -> RenderResult<()> {
    reject_if!(metrics.total_bytes > metrics.limit_bytes
        || texture_size > metrics.limit_bytes.saturating_sub(metrics.total_bytes) =>
        RenderError::upload(format!(
            "HDR texture ({} bytes) would exceed memory budget. Current: {} bytes, limit: {} bytes",
            texture_size, metrics.total_bytes, metrics.limit_bytes
        )));
    Ok(())
}

#[cfg(test)]
pub(super) fn align_copy_bytes_per_row(bytes_per_row: u32) -> u32 {
    crate::core::texture_layout::align_copy_row(bytes_per_row).expect("Texture row exceeds u32")
}

pub(super) fn validate_config(config: &HdrTextureConfig) -> RenderResult<()> {
    reject_if!(config.width == 0 || config.height == 0 =>
        RenderError::upload("Texture dimensions must be > 0"));

    const MAX_TEXTURE_SIZE: u32 = 16384;
    reject_if!(config.width > MAX_TEXTURE_SIZE || config.height > MAX_TEXTURE_SIZE =>
        RenderError::upload(format!(
            "Texture dimensions too large: {}x{}, maximum is {}x{}",
            config.width, config.height, MAX_TEXTURE_SIZE, MAX_TEXTURE_SIZE
        )));

    Ok(())
}

pub fn create_hdr_lut_1d(data: &[f32], width: u32, format: HdrFormat) -> RenderResult<HdrTexture> {
    let config = HdrTextureConfig {
        label: Some("hdr-lut-1d".to_string()),
        width,
        height: 1,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        generate_mipmaps: false,
    };

    match format {
        HdrFormat::Rgba32Float => create_texture_rgba32f(data, config),
        HdrFormat::Rgba16Float => {
            let f16_data: Vec<u16> =
                crate::util::map_collect(data.iter(), |&f| half::f16::from_f32(f).to_bits());
            create_texture_rgba16f(&f16_data, config)
        }
    }
}

pub fn create_hdr_environment_map(
    data: &[f32],
    width: u32,
    height: u32,
) -> RenderResult<HdrTexture> {
    let config = HdrTextureConfig {
        label: Some("hdr-environment-map".to_string()),
        width,
        height,
        format: HdrFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        generate_mipmaps: true,
    };

    create_texture_rgba32f(data, config)
}
