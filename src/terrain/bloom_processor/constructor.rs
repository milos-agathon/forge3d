use crate::core::{gpu_types::DeviceSetup as _, resource_tracker::tracked_empty_uniform_buffer};
use super::uniforms::{BloomBlurUniforms, BloomBrightPassUniforms, BloomCompositeUniforms};
use super::TerrainBloomProcessor;
use anyhow::Result;

impl TerrainBloomProcessor {
    /// Create a new bloom processor
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        use crate::core::gpu_types::layout;
        let brightpass_layout = device.bind_group_layout("terrain.bloom.brightpass_layout", &[
            layout::compute::unfilterable_texture_2d(0),
            layout::compute::write_only_texture_2d(1, wgpu::TextureFormat::Rgba8Unorm),
            layout::compute::uniform(2),
        ]);

        let blur_layout = device.bind_group_layout("terrain.bloom.blur_layout", &[
            layout::compute::unfilterable_texture_2d(0),
            layout::compute::write_only_texture_2d(1, wgpu::TextureFormat::Rgba8Unorm),
            layout::compute::uniform(2),
        ]);

        let composite_layout = device.bind_group_layout("terrain.bloom.composite_layout", &[
            layout::compute::unfilterable_texture_2d(0),
            layout::compute::unfilterable_texture_2d(1),
            layout::compute::write_only_texture_2d(2, wgpu::TextureFormat::Rgba8Unorm),
            layout::compute::uniform(3),
        ]);

        let brightpass_shader = device.registered_shader(
            "terrain.bloom.brightpass_shader", include_str!("../../shaders/bloom_brightpass.wgsl"),
        );
        let blur_h_shader = device.registered_shader(
            "terrain.bloom.blur_h_shader", include_str!("../../shaders/bloom_blur_h.wgsl"),
        );
        let blur_v_shader = device.registered_shader(
            "terrain.bloom.blur_v_shader", include_str!("../../shaders/bloom_blur_v.wgsl"),
        );
        let composite_shader = device.registered_shader(
            "terrain.bloom.composite_shader", include_str!("../../shaders/bloom_composite.wgsl"),
        );

        let brightpass_pipeline_layout =
            device.pipeline_layout("terrain.bloom.brightpass_pipeline_layout", &[&brightpass_layout]);
        let blur_pipeline_layout =
            device.layout_for("terrain.bloom.blur_pipeline_layout", &blur_layout);
        let composite_pipeline_layout =
            device.pipeline_layout("terrain.bloom.composite_pipeline_layout", &[&composite_layout]);

        repeat_calls! {
            bind [function crate::core::shader_registry::create_compute_pipeline_for_entry;
                before (device)
                after ("main")
            ];
            brightpass_pipeline => (
                "terrain.bloom.brightpass_pipeline",
                Some(&brightpass_pipeline_layout),
                &brightpass_shader,
            ),
            blur_h_pipeline => (
                "terrain.bloom.blur_h_pipeline",
                Some(&blur_pipeline_layout),
                &blur_h_shader,
            ),
            blur_v_pipeline => (
                "terrain.bloom.blur_v_pipeline",
                Some(&blur_pipeline_layout),
                &blur_v_shader,
            ),
            composite_pipeline => (
                "terrain.bloom.composite_pipeline",
                Some(&composite_pipeline_layout),
                &composite_shader,
            ),
        };

        let brightpass_uniform_buffer = tracked_empty_uniform_buffer::<BloomBrightPassUniforms>(
            device,
            "terrain.bloom.brightpass_uniforms",
        )?;
        let blur_uniform_buffer = tracked_empty_uniform_buffer::<BloomBlurUniforms>(
            device,
            "terrain.bloom.blur_uniforms",
        )?;
        let composite_uniform_buffer = tracked_empty_uniform_buffer::<BloomCompositeUniforms>(
            device,
            "terrain.bloom.composite_uniforms",
        )?;

        Ok(Self {
            brightpass_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            composite_pipeline,
            brightpass_layout,
            blur_layout,
            composite_layout,
            brightpass_uniform_buffer,
            blur_uniform_buffer,
            composite_uniform_buffer,
            bright_texture: None,
            bright_view: None,
            blur_temp_texture: None,
            blur_temp_view: None,
            blur_result_texture: None,
            blur_result_view: None,
            current_size: (0, 0),
        })
    }

    /// Ensure intermediate textures match the required size
    pub(super) fn ensure_textures(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<()> {
        return_if!(self.current_size == (width, height) && self.bright_texture.is_some() => Ok(()));

        log::info!(
            target: "terrain.bloom",
            "M2: Creating bloom intermediate textures: {}x{}",
            width,
            height
        );

        let bright_texture = device.tracked_sampled_storage(
            "terrain.bloom.bright_texture", [width, height], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let bright_view = bright_texture.default_view();

        let blur_temp_texture = device.tracked_sampled_storage(
            "terrain.bloom.blur_temp_texture", [width, height], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let blur_temp_view = blur_temp_texture.default_view();

        let blur_result_texture = device.tracked_sampled_storage(
            "terrain.bloom.blur_result_texture", [width, height], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        let blur_result_view =
            blur_result_texture.default_view();

        self.bright_texture = Some(bright_texture);
        self.bright_view = Some(bright_view);
        self.blur_temp_texture = Some(blur_temp_texture);
        self.blur_temp_view = Some(blur_temp_view);
        self.blur_result_texture = Some(blur_result_texture);
        self.blur_result_view = Some(blur_result_view);
        self.current_size = (width, height);
        Ok(())
    }
}
