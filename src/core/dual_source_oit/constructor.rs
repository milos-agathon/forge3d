use crate::core::{error::error_string, gpu_types::DeviceSetup as _};
use super::*;

impl DualSourceOITRenderer {
    /// Create new dual-source OIT renderer
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        use crate::core::gpu_types::{descriptor, layout};
        let dual_source_supported = Self::detect_dual_source_support(device);
        let max_dual_source_targets = if dual_source_supported { 2 } else { 0 };

        let dual_source_shader = device.registered_shader(
            "DualSourceOIT.Shader", include_str!("../../shaders/oit_dual_source.wgsl"),
        );
        let compose_shader = device.registered_shader(
            "DualSourceOIT.Compose", include_str!("../../shaders/oit_dual_source_compose.wgsl"),
        );

        let uniforms = DualSourceOITUniforms::default();
        let uniforms_buffer = device.tracked_updatable_uniform("DualSourceOIT.Uniforms", &uniforms)
            .map_err(error_string)?;

        let compose_uniforms = DualSourceComposeUniforms::default();
        let compose_uniforms_buffer = device
            .tracked_updatable_uniform("DualSourceOIT.ComposeUniforms", &compose_uniforms)
            .map_err(error_string)?;

        let dual_source_bind_group_layout = device.bind_group_layout(
            "DualSourceOIT.BindGroupLayout",
            &[layout::uniform(0, wgpu::ShaderStages::FRAGMENT)],
        );

        let compose_bind_group_layout = layout::for_stage!(
            device, "DualSourceOIT.ComposeBindGroupLayout", wgpu::ShaderStages::FRAGMENT;
            0 => uniform,
            1 => filterable_texture_2d,
            2 => filterable_texture_2d,
            3 => filterable_texture_2d,
            4 => filterable_texture_2d,
            5 => filtering_sampler,
        );

        let sampler = device.linear_sampler("DualSourceOIT.Sampler", wgpu::FilterMode::Nearest);

        let compose_pipeline_layout =
            device.pipeline_layout("DualSourceOIT.ComposePipelineLayout", &[&compose_bind_group_layout]);
        let compose_pipeline = descriptor::fullscreen_main(
            device, "DualSourceOIT.ComposePipeline",
            &compose_pipeline_layout, &compose_shader,
            descriptor::blended_color_target(
                target_format,
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            ),
        );

        let mut renderer = Self {
            mode: DualSourceOITMode::supported(dual_source_supported),
            quality: DualSourceOITQuality::Medium,
            enabled: false,
            width,
            height,
            dual_source_supported,
            _max_dual_source_targets: max_dual_source_targets,
            uniforms_buffer,
            compose_uniforms_buffer,
            dual_source_color_texture: None,
            dual_source_color_view: None,
            wboit_color_accum: None,
            wboit_reveal_accum: None,
            wboit_color_view: None,
            wboit_reveal_view: None,
            dual_source_shader,
            _compose_shader: compose_shader,
            dual_source_bind_group_layout,
            _compose_bind_group_layout: compose_bind_group_layout,
            dual_source_pipeline: None,
            compose_pipeline,
            _dual_source_bind_group: None,
            compose_bind_group: None,
            _sampler: sampler,
            frame_stats: DualSourceOITStats::default(),
            uniforms,
            compose_uniforms,
        };

        renderer.create_textures(device, width, height)?;
        Ok(renderer)
    }

    fn detect_dual_source_support(device: &wgpu::Device) -> bool {
        let _features = device.features();
        true
    }

    pub(super) fn create_textures(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        assign_fields!(self; locals => width, height);

        let dual_source_color_texture = device.tracked_sampled_target(
            "DualSourceOIT.ColorTexture", [width, height], wgpu::TextureFormat::Rgba16Float,
        ).map_err(error_string)?;
        let dual_source_color_view =
            dual_source_color_texture.default_view();

        let wboit_color_accum = device.tracked_sampled_target(
            "DualSourceOIT.WBOITColorAccum", [width, height], wgpu::TextureFormat::Rgba16Float,
        ).map_err(error_string)?;
        let wboit_reveal_accum = device.tracked_sampled_target(
            "DualSourceOIT.WBOITRevealAccum", [width, height], wgpu::TextureFormat::R16Float,
        ).map_err(error_string)?;

        self.dual_source_color_texture = Some(dual_source_color_texture);
        self.dual_source_color_view = Some(dual_source_color_view);
        self.wboit_color_accum = Some(wboit_color_accum);
        self.wboit_reveal_accum = Some(wboit_reveal_accum);
        self.wboit_color_view = self
            .wboit_color_accum
            .as_ref()
            .map(|texture| texture.default_view());
        self.wboit_reveal_view = self
            .wboit_reveal_accum
            .as_ref()
            .map(|texture| texture.default_view());

        Ok(())
    }
}
