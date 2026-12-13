use super::*;
use crate::core::gpu_types::DeviceSetup as _;
use crate::core::resource_tracker::StorageBufferUsage;

impl TerrainScene {
    pub(super) fn create_shadow_bind_group(&self) -> Result<wgpu::BindGroup> {
        use crate::core::{gpu_types::binding, shadow_mapping::CsmUniforms};

        let renderer = self
            .csm_renderer
            .as_ref()
            .ok_or_else(|| anyhow!("terrain shadow binding requires an active atlas"))?;
        let csm = &renderer.uniforms;
        let terrain_csm_uniforms = CsmUniforms {
            light_direction: csm.light_direction,
            light_view: csm.light_view,
            cascades: csm.cascades,
            cascade_count: csm.cascade_count,
            pcf_kernel_size: csm.pcf_kernel_size,
            depth_bias: csm.depth_bias,
            slope_bias: csm.slope_bias,
            shadow_map_size: csm.shadow_map_size,
            debug_mode: csm.debug_mode,
            // Match MomentGenerationPass::execute's clamp for the Rgba16Float atlas.
            evsm_positive_exp: crate::shadows::clamp_evsm_exponent(csm.evsm_positive_exp),
            evsm_negative_exp: crate::shadows::clamp_evsm_exponent(csm.evsm_negative_exp),
            peter_panning_offset: csm.peter_panning_offset,
            enable_unclipped_depth: csm.enable_unclipped_depth,
            depth_clip_factor: csm.depth_clip_factor,
            technique: csm.technique,
            technique_flags: csm.technique_flags,
            _padding1: [0.0; 3],
            technique_params: csm.technique_params,
            technique_reserved: csm.technique_reserved,
            cascade_blend_range: csm.cascade_blend_range,
            // The fragment shader reads this copy, so the span the depth pass
            // recorded has to travel with it.
            terrain_span: csm.terrain_span,
            _padding2: [0.0; 26],
        };

        let terrain_csm_buffer = StorageBufferUsage::NO_COPY.initialize(
            &self.device,
            "terrain.shadow.csm_uniforms",
            bytemuck::bytes_of(&terrain_csm_uniforms),
        )?;

        let shadow_texture_view = renderer.shadow_texture_view();
        let moment_texture_view = renderer.moment_texture_view();
        let moment_view_ref = moment_texture_view
            .as_ref()
            .unwrap_or(&self.noop_shadow.moment_maps_view);

        Ok(self.device.bind_group(
            "terrain.shadow.main_bind_group",
            &self.shadow_bind_group_layout,
            &[
                binding::resource(0, terrain_csm_buffer.as_entire_binding()),
                binding::texture(1, &shadow_texture_view),
                binding::sampler(2, &renderer.shadow_sampler),
                binding::texture(3, moment_view_ref),
                binding::sampler(4, &self.noop_shadow.moment_sampler),
            ],
        ))
    }
}
