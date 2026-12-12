use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::resource_tracker::StorageBufferUsage;

impl TerrainScene {
    pub(super) fn create_shadow_bind_group(&self) -> Result<wgpu::BindGroup> {
        use crate::core::{gpu_types::binding, shadow_mapping::CsmUniforms};

        let csm = &self.csm_renderer.uniforms;
        let terrain_csm_uniforms = record_fields! { CsmUniforms;
            (from csm;
                light_direction, light_view, cascades, cascade_count, pcf_kernel_size, depth_bias,
                slope_bias, shadow_map_size, debug_mode,
            )
            (fields
                // Match MomentGenerationPass::execute's clamp for the Rgba16Float atlas.
                evsm_positive_exp: crate::shadows::clamp_evsm_exponent(csm.evsm_positive_exp),
                evsm_negative_exp: crate::shadows::clamp_evsm_exponent(csm.evsm_negative_exp),
            )
            (from csm; peter_panning_offset, enable_unclipped_depth, depth_clip_factor)
            (fields
                technique: self.shadow_technique,
                technique_flags: csm.technique_flags,
                _padding1: [0.0; 3],
            )
            (from csm; technique_params, technique_reserved, cascade_blend_range)
            (fields
                _padding2: [0.0; 27],
            )
        };

        let terrain_csm_buffer = StorageBufferUsage::NO_COPY.initialize(
            &self.device,
            "terrain.shadow.csm_uniforms",
            bytemuck::bytes_of(&terrain_csm_uniforms),
        )?;

        let shadow_texture_view = self.csm_renderer.shadow_texture_view();
        let moment_texture_view = self.csm_renderer.moment_texture_view();
        let moment_view_ref = moment_texture_view
            .as_ref()
            .unwrap_or(&self.noop_shadow.moment_maps_view);

        Ok(self.device.bind_group("terrain.shadow.main_bind_group", &self.shadow_bind_group_layout, &[
            binding::resource(0, terrain_csm_buffer.as_entire_binding()),
            binding::texture(1, &shadow_texture_view),
            binding::sampler(2, &self.csm_renderer.shadow_sampler),
            binding::texture(3, moment_view_ref),
            binding::sampler(4, &self.noop_shadow.moment_sampler),
        ]))
    }
}
