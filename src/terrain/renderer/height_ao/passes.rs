use super::*;

impl TerrainScene {
    fn dispatch_heightfield(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        heightmap: &wgpu::TextureView,
        pass: HeightfieldPass,
        size: (u32, u32),
        uniforms: &impl bytemuck::NoUninit,
        ao_override: Option<&wgpu::ComputePipeline>,
    ) -> Result<bool> {
        use crate::core::gpu_types::QueueUpload as _;
        use crate::terrain::pipeline::heightfield;

        let resources = &self.heightfield_resources;
        let (output, layout, buffer, pipeline, shader) = match pass {
            HeightfieldPass::AmbientOcclusion => (
                &self.height_ao_output, &resources.height_ao_bind_group_layout,
                &resources.height_ao_uniform_buffer,
                ao_override.unwrap_or(&resources.height_ao_compute_pipeline),
                if ao_override.is_some() { "concordia.height_ao.shader" } else { "heightfield_ao.wgsl" },
            ),
            HeightfieldPass::SunVisibility => (
                &self.sun_vis_output, &resources.sun_vis_bind_group_layout,
                &resources.sun_vis_uniform_buffer, &resources.sun_vis_compute_pipeline,
                "heightfield_sun_vis.wgsl",
            ),
        };
        // Upload before taking the view lock and release it before encoding.
        self.queue.write_value(buffer, uniforms);
        let group = {
            let storage = lock_resource(
                &output.storage_view, pass_label!(pass, "", "_storage_view mutex poisoned"),
            )?;
            let view = storage.as_ref().ok_or_else(|| {
                anyhow::Error::msg(pass_label!(pass, "", "_storage_view not initialized"))
            })?;
            heightfield::bind_group(
                &self.device, pass_label!(pass, "", ".bind_group"), layout, buffer,
                heightmap, &resources.ao_debug_sampler, view,
            )
        };
        heightfield::dispatch(
            encoder, pass_label!(pass, "", ".compute_pass"), Some(shader), pipeline, &group, size,
        );
        Ok(true)
    }

    pub(in crate::terrain::renderer) fn encode_heightfield_lighting(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
        heights: &super::super::draw::UploadedHeightInputs,
        targets: &super::super::draw::RenderTargets,
        params: &render_params::TerrainRenderParams,
        decoded: &render_params::DecodedTerrainSettings,
    ) -> Result<(bool, bool)> {
        let ao_scope = ts_begin(timing, encoder, "terrain.height_ao");
        let height_ao = self.compute_height_ao_pass_with_pipeline(
            encoder, &heights.heightmap_view, targets.internal_width, targets.internal_height,
            heights.width, heights.height, params, decoded, None,
        )?;
        ts_end(timing, encoder, ao_scope, 0);
        let sun_scope = ts_begin(timing, encoder, "terrain.sun_visibility");
        let sun_visibility = self.compute_sun_visibility_pass(
            encoder, &heights.heightmap_view, targets.internal_width, targets.internal_height,
            heights.width, heights.height, params, decoded,
        )?;
        ts_end(timing, encoder, sun_scope, 0);
        Ok((height_ao, sun_visibility))
    }

    pub(in crate::terrain::renderer) fn compute_height_ao_pass_with_pipeline(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        heightmap_view: &wgpu::TextureView,
        internal_width: u32,
        internal_height: u32,
        width: u32,
        height: u32,
        params: &render_params::TerrainRenderParams,
        decoded: &render_params::DecodedTerrainSettings,
        pipeline: Option<&wgpu::ComputePipeline>,
    ) -> Result<bool> {
        return_if!(!decoded.height_ao.enabled => Ok(false));

        let ao_resolution_scale = decoded.height_ao.resolution_scale.clamp(0.1, 1.0);
        self.ensure_height_ao_texture_size(internal_width, internal_height, ao_resolution_scale)?;

        let (ao_width, ao_height) = self
            .height_ao_output
            .dimensions("height_ao_size mutex poisoned")?;

        let ao_uniforms = HeightAoUniforms {
            params0: [
                decoded.height_ao.directions as f32,
                decoded.height_ao.steps as f32,
                decoded.height_ao.max_distance,
                decoded.height_ao.strength,
            ],
            params1: [
                params.terrain_span / width as f32,
                params.terrain_span / height as f32,
                params.z_scale,
                decoded.clamp.height_range.0,
            ],
            params2: [
                ao_width as f32,
                ao_height as f32,
                width as f32,
                height as f32,
            ],
        };
        self.dispatch_heightfield(
            encoder, heightmap_view, HeightfieldPass::AmbientOcclusion,
            (ao_width, ao_height), &ao_uniforms, pipeline,
        )
    }

    pub(in crate::terrain::renderer) fn compute_sun_visibility_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        heightmap_view: &wgpu::TextureView,
        internal_width: u32,
        internal_height: u32,
        width: u32,
        height: u32,
        params: &render_params::TerrainRenderParams,
        decoded: &render_params::DecodedTerrainSettings,
    ) -> Result<bool> {
        return_if!(!decoded.sun_visibility.enabled => Ok(false));

        let sv_resolution_scale = decoded.sun_visibility.resolution_scale.clamp(0.1, 1.0);
        self.ensure_sun_vis_texture_size(internal_width, internal_height, sv_resolution_scale)?;

        let (sv_width, sv_height) = self
            .sun_vis_output
            .dimensions("sun_vis_size mutex poisoned")?;

        let sun_dir = glam::Vec3::new(
            -decoded.light.direction[0],
            -decoded.light.direction[1],
            -decoded.light.direction[2],
        )
        .normalize();
        let hard_mode = decoded.sun_visibility.mode.eq_ignore_ascii_case("hard");
        let effective_samples = if hard_mode {
            1.0
        } else {
            decoded.sun_visibility.samples as f32
        };
        let effective_softness = select_value!(hard_mode =>
            0.0; otherwise decoded.sun_visibility.softness);

        let sv_uniforms = SunVisUniforms {
            params0: [
                effective_samples,
                decoded.sun_visibility.steps as f32,
                decoded.sun_visibility.max_distance,
                effective_softness,
            ],
            params1: [
                params.terrain_span / width as f32,
                params.terrain_span / height as f32,
                params.z_scale,
                decoded.clamp.height_range.0,
            ],
            params2: [
                sv_width as f32,
                sv_height as f32,
                width as f32,
                height as f32,
            ],
            params3: [sun_dir.x, sun_dir.y, sun_dir.z, decoded.sun_visibility.bias],
        };
        self.dispatch_heightfield(
            encoder, heightmap_view, HeightfieldPass::SunVisibility,
            (sv_width, sv_height), &sv_uniforms, None,
        )
    }
}
