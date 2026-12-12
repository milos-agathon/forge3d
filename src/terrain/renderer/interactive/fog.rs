use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _, texture_usage};
use super::*;
use crate::core::resource_tracker::tracked_updatable_uniform_buffer;

pub(super) struct FroxelState {
    resources: crate::viewer::init::FogResources,
    // Separate storage/sample bindings avoid simultaneous read/write use of
    // the real froxel volume, even with an explicit shared pipeline layout.
    dummy: TrackedTexture,
    csm: TrackedBuffer,
}

impl FroxelState {
    pub(super) fn new(
        scene: &TerrainScene,
        params: &crate::terrain::render_params::TerrainRenderParams,
        frame_layout: &wgpu::BindGroupLayout,
    ) -> Result<Self> {
        use crate::core::gpu_types::extent_2d;
        let source = super::shaders::froxel_source()?;
        let resources = crate::viewer::init::create_shared_fog_resources(
            &scene.device,
            params.size_px.0,
            params.size_px.1,
            &source,
            frame_layout,
        )?;
        let dummy = crate::core::resource_tracker::tracked_single_level_texture(
            &scene.device, "concordia.froxel.unused", extent_2d(1, 1), wgpu::TextureDimension::D3,
            wgpu::TextureFormat::Rgba16Float, texture_usage::SAMPLED_STORAGE,
        )?;
        // FogCsmUniforms: header(20 floats), four 20-float cascades, tail(8).
        let csm = tracked_updatable_uniform_buffer(
            &scene.device,
            "concordia.froxel.csm",
            bytemuck::cast_slice(&[0.0f32; 108]),
        )?;
        Ok(Self {
            resources,
            dummy,
            csm,
        })
    }

    pub(super) fn encode(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        depth: &wgpu::TextureView,
        frame_group: &wgpu::BindGroup,
        frame_index: u32,
        camera_matrices: (glam::Vec3, glam::Mat4, glam::Mat4),
    ) -> Result<()> {
        use crate::core::gpu_types::{descriptor, binding};
        let fog = &self.resources;
        let decoded = params.decoded();
        let vol = &decoded.volumetrics;
        let (eye, view, proj) = camera_matrices;
        let inv_proj = proj.inverse();
        let near_h = inv_proj * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
        let far_h = inv_proj * glam::Vec4::new(0.0, 0.0, 1.0, 1.0);
        let near = (-near_h.z / near_h.w).max(f32::MIN_POSITIVE);
        let far = (-far_h.z / far_h.w).max(near);
        let camera = crate::viewer::viewer_types::FogCameraUniforms {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            view_proj: (proj * view).to_cols_array_2d(),
            eye_position: eye.to_array(),
            near,
            far,
            ..Zeroable::zeroed()
        };
        let uniforms = crate::viewer::viewer_types::VolumetricUniformsStd140 {
            density: vol.density,
            height_falloff: if vol.mode
                == crate::terrain::render_params::VolumetricsModeNative::Uniform
            {
                0.0
            } else {
                vol.height_falloff
            },
            phase_g: vol.phase_g,
            max_steps: vol.shaft_samples,
            start_distance: near,
            max_distance: far,
            scattering_color: decoded.light.color.map(|value| value * vol.scattering),
            absorption: vol.absorption,
            sun_direction: decoded.light.direction,
            sun_intensity: decoded.light.intensity
                * select_value!(vol.light_shafts => vol.shaft_intensity; otherwise 1.0),
            ambient_color: decoded.fog.inscatter.map(|value| value * vol.scattering),
            temporal_alpha: 0.0,
            use_shadows: u32::from(vol.use_shadows && decoded.shadow.enabled),
            frame_index,
            _pad0: vol.base_height.to_bits(),
            ..Zeroable::zeroed()
        };
        scene.queue.write_value(&fog.fog_camera, &camera);
        scene.queue.write_value(&fog.fog_params, &uniforms);
        let source_csm = &scene.csm_renderer.uniforms;
        let mut csm = Vec::with_capacity(108);
        csm.extend(source_csm.light_direction);
        csm.extend(source_csm.light_view);
        for cascade in &source_csm.cascades {
            csm.extend(cascade.light_view_proj.iter().flatten().copied());
            csm.extend(field_values!(cascade; far_distance, near_distance, texel_size; 0.0));
        }
        csm.extend([
            f32::from_bits(source_csm.cascade_count),
            f32::from_bits(source_csm.pcf_kernel_size),
            source_csm.depth_bias,
            source_csm.slope_bias,
            source_csm.shadow_map_size,
            0.0,
            0.0,
            0.0,
        ]);
        scene.queue.write_slice(&self.csm, &csm);
        let bg0 = scene.device.bind_group("concordia.froxel.inputs", &fog.fog_bgl0, &[
            binding::resource(0, fog.fog_params.as_entire_binding()),
            binding::resource(1, fog.fog_camera.as_entire_binding()),
            binding::texture(2, depth),
            binding::sampler(3, &fog.fog_depth_sampler),
        ]);
        let shadow = scene.csm_renderer.shadow_texture_view();
        let bg1 = scene.device.bind_group("concordia.froxel.shadows", &fog.fog_bgl1, &[
            binding::texture(0, &shadow),
            binding::sampler(1, &scene.csm_renderer.shadow_sampler),
            binding::resource(2, self.csm.as_entire_binding()),
        ]);
        let bg2 = scene.device.bind_group("concordia.froxel.output", &fog.fog_bgl2, &[
            binding::texture(0, &fog.fog_output.view),
            binding::texture(1, &fog.fog_history.view),
            binding::sampler(2, &fog.fog_history_sampler),
        ]);
        let dummy = self.dummy.create_view(&Default::default());
        let make_bg3 = |storage: &wgpu::TextureView, sampled: &wgpu::TextureView| {
            scene.device.bind_group("concordia.froxel.volume", &fog.fog_bgl3, &[
                binding::texture(0, storage),
                binding::texture(1, sampled),
                binding::sampler(2, &fog.froxel_sampler),
            ])
        };
        let build = make_bg3(&fog.froxel_view, &dummy);
        let apply = make_bg3(&dummy, &fog.froxel_view);
        for (pipeline, volume, groups) in [
            (
                &fog.froxel_build_pipeline,
                &build,
                (
                    fog._froxel_tex.width().div_ceil(4),
                    fog._froxel_tex.height().div_ceil(4),
                    fog._froxel_tex.depth_or_array_layers().div_ceil(4),
                ),
            ),
            (
                &fog.froxel_apply_pipeline,
                &apply,
                (
                    params.size_px.0.div_ceil(8),
                    params.size_px.1.div_ceil(8),
                    1,
                ),
            ),
        ] {
            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("concordia.froxel"));
            crate::core::shader_registry::record_shader_use("concordia.froxel.shader");
            pass.set_pipeline(pipeline);
            bind_groups!(pass; 0 => &bg0, 1 => &bg1, 2 => &bg2, 3 => volume, 4 => frame_group);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        Ok(())
    }

    pub(super) fn resource_sizes(&self) -> serde_json::Value {
        serde_json::json!({"volume":texture_extent(&self.resources._froxel_tex),
            "apply":texture_extent(&self.resources.fog_output.texture)})
    }

    pub(super) fn view(&self) -> &wgpu::TextureView {
        &self.resources.fog_output.view
    }
}
