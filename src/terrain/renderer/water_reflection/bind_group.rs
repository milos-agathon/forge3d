use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _, RenderPassExt as _};
use super::uniforms::{compute_mirrored_view_matrix, mul_mat4, WaterReflectionUniforms};
use super::*;
use crate::terrain::renderer::bind_groups::TerrainPassBindGroups;
use crate::terrain::renderer::draw::{PreparedMaterials, RenderTargets, UploadedHeightInputs};
use crate::core::resource_tracker::tracked_uniform_buffer;

impl TerrainScene {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain::renderer) fn prepare_water_reflection_bind_group(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &render_params::TerrainRenderParams,
        decoded: &render_params::DecodedTerrainSettings,
        render_targets: &RenderTargets,
        eye: glam::Vec3,
        view_matrix: glam::Mat4,
        proj_matrix: glam::Mat4,
        height_inputs: &UploadedHeightInputs,
        materials: &PreparedMaterials,
        height_curve_view: &wgpu::TextureView,
        height_ao_computed: bool,
        sun_vis_computed: bool,
        ibl_bind_group: &wgpu::BindGroup,
        shadow_bind_group: &wgpu::BindGroup,
        pass_bind_groups: &TerrainPassBindGroups,
    ) -> Result<wgpu::BindGroup> {
        use crate::core::gpu_types::{binding, color_attachment, depth_attachment};
        let colormap_view = materials.colormap_view();
        bind_fields!(render_targets; internal_width, internal_height);
        let categorical_view = materials.categorical_view();
        let reflection_settings = &decoded.reflection;
        self.ensure_reflection_texture_size(internal_width, internal_height)?;

        if reflection_settings.enabled {
            let mirrored_view = {
                let view_arr: [[f32; 4]; 4] = view_matrix.to_cols_array_2d();
                let mirrored_arr =
                    compute_mirrored_view_matrix(view_arr, reflection_settings.water_plane_height);
                glam::Mat4::from_cols_array_2d(&mirrored_arr)
            };

            let reflection_uniforms =
                Self::build_uniforms_with_matrices(params, decoded, mirrored_view, proj_matrix);
            let reflection_uniform_buffer = tracked_uniform_buffer(
                &self.device,
                "terrain.reflection.uniform_buffer",
                bytemuck::cast_slice(&reflection_uniforms),
            )?;

            let reflection_bind_group = self.create_terrain_main_bind_group(
                "terrain.reflection.bind_group",
                &reflection_uniform_buffer,
                height_inputs,
                &params.camera_mode,
                materials,
                colormap_view,
                categorical_view,
                height_curve_view,
                height_ao_computed,
                sun_vis_computed,
            )?;

            let reflection_pass_water_uniforms = WaterReflectionUniforms::for_reflection_pass(
                reflection_settings.water_plane_height,
            );
            let reflection_pass_water_uniform_buffer = self.device.tracked_uniform(
                "terrain.reflection_pass.water_uniform_buffer", &reflection_pass_water_uniforms,
            )?;

            let reflection_view_guard = lock_scene_resource!(self, water_reflection_view)?;
            let reflection_depth_guard = lock_scene_resource!(self, water_reflection_depth_view)?;
            let reflection_pass_water_bind_group =
                self.device.bind_group(
                    "terrain.reflection_pass.water_bind_group", &self.water_reflection_bind_group_layout,
                    &binding::buffer_texture_sampler(
                        &reflection_pass_water_uniform_buffer,
                        &self.water_reflection_fallback_view,
                        &self.water_reflection_sampler,
                    ),
                );

            let light_buffer_guard = self.lock_light_buffer()?;
            let light_bind_group = light_buffer_guard
                .bind_group()
                .expect("LightBuffer should always provide a bind group");

            let reflection_pipeline = self.water_reflection_pipeline.get_or_try_init(|| {
                Self::create_forward_pipeline(
                    &self.device,
                    self.terrain_layouts(light_buffer_guard.bind_group_layout()),
                    self.color_format,
                    1,
                    super::super::pipeline_cache::ForwardGeometry::Grid(
                        super::super::pipeline_cache::ForwardShader::General,
                    ),
                )
            })?;
            let mut bindings = pass_bind_groups.draw_bindings(
                ibl_bind_group,
                shadow_bind_group,
                &reflection_pass_water_bind_group,
            );
            bindings.main = &reflection_bind_group;
            {
                let mut pass = encoder.render_pass(
                    "terrain.reflection_pass",
                    &[Some(color_attachment(
                        &reflection_view_guard,
                        wgpu::LoadOp::Clear(RenderTargets::BACKGROUND_COLOR),
                    ))],
                    Some(depth_attachment(
                        &reflection_depth_guard,
                        wgpu::LoadOp::Clear(1.0),
                    )),
                );

                crate::core::shader_registry::record_shader_use("terrain_pbr_pom.shader");
                pass.set_pipeline(reflection_pipeline);
                bindings.bind(&mut pass, light_bind_group);
                let vertex_count =
                    self.terrain_vertex_count(params, (height_inputs.width, height_inputs.height))?;
                pass.draw(0..vertex_count, 0..1);
            }

            drop(light_buffer_guard);
            drop(reflection_depth_guard);
            drop(reflection_view_guard);

            log::info!(
                target: "terrain.water_reflection",
                "P4: Rendered reflection pass at {}x{} (plane_height={:.2})",
                internal_width / 2,
                internal_height / 2,
                reflection_settings.water_plane_height
            );
        }

        let mut water_reflection_uniforms = if reflection_settings.enabled {
            let view_arr: [[f32; 4]; 4] = view_matrix.to_cols_array_2d();
            let mirrored_view =
                compute_mirrored_view_matrix(view_arr, reflection_settings.water_plane_height);
            let proj_arr: [[f32; 4]; 4] = proj_matrix.to_cols_array_2d();
            let reflection_view_proj = mul_mat4(proj_arr, mirrored_view);
            WaterReflectionUniforms::enabled_main_pass(
                reflection_view_proj,
                reflection_settings.water_plane_height,
                eye.to_array(),
                reflection_settings.intensity,
                reflection_settings.fresnel_power,
                reflection_settings.wave_strength,
                reflection_settings.shore_atten_width,
                0.5,
            )
        } else {
            WaterReflectionUniforms::disabled()
        };
        water_reflection_uniforms = water_reflection_uniforms.with_optics(&params.water_optics);
        self.queue.write_value(&self.water_reflection_uniform_buffer, &water_reflection_uniforms);

        let reflection_view_guard = lock_scene_resource!(self, water_reflection_view)?;
        let bind_group = self.device.bind_buffer_texture(
            "terrain.water_reflection.bind_group", &self.water_reflection_bind_group_layout,
            &self.water_reflection_uniform_buffer,
            &reflection_view_guard,
            &self.water_reflection_sampler,
        );
        drop(reflection_view_guard);

        Ok(bind_group)
    }
}
