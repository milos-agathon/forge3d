use super::super::shadows::ShadowSetup;
use super::super::{
    atmosphere::RenderedSky,
    draw::{PreparedMaterials, UploadedHeightInputs},
};
use super::*;
use crate::core::atmosphere::AETHER_RADIOMETRIC_SCALE_MAX;
use crate::core::{
    error::OrError as _,
    gpu_types::{DeviceSetup as _, QueueUpload as _},
};

pub(in crate::terrain::renderer) struct TerrainPassBindGroups {
    pub(in crate::terrain::renderer) main: wgpu::BindGroup,
    pub(in crate::terrain::renderer) fog: wgpu::BindGroup,
    pub(in crate::terrain::renderer) material_layer: wgpu::BindGroup,
}

pub(in crate::terrain::renderer) struct TerrainDrawBindings<'a> {
    pub(in crate::terrain::renderer) main: &'a wgpu::BindGroup,
    ibl: &'a wgpu::BindGroup,
    shadows: &'a wgpu::BindGroup,
    fog: &'a wgpu::BindGroup,
    water_reflection: &'a wgpu::BindGroup,
    material_layer: &'a wgpu::BindGroup,
}

impl TerrainPassBindGroups {
    pub(in crate::terrain::renderer) fn draw_bindings<'a>(
        &'a self,
        ibl: &'a wgpu::BindGroup,
        shadows: &'a wgpu::BindGroup,
        water_reflection: &'a wgpu::BindGroup,
    ) -> TerrainDrawBindings<'a> {
        TerrainDrawBindings {
            main: &self.main,
            ibl,
            shadows,
            fog: &self.fog,
            water_reflection,
            material_layer: &self.material_layer,
        }
    }
}

impl TerrainDrawBindings<'_> {
    pub(in crate::terrain::renderer) fn bind<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
        light: &'pass wgpu::BindGroup,
    ) {
        let groups = [
            self.main,
            light,
            self.ibl,
            self.shadows,
            self.fog,
            self.water_reflection,
            self.material_layer,
        ];
        for (slot, group) in (0..).zip(groups) {
            pass.set_bind_group(slot, group, &[]);
        }
    }
}

impl TerrainScene {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain::renderer) fn create_terrain_main_bind_group(
        &self,
        label: &'static str,
        uniform_buffer: &wgpu::Buffer,
        height_inputs: &UploadedHeightInputs,
        camera_mode: &str,
        materials: &PreparedMaterials,
        colormap_view: &wgpu::TextureView,
        categorical_view: Option<&wgpu::TextureView>,
        height_curve_view: &wgpu::TextureView,
        height_ao_computed: bool,
        sun_vis_computed: bool,
    ) -> Result<wgpu::BindGroup> {
        use crate::core::gpu_types::binding;
        let uploaded_height_view = &height_inputs.heightmap_view;
        // The DEM grid's CPU draw count and shadow pass use the uploaded DEM.
        // Bind that same source even if an overview or streamed pages are resident.
        let (heightmap_view, height_page_table, height_atlas, height_coverage) =
            if is_dem_mesh_camera_mode(camera_mode) {
                (
                    uploaded_height_view,
                    self.height_page_table_fallback_buffer.inner(),
                    uploaded_height_view,
                    uploaded_height_view,
                )
            } else {
                let heightmap_view = self.main_pass_height_view(uploaded_height_view);
                (
                    heightmap_view,
                    self.main_pass_height_page_table(),
                    self.main_pass_height_atlas_view(heightmap_view),
                    self.main_pass_height_coverage_view(heightmap_view),
                )
            };
        let height_ao_sample_guard = lock_resource(
            &self.height_ao_output.sample_view,
            "height_ao_sample_view mutex poisoned",
        )?;
        let sun_vis_sample_guard = lock_resource(
            &self.sun_vis_output.sample_view,
            "sun_vis_sample_view mutex poisoned",
        )?;

        let bind_group = self.device.bind_group(
            label,
            &self.bind_group_layout,
            &[
                binding::resource(0, uniform_buffer.as_entire_binding()),
                binding::texture(1, heightmap_view),
                binding::sampler(2, &self.heightfield_resources.ao_debug_sampler),
                binding::texture(3, materials.material_view()),
                binding::sampler(4, materials.material_sampler()),
                binding::resource(5, materials.shading_buffer.as_entire_binding()),
                binding::texture(6, colormap_view),
                binding::sampler(7, materials.colormap_sampler()),
                binding::resource(8, materials.overlay_buffer.as_entire_binding()),
                binding::texture(9, height_curve_view),
                binding::sampler(10, &self.height_curve_lut_sampler),
                binding::texture(
                    11,
                    height_inputs
                        .water_mask_view_uploaded
                        .as_ref()
                        .unwrap_or(&self.water_mask_fallback_view),
                ),
                binding::texture(
                    12,
                    self.ao_debug_view
                        .as_ref()
                        .or(self.coarse_ao_view())
                        .unwrap_or(&self.heightfield_resources.ao_debug_fallback_view),
                ),
                binding::sampler(13, &self.heightfield_resources.ao_debug_sampler),
                binding::texture(
                    14,
                    materials
                        .detail_normal_view
                        .as_ref()
                        .unwrap_or(&self.detail_normal_fallback_view),
                ),
                binding::sampler(15, &self.detail_normal_sampler),
                binding::texture(
                    16,
                    if height_ao_computed {
                        height_ao_sample_guard
                            .as_ref()
                            .unwrap_or(&self.heightfield_resources.height_ao_fallback_view)
                    } else {
                        &self.heightfield_resources.height_ao_fallback_view
                    },
                ),
                binding::sampler(17, &self.heightfield_resources.height_ao_sampler),
                binding::texture(
                    18,
                    if sun_vis_computed {
                        sun_vis_sample_guard
                            .as_ref()
                            .unwrap_or(&self.heightfield_resources.sun_vis_fallback_view)
                    } else {
                        &self.heightfield_resources.sun_vis_fallback_view
                    },
                ),
                binding::sampler(19, &self.heightfield_resources.sun_vis_sampler),
                binding::resource(20, height_page_table.as_entire_binding()),
                binding::texture(21, height_atlas),
                binding::texture(22, height_coverage),
                binding::texture(
                    23,
                    categorical_view.unwrap_or(&self.categorical_fallback_view),
                ),
            ],
        );
        drop(sun_vis_sample_guard);
        drop(height_ao_sample_guard);

        Ok(bind_group)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain::renderer) fn create_terrain_pass_bind_groups(
        &self,
        uniform_buffer: &wgpu::Buffer,
        height_inputs: &UploadedHeightInputs,
        camera_mode: &str,
        prepared_materials: &PreparedMaterials,
        height_curve_view: &wgpu::TextureView,
        sky: Option<&RenderedSky>,
        height_ao_computed: bool,
        sun_vis_computed: bool,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        shadow: &ShadowSetup,
        eye_y: f32,
        material_vt_ready: bool,
    ) -> Result<TerrainPassBindGroups> {
        use crate::core::gpu_types::binding;
        let colormap_view = prepared_materials.colormap_view();
        let sky_view = sky.map_or(&self.sky_fallback_view, |sky| &sky.view);
        let atmosphere_scattering_view = sky
            .and_then(|sky| sky.scattering_view.as_ref())
            .unwrap_or(&self.atmosphere_scattering_fallback_view);
        let categorical_view = prepared_materials.categorical_view();
        let vt_for_main = material_vt_ready
            .then(|| self.lock_material_vt())
            .transpose()?;
        let categorical_atlas = vt_for_main
            .as_ref()
            .and_then(|vt| vt.categorical_atlas_view());
        let main = self.create_terrain_main_bind_group(
            "terrain_pbr_pom.bind_group",
            uniform_buffer,
            height_inputs,
            camera_mode,
            prepared_materials,
            colormap_view,
            categorical_atlas.or(categorical_view),
            height_curve_view,
            height_ao_computed,
            sun_vis_computed,
        )?;
        drop(vt_for_main);

        let fog_base_height = select_value!(decoded.fog.base_height <= 0.0 =>
            shadow.height_min * shadow.height_exag; otherwise decoded.fog.base_height);
        let sky_enabled = decoded.sky.enabled;
        let sky_aerial_enabled = sky_enabled && decoded.sky.aerial_perspective;
        let aether_planet_lut = decoded
            .sky
            .lut_handle
            .as_ref()
            .map(|handle| {
                let config = handle.config();
                let dimensions = handle.luts().metadata.dimensions;
                [
                    config.bottom_radius_m,
                    config.top_radius_m,
                    dimensions.scattering_height as f32,
                    dimensions.scattering_nu as f32,
                ]
            })
            .unwrap_or([6_360_000.0, 6_460_000.0, 2.0, 2.0]);
        let media_resources = self
            .media_resources
            .lock()
            .or_failure("media_resources mutex poisoned")?;
        let media_light_transmittance_view = media_resources
            .as_ref()
            .map(|r| r.light_transmittance.default_view());
        let media_cloudlight_view = media_resources.as_ref().map(|r| {
            r.surface_cloudlight
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let media_grid =
            media_resources
                .as_ref()
                .map(|r| r.grid)
                .unwrap_or(super::super::media::FroxelGrid {
                    width: 3,
                    height: 3,
                    depth: 1,
                });
        let media_depth = media_resources
            .as_ref()
            .map(|r| r.depth_transform)
            .map(Ok)
            .unwrap_or_else(|| super::super::media::FroxelDepthTransform::new(0.1, 1.0))
            .map_err(|error| anyhow!(error))?;
        let fog_uniforms = FogUniforms {
            params0: [
                decoded.fog.density,
                decoded.fog.height_falloff,
                fog_base_height,
                eye_y,
            ],
            fog_inscatter: crate::util::with_w(
                decoded.fog.inscatter,
                if decoded.sky.model == 3 { 1.0 } else { 0.0 },
            ),
            sky_params0: [
                if sky_enabled { 1.0 } else { 0.0 },
                select_value!(sky_aerial_enabled =>
                    decoded.sky.aerial_density.max(0.0); otherwise 0.0),
                if sky_aerial_enabled { 1.0 } else { 0.0 },
                decoded
                    .sky
                    .sun_intensity
                    .clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX),
            ],
            sky_params1: if decoded.sky.model == 3 {
                [
                    decoded.sky.ozone_du,
                    decoded.sky.mie_g,
                    decoded.sky.turbidity,
                    decoded
                        .sky
                        .sky_exposure
                        .clamp(0.0, AETHER_RADIOMETRIC_SCALE_MAX),
                ]
            } else {
                [
                    decoded.sky.sun_size.max(0.0),
                    decoded.light.direction[2].max(0.0),
                    decoded.sky.turbidity.clamp(1.0, 10.0),
                    decoded.sky.sky_exposure.max(0.0),
                ]
            },
            aether_sun_direction: crate::util::with_w(decoded.light.direction, 0.0),
            aether_planet_lut,
            media_params: [
                if media_resources.is_some() { 1.0 } else { 0.0 },
                media_grid.visible_width() as f32,
                media_grid.visible_height() as f32,
                media_grid.depth as f32,
            ],
            media_depth: {
                let mut values = media_depth.wgsl_params();
                values[3] = super::super::media::FROXEL_OFF_AXIS_BORDER as f32;
                values
            },
        };
        self.queue
            .write_value(&self.fog_uniform_buffer, &fog_uniforms);
        let fog = self.device.bind_group(
            "terrain.atmosphere.bind_group",
            &self.fog_bind_group_layout,
            &[
                binding::resource(0, self.fog_uniform_buffer.as_entire_binding()),
                binding::texture(1, sky_view),
                binding::texture(2, atmosphere_scattering_view),
                binding::texture(
                    3,
                    media_light_transmittance_view
                        .as_ref()
                        .unwrap_or(&self.media_light_transmittance_fallback_view),
                ),
                binding::texture(4, media_cloudlight_view.as_ref().unwrap_or(sky_view)),
            ],
        );
        drop(media_resources);

        let materials = &decoded.materials;
        let variation = &materials.variation;
        let variation_enabled = variation.snow_macro_amplitude > 0.0
            || variation.snow_detail_amplitude > 0.0
            || variation.rock_macro_amplitude > 0.0
            || variation.rock_detail_amplitude > 0.0
            || variation.wetness_macro_amplitude > 0.0
            || variation.wetness_detail_amplitude > 0.0;
        let deg_to_rad = std::f32::consts::PI / 180.0;
        let material_layer_uniforms = MaterialLayerUniforms {
            snow_params0: [
                materials.snow_altitude_min,
                materials.snow_altitude_blend,
                materials.snow_slope_max * deg_to_rad,
                materials.snow_slope_blend * deg_to_rad,
            ],
            snow_params1: [
                materials.snow_aspect_influence,
                materials.snow_roughness,
                if materials.snow_enabled { 1.0 } else { 0.0 },
                materials.snow_subsurface_strength,
            ],
            snow_color: crate::util::with_w(materials.snow_color, 0.0),
            snow_sss_tint: crate::util::with_w(materials.snow_subsurface_tint, 0.0),
            rock_params: [
                materials.rock_slope_min * deg_to_rad,
                materials.rock_slope_blend * deg_to_rad,
                materials.rock_roughness,
                if materials.rock_enabled { 1.0 } else { 0.0 },
            ],
            rock_color: crate::util::with_w(
                materials.rock_color,
                materials.rock_subsurface_strength,
            ),
            rock_sss_tint: crate::util::with_w(materials.rock_subsurface_tint, 0.0),
            wetness_params: [
                materials.wetness_strength,
                materials.wetness_slope_influence,
                if materials.wetness_enabled { 1.0 } else { 0.0 },
                materials.wetness_subsurface_strength,
            ],
            wetness_sss_tint: [
                materials.wetness_subsurface_tint[0],
                materials.wetness_subsurface_tint[1],
                materials.wetness_subsurface_tint[2],
                0.0,
            ],
            variation_params0: [
                variation.macro_scale,
                variation.detail_scale,
                variation.octaves.clamp(1, 8) as f32,
                if variation_enabled { 1.0 } else { 0.0 },
            ],
            snow_variation: [
                variation.snow_macro_amplitude,
                variation.snow_detail_amplitude,
                0.0,
                if materials.physical_normals { 1.0 } else { 0.0 },
            ],
            rock_variation: field_values!(variation; rock_macro_amplitude, rock_detail_amplitude; 0.0, 0.0),
            wetness_variation: field_values!(variation; wetness_macro_amplitude, wetness_detail_amplitude; 0.0, 0.0),
            map_flags: [
                flag_value!(float materials.normal_path.is_some()),
                flag_value!(float materials.roughness_path.is_some()),
                flag_value!(float materials.mask_path.is_some()),
                match (
                    materials.albedo_path.is_some(),
                    materials.albedo_linear_light,
                ) {
                    (true, true) => 2.0,  // Linear premultiplied drape
                    (true, false) => 1.0, // Legacy straight drape
                    (false, _) => 0.0,
                },
            ],
        };
        self.queue.write_value(
            &self.material_layer_uniform_buffer,
            &material_layer_uniforms,
        );
        let build_material_layer_bind_group =
            |atlas_views: &[wgpu::TextureView],
             page_table_view: &wgpu::TextureView,
             feedback_buffer: &wgpu::Buffer| {
                let atlas_view_refs = atlas_views.iter().collect::<Vec<_>>();
                let atlas_resource =
                    if super::super::virtual_texture::bindless_bc_supported(self.device.as_ref()) {
                        wgpu::BindingResource::TextureViewArray(&atlas_view_refs)
                    } else {
                        wgpu::BindingResource::TextureView(
                            atlas_views
                                .first()
                                .expect("VT fallback always has an atlas view"),
                        )
                    };
                self.device.bind_group(
                    "terrain.material_layer.bind_group", &self.material_layer_bind_group_layout,
                    &repeat_calls! { array using [function binding::resource];
                        (0, self.material_layer_uniform_buffer.as_entire_binding()),
                        (1, self.probe_grid_uniform_buffer.as_entire_binding()),
                        (2, self.probe_ssbo.as_entire_binding()),
                        (
                            3,
                            self.reflection_probe_grid_uniform_buffer
                            .as_entire_binding(),
                        ),
                        ; after [
                            binding::texture(4, &self.reflection_probe_view),
                            binding::sampler(5, &self.reflection_probe_sampler),
                            binding::resource(6, self.vt_uniform_buffer.as_entire_binding()),
                            binding::resource(7, self.vt_fallback_uniform_buffer.as_entire_binding()),
                            binding::resource(8, atlas_resource),
                            binding::sampler(9, &self.vt_atlas_sampler),
                            binding::texture(10, page_table_view),
                            binding::resource(11, feedback_buffer.as_entire_binding()),
                            binding::texture(12, prepared_materials.material_normal_view()),
                            binding::texture(13, prepared_materials.material_roughness_view()),
                            binding::texture(14, prepared_materials.material_mask_view()),
                            binding::sampler(15, prepared_materials.material_map_sampler()),
                            binding::texture(17, prepared_materials.material_albedo_view()),
                            binding::resource(16, self.vt_frame_counters_buffer.as_entire_binding())
                        ]
                    },
                )
            };

        let material_layer = if material_vt_ready {
            let material_vt = self.lock_material_vt()?;
            if let Some(bindings) = material_vt.binding_resources() {
                let atlas_views = select_value!(bindings.atlas_views.is_empty() =>
                    &self.vt_atlas_fallback_views; otherwise bindings.atlas_views);
                build_material_layer_bind_group(
                    atlas_views,
                    bindings.page_table_view,
                    bindings
                        .feedback_buffer
                        .unwrap_or(&self.vt_feedback_fallback_buffer),
                )
            } else {
                build_material_layer_bind_group(
                    &self.vt_atlas_fallback_views,
                    &self.vt_page_table_fallback_view,
                    &self.vt_feedback_fallback_buffer,
                )
            }
        } else {
            build_material_layer_bind_group(
                &self.vt_atlas_fallback_views,
                &self.vt_page_table_fallback_view,
                &self.vt_feedback_fallback_buffer,
            )
        };

        Ok(TerrainPassBindGroups {
            main,
            fog,
            material_layer,
        })
    }
}
