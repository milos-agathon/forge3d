use crate::core::{error::OrError as _, gpu_types::{DeviceSetup as _, layout as gpu_layout}};
use super::*;
use anyhow::Context;
use crate::core::resource_tracker::{tracked_create_unmapped_buffer, tracked_texture_2d};

impl ViewerTerrainScene {
    pub fn init_pbr_pipeline(&mut self, target_format: wgpu::TextureFormat) -> Result<()> {
        use crate::core::gpu_types::layout;
        if self.pbr_pipeline.is_some() {
            return Ok(()); // Already initialized
        }

        // P6.2: Initialize shadows
        self.init_shadows()?;

        let pbr_bind_group_layout = self.device.bind_group_layout(
            "terrain_viewer_pbr.bind_group_layout",
            &[
                gpu_layout::buffer_with_options(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                    false,
                    wgpu::BufferSize::new(std::mem::size_of::<
                        crate::viewer::terrain::render::TerrainPbrUniforms,
                    >() as u64),
                ),
                layout::unfilterable_texture_2d(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                layout::nonfiltering_sampler(2, wgpu::ShaderStages::VERTEX),
                // Height AO texture (R32Float, non-filterable)
                layout::unfilterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
                // Sun visibility texture (R32Float, non-filterable)
                layout::unfilterable_texture_2d(4, wgpu::ShaderStages::FRAGMENT),
                // Overlay texture (RGBA8, filterable)
                layout::filterable_texture_2d(5, wgpu::ShaderStages::FRAGMENT),
                // Overlay sampler (filterable)
                layout::filtering_sampler(6, wgpu::ShaderStages::FRAGMENT),
                // P6.2: Shadow Map Array (Depth)
                layout::depth_texture_array(7, wgpu::ShaderStages::FRAGMENT),
                // P6.2: Shadow Sampler (Comparison)
                layout::comparison_sampler(8, wgpu::ShaderStages::FRAGMENT),
                // P6.2: Moment Map Array (Float, for VSM/EVSM/MSM)
                layout::filterable_array(9, wgpu::ShaderStages::FRAGMENT),
                // P6.2: Moment Sampler (Filtering)
                layout::filtering_sampler(10, wgpu::ShaderStages::FRAGMENT),
                // P6.2: CSM Uniforms (Storage Buffer)
                layout::read_only_storage(11, wgpu::ShaderStages::FRAGMENT),
                // Terrain HDRI specular cube map
                layout::filterable_cubemap(12, wgpu::ShaderStages::FRAGMENT),
                // Terrain HDRI irradiance cube map
                layout::filterable_cubemap(13, wgpu::ShaderStages::FRAGMENT),
                // Terrain HDRI sampler
                layout::filtering_sampler(14, wgpu::ShaderStages::FRAGMENT),
                // Terrain HDRI BRDF LUT
                layout::filterable_texture_2d(15, wgpu::ShaderStages::FRAGMENT),
                // Canonical RGB surface-to-sun transmittance. The
                // non-media path binds a one-texel unity 3D texture.
                layout::sampled_texture(
                    16,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureViewDimension::D3,
                    layout::UNFILTERABLE_FLOAT,
                ),
                layout::unfilterable_texture_2d(17, wgpu::ShaderStages::FRAGMENT),
                layout::uint_texture_2d(18, wgpu::ShaderStages::FRAGMENT),
                layout::unfilterable_texture_2d(19, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        let pbr_pipeline = self.create_pbr_pipeline(&pbr_bind_group_layout, target_format, false);
        self.pbr_pipeline = Some(pbr_pipeline);
        self.pbr_bind_group_layout = Some(pbr_bind_group_layout);
        println!("[terrain] PBR pipeline initialized");
        Ok(())
    }

    pub(in crate::viewer::terrain) fn prepare_class_id_pipeline(
        &mut self,
        target_format: wgpu::TextureFormat,
    ) -> Result<()> {
        let layout = self.pbr_bind_group_layout.as_ref().context("categorical export requires the terrain PBR layout")?;
        if self.class_id_pipeline.as_ref().is_none_or(|(format, _)| *format != target_format) {
            let pipeline = self.create_pbr_pipeline(layout, target_format, true);
            self.class_id_pipeline = Some((target_format, pipeline));
        }
        Ok(())
    }

    fn create_pbr_pipeline(
        &self,
        pbr_bind_group_layout: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        class_output: bool,
    ) -> wgpu::RenderPipeline {
        use crate::core::gpu_types::descriptor;
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            &self.device,
            "terrain_viewer_pbr.shader",
            &crate::viewer::terrain::shader_pbr::terrain_pbr_shader_source(),
        );

        let pipeline_layout =
            self.device.layout_for("terrain_viewer_pbr.pipeline_layout", pbr_bind_group_layout);

        let color_target = |format| Some(wgpu::ColorTargetState::from(format));
        let targets = [color_target(target_format), color_target(wgpu::TextureFormat::R32Uint)];
        let (entry_point, targets) = select_value!(class_output =>
            ("fs_with_class_id", targets.as_slice()); otherwise ("fs_main", &targets[..1]));
        crate::core::shader_registry::create_render_pipeline_scoped(
            &self.device,
            &descriptor::mesh_color_pipeline(
                "terrain_viewer_pbr.pipeline",
                &pipeline_layout,
                descriptor::vertex_stage(&shader, "vs_main", &[TERRAIN_VERTEX_LAYOUT]),
                descriptor::fragment_stage(&shader, entry_point, targets),
                true,
                wgpu::CompareFunction::Less,
            ),
        )
    }

    /// Initialize compute pipelines for heightfield AO and sun visibility
    pub fn init_heightfield_compute_pipelines(&mut self) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        use crate::terrain::pipeline::heightfield;
        let terrain = self.terrain.as_ref().or_failure("No terrain loaded")?;
        let (width, height) = terrain.dimensions;

        // Create non-filtering sampler for R32Float textures (R32Float doesn't support filtering on Metal)
        if self.sampler_nearest.is_none() {
            self.sampler_nearest = Some(self.device.create_sampler(&descriptor::labeled_sampler("terrain_viewer.sampler_nearest")));
        }

        macro_rules! finish_heightfield_pipeline {
            ($pipeline:ident, $bindings:ident;
             $texture:ident, $view:ident, $uniforms:ident;
             $label:literal, $source:expr; $title:literal, $width:ident, $height:ident) => {{
                // Keep the texture and view published before allocating the uniforms.
                let texture = tracked_texture_2d(
                    &self.device,
                    concat!($label, "_texture"),
                    $width,
                    $height,
                    wgpu::TextureFormat::R32Float,
                    wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                )?;
                self.$view = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
                self.$texture = Some(texture);
                self.$uniforms = Some(tracked_create_unmapped_buffer(
                    &self.device,
                    concat!($label, "_uniforms"),
                    64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                )?);

                let bindings = heightfield::bind_group_layout(
                    &self.device,
                    concat!($label, "_bind_group_layout"),
                );
                let shader = crate::core::shader_registry::create_labeled_shader_module(
                    &self.device,
                    concat!($label, "_shader"),
                    $source,
                );
                self.$pipeline = Some(heightfield::pipeline(
                    &self.device,
                    &bindings,
                    &shader,
                    concat!($label, "_pipeline_layout"),
                    concat!($label, "_pipeline"),
                ));
                self.$bindings = Some(bindings);
                println!(
                    concat!("[terrain] ", $title, " compute pipeline initialized ({}x{})"),
                    $width, $height
                );
            }};
        }

        // Initialize height AO compute pipeline if enabled and not already initialized
        if self.pbr_config.height_ao.enabled && self.height_ao_pipeline.is_none() {
            let ao_width = (width as f32 * self.pbr_config.height_ao.resolution_scale) as u32;
            let ao_height = (height as f32 * self.pbr_config.height_ao.resolution_scale) as u32;

            finish_heightfield_pipeline! {
                height_ao_pipeline, height_ao_bind_group_layout;
                height_ao_texture, height_ao_view, height_ao_uniform_buffer;
                "terrain_viewer.height_ao", include_str!("../../../shaders/heightfield_ao.wgsl");
                "Height AO", ao_width, ao_height
            }
        }

        // Initialize sun visibility compute pipeline if enabled and not already initialized
        if self.pbr_config.sun_visibility.enabled && self.sun_vis_pipeline.is_none() {
            let sv_width = (width as f32 * self.pbr_config.sun_visibility.resolution_scale) as u32;
            let sv_height =
                (height as f32 * self.pbr_config.sun_visibility.resolution_scale) as u32;

            finish_heightfield_pipeline! {
                sun_vis_pipeline, sun_vis_bind_group_layout;
                sun_vis_texture, sun_vis_view, sun_vis_uniform_buffer;
                "terrain_viewer.sun_vis", include_str!("../../../shaders/heightfield_sun_vis.wgsl");
                "Sun visibility", sv_width, sv_height
            }
        }

        Ok(())
    }
}
