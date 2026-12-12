// src/viewer/terrain/volumetrics.rs
// P5: Volumetric fog pass for terrain viewer

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, draw_fullscreen};
use std::sync::Arc;
use wgpu;

use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer, TrackedTexture};
use crate::viewer::{event_loop::update_terrain_volumetrics_report, ipc::TerrainVolumetricsReport};
use crate::viewer::terrain::volume_density::{
    self, build_density_volume_atlas_data_checked, DensityVolumeAtlasGpu, TerrainVolumeContext,
};
use wgpu::{Device, TextureFormat};

const MAX_DENSITY_VOLUMES: usize = volume_density::MAX_DENSITY_VOLUMES;

/// Uniforms for volumetrics shader (must match viewer_volumetrics.wgsl)
/// Note: vec3 in WGSL has 16-byte alignment, so we use [f32; 4] for vec3 fields
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VolumetricsUniforms {
    pub inv_view_proj: [[f32; 4]; 4], // 64 bytes, offset 0
    pub camera_pos: [f32; 4],         // 16 bytes (vec3 + pad), offset 64
    pub near_far: [f32; 4],           // near, far, density, height_falloff; offset 80
    pub scatter_absorb: [f32; 4],     // scattering, absorption, pad, pad; offset 96
    pub sun_direction: [f32; 4],      // 16 bytes (vec3 + intensity), offset 112
    pub shaft_params: [f32; 4], // shaft_intensity, light_shafts_enabled, steps, mode; offset 128
    pub screen_dims: [f32; 4],  // width, height, pad, pad; offset 144
    pub terrain_params: [f32; 4], // reference span, min_h, h_scale, h_range; offset 160
    pub render_origin_span: [f32; 4], // anchored origin x/z and physical span x/z
    pub density_volume_count: [f32; 4],
    pub density_volume_min: [[f32; 4]; MAX_DENSITY_VOLUMES],
    pub density_volume_inv_size: [[f32; 4]; MAX_DENSITY_VOLUMES],
    pub density_volume_atlas_offset: [[f32; 4]; MAX_DENSITY_VOLUMES],
    pub density_volume_atlas_scale: [[f32; 4]; MAX_DENSITY_VOLUMES],
}

/// Volumetric fog pass manager
pub struct VolumetricsPass {
    device: Arc<wgpu::Device>,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: TrackedBuffer,
    color_sampler: wgpu::Sampler,
    depth_sampler: wgpu::Sampler,
    fallback_density_volume_texture: Option<TrackedTexture>,
    fallback_density_volume_view: Option<wgpu::TextureView>,
    density_volume_sampler: wgpu::Sampler,
    density_volume_atlas: Option<DensityVolumeAtlasGpu>,
    last_report: TerrainVolumetricsReport,
}

impl VolumetricsPass {
    pub fn new(device: Arc<Device>, target_format: TextureFormat) -> anyhow::Result<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        // Create shader module
        let shader_source = include_str!("../../shaders/viewer_volumetrics.wgsl");
        let shader = device.registered_shader("viewer_volumetrics.wgsl", shader_source);

        // Create bind group layout
        let bind_group_layout = device.bind_group_layout("volumetrics.bind_group_layout", &[
            // Uniforms
            layout::uniform(0, wgpu::ShaderStages::FRAGMENT),
            // Color texture
            layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
            // Color sampler
            layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
            // Depth texture (Depth32Float, non-filterable on some backends)
            layout::depth_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
            // Depth sampler (non-filtering for depth)
            layout::nonfiltering_sampler(4, wgpu::ShaderStages::FRAGMENT),
            // Heightmap texture (R32Float, non-filterable)
            layout::unfilterable_texture_2d(5, wgpu::ShaderStages::FRAGMENT),
            // Optional 3D density volume atlas
            layout::filterable_volume(6, wgpu::ShaderStages::FRAGMENT),
            layout::filtering_sampler(7, wgpu::ShaderStages::FRAGMENT),
        ]);

        // Create pipeline layout
        let pipeline_layout = device.layout_for("volumetrics.pipeline_layout", &bind_group_layout);

        // Create render pipeline
        let pipeline = descriptor::fullscreen_main(
            &device, "volumetrics.pipeline",
            &pipeline_layout, &shader,
            target_format,
        );

        // Create uniform buffer
        let uniform_buffer = tracked_empty_uniform_buffer::<VolumetricsUniforms>(
            &device,
            "volumetrics.uniforms",
        )?;

        // Create color sampler (filtering for color texture)
        let color_sampler =
            device.linear_sampler("volumetrics.color_sampler", wgpu::FilterMode::Nearest);

        // Create depth sampler (non-filtering for depth texture)
        let depth_sampler = device.create_sampler(&descriptor::labeled_sampler("volumetrics.depth_sampler"));

        let density_volume_sampler =
            device.linear_sampler("volumetrics.density_volume_sampler", wgpu::FilterMode::Nearest);

        Ok(Self {
            device,
            pipeline,
            bind_group_layout,
            uniform_buffer,
            color_sampler,
            depth_sampler,
            fallback_density_volume_texture: None,
            fallback_density_volume_view: None,
            density_volume_sampler,
            density_volume_atlas: None,
            last_report: TerrainVolumetricsReport {
                memory_budget_bytes: volume_density::DENSITY_VOLUME_MEMORY_BUDGET_BYTES,
                ..TerrainVolumetricsReport::default()
            },
        })
    }

    fn ensure_fallback_density_volume(&mut self) -> anyhow::Result<()> {
        use crate::core::gpu_types::extent_2d;
        return_if!(self.fallback_density_volume_view.is_some() => Ok(()));

        let texture = self.device.tracked_sampled_texture(
            "terrain_viewer.density_volume_fallback",
            (extent_2d(1, 1), wgpu::TextureDimension::D3), wgpu::TextureFormat::R16Float,
        )?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.fallback_density_volume_texture = Some(texture);
        self.fallback_density_volume_view = Some(view);
        Ok(())
    }

    fn default_report(
        &self,
        config: &super::pbr_renderer::VolumetricsConfig,
    ) -> TerrainVolumetricsReport {
        TerrainVolumetricsReport {
            memory_budget_bytes: volume_density::DENSITY_VOLUME_MEMORY_BUDGET_BYTES,
            raymarch_steps: config.steps,
            half_res: config.half_res,
            ..TerrainVolumetricsReport::default()
        }
    }

    fn ensure_density_volume_atlas(
        &mut self,
        queue: &wgpu::Queue,
        heightmap: &[f32],
        height_dims: (u32, u32),
        terrain_revision: u64,
        terrain_params: [f32; 4],
        render_origin_span: [f32; 4],
        config: &super::pbr_renderer::VolumetricsConfig,
    ) -> anyhow::Result<()> {
        if config.density_volumes.is_empty() {
            self.density_volume_atlas = None;
            self.last_report = self.default_report(config);
            return Ok(());
        }

        let context = TerrainVolumeContext {
            heightmap,
            height_dims,
            contract_extent: [height_dims.0.max(1) as f32, height_dims.1.max(1) as f32],
            render_origin_span,
            domain: (terrain_params[1], terrain_params[1] + terrain_params[3]),
            z_scale: terrain_params[2],
            terrain_revision,
        };

        let Some(data) = build_density_volume_atlas_data_checked(context, &config.density_volumes)
            .map_err(|error| anyhow::anyhow!("canonical density atlas rejected: {error}"))?
        else {
            self.density_volume_atlas = None;
            self.last_report = self.default_report(config);
            return Ok(());
        };

        let needs_upload = self
            .density_volume_atlas
            .as_ref()
            .map(|atlas| atlas.fingerprint != data.fingerprint)
            .unwrap_or(true);

        if needs_upload {
            self.density_volume_atlas = Some(DensityVolumeAtlasGpu::upload(
                &self.device,
                queue,
                data,
                config.steps,
                config.half_res,
            )?);
        } else if let Some(atlas) = self.density_volume_atlas.as_mut() {
            let atlas_allocation_id = atlas.report.atlas_allocation_id;
            atlas.metadata = data.metadata;
            atlas.report = data.report;
            atlas.report.atlas_allocation_id = atlas_allocation_id;
            atlas.report.raymarch_steps = config.steps;
            atlas.report.half_res = config.half_res;
        }

        self.last_report = self
            .density_volume_atlas
            .as_ref()
            .map(|atlas| atlas.report.clone())
            .unwrap_or_else(|| self.default_report(config));
        Ok(())
    }

    pub fn current_report(&self) -> TerrainVolumetricsReport {
        self.last_report.clone()
    }

    /// Apply volumetric fog to the scene
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        inv_view_proj: [[f32; 4]; 4],
        terrain: &super::scene::ViewerTerrainData,
        state: &super::render::TerrainRenderState,
        config: &super::pbr_renderer::VolumetricsConfig,
    ) -> anyhow::Result<()> {
        use crate::core::gpu_types::{color_attachment, binding};

        let (width, height) = state.viewport;
        let render_origin_span = state.render_origin_span;
        let [_, _, span_x, span_z] = render_origin_span;
        let terrain_params = [
            span_x.abs().max(span_z.abs()),
            terrain.domain.0,
            state.shader_z_scale,
            state.h_range,
        ];
        // Update uniforms with proper alignment
        let mode = match config.mode.as_str() {
            "uniform" => 0u32,
            "height" => 1u32,
            _ => 1u32,
        };

        self.ensure_fallback_density_volume()?;
        self.ensure_density_volume_atlas(
            queue,
            &terrain.heightmap,
            terrain.dimensions,
            terrain.revision,
            terrain_params,
            render_origin_span,
            config,
        )?;

        let mut density_volume_min = [[0.0; 4]; MAX_DENSITY_VOLUMES];
        let mut density_volume_inv_size = [[0.0; 4]; MAX_DENSITY_VOLUMES];
        let mut density_volume_atlas_offset = [[0.0; 4]; MAX_DENSITY_VOLUMES];
        let mut density_volume_atlas_scale = [[0.0; 4]; MAX_DENSITY_VOLUMES];

        if let Some(atlas) = self.density_volume_atlas.as_ref() {
            for (index, metadata) in atlas.metadata.iter().enumerate() {
                density_volume_min[index] = crate::util::with_w(metadata.min_corner, 0.0);
                density_volume_inv_size[index] = crate::util::with_w(metadata.inv_size, 0.0);
                density_volume_atlas_offset[index] = crate::util::with_w(metadata.atlas_offset, 0.0);
                density_volume_atlas_scale[index] = crate::util::with_w(metadata.atlas_scale, 0.0);
            }
        }

        let uniforms = VolumetricsUniforms {
            inv_view_proj,
            camera_pos: state.eye.extend(0.0).to_array(),
            near_far: [state.near, state.far, config.density, config.height_falloff],
            scatter_absorb: [config.scattering, config.absorption, 0.0, 0.0],
            sun_direction: state.sun_dir.extend(terrain.sun_intensity).to_array(),
            shaft_params: [
                config.shaft_intensity,
                if config.light_shafts { 1.0 } else { 0.0 },
                config.steps as f32,
                mode as f32,
            ],
            screen_dims: [width as f32, height as f32, 0.0, 0.0],
            terrain_params,
            render_origin_span,
            density_volume_count: [
                self.last_report.active_volume_count as f32,
                if self.last_report.active_volume_count > 0 {
                    1.0
                } else {
                    0.0
                },
                0.0,
                0.0,
            ],
            density_volume_min,
            density_volume_inv_size,
            density_volume_atlas_offset,
            density_volume_atlas_scale,
        };

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let density_volume_view = self
            .density_volume_atlas
            .as_ref()
            .map(|atlas| &atlas.view)
            .unwrap_or_else(|| self.fallback_density_volume_view.as_ref().unwrap());
        let density_volume_sampler = self
            .density_volume_atlas
            .as_ref()
            .map(|atlas| &atlas.sampler)
            .unwrap_or(&self.density_volume_sampler);

        // Create bind group
        let bind_group = self.device.bind_group("volumetrics.bind_group", &self.bind_group_layout, &[
            binding::resource(0, self.uniform_buffer.as_entire_binding()),
            binding::texture(1, color_view),
            binding::sampler(2, &self.color_sampler),
            binding::texture(3, depth_view),
            binding::sampler(4, &self.depth_sampler),
            binding::texture(5, &terrain.heightmap_view),
            binding::texture(6, density_volume_view),
            binding::sampler(7, density_volume_sampler),
        ]);

        // Render pass - clear to black, shader samples from color_input and writes composited result
        let mut pass = encoder.color_pass("volumetrics.pass", &[Some(color_attachment(
            output_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        ))]);

        draw_fullscreen(&mut pass, &self.pipeline, &bind_group);

        update_terrain_volumetrics_report(self.current_report());
        Ok(())
    }
}
