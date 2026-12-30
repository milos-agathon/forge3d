//! A cloud layer drawn as a lit volume. Its shadow is marched through the same
//! volume and written over the flat cloud field, so terrain, buildings and fog
//! keep sampling that field exactly as before.
use super::*;
use crate::core::gpu_types::{
    binding, descriptor, dispatch_single_group, labeled_encoder, layout, texture_usage,
};
use crate::core::{resource_tracker::tracked_single_level_texture, texture_layout::extent_3d};
use glam::Vec2;
use wgpu::TextureFormat::{Rgba16Float, Rgba8Unorm};

/// Optical depth of a full-density column through the layer at density 1.
/// Tied to the thickness, so a scene in metres and one in samples look alike.
const COLUMN_DEPTH: f32 = 40.0;
/// Width of one cloud in layer thicknesses.
const CLOUD_ASPECT: f32 = 4.0;
/// Edge of the baked noise volume: four texels for each of its finest cells.
const NOISE_SIZE: u32 = 128;

/// The bottom and depth of the layer, in the units of the DEM heights.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct CloudSlab {
    pub(super) base_height: f32,
    pub(super) thickness: f32,
}

/// What the terrain renderer knows about the light on this frame.
pub(super) struct CloudLight {
    pub(super) direction: Vec3,
    pub(super) irradiance: Vec3,
    pub(super) sky_radiance: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CloudLayerUniforms {
    inv_view: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    sun: [f32; 4],
    sunlight: [f32; 4],
    skylight: [f32; 4],
    slab: [f32; 4],
    offset: [f32; 4],
    heights: [f32; 4],
    march: [u32; 4],
}

pub(super) struct CloudLayer {
    uniform: TrackedBuffer,
    _noise: TrackedTexture,
    noise_view: wgpu::TextureView,
    shadow_layout: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::ComputePipeline,
    draw_layout: wgpu::BindGroupLayout,
    draw_pipeline: wgpu::ComputePipeline,
}

impl CloudLayer {
    fn new(device: &Device, queue: &wgpu::Queue) -> Result<Self> {
        let compute = wgpu::ShaderStages::COMPUTE;
        let shader = device.registered_shader(
            "concordia.clouds.shader", include_str!("../../../shaders/concordia_clouds.wgsl"),
        );
        let shadow_layout = device.bind_group_layout("concordia.clouds.shadow.layout", &[
            layout::compute::uniform(0),
            sampled(1),
            layout::compute::write_only_texture_2d(2, Rgba8Unorm),
            layout::filterable_volume(6, compute),
            layout::filtering_sampler(7, compute),
        ]);
        let draw_layout = device.bind_group_layout("concordia.clouds.draw.layout", &[
            layout::compute::uniform(0),
            sampled(1),
            sampled(3),
            sampled(4),
            layout::compute::write_only_texture_2d(5, Rgba16Float),
            layout::filterable_volume(6, compute),
            layout::filtering_sampler(7, compute),
        ]);
        let noise_layout = device.bind_group_layout("concordia.clouds.noise.layout", &[
            layout::storage_texture(
                8, compute, Rgba8Unorm, wgpu::TextureViewDimension::D3,
                wgpu::StorageTextureAccess::WriteOnly,
            ),
        ]);
        let pipeline = |entry: &str, group: &wgpu::BindGroupLayout| {
            let layout = device.pipeline_layout(entry, &[group]);
            device.compute_entry(entry, &layout, &shader, entry)
        };
        let noise = tracked_single_level_texture(
            device, "concordia.clouds.noise", extent_3d(NOISE_SIZE, NOISE_SIZE, NOISE_SIZE),
            wgpu::TextureDimension::D3, Rgba8Unorm, texture_usage::SAMPLED_STORAGE,
        )?;
        let noise_view = noise.create_view(&Default::default());
        let bake = pipeline("cs_cloud_noise", &noise_layout);
        let group = binding::group!(
            device, "concordia.clouds.noise", &noise_layout; texture 8 => &noise_view,
        );
        let mut encoder = labeled_encoder(device, "concordia.clouds.noise");
        dispatch_single_group(
            &mut encoder.begin_compute_pass(&descriptor::compute_pass("concordia.clouds.noise")),
            &bake, &group, [NOISE_SIZE.div_ceil(4); 3],
        );
        queue.submit(Some(encoder.finish()));
        Ok(Self {
            _noise: noise,
            noise_view,
            uniform: device.tracked_updatable_uniform(
                "concordia.clouds.uniform", &CloudLayerUniforms::zeroed(),
            )?,
            shadow_pipeline: pipeline("cs_cloud_shadow", &shadow_layout),
            draw_pipeline: pipeline("cs_cloud_draw", &draw_layout),
            shadow_layout,
            draw_layout,
        })
    }
}

impl ConcordiaFrame {
    /// Upload this frame of the layer. Call it after `prepare`.
    pub(super) fn prepare_cloud_layer(
        &mut self,
        scene: &TerrainScene,
        params: &TerrainRenderParams,
        light: CloudLight,
    ) -> Result<()> {
        let_or!(Some(slab) = self.cloud_slab => return Ok(()));
        reject_if!(crate::terrain::is_yup_camera_mode(&params.camera_mode) =>
            anyhow!("clouds.base_height needs a z-up camera mode such as mesh:zup"));
        if self.cloud_layer.is_none() {
            self.cloud_layer = Some(CloudLayer::new(&scene.device, &scene.queue)?);
        }
        let layer = self.cloud_layer.as_ref().or_failure("cloud layer is unavailable")?;
        let (low, high) = params.decoded().clamp.height_range;
        let centre = (low + high) * 0.5;
        let scale = params.z_scale;
        let base = (slab.base_height - centre) * scale;
        let depth = slab.thickness * scale;
        reject_if!(depth <= 0.0 || !depth.is_finite() => anyhow!("clouds.thickness needs a positive vertical scale"));
        let span = params.terrain_span.max(f32::MIN_POSITIVE);
        let width = depth * CLOUD_ASPECT;
        let cloud = &self.cloud.uniforms;
        // The drift of cloud_shadows.wgsl, in terrain widths.
        let velocity = Vec2::from(cloud.cloud_speed) + Vec2::from_angle(cloud.wind_direction) * 0.1;
        let drift = (Vec2::from(cloud._padding) + velocity * cloud.time) * (span / width);
        scene.queue.write_value(&layer.uniform, &CloudLayerUniforms {
            inv_view: self.current_uniforms.inv_view,
            inv_proj: self.current_uniforms.inv_proj,
            sun: light.direction.extend(cloud.shadow_intensity).to_array(),
            sunlight: (light.irradiance * params.exposure)
                .extend(cloud.cloud_coverage).to_array(),
            skylight: (light.sky_radiance * params.exposure)
                .extend(cloud.cloud_density * COLUMN_DEPTH / depth).to_array(),
            slab: [base, base + depth, span, width],
            offset: [drift.x, drift.y, 0.0, 0.0],
            heights: [low, high, centre, scale],
            // 48 steps at low quality, 96 at ultra.
            march: [cloud.noise_octaves * 16, self.frame_index, 0, 0],
        });
        Ok(())
    }

    /// Replace the flat cloud field with the shadow of the layer.
    pub(super) fn encode_cloud_shadow(
        &self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        heightmap: &wgpu::TextureView,
    ) -> Result<()> {
        let layer = self.cloud_layer.as_ref().or_failure("cloud layer is unavailable")?;
        let group = binding::group!(
            scene.device, "concordia.clouds.shadow", &layer.shadow_layout;
            buffer 0 => layer.uniform,
            texture 1 => heightmap,
            texture 2 => &self.cloud.shadow_storage_view,
            texture 6 => &layer.noise_view,
            sampler 7 => self.cloud.shadow_sampler(),
        );
        let groups = self.cloud.quality.texture_size().div_ceil(8);
        crate::core::shader_registry::record_shader_use("concordia.clouds.shader");
        dispatch_single_group(
            &mut encoder.begin_compute_pass(&descriptor::compute_pass("concordia.clouds.shadow")),
            &layer.shadow_pipeline, &group, [groups, groups, 1],
        );
        Ok(())
    }

    /// Draw the layer over the lit scene, behind anything nearer than it.
    pub(super) fn encode_clouds(
        &mut self,
        scene: &TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        heightmap: &wgpu::TextureView,
    ) -> Result<wgpu::TextureView> {
        let layer = self.cloud_layer.as_ref().or_failure("cloud layer is unavailable")?;
        let index = 1 - self.current_scratch;
        let group = binding::group!(
            scene.device, "concordia.clouds.draw", &layer.draw_layout;
            buffer 0 => layer.uniform,
            texture 1 => heightmap,
            texture 3 => input,
            texture 4 => &self.gbuffer().depth_view,
            texture 5 => &self.scratch_views[index],
            texture 6 => &layer.noise_view,
            sampler 7 => self.cloud.shadow_sampler(),
        );
        let (width, height) = self.gbuffer().dimensions();
        crate::core::shader_registry::record_shader_use("concordia.clouds.shader");
        dispatch_single_group(
            &mut encoder.begin_compute_pass(&descriptor::compute_pass("concordia.clouds.draw")),
            &layer.draw_pipeline, &group, [width.div_ceil(8), height.div_ceil(8), 1],
        );
        self.current_scratch = index;
        self.composition_encoded = true;
        Ok(self.scratch[index].create_view(&Default::default()))
    }
}
