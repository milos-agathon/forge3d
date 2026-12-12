use crate::core::gpu_types::RenderPassExt as _;
use super::*;
use super::super::render::TerrainRenderState;

use crate::terrain::scatter::{
    accumulate_frame_stats, pack_hlod_identity_instance, ScatterDrawContext,
    TerrainScatterBatch, TerrainScatterBlendConfig, TerrainScatterContactConfig,
    TerrainScatterFrameStats, TerrainScatterLevelSpec,
};

fn viewer_render_from_contract(
    render_origin_span: [f32; 4],
    terrain_dimensions: (u32, u32),
) -> (glam::Mat4, f32) {
    let width = terrain_dimensions.0.max(1) as f32;
    let depth = terrain_dimensions.1.max(1) as f32;
    let scale_x = render_origin_span[2] / width;
    let scale_z = render_origin_span[3] / depth;
    let transform = glam::Mat4::from_scale_rotation_translation(
        glam::Vec3::new(scale_x, 1.0, scale_z),
        glam::Quat::IDENTITY,
        glam::Vec3::new(render_origin_span[0], 0.0, render_origin_span[1]),
    );
    // Scatter meshes are local, so preserve their proportions under a raster
    // with non-square pixels while mapping instance positions exactly.
    let instance_scale = (scale_x.abs() * scale_z.abs()).sqrt();
    (transform, instance_scale)
}

pub(in crate::viewer::terrain) fn render_scatter_batches(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    batches: &mut [TerrainScatterBatch],
    state: &TerrainRenderState,
    terrain: &ViewerTerrainData,
    elapsed_time: f32,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut crate::render::mesh_instanced::MeshInstancedRenderer,
    hlod_instance_buffer: &wgpu::Buffer,
) -> Result<TerrainScatterFrameStats> {
    use crate::core::gpu_types::{color_attachment, depth_attachment};
    return_if!(batches.is_empty() => Ok(TerrainScatterFrameStats::default()));

    let render_origin_span = state.render_origin_span;
    let z_scale = terrain.z_scale;
    let (render_from_contract, instance_scale) =
        viewer_render_from_contract(render_origin_span, terrain.dimensions);
    let eye_contract = render_from_contract.inverse().transform_point3(state.eye);

    renderer.reset_draw_batch_uniforms();
    renderer.set_terrain_context(
        device,
        queue,
        Some(crate::render::mesh_instanced::TerrainBlendContext {
            heightmap_view: &terrain.heightmap_view,
            world_to_uv_scale_bias: [
                1.0 / render_origin_span[2],
                1.0 / render_origin_span[3],
                -render_origin_span[0] / render_origin_span[2],
                -render_origin_span[1] / render_origin_span[3],
            ],
            height_to_world: [z_scale, -terrain.domain.0 * z_scale, 0.0, 0.0],
        }),
    );
    let mut frame_stats = TerrainScatterFrameStats::default();
    let identity_packed = pack_hlod_identity_instance(render_from_contract);
    queue.write_buffer(
        hlod_instance_buffer,
        0,
        bytemuck::cast_slice(&identity_packed),
    );

    let mut pass = encoder.render_pass(
        "terrain_viewer.scatter_pass", &[Some(color_attachment(color_view, wgpu::LoadOp::Load))],
        Some(depth_attachment(depth_view, wgpu::LoadOp::Load)),
    );

    let draw_context = ScatterDrawContext {
        device,
        queue,
        renderer,
        hlod_instance_buffer,
        shadow_bind_group: None,
        view: state.view_mat,
        proj: state.proj,
        light_dir: [-state.sun_dir.x, -state.sun_dir.y, -state.sun_dir.z],
        light_intensity: state.vo_lighting[0],
        eye_contract,
        render_from_contract,
        instance_scale,
        time_seconds: elapsed_time,
    };
    for batch in batches {
        let stats = batch.draw(&mut pass, &draw_context, [0; 4])?;
        accumulate_frame_stats(&mut frame_stats, &stats);
    }

    drop(pass);
    Ok(frame_stats)
}

impl ViewerTerrainScene {
    pub(in crate::viewer::terrain) fn finish_scatter_frame(
        &mut self,
        batches: Vec<TerrainScatterBatch>,
        result: Result<TerrainScatterFrameStats>,
        label: &str,
    ) {
        self.scatter_batches = batches;
        match result {
            Ok(stats) => self.scatter_last_frame_stats = stats,
            Err(err) => {
                self.scatter_last_frame_stats = TerrainScatterFrameStats::default();
                eprintln!("[terrain_scatter] {label} render failed: {err:#}");
            }
        }
    }

    pub(crate) fn stage_scatter_batches_from_configs(
        &self,
        batches: &[crate::viewer::viewer_enums::ViewerTerrainScatterBatchConfig],
    ) -> Result<Vec<TerrainScatterBatch>> {
        let mut gpu_batches = Vec::with_capacity(batches.len());
        for batch in batches {
            let levels =
                crate::util::map_vec(batch.levels.iter().cloned(), |level| TerrainScatterLevelSpec {
                    mesh: level.mesh,
                    max_distance: level.max_distance,
                });
            let mut gpu_batch = TerrainScatterBatch::new(
                self.device.as_ref(),
                self.queue.as_ref(),
                levels,
                &batch.transforms,
                batch.color,
                batch.max_draw_distance,
                batch.name.clone(),
                batch.wind.clone(),
                batch.hlod_config.clone(),
                record_fields!(TerrainScatterBlendConfig; (from batch . terrain_blend;
                    enabled, bury_depth, fade_distance,
                )),
                record_fields!(TerrainScatterContactConfig; (from batch . terrain_contact;
                    enabled, distance, strength, vertical_weight,
                )),
            )?;
            gpu_batch.preallocate_instance_buffers(self.device.as_ref())?;
            gpu_batches.push(gpu_batch);
        }

        Ok(gpu_batches)
    }

    pub(crate) fn commit_scatter_batches(&mut self, gpu_batches: Vec<TerrainScatterBatch>) {
        self.scatter_batches = gpu_batches;
        self.scatter_last_frame_stats = TerrainScatterFrameStats::default();
    }

    pub fn set_scatter_batches_from_configs(
        &mut self,
        batches: &[crate::viewer::viewer_enums::ViewerTerrainScatterBatchConfig],
    ) -> Result<()> {
        let gpu_batches = self.stage_scatter_batches_from_configs(batches)?;

        self.commit_scatter_batches(gpu_batches);
        Ok(())
    }

    /// Accumulate elapsed time for scatter wind animation.
    pub fn tick_scatter_time(&mut self, dt: f32) {
        self.scatter_elapsed_time += dt;
    }

    pub fn clear_scatter_batches(&mut self) {
        self.scatter_batches.clear();
        self.scatter_last_frame_stats = TerrainScatterFrameStats::default();
    }
}

#[cfg(all(test, feature = "enable-gpu-instancing"))]
mod tests {
    use super::*;

    #[test]
    fn viewer_render_contract_maps_pixel_contract_to_anchored_physical_span() {
        let (transform, instance_scale) =
            viewer_render_from_contract([-125.0, 40.0, 600.0, 200.0], (20, 10));
        assert_eq!(
            transform.transform_point3(glam::Vec3::new(0.0, 7.0, 0.0)),
            glam::Vec3::new(-125.0, 7.0, 40.0)
        );
        assert_eq!(
            transform.transform_point3(glam::Vec3::new(20.0, 7.0, 10.0)),
            glam::Vec3::new(475.0, 7.0, 240.0)
        );
        assert!((instance_scale - (600.0_f32).sqrt()).abs() < 1e-5);
    }
}
