use crate::core::{gpu_types::{DeviceSetup as _, labeled_encoder}, gpu::read_mapped};
use super::setup::{aov_views, output_entries, HYBRID_AOVS};
use super::*;
use crate::core::resource_tracker::{
    tracked_updatable_uniform_buffer, StorageBufferUsage,
};
use crate::path_tracing::compute::readback::{
    decode_rgba16f_as_opaque_rgba8, map_readback, readback_buffer,
};

impl HybridPathTracer {
    /// Render the hybrid scene. `terrain` makes the DEM heightfield a
    /// first-class primitive of the traversal: when `Some`, the real min-max
    /// pyramid, DEM texture, env map and terrain uniforms are bound (flags
    /// bit 0 set), so `TraversalMode::Hybrid` mixes terrain with mesh/SDF and
    /// `TraversalMode::TerrainOnly` selects it as the primary intersectable.
    /// When `None`, inert placeholders are bound and the terrain branch is
    /// disabled.
    pub fn render(
        &self,
        width: u32,
        height: u32,
        spheres: &[Sphere],
        hybrid_scene: &HybridScene,
        terrain: Option<&super::terrain_heightfield::TerrainPtScene>,
        params: HybridTracerParams,
    ) -> Result<Vec<u8>, RenderError> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        self.context.check_handle()?;
        let device = &self.context.device;
        let queue = &self.context.queue;

        let hybrid_uniforms = HybridUniforms {
            sdf_primitive_count: hybrid_scene.sdf_scene.primitive_count() as u32,
            sdf_node_count: hybrid_scene.sdf_scene.node_count() as u32,
            mesh_vertex_count: hybrid_scene.vertices.len() as u32,
            mesh_index_count: hybrid_scene.indices.len() as u32,
            mesh_bvh_node_count: match &hybrid_scene.bvh {
                Some(bvh) => match &bvh.backend {
                    crate::accel::BvhBackend::Cpu(cpu_data) => cpu_data.nodes.len() as u32,
                    crate::accel::BvhBackend::Gpu(gpu_data) => gpu_data.node_count,
                },
                None => 0,
            },
            traversal_mode: params.traversal_mode as u32,
            _pad: [0; 2],
        };

        repeat_calls! { bind [function tracked_updatable_uniform_buffer; before (device) then (?)];
            base_ubo => ("hybrid-pt-base-ubo", bytemuck::bytes_of(&params.base_uniforms)),
            hybrid_ubo => ("hybrid-pt-hybrid-ubo", bytemuck::bytes_of(&hybrid_uniforms)),
            lighting_ubo => (
                "hybrid-pt-lighting-ubo",
                bytemuck::bytes_of(&params.lighting_uniforms),
            ),
        };

        let scene_bytes = select_value! {
            spheres.is_empty() => std::borrow::Cow::Owned(vec![0u8; std::mem::size_of::<Sphere>()]);
            otherwise std::borrow::Cow::Borrowed(bytemuck::cast_slice(spheres)),
        };
        let scene_buf = StorageBufferUsage::NO_COPY
            .initialize(device, "hybrid-pt-scene", scene_bytes.as_ref())?;
        let accum_size = (width as u64) * (height as u64) * 16;
        let accum_buf = StorageBufferUsage::COPY_DST
            .allocate(device, "hybrid-pt-accum", accum_size)?;

        let out_tex = device.tracked_storage_readback(
            "hybrid-pt-out-tex", [width, height], wgpu::TextureFormat::Rgba16Float,
        )?;
        let out_view = out_tex.default_view();

        let aovs_all = HYBRID_AOVS;
        let aov_frames = AovFrames::new(device, width, height, &aovs_all)?;
        let aov_views = aov_views(&aov_frames);

        let bg0 = self.create_frame_bind_group(device, "hybrid-pt-bg0", &base_ubo, &lighting_ubo);
        let bg1 = self.create_scene_bind_group(
            &self.context,
            "hybrid-pt-bg1",
            hybrid_scene,
            &scene_buf,
            &hybrid_ubo,
        )?;
        // Terrain resources: real DEM/pyramid/env when a terrain scene is
        // supplied (PROMETHEUS first-class terrain), inert placeholders
        // otherwise. The `main` entry never touches the Welford/reservoir
        // buffers, so those stay minimal dummies in both cases.
        let dummy_tex = |label: &str, format: wgpu::TextureFormat| {
            device.tracked_sampled_texture(label, [1, 1], format)
        };
        let dummy_height = dummy_tex("hybrid-pt-dummy-height", wgpu::TextureFormat::R32Float)?;
        let dummy_minmax = dummy_tex("hybrid-pt-dummy-minmax", wgpu::TextureFormat::Rg32Float)?;
        let dummy_env = dummy_tex("hybrid-pt-dummy-env", wgpu::TextureFormat::Rgba32Float)?;
        let dummy_albedo = dummy_tex("hybrid-pt-dummy-albedo", wgpu::TextureFormat::Rgba32Float)?;
        let [height_view, minmax_view, env_view, albedo_view] = match terrain {
            Some(t) => super::layouts::terrain_accum_views(t),
            None => [
                dummy_height.default_view(),
                dummy_minmax.default_view(),
                dummy_env.default_view(),
                dummy_albedo.default_view(),
            ],
        };
        // Terrain uniforms: real block (flags bit 0 set) or zeroed (bit 0
        // unset -> terrain branch disabled in the traversal).
        let terrain_uniforms = match terrain {
            Some(t) => t.uniforms(1, 2),
            None => <super::terrain_heightfield::TerrainPtUniforms as bytemuck::Zeroable>::zeroed(),
        };
        let terrain_ubo = device.tracked_uniform("hybrid-pt-terrain-ubo", &terrain_uniforms)?;
        let earth_curvature =
            <super::terrain_heightfield::EarthCurvatureUniforms as bytemuck::Zeroable>::zeroed();
        let earth_curvature_ubo = device
            .tracked_uniform("hybrid-pt-earth-curvature-ubo", &earth_curvature)?;
        // One full TerrainStatistics element (binding 4's declared
        // array element type).
        let dummy_welford = device.tracked_storage_buffer(
            "hybrid-pt-dummy-welford",
            std::mem::size_of::<super::render_terrain::TerrainStatistics>() as u64,
        )?;
        // Reservoir dummies must hold at least one canonical 80-byte element.
        let reservoir_stride = std::mem::size_of::<crate::path_tracing::restir::Reservoir>() as u64;
        let dummy_reservoir = StorageBufferUsage::NO_COPY
            .allocate(device, "hybrid-pt-dummy-reservoir", reservoir_stride)?;
        let dummy_reservoir_prev = StorageBufferUsage::NO_COPY
            .allocate(device, "hybrid-pt-dummy-reservoir-prev", reservoir_stride)?;
        let bg2 = device.bind_group(
            "hybrid-pt-bg2", &self.layouts.accum,
            &super::layouts::terrain_accum_entries(
                [&height_view, &minmax_view, &env_view, &albedo_view],
                [&accum_buf, &dummy_welford, &dummy_reservoir, &dummy_reservoir_prev],
                [&terrain_ubo, &earth_curvature_ubo],
            ),
        );

        let bg3_entries = output_entries(&out_view, &aov_views);
        let bg3 = device.bind_group("hybrid-pt-bg3", &self.layouts.output, &bg3_entries);

        let mut enc = labeled_encoder(device, "hybrid-pt-encoder");
        {
            let mut cpass = enc.begin_compute_pass(&descriptor::compute_pass("hybrid-pt-cpass"));
            cpass.set_pipeline(&self.pipeline);
            bind_groups!(cpass; 0 => &bg0, 1 => &bg1, 2 => &bg2, 3 => &bg3);
            cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
        }

        let row_bytes = width * 8;
        let padded_bpr = align_copy_bpr(row_bytes);
        let read_buf = readback_buffer(
            device,
            "hybrid-pt-read",
            (padded_bpr as u64) * (height as u64),
        )?;

        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            descriptor::image_copy_buffer(
                &read_buf,
                NonZeroU32::new(padded_bpr).unwrap().into(),
                NonZeroU32::new(height).unwrap().into(),
            ),
            extent_2d(width, height),
        );

        queue.submit([enc.finish()]);
        crate::core::gpu::wait_for_device_idle(&device);

        let slice = map_readback(device, &read_buf)?;

        Ok(read_mapped(&read_buf, &slice, |data| {
            decode_rgba16f_as_opaque_rgba8(data, width, height, padded_bpr as usize)
        }))
    }
}
