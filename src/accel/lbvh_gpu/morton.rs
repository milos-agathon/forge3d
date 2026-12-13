use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder};
use super::*;

impl GpuBvhBuilder {
    pub(super) fn generate_morton_codes(
        &self,
        buffers: &GpuBuffers,
        world_aabb: &Aabb,
        prim_count: u32,
    ) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        return_if!(prim_count == 0 => Ok(()));
        // Uniforms
        let uniforms = MortonUniforms {
            prim_count,
            frame_index: 0,
            _pad0: 0,
            _pad1: 0,
            world_min: world_aabb.min,
            _pad2: 0.0,
            world_extent: [0, 1, 2].map(|i| (world_aabb.max[i] - world_aabb.min[i]).max(1e-6)),
            _pad3: 0.0,
        };
        let ubuf = self.device.tracked_updatable_uniform("lbvh-morton-uniforms", &[uniforms])?;

        // Bind groups from pipeline layout
        let bgl0 = self.morton_pipeline.get_bind_group_layout(0);
        let bgl1 = self.morton_pipeline.get_bind_group_layout(1);
        let bgl2 = self.morton_pipeline.get_bind_group_layout(2);

        let bg0 = self.bind_buffers("lbvh-morton-bg0", &bgl0, [(0, &ubuf)]);
        let bg1 = self.bind_buffers(
            "lbvh-morton-bg1",
            &bgl1,
            [
                (0, &buffers.centroids_buffer),
                // Read-only primitive index stream
                (1, &buffers.prim_indices_buffer),
            ],
        );
        let bg2 = self.bind_buffers(
            "lbvh-morton-bg2",
            &bgl2,
            [
                (0, &buffers.morton_codes_buffer),
                (1, &buffers.sorted_indices_buffer),
            ],
        );

        let mut enc = labeled_encoder(&self.device, "lbvh-morton-enc");
        {
            let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("lbvh-morton-pass"));
            pass.set_pipeline(&self.morton_pipeline);
            bind_groups!(pass; 0 => &bg0, 1 => &bg1, 2 => &bg2);
            let wg = ((prim_count + 255) / 256) as u32;
            pass.dispatch_workgroups(wg, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }
}
