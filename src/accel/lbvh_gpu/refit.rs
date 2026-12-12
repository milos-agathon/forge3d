use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder};
use crate::core::resource_tracker::StorageBufferUsage;
use super::*;

impl GpuBvhBuilder {
    pub fn refit(&mut self, handle: &mut BvhHandle, triangles: &[Triangle]) -> Result<()> {
        let gpu_data = match &handle.backend {
            BvhBackend::Gpu(data) => data,
            BvhBackend::Cpu(_) => anyhow::bail!("Cannot refit CPU BVH with GPU builder"),
        };

        if triangles.len() as u32 != gpu_data.primitive_count {
            anyhow::bail!(
                "Triangle count mismatch: expected {}, got {}",
                gpu_data.primitive_count,
                triangles.len()
            );
        }

        // Update primitive AABBs
        let triangle_aabbs = crate::accel::types::compute_triangle_aabbs(triangles);
        let aabb_data = cast_slice(&triangle_aabbs);

        // Create temporary buffer for updated AABBs
        let aabb_buffer = StorageBufferUsage::NO_COPY
            .initialize(&self.device, "Updated Primitive AABBs", aabb_data)?;

        // Execute refit passes; GPU kernels are pending.
        self.execute_refit(
            &aabb_buffer,
            &gpu_data.nodes_buffer,
            &gpu_data.indices_buffer,
            gpu_data.primitive_count,
        )?;

        // Keep handle AABB in sync on the CPU so callers see refit effects.
        let new_world = crate::accel::types::compute_scene_aabb(triangles);
        handle.world_aabb = new_world;

        Ok(())
    }

    pub(super) fn execute_refit(
        &self,
        aabb_buffer: &Buffer,
        nodes_buffer: &Buffer,
        indices_buffer: &Buffer,
        prim_count: u32,
    ) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        return_if!(prim_count == 0 => Ok(()));
        let node_count = 2 * prim_count - 1;
        let uniforms = LinkUniforms {
            prim_count,
            node_count,
            _pad0: 0,
            _pad1: 0,
        };
        let ubuf = self.device.tracked_updatable_uniform("bvh-refit-uniforms", &[uniforms])?;

        let bgl0 = self.refit_iterative_pipeline.get_bind_group_layout(0);
        let bgl1 = self.refit_iterative_pipeline.get_bind_group_layout(1);
        let bgl2 = self.refit_iterative_pipeline.get_bind_group_layout(2);

        let node_flags = StorageBufferUsage::COPY_SRC_DST
            .allocate(&self.device, "bvh-refit-node-flags", (node_count * 4) as u64)?;

        let bg0 = self.bind_buffers("bvh-refit-bg0", &bgl0, [(0, &ubuf)]);
        // refit_iterative ignores sorted_indices; bind a small buffer to satisfy the layout.
        let bg1 = self.bind_buffers(
            "bvh-refit-bg1",
            &bgl1,
            [
                (0, aabb_buffer),
                (1, indices_buffer),
            ],
        );
        let bg2 = self.bind_buffers("bvh-refit-bg2", &bgl2, [(0, nodes_buffer), (1, &node_flags)]);

        let mut enc = labeled_encoder(&self.device, "bvh-refit-enc");
        {
            let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("bvh-refit-iterative"));
            pass.set_pipeline(&self.refit_iterative_pipeline);
            bind_groups!(pass; 0 => &bg0, 1 => &bg1, 2 => &bg2);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }
}
