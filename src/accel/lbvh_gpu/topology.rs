use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder};
use super::*;

impl GpuBvhBuilder {
    pub(super) fn build_bvh_topology(
        &self,
        buffers: &GpuBuffers,
        prim_count: u32,
        node_count: u32,
    ) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        return_if!(prim_count == 0 => Ok(()));
        // Uniforms
        let uniforms = LinkUniforms {
            prim_count,
            node_count,
            _pad0: 0,
            _pad1: 0,
        };
        let ubuf = self.device.tracked_updatable_uniform("lbvh-link-uniforms", &[uniforms])?;

        let bgl0_leaves = self.init_leaves_pipeline.get_bind_group_layout(0);
        let bgl0_link = self.link_nodes_pipeline.get_bind_group_layout(0);
        // For init_leaves entry: group(1) uses codes, indices, and primitive AABBs
        let bgl1_leaves = self.init_leaves_pipeline.get_bind_group_layout(1);
        let bgl2_leaves = self.init_leaves_pipeline.get_bind_group_layout(2);
        // For link_nodes entry: group(1) uses only codes and indices
        let bgl1_link = self.link_nodes_pipeline.get_bind_group_layout(1);
        let bgl2_link = self.link_nodes_pipeline.get_bind_group_layout(2);

        let bg0_leaves = self.bind_buffers("lbvh-link-bg0-leaves", &bgl0_leaves, [(0, &ubuf)]);
        let bg0_link = self.bind_buffers("lbvh-link-bg0-link", &bgl0_link, [(0, &ubuf)]);
        let bg1_leaves = self.bind_buffers(
            "lbvh-link-bg1-leaves",
            &bgl1_leaves,
            [
                // init_leaves uses bindings 1 and 2; binding 0 (sorted_codes) is not referenced in this entry point
                (1, &buffers.sorted_indices_buffer),
                (2, &buffers.primitive_aabbs_buffer),
            ],
        );
        repeat_calls! { bind [method self => bind_buffers];
            bg2_leaves => ("lbvh-link-bg2-leaves", &bgl2_leaves, [(0, &buffers.nodes_buffer)]),
            bg1_link => (
                "lbvh-link-bg1-link",
                &bgl1_link,
                [
                    (0, &buffers.morton_codes_buffer),
                    (1, &buffers.sorted_indices_buffer),
                ],
            ),
            bg2_link => ("lbvh-link-bg2-link", &bgl2_link, [(0, &buffers.nodes_buffer)]),
        };

        let mut enc = labeled_encoder(&self.device, "lbvh-link-enc");
        // Initialize leaves
        {
            let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("lbvh-init-leaves"));
            pass.set_pipeline(&self.init_leaves_pipeline);
            bind_groups!(pass; 0 => &bg0_leaves, 1 => &bg1_leaves, 2 => &bg2_leaves);
            let wg = ((prim_count + 63) / 64) as u32;
            pass.dispatch_workgroups(wg, 1, 1);
        }
        // Link internal nodes (best-effort minimal)
        {
            let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("lbvh-link-nodes"));
            pass.set_pipeline(&self.link_nodes_pipeline);
            bind_groups!(pass; 0 => &bg0_link, 1 => &bg1_link, 2 => &bg2_link);
            let wg = (((prim_count.saturating_sub(1)) + 63) / 64) as u32;
            apply_if!(wg > 0 => pass.dispatch_workgroups(wg, 1, 1))
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }
}
