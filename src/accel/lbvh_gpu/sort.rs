use crate::core::{gpu_types::labeled_encoder, resource_tracker::tracked_updatable_uniform_buffer};
use super::*;

impl GpuBvhBuilder {
    pub(super) fn sort_morton_codes(&self, buffers: &GpuBuffers, prim_count: u32) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        return_if!(prim_count == 0 => Ok(()));
        let size_bytes = (prim_count * 4) as u64;

        // For very small arrays, use GPU bitonic sorter (single workgroup)
        return_if!(prim_count <= 256 => self.sort_morton_codes_bitonic(buffers, prim_count, size_bytes));

        // GPU radix sort multi-pass (4-bit digits)
        let mut keys_in = &buffers.morton_codes_buffer;
        let mut vals_in = &buffers.sorted_indices_buffer;
        let mut keys_out = &buffers.sort_temp_keys;
        let mut vals_out = &buffers.sort_temp_values;

        // Bind group layouts per entry
        let bgl0_count = self.sort_count_pipeline.get_bind_group_layout(0);
        let bgl1_count = self.sort_count_pipeline.get_bind_group_layout(1);
        let bgl3_count = self.sort_count_pipeline.get_bind_group_layout(3);
        let bgl3_scan = self.sort_scan_pipeline.get_bind_group_layout(3);
        let bgl0_scat = self.sort_scatter_pipeline.get_bind_group_layout(0);
        let bgl1_scat = self.sort_scatter_pipeline.get_bind_group_layout(1);
        let bgl2_scat = self.sort_scatter_pipeline.get_bind_group_layout(2);
        let bgl3_scat = self.sort_scatter_pipeline.get_bind_group_layout(3);
        let bgl3_clear = self.sort_clear_pipeline.get_bind_group_layout(3);

        let mut enc = labeled_encoder(&self.device, "lbvh-radix-enc");

        for shift in (0..32).step_by(4) {
            let u = SortUniforms {
                prim_count,
                pass_shift: shift as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let ubuf =
                tracked_updatable_uniform_buffer(&self.device, "radix-uniforms", cast_slice(&[u]))?;

            // Clear histogram
            let bg3c = self.bind_buffers(
                "radix-bg3-clear",
                &bgl3_clear,
                [
                    (0, &buffers.sort_histogram),
                    (1, &buffers.sort_prefix_sums),
                ],
            );
            {
                let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("radix-clear"));
                pass.set_pipeline(&self.sort_clear_pipeline);
                pass.set_bind_group(3, &bg3c, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }

            // Count
            repeat_calls! { bind [method self => bind_buffers];
                bg0 => ("radix-bg0-count", &bgl0_count, [(0, &ubuf)]),
                bg1 => (
                    "radix-bg1-count",
                    &bgl1_count,
                    [
                        (0, keys_in),
                        (1, vals_in),
                    ],
                ),
                bg3 => ("radix-bg3-count", &bgl3_count, [(0, &buffers.sort_histogram)]),
            };
            {
                let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("radix-count"));
                pass.set_pipeline(&self.sort_count_pipeline);
                bind_groups!(pass; 0 => &bg0, 1 => &bg1, 3 => &bg3);
                let wg = ((prim_count + 255) / 256) as u32;
                pass.dispatch_workgroups(wg, 1, 1);
            }

            // Scan
            let bg3s = self.bind_buffers(
                "radix-bg3-scan",
                &bgl3_scan,
                [
                    (0, &buffers.sort_histogram),
                    (1, &buffers.sort_prefix_sums),
                ],
            );
            {
                let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("radix-scan"));
                pass.set_pipeline(&self.sort_scan_pipeline);
                pass.set_bind_group(3, &bg3s, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }

            // Clear histogram again to reuse as per-bucket offsets
            {
                let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("radix-clear2"));
                pass.set_pipeline(&self.sort_clear_pipeline);
                pass.set_bind_group(3, &bg3c, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }

            // Scatter
            let bg0_s = self.bind_buffers("radix-bg0-scatter", &bgl0_scat, [(0, &ubuf)]);
            let bg1_s = self.bind_buffers(
                "radix-bg1-scatter",
                &bgl1_scat,
                [
                    (0, keys_in),
                    (1, vals_in),
                ],
            );
            let bg2_s = self.bind_buffers(
                "radix-bg2-scatter",
                &bgl2_scat,
                [
                    (0, keys_out),
                    (1, vals_out),
                ],
            );
            let bg3_s = self.bind_buffers(
                "radix-bg3-scatter",
                &bgl3_scat,
                [
                    (0, &buffers.sort_histogram),
                    (1, &buffers.sort_prefix_sums),
                ],
            );
            {
                let mut pass = enc.begin_compute_pass(&descriptor::compute_pass("radix-scatter"));
                pass.set_pipeline(&self.sort_scatter_pipeline);
                bind_groups!(pass; 0 => &bg0_s, 1 => &bg1_s, 2 => &bg2_s, 3 => &bg3_s);
                let wg = ((prim_count + 255) / 256) as u32;
                pass.dispatch_workgroups(wg, 1, 1);
            }

            // Ping-pong
            std::mem::swap(&mut keys_in, &mut keys_out);
            std::mem::swap(&mut vals_in, &mut vals_out);
        }

        // After 8 passes, data are back in primary buffers; no copy needed.
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }
}
