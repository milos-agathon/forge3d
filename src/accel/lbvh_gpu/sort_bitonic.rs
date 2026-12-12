use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder};
use super::*;

impl GpuBvhBuilder {
    pub(super) fn sort_morton_codes_bitonic(
        &self,
        buffers: &GpuBuffers,
        prim_count: u32,
        size_bytes: u64,
    ) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        let uniforms = SortUniforms {
            prim_count,
            pass_shift: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let uniforms_buffer = self.device
            .tracked_updatable_uniform("bitonic-sort-uniforms", &[uniforms])?;

        let bgl0 = self.sort_bitonic_pipeline.get_bind_group_layout(0);
        let bgl1 = self.sort_bitonic_pipeline.get_bind_group_layout(1);
        let bgl2 = self.sort_bitonic_pipeline.get_bind_group_layout(2);

        let bg0 = self.bind_buffers("bitonic-bg0", &bgl0, [(0, &uniforms_buffer)]);
        let bg1 = self.bind_buffers(
            "bitonic-bg1",
            &bgl1,
            [
                (0, &buffers.morton_codes_buffer),
                (1, &buffers.sorted_indices_buffer),
            ],
        );
        let bg2 = self.bind_buffers(
            "bitonic-bg2",
            &bgl2,
            [
                (0, &buffers.sort_temp_keys),
                (1, &buffers.sort_temp_values),
            ],
        );

        let mut encoder = labeled_encoder(&self.device, "bitonic-enc");
        {
            let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("bitonic-pass"));
            pass.set_pipeline(&self.sort_bitonic_pipeline);
            bind_groups!(pass; 0 => &bg0, 1 => &bg1, 2 => &bg2);
            pass.dispatch_workgroups(1, 1, 1);
        }
        repeat_calls! { run [method encoder => copy_buffer_to_buffer; after (0, size_bytes)];
            (&buffers.sort_temp_keys, 0, &buffers.morton_codes_buffer),
            (&buffers.sort_temp_values, 0, &buffers.sorted_indices_buffer),
        };
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
