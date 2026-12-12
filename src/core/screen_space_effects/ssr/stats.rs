use super::*;

impl SsrRenderer {
    pub fn collect_stats_into(
        &mut self,
        device: &Device,
        _queue: &Queue,
        stats: &mut SsrStats,
    ) -> RenderResult<()> {
        if !self.stats_readback_pending {
            // No stats were requested during execute; just keep timings.
            stats.trace_ms = self.last_trace_ms;
            stats.shade_ms = self.last_shade_ms;
            stats.fallback_ms = self.last_fallback_ms;
            return Ok(());
        }

        let slice = self.buffers.counters_readback.slice(..);
        let receiver = crate::core::gpu::map_read_oneshot(&slice);
        crate::core::gpu::wait_for_device_idle(&device);

        let map_result = block_on(receiver.receive()).ok_or_else(|| {
            RenderError::readback("failed to receive SSR stats map signal")
        })?;
        map_result.map_err(|e| RenderError::Readback(format!("SSR stats map failed: {e:?}")))?;

        let data = slice.get_mapped_range();
        let words: &[u32] = bytemuck::cast_slice(&data);
        reject_if!(words.len() < 5 =>
            RenderError::readback("SSR stats buffer size was smaller than expected"));

        stats.num_rays = words[0];
        stats.num_hits = words[1];
        stats.total_steps = words[2];
        stats.num_misses = words[3];
        stats.miss_ibl_samples = words[4];
        stats.trace_ms = self.last_trace_ms;
        stats.shade_ms = self.last_shade_ms;
        stats.fallback_ms = self.last_fallback_ms;

        drop(data);
        self.buffers.counters_readback.unmap();

        self.stats_readback_pending = false;

        Ok(())
    }
}
