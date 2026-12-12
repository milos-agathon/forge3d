use super::*;

pub(super) struct FrameBindings<'a> {
    pub(super) uniforms: &'a Buffer,
    pub(super) scene: &'a BindGroup,
    pub(super) accum: &'a BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum QueueStage {
    Raygen,
    Intersect,
    Shade,
    Shadow,
    Scatter,
}

impl WavefrontScheduler {
    pub(super) fn dispatch_queue_stage(
        &self,
        stage: QueueStage,
        encoder: &mut CommandEncoder,
        bindings: &FrameBindings<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::core::gpu_types::descriptor;
        let uniforms_bind_group = self.create_uniforms_bind_group(bindings.uniforms)?;
        let (pass_label, shader_label, pipeline, queue_bind_group) = match stage {
            QueueStage::Raygen => (
                "raygen-pass",
                "pt-raygen-shader",
                &self.pipelines.raygen,
                self.queue_buffers.create_raygen_bind_group(&self.device)?,
            ),
            QueueStage::Intersect => (
                "intersect-pass",
                "pt-intersect-shader",
                &self.pipelines.intersect,
                self.queue_buffers.create_intersect_bind_group(&self.device)?,
            ),
            QueueStage::Shade => (
                "shade-pass",
                "pt-shade-shader",
                &self.pipelines.shade,
                self.queue_buffers.create_shade_bind_group(&self.device)?,
            ),
            QueueStage::Shadow => (
                "shadow-pass",
                "pt-shadow-shader",
                &self.pipelines.shadow,
                self.queue_buffers.create_shadow_bind_group(&self.device)?,
            ),
            QueueStage::Scatter => (
                "scatter-pass",
                "pt-scatter-shader",
                &self.pipelines.scatter,
                self.queue_buffers.create_scatter_bind_group(&self.device)?,
            ),
        };
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(pass_label));
        crate::core::shader_registry::record_shader_use(shader_label);
        pass.set_pipeline(pipeline);
        bind_groups!(pass; 0 => &uniforms_bind_group, 1 => bindings.scene, 2 => &queue_bind_group);
        apply_if!(stage != QueueStage::Intersect => pass.set_bind_group(3, bindings.accum, &[]));
        let count = select_value!(stage == QueueStage::Raygen =>
            self.width * self.height; otherwise self.queue_buffers.capacity);
        let workgroups = (count + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        pass.dispatch_workgroups(workgroups, 1, 1);
        Ok(())
    }
}

// NOTE (AEQUITAS queue-quality debt): the historical stream-compaction stage
// (`dispatch_compact` + pt_compact.wgsl + the compacted/flags/prefix-sum
// buffers) was removed as defective dead code. It was never called in
// production, its only would-be caller bound just one of the three bind
// groups its pipeline layout required (instant validation failure on first
// dispatch), and its single-workgroup scan could not compact queues sized
// width*height*QUEUE_CAPACITY_SCALE. The adjudication loop
// (`render_frame_simple`) deliberately never compacts: compaction relocates
// queue entries and would invalidate its consumed-prefix bookkeeping.
