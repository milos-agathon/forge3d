use crate::core::gpu_types::{DeviceSetup as _, EncoderCopies as _, labeled_encoder};
use super::{types::CullingUniforms, CullableInstance, IndirectDrawCommand, IndirectRenderer};
use crate::core::error::RenderError;
use crate::core::resource_tracker::{
    tracked_create_buffer_from_bytes, tracked_create_unmapped_buffer,
    tracked_empty_uniform_buffer, tracked_readback_buffer, StorageBufferUsage,
};

impl IndirectRenderer {
    pub fn new(device: &wgpu::Device) -> Result<Self, RenderError> {
        use crate::core::gpu_types::layout;
        let initial_capacity = 4096;

        let draw_commands_buffer = tracked_create_unmapped_buffer(
            device,
            "vf.Vector.Indirect.DrawCommands",
            (initial_capacity * std::mem::size_of::<IndirectDrawCommand>()) as u64,
            wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
        )?;

        let instances_buffer = StorageBufferUsage::COPY_DST.allocate(
            device,
            "vf.Vector.Indirect.Instances",
            (initial_capacity * std::mem::size_of::<CullableInstance>()) as u64,
        )?;

        let culling_uniforms_buffer = tracked_empty_uniform_buffer::<CullingUniforms>(
            device,
            "vf.Vector.Indirect.CullingUniforms",
        )?;

        let counter_buffer = StorageBufferUsage::COPY_SRC_DST
            .allocate(device, "vf.Vector.Indirect.Counters", 16)?;

        let readback_buffer = tracked_readback_buffer(device, "vf.Vector.Indirect.Readback", 16)?;

        let culling_shader = device.registered_shader(
            "vf.Vector.Indirect.CullingCompute", include_str!("../../shaders/culling_compute.wgsl"),
        );

        const CULLING_ENTRIES: &[wgpu::BindGroupLayoutEntry] = &[
            layout::compute::uniform(0),
            layout::compute::storage(1, true),
            layout::compute::storage(2, false),
            layout::compute::storage(3, false),
        ];
        let culling_bind_group_layout = wgpu::BindGroupLayoutDescriptor {
            label: Some("vf.Vector.Indirect.CullingBindGroupLayout"),
            entries: CULLING_ENTRIES,
        };

        let bind_group_layout = device.create_bind_group_layout(&culling_bind_group_layout);
        let pipeline_layout =
            device.layout_for("vf.Vector.Indirect.CullingPipelineLayout", &bind_group_layout);

        let culling_pipeline = device.compute_entry(
            "vf.Vector.Indirect.CullingPipeline",
            &pipeline_layout,
            &culling_shader,
            "cs_main",
        );

        Ok(Self {
            draw_commands_buffer,
            instances_buffer,
            instances_capacity: initial_capacity,
            culling_pipeline,
            culling_bind_group_layout,
            culling_uniforms_buffer,
            counter_buffer,
            readback_buffer,
            cpu_culling_enabled: true,
        })
    }

    pub fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        instances: &[CullableInstance],
    ) -> Result<(), RenderError> {
        return_if!(instances.is_empty() => Ok(()));

        if instances.len() > self.instances_capacity {
            let new_capacity = (instances.len() * 2).max(1024);
            self.instances_buffer = StorageBufferUsage::COPY_DST.allocate(
                device,
                "vf.Vector.Indirect.Instances",
                (new_capacity * std::mem::size_of::<CullableInstance>()) as u64,
            )?;
            self.instances_capacity = new_capacity;
        }

        let instance_data = bytemuck::cast_slice(instances);
        let staging_buffer = tracked_create_buffer_from_bytes(
            device,
            "vf.Vector.Indirect.InstancesStaging",
            instance_data,
            wgpu::BufferUsages::COPY_SRC,
        )?;

        let mut encoder = labeled_encoder(device, "vf.Vector.Indirect.InstancesUpload");

        encoder.copy_buffer_prefix(
            &staging_buffer, &self.instances_buffer,
            instance_data.len() as u64,
        );

        Ok(())
    }
}
