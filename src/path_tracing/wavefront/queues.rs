// src/path_tracing/wavefront/queues.rs
// Queue management structures for wavefront path tracing
// Handles GPU buffers for rays, hits, scatter rays, and miss rays

use crate::core::gpu_types::DeviceSetup as _;
mod types;

pub use types::{Hit, QueueBuffers, QueueHeader, Ray, ScatterRay, ShadowRay};

use super::pipeline::QUEUE_BINDINGS;
use crate::core::gpu_types::binding;
use wgpu::{BindGroup, BindGroupEntry, Buffer, Device};

fn create_queue_bind_group<const N: usize>(
    device: &Device,
    layout_label: &str,
    group_label: &str,
    buffers: [&Buffer; N],
) -> BindGroup {
    let layout = device.bind_group_layout(layout_label, &QUEUE_BINDINGS[..N]);
    let entries: [BindGroupEntry<'_>; N] = std::array::from_fn(|i| {
        binding::resource(QUEUE_BINDINGS[i].binding, buffers[i].as_entire_binding())
    });
    device.bind_group(group_label, &layout, &entries)
}

impl QueueBuffers {
    pub fn create_raygen_bind_group(
        &self,
        device: &Device,
    ) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(create_queue_bind_group(
            device,
            "raygen-queue-layout",
            "raygen-queue-bind-group",
            [&self.ray_queue_header, &self.ray_queue],
        ))
    }

    pub fn create_shadow_bind_group(
        &self,
        device: &Device,
    ) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(create_queue_bind_group(
            device,
            "shadow-queue-layout",
            "shadow-queue-bind-group",
            [&self.shadow_queue_header, &self.shadow_queue],
        ))
    }

    pub fn create_intersect_bind_group(
        &self,
        device: &Device,
    ) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(create_queue_bind_group(
            device,
            "intersect-queue-layout",
            "intersect-queue-bind-group",
            [
                &self.ray_queue_header,
                &self.ray_queue,
                &self.hit_queue_header,
                &self.hit_queue,
                &self.miss_queue_header,
                &self.miss_queue,
            ],
        ))
    }

    pub fn create_shade_bind_group(
        &self,
        device: &Device,
    ) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(create_queue_bind_group(
            device,
            "shade-queue-layout",
            "shade-queue-bind-group",
            [
                &self.hit_queue_header,
                &self.hit_queue,
                &self.scatter_queue_header,
                &self.scatter_queue,
                &self.shadow_queue_header,
                &self.shadow_queue,
            ],
        ))
    }

    pub fn create_scatter_bind_group(
        &self,
        device: &Device,
    ) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(create_queue_bind_group(
            device,
            "scatter-queue-layout",
            "scatter-queue-bind-group",
            [
                &self.scatter_queue_header,
                &self.scatter_queue,
                &self.ray_queue_header,
                &self.ray_queue,
                &self.miss_queue_header,
                &self.miss_queue,
            ],
        ))
    }
}
