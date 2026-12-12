use crate::core::{gpu_types::DeviceSetup as _, error::RenderError, resource_tracker::TrackedBuffer};
use super::types::GpuVertex;
use crate::accel::cpu_bvh::BvhNode;
use wgpu::Device;

/// Helper to create empty buffers when no mesh is provided
/// This allows the path tracer to work with or without mesh data
pub fn create_empty_mesh_buffers(
    device: &Device,
) -> Result<(TrackedBuffer, TrackedBuffer, TrackedBuffer), RenderError> {
    // Create minimal empty buffers to satisfy bind group requirements
    // One vertex minimum
    let empty_vertex_buffer = device.tracked_storage_buffer(
        "Empty Vertex Buffer", std::mem::size_of::<GpuVertex>() as u64,
    )?;

    // One index minimum
    let empty_index_buffer =
        device.tracked_storage_buffer("Empty Index Buffer", std::mem::size_of::<u32>() as u64)?;

    // One node minimum
    let empty_bvh_buffer =
        device.tracked_storage_buffer("Empty BVH Buffer", std::mem::size_of::<BvhNode>() as u64)?;

    Ok((empty_vertex_buffer, empty_index_buffer, empty_bvh_buffer))
}
