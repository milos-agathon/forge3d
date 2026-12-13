use super::*;
use crate::core::resource_tracker::StorageBufferUsage;

/// GPU buffer collection for BVH construction
pub(super) struct GpuBuffers {
    pub(super) centroids_buffer: TrackedBuffer,
    pub(super) prim_indices_buffer: TrackedBuffer,
    pub(super) morton_codes_buffer: TrackedBuffer,
    pub(super) sorted_indices_buffer: TrackedBuffer,
    pub(super) primitive_aabbs_buffer: TrackedBuffer,
    pub(super) nodes_buffer: TrackedBuffer,
    pub(super) sort_temp_keys: TrackedBuffer,
    pub(super) sort_temp_values: TrackedBuffer,
    pub(super) sort_histogram: TrackedBuffer,
    pub(super) sort_prefix_sums: TrackedBuffer,
    pub(super) _node_flags_buffer: TrackedBuffer,
}

impl GpuBvhBuilder {
    pub(super) fn estimate_memory_usage(&self, prim_count: u32) -> Result<u64> {
        let node_count = 2 * prim_count - 1;

        // Buffer sizes in bytes
        let centroids_size = prim_count * 12; // vec3<f32>
        let morton_codes_size = prim_count * 4; // u32
        let indices_size = prim_count * 4; // u32
        let nodes_size = node_count * std::mem::size_of::<BvhNode>() as u32;
        let aabbs_size = prim_count * std::mem::size_of::<Aabb>() as u32;
        let sort_temp_size = prim_count * 8; // Temporary sorting buffers
        let histogram_size = 1024; // Sort histogram

        let total = centroids_size
            + morton_codes_size
            + indices_size
            + nodes_size
            + aabbs_size
            + sort_temp_size
            + histogram_size;

        Ok(total as u64)
    }

    pub(super) fn create_buffers(
        &self,
        prim_count: u32,
        centroids: &[[f32; 3]],
        aabbs: &[Aabb],
    ) -> Result<GpuBuffers> {

        let node_count = 2 * prim_count - 1;
        let indices: Vec<u32> = (0..prim_count).collect();

        let buffers = GpuBuffers {
            centroids_buffer: StorageBufferUsage::NO_COPY
                .initialize(&self.device, "Centroids", cast_slice(centroids))?,

            prim_indices_buffer: StorageBufferUsage::NO_COPY
                .initialize(&self.device, "Prim Indices", cast_slice(&indices))?,

            morton_codes_buffer: StorageBufferUsage::COPY_SRC_DST
                .allocate(&self.device, "Morton Codes", (prim_count * 4) as u64)?,

            sorted_indices_buffer: StorageBufferUsage::COPY_SRC_DST
                .initialize(&self.device, "Sorted Indices", cast_slice(&indices))?,

            primitive_aabbs_buffer: StorageBufferUsage::NO_COPY
                .initialize(&self.device, "Primitive AABBs", cast_slice(aabbs))?,

            nodes_buffer: StorageBufferUsage::COPY_SRC.allocate(
                &self.device,
                "BVH Nodes",
                (node_count * std::mem::size_of::<BvhNode>() as u32) as u64,
            )?,

            sort_temp_keys: StorageBufferUsage::COPY_SRC
                .allocate(&self.device, "Sort Temp Keys", (prim_count * 4) as u64)?,

            sort_temp_values: StorageBufferUsage::COPY_SRC
                .allocate(&self.device, "Sort Temp Values", (prim_count * 4) as u64)?,

            sort_histogram: StorageBufferUsage::NO_COPY
                .allocate(&self.device, "Sort Histogram", 1024)?,

            sort_prefix_sums: StorageBufferUsage::NO_COPY
                .allocate(&self.device, "Sort Prefix Sums", 1024)?,

            _node_flags_buffer: StorageBufferUsage::NO_COPY
                .allocate(&self.device, "Node Flags", (node_count * 4) as u64)?,
        };

        Ok(buffers)
    }
}
