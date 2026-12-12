use crate::core::{error::error_string, gpu_types::{DeviceSetup as _, labeled_encoder}};
use super::{buffers::{pack_tessellations, PolygonBuffers}, types::GpuExtrusionOutput};
use crate::core::resource_tracker::{
    tracked_readback_buffer, StorageBufferUsage,
};
use crate::vector::extrusion::{tessellate_polygon, TessellatedPolygon};
use glam::Vec2;

pub struct GpuExtrusion {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuExtrusion {
    pub fn new(device: &wgpu::Device) -> Self {
        use crate::core::gpu_types::layout;
        let shader_module = device.registered_shader(
            "vf.Vector.Extrusion.Shader", include_str!("../../shaders/extrusion.wgsl"),
        );

        let bind_group_layout = device.bind_group_layout("vf.Vector.Extrusion.BindGroupLayout", &[
            // Metadata
            layout::compute::storage(0, true),
            // Base vertices
            layout::compute::storage(1, true),
            // Base indices
            layout::compute::storage(2, true),
            // Ring vertices + UVs
            layout::compute::storage(3, true),
            // Output positions
            layout::compute::storage(4, false),
            // Output indices
            layout::compute::storage(5, false),
            // Output normals
            layout::compute::storage(6, false),
            // Output UVs
            layout::compute::storage(7, false),
            // Uniform height parameter
            layout::compute::uniform(8),
        ]);

        let pipeline_layout =
            device.layout_for("vf.Vector.Extrusion.PipelineLayout", &bind_group_layout);

        let pipeline = device.compute_entry(
            "vf.Vector.Extrusion.Pipeline",
            &pipeline_layout,
            &shader_module,
            "main",
        );

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    pub fn extrude(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        polygons: &[Vec<Vec2>],
        height: f32,
    ) -> Result<GpuExtrusionOutput, String> {
        use crate::core::gpu_types::descriptor;
        reject_if!(polygons.is_empty() => "no polygons provided".to_string());

        let tessellated: Vec<TessellatedPolygon> = crate::util::map_collect::<_, _, Result<_, _>>(
            polygons.iter().enumerate(),
            |(idx, polygon)| {
                tessellate_polygon(polygon).ok_or_else(|| {
                    format!("polygon {idx} failed tessellation (need >=3 valid vertices)")
                })
            },
        )?;

        reject_if!(tessellated.is_empty() => "no valid polygons to extrude".to_string());

        let packed = pack_tessellations(&tessellated)?;
        let PolygonBuffers {
            metas,
            base_vertices,
            base_indices,
            ring_vertices,
            vertex_count,
            index_count,
        } = packed;

        reject_if!(vertex_count == 0 || index_count == 0 =>
            "tessellated polygon produced empty mesh".to_string());

        let meta_buffer = StorageBufferUsage::NO_COPY
            .initialize(device, "vf.Vector.Extrusion.Meta", bytemuck::cast_slice(&metas))
            .map_err(error_string)?;

        let base_vertex_buffer = StorageBufferUsage::NO_COPY.initialize(
            device,
            "vf.Vector.Extrusion.BaseVertices",
            bytemuck::cast_slice(&base_vertices),
        ).map_err(error_string)?;

        let base_index_buffer = StorageBufferUsage::NO_COPY.initialize(
            device,
            "vf.Vector.Extrusion.BaseIndices",
            bytemuck::cast_slice(&base_indices),
        ).map_err(error_string)?;

        let ring_vertex_buffer = StorageBufferUsage::NO_COPY.initialize(
            device,
            "vf.Vector.Extrusion.RingVertices",
            bytemuck::cast_slice(&ring_vertices),
        ).map_err(error_string)?;

        let positions_size = (vertex_count as u64) * 16;
        let indices_size = (index_count as u64) * 4;
        let normals_size = (vertex_count as u64) * 16;
        let uvs_size = (vertex_count as u64) * 8;

        let positions_storage = StorageBufferUsage::COPY_SRC
            .allocate(device, "vf.Vector.Extrusion.Output.Positions", positions_size)
            .map_err(error_string)?;

        let indices_storage = StorageBufferUsage::COPY_SRC
            .allocate(device, "vf.Vector.Extrusion.Output.Indices", indices_size)
            .map_err(error_string)?;

        let normals_storage = StorageBufferUsage::COPY_SRC
            .allocate(device, "vf.Vector.Extrusion.Output.Normals", normals_size)
            .map_err(error_string)?;

        let uvs_storage = StorageBufferUsage::COPY_SRC
            .allocate(device, "vf.Vector.Extrusion.Output.UVs", uvs_size).map_err(error_string)?;

        // Readback requires a dedicated COPY_DST | MAP_READ staging buffer on current wgpu.
        repeat_calls! {
            bind [function tracked_readback_buffer; then (.map_err(|e| e.to_string())?)];
            positions_buffer => (device, "vf.Vector.Extrusion.Readback.Positions", positions_size),
            indices_buffer => (device, "vf.Vector.Extrusion.Readback.Indices", indices_size),
            normals_buffer => (device, "vf.Vector.Extrusion.Readback.Normals", normals_size),
            uvs_buffer => (device, "vf.Vector.Extrusion.Readback.UVs", uvs_size),
        };

        let height_buffer = device.tracked_uniform("vf.Vector.Extrusion.Height", &[height])
            .map_err(error_string)?;

        let bind_group = device.bind_buffers(
            "vf.Vector.Extrusion.BindGroup", &self.bind_group_layout,
            [
                (0, &meta_buffer),
                (1, &base_vertex_buffer),
                (2, &base_index_buffer),
                (3, &ring_vertex_buffer),
                (4, &positions_storage),
                (5, &indices_storage),
                (6, &normals_storage),
                (7, &uvs_storage),
                (8, &height_buffer),
            ],
        );

        let mut encoder = labeled_encoder(device, "vf.Vector.Extrusion.Encoder");

        {
            let mut compute_pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("vf.Vector.Extrusion.Pass"));
            compute_pass.set_pipeline(&self.pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            let workgroup_count = ((metas.len() as u32) + 63) / 64;
            compute_pass.dispatch_workgroups(workgroup_count.max(1), 1, 1);
        }

        encoder.copy_buffer_to_buffer(&positions_storage, 0, &positions_buffer, 0, positions_size);
        encoder.copy_buffer_to_buffer(&indices_storage, 0, &indices_buffer, 0, indices_size);
        encoder.copy_buffer_to_buffer(&normals_storage, 0, &normals_buffer, 0, normals_size);
        encoder.copy_buffer_to_buffer(&uvs_storage, 0, &uvs_buffer, 0, uvs_size);

        queue.submit(Some(encoder.finish()));

        Ok(GpuExtrusionOutput {
            positions: positions_buffer,
            indices: indices_buffer,
            normals: normals_buffer,
            uvs: uvs_buffer,
            vertex_count,
            index_count,
        })
    }
}
