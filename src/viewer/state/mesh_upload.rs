// src/viewer/state/mesh_upload.rs
// Mesh upload helpers for the Viewer
// Extracted from mod.rs as part of the viewer refactoring

use std::path::Path;

use crate::core::resource_tracker::tracked_create_buffer_from_bytes;
use crate::viewer::{event_loop::update_ipc_stats, viewer_types::PackedVertex, Viewer};

impl Viewer {
    /// Upload mesh geometry to GPU buffers for rendering
    pub(crate) fn upload_mesh(
        &mut self,
        mesh: &crate::geometry::MeshBuffers,
    ) -> anyhow::Result<()> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            anyhow::bail!("Mesh is empty (no vertices or indices)");
        }

        // Reset transform when new mesh is loaded
        self.object_translation = glam::DVec3::ZERO;
        self.object_rotation = glam::Quat::IDENTITY;
        self.object_scale = glam::Vec3::ONE;

        // Convert MeshBuffers to PackedVertex format
        let vertex_count = mesh.positions.len();
        let mut vertices: Vec<PackedVertex> = Vec::with_capacity(vertex_count);

        for i in 0..vertex_count {
            let pos = mesh.positions[i];
            let normal = select_value!(i < mesh.normals.len() =>
                mesh.normals[i]; otherwise [0.0, 1.0, 0.0]);
            let uv = select_value!(i < mesh.uvs.len() => mesh.uvs[i]; otherwise [0.0, 0.0]);
            vertices.push(PackedVertex {
                position: pos,
                normal,
                uv,
                rough_metal: [0.5, 0.0],
            });
        }

        let vertex_data = bytemuck::cast_slice(&vertices);
        repeat_calls! {
            bind [function tracked_create_buffer_from_bytes; before (&self.device) then (?)];
            vb => ("viewer.ipc.mesh.vb", vertex_data, wgpu::BufferUsages::VERTEX),
            ib => (
                "viewer.ipc.mesh.ib",
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            ),
        };

        self.geom_vb = Some(vb);
        self.geom_ib = Some(ib);
        self.geom_index_count = mesh.indices.len() as u32;
        self.object_source_positions.clone_from(&mesh.positions);
        self.object_source_indices.clone_from(&mesh.indices);
        self.geometry.geom_bind_group = None;

        update_ipc_stats(true, vertices.len() as u32, mesh.indices.len() as u32, true);

        println!(
            "[viewer] Uploaded mesh: {} vertices, {} indices",
            vertices.len(),
            mesh.indices.len()
        );
        Ok(())
    }

    /// No-op loader until albedo textures are wired in.
    pub(crate) fn load_albedo_texture(&mut self, _path: &Path) -> anyhow::Result<()> {
        Ok(())
    }
}
