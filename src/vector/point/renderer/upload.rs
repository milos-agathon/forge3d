use super::*;
use crate::core::resource_tracker::tracked_create_buffer_from_bytes;
use glam::Vec2;

impl PointRenderer {
    pub fn pack_points(&self, points: &[PointDef]) -> Result<Vec<PointInstance>, RenderError> {
        super::super::instance::pack_points(points)
    }

    pub fn upload_points(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[PointInstance],
    ) -> Result<(), RenderError> {
        return_if!(instances.is_empty() => Ok(()));

        if instances.len() > self.instance_capacity {
            let new_capacity = (instances.len() * 2).max(1024);
            let mut initialized = vec![instances[0]; new_capacity];
            initialized[..instances.len()].copy_from_slice(instances);
            self.instance_buffer = Some(tracked_create_buffer_from_bytes(
                device,
                "vf.Vector.Point.InstanceBuffer",
                bytemuck::cast_slice(&initialized),
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            )?);
            self.instance_capacity = new_capacity;
        } else if let Some(instance_buffer) = &self.instance_buffer {
            queue.write_buffer(instance_buffer, 0, bytemuck::cast_slice(instances));
        }

        Ok(())
    }
}

pub fn cluster_points(points: &[Vec2], cluster_radius: f32) -> Vec<(Vec2, u32)> {
    return_if!(points.is_empty() => Vec::new());

    let mut clusters = Vec::new();
    let mut used = vec![false; points.len()];

    for (i, &point) in points.iter().enumerate() {
        continue_if!(used[i]);

        let mut cluster_center = point;
        let mut cluster_count = 1;
        used[i] = true;

        for (j, &other_point) in points.iter().enumerate().skip(i + 1) {
            continue_if!(used[j]);

            if (other_point - point).length() <= cluster_radius {
                cluster_center = (cluster_center * cluster_count as f32 + other_point)
                    / (cluster_count + 1) as f32;
                cluster_count += 1;
                used[j] = true;
            }
        }

        clusters.push((cluster_center, cluster_count));
    }

    clusters
}
