use crate::core::gpu_types::{texture_usage, QueueUpload as _};
use super::*;
use crate::core::resource_tracker::{tracked_single_level_texture, TrackedTexture};

impl TerrainScene {
    pub(in crate::terrain::renderer) fn upload_water_surface(
        &self,
        width: u32,
        height: u32,
        params: &render_params::TerrainRenderParams,
        mask: &[f32],
    ) -> Result<(TrackedTexture, wgpu::TextureView)> {
        use crate::core::gpu_types::extent_2d;
        let optics = &params.water_optics;
        if optics.physical {
            reject_if!(for (name, shape) in [
                (
                    "height",
                    optics
                        .surface_height
                        .as_ref()
                        .map(|r| (r.len(), r[0].len())),
                ),
                (
                    "normals",
                    optics
                        .surface_normals
                        .as_ref()
                        .map(|r| (r.len(), r[0].len())),
                ),
            ]; shape.is_some_and(|s| s != (height as usize, width as usize)) =>
                    anyhow!("water {name} grid must match heightmap ({height}, {width})"));
        }
        let supplied = optics.surface_height.is_some() || optics.surface_normals.is_some();
        let (tex_width, tex_height) = (width, height);
        let mut data = Vec::<[f32; 4]>::with_capacity((tex_width * tex_height) as usize);
        for (y, x) in crate::util::grid_indices(0..tex_height as usize, 0..tex_width as usize) {
            exit_if!(mask[y * width as usize + x] == 0.0 => data.push([0.0; 4]); continue);
            let h = optics
                .surface_height
                .as_ref()
                .filter(|_| supplied)
                .map_or(0.0, |r| r[y][x]);
            let n = if let Some(rows) = optics.surface_normals.as_ref().filter(|_| supplied) {
                let n = rows[y][x];
                let length = n.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
                n.map(|v| (f64::from(v) / length) as f32)
            } else if let Some(rows) = optics.surface_height.as_ref().filter(|_| supplied) {
                let covered = |xx, yy| mask[yy * width as usize + xx] > 0.0;
                let x0 = select_value!(covered(x.saturating_sub(1), y) =>
                    x.saturating_sub(1); otherwise x);
                let x1 = select_value!(covered((x + 1).min(width as usize - 1), y) =>
                    (x + 1).min(width as usize - 1); otherwise x);
                let y0 = select_value!(covered(x, y.saturating_sub(1)) =>
                    y.saturating_sub(1); otherwise y);
                let y1 = select_value!(covered(x, (y + 1).min(height as usize - 1)) =>
                    (y + 1).min(height as usize - 1); otherwise y);
                // Match the renderer's existing minimum mesh span. Compute
                // differences in f64 so finite f32 heights do not overflow here.
                let span = f64::from(params.terrain_span.max(1e-3));
                let dx = (f64::from(rows[y][x1]) - f64::from(rows[y][x0]))
                    * f64::from(params.z_scale)
                    * f64::from(width - 1)
                    / ((x1 - x0).max(1) as f64 * span);
                let dy = (f64::from(rows[y1][x]) - f64::from(rows[y0][x]))
                    * f64::from(params.z_scale)
                    * f64::from(height - 1)
                    / ((y1 - y0).max(1) as f64 * span);
                let n = glam::DVec3::new(-dx, -dy, 1.0).normalize();
                [n.x as f32, n.y as f32, n.z as f32]
            } else {
                [0.0, 0.0, 1.0]
            };
            reject_if! {
                !(h * params.z_scale).is_finite()
                    || n.iter().any(|v| !v.is_finite())
                    || n[2] <= 0.0 => anyhow!(
                    "water surface exceeds finite world-coordinate or positive-Z normal range"
                ),
            }
            // Upper-hemisphere stereographic encoding preserves steep normals.
            // Share the existing mask binding: mask, normal.xy, raw height.
            let divisor = 1.0 + f64::from(n[2]);
            let encoded = [
                (f64::from(n[0]) / divisor) as f32,
                (f64::from(n[1]) / divisor) as f32,
            ];
            reject_if!(encoded[0] * encoded[0] + encoded[1] * encoded[1] >= 1.0 =>
                anyhow!("water normal loses positive Z at packed GPU precision"));
            data.push([mask[y * width as usize + x], encoded[0], encoded[1], h]);
        }
        let size = extent_2d(tex_width, tex_height);
        let texture = tracked_single_level_texture(
            &self.device, "terrain.water_surface", size, wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba32Float, texture_usage::SAMPLED_UPLOAD,
        )?;
        self.queue.write_image(&texture, bytemuck::cast_slice(&data), tex_width * 16, size);
        let view = texture.default_view();
        Ok((texture, view))
    }
}
