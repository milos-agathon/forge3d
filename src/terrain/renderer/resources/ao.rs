use super::*;
use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _};
use sha2::{Digest, Sha256};

impl TerrainScene {
    pub fn light_debug_info(&self) -> PyResult<String> {
        let light_buffer =
            self.light_buffer
                .lock()
                .map_err(crate::core::error::runtime_context(
                    "Failed to lock light buffer",
                ))?;
        Ok(light_buffer.debug_info())
    }

    pub fn set_ao_debug_view(&mut self, view: Option<wgpu::TextureView>) {
        self.ao_debug_view = view;
    }

    pub fn compute_coarse_ao_from_heightmap(
        &mut self,
        width: u32,
        height: u32,
        heightmap_data: &[f32],
    ) -> Result<()> {
        // The optional terrain_data_revision is a probe hint. AO depends on
        // the actual samples after nodata filtering, including in-place edits.
        let height_digest: [u8; 32] =
            Sha256::digest(bytemuck::cast_slice::<f32, u8>(heightmap_data)).into();
        if self.coarse_ao.as_ref().is_some_and(|ao| {
            ao.texture.width() == width
                && ao.texture.height() == height
                && ao.height_digest == height_digest
        }) {
            return Ok(());
        }
        let mut ao_data = vec![1.0f32; (width * height) as usize];
        let sample_radius = 8i32;
        let height_scale = 10.0f32;

        for (y, x) in crate::util::grid_indices(0..height as i32, 0..width as i32) {
            let idx = (y as u32 * width + x as u32) as usize;
            let center_h = heightmap_data[idx];
            continue_if!(!center_h.is_finite());

            let mut occlusion = 0.0f32;
            let mut sample_count = 0;

            for dy in -sample_radius..=sample_radius {
                for dx in -sample_radius..=sample_radius {
                    continue_if!(dx == 0 && dy == 0);
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && nx < width as i32 && ny >= 0 && ny < height as i32 {
                        let nidx = (ny as u32 * width + nx as u32) as usize;
                        let neighbor_h = heightmap_data[nidx];
                        if !neighbor_h.is_finite() {
                            continue;
                        }
                        let dist = ((dx * dx + dy * dy) as f32).sqrt();
                        let h_diff = (neighbor_h - center_h) * height_scale;
                        if h_diff > 0.0 {
                            let angle = (h_diff / dist).atan();
                            occlusion += (angle / std::f32::consts::FRAC_PI_2).min(1.0);
                        }
                        sample_count += 1;
                    }
                }
            }

            if sample_count > 0 {
                let avg_occlusion = occlusion / sample_count as f32;
                ao_data[idx] = (1.0 - avg_occlusion.min(0.9)).max(0.01);
            }
        }

        let coarse_ao_texture = self.device.tracked_sampled_upload(
            "terrain.coarse_ao",
            [width, height],
            wgpu::TextureFormat::R32Float,
        )?;

        self.queue.write_image_2d(
            &coarse_ao_texture,
            bytemuck::cast_slice(&ao_data),
            width * 4,
            width,
            height,
        );

        let coarse_ao_view = coarse_ao_texture.default_view();
        log::info!(
            target: "terrain.ao",
            "P5: Computed coarse horizon AO from heightmap ({}x{})",
            width, height
        );

        self.coarse_ao = Some(CoarseAo {
            height_digest,
            texture: coarse_ao_texture,
            view: coarse_ao_view,
        });
        Ok(())
    }

    pub fn coarse_ao_view(&self) -> Option<&wgpu::TextureView> {
        self.coarse_ao.as_ref().map(|ao| &ao.view)
    }
}
