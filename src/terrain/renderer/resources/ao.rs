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
        let ao_data = coarse_ao(width as usize, height as usize, heightmap_data);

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

// Coarse AO gives a contribution to only the lower end of each
// undirected neighbour pair. Visit pairs in raster order so every
// pixel still receives its contributions in the original tap order.
fn coarse_ao(width: usize, height: usize, samples: &[f32]) -> Vec<f32> {
    const R: usize = 8;
    let distances: [[f32; R + 1]; R + 1] =
        std::array::from_fn(|dy| std::array::from_fn(|dx| ((dx * dx + dy * dy) as f32).sqrt()));
    let mut ao = vec![0.0_f32; width * height];
    // The result holds partial sums until each pixel is final. Counts only
    // need the current row and the next R rows (at most 288 taps per pixel).
    let mut counts = vec![0_u16; (R + 1) * width];
    for y in 0..height {
        let row = (y % (R + 1)) * width;
        for x in 0..width {
            let i = y * width + x;
            let center = samples[i];
            if !center.is_finite() {
                // No earlier finite sample could have added to this slot.
                ao[i] = 1.0;
                continue;
            }
            let mut sum = ao[i];
            let mut count = counts[row + x];
            counts[row + x] = 0;
            let end = (x + R + 1).min(width);
            for ny in y..(y + R + 1).min(height) {
                let start = if ny == y { x + 1 } else { x.saturating_sub(R) };
                let dist = &distances[ny - y];
                let future = (ny % (R + 1)) * width;
                for nx in start..end {
                    let j = ny * width + nx;
                    let other = samples[j];
                    if !other.is_finite() {
                        continue;
                    }
                    count += 1;
                    counts[future + nx] += 1;
                    let diff = (other - center) * 10.0;
                    if diff == 0.0 {
                        continue;
                    }
                    let angle = (diff.abs() / dist[nx.abs_diff(x)]).atan();
                    let contribution = (angle / std::f32::consts::FRAC_PI_2).min(1.0);
                    if diff > 0.0 {
                        sum += contribution;
                    } else {
                        ao[j] += contribution;
                    }
                }
            }
            ao[i] = if count == 0 {
                1.0
            } else {
                (1.0 - (sum / f32::from(count)).min(0.9)).max(0.01)
            };
        }
    }
    ao
}

#[cfg(test)]
mod tests {
    use super::coarse_ao;

    // Evaluate each output independently over the full 17 × 17 footprint.
    fn reference(w: usize, h: usize, heights: &[f32]) -> Vec<f32> {
        let mut out = vec![1.0; w * h];
        for (i, &center) in heights.iter().enumerate() {
            if !center.is_finite() {
                continue;
            }
            let (x, y) = (i % w, i / w);
            let mut sum = 0.0;
            let mut count = 0;
            for ny in y.saturating_sub(8)..(y + 9).min(h) {
                for nx in x.saturating_sub(8)..(x + 9).min(w) {
                    let neighbor = heights[ny * w + nx];
                    if (x == nx && y == ny) || !neighbor.is_finite() {
                        continue;
                    }
                    let (dx, dy) = (nx.abs_diff(x), ny.abs_diff(y));
                    let distance = ((dx * dx + dy * dy) as f32).sqrt();
                    let delta = (neighbor - center) * 10.0;
                    if delta > 0.0 {
                        let angle = (delta / distance).atan();
                        sum += (angle / std::f32::consts::FRAC_PI_2).min(1.0);
                    }
                    count += 1;
                }
            }
            if count > 0 {
                out[i] = (1.0 - (sum / count as f32).min(0.9)).max(0.01);
            }
        }
        out
    }

    #[test]
    fn coarse_ao_matches_full_kernel_including_edges_and_wrapped_rows() {
        for (w, h) in [(1, 1), (17, 1), (1, 32), (3, 5), (21, 37), (33, 24)] {
            let heights: Vec<_> = (0..w * h)
                .map(|i| match i % 31 {
                    1 => f32::NAN,
                    2 => f32::INFINITY,
                    3 => f32::NEG_INFINITY,
                    4 => f32::MAX,
                    5 => f32::MIN,
                    6..=9 => 0.0,
                    _ => ((i * 43) % 97) as f32 / 96.0,
                })
                .collect();
            for samples in [heights, vec![0.25; w * h], vec![f32::NAN; w * h]] {
                assert_eq!(
                    coarse_ao(w, h, &samples),
                    reference(w, h, &samples),
                    "{w}x{h}"
                );
            }
        }
    }
}
