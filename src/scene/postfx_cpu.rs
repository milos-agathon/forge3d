use super::*;

impl Scene {
    /// Apply lightweight runtime post-fx on CPU readback so Scene-level toggles
    /// have observable output impact in offscreen renders.
    pub(super) fn apply_runtime_postfx_cpu(&self, pixels: &mut [u8]) {
        let expected = self.width as usize * self.height as usize * 4;
        return_if!(pixels.len() != expected || expected == 0);

        let width = self.width as usize;
        let height = self.height as usize;

        apply_if! {
            self.ssgi_enabled => Self::apply_ssgi_cpu(pixels, &self.ssgi_settings),
            self.ssr_enabled => Self::apply_ssr_cpu(pixels, width, height, &self.ssr_settings),
            self.bloom_enabled && self.bloom_config.enabled =>
                Self::apply_bloom_cpu(pixels, width, height, &self.bloom_config),
        }
    }

    fn apply_ssgi_cpu(pixels: &mut [u8], settings: &crate::lighting::screen_space::SSGISettings) {
        let intensity = (settings.intensity / 8.0).clamp(0.0, 1.0);
        let step_factor = (settings.ray_steps as f32 / 96.0).clamp(0.2, 1.0);
        let radius_factor = (settings.ray_radius / 16.0).clamp(0.1, 1.0);
        let ibl = settings.ibl_fallback.clamp(0.0, 1.0);
        let gi_gain = 0.24 * intensity * step_factor * radius_factor;

        for px in pixels.chunks_exact_mut(4) {
            let r = px[0] as f32 / 255.0;
            let g = px[1] as f32 / 255.0;
            let b = px[2] as f32 / 255.0;
            let luma = (r + g + b) / 3.0;
            let lift = (1.0 - luma) * gi_gain;

            let rr = (r + lift * (1.0 - 0.15 * ibl)).clamp(0.0, 1.0);
            let gg = (g + lift).clamp(0.0, 1.0);
            let bb = (b + lift * (0.9 + 0.1 * ibl)).clamp(0.0, 1.0);

            px[0] = (rr * 255.0) as u8;
            px[1] = (gg * 255.0) as u8;
            px[2] = (bb * 255.0) as u8;
        }
    }

    fn apply_ssr_cpu(
        pixels: &mut [u8],
        width: usize,
        height: usize,
        settings: &crate::lighting::screen_space::SSRSettings,
    ) {
        return_if!(width == 0 || height == 0);
        let base_mix = (settings.intensity / 8.0).clamp(0.0, 1.0) * 0.45;
        let roughness_fade = settings.roughness_fade.clamp(0.0, 1.0);
        let edge_fade = settings.edge_fade.clamp(0.0, 1.0);
        let h1 = height.saturating_sub(1).max(1) as f32;
        let mix_at = |y: usize| {
            let edge_weight = (y as f32 / h1).powf(1.0 + edge_fade * 2.0);
            base_mix * edge_weight * (1.0 - roughness_fade * 0.5)
        };
        let blend = |original: u8, reflected: u8, mix: f32, tint: f32| {
            if mix <= 0.0 {
                return original;
            }
            let a = original as f32 / 255.0;
            let b = reflected as f32 / 255.0;
            ((a * (1.0 - mix) + b * mix * tint).clamp(0.0, 1.0) * 255.0) as u8
        };

        // Read both originals before writing either side. An odd middle row
        // mirrors itself, but still needs the reflection tint.
        const TINT: [f32; 3] = [0.85, 0.90, 1.0];
        let mut rows = pixels.chunks_exact_mut(width * 4).enumerate();
        while let Some((y, row)) = rows.next() {
            let mix = mix_at(y);
            if let Some((mirror_y, other)) = rows.next_back() {
                let mirror_mix = mix_at(mirror_y);
                continue_if!(mix <= 0.0 && mirror_mix <= 0.0);
                for (p, q) in row.chunks_exact_mut(4).zip(other.chunks_exact_mut(4)) {
                    for (i, tint) in TINT.into_iter().enumerate() {
                        let a = p[i];
                        let b = q[i];
                        p[i] = blend(a, b, mix, tint);
                        q[i] = blend(b, a, mirror_mix, tint);
                    }
                }
            } else {
                for px in row.chunks_exact_mut(4) {
                    for (i, tint) in TINT.into_iter().enumerate() {
                        px[i] = blend(px[i], px[i], mix, tint);
                    }
                }
            }
        }
    }

    fn apply_bloom_cpu(
        pixels: &mut [u8],
        width: usize,
        height: usize,
        config: &crate::core::bloom::BloomConfig,
    ) {
        return_if!(width == 0 || height == 0);

        let threshold = config.threshold.max(0.0);
        let softness = config.softness.clamp(0.0, 1.0);
        let knee = (threshold * softness).max(1e-5);
        let strength = config.strength.clamp(0.0, 4.0) * (0.2 + 0.8 * softness);
        let radius = config.radius.round().clamp(1.0, 6.0) as usize;
        let weights: Vec<f32> = (0..=2 * radius)
            .map(|tap| 1.0 / (1.0 + tap.abs_diff(radius) as f32))
            .collect();
        let weight_sum: f32 = weights.iter().sum();

        // A source row can be overwritten once its horizontal result is in
        // the ring. Keep exactly the rows used by the current vertical pass.
        let rows = height.min(weights.len());
        let mut horizontal = vec![[0.0; 3]; width * rows];
        let mut scratch = vec![[0.0; 3]; width + 2 * radius];
        let stride = width * 4;
        let mut next = 0;
        for y in 0..height {
            while next <= (y + radius).min(height - 1) {
                let source = &pixels[next * stride..(next + 1) * stride];
                for (dst, px) in scratch[radius..].iter_mut().zip(source.chunks_exact(4)) {
                    *dst = bright_rgb(px, threshold, knee);
                }
                let first = scratch[radius];
                let last = scratch[radius + width - 1];
                scratch[..radius].fill(first);
                scratch[radius + width..].fill(last);

                let slot = (next % rows) * width;
                let row = &mut horizontal[slot..slot + width];
                row.fill([0.0; 3]);
                for (tap, &weight) in weights.iter().enumerate() {
                    add_weighted_row(row, &scratch[tap..tap + width], weight);
                }
                for rgb in row {
                    for channel in rgb {
                        *channel /= weight_sum;
                    }
                }
                next += 1;
            }

            // Reuse the extraction row for the vertical sum. Accumulate taps
            // in the same order and divide after each pass to preserve bytes.
            let sum = &mut scratch[..width];
            sum.fill([0.0; 3]);
            for (tap, &weight) in weights.iter().enumerate() {
                let sy = (y + tap).saturating_sub(radius).min(height - 1);
                let slot = (sy % rows) * width;
                add_weighted_row(sum, &horizontal[slot..slot + width], weight);
            }
            let output = &mut pixels[y * stride..(y + 1) * stride];
            for (px, rgb) in output.chunks_exact_mut(4).zip(sum) {
                for (channel, &blur) in px.iter_mut().zip(rgb.iter()) {
                    let value = *channel as f32 / 255.0 + blur / weight_sum * strength;
                    *channel = (value.clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
    }
}

fn bright_rgb(px: &[u8], threshold: f32, knee: f32) -> [f32; 3] {
    let r = px[0] as f32 / 255.0;
    let g = px[1] as f32 / 255.0;
    let b = px[2] as f32 / 255.0;
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let factor = if luma < threshold - knee {
        0.0
    } else if luma < threshold + knee {
        let t = ((luma - threshold + knee) / (2.0 * knee)).clamp(0.0, 1.0);
        t * t
    } else {
        1.0
    };
    if factor > 0.0 {
        [r * factor, g * factor, b * factor]
    } else {
        [0.0; 3]
    }
}

fn add_weighted_row(dst: &mut [[f32; 3]], src: &[[f32; 3]], weight: f32) {
    for (out, sample) in dst.iter_mut().zip(src) {
        for i in 0..3 {
            out[i] += sample[i] * weight;
        }
    }
}

#[cfg(test)]
mod tests;
