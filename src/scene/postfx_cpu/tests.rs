use super::Scene;
use crate::core::bloom::BloomConfig;
use crate::lighting::screen_space::SSRSettings;

fn pattern(width: usize, height: usize) -> Vec<u8> {
    (0..width * height * 4)
        .map(|i| (i * 73 + i / 5 * 19 + i / 13) as u8)
        .collect()
}

// Full-frame reference with separate source, bright, horizontal and vertical
// images. Clamp each original tap independently, including repeated edge taps.
fn reference_bloom(source: &[u8], width: usize, height: usize, config: BloomConfig) -> Vec<u8> {
    let threshold = config.threshold.max(0.0);
    let softness = config.softness.clamp(0.0, 1.0);
    let knee = (threshold * softness).max(1e-5);
    let strength = config.strength.clamp(0.0, 4.0) * (0.2 + 0.8 * softness);
    let radius = config.radius.round().clamp(1.0, 6.0) as i32;
    let mut bright = vec![[0.0; 3]; width * height];
    for (out, px) in bright.iter_mut().zip(source.chunks_exact(4)) {
        let rgb = [px[0], px[1], px[2]].map(|c| c as f32 / 255.0);
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let factor = if luma < threshold - knee {
            0.0
        } else if luma < threshold + knee {
            let t = ((luma - threshold + knee) / (2.0 * knee)).clamp(0.0, 1.0);
            t * t
        } else {
            1.0
        };
        if factor > 0.0 {
            *out = rgb.map(|c| c * factor);
        }
    }

    let blur = |image: &[[f32; 3]], horizontal: bool| {
        let mut result = vec![[0.0; 3]; width * height];
        for (i, dst) in result.iter_mut().enumerate() {
            let x = (i % width) as i32;
            let y = (i / width) as i32;
            let mut weight_sum = 0.0;
            for step in -radius..=radius {
                let (sx, sy) = if horizontal {
                    (x + step, y)
                } else {
                    (x, y + step)
                };
                let idx = sy.clamp(0, height as i32 - 1) as usize * width
                    + sx.clamp(0, width as i32 - 1) as usize;
                let weight = 1.0 / (1.0 + step.unsigned_abs() as f32);
                for (value, sample) in dst.iter_mut().zip(image[idx]) {
                    *value += sample * weight;
                }
                weight_sum += weight;
            }
            for value in dst {
                *value /= weight_sum;
            }
        }
        result
    };
    let blurred = blur(&blur(&bright, true), false);
    let mut result = source.to_vec();
    for (i, rgb) in blurred.iter().enumerate() {
        for (c, sample) in rgb.iter().enumerate() {
            let value = source[4 * i + c] as f32 / 255.0 + sample * strength;
            result[4 * i + c] = (value.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    result
}

#[test]
fn bloom_matches_full_frame_for_wrapped_rows_clamped_edges_and_alpha() {
    for (width, height) in [
        (0, 3),
        (7, 0),
        (1, 1),
        (17, 1),
        (1, 31),
        (2, 3),
        (9, 8),
        (11, 37),
    ] {
        let source = pattern(width, height);
        for radius in [-1.0, 1.5, 3.0, 4.0, 5.0, 6.0, 9.0, f32::NAN] {
            for (threshold, softness, strength) in [
                (0.0, 0.0, 0.15),
                (0.48, 0.37, 1.2),
                (1.5, 1.0, 4.5),
                (f32::INFINITY, 0.5, 0.7),
                (0.2, f32::NAN, 1.0),
            ] {
                let config = BloomConfig {
                    enabled: true,
                    threshold,
                    softness,
                    strength,
                    radius,
                };
                let expected = reference_bloom(&source, width, height, config);
                let mut actual = source.clone();
                Scene::apply_bloom_cpu(&mut actual, width, height, &config);
                assert_eq!(actual, expected, "{width}x{height}, {config:?}");
            }
        }
    }
}

#[test]
fn reflection_matches_immutable_source_including_odd_middle_row() {
    for (width, height) in [(0, 3), (7, 0), (1, 1), (1, 2), (9, 4), (13, 17)] {
        let source = pattern(width, height);
        for (intensity, edge_fade, roughness_fade) in [
            (0.0, 0.0, 0.0),
            (1.0, 0.1, 0.8),
            (9.0, 1.5, -0.5),
            (f32::NAN, 0.0, 0.5),
        ] {
            let settings = SSRSettings {
                intensity,
                edge_fade,
                roughness_fade,
                ..Default::default()
            };
            let mut expected = source.clone();
            for y in 0..height {
                let norm = y as f32 / height.saturating_sub(1).max(1) as f32;
                let mix = (intensity / 8.0).clamp(0.0, 1.0)
                    * 0.45
                    * norm.powf(1.0 + edge_fade.clamp(0.0, 1.0) * 2.0)
                    * (1.0 - roughness_fade.clamp(0.0, 1.0) * 0.5);
                if mix <= 0.0 {
                    continue;
                }
                for x in 0..width {
                    for (c, tint) in [0.85, 0.90, 1.0].into_iter().enumerate() {
                        let i = (y * width + x) * 4 + c;
                        let j = ((height - 1 - y) * width + x) * 4 + c;
                        let value = source[i] as f32 / 255.0 * (1.0 - mix)
                            + source[j] as f32 / 255.0 * mix * tint;
                        expected[i] = (value.clamp(0.0, 1.0) * 255.0) as u8;
                    }
                }
            }
            let mut actual = source.clone();
            Scene::apply_ssr_cpu(&mut actual, width, height, &settings);
            assert_eq!(actual, expected, "{width}x{height}, {settings:?}");
        }
    }
}
