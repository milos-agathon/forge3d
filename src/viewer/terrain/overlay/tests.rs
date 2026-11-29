use super::*;

fn approx_eq(a: f32, b: f32) {
    assert!((a - b).abs() <= 1e-6, "expected {b}, got {a}");
}

#[test]
fn test_overlay_layer_default() {
    let layer = OverlayLayer::default();
    assert!(layer.name.is_empty());
    assert_eq!(layer.opacity, 1.0);
    assert!(layer.visible);
    assert_eq!(layer.z_order, 0);
    assert_eq!(layer.blend_mode, BlendMode::Normal);
}

#[test]
fn test_bilinear_sampling_round_trips_texel_centers() {
    let rgba = [
        10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
    ];

    let top_left = super::sampling::sample_bilinear(&rgba, 2, 2, 0.25, 0.25, 1.0);
    approx_eq(top_left[0], 10.0 / 255.0);
    approx_eq(top_left[1], 20.0 / 255.0);
    approx_eq(top_left[2], 30.0 / 255.0);
    approx_eq(top_left[3], 1.0);

    let bottom_right = super::sampling::sample_bilinear(&rgba, 2, 2, 0.75, 0.75, 1.0);
    approx_eq(bottom_right[0], 100.0 / 255.0);
    approx_eq(bottom_right[1], 110.0 / 255.0);
    approx_eq(bottom_right[2], 120.0 / 255.0);
    approx_eq(bottom_right[3], 1.0);
}

#[test]
fn premultiplied_drape_interpolation_keeps_coverage_and_discards_hidden_rgb() {
    use super::sampling::sample_bilinear_premultiplied;
    use crate::core::color_composite::LinearPremultiplied;

    let rgba = [255, 255, 255, 255, 193, 10, 76, 0];
    let black = LinearPremultiplied([0.0, 0.0, 0.0, 1.0]);
    let white = LinearPremultiplied([1.0; 4]);
    let edge = [0.25, 0.375, 0.5, 0.625, 0.75].map(|u| {
        let layer = sample_bilinear_premultiplied(&rgba, 2, 1, u, 0.5, 1.0);
        assert_eq!(layer.over(white).0, [1.0; 4]);
        layer.over(black).0[0]
    });
    assert_eq!(edge, [1.0, 0.75, 0.5, 0.25, 0.0]);
    let midpoint = 1.055 * edge[2].powf(1.0 / 2.4) - 0.055;
    assert_eq!((midpoint * 255.0).round(), 188.0);
}

#[test]
fn premultiplied_drape_source_over_is_associative_before_half_float_upload() {
    use super::sampling::sample_bilinear_premultiplied;
    use crate::core::color_composite::LinearPremultiplied;
    let mut random = 65_u32;
    let dimensions = (31, 23);
    let mut bytes = vec![0; 4 * usize::try_from(dimensions.0 * dimensions.1).unwrap()];
    let mut worst_error = 0.0_f32;
    for y in 0..dimensions.1 {
        for x in 0..dimensions.0 {
            let inputs: [LinearPremultiplied; 3] = std::array::from_fn(|_| {
                for byte in &mut bytes {
                    random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *byte = (random >> 24) as u8;
                }
                sample_bilinear_premultiplied(
                    &bytes,
                    dimensions.0,
                    dimensions.1,
                    (x as f32 + 0.5) / dimensions.0 as f32,
                    (y as f32 + 0.5) / dimensions.1 as f32,
                    1.0,
                )
            });
            let [a, b, c] = inputs;
            for (left, right) in a.over(b.over(c)).0.into_iter().zip(a.over(b).over(c).0) {
                worst_error = worst_error.max((left - right).abs());
            }
        }
    }
    // Subtraction, product and sum each contribute at most u. Propagating
    // the inner error through RGB and coverage gives 6u and 9u respectively.
    let bound = 15.0 * f32::EPSILON / 2.0;
    println!("viewer maximum grouping error {worst_error:e}, bound {bound:e}");
    assert!(worst_error <= bound);
}
