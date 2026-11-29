fn rgba_scale_backdrop(destination: vec4<f32>, weight: f32) -> vec4<f32> {
    return destination * weight;
}

fn rgba_straight_rgb(layer: vec4<f32>) -> vec3<f32> {
    if layer.a > 0.0 {
        return layer.rgb / layer.a;
    }
    return vec3<f32>(0.0);
}

fn rgba_over_opaque(straight_source: vec3<f32>, alpha: f32, destination: vec3<f32>) -> vec3<f32> {
    return rgba_over(vec4<f32>(straight_source * alpha, alpha), vec4<f32>(destination, 1.0)).rgb;
}

// Both inputs are already composited snapshots. Opacity scales the source's
// contribution to over(L, B), equivalently its difference from B.
fn rgba_fade_composited(below: vec4<f32>, above: vec4<f32>, opacity: f32) -> vec4<f32> {
    return below + opacity * (above - below);
}

fn rgba_encode_srgb(rgb: vec3<f32>) -> vec3<f32> {
    let value = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(value, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * value,
                  value <= vec3<f32>(0.0031308));
}
