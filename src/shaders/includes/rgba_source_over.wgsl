// Working format is linear RGB premultiplied by linear alpha. Renderers
// provide rgba_scale_backdrop so deterministic paths can pin the product.
fn rgba_over(source: vec4<f32>, destination: vec4<f32>) -> vec4<f32> {
    return source + rgba_scale_backdrop(destination, 1.0 - source.a);
}
