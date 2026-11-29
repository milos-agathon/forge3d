// Work in premultiplied linear RGBA. Only the publication entry point
// rounds the completed stack to RGBA8.
@group(0) @binding(0) var base: texture_2d<f32>;
@group(0) @binding(1) var layer: texture_2d<f32>;
struct FadeParams {
    opacity: f32,
    width: u32,
    height: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> fade: FadeParams;
@group(0) @binding(3) var accumulation: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var output_image: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= fade.width || gid.y >= fade.height { return; }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let result = rgba_over(textureLoad(layer, coord, 0) * fade.opacity, textureLoad(base, coord, 0));
    textureStore(accumulation, coord, clamp(result, vec4<f32>(0.0), vec4<f32>(1.0)));
}

@compute @workgroup_size(8, 8, 1)
fn publish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= fade.width || gid.y >= fade.height { return; }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    // The tonemapper's rgba8unorm texture is also a storage image, so on
    // Vulkan it cannot be sampled through an sRGB-format view.
    let display = textureLoad(base, coord, 0);
    let rgb = select(pow((display.rgb + 0.055) / 1.055, vec3<f32>(2.4)),
                     display.rgb / 12.92, display.rgb <= vec3<f32>(0.04045));
    let result = rgba_over(textureLoad(layer, coord, 0), vec4<f32>(rgb, display.a));
    let encoded = vec4<f32>(rgba_encode_srgb(result.rgb), result.a);
    let normalized = clamp(encoded, vec4<f32>(0.0), vec4<f32>(1.0));
    // Choose the UNORM code before storage so half-coverage ties round up.
    let rounded = floor(normalized * 255.0 + vec4<f32>(0.5)) / 255.0;
    textureStore(output_image, coord, min(rounded, vec4<f32>(1.0)));
}
