// Loaded with overlays.wgsl and includes/rgba_composite.wgsl. Input texels
// and fragment output are linear premultiplied RGBA. The render target uses
// a matching premultiplied blend state on an sRGB attachment view.
@fragment
fn fs_overlay_linear(in: VsOut) -> @location(0) vec4<f32> {
    let overlay_uv = U.overlay_uv.xy + in.uv * U.overlay_uv.zw;
    let sample = textureSample(overlay_tex, overlay_samp, overlay_uv);
    var layer = vec4<f32>(0.0);
    if U.overlay_params.x > 0.5 && !is_occluded_by_terrain(in.uv, 0.5) {
        layer = sample;
        if U.halo_params.x > 0.5 {
            let texel_step = U.halo_params.y / vec2<f32>(textureDimensions(overlay_tex));
            var cover = 0.0;
            for (var y = -1; y <= 1; y += 1) {
                for (var x = -1; x <= 1; x += 1) {
                    cover = max(cover, textureSampleLevel(overlay_tex, overlay_samp,
                        overlay_uv + vec2<f32>(f32(x), f32(y)) * texel_step, 0.0).a);
                }
            }
            let alpha = max(0.0, cover - sample.a) * U.halo_color.a;
            layer = rgba_over(layer, vec4<f32>(U.halo_color.rgb * alpha, alpha));
        }
        layer *= clamp(U.overlay_params.y, 0.0, 1.0);
    }

    let surface = overlay_height(in.uv);
    if U.overlay_params.z > 0.5 && surface.y >= 0.5 {
        let alpha = clamp(U.overlay_params.w, 0.0, 1.0);
        layer = rgba_over(layer, vec4<f32>(ramp_color(clamp(surface.x, 0.0, 1.0)) * alpha, alpha));
    }
    let phase = surface.x / max(1e-6, U.contour_params.y);
    let aa = fwidth(phase) * max(1.0, U.contour_params.z);
    if U.contour_params.x > 0.5 && surface.y >= 0.5 {
        let d = abs(phase - floor(phase + 0.5));
        let coverage = 1.0 - smoothstep(0.0, aa, d);
        let alpha = coverage * clamp(U.contour_color.a, 0.0, 1.0);
        layer = rgba_over(vec4<f32>(U.contour_color.rgb * alpha, alpha), layer);
    }
    return layer;
}
