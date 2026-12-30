// Fullscreen blit shader to resolve render_scale outputs
// Exists to resample offscreen terrain renders back to the requested viewport

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(source_tex, source_sampler, input.uv);
}
