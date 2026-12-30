// Fullscreen blit shader for terrain normal AOV resolves.

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(source_tex, source_sampler, input.uv);
    let len_sq = dot(sampled.xyz, sampled.xyz);
    if (len_sq <= 1e-8) {
        return sampled;
    }
    return vec4<f32>(normalize(sampled.xyz), sampled.w);
}
