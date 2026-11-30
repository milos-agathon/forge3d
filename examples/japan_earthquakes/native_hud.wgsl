@group(0) @binding(0) var glyphs: texture_2d<f32>;
@group(0) @binding(1) var glyph_sampler: sampler;

struct LabelVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}
@vertex
fn label_vs(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>, @location(2) color: vec4<f32>) -> LabelVertex {
    return LabelVertex(vec4(p,0.,1.),uv,color);
}
struct HudTargets {
    @location(0) color: vec4<f32>,
    @location(1) pick: u32,
}
@fragment
fn label_fs(in: LabelVertex) -> HudTargets {
    let ink = pow((in.color.rgb + 0.055)/1.055,vec3(2.4));
    let alpha = in.color.a * textureSample(glyphs,glyph_sampler,in.uv).r;
    if alpha < 1.0/255.0 { discard; }
    return HudTargets(vec4(ink,alpha),0u);
}
