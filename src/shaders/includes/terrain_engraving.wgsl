// Shared by the terrain material and the atlas plate. Coordinates and pixel
// gradients are in lattice cells, with the same scale on both horizontal axes.
fn hachure_hash(value: u32) -> f32 {
    var bits = value;
    bits = (bits ^ (bits >> 16u)) * 0x7feb352du;
    bits = (bits ^ (bits >> 15u)) * 0x846ca68bu;
    bits = bits ^ (bits >> 16u);
    return f32(bits & 0x00ffffffu) / 16777216.0;
}

fn hachure_center(cell: vec2<f32>) -> vec2<f32> {
    let id = bitcast<u32>(i32(cell.x)) * 0x9e3779b9u ^ bitcast<u32>(i32(cell.y));
    return cell + vec2<f32>(0.2) + 0.6 * vec2<f32>(hachure_hash(id), hachure_hash(id ^ 0x68bc21ebu));
}

fn hachure_darkness(direct: f32, slope: f32) -> f32 {
    return (1.0 - smoothstep(0.16, 0.84, direct)) * smoothstep(0.08, 0.42, slope);
}

fn hachure_interval(distance: f32, half_width: f32, radius: f32) -> f32 {
    let support = max(radius, 0.0001);
    let low = max(distance - support, -half_width);
    let high = min(distance + support, half_width);
    return max(high - low, 0.0) / (2.0 * support);
}

fn hachure_stroke(
    delta: vec2<f32>, downhill: vec2<f32>, darkness: f32,
    ddx: vec2<f32>, ddy: vec2<f32>,
) -> f32 {
    let axis = downhill / max(length(downhill), 0.0001);
    let across = vec2<f32>(-axis.y, axis.x);
    // The upslope end is broad, and the tip narrows in the downhill direction.
    let half_length = mix(0.46, 0.73, darkness);
    let along = dot(delta, axis);
    let taper = mix(1.0, 0.30, smoothstep(-0.28, half_length, along));
    let half_width = mix(0.025, 0.13, darkness) * taper;
    let along_radius = 0.5 * (abs(dot(ddx, axis)) + abs(dot(ddy, axis)));
    let across_radius = 0.5 * (abs(dot(ddx, across)) + abs(dot(ddy, across)));
    // Keep each contribution within the nine-cell gather even near the
    // minification transition, so crossing a cell boundary cannot pop ink.
    let support = 1.0 - smoothstep(1.0, 1.2, max(abs(delta.x), abs(delta.y)));
    return support * darkness * hachure_interval(along, half_length, along_radius)
        * hachure_interval(dot(delta, across), half_width, across_radius);
}

fn hachure_resolved_weight(ddx: vec2<f32>, ddy: vec2<f32>) -> f32 {
    // Transition to the mean ink coverage once a pixel spans most of a cell.
    return 1.0 - smoothstep(0.35, 0.85, max(length(ddx), length(ddy)));
}

fn hachure_print(
    paper: vec3<f32>, ink: vec3<f32>, tone: f32, darkness: f32,
    strokes: f32, resolved: f32,
) -> vec3<f32> {
    let mean_ink = darkness * mix(0.025, 0.21, darkness);
    let line_ink = mix(mean_ink, strokes, resolved) * darkness;
    let wash = 0.38 * (1.0 - clamp(tone, 0.0, 1.0));
    return mix(paper, ink, wash + (1.0 - wash) * line_ink);
}
