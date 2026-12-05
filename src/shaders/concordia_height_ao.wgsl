// CONCORDIA samples the continuous DEM surface. G is zero for unmasked R32F
// textures, 0.5 for valid masked texels, and 1.0 for missing texels.
fn sample_height(uv: vec2<f32>) -> vec2<f32> {
    let dims = textureDimensions(height_tex, 0);
    let max_x = max(i32(dims.x) - 1, 0);
    let max_y = max(i32(dims.y) - 1, 0);
    let coordinate = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(f32(max_x), f32(max_y));
    let x0 = clamp(i32(floor(coordinate.x)), 0, max_x);
    let y0 = clamp(i32(floor(coordinate.y)), 0, max_y);
    let x1 = clamp(x0 + 1, 0, max_x);
    let y1 = clamp(y0 + 1, 0, max_y);
    let t = fract(coordinate);
    let a = textureLoad(height_tex, vec2<i32>(x0, y0), 0).rg;
    let b = textureLoad(height_tex, vec2<i32>(x1, y0), 0).rg;
    let c = textureLoad(height_tex, vec2<i32>(x0, y1), 0).rg;
    let d = textureLoad(height_tex, vec2<i32>(x1, y1), 0).rg;
    let valid = vec4<f32>(a.y, b.y, c.y, d.y) <= vec4<f32>(0.5);
    var h: f32;
    if (all(valid)) {
        h = mix(mix(a.x, b.x, t.x), mix(c.x, d.x, t.x), t.y);
    } else {
        let weights = vec4<f32>((1.0-t.x)*(1.0-t.y), t.x*(1.0-t.y), (1.0-t.x)*t.y, t.x*t.y);
        let covered = select(vec4<f32>(0.0), weights, valid);
        let support = dot(covered, vec4<f32>(1.0));
        // Match the valid-footprint rule used to draw terrain geometry.
        if (support < 0.5) { return vec2<f32>(0.0, 1.0); }
        h = dot(covered, vec4<f32>(a.x, b.x, c.x, d.x)) / support;
    }
    return vec2<f32>((h - u_ao.params1.w) * u_ao.params1.z, 0.0);
}

// At missing neighbours use the one-sided difference to the centre.
fn surface_slope(lo: vec2<f32>, hi: vec2<f32>, center: f32, coords: vec3<f32>, extent: f32) -> f32 {
    let before = lo.y <= 0.5;
    let after = hi.y <= 0.5;
    let span = (select(coords.y, coords.z, after) - select(coords.y, coords.x, before)) * extent;
    if (span <= 0.0) { return 0.0; }
    return (select(center, hi.x, after) - select(center, lo.x, before)) / span;
}

fn compute_horizon_ao(center_uv: vec2<f32>, center_height: f32) -> f32 {
    let directions = u32(u_ao.params0.x);
    let steps = u32(u_ao.params0.y);
    let world_extent = u_ao.params1.xy * u_ao.params2.zw;
    let texel = vec2<f32>(1.0) / max(u_ao.params2.zw-vec2<f32>(1.0), vec2<f32>(1.0));
    let low = max(center_uv-texel, vec2<f32>(0.0));
    let high = min(center_uv+texel, vec2<f32>(1.0));
    let dx = surface_slope(sample_height(vec2<f32>(low.x, center_uv.y)),
                           sample_height(vec2<f32>(high.x, center_uv.y)), center_height,
                           vec3<f32>(low.x, center_uv.x, high.x), world_extent.x);
    let dy = surface_slope(sample_height(vec2<f32>(center_uv.x, low.y)),
                           sample_height(vec2<f32>(center_uv.x, high.y)), center_height,
                           vec3<f32>(low.y, center_uv.y, high.y), world_extent.y);
    let normal = normalize(vec3<f32>(-dx, -dy, 1.0));
    var visibility = 0.0;
    for (var d=0u; d<directions; d++) {
        let angle = f32(d)/f32(directions)*2.0*PI;
        let direction = vec2<f32>(cos(angle), sin(angle));
        var horizon = -PI*0.5;
        for (var step=1u; step<=steps; step++) {
            let distance = u_ao.params0.z*f32(step)/f32(steps);
            let uv = center_uv+direction*distance/world_extent;
            if (any(uv<vec2<f32>(0.0)) || any(uv>vec2<f32>(1.0))) { break; }
            let tap = sample_height(uv);
            if (tap.y > 0.5) { continue; }
            horizon = max(horizon, atan2(tap.x-center_height, distance));
        }
        // Integrate max(dot(n,w),0) over the visible part of the hemisphere.
        let q = dot(normal.xy, direction);
        let lower = max(horizon, atan2(-q,normal.z));
        let integral = 0.5*normal.z*(1.0-sin(lower)*sin(lower))
            + q*(PI*0.25-0.5*lower-0.25*sin(2.0*lower));
        visibility += 2.0*integral/f32(directions);
    }
    return clamp(visibility, 0.0, 1.0);
}
