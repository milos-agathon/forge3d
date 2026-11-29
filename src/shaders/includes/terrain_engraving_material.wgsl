fn terrain_engraving_sun_visibility(uv: vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(sun_vis_tex, 0));
    let at = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - 1);
    return textureLoad(sun_vis_tex, at, 0).r;
}

fn terrain_engraving(
    uv: vec2<f32>, uv_dx: vec2<f32>, uv_dy: vec2<f32>, light_dir: vec3<f32>,
    shadow: f32, tone: f32,
) -> vec3<f32> {
    let extent = u_terrain.spacing_h_exag.xy;
    let size = logical_height_dimensions();
    // Use five DEM samples per cell. The atlas edition calibrates its own
    // spacing in metres from the plate's physical scale.
    let span = max(size.x, size.y) / 5.0;
    let grid = extent / max(extent.x, extent.y) * span;
    let pos = uv * grid;
    let dx = uv_dx * grid;
    let dy = uv_dy * grid;
    let y_up = u32(u_terrain.camera_mode_params.x) == 2u;
    let flat_light = max(select(light_dir.z, light_dir.y, y_up), 0.001);
    let normal = terrain_reference_geometric_normal(uv);
    let downhill = select(normal.xy, normal.xz, y_up);
    let direct = max(dot(normal, light_dir), 0.0) / flat_light * shadow;
    let darkness = hachure_darkness(direct, length(downhill));
    let resolved = hachure_resolved_weight(dx, dy);
    var strokes = 0.0;
    if darkness > 0.0 && resolved > 0.0 {
        let cell = floor(pos);
        for (var j = -1; j <= 1; j += 1) {
            for (var i = -1; i <= 1; i += 1) {
                let center = hachure_center(cell + vec2(f32(i), f32(j)));
                let seed_uv = center / grid;
                if all(seed_uv >= vec2(0.0)) && all(seed_uv <= vec2(1.0)) {
                    let seed = terrain_reference_geometric_normal(seed_uv);
                    let axis = select(seed.xy, seed.xz, y_up);
                    let facing = max(dot(seed, light_dir), 0.0) / flat_light;
                    let weight = hachure_darkness(facing * shadow, length(axis));
                    let stroke = hachure_stroke(pos - center, axis, weight, dx, dy);
                    strokes += (1.0 - strokes) * stroke;
                }
            }
        }
    }
    let lit_relief = smoothstep(0.82, 1.05, direct) * smoothstep(0.12, 0.38, length(downhill));
    let lit_tone = mix(tone, 1.0, lit_relief);
    return hachure_print(vec3(0.86, 0.84, 0.80), vec3(0.020, 0.011, 0.007),
        lit_tone, darkness, strokes, resolved);
}
