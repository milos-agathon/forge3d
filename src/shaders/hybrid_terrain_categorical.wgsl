// Added only to the categorical variant of the traced terrain reference kernel.
@group(2) @binding(17) var terrain_class_tex: texture_2d<u32>;
@group(2) @binding(18) var terrain_class_palette: texture_2d<f32>;
@group(3) @binding(8) var terrain_class_output: texture_storage_2d<r32uint, write>;

struct TracedTerrainClass {
    id: u32,
    linear_rgb: vec3<f32>,
};

// Project a neighboring primary ray onto the tangent plane at the center
// hit. This measures a perspective pixel in source texels at oblique views
// and with an off-axis or tiled camera.
fn terrain_class_footprint(ray: CameraRay, hit: HybridHitResult) -> f32 {
    let denominator = det_dot3(ray.direction, hit.normal);
    let raster_span = f32(max(terrain.dims.x, terrain.dims.y));
    if denominator == 0.0 {
        return raster_span;
    }
    let distance = det_div(det_dot3(hit.point - ray.origin, hit.normal), denominator);
    if distance < 0.0 {
        return raster_span;
    }
    let delta = (ray.origin - hit.point) + det_barrier3(distance * ray.direction);
    return min(raster_span, det_length2(det_div2(delta.xz, terrain.origin_spacing.zw)));
}

fn terrain_class_parallel_offset(offset: vec3<f32>, direction: vec3<f32>, normal: vec3<f32>, denominator: f32) -> f32 {
    let distance = det_dot3(offset, normal) / denominator;
    let delta = offset - det_barrier3(direction * distance);
    let texels = delta.xz / terrain.origin_spacing.zw;
    return det_dot2(texels, texels);
}

fn terrain_class_ortho_footprint(normal: vec3<f32>) -> f32 {
    let direction = uniforms.cam_forward;
    let denominator = det_dot3(direction, normal);
    let raster_span = f32(max(terrain.dims.x, terrain.dims.y));
    if denominator == 0.0 {
        return raster_span;
    }
    // The full sensor's height determines both pixel steps. Derive them
    // directly so subtracting two rounded ray origins cannot change the mip.
    let pitch = (2.0 * uniforms.ortho_half_height) / f32(uniforms.full_height);
    let footprint_x2 = terrain_class_parallel_offset(uniforms.cam_right * pitch, direction, normal, denominator);
    let footprint_y2 = terrain_class_parallel_offset(uniforms.cam_up * pitch, direction, normal, denominator);
    return min(raster_span, sqrt(max(footprint_x2, footprint_y2)));
}

fn terrain_class_for_hit(pixel: vec2<u32>, hit: HybridHitResult) -> TracedTerrainClass {
    if hit.hit == 0u || hit.hit_type != 3u {
        return TracedTerrainClass(0u, vec3<f32>(0.0));
    }
    var footprint: f32;
    if uniforms.camera_flags != 0u && uniforms.camera_model == 1u {
        footprint = terrain_class_ortho_footprint(hit.normal);
    } else {
        let footprint_x = terrain_class_footprint(generate_camera_ray(pixel, vec2<f32>(1.0, 0.0)), hit);
        let footprint_y = terrain_class_footprint(generate_camera_ray(pixel, vec2<f32>(0.0, 1.0)), hit);
        footprint = max(footprint_x, footprint_y);
    }
    let mip = min(firstLeadingBit(u32(max(1.0, footprint))), textureNumLevels(terrain_class_tex) - 1u);
    let position = det_div2(hit.point.xz - terrain.origin_spacing.xy, terrain.origin_spacing.zw) + vec2<f32>(0.5);
    let cell = vec2<u32>(clamp(position, vec2<f32>(0.0), vec2<f32>(terrain.dims.xy - vec2<u32>(1u))));
    let id = textureLoad(terrain_class_tex, vec2<i32>(cell >> vec2<u32>(mip)), i32(mip)).r;
    let palette_width = textureDimensions(terrain_class_palette).x;
    let rgba = textureLoad(terrain_class_palette, vec2<i32>(i32(id % palette_width), i32(id / palette_width)), 0);
    if rgba.a < 1.0 {
        return TracedTerrainClass(0u, vec3<f32>(0.0));
    }
    return TracedTerrainClass(id, rgba.rgb);
}

fn terrain_class_display(rgb: vec3<f32>) -> vec3<f32> {
    let display = det_barrier3(1.055 * det_pow3(rgb, vec3<f32>(1.0 / 2.4))) - 0.055;
    return select(12.92 * rgb, display, rgb > vec3<f32>(0.0031308));
}
