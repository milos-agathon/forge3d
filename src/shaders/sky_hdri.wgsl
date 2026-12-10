// src/shaders/sky_hdri.wgsl
// HDRI sky: the scene's environment map drawn as the visible background
// Exists so the backdrop and the image-based lighting come from one HDR, one orientation
// RELEVANT FILES: src/terrain/renderer/atmosphere.rs, src/shaders/ibl_equirect.wgsl, src/shaders/terrain_pbr_pom.wgsl
//
// Kept apart from `sky.wgsl` so the analytic models' sources, hashes and
// golden frames are untouched; this pipeline only runs for sky model 4.
//
// Orientation: a camera ray in the terrain geometry frame is mapped by
// `world_to_env` (the terrain shader's `terrain_to_env` followed by the IBL's
// `rotate_y`, composed on the CPU) into the environment frame (+X east, +Y up,
// +Z south). The equirect lookup is `ibl_equirect.wgsl`'s
// `direction_to_equirect`, so a background pixel shows exactly the radiance
// the IBL cube holds for that direction. Exposure is the sky's own
// `sky_exposure`; the IBL intensity never reaches this pass.

struct SkyParams {
    sun_direction_turbidity: vec4<f32>,
    ground_albedo_sun_size_sun_intensity_exposure: vec4<f32>,
    model_pad: vec4<u32>,
    hosek_coeffs_a_d: array<vec4<f32>, 3>,
    hosek_coeffs_e_h: array<vec4<f32>, 3>,
    hosek_coeff_i: vec4<f32>,
    hosek_radiance: vec4<f32>,
}

struct CameraUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    eye_position: vec3<f32>,
    _pad0: f32,
}

/// Rows of the 3x3 terrain-geometry -> environment rotation (w unused).
struct HdriSkyUniforms {
    world_to_env_row0: vec4<f32>,
    world_to_env_row1: vec4<f32>,
    world_to_env_row2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> sky_params: SkyParams;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba16float, write>;
@group(1) @binding(0) var<uniform> camera: CameraUniforms;
@group(2) @binding(0) var environment_texture: texture_2d<f32>;
@group(2) @binding(1) var environment_sampler: sampler;
@group(2) @binding(2) var<uniform> hdri: HdriSkyUniforms;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

fn hdri_exposure() -> f32 {
    return sky_params.ground_albedo_sun_size_sun_intensity_exposure.w;
}

/// Environment-frame direction for one output pixel.
///
/// The ordinary pass reconstructs the camera ray exactly as `sky.wgsl` does
/// and rotates it into the environment frame. The directional (media radiance
/// provider) pass enumerates the same latitude/longitude grid `sky.wgsl`
/// uses, whose directions are already environment-frame directions.
fn hdri_env_direction(pixel: vec2<u32>, dims: vec2<u32>) -> vec3<f32> {
    let uv = det_div2(vec2<f32>(pixel) + 0.5, vec2<f32>(dims));
    if (sky_params.model_pad.y != 0u) {
        let phi = det_barrier((uv.x - 0.5) * 2.0) * PI;
        let theta = uv.y * PI;
        return det_normalize3(vec3<f32>(det_cos(phi) * det_sin(theta), det_cos(theta), det_sin(phi) * det_sin(theta)));
    }
    let ndc = vec2<f32>(det_barrier(uv.x * 2.0) - 1.0, 1.0 - det_barrier(uv.y * 2.0));
    let clip_pos = vec4<f32>(ndc, 1.0, 1.0);
    let view_pos = det_mat4_mul_vec4(camera.inv_proj, clip_pos);
    let view_dir_vs = det_normalize3(det_div3(view_pos.xyz, vec3<f32>(view_pos.w)));
    let world = det_normalize3((det_mat4_mul_vec4(camera.inv_view, vec4<f32>(view_dir_vs, 0.0))).xyz);
    return det_normalize3(vec3<f32>(
        det_dot3(hdri.world_to_env_row0.xyz, world),
        det_dot3(hdri.world_to_env_row1.xyz, world),
        det_dot3(hdri.world_to_env_row2.xyz, world),
    ));
}

/// `ibl_equirect.wgsl::direction_to_equirect`: u = atan2(z, x) / 2pi + 0.5,
/// v = acos(y) / pi (v = 0 at the zenith, the file's first row).
fn hdri_equirect_uv(dir: vec3<f32>) -> vec2<f32> {
    let u = det_div(det_atan2(dir.z, dir.x), TWO_PI) + 0.5;
    let v = det_div(det_acos(clamp(dir.y, -1.0, 1.0)), PI);
    return vec2<f32>(fract(u), clamp(v, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_render_hdri_sky(@builtin(global_invocation_id) global_id: vec3<u32>) {
    det_seed(f32(global_id.x));
    let pixel = global_id.xy;
    let dims = textureDimensions(output_texture);

    if (pixel.x >= dims.x || pixel.y >= dims.y) {
        return;
    }

    let radiance = max(
        textureSampleLevel(
            environment_texture,
            environment_sampler,
            hdri_equirect_uv(hdri_env_direction(pixel, dims)),
            0.0,
        ).rgb,
        vec3<f32>(0.0),
    );
    let exposure = hdri_exposure();
    textureStore(
        output_texture,
        pixel,
        vec4<f32>(
            det_barrier(radiance.r * exposure),
            det_barrier(radiance.g * exposure),
            det_barrier(radiance.b * exposure),
            1.0,
        ),
    );
}
