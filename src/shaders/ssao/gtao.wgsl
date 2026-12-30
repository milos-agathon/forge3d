// GTAO kernel entry point (uses helpers from common.wgsl)

@compute @workgroup_size(8, 8, 1)
fn cs_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
#include "pixel.wgsl"

    let ao = compute_gtao(pixel, uv, view_pos, view_normal);
    textureStore(output_ao, pixel, vec4<f32>(ao));
}
