use super::*;

#[test]
fn initial_shader_uses_proportional_bounds_and_max_reduction() {
    naga::front::wgsl::parse_str(HZB_BUILD_SOURCE).expect("valid HZB build WGSL");
    let generic = HZB_BUILD_SOURCE
        .split_once("fn cs_copy")
        .map(|(_, entry)| entry)
        .expect("generic HZB copy entry point");
    let generic = generic
        .split_once("fn cs_copy_max_reduce")
        .map(|(entry, _)| entry)
        .expect("generic HZB copy body");
    assert!(generic.contains("let depth = textureLoad(depth_in, gid.xy, 0);"));

    let entry = HZB_BUILD_SOURCE
        .split_once("fn cs_copy_max_reduce")
        .map(|(_, entry)| entry)
        .expect("terrain HZB MAX-seed entry point");
    let entry = entry
        .split_once("fn cs_downsample")
        .map(|(entry, _)| entry)
        .expect("initial HZB entry body");
    assert!(entry.contains("let src_lo = gid.xy * src_dims / dst_dims;"));
    assert!(entry.contains("(gid.xy + 1u) * src_dims + dst_dims - 1u"));
    assert!(entry.contains("reduced = max(reduced, textureLoad(depth_in"));
}
