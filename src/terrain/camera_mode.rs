//! Device-free camera-mode frame rules shared by the terrain renderer and the
//! frame compiler, so both compile without the extension-module feature.

pub(crate) fn terrain_camera_mode_tag(camera_mode: &str) -> &str {
    camera_mode.split(':').next().unwrap_or(camera_mode).trim()
}

pub(crate) fn is_mesh_camera_mode(camera_mode: &str) -> bool {
    terrain_camera_mode_tag(camera_mode).eq_ignore_ascii_case("mesh")
}

/// True when the camera mode carries the `zup` option (e.g. `"mesh:zup"`).
///
/// Mesh-mode terrain lives in the world XY plane with heights along +Z, but
/// the legacy orbit camera is parameterized around +Y with `up = Vec3::Y` —
/// a grid axis — so oblique views render rolled and north-south inverted.
/// `zup` opts into a Z-up orbit (theta = polar angle from +Z, 0 looks straight
/// down; phi = azimuth in the terrain plane) with `up = Vec3::Z`, matching the
/// interactive viewer's terrain semantics. Kept as an opt-in suffix so
/// existing `"mesh"` callers keep byte-identical output.
pub(crate) fn is_zup_camera_mode(camera_mode: &str) -> bool {
    camera_mode
        .split(':')
        .skip(1)
        .any(|part| part.trim().eq_ignore_ascii_case("zup"))
}

/// True when a Z-up camera mode also carries the `north` option
/// (e.g. `"mesh:zup:north"`).
///
/// Mesh terrain rows run along +Y with row 0 at the north edge, so with east
/// = +X and up = +Z the world is left-handed and views render mirrored
/// north-south. `north` reads `cam_target` and `cam_phi_deg` in a
/// right-handed geographic frame (+X east, +Y north, +Z up) and folds the Y
/// reflection into the view matrix; heights, UVs and every texture stay as
/// they are. Opt-in so ORBIS and existing `zup` callers are unchanged.
pub(crate) fn is_north_up_camera_mode(camera_mode: &str) -> bool {
    is_zup_camera_mode(camera_mode)
        && camera_mode
            .split(':')
            .skip(1)
            .any(|part| part.trim().eq_ignore_ascii_case("north"))
}

/// Geographic (north-up) camera point to the mesh world frame for `north` modes.
pub(crate) fn north_up_to_world(point: [f32; 3]) -> [f32; 3] {
    [point[0], -point[1], point[2]]
}

/// Conservative virtual texture coverage in mesh UVs, where v runs south.
pub(crate) fn visible_uv_rect(
    camera_mode: &str,
    target: [f32; 3],
    terrain_span: f32,
    camera_distance: f32,
    fov_deg: f32,
    viewport: (u32, u32),
) -> ([f32; 2], [f32; 2]) {
    if !is_mesh_camera_mode(camera_mode) {
        return ([0.0, 0.0], [1.0, 1.0]);
    }
    let target = if is_north_up_camera_mode(camera_mode) { north_up_to_world(target) } else { target };
    let aspect = viewport.0 as f32 / viewport.1.max(1) as f32;
    let span = terrain_span.max(1e-3);
    let center = [0, 1].map(|i| target[i] / span + 0.5);
    let half_height = camera_distance.max(1.0) * (fov_deg.to_radians() * 0.5).tan();
    let radius = [half_height * aspect, half_height].map(|h| ((h * 2.5) / span).clamp(0.05, 1.0) * 0.5);
    (
        [0, 1].map(|i| (center[i] - radius[i]).clamp(0.0, 1.0)),
        [0, 1].map(|i| (center[i] + radius[i]).clamp(0.0, 1.0)),
    )
}

pub(crate) fn target_mip_level(
    (uv_min, uv_max): ([f32; 2], [f32; 2]),
    virtual_size: (u32, u32),
    render_size: (u32, u32),
    max_mip_levels: u32,
) -> u32 {
    let texels_per_pixel = |axis: usize, texels: u32, pixels: u32| {
        let pixels = pixels.max(1) as f32;
        let span = (uv_max[axis] - uv_min[axis]).max(1.0 / pixels);
        texels as f32 * span / pixels
    };
    let x = texels_per_pixel(0, virtual_size.0, render_size.0);
    let y = texels_per_pixel(1, virtual_size.1, render_size.1);
    let desired = x.max(y).max(1.0).log2().floor().max(0.0) as u32;
    desired.min(max_mip_levels.saturating_sub(1))
}
