// Sequence-only categorical history. The high bit in the shared R32Uint
// target records whether the frame's finest source cell has data.
@group(7) @binding(0) var categorical_history_tex: texture_2d<u32>;
const CATEGORICAL_HISTORY_VALID: u32 = 0x80000000u;

fn load_previous_categorical_id(pixel: vec2<u32>) -> u32 {
    let last = textureDimensions(categorical_history_tex) - vec2<u32>(1u);
    let coord = clamp(pixel, vec2<u32>(0u), last);
    return textureLoad(categorical_history_tex, coord, 0).r;
}

fn load_categorical_candidate(cell: vec2<u32>, requested_level: u32) -> u32 {
    let mip = min(requested_level, textureNumLevels(categorical_id_tex) - 1u);
    let level = i32(mip);
    let last = textureDimensions(categorical_id_tex, level) - vec2<u32>(1u);
    let coord = clamp(vec2<u32>(cell.x >> mip, cell.y >> mip), vec2<u32>(0u), last);
    return textureLoad(categorical_id_tex, coord, level).r;
}

fn select_categorical_history(
    cell: vec2<u32>, level: u32, nominal: u32, base_valid: bool, screen_pixel: vec2<u32>
) -> u32 {
    // Keep footprint-level coverage exact, including nodata.
    if (nominal == 0u || level <= 1u) {
        return nominal;
    }
    let previous = load_previous_categorical_id(screen_pixel);
    let previous_id = previous & ~CATEGORICAL_HISTORY_VALID;
    let can_retain = (previous & CATEGORICAL_HISTORY_VALID) != 0u;
    var first_covered = 0u;
    for (var candidate_level = 1u; candidate_level <= level; candidate_level += 1u) {
        let candidate = load_categorical_candidate(cell, candidate_level);
        if (candidate == 0u) {
            continue;
        }
        if (can_retain && candidate == previous_id) {
            return candidate;
        }
        if (first_covered == 0u) {
            first_covered = candidate;
        }
    }
    return select(nominal, first_covered, base_valid);
}
