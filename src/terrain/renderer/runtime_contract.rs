use super::{water_reflection::WaterReflectionUniforms, OverlayUniforms};
use crate::core::shader_contract_runtime::RuntimeContractObservation;

pub(super) fn build_observation(
    scene: &str,
    terrain: &[f32],
    shading: &[f32],
    overlay: &OverlayUniforms,
    heightmap: &[f32],
    width: u32,
    height: u32,
    water: &WaterReflectionUniforms,
    water_mask_max: f32,
) -> Result<RuntimeContractObservation, String> {
    if terrain.len() != 44 || shading.len() != 48 {
        return Err("terrain contract uniforms have an unexpected ABI length".to_string());
    }
    if width == 0 || height == 0 || heightmap.len() != width as usize * height as usize {
        return Err(
            "terrain contract height texture dimensions do not match its samples".to_string(),
        );
    }

    let mut observation = RuntimeContractObservation::new(
        scene,
        "terrain_pbr_pom.pipeline",
        "terrain_pbr_pom",
        "src/shaders/terrain_pbr_pom.wgsl",
        "fs_main",
        "shaders/contracts/terrain_pbr_pom.toml",
    );
    check_slice(
        &mut observation,
        "u_overlay.params6.w",
        8,
        &overlay.params6[3..4],
        0.0,
        1.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.view",
        0,
        &terrain[..16],
        -65_536.0,
        65_536.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.proj",
        0,
        &terrain[16..32],
        -65_536.0,
        65_536.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.sun_exposure",
        0,
        &terrain[32..36],
        -1.0,
        65_536.0,
    );
    // spacing_h_exag.xy carry the terrain extent in world units (upload.rs packs
    // [terrain_span, terrain_span, z_scale, render_scale] for mesh/clipmap modes;
    // the shader maps uv - 0.5 onto it), so real DEM spans exceed 65536 m. They
    // share the contract's world_position bound; .zw keep the 65536 cap.
    check_slice(
        &mut observation,
        "u_terrain.spacing_h_exag.xy",
        0,
        &terrain[36..38],
        0.0,
        10_000_000.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.spacing_h_exag.z",
        0,
        &terrain[38..39],
        0.0,
        65_536.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.spacing_h_exag.w",
        0,
        &terrain[39..40],
        -2.0,
        65_536.0,
    );
    check_slice(
        &mut observation,
        "u_terrain.camera_mode_params",
        0,
        &terrain[40..44],
        0.0,
        10_000_000.0,
    );

    for (name, range, allowed) in [
        ("u_shading.triplanar_params", 0..4, (0.0, 65_536.0)),
        ("u_shading.pom_steps", 4..8, (0.0, 128.0)),
        ("u_shading.layer_heights", 8..12, (0.0, 1.0)),
        ("u_shading.layer_roughness", 12..16, (0.0, 1.0)),
        ("u_shading.layer_metallic", 16..20, (0.0, 1.0)),
        ("u_shading.layer_control", 20..24, (-32.0, 32.0)),
        ("u_shading.light_params", 24..28, (0.0, 65_536.0)),
        ("u_shading.clamp0", 28..32, (-65_536.0, 65_536.0)),
        ("u_shading.clamp1", 32..36, (0.0, 65_536.0)),
        ("u_shading.clamp2", 36..40, (0.0, 65_536.0)),
        ("u_shading.height_curve", 40..44, (0.0, 65_536.0)),
        ("u_shading.physical_base_color", 44..48, (0.0, 1.0)),
    ] {
        check_slice(
            &mut observation,
            name,
            5,
            &shading[range],
            allowed.0,
            allowed.1,
        );
    }
    observation.check_range(
        "uniform_relation",
        "u_shading.clamp0.height_range",
        Some(5),
        shading[29] - shading[28],
        shading[29] - shading[28],
        1e-6,
        131_072.0,
    );

    for (index, values) in [
        overlay.params0,
        overlay.params1,
        overlay.params2,
        overlay.params3,
        overlay.params4,
        overlay.params5,
        overlay.params6,
        overlay.params7,
    ]
    .iter()
    .enumerate()
    {
        check_slice(
            &mut observation,
            &format!("u_overlay.params{index}"),
            8,
            values,
            -10_000_000.0,
            10_000_000.0,
        );
    }
    check_slice(
        &mut observation,
        "height_tex.samples",
        1,
        heightmap,
        -65_536.0,
        65_536.0,
    );
    observation.check_length(
        "texture_dimension",
        "height_tex.width",
        Some(1),
        width.into(),
        1,
    );
    observation.check_length(
        "texture_dimension",
        "height_tex.height",
        Some(1),
        height.into(),
        1,
    );
    check_slice(
        &mut observation,
        "water_reflection_uniforms.optics.mode_range",
        0,
        &water.optics[..1],
        0.0,
        1.0,
    );
    if water.optics[0] != 0.0 {
        observation.exclude_input(
            "water_reflection_uniforms.optics.x",
            0,
            water.optics[0],
            "physical water optics is outside the legacy/zero-water static proof domain",
        );
    } else {
        check_slice(
            &mut observation,
            "water_reflection_uniforms.optics.x",
            0,
            &water.optics[..1],
            0.0,
            0.0,
        );
    }
    for (index, name) in ["y", "z", "w"].into_iter().enumerate() {
        check_slice(
            &mut observation,
            &format!("water_reflection_uniforms.optics.{name}"),
            0,
            &water.optics[index + 1..index + 2],
            0.0,
            1.0,
        );
    }
    check_slice(
        &mut observation,
        "water_reflection_uniforms.water_color",
        0,
        &water.water_color,
        0.0,
        1.0,
    );
    if water_mask_max > 0.0 {
        observation.exclude_input(
            "water_mask_tex.samples_max",
            11,
            water_mask_max,
            "masked water is outside the zero-water static proof domain",
        );
    } else {
        check_slice(
            &mut observation,
            "water_mask_tex.samples_max",
            11,
            &[water_mask_max],
            0.0,
            0.0,
        );
    }
    Ok(observation)
}

pub(super) fn record_observation(
    scene: &str,
    terrain: &[f32],
    shading: &[f32],
    overlay: &OverlayUniforms,
    heightmap: &[f32],
    width: u32,
    height: u32,
    water: &WaterReflectionUniforms,
    water_mask_max: f32,
) -> Result<(), String> {
    if !crate::core::shader_contract_runtime::capture_active() {
        return Ok(());
    }
    // The shader observes the finite R channel uploaded by masked_texels.
    // Validate that payload with the same range checks as a dense R32F upload.
    let packed = crate::terrain::masked_height::masked_texels(heightmap);
    let uploaded = packed
        .as_ref()
        .map(|p| p.iter().map(|v| v[0]).collect::<Vec<_>>());
    let observation = build_observation(
        scene,
        terrain,
        shading,
        overlay,
        uploaded.as_deref().unwrap_or(heightmap),
        width,
        height,
        water,
        water_mask_max,
    )?;
    crate::core::shader_contract_runtime::record_observation(observation)
}

fn check_slice(
    observation: &mut RuntimeContractObservation,
    name: &str,
    binding: u32,
    values: &[f32],
    allowed_min: f32,
    allowed_max: f32,
) {
    let (mut observed_min, mut observed_max) = values
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    if values.iter().any(|value| !value.is_finite()) {
        observed_min = f32::NAN;
        observed_max = f32::NAN;
    }
    observation.check_range(
        "uniform",
        name,
        Some(binding),
        observed_min,
        observed_max,
        allowed_min,
        allowed_max,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_runtime_observation_checks_uploaded_uniforms_and_height_texture() {
        let mut terrain = vec![0.0; 44];
        terrain[32..36].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        terrain[36..40].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        terrain[40..44].copy_from_slice(&[0.0, 64.0, 0.1, 1_000.0]);
        let mut shading = vec![0.0; 48];
        shading[0..4].copy_from_slice(&[1.0, 4.0, 1.0, 0.0]);
        shading[8..12].copy_from_slice(&[0.0, 0.33, 0.66, 1.0]);
        shading[12..16].fill(0.5);
        shading[20..24].copy_from_slice(&[4.0, 0.125, 0.0, 0.0]);
        shading[24..28].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        shading[28..32].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[32..36].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[36..40].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[40..44].copy_from_slice(&[0.0, 1.0, 1.0, 0.5]);
        shading[44..48].copy_from_slice(&[0.6, 0.4, 0.2, 1.0]);

        let observation = build_observation(
            "terrain.render_internal",
            &terrain,
            &shading,
            &OverlayUniforms {
                params0: [0.0; 4],
                params1: [0.0; 4],
                params2: [0.0; 4],
                params3: [0.0; 4],
                params4: [0.0; 4],
                params5: [0.0; 4],
                params6: [0.0; 4],
                params7: [0.0; 4],
                categorical_dimensions: [0; 4],
            },
            &[0.0, 0.5, 1.0, 0.25],
            2,
            2,
            &WaterReflectionUniforms::disabled(),
            0.0,
        )
        .unwrap();
        let names = observation
            .checked_bindings
            .iter()
            .map(|binding| binding.name.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(names.contains("u_terrain.view"));
        assert!(names.contains("u_shading.clamp0.height_range"));
        assert!(names.contains("u_shading.physical_base_color"));
        assert!(names.contains("height_tex.samples"));
        assert_eq!(observation.status, "passed");
    }

    fn observe_spacing(spacing_h_exag: [f32; 4]) -> RuntimeContractObservation {
        observe_uniforms(spacing_h_exag, [0.0; 4])
    }

    fn observe_uniforms(
        spacing_h_exag: [f32; 4],
        physical_base_color: [f32; 4],
    ) -> RuntimeContractObservation {
        let mut terrain = vec![0.0; 44];
        terrain[32..36].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        terrain[36..40].copy_from_slice(&spacing_h_exag);
        terrain[40..44].copy_from_slice(&[0.0, 64.0, 0.1, 1_000.0]);
        let mut shading = vec![0.0; 48];
        shading[0..4].copy_from_slice(&[1.0, 4.0, 1.0, 0.0]);
        shading[8..12].copy_from_slice(&[0.0, 0.33, 0.66, 1.0]);
        shading[12..16].fill(0.5);
        shading[20..24].copy_from_slice(&[4.0, 0.125, 0.0, 0.0]);
        shading[24..28].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        shading[28..32].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[32..36].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[36..40].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        shading[40..44].copy_from_slice(&[0.0, 1.0, 1.0, 0.5]);
        shading[44..48].copy_from_slice(&physical_base_color);
        build_observation(
            "terrain.render_internal",
            &terrain,
            &shading,
            &OverlayUniforms {
                params0: [0.0; 4],
                params1: [0.0; 4],
                params2: [0.0; 4],
                params3: [0.0; 4],
                params4: [0.0; 4],
                params5: [0.0; 4],
                params6: [0.0; 4],
                params7: [0.0; 4],
                categorical_dimensions: [0; 4],
            },
            &[0.0, 0.5, 1.0, 0.25],
            2,
            2,
            &WaterReflectionUniforms::disabled(),
            0.0,
        )
        .unwrap()
    }

    #[test]
    fn physical_base_color_is_finite_linear_reflectance_and_flag() {
        let spacing = [1.0; 4];
        assert_eq!(
            observe_uniforms(spacing, [0.6, 0.4, 0.2, 1.0]).status,
            "passed"
        );
        for invalid in [-1.0, 2.0, f32::NAN, f32::INFINITY] {
            for channel in 0..4 {
                let mut color = [0.6, 0.4, 0.2, 1.0];
                color[channel] = invalid;
                assert_eq!(observe_uniforms(spacing, color).status, "failed");
            }
        }
    }

    #[test]
    fn terrain_extent_above_65536_is_in_contract_but_exaggeration_is_not() {
        assert_eq!(
            observe_spacing([100_000.0, 100_000.0, 1.0, 1.0]).status,
            "passed"
        );
        assert_eq!(
            observe_spacing([20_000_000.0, 1.0, 1.0, 1.0]).status,
            "failed"
        );
        assert_eq!(
            observe_spacing([1.0, 20_000_000.0, 1.0, 1.0]).status,
            "failed"
        );
        assert_eq!(observe_spacing([1.0, 1.0, 100_000.0, 1.0]).status, "failed");
        assert_eq!(observe_spacing([1.0, 1.0, 1.0, 100_000.0]).status, "failed");
    }

    #[test]
    fn detail_blend_encoding_is_bounded_but_exaggeration_stays_nonnegative() {
        assert_eq!(observe_spacing([1.0, 1.0, 1.0, -1.0]).status, "passed");
        assert_eq!(observe_spacing([1.0, 1.0, 1.0, -2.0]).status, "passed");
        assert_eq!(observe_spacing([1.0, 1.0, 1.0, -2.5]).status, "failed");
        assert_eq!(observe_spacing([1.0, 1.0, -1.0, 1.0]).status, "failed");
    }
}
