"""Standalone checks for the terrain PBR and parallax shader contracts."""

import re
from pathlib import Path


def test_shader_milestone_4_complete():
    path = Path(__file__).resolve().parents[1] / "src/shaders/terrain_pbr_pom.wgsl"
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)

    def function(name):
        match = re.search(rf"\bfn\s+{name}\s*\(.*?^\}}", source, re.M | re.S)
        assert match, f"Missing shader function {name}"
        return " ".join(match.group().split())

    # Ignore precision barriers while checking the two signed Sobel stencils.
    normal = function("calculate_normal")
    for axis, positive, negative in (("x", "tr r br", "tl l bl"), ("y", "bl b br", "tl t tr")):
        gradient = re.search(rf"let d{axis} = (.*?);", normal)
        assert gradient, f"Missing Sobel gradient d{axis}"
        left, right = gradient.group(1).replace("det_barrier", "").split(" - ")
        for term, samples in ((left, positive), (right, negative)):
            a, b, c = samples.split()
            assert term.translate(str.maketrans("", "", "()")) == f"{a} + 2.0 * {b} + {c}"

    weights = function("compute_triplanar_weights")
    assert "sharpen.x + sharpen.y) + sharpen.z" in weights
    assert "det_div3(sharpen, vec3<f32>(max(weight_sum, 1e-4)))" in weights
    uvs = function("terrain_vt_triplanar_feedback_uvs_from_gradients")
    triplanar = function("sample_triplanar")
    for axis, plane in (("x", "yz"), ("y", "xz"), ("z", "xy")):
        assert f"out.uv_{axis} = world_pos.{plane} * scale" in uvs
        assert f"sample_material_layer_uv(tri.uv_{axis}," in triplanar
        assert f"color_{axis} * weights.{axis}" in triplanar

    material = function("apply_material_normal_map")
    assert "textureSample(material_normal_tex," in material
    assert "apply_encoded_tangent_normal(base_normal, encoded," in material
    assert "build_tbn(base_normal)" in function("apply_encoded_tangent_normal")

    pom = function("parallax_occlusion_mapping")
    assert "clamp(abs(view_dir.z), 0.0, 1.0)" in pom
    assert "clamp(u32(det_barrier(steps_interp) + 0.5), 1u, max_s)" in pom
    assert "current_uv - det_barrier2(det_barrier2(parallax_dir) * step_size)" in pom
    assert "refine_step_size * 0.5" in pom
    assert "current_layer - refine_step_size" in pom
    assert "current_layer + refine_step_size" in pom

    brdf = function("calculate_pbr_brdf")
    assert "let distribution = det_div(alpha_sq," in brdf
    assert "let geometry = g1_l * g1_v" in brdf
    assert "det_pow(1.0 - v_dot_h, 5.0)" in brdf
    assert "roughness * roughness" in brdf and "1.0 - metallic" in brdf

    shade = function("shade_main")
    assert "if (shadow_enabled && pom_enabled)" in shade
    assert "det_mix(0.4, 1.0, occlusion)" in shade
    assert "eval_ibl_split(" in shade
    assert "textureSample(colormap_tex," in shade
    assert "tonemap_filmic_terrain(shaded)" in shade
    assert "gamma_correct(final_color, gamma)" in shade
    assert re.search(r"@vertex\s+fn vs_main\(", source)
    assert re.search(r"@fragment\s+fn fs_main\(", source)
    assert set(range(7)) <= {int(n) for n in re.findall(r"@group\((\d+)\)\s*@binding", source)}


if __name__ == "__main__":
    test_shader_milestone_4_complete()
