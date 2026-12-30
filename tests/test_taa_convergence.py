"""Source contracts for the viewer TAA settings, resolve, and bindings."""

import re
from pathlib import Path

import pytest

# Skip if forge3d not built
pytest.importorskip("forge3d")


class TestTaaSettings:
    """Test TAA settings struct."""

    def test_taa_default_settings(self):
        source = (Path(__file__).resolve().parents[1] / "src/core/taa.rs").read_text(
            encoding="utf-8"
        )
        defaults = source.split("impl Default for TaaSettings {", 1)[1].split("\n}", 1)[0]
        assert "history_weight: 0.9," in defaults


class TestTaaShader:
    """Test TAA resolve shader implementation."""

    def test_shader_has_ycocg_conversion(self):
        source = (Path(__file__).resolve().parents[1] / "src/shaders/taa.wgsl").read_text(
            encoding="utf-8"
        )
        resolve = source.split("fn taa_resolve(", 1)[1]
        statements = " ".join(line.split("//", 1)[0].strip() for line in resolve.splitlines())
        assert "let unjittered_uv = unjitter_uv(uv, settings.jitter_offset, settings.resolution);" in statements
        assert "textureSampleLevel(current_color, linear_sampler, unjittered_uv, 0.0)" in statements
        assert "let aabb = compute_neighborhood_variance(unjittered_uv," in statements
        assert "var history_ycocg = rgb_to_ycocg(history.rgb);" in statements
        assert "history_ycocg = clip_aabb(aabb_min, aabb_max, history_ycocg, current_ycocg);" in statements
        assert "let clamped_history = ycocg_to_rgb(history_ycocg);" in statements
        assert "mix(current.rgb, clamped_history, blend_weight)" in statements


class TestTaaJitterIntegration:
    """Test TAA and jitter integration (P1.2 + P1.3)."""

    def test_taa_enables_jitter(self):
        source = (Path(__file__).resolve().parents[1] / "src/viewer/mod.rs").read_text(
            encoding="utf-8"
        )
        setter = source.split("pub fn set_taa_enabled(", 1)[1].split("pub fn is_taa_enabled(", 1)[0]
        assert re.search(
            r"if enabled\s*\{\s*(?://[^\n]*\n\s*)?"
            r"self\.taa_jitter = crate::core::jitter::JitterState::enabled\(\);\s*"
            r"\}\s*else\s*\{\s*"
            r"self\.taa_jitter = crate::core::jitter::JitterState::new\(\);",
            setter,
        )


class TestTaaBindings:
    """Test TAA shader bindings."""

    slots = [0, 1, 2, 4, 5, 6]
    source_root = Path(__file__).parent.parent / "src"

    def test_shader_bindings_complete(self):
        shader = (self.source_root / "shaders/taa.wgsl").read_text()
        bindings = re.findall(r"@group\(0\)\s*@binding\((\d+)\)\s+var(?:<\w+>)?\s+(\w+)", shader)
        assert [(int(slot), name) for slot, name in bindings] == list(zip(self.slots, (
            "current_color", "history_color", "velocity_tex", "linear_sampler", "settings", "output_tex",
        ), strict=True))
        assert "depth_tex" not in shader

    def test_rust_bindings_match_shader(self):
        source = (self.source_root / "core/taa.rs").read_text()
        layout = source.split('device.bind_group_layout("taa.bgl"', 1)[1].split("]);", 1)[0]
        resources = source.split('label: Some("taa.bind_group")', 1)[1].split("});", 1)[0]
        for block in (layout, resources):
            slots = re.findall(r"(?:binding:\s*|::\w+\(\s*)(\d+)\s*,", block)
            assert [int(slot) for slot in slots] == self.slots


class TestTaaMotionRejection:
    """Test TAA motion-based history rejection."""

    def test_history_bounds_check(self):
        source = (Path(__file__).resolve().parents[1] / "src/shaders/taa.wgsl").read_text(
            encoding="utf-8"
        )
        resolve = source.split("fn taa_resolve(", 1)[1]
        statements = " ".join(line.split("//", 1)[0].strip() for line in resolve.splitlines())
        assert (
            "let history_valid = history_uv.x >= 0.0 && history_uv.x <= 1.0 && "
            "history_uv.y >= 0.0 && history_uv.y <= 1.0;"
        ) in statements
        assert "if (!history_valid) { blend_weight = 0.0; } else { " in statements
        assert "let motion_length = length(velocity) * settings.motion_scale;" in statements
        assert "let motion_factor = saturate(1.0 - motion_length);" in statements
        assert "blend_weight *= motion_factor;" in statements


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
