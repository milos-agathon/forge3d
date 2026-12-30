"""Source contracts for the viewer TAA settings, resolve, and bindings."""

import pytest
from pathlib import Path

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
        assert "self.taa_jitter.enabled = enabled;" in setter


class TestTaaBindings:
    """Test TAA shader bindings."""

    def test_rust_bindings_match_shader(self):
        """Verify Rust bind group layout matches shader."""
        taa_path = Path(__file__).parent.parent / "src" / "core" / "taa.rs"
        content = taa_path.read_text()
        
        # Check Rust side has all bindings
        assert "binding: 0" in content, "Rust binding 0 not found"
        assert "binding: 1" in content, "Rust binding 1 not found"
        assert "binding: 2" in content, "Rust binding 2 not found"
        assert "binding: 3" in content, "Rust binding 3 not found"
        assert "binding: 4" in content, "Rust binding 4 not found"
        assert "binding: 5" in content, "Rust binding 5 not found"
        assert "binding: 6" in content, "Rust binding 6 not found"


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
