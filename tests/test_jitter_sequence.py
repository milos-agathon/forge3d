"""TAA camera uniform and viewer integration contracts."""

import re
from pathlib import Path

import pytest

# Skip if forge3d not built
pytest.importorskip("forge3d")

REPO_ROOT = Path(__file__).parent.parent


class TestJitterInShaders:
    """Test jitter offset availability in shaders."""

    def test_wgsl_camera_params_has_jitter(self):
        def fields(path):
            source = (REPO_ROOT / path).read_text(encoding="utf-8")
            declaration = re.search(r"\bstruct CameraParams\s*\{(.*?)\}", source, re.S)
            assert declaration is not None, path
            return re.findall(r"^\s*(?:pub )?(\w+):\s*([^\n]+),\s*$", declaration[1], re.M)

        types = {
            "[[f32; 4]; 4]": "mat4x4<f32>",
            "[f32; 3]": "vec3<f32>",
            "[f32; 2]": "vec2<f32>",
            "u32": "u32",
        }
        host = fields("src/core/screen_space_effects/settings.rs")
        assert ("jitter_offset", "[f32; 2]") in host
        expected = [(name, types[typ]) for name, typ in host]
        for shader in ("ssao/common.wgsl", "ssr/trace.wgsl", "ssgi/trace.wgsl"):
            assert fields("src/shaders/" + shader) == expected, shader


class TestJitterDisabledByDefault:
    """Test that jitter is disabled by default."""

    def test_viewer_initializes_jitter_disabled(self):
        """Verify Viewer initializes with jitter disabled."""
        viewer_new_path = REPO_ROOT / "src" / "viewer" / "init" / "viewer_new.rs"
        content = viewer_new_path.read_text()
        assert re.search(r"\btaa_jitter:\s*(?:[\w:]+::)?JitterState::new\(\)", content)


class TestJitterIntegration:
    """Integration tests for jitter with rendering pipeline."""

    def test_jitter_applied_in_main_loop(self):
        geometry = REPO_ROOT / "src/viewer/render/main_loop/geometry/pass.rs"
        source = geometry.read_text(encoding="utf-8")
        geometry_pass = source.split("fn render_geometry_pass(", 1)[1]
        geometry_pass = geometry_pass.split("fn encode_geometry_gbuffer(", 1)[0]
        apply = geometry_pass.index("crate::core::jitter::apply_jitter(")
        publish = geometry_pass.index("gi.update_camera(")
        advance = geometry_pass.index("self.taa_jitter.advance()")
        assert "if self.taa_jitter.enabled" in geometry_pass[:apply]
        assert apply < publish < advance


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
