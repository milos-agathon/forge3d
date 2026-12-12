"""Guard the ALPHA image paths against reintroducing inline alpha arithmetic."""

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python" / "forge3d"
# Scalar fields do not have a source image, destination image, or RGBA.
SCALAR_FIELDS = {
    "map_scene.py": {"_apply_mapscene_cloud_shadow"},
    "smoke.py": {"interpolate_density_frames"},
}
LEGACY = {
    "map_plate.py": {"_blit_legacy"},
    "map_scene.py": {"_alpha_composite_rgba_legacy", "_fade_label_run_legacy", "_composite_landmark_texture_legacy"},
    "_map_scene_render.py": {"_blend_region_legacy", "_composite_text_mask_legacy", "_overlay_rgba_legacy"},
    "_map_scene_rasters.py": {"_blend_drape_legacy"},
    "_map_scene_materials.py": {"_blend_surface_legacy"},
    "_map_scene_native_inputs.py": set(),
    "_map_scene_projection.py": set(),
    "render_pass.py": set(),
    "smoke.py": set(),
}


def _uses_alpha_channel(expression):
    for node in ast.walk(expression):
        if isinstance(node, ast.Name) and re.search(r"(alpha|opacity|coverage)$", node.id):
            return True
        if isinstance(node, ast.Attribute) and node.attr in {"a", "alpha", "opacity", "coverage"}:
            return True
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple) and node.slice.elts:
            channel = node.slice.elts[-1]
            if isinstance(channel, ast.Constant) and channel.value == 3:
                return True
    return False


def _inline_blends(source, allowed):
    def visit(node, function=None):
        if isinstance(node, ast.FunctionDef):
            function = node.name
        if function in allowed:
            return
        # Inline source-over subtracts alpha from a normalized or byte-scale unit.
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub)
                and isinstance(node.left, ast.Constant) and node.left.value in (1, 255)
                and _uses_alpha_channel(node.right)):
            yield (node.lineno, function, ast.unparse(node))
        # Max-alpha is an old byte approximation, not source-over.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "maximum":
            if len(node.args) == 2 and all(re.search(r"\b(dst|src|destination|source)\[.*3", ast.unparse(arg))
                                          for arg in node.args):
                yield (node.lineno, function, ast.unparse(node))
        for child in ast.iter_child_nodes(node):
            yield from visit(child, function)

    return list(visit(ast.parse(source)))


def test_python_image_paths_only_blend_in_shared_code_or_named_compatibility_functions():
    violations = {}
    for name, legacy in LEGACY.items():
        source = (PYTHON / name).read_text(encoding="utf-8")
        if blends := _inline_blends(source, legacy | SCALAR_FIELDS.get(name, set())):
            violations[name] = blends
    assert violations == {}


def test_source_gate_rejects_inline_over_and_max_alpha():
    assert _inline_blends("def paint(dst, src, alpha): return src * alpha + dst * (1 - alpha)", set())
    assert _inline_blends("def paint(dst, src): return src + dst * (1 - src[..., 3])", set())
    assert _inline_blends("def paint(dst, src): return src + dst * (255 - src[..., 3])", set())
    assert _inline_blends("def paint(dst, src): return np.maximum(dst[..., 3], src[..., 3])", set())


def _assert_shared_viewer_blends(viewer):
    legacy_start = viewer.index("fn terrain_overlay_legacy(")
    fragment_start = viewer.index("@fragment", legacy_start)
    active = viewer[:legacy_start] + viewer[fragment_start:]
    assert not re.search(r"\bmix\([^;]*\b(?:overlay_alpha|blend_alpha|alpha)\b", active)
    assert not re.search(r"\b1\.0\s*-\s*(?:overlay_alpha|blend_alpha|alpha)\b", active)
    assert "rgba_over(overlay * overlay_opacity" in active
    assert "rgba_over_opaque(paint, overlay_alpha, base)" in active
    assert "rgba_over_opaque(overlay_rgb, alpha, color)" in active


def test_viewer_source_gate_detects_inline_categorical_palette_blend():
    import pytest

    viewer = (ROOT / "src/viewer/terrain/shader_pbr/terrain_pbr.wgsl").read_text(encoding="utf-8")
    shared = "rgba_over_opaque(overlay_rgb, alpha, color)"
    assert viewer.count(shared) == 1
    for inline in ("mix(color, overlay_rgb, alpha)", "overlay_rgb * alpha + color * (1.0 - alpha)"):
        with pytest.raises(AssertionError):
            _assert_shared_viewer_blends(viewer.replace(shared, inline))


def test_modern_shader_call_sites_use_shared_rgba_contract():
    viewer = (ROOT / "src/viewer/terrain/shader_pbr/terrain_pbr.wgsl").read_text(encoding="utf-8")
    _assert_shared_viewer_blends(viewer)

    terrain = (ROOT / "src/shaders/terrain_pbr_pom.wgsl").read_text(encoding="utf-8")
    legacy_start = terrain.index("fn composite_drape_legacy(")
    linear_start = terrain.index("fn composite_drape(", legacy_start)
    linear_end = terrain.index("struct TerrainFrameCounters", linear_start)
    legacy = terrain[legacy_start:linear_start]
    linear = terrain[linear_start:linear_end]
    active_terrain = terrain[:legacy_start] + terrain[linear_start:]
    assert "return det_mix3(backdrop, drape.rgb, drape.a);" in legacy
    assert "return det_barrier4(rgba_over(drape, vec4<f32>(backdrop, 1.0))).rgb;" in linear
    assert not re.search(r"(?:det_)?mix\w*\([^;]*\bdrape\.a\b", active_terrain)
    assert active_terrain.count("sample_drape(") == 1  # Definition only.
    assert active_terrain.count("= composite_drape(") == 2  # Beauty and water reflection.

    for relative, call in (
        ("src/shaders/overlays_linear.wgsl", "rgba_over("),
        ("src/shaders/concordia_label_fade_linear.wgsl", "rgba_over("),
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert call in source
        assert not re.search(r"\b1\.0\s*-\s*\w+\.a\b", source)

    for path in (
        "src/viewer/terrain/shader_pbr.rs",
        "src/shader_sources.rs",
    ):
        assembly = (ROOT / path).read_text(encoding="utf-8")
        assert "includes/rgba_source_over.wgsl" in assembly
        assert "includes/rgba_composite.wgsl" in assembly
    for path in ("src/core/overlays.rs", "src/core/text_overlay.rs"):
        assert "crate::shader_sources::RGBA_COMPOSITE" in (ROOT / path).read_text(encoding="utf-8")
    cartography = ROOT / "src/terrain/renderer/interactive/cartography.rs"
    assert "crate::shader_sources::CONCORDIA_LABEL_FADE_LINEAR" in cartography.read_text(encoding="utf-8")
    fade = (ROOT / "src/shaders/concordia_label_fade_linear.wgsl").read_text(encoding="utf-8")
    accumulation, publication = fade.split("fn publish(", 1)
    assert "texture_storage_2d<rgba32float, write>" in accumulation
    assert "rgba_encode_srgb(" not in accumulation
    assert "rgba_encode_srgb(" in publication


def test_golden_accounting_refuses_missing_fixtures_and_legacy_pixel_changes(tmp_path, monkeypatch):
    import importlib.util
    import json
    import subprocess
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from PIL import Image
    from forge3d._png import save_png

    spec = importlib.util.spec_from_file_location("alpha_goldens", ROOT / "tools/alpha_golden_accounting.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    modes = ("baseline", "legacy", "linear_light")
    fixtures = {
        "stroke": ["vector source-over"],
        "labels": ["native label and halo composition"],
        "png16": tool._mode_sites(SimpleNamespace(recipe=SimpleNamespace(layers=(), map_furniture=None)), None),
    }
    receipts = {}
    # Make the revision graph independent of the checkout depth in CI.
    repository = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    def commit(message):
        subprocess.run(["git", "-c", "user.name=ALPHA", "-c", "user.email=alpha@example.invalid",
                        "-c", "commit.gpgSign=false", "commit", "--allow-empty", "-qm", message],
                       cwd=repository, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()

    baseline_head, candidate_head = commit("baseline"), commit("candidate")
    for index, mode in enumerate(modes):
        frames = {}
        for name, sites in fixtures.items():
            path = tmp_path / f"{name}-{mode}.png"
            if name == "png16":
                # The low-order change would disappear in an 8-bit readback.
                rgba = np.array([[[4097 if index == 2 else 4096, 0, 0, 65535]]], dtype=np.uint16)
                save_png(path, rgba)
            else:
                rgba = np.array([[[index * 30 if index == 2 else 0, 0, 0, 255]]], dtype=np.uint8)
                Image.fromarray(rgba).save(path)
            frames[name] = {"seed": 65, "sites": sites, "sha256": tool._digest(path)}
        receipt = {"mode": mode, "head": baseline_head if mode == "baseline" else candidate_head,
                   "adapter": {"name": "fixture"}, "native_sha256": "fixture",
                   "fixtures": fixtures, "frames": frames, "failures": {}, "complete": True}
        receipts[mode] = receipt
        tool._write_json(tmp_path / f"{mode}.json", receipt)
    tool.compare(tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result.keys() == fixtures.keys()
    assert result["labels"]["baseline_revision"] == baseline_head
    assert result["labels"]["candidate_revision"] == candidate_head
    with pytest.raises(AssertionError, match="Unexpected baseline revision"):
        tool.compare(tmp_path, repository, baseline_revision=candidate_head)
    tool._write_json(tmp_path / "linear_light.json", dict(receipts["linear_light"], head=baseline_head))
    with pytest.raises(AssertionError, match="Candidate revisions differ"):
        tool.compare(tmp_path)
    tool._write_json(tmp_path / "linear_light.json", dict(receipts["linear_light"], tracked_diff_sha256="changed"))
    with pytest.raises(AssertionError, match="Candidate edits differ"):
        tool.compare(tmp_path)
    tool._write_json(tmp_path / "linear_light.json", receipts["linear_light"])
    assert result["labels"]["changed_pixels"] == 1
    assert result["png16"]["changed_pixels"] == result["png16"]["max_channel_delta"] == 1
    assert result["png16"]["bit_depth"] == 16
    assert tool._rgba(tmp_path / "png16-difference.png").dtype == np.uint16
    with pytest.raises(AssertionError, match="Incomplete recipe catalog"):
        tool.compare(tmp_path, catalog=[SimpleNamespace(scene_id=name) for name in (*fixtures, "clouds")])

    path = tmp_path / "stroke-legacy.png"
    Image.fromarray(np.array([[[1, 0, 0, 255]]], dtype=np.uint8)).save(path)
    receipts["legacy"]["frames"]["stroke"]["sha256"] = tool._digest(path)
    tool._write_json(tmp_path / "legacy.json", receipts["legacy"])
    with pytest.raises(SystemExit, match="Legacy mismatches: \\['stroke'\\]"):
        tool.compare(tmp_path)

    del receipts["baseline"]["frames"]["labels"]
    receipts["baseline"]["failures"]["labels"] = "fixture could not render"
    tool._write_json(tmp_path / "baseline.json", receipts["baseline"])
    with pytest.raises(SystemExit, match="Missing: \\['labels'\\]"):
        tool.compare(tmp_path)

    path.write_bytes((tmp_path / "stroke-baseline.png").read_bytes())
    receipts["legacy"]["frames"]["stroke"]["sha256"] = tool._digest(path)
    tool._write_json(tmp_path / "legacy.json", receipts["legacy"])
    monkeypatch.setattr(
        tool, "_committed_golden",
        lambda repo, name, revision: (name, (tmp_path / f"{name}-baseline.png").read_bytes()),
    )
    tool.compare(tmp_path, repository, baseline_revision=baseline_head)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["labels"]["legacy_baseline_source"] == "committed_golden"
    assert result["labels"]["clean_render_failure"] == "fixture could not render"
    assert result["stroke"]["legacy_baseline_source"] == "clean_render"

    (tmp_path / "labels-baseline.png").write_bytes((tmp_path / "labels-linear_light.png").read_bytes())
    with pytest.raises(SystemExit, match="Missing: \\['labels'\\]"):
        tool.compare(tmp_path, repository)

    history = tmp_path / "historical"
    history.mkdir()
    historical_png = history / "labels-baseline.png"
    historical_png.write_bytes((tmp_path / "labels-legacy.png").read_bytes())
    historical_frame = {"seed": 65, "sites": fixtures["labels"], "sha256": tool._digest(historical_png)}
    monkeypatch.setattr(tool, "_historical_receipt", lambda *_: {
        "head": "ancestor", "frames": {"labels": historical_frame},
    })
    tool.compare(tmp_path, repository, historical_baseline=history)
    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["labels"]["legacy_baseline_source"] == "historical_clean_render"
    assert result["labels"]["legacy_baseline_revision"] == "ancestor"
    assert not result["labels"]["committed_golden"]["legacy_png_byte_identical"]
    with Image.open(historical_png) as image:
        replacement = np.array(image)
    save_png(historical_png, replacement, compress_level=0)
    historical_frame["sha256"] = tool._digest(historical_png)
    with pytest.raises(SystemExit, match=r"Legacy mismatches: \['labels'\]"):
        tool.compare(tmp_path, repository, historical_baseline=history)
