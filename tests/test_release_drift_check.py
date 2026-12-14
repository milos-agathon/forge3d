"""Early release drift checks: versions, physical case inventory, shader hashes."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import release_drift_check as rdc
from scripts.ci_required_nvidia_python import REQUIRED_CASES

ROOT = Path(__file__).resolve().parents[1]


def _nodes(required=REQUIRED_CASES):
    nodes = []
    for selector, count in required.items():
        path, _, function = selector.partition("::")
        function = function or "test_case"
        nodes += [f"{path}::{function}[{i}]" for i in range(count)]
    return nodes


def test_clean_inventory_passes_and_totals_93():
    assert sum(REQUIRED_CASES.values()) == 93
    assert rdc.physical_problems(_nodes()) == []


def test_changing_one_selector_fails_before_acceptance():
    nodes = _nodes()
    # A renamed function no longer matches its reviewed selector.
    nodes[-1] = nodes[-1].replace("test_physical_mapscene_consumes_curved_arabic_plan_without_mutation",
                                  "test_physical_mapscene_consumes_curved_arabic_plan")
    problems = rdc.physical_problems(nodes)
    assert any("test_curved_labels.py::test_physical_mapscene_consumes_curved_arabic_plan_without_mutation: "
               "collected 0" in p for p in problems)
    # An added parametrization changes the total.
    assert any("reviewed total is 93" in p for p in rdc.physical_problems(_nodes() + ["tests/test_categoria_gpu.py::test_case[x]"]))


def _project(tmp_path, version="1.54.0", **overrides):
    files = {
        "Cargo.toml": f'[package]\nname = "forge3d"\nversion = "{version}"\n',
        "Cargo.lock": f'[[package]]\nname = "forge3d"\nversion = "{version}"\n',
        "pyproject.toml": f'[project]\nversion = "{version}"\n',
        "python/forge3d/__init__.py": f'__version__ = "{version}"\n',
    } | overrides
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_version_drift_fails(tmp_path):
    assert rdc.version_problems(rdc.declared_versions(_project(tmp_path))) == []
    drifted = _project(tmp_path, **{"python/forge3d/__init__.py": '__version__ = "1.53.1"\n'})
    problems = rdc.version_problems(rdc.declared_versions(drifted))
    assert problems and "python/forge3d/__init__.py=1.53.1" in problems[0]


def test_repository_versions_agree():
    assert rdc.version_problems(rdc.declared_versions(ROOT)) == []


def _certs(tmp_path, recorded):
    folder = tmp_path / "certs"
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps({"engine": {"wgsl_module_hashes": recorded}}))
    return folder


def test_changed_shader_include_fails_with_pixel_review_guidance(tmp_path):
    assembled = {"terrain.shadow_depth.shader": ["a" * 64], "terrain_pbr_pom.shader": ["b" * 64, "c" * 64]}
    clean = _certs(tmp_path, {"terrain.shadow_depth.shader": "a" * 64, "terrain_pbr_pom.shader": "c" * 64,
                              "text_overlay_shader": "d" * 64})
    problems, coverage = rdc.shader_problems(clean, assembled)
    assert problems == []
    assert coverage == {"covered": {"terrain.shadow_depth.shader": 1, "terrain_pbr_pom.shader": 1},
                        "uncovered": {"text_overlay_shader": 1}}
    # An include edit changes the assembled hash of every module using it.
    changed = {"terrain.shadow_depth.shader": ["e" * 64], "terrain_pbr_pom.shader": ["b" * 64, "c" * 64]}
    problems, _ = rdc.shader_problems(clean, changed)
    assert len(problems) == 1 and "terrain.shadow_depth.shader" in problems[0]
    assert "certificate-refresh.yml" in rdc.PIXEL_REVIEW


def test_missing_certificates_fail(tmp_path):
    problems, _ = rdc.shader_problems(tmp_path, {"x": ["0" * 64]})
    assert problems and "no committed certificates" in problems[0]


def _native_hashes():
    try:
        from forge3d import _forge3d
    except ImportError:
        return None
    return getattr(_forge3d, "_certificate_shader_hashes", None)


def test_installed_build_reproduces_its_own_assembly_hashes(tmp_path):
    """With an exact-head wheel, the native assembly hashes are the WGSL the build compiles."""
    native = _native_hashes()
    if native is None:
        pytest.skip("needs the native extension that exposes _certificate_shader_hashes")
    hashes = native()
    assert {"terrain_pbr_pom.shader", "terrain.shadow_depth.shader", "terrain_pbr_pom.aov.shader",
            "ibl.precompute.shader.brdf"} <= set(hashes)
    assert all(len(h) == 64 and int(h, 16) >= 0 for values in hashes.values() for h in values)
    assert len(hashes["terrain_pbr_pom.shader"]) == 2  # bindless and single-atlas variants
    # The AOV module keeps the AOV sections the beauty module strips.
    assert set(hashes["terrain_pbr_pom.aov.shader"]).isdisjoint(hashes["terrain_pbr_pom.shader"])
    assert "concordia.geometry.shader" in hashes
    certs = tmp_path / "certs"
    shutil.copytree(ROOT / rdc.CERTIFICATES, certs)
    _, coverage = rdc.shader_problems(certs, hashes)
    assert coverage["covered"]["terrain.shadow_depth.shader"] >= 1


# Hashes a physical render recorded (RTX 3070, Vulkan, run 49004640038 at
# a09beed7; the shader inputs at e8c01931 assemble identical WGSL). They are independent of the device-free assembly:
# the renderer registered them while compiling real pipelines.
OBSERVED_AT_E8C01931 = {
    "terrain.shadow_depth.shader": "8e9a74fc50117eed6bb829391598c8ca2a2bbb9c7d569056f2c94a672aea6173",
    "terrain_pbr_pom.aov.shader": "d9fdb3a986721d5ac824412200d9dc35cf575ef4d879e533a29ee1651919152a",
    "terrain_pbr_pom.shader": "2dff1c644168062df471fa5049f33945cc5608127f15b19118ebd080bf259c1b",
    "concordia.geometry.shader": "df0090512ccb01dd04c5f3f1a3dce4994acaedf2078908dddc88f601f5cdbd7f",
}
SHADER_TREE_AT_E8C01931 = "b332ba19261b1d4c3bc7fe77adde2daaf566b5605a337948ed0dc3a5ef13bc33"


# Inputs that decide the assembled WGSL text. When any changes, the recorded
# physical hashes below no longer describe this tree and the test skips.
SHADER_INPUTS = ("src/shaders", "src/shader_sources.rs", "src/shader_sources",
                 "src/terrain/renderer/interactive/shaders.rs")


def _shader_tree_hash() -> str:
    """Line-ending-independent hash of the shader assembly inputs."""
    import hashlib

    files = []
    for entry in SHADER_INPUTS:
        path = ROOT / entry
        files += sorted(path.rglob("*.*")) if path.is_dir() else [path] if path.exists() else []
    digest = hashlib.sha256()
    for path in sorted({f for f in files if f.suffix in (".wgsl", ".rs")},
                       key=lambda f: f.relative_to(ROOT).as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def test_device_free_assembly_matches_hashes_a_physical_render_recorded():
    native = _native_hashes()
    if native is None:
        pytest.skip("needs the native extension that exposes _certificate_shader_hashes")
    tree = _shader_tree_hash()
    if tree != SHADER_TREE_AT_E8C01931:
        pytest.skip("shader sources changed since the recorded physical render")
    hashes = native()
    for label, observed in OBSERVED_AT_E8C01931.items():
        assert observed in hashes[label], label
