"""Early release drift checks: versions, physical case inventory, shader hashes."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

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


def test_shader_coverage_separates_covered_and_uncovered_labels(tmp_path):
    assembled = {"terrain.shadow_depth.shader": ["a" * 64], "terrain_pbr_pom.shader": ["b" * 64, "c" * 64]}
    clean = _certs(tmp_path, {"terrain.shadow_depth.shader": "a" * 64, "terrain_pbr_pom.shader": "c" * 64,
                              "text_overlay_shader": "d" * 64})
    problems, coverage = rdc.shader_problems(clean, assembled)
    assert problems == []
    assert coverage == {"covered": {"terrain.shadow_depth.shader": 1, "terrain_pbr_pom.shader": 1},
                        "uncovered": {"text_overlay_shader": 1}}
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
    assert coverage["covered"]["concordia.taa.shader"] >= 2


# The geometry shader the CONCORDIA certificate records, and one include it
# uses. The pure Rust builders (scripts/nephele_shader_builders.py) compile and
# execute the production assembly functions of a source tree, so an edited
# include is assembled exactly as a rebuilt wheel would assemble it.
GEOMETRY = "concordia.geometry.shader"
GEOMETRY_INCLUDE = Path("src/shaders/concordia_surface.wgsl")


def _shader_hash(source: str) -> str:
    """``shader_registry::shader_source_hash``: SHA-256 of LF-normalised WGSL."""
    import hashlib

    return hashlib.sha256(source.replace("\r\n", "\n").encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def shader_target():
    # Each source tree gets its own scratch crate. Let Cargo reuse unchanged
    # dependencies, then discard our target unless the caller supplied one.
    if "CARGO_TARGET_DIR" in os.environ:
        yield os.environ["CARGO_TARGET_DIR"]
    else:
        with TemporaryDirectory(prefix="shader-target-") as target:
            yield target


def _assemble_geometry(root: Path, target: str) -> list[str]:
    from scripts.nephele_shader_analyzer import _assignment, _balanced
    from scripts.nephele_shader_builders import execute_builders

    # terrain_source(false), terrain_source(true): the two certificate variants.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CARGO_TARGET_DIR", target)
        sources = execute_builders(root, _balanced, _assignment)["terrain_source"]
    return [_shader_hash(source) for source in sources]


@pytest.fixture(scope="module")
def clean_geometry(shader_target) -> tuple[str, ...]:
    return tuple(_assemble_geometry(ROOT, shader_target))


@pytest.mark.slow
def test_real_include_edit_fails_the_shader_check_with_pixel_review_guidance(
    tmp_path, monkeypatch, capsys, clean_geometry, shader_target,
):
    """Edit an include in a copy of the tree, rerun the production assembly, run the check."""
    clean = list(clean_geometry)
    certificates = ROOT / rdc.CERTIFICATES
    # Current, independent comparison: the signed certificates hold hashes a
    # physical render registered while compiling real pipelines. This tree's
    # production assembly must reproduce every one of them.
    problems, coverage = rdc.shader_problems(certificates, {GEOMETRY: clean})
    assert coverage["covered"].get(GEOMETRY, 0) >= 1, coverage
    assert problems == [], problems

    tree = tmp_path / "tree"
    shutil.copytree(ROOT / "src", tree / "src")
    shutil.copy2(ROOT / "Cargo.lock", tree / "Cargo.lock")
    include = tree / GEOMETRY_INCLUDE
    include.write_text(include.read_text(encoding="utf-8")
                       + "\nfn release_drift_probe() -> f32 {\n    return 0.5;\n}\n", encoding="utf-8")
    edited = _assemble_geometry(tree, shader_target)
    assert set(edited).isdisjoint(clean), "the include edit must change both assembled variants"

    problems, _ = rdc.shader_problems(certificates, {GEOMETRY: edited})
    assert problems and all(GEOMETRY in problem for problem in problems), problems
    monkeypatch.setattr(rdc, "assembled_hashes", lambda: {GEOMETRY: edited})
    assert rdc.main(["shaders"]) == 1
    output = capsys.readouterr().out
    assert f"::error::shaders: mapscene_concordia.json: {GEOMETRY} recorded" in output
    assert f"::error::shaders: {rdc.PIXEL_REVIEW}" in output
    assert "shaders: FAIL" in output


@pytest.mark.slow
def test_installed_build_assembles_what_the_source_builders_assemble(request):
    """The exact-head wheel's assembly and the source builders agree on this tree."""
    native = _native_hashes()
    if native is None:
        pytest.skip("needs the native extension that exposes _certificate_shader_hashes")
    # A standalone run without the native extension should skip before building.
    assert sorted(native()[GEOMETRY]) == sorted(request.getfixturevalue("clean_geometry"))
