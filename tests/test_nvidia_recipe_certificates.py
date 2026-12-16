"""The NVIDIA recipe-certificate lane verifies all 23 recipes and writes nothing."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts import run_nvidia_visual_acceptance as nva

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))


def _junit(path: Path, cases: list[tuple[str, str | None]]) -> Path:
    rows = "".join(
        f'<testcase classname="tests.test_recipe_goldens" name="test_recipe_goldens_render_and_match[{name}]">'
        + (f"<{outcome} message='x'/>" if outcome else "") + "</testcase>"
        for name, outcome in cases)
    path.write_text(f'<testsuites><testsuite name="pytest">{rows}</testsuite></testsuites>', encoding="utf-8")
    return path


def test_every_catalog_recipe_must_pass_once(tmp_path):
    names = [f"scene_{i}" for i in range(23)]
    assert nva.recipe_certificate_problems(_junit(tmp_path / "ok.xml", [(n, None) for n in names]), 23) == []
    short = _junit(tmp_path / "short.xml", [(n, None) for n in names[:22]])
    assert nva.recipe_certificate_problems(short, 23) == ["22 recipe certificate cases ran, the catalog has 23"]
    skipped = _junit(tmp_path / "skip.xml", [(n, "skipped" if n == "scene_3" else None) for n in names])
    assert nva.recipe_certificate_problems(skipped, 23) == ["test_recipe_goldens_render_and_match[scene_3] skipped"]
    repeated = _junit(tmp_path / "dup.xml", [(n, None) for n in names[:22]] + [(names[0], None)])
    assert "a recipe certificate case ran more than once" in nva.recipe_certificate_problems(repeated, 23)


@pytest.mark.parametrize("switch", nva.RECIPE_WRITE_SWITCHES)
def test_verification_refuses_any_write_switch(tmp_path, monkeypatch, switch):
    ran = []
    monkeypatch.setattr(nva.pytest, "main", lambda args: ran.append(args) or 0)
    environ = {switch: "1", "FORGE3D_RECIPE_GOLDEN_VARIANT": "nvidia-vulkan"}
    assert nva.run_recipe_certificates(tmp_path / "junit.xml", environ) == 2
    assert ran == [] and environ["FORGE3D_RECIPE_GOLDEN_VARIANT"] == "nvidia-vulkan"


def test_verification_compares_canonical_baselines_and_counts_the_catalog(tmp_path, monkeypatch):
    seen = {}

    def fake_main(args):
        seen["args"], seen["variant"] = args, environ.get("FORGE3D_RECIPE_GOLDEN_VARIANT")
        _junit(tmp_path / "junit.xml", [(f"s{i}", None) for i in range(3)])
        return 0

    environ = {"FORGE3D_RECIPE_GOLDEN_VARIANT": "nvidia-vulkan", "FORGE3D_UPDATE_RECIPE_CERTIFICATES": "0"}
    monkeypatch.setattr(nva.pytest, "main", fake_main)
    monkeypatch.setattr(nva, "recipe_catalog_size", lambda: 3)
    assert nva.run_recipe_certificates(tmp_path / "junit.xml", environ) == 0
    assert seen["variant"] is None and seen["args"][0] == nva.RECIPE_CERTIFICATE_TEST
    monkeypatch.setattr(nva, "recipe_catalog_size", lambda: 4)
    assert nva.run_recipe_certificates(tmp_path / "junit.xml", dict(environ)) == 1


def test_the_certificate_test_verifies_rather_than_bypasses():
    source = (ROOT / "tests/test_recipe_goldens.py").read_text(encoding="utf-8")
    body = source.split("def test_recipe_goldens_render_and_match", 1)[1].split("\ndef ", 1)[0]
    assert "_render_recipe_golden_pixels(tmp_path, spec)" in body
    assert "_emit_or_verify_certificate(spec)" in body
    assert "@pytest.mark.parametrize(\"spec\", RECIPE_GOLDENS" in source


def test_the_nvidia_job_runs_the_recipe_certificate_lane_without_write_switches():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  test-golden-images-nvidia:", 1)[1].split("\n  test-", 1)[0]
    if "--suite recipe-certificates" not in job:
        from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the NVIDIA job must verify every recipe certificate"
        pytest.skip("legacy workflow: recipe certificate lane not wired yet")
    step = job.split("- name: Verify every recipe certificate", 1)[1].split("\n      - name:", 1)[0]
    assert "run_nvidia_visual_acceptance.py --suite recipe-certificates" in step
    assert "assert_junit_zero_skips.py" in step
    assert "FORGE3D_UPDATE_RECIPE_CERTIFICATES: '0'" in step
    assert "continue-on-error" not in step
    for switch in ("FORGE3D_UPDATE_RECIPE_GOLDENS", "FORGE3D_CERT_SIGNING_KEY"):
        assert switch not in job
    # It runs after the adapter is proven physical NVIDIA Vulkan.
    assert job.index("--require-nvidia-vulkan") < job.index("--suite recipe-certificates")
