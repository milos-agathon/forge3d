"""F3DZ physical-GPU job contract (workflow text only; no engine import).

CI Preflight and ``scripts/check_contract_migration.py`` judge a candidate tree
through ``FORGE3D_CI_CONTRACT_ROOT``, so this module must not import forge3d.
"""
from __future__ import annotations

import os
from pathlib import Path

from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))


def test_physical_gpu_ci_contract_is_zero_skip_and_records_benchmark() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = workflow.split("  test-f3dz-gpu:", 1)[1].split(
        "\n  test-anamnesis-portability-seed:", 1
    )[0]
    leased = "needs: [build-wheel-windows, terrain-golden-paths, gpu-lease]" in job
    if leased:
        # The lease job serializes the physical GPU across workflow runs.
        assert "group: forge3d-nvidia-gpu" in job
    else:
        # Until the workflow change lands, the job keeps its legacy dependencies.
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the F3DZ GPU job must wait for the GPU lease"
        assert "needs: [build-wheel-windows, terrain-golden-paths]" in job
    assert "if: >-" in job
    assert "github.event_name == 'schedule'" in job
    assert "inputs.scope == 'full'" in job
    assert "inputs.scope == 'f3dz'" in job
    for forbidden in (
        "github.event_name == 'pull_request'",
        "github.event_name == 'push'",
        "run-physical",
        "needs.terrain-golden-paths.outputs.f3dz",
    ):
        assert forbidden not in job

    f3dz_paths = workflow.split("            f3dz:\n", 1)[1].split(
        "\n            anamnesis:\n", 1
    )[0]
    required_paths = (
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "pyproject.toml",
        "benches/f3dz_bench.rs",
        "python/forge3d/codec.py",
        "python/forge3d/__init__.py",
        "python/forge3d/_native.py",
        "python/forge3d/_gpu.py",
        "src/codec/**",
        "src/lib.rs",
        "src/core/mod.rs",
        "src/core/error.rs",
        "src/core/certificate.rs",
        "src/core/degradation.rs",
        "src/core/gpu.rs",
        "src/core/capabilities.rs",
        "src/core/resource_tracker.rs",
        "src/core/memory_tracker.rs",
        "src/core/shader_registry.rs",
        "src/core/shader_contract_runtime.rs",
        "src/core/provenance.rs",
        "src/core/memory_tracker/**",
        "src/py_functions/codec.rs",
        "src/py_functions/diagnostics.rs",
        "src/py_functions/mod.rs",
        "src/py_module/mod.rs",
        "src/py_module/functions.rs",
        "src/py_module/functions/codec.rs",
        "src/py_module/functions/diagnostics.rs",
        "src/shaders/f3dz_decode.wgsl",
        "scripts/install_compatible_wheel.py",
        "scripts/assert_junit_zero_skips.py",
        "tests/data/codec_corpus/**",
        "tests/_toml_compat.py",
        "tests/test_f3dz_codec.py",
    )
    for path in required_paths:
        assert f"              - '{path}'" in f3dz_paths
    excluded_paths = (
        "docs/formats/f3dz.md",
        "tools/f3dz_determinism_report.py",
        ".cargo/**",
        "scripts/terrain_ci_probe.py",
        "src/terrain/cog/cog_reader.rs",
        "src/terrain/stream/height.rs",
        "python/forge3d/__init__.pyi",
    )
    for path in excluded_paths:
        assert f"              - '{path}'" not in f3dz_paths
    for workflow_path in (
        ".github/workflows/ci.yml",
        ".github/workflows/build-wheel.yml",
    ):
        assert f"              - '{workflow_path}'" in f3dz_paths
    assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in job
    assert "FORGE3D_REQUIRE_F3DZ_GPU: '1'" in job
    assert "python scripts/terrain_ci_probe.py" not in job
    assert "python -m pytest tests/test_f3dz_codec.py" in job
    assert "scripts/assert_junit_zero_skips.py" in job
    assert "cargo bench --bench f3dz_bench" in job
    assert "rustup default stable" in job
    assert "rust-toolchain.txt" in job
    assert job.index("rustup default stable") < job.index(
        "cargo bench --bench f3dz_bench"
    )
    benchmark = job.split(
        "      - name: Record separate source benchmark (nightly/full only)", 1
    )[1].split("\n      - name: Upload F3DZ physical-GPU evidence", 1)[0]
    assert "github.event_name == 'schedule'" in benchmark
    assert "inputs.scope == 'full'" in benchmark
    assert "source-benchmark-not-installed-wheel-acceptance" in benchmark
    assert "benchmark-provenance.json" in benchmark
    assert "f3dz-physical-gpu-evidence" in job
    assert "Get-PSDrive -PSProvider FileSystem" in job
    assert "Sort-Object Free -Descending" in job
    assert (
        '$scratchScope = "$env:GITHUB_RUN_ID-$env:GITHUB_RUN_ATTEMPT-$env:GITHUB_JOB"'
        in job
    )
    assert "FORGE3D_F3DZ_SCRATCH_DIR" in job
    assert '"CARGO_TARGET_DIR=$targetDir"' in job
    assert "name: Clean F3DZ build scratch" in job
    assert "(Split-Path -Leaf $parentDir) -ne 'forge3d-ci-scratch'" in job
    assert job.index("name: Upload F3DZ physical-GPU evidence") < job.index(
        "name: Clean F3DZ build scratch"
    )
