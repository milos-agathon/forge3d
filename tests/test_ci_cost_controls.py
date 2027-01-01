from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path

import yaml

from tests._workflow_yaml import _parse_workflow, load_workflow


ROOT = Path(
    os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1])
)
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW  # noqa: E402


def _unwrap(text: str) -> str:
    """Drop one pair of parentheses that encloses the whole expression."""
    if not (text.startswith("(") and text.endswith(")")):
        return text
    depth = 0
    for index, char in enumerate(text):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0 and index < len(text) - 1:
            return text
    return text[1:-1]


def _gpu_scope(condition: str) -> str:
    """The scope selection of a GPU job condition.

    A GPU job must also end with the rerun admission of
    ``scripts/gpu_reservation.py`` (``&& (RERUN_ADMISSION)``); only the legacy
    phase of a contract migration accepts a condition without it.
    """
    text = " ".join(str(condition).split())
    try:
        from scripts.gpu_reservation import RERUN_ADMISSION
    except ImportError:
        RERUN_ADMISSION = None
    if RERUN_ADMISSION:
        suffix = f" && ({' '.join(RERUN_ADMISSION.split())})"
        if text.endswith(suffix):
            return _unwrap(text[: -len(suffix)])
    assert ACCEPT_LEGACY_RELEASE_WORKFLOW, f"GPU job condition lacks the rerun admission: {text}"
    return text

ISOLATED_PYTHON_ACTION = "./.github/actions/isolated-python"
UPLOAD_STEP = re.compile(
    r"(?ms)^      - (?:name|uses):.*?"
    r"(?=^      - (?:name|uses):|^  [A-Za-z0-9_-]+:|\Z)"
)


class _UniqueKeyLoader(yaml.BaseLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key ({key})",
                    key_node.start_mark,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _gpu_needs(needs: list[str]) -> list[list[str]]:
    """GPU jobs also need the reservation lease; legacy lists only during migration."""
    accepted = [[*needs, "gpu-lease"]]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW:
        accepted.append(needs)
    return accepted


def _drift_needs(needs: str) -> list:
    """Expensive hosted jobs also wait for the drift checks; preflight alone only during migration."""
    return [[needs, "release-drift"], *([needs] if ACCEPT_LEGACY_RELEASE_WORKFLOW else [])]


def _workflow(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _workflow_data(name: str) -> dict:
    data = load_workflow(_workflow(name))
    assert isinstance(data, dict), f"{name} is not a workflow mapping"
    assert isinstance(data.get("jobs"), dict), f"{name} has no jobs mapping"
    return data


def test_workflow_data_is_isolated_and_follows_file_changes(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    folder = tmp_path / ".github" / "workflows"
    folder.mkdir(parents=True)
    path = folder / "test.yml"
    path.write_text("jobs: {build: {steps: [one]}}", encoding="utf-8")
    _workflow_data(path.name)["jobs"]["build"]["steps"].append("local")
    hits = _parse_workflow.cache_info().hits
    assert _workflow_data(path.name)["jobs"]["build"]["steps"] == ["one"]
    assert _parse_workflow.cache_info().hits == hits + 1
    path.write_text("jobs: {build: {steps: [two]}}", encoding="utf-8")
    assert _workflow_data(path.name)["jobs"]["build"]["steps"] == ["two"]


def test_anamnesis_public_scene_lane_enables_verified_windows_terrain() -> None:
    job = _workflow_data("ci.yml")["jobs"]["test-anamnesis-hermeticity"]
    assert job["runs-on"] == ["self-hosted", "Windows", "X64", "forge3d-gpu", "gpu-nvidia"]
    assert job["env"]["FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN"] == "1"
    assert job["env"]["FORGE3D_TEST_INSTALLED_WHEEL"] == "1"
    steps = job["steps"]
    hardware = next(step for step in steps if "--require-nvidia-vulkan" in step.get("run", ""))
    runtime = next(step for step in steps if step.get("name") == "Require public scene terrain runtimes")
    acceptance = next(step for step in steps if "test_native_production_10000_mutations" in step.get("run", ""))
    assert steps.index(hardware) < steps.index(runtime) < steps.index(acceptance)
    for probe in ("_terrain_renderer_runtime_available", "terrain_rendering_available"):
        assert f"if not {probe}():" in runtime["run"]
    assert "raise SystemExit" in runtime["run"]
    assert "exit $LASTEXITCODE" in runtime["run"]
    assert "test_public_scene_600_frame_acceptance" in acceptance["run"]
    assert "test_public_scene_600_frame_fresh_process_acceptance" in acceptance["run"]
    assert "test_native_provenance_feedback_survives_normal_derivatives" in acceptance["run"]
    assert "assert_junit_zero_skips.py" in acceptance["run"]
    for step in (hardware, runtime, acceptance):
        assert "continue-on-error" not in step
    assert "continue-on-error" not in job


def test_paths_filter_literals_are_valid_yaml_without_duplicate_keys() -> None:
    workflow = _workflow("ci.yml")
    steps = re.findall(
        r"(?ms)^      - .*?uses: dorny/paths-filter@v3.*?(?=^      - |^  \S|\Z)",
        workflow,
    )
    assert steps, "ci.yml has no dorny/paths-filter steps"
    for step in steps:
        match = re.search(
            r"(?ms)^          filters: \|\n(?P<body>(?:^ {12}.*(?:\n|\Z))*)",
            step,
        )
        assert match, "dorny/paths-filter step has no literal filters mapping"
        filters = yaml.load(
            textwrap.dedent(match.group("body")), Loader=_UniqueKeyLoader
        )
        assert isinstance(filters, dict) and filters


def _job(workflow: str, name: str) -> str:
    match = re.search(
        rf"(?ms)^  {re.escape(name)}:.*?(?=^  [A-Za-z0-9_-]+:|\Z)",
        workflow,
    )
    assert match, f"missing workflow job: {name}"
    return match.group()


def _artifact_step(workflow: str, artifact: str) -> str:
    for step in _upload_steps(workflow):
        if re.search(rf"(?m)^\s+name: {re.escape(artifact)}$", step):
            return step
    raise AssertionError(f"missing artifact upload: {artifact}")


def _upload_steps(workflow: str) -> list[str]:
    return [
        step
        for step in UPLOAD_STEP.findall(workflow)
        if "uses: actions/upload-artifact@v4" in step
    ]


def test_ci_cost_controls_are_scoped_and_retained() -> None:
    workflow = _workflow("ci.yml")
    jobs = _workflow_data("ci.yml")["jobs"]
    tessella_enabled = "test-tessella-gpu" in jobs

    concurrency = re.search(r"(?ms)^concurrency:\n.*?(?=^env:)", workflow)
    assert concurrency
    body = concurrency.group()
    assert "format('pr-{0}', github.event.pull_request.number)" in body
    assert "format('manual-{0}', github.ref_name)" in body
    assert "format('run-{0}', github.run_id)" in body
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request'" in body

    trigger = workflow.split("\npermissions:", 1)[0]
    assert "types: [opened, synchronize, reopened, ready_for_review]" in trigger
    assert "labeled" not in trigger
    assert "unlabeled" not in trigger
    scopes = ["core", "full", "determinism", "m06", "f3dz", "anamnesis", "helios", "metal"]
    if tessella_enabled:
        scopes.append("tessella")
    for scope in scopes:
        assert f"          - {scope}" in trigger

    preflight = _job(workflow, "preflight")
    assert "name: Checkout trusted CI contracts" in preflight
    live_base_ref = (
        "ref: ${{ github.event_name == 'pull_request' && "
        "format('refs/heads/{0}', github.base_ref) || github.sha }}"
    )
    assert preflight.count(live_base_ref) == 1
    assert "name: Snapshot live policy base" in preflight
    assert "id: policy-base" in preflight
    assert 'echo "sha=$(git rev-parse HEAD)" >> "$GITHUB_OUTPUT"' in preflight
    assert "name: Resolve protected policy base for manual acceptance" in preflight
    assert "POLICY_BRANCH: ${{ github.event.repository.default_branch }}" in preflight
    assert 'refs/remotes/origin/${POLICY_BRANCH}' in preflight
    assert "ref: ${{ steps.policy-base.outputs.sha }}" in preflight
    assert "path: .ci-contracts" in preflight
    assert "POLICY_BASE_SHA: ${{ steps.policy-base.outputs.sha }}" in preflight
    assert 'test "$(git rev-parse HEAD)" = "$POLICY_BASE_SHA"' in preflight
    assert 'git config --local user.name "github-actions[bot]"' in preflight
    assert (
        "git config --local user.email "
        '"41898282+github-actions[bot]@users.noreply.github.com"' in preflight
    )
    assert 'git merge --no-commit --no-ff "$PR_HEAD_SHA"' in preflight
    assert 'test "$(git rev-parse MERGE_HEAD)" = "$PR_HEAD_SHA"' in preflight
    assert "name: Materialize manual-dispatch candidate tree" in preflight
    assert "CANDIDATE_HEAD_SHA: ${{ github.sha }}" in preflight
    assert 'git merge --no-commit --no-ff "$CANDIDATE_HEAD_SHA"' in preflight
    assert 'test "$(git rev-parse MERGE_HEAD)" = "$CANDIDATE_HEAD_SHA"' in preflight
    assert "working-directory: .ci-contracts" in preflight
    assert "FORGE3D_CI_CONTRACT_ROOT: ${{ github.workspace }}" in preflight
    assert "PYTHONPATH: ${{ github.workspace }}/.ci-contracts" in preflight
    assert "tests/test_ci_cost_controls.py" in preflight
    assert "tests/test_ci_lfs_fanout.py" in preflight
    assert "tests/test_determinism_matrix.py" in preflight
    for job_name in (
        "prepare-lfs-fixtures",
        "terrain-golden-paths",
        "build-wheel-windows",
        "build-wheel-linux",
        "build-wheel-macos",
        "build-wheel-linux-arm",
        "build-docs",
    ):
        assert "needs: preflight" in _job(workflow, job_name)
    for job_name in ("test-rust", "test-orbis-wasm"):
        assert jobs[job_name]["needs"] in _drift_needs("preflight"), job_name

    for platform in ("windows", "linux", "macos", "linux-arm"):
        job = _job(workflow, f"build-wheel-{platform}")
        assert "uses: ./.github/workflows/build-wheel.yml" in job
        assert f"artifact: wheels-{platform}" in job

    core = _job(workflow, "test-python-core")
    assert "runner: ubuntu-latest" in core
    assert "python_versions: '[\"3.11\"]'" in core
    assert "test_mode: full" in core
    for job_name in (
        "test-python-compat-linux",
        "test-python-compat-windows",
        "test-python-compat-macos",
    ):
        assert "test_mode: compatibility" in _job(workflow, job_name)
    assert 'python_versions: \'["3.10", "3.13"]\'' in _job(
        workflow, "test-python-compat-linux"
    )
    for job_name in (
        "test-python-full-linux",
        "test-python-full-windows",
        "test-python-full-macos",
    ):
        job = _job(workflow, job_name)
        assert "github.event_name == 'schedule'" in job
        assert "inputs.scope == 'full'" in job
        assert 'python_versions: \'["3.10", "3.11", "3.12", "3.13"]\'' in job

    assert "retention-days: 1" in _artifact_step(
        _job(workflow, "prepare-lfs-fixtures"), "lfs-fixture-bundles"
    )
    wheel_workflow = _workflow("build-wheel.yml")
    assert "retention-days: 1" in _artifact_step(
        _job(wheel_workflow, "build"), "${{ inputs.artifact }}"
    )
    for job, artifact in (
        ("test-terminus-fuzz", "terminus-fuzzer-evidence"),
        ("test-golden-images", "golden-lane-marker"),
        ("test-golden-images", "visual-golden-diffs"),
    ):
        assert "retention-days: 7" in _artifact_step(_job(workflow, job), artifact)

    physical_artifacts = [
        ("test-substratia-gpu", "substratia-metal-diagnostic-evidence"),
        ("test-golden-images-nvidia", "visual-gpu-evidence"),
        ("test-substratia-gpu-nvidia", "substratia-nvidia-physical-gpu-evidence"),
        ("test-m06-full-geospatial-viewer", "m06-full-geospatial-viewer-evidence"),
        ("test-f3dz-gpu", "f3dz-physical-gpu-evidence"),
        ("test-anamnesis-portability-seed", "anamnesis-physical-portable-store"),
        ("test-anamnesis-portability", "anamnesis-portability-evidence"),
        ("test-anamnesis-production", "anamnesis-production-evidence"),
        ("test-anamnesis-hermeticity", "anamnesis-hermeticity-evidence"),
    ]
    if "test-anamnesis-restoration" in jobs or not ACCEPT_LEGACY_RELEASE_WORKFLOW:
        physical_artifacts.append(("test-anamnesis-restoration", "anamnesis-restoration-evidence"))
    if tessella_enabled:
        physical_artifacts.append(
            ("test-tessella-gpu", "tessella-physical-gpu-evidence")
        )
    if "test-helios-gpu" in jobs:
        physical_artifacts.extend(
            [
                (
                    "test-helios-rust-conservative",
                    "helios-rust-conservative-${{ github.run_id }}-${{ github.run_attempt }}",
                ),
                ("test-helios-gpu", "helios-physical-gpu-evidence"),
            ]
        )
    for job, artifact in physical_artifacts:
        assert "retention-days: 90" in _artifact_step(_job(workflow, job), artifact)

    assert "inputs.scope != 'metal'" in jobs["build-wheel-windows"]["if"]
    metal_enabled = """contains(fromJSON('["1", "true"]'), vars.FORGE3D_RUN_METAL_DIAGNOSTIC)"""
    macos_wheel = " ".join(jobs["build-wheel-macos"]["if"].split())
    assert f"(inputs.scope == 'metal' && {metal_enabled})" in macos_wheel
    for diagnostic in ("test-golden-images", "test-substratia-gpu"):
        metal = jobs[diagnostic]
        assert metal["runs-on"] == "macos-15"
        assert metal["continue-on-error"] == "true"
        assert "inputs.scope == 'metal'" in metal["if"]
        assert metal_enabled in metal["if"]
        assert diagnostic not in jobs["pr-core-success"]["needs"]
        assert diagnostic not in jobs["full-acceptance-summary"]["needs"]

    substratia = _job(workflow, "test-substratia-gpu")
    assert "inputs.scope == 'full'" in substratia
    assert "FORGE3D_ALLOW_SOFTWARE_GOLDENS" not in substratia
    assert "substratia_evidence_report.py" in substratia

    visual_nvidia = _job(workflow, "test-golden-images-nvidia")
    substratia_nvidia = _job(workflow, "test-substratia-gpu-nvidia")
    for job in (visual_nvidia, substratia_nvidia):
        assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in job
        assert "inputs.scope == 'full'" in job
        assert "WGPU_BACKEND: vulkan" in job
        assert "--require-nvidia-vulkan" in job
        assert "FORGE3D_ALLOW_SOFTWARE_GOLDENS" not in job
    assert "name: wheels-windows" in visual_nvidia
    assert "name: wheels-windows" in substratia_nvidia
    assert "substratia_evidence_report.py" in substratia_nvidia

    assert "sphinx" not in workflow.lower()
    assert "name: documentation" not in workflow
    assert "  build-docs:" in workflow
    assert "cargo doc --workspace" in _job(workflow, "build-docs")

    assert "refresh-recipe-certificates" not in workflow
    certificate = _workflow("certificate-refresh.yml")
    certificate_trigger = certificate.split("\npermissions:", 1)[0]
    assert "  workflow_dispatch:" in certificate_trigger
    assert "  push:" not in certificate_trigger
    assert "  pull_request:" not in certificate_trigger
    assert certificate.count("uses: ./.github/workflows/build-wheel.yml") == 1
    assert "artifact: certificate-refresh-wheel-windows" in certificate
    assert "--require-nvidia-vulkan" in certificate
    assert "ref: ${{ github.sha }}" in certificate
    assert "github.ref == 'refs/heads/main'" in certificate
    assert "github.ref_protected" in certificate
    assert "environment: production-signing" in certificate
    # Certificate refresh shares the NVIDIA runner lock with GPU ci.yml runs.
    assert "group: forge3d-nvidia-gpu" in certificate or (
        ACCEPT_LEGACY_RELEASE_WORKFLOW and "group: certificate-refresh-production" in certificate)
    assert "retention-days: 90" in _artifact_step(
        _job(certificate, "refresh"), "refreshed-recipe-certificates"
    )


def test_fast_contract_requires_both_lanes_before_core_success() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    fast = jobs["test-fast-contract"]
    assert fast["needs"] == "preflight"
    assert set(fast["strategy"]["matrix"]["lane"]) == {"rust", "python"}
    assert fast["strategy"]["fail-fast"] == "false"
    assert not fast.get("continue-on-error")
    assert not any(step.get("continue-on-error") for step in fast["steps"])
    cache = next(s for s in fast["steps"] if s.get("uses", "").startswith("Swatinem/rust-cache@"))
    assert cache["with"]["key"] == "${{ matrix.lane }}"
    assert cache["with"]["save-if"] == "${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }}"
    commands = {
        lane: "\n".join(
            step.get("run", "") for step in fast["steps"]
            if step.get("if") == f"matrix.lane == '{lane}'"
        )
        for lane in ("rust", "python")
    }
    assert "cargo fmt --check" in commands["rust"]
    assert "cargo forge3d-clippy" in commands["rust"]
    assert "cargo check --locked --features resurgam-test-hooks" in commands["rust"]
    assert "maturin develop --config .cargo/fast-contract.toml" in commands["python"]
    config = (ROOT / ".cargo/fast-contract.toml").read_text(encoding="utf-8")
    assert "[profile.dev.package.lyon_tessellation]\nopt-level = 2" in config
    assert "scripts/ci_pytest_lane.py --profile fast" in commands["python"]
    setup = next(step for step in fast["steps"] if step.get("name") == "Install system and lane dependencies")
    assert setup["env"]["LANE"] == "${{ matrix.lane }}"
    assert "pytest-xdist" in setup["run"] and "pyyaml" in setup["run"]
    assert fast["steps"].index(setup) < fast["steps"].index(cache)
    assert setup["env"]["TOOLCHAIN"] == "1.97.1"
    assert 'wait "$apt_pid"' in setup["run"]
    assert setup["run"].index('wait "$rust_pid"') < setup["run"].index('rustup default "$TOOLCHAIN"')
    assert 'echo "CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}" >> "$GITHUB_ENV"' in setup["run"]
    assert "-n 4 --dist worksteal" in commands["python"]
    assert "tests/test_label_optimal_solver.py" in commands["python"]
    assert "tests/test_cartographer_prime_evidence.py" in commands["python"]
    assert "scripts/assert_junit_zero_skips.py" in commands["python"]
    gate = jobs["pr-core-success"]
    assert set(gate["needs"]) == {"preflight", "test-fast-contract"}
    assert "test '${{ needs.test-fast-contract.result }}' = success" in gate["steps"][0]["run"]


def test_manual_core_executes_the_native_bidi_corpus() -> None:
    job = _workflow_data("ci.yml")["jobs"]["test-fast-contract"]
    step = next((s for s in job["steps"] if s.get("name") == "Run native bidi conformance on manual core"), None)
    assert step is not None
    assert step["if"] == (
        "matrix.lane == 'rust' && github.event_name == 'workflow_dispatch' && inputs.scope == 'core'"
    )
    assert "scripts/run_isolated_rust_checks.py" in step["run"]
    assert "--isolated-checks labels::shape::bidi::conformance::bidi_conformance_corpus" in step["run"]
    shape = (ROOT / "src/labels/shape/mod.rs").read_text(encoding="utf-8")
    bidi = (ROOT / "src/labels/shape/bidi.rs").read_text(encoding="utf-8")
    corpus = (ROOT / "src/labels/shape/bidi_conformance_tests.rs").read_text(encoding="utf-8")
    assert "pub mod bidi;" in shape
    assert '#[path = "bidi_conformance_tests.rs"]' in bidi
    assert "mod conformance;" in bidi
    assert "fn bidi_conformance_corpus()" in corpus


def test_only_the_small_core_jobs_can_run_on_pr_or_push_events() -> None:
    """Any new CI job is acceptance-only until this allowlist is reviewed."""
    workflow = _workflow("ci.yml")
    jobs = _workflow_data("ci.yml")["jobs"]
    routine = {"preflight", "test-fast-contract", "pr-core-success"}
    assert routine <= set(jobs)

    assert jobs["preflight"].get("if") is None
    assert jobs["test-fast-contract"].get("if") is None
    assert jobs["pr-core-success"].get("if") == "always()"

    wasm = _job(workflow, "test-orbis-wasm")
    assert "targets: wasm32-unknown-unknown" in wasm
    assert "actions/setup-node@v4" in wasm
    assert "tests/test_orbis_wasm_contract.py -m wasm" in wasm
    assert "scripts/assert_junit_zero_skips.py orbis-wasm-junit.xml" in wasm
    assert "github.event_name == 'schedule'" in wasm
    assert "inputs.scope == 'full'" in wasm
    acceptance = _job(workflow, "full-acceptance-summary")
    assert "test-orbis-wasm" in acceptance.split("\n    runs-on:", 1)[0]
    assert "needs.test-orbis-wasm.result" in acceptance

    for name, job in jobs.items():
        if name in routine:
            continue
        condition = str(job.get("if", ""))
        assert condition, f"{name} lacks an explicit acceptance-only condition"
        assert "github.event_name == 'pull_request'" not in condition, name
        assert "github.event_name == 'push'" not in condition, name
        assert "run-physical" not in condition, name
        assert (
            "github.event_name == 'schedule'" in condition
            or "github.event_name == 'workflow_dispatch'" in condition
        ), f"{name} is not routed through schedule or explicit dispatch"


def test_slow_python_prefetches_locked_crates_only_for_the_runner() -> None:
    steps = _workflow_data("ci.yml")["jobs"]["test-python-slow"]["steps"]
    [fetch] = [step for step in steps if "cargo fetch" in step.get("run", "")]
    slow = next(step for step in steps if "--slow-lane" in step.get("run", ""))
    assert steps.index(fetch) < steps.index(slow)
    assert fetch["run"].split() == ["cargo", "fetch", "--locked", "--target", "host-tuple"]
    assert "continue-on-error" not in fetch


def test_aether_closure_lane_is_explicit_and_optional_on_metal() -> None:
    workflow = _workflow("ci.yml")
    golden = _job(workflow, "test-golden-images")
    probe = (ROOT / "scripts" / "terrain_ci_probe.py").read_text(encoding="utf-8")

    # VirtualGpu and software adapters may be useful development paths, but they
    # are not physical-Metal closure evidence.
    assert 'PHYSICAL_DEVICE_TYPES = {"discretegpu", "integratedgpu"}' in probe
    assert 'args.mode in {"sidera-metal", "aether-metal"}' in probe
    aether_branch = probe.split('if args.mode == "aether-metal":', 1)[1].split(
        "# Exit-code contract", 1
    )[0]
    assert "_adapter_is_physical_metal(probe)" in aether_branch
    assert "_smoke_render(args.mode)" in aether_branch
    assert 'write_evidence("failed")' in aether_branch
    assert "return 3" in aether_branch

    assert "python scripts/terrain_ci_probe.py --mode aether-metal" in golden
    assert "tests/test_atmosphere_spectral.py" in golden
    assert "tests/test_atmosphere_reference.py" in golden
    assert "tests/test_atmosphere_pt_reference.py" in golden
    assert "tests/test_atmosphere_golden.py" in golden
    assert 'python scripts/assert_junit_zero_skips.py "$junit"' in golden
    assert "FORGE3D_AETHER_PHYSICAL_METAL: '1'" in golden
    assert "FORGE3D_TEST_INSTALLED_WHEEL: '1'" in golden
    assert "aether_lane=absent" in golden
    assert "software execution does not prove physical Metal" in golden
    # Candidate acceptance must never receive production certificate material.
    assert "FORGE3D_CERT_SIGNING_KEY" not in golden
    assert "FORGE3D_REQUIRE_PRODUCTION_SIGNING" not in golden

    summary = _job(workflow, "full-acceptance-summary")
    # The protected NVIDIA lane is the required full-acceptance proof. Metal is
    # an explicitly opt-in diagnostic and therefore must not gate the summary.
    assert "needs.test-golden-images.outputs.aether_lane" not in summary
    assert "test-golden-images," not in summary.split("\n    runs-on:", 1)[0]


def test_rust_optimization_keeps_workspace_coverage_and_serial_execution() -> None:
    rust = _workflow_data("ci.yml")["jobs"]["test-rust"]
    assert rust["env"]["CARGO_PROFILE_TEST_DEBUG"] == "0"
    steps = {step.get("name"): step for step in rust["steps"]}
    portable = steps["Run cargo test (skip GPU-dependent tests)"]["run"]
    bake = steps["Run AETHER offline-bake acceptance tests"]["run"]
    assert "cargo test --workspace --features" in portable
    assert "--lib" not in portable
    assert "cargo test --workspace --lib " in bake
    for cmd in (portable, bake):
        assert "--config profile.test.package.forge3d.opt-level=1" in cmd
        assert "-- --test-threads=1" in cmd
    docs = steps["Run doctests (proves the MENSURA compile_fail contracts)"]["run"]
    assert "cargo test --doc --workspace" in docs
    # Default cargo test includes doctests. Select test targets explicitly,
    # then reuse their library build for the separate compile-fail checks.
    assert "--tests" in portable.split(" -- ", 1)[0].split()
    assert "--config profile.test.package.forge3d.opt-level=1" in docs
    assert docs.split("--features ")[1].split()[0] == portable.split("--features ")[1].split()[0]
    assert docs.endswith("-- --test-threads=2")


def test_aether_offline_bake_feature_is_explicit_in_acceptance_and_wheel() -> None:
    workflow = _workflow("ci.yml")
    rust_job = _job(workflow, "test-rust")
    golden_job = _job(workflow, "test-golden-images")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    maturin = pyproject.split("[tool.maturin]", 1)[1].split("\n[", 1)[0]

    assert "--features atmosphere-bake core::atmosphere" in rust_job
    assert "atmosphere-bake" in maturin
    assert "atmosphere_bake_luts(" in golden_job
    assert "assert h.precomputed is False" in golden_job
    assert "tests/test_atmosphere_lut_handoff.py" in golden_job


def test_publish_cost_controls_are_tag_only_and_retention_aware() -> None:
    workflow = _workflow("publish.yml")
    trigger = workflow.split("\npermissions:", 1)[0]
    assert "  pull_request:" not in trigger
    assert re.search(r"(?m)^  push:\n    tags:\n      - 'v\*'$", trigger)
    assert "  workflow_dispatch:" in trigger

    concurrency = re.search(r"(?ms)^concurrency:\n.*?(?=^jobs:)", workflow)
    assert concurrency
    assert "group: ${{ github.workflow }}-${{ github.ref }}" in concurrency.group()
    assert "cancel-in-progress: false" in concurrency.group()
    assert "queue: max" in concurrency.group()

    publish = _job(workflow, "publish")
    condition = re.search(r"(?m)^    if: (.+)$", publish)
    assert condition
    assert "startsWith(github.ref, 'refs/tags/v')" in condition.group(1)
    assert "github.event_name == 'push'" in condition.group(1)
    assert "github.event_name == 'workflow_dispatch'" in condition.group(1)
    assert "github.event.inputs.dry_run == 'false'" in condition.group(1)

    expected = "retention-days: ${{ startsWith(github.ref, 'refs/tags/v') && 90 || 1 }}"
    uploads = _upload_steps(workflow)
    assert uploads
    assert all(expected in upload for upload in uploads)


def test_determinism_cost_controls_keep_pr_cancellation_and_evidence() -> None:
    workflow = _workflow("determinism-matrix.yml")
    trigger = workflow.split("\npermissions:", 1)[0]
    assert "  workflow_call:" in trigger
    assert "  workflow_dispatch:" not in trigger
    assert "  push:" not in trigger
    assert "  pull_request:" not in trigger
    assert "maturin develop" not in workflow
    assert "PyO3/maturin-action" not in workflow
    assert "actions/download-artifact@v4" in workflow
    for family in ("run_render", "run_f3dz", "run_anamnesis"):
        assert family in trigger

    uploads = _upload_steps(workflow)
    assert uploads
    assert all("retention-days: 7" in upload for upload in uploads)
    for artifact in (
        "f3dz-determinism-${{ matrix.os }}",
        "determinism-hash-${{ matrix.leg }}",
        "determinism-hash-wasm",
        "anamnesis-store-linux",
        "anamnesis-hosted-consumer-evidence",
    ):
        _artifact_step(workflow, artifact)


def test_all_workflows_parse_and_local_reusable_calls_are_well_formed() -> None:
    workflow_dir = ROOT / ".github" / "workflows"
    parsed = {
        path.name: _workflow_data(path.name) for path in workflow_dir.glob("*.yml")
    }
    assert parsed

    allowed_call_keys = {
        "name",
        "uses",
        "with",
        "secrets",
        "strategy",
        "needs",
        "if",
        "permissions",
        "concurrency",
    }
    for caller_name, workflow in parsed.items():
        for job_name, job in workflow["jobs"].items():
            if not isinstance(job, dict):
                continue
            uses = job.get("uses", "")
            if not uses.startswith("./.github/workflows/"):
                continue
            assert set(job) <= allowed_call_keys, (
                f"{caller_name}:{job_name} uses unsupported keys for a reusable call: "
                f"{sorted(set(job) - allowed_call_keys)}"
            )
            target_name = Path(uses).name
            assert (
                target_name in parsed
            ), f"{caller_name}:{job_name} calls missing {uses}"
            target_on = parsed[target_name].get("on", {})
            assert (
                isinstance(target_on, dict) and "workflow_call" in target_on
            ), f"{caller_name}:{job_name} target {target_name} is not reusable"
            call_contract = target_on["workflow_call"] or {}
            declared_inputs = call_contract.get("inputs", {})
            provided_inputs = job.get("with", {}) or {}
            assert set(provided_inputs) <= set(declared_inputs), (
                f"{caller_name}:{job_name} passes unknown inputs to {target_name}: "
                f"{sorted(set(provided_inputs) - set(declared_inputs))}"
            )
            required_inputs = {
                name
                for name, contract in declared_inputs.items()
                if str(contract.get("required", "false")).casefold() == "true"
            }
            assert required_inputs <= set(provided_inputs), (
                f"{caller_name}:{job_name} omits required {target_name} inputs: "
                f"{sorted(required_inputs - set(provided_inputs))}"
            )
            for input_name, value in provided_inputs.items():
                input_type = declared_inputs[input_name].get("type")
                if input_type == "boolean" and not str(value).startswith("${{"):
                    assert str(value).casefold() in {
                        "true",
                        "false",
                    }, f"{caller_name}:{job_name} passes non-boolean {input_name}={value}"


def test_tessella_acceptance_is_absent_or_exactly_scoped() -> None:
    workflow = _workflow("ci.yml")
    paths = _job(workflow, "terrain-golden-paths")
    assert "tessella: ${{ steps.filter.outputs.tessella }}" in paths
    assert "            tessella:" in paths

    baseline_paths = (
        "src/terrain/renderer/virtual_texture.rs",
        "src/core/feedback_buffer.rs",
        "src/core/screen_space_effects/hzb.rs",
        "src/shaders/hzb_build.wgsl",
        "tests/test_terrain_vt_pbr_families.py",
        "tests/test_tv20_virtual_texturing.py",
    )
    for path in baseline_paths:
        assert f"              - '{path}'" in paths

    # Main may reserve the classifier without running a TESSELLA lane. If a
    # candidate introduces one, admit only the exact fail-closed physical lane
    # and aggregate contract reviewed here.
    jobs = _workflow_data("ci.yml")["jobs"]
    tessella_jobs = []
    tessella_markers = baseline_paths + (
        "src/terrain/culling/two_phase.rs",
        "src/shaders/hzb_cull.wgsl",
        "scripts/tessella_evidence_contract.py",
        "scripts/tessella_evidence_provenance.py",
        "scripts/tessella_evidence_report.py",
        "scripts/tessella_evidence_thresholds.py",
        "tests/test_vt_out_of_core.py",
        "tests/test_hzb_culling.py",
        "tests/test_visibility_buffer.py",
        "tests/test_bc_encoders.py",
        "tests/test_flythrough_popping.py",
        "tests/test_vt_request_retention.py",
        "tests/test_tessella_certificate_evidence.py",
        "tests/test_tessella_evidence_report.py",
    )
    for name, body in jobs.items():
        if name == "terrain-golden-paths":
            continue
        serialized = yaml.safe_dump(body).casefold()
        physical_domain_job = "self-hosted" in serialized and any(
            marker in serialized for marker in tessella_markers
        )
        if (
            "tessella" in name.casefold()
            or "tessella" in serialized
            or physical_domain_job
        ):
            tessella_jobs.append(name)
    if "test-tessella-gpu" not in jobs:
        assert (
            tessella_jobs == []
        ), f"TESSELLA jobs require an explicit scoped contract: {tessella_jobs}"
        return

    assert tessella_jobs == ["test-tessella-gpu", "full-acceptance-summary"]

    for path in tessella_markers[len(baseline_paths) :]:
        assert f"              - '{path}'" in paths

    lane = jobs["test-tessella-gpu"]
    expected_condition = " ".join(
        """
        github.event_name == 'schedule' ||
        (github.event_name == 'workflow_dispatch' &&
         (inputs.scope == 'full' || inputs.scope == 'tessella'))
        """.split()
    )
    assert _gpu_scope(lane["if"]) == expected_condition
    assert lane["needs"] in _gpu_needs(["build-wheel-windows", "terrain-golden-paths"])
    assert lane["runs-on"] == [
        "self-hosted",
        "Windows",
        "X64",
        "forge3d-gpu",
        "gpu-nvidia",
    ]
    assert lane["timeout-minutes"] == "90"
    assert lane["env"]["WGPU_BACKEND"] == "vulkan"
    assert lane["env"]["FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN"] == "1"
    assert lane["env"]["FORGE3D_NO_BOOTSTRAP"] == "1"
    assert lane["env"]["FORGE3D_TEST_INSTALLED_WHEEL"] == "1"
    assert lane["env"]["FORGE3D_TESSELLA_REQUIRED_GPU"] == "1"

    lane_text = _job(workflow, "test-tessella-gpu")
    assert "ref: ${{ github.event.pull_request.head.sha || github.sha }}" in lane_text
    assert "--require-nvidia-vulkan" in lane_text
    assert "rustup default stable" in lane_text
    assert "rust-toolchain.txt" in lane_text
    assert lane_text.index("rustup default stable") < lane_text.index(
        "cargo test --release --lib"
    )
    assert (
        "terrain::clipmap::gpu_lod::tests::"
        "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras" in lane_text
    )
    assert (
        "terrain::culling::two_phase::tests::"
        "hzb_cull_shader_matches_the_cpu_occlusion_predicate" in lane_text
    )
    assert lane_text.count("--ignored --exact --nocapture") == 2
    acceptance_files = (
        "test_vt_out_of_core.py",
        "test_hzb_culling.py",
        "test_visibility_buffer.py",
        "test_bc_encoders.py",
        "test_flythrough_popping.py",
        "test_vt_request_retention.py",
        "test_tessella_certificate_evidence.py",
    )
    assert "scripts/tessella_evidence_report.py" in lane_text

    steps = lane["steps"]
    exact_head_steps = [
        step for step in steps if "TESSELLA checkout mismatch" in step.get("run", "")
    ]
    assert len(exact_head_steps) == 1
    exact_head_run = exact_head_steps[0]["run"]
    assert "git rev-parse HEAD" in exact_head_run
    assert "checked-out-head.txt" in exact_head_run
    assert "run-context.json" in exact_head_run

    acceptance_steps = [
        step for step in steps if "tests/test_vt_out_of_core.py" in step.get("run", "")
    ]
    assert len(acceptance_steps) == 1
    acceptance_run = acceptance_steps[0]["run"]
    for test_file in acceptance_files:
        assert test_file in acceptance_run
    assert '--junitxml="$junit"' in acceptance_run
    assert 'python scripts/assert_junit_zero_skips.py "$junit"' in acceptance_run
    assert "if ($pytestCode -ne 0) { exit $pytestCode }" in acceptance_run
    assert "exit $verifyCode" in acceptance_run

    evidence = _artifact_step(lane_text, "tessella-physical-gpu-evidence")
    assert "if: always()" in evidence
    assert "if-no-files-found: error" in evidence
    assert "retention-days: 90" in evidence

    summary = jobs["full-acceptance-summary"]
    assert "test-tessella-gpu" in summary["needs"]
    assert "always()" in summary["if"]
    assert "github.event_name == 'schedule'" in summary["if"]
    assert "github.event_name == 'workflow_dispatch'" in summary["if"]
    assert "github.event_name == 'pull_request'" not in summary["if"]
    assert "github.event_name == 'push'" not in summary["if"]
    assert "run-physical" not in summary["if"]

    enforcement_steps = [
        step for step in summary["steps"] if "check_selected()" in step.get("run", "")
    ]
    assert len(enforcement_steps) == 1
    enforcement_run = enforcement_steps[0]["run"]
    assert (
        "tessella_selected=\"${{ github.event_name == 'schedule' || "
        "(github.event_name == 'workflow_dispatch' && (inputs.scope == 'full' || "
        "inputs.scope == 'tessella')) }}\"" in enforcement_run
    )
    assert (
        'check_selected "$tessella_selected" '
        "'${{ needs.test-tessella-gpu.result }}' tessella-physical" in enforcement_run
    )


def test_physical_selection_truth_table_and_job_conditions() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]

    def normalize(value: str) -> str:
        return " ".join(value.split())

    def expected_condition(scope: str) -> str:
        return normalize(
            f"""
            github.event_name == 'schedule' ||
            (github.event_name == 'workflow_dispatch' &&
             (inputs.scope == 'full' || inputs.scope == '{scope}'))
            """
        )

    expected = {
        "test-m06-full-geospatial-viewer": expected_condition("m06"),
        "test-f3dz-gpu": expected_condition("f3dz"),
        "test-anamnesis-portability-seed": expected_condition("anamnesis"),
        "test-anamnesis-portability": expected_condition("anamnesis"),
        "test-anamnesis-production": expected_condition("anamnesis"),
        "test-anamnesis-hermeticity": expected_condition("anamnesis"),
    }
    if "test-anamnesis-restoration" in jobs or not ACCEPT_LEGACY_RELEASE_WORKFLOW:
        expected["test-anamnesis-restoration"] = expected_condition("anamnesis")
    if "test-tessella-gpu" in jobs:
        expected["test-tessella-gpu"] = expected_condition("tessella")
    for job_name, condition in expected.items():
        assert _gpu_scope(jobs[job_name]["if"]) == condition


def test_full_python_lane_records_measured_timings_and_skips(tmp_path) -> None:
    from scripts.summarize_python_lane import summarize

    workflow = _workflow_data("test-python-wheel.yml")
    job = workflow["jobs"]["test"]
    # Owner-approved hosted allowances: 35 or 45 minutes; physical Windows stays 90.
    physical_timeouts = (
        "${{ inputs.physical_windows_gpu && 90 || 35 }}",
        "${{ inputs.physical_windows_gpu && 90 || 45 }}",
    )
    assert job["timeout-minutes"] in ("35", *physical_timeouts)
    if job["timeout-minutes"] in physical_timeouts:
        option = workflow["on"]["workflow_call"]["inputs"]["physical_windows_gpu"]
        assert option["type"] == "boolean" and option["default"] == "false"
        assert job["runs-on"] == (
            '${{ inputs.physical_windows_gpu && fromJSON('
            '\'["self-hosted", "Windows", "X64", "forge3d-gpu", "gpu-nvidia"]\') || inputs.runner }}'
        )
        callers = _workflow_data("ci.yml")["jobs"]
        windows = callers["test-python-full-windows"]["with"]
        assert windows["physical_windows_gpu"] == "true"
        assert windows["test_mode"] == "full"
        for name, caller in callers.items():
            if name != "test-python-full-windows":
                assert "physical_windows_gpu" not in caller.get("with", {})
    run = next(step for step in job["steps"] if step.get("name") == "Run full default Python lane")
    assert "--durations=30 -rs --junitxml=python-full-junit.xml" in run["run"]
    record = next(step for step in job["steps"] if "summarize_python_lane.py" in step.get("run", ""))
    assert "always()" in record["if"]
    report = tmp_path / "junit.xml"
    report.write_text('<testsuites><testsuite><testcase classname="globe" name="constructor" time="0.01"><skipped message="explicit WARP omission"/></testcase><testcase classname="cpu" name="error_contract" time="2"><failure/></testcase></testsuite></testsuites>')
    text = summarize(report)
    assert "2 cases, 1 failures, 0 errors, 1 explicit skips" in text
    assert "explicit WARP omission" in text
    assert text.index("2.000s: cpu::error_contract") < text.index("0.010s: globe::constructor")
    assert "ABSENT" in summarize(tmp_path / "missing.xml")


def test_full_python_matrix_uses_the_required_exact_head_vtpack_fixture() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    fixture = jobs["build-vtpack-fixture"]
    assert fixture["strategy"]["matrix"]["runner"] == [
        "ubuntu-24.04", "windows-latest", "macos-latest"
    ]
    exact_head = "github.event.pull_request.head.sha || github.sha"
    assert fixture["steps"][0]["with"]["ref"] == "${{ " + exact_head + " }}"
    build = next(step for step in fixture["steps"] if "cargo build" in step.get("run", ""))
    assert "cargo build --locked --release --bin forge3d-vtpack" in build["run"]
    assert build["env"]["CARGO_PROFILE_RELEASE_LTO"] == "off"
    assert build["env"]["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] == "16"
    assert build["env"]["CARGO_PROFILE_RELEASE_OPT_LEVEL"] == "1"
    assert build["env"]["EXPECTED_HEAD"] == "${{ " + exact_head + " }}"
    assert 'test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"' in build["run"]
    upload = next(
        step for step in fixture["steps"] if step.get("uses") == "actions/upload-artifact@v4"
    )
    steps = _workflow_data("test-python-wheel.yml")["jobs"]["test"]["steps"]
    download = next(
        step for step in steps if step.get("name") == "Download exact VT-store fixture tool"
    )
    assert download["if"] == "inputs.prebuilt_vtpack"
    assert download["with"]["name"] == upload["with"]["name"].replace(exact_head, "inputs.ref")
    assert "build-vtpack-fixture" in jobs["full-acceptance-summary"]["needs"]
    for platform in ("linux", "windows", "macos"):
        matrix = jobs[f"test-python-full-{platform}"]
        condition = _gpu_scope(matrix["if"]) if platform == "windows" else " ".join(matrix["if"].split())
        assert condition == " ".join(fixture["if"].split())
        assert "build-vtpack-fixture" in matrix["needs"]
        assert matrix["with"]["prebuilt_vtpack"] == "true"
    assert "prebuilt_vtpack" not in jobs["test-python-core"]["with"]


def test_physical_vtpack_consumers_can_reuse_only_the_current_windows_fixture() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    producer = jobs["build-vtpack-fixture"]
    action = "./.github/actions/use-vtpack"
    for job, case in (
        ("test-anamnesis-hermeticity", "test_native_production_10000_mutations"),
        ("test-tessella-gpu", "tests/test_vt_out_of_core.py"),
    ):
        # Targeted dispatches have no matrix producer. They must still run.
        assert "build-vtpack-fixture" not in jobs[job]["needs"]
        steps = jobs[job]["steps"]
        [reuse] = [step for step in steps if step.get("uses") == action]
        assert reuse["if"] == producer["if"]
        assert "continue-on-error" not in reuse
        acceptance = next(step for step in steps if case in step.get("run", ""))
        assert steps.index(reuse) < steps.index(acceptance)

    spec = yaml.load((ROOT / action / "action.yml").read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    prepare, download, select = spec["runs"]["steps"]
    assert "mkdtemp" in prepare["run"]
    assert download["uses"] == "actions/download-artifact@v4"
    assert download["with"] == {
        "pattern": "vtpack-fixture-${{ runner.os }}-${{ github.sha }}",
        "path": "${{ steps.scratch.outputs.directory }}",
    }
    assert "FORGE3D_TEST_VTPACK" in select["run"]
    assert all("continue-on-error" not in step for step in spec["runs"]["steps"])


def test_full_windows_python_requires_physical_adapter_without_reducing_coverage() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    windows = jobs["test-python-full-windows"]
    assert windows["with"]["physical_windows_gpu"] == "true"
    assert windows["with"]["python_versions"] == '["3.10", "3.11", "3.12", "3.13"]'
    assert windows["with"]["test_mode"] == "full"
    assert windows["with"]["restore_lfs"] == "true"
    assert "test-python-full-windows" in jobs["full-acceptance-summary"]["needs"]
    assert "continue-on-error" not in windows
    for name, job in jobs.items():
        if name != "test-python-full-windows":
            assert "physical_windows_gpu" not in job.get("with", {})

    workflow = _workflow_data("test-python-wheel.yml")
    assert workflow["on"]["workflow_call"]["inputs"]["physical_windows_gpu"]["default"] == "false"
    job = workflow["jobs"]["test"]
    assert job["runs-on"] == (
        '${{ inputs.physical_windows_gpu && fromJSON('
        '\'["self-hosted", "Windows", "X64", "forge3d-gpu", "gpu-nvidia"]\') || inputs.runner }}'
    )
    steps = job["steps"]
    configure = next(step for step in steps if step.get("name") == "Configure physical Windows acceptance")
    assert configure["if"] == "inputs.physical_windows_gpu"
    for value in ("FORGE3D_TEST_INSTALLED_WHEEL=1", "FORGE3D_NO_BOOTSTRAP=1",
                  "FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN=1", "WGPU_BACKEND=vulkan", "WGPU_BACKENDS=vulkan",
                  "FORGE3D_DETERMINISM_TEST_BACKEND=vulkan"):
        assert value in configure["run"]
    probe = next(step for step in steps if step.get("name") == "Require physical NVIDIA Vulkan terrain adapter")
    assert probe["if"] == "inputs.physical_windows_gpu"
    assert "--require-nvidia-vulkan" in probe["run"]
    assert "exit $LASTEXITCODE" in probe["run"]
    assert "continue-on-error" not in probe
    full = next(step for step in steps if step.get("name") == "Run full default Python lane")
    assert steps.index(probe) < steps.index(full)
    assert full["if"] == "inputs.test_mode == 'full'"
    assert "scripts/ci_pytest_lane.py --profile full" in full["run"]
    assert full["run"].count("--deselect=") == 1  # Existing separately required D02 lane.
    assert "--ignore" not in full["run"] and " -k " not in full["run"]


def test_approved_physical_python_routing_has_a_required_nvidia_destination(
    tmp_path, monkeypatch
) -> None:
    from scripts.ci_required_nvidia_python import REQUIRED_CASES

    workflow = _workflow_data("test-python-wheel.yml")
    steps = workflow["jobs"]["test"]["steps"]
    route = next(
        step for step in steps if step.get("id") == "approved-nvidia-routing"
    )
    assert route["if"] == (
        "inputs.test_mode == 'full' && !inputs.physical_windows_gpu && "
        "(runner.os == 'Linux' || runner.os == 'macOS')"
    )
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    exec(compile(route["run"], "approved-nvidia-routing", "exec"), {})
    options = output.read_text(encoding="utf-8").removeprefix("args=").split()
    assert options == [f"--deselect={selector}" for selector in REQUIRED_CASES]
    assert sum(REQUIRED_CASES.values()) == 93
    full = next(step for step in steps if step.get("name") == "Run full default Python lane")
    assert full["run"].count("${{ steps.approved-nvidia-routing.outputs.args }}") == 1

    jobs = _workflow_data("ci.yml")["jobs"]
    physical = jobs["test-golden-images-nvidia"]
    names = [step.get("name") for step in physical["steps"]]
    routed = names.index("Run approved physical-only Python render cases")
    assert names.index("Require physical NVIDIA Vulkan terrain adapter") < routed
    assert "test-golden-images-nvidia" in jobs["full-acceptance-summary"]["needs"]
    step = physical["steps"][routed]
    assert "python -m scripts.ci_required_nvidia_python --artifact-dir" in step["run"]
    assert "exit $LASTEXITCODE" in step["run"]
    assert "if" not in step and "continue-on-error" not in step


def test_physical_gpu_rust_checks_share_one_build_but_run_in_isolation() -> None:
    job = _workflow_data("ci.yml")["jobs"]["test-golden-images-nvidia"]
    step = next(
        s for s in job["steps"] if s.get("name", "").startswith("Run GPU-only Rust")
    )
    run = step["run"]
    checks = re.findall(r"'(\w+(?:::\w+)+)'", run.split("$log =", 1)[0])
    assert len(set(checks)) == len(checks) >= 41
    assert "scripts/run_isolated_rust_checks.py" in run
    assert "foreach" not in run
    assert (
        run.count(
            "cargo --config $isolated test --release --lib --features $features -- --isolated-checks @checks"
        )
        == 1
    )
    assert run.count("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }") == 2
    assert '$globeFeatures = "$features,enable-globe,extension-module"' in run
    assert (
        "cargo test --release --lib --features $globeFeatures $globeCheck -- --exact"
        in run
    )


def _physical_optimization_rust_checks() -> set[str]:
    job = _workflow_data("ci.yml")["jobs"]["test-golden-images-nvidia"]
    step = next(
        (s for s in job["steps"] if s.get("name") == "Run native optimization regression checks"),
        None,
    )
    assert step is not None
    run = step["run"]
    assert ",enable-globe,extension-module'" in run
    assert "scripts/run_isolated_rust_checks.py" in run
    assert "cargo --config $isolated test --release --lib --features $features -- --isolated-checks @checks" in run
    assert "exit $LASTEXITCODE" in run
    listed = run.split("$checks = @(", 1)[1].split(")", 1)[0]
    return set(re.findall(r"'(\w+(?:::\w+)+)'", listed))


def test_physical_lane_executes_native_postfx_parity() -> None:
    assert set(['scene::postfx_cpu::tests::bloom_matches_full_frame_for_wrapped_rows_clamped_edges_and_alpha', 'scene::postfx_cpu::tests::reflection_matches_immutable_source_including_odd_middle_row']) <= _physical_optimization_rust_checks()


def test_physical_lane_executes_native_coarse_ao_parity() -> None:
    assert set(['terrain::renderer::resources::ao::tests::coarse_ao_matches_full_kernel_including_edges_and_wrapped_rows']) <= _physical_optimization_rust_checks()


def test_physical_lane_executes_native_forward_pipeline_and_reflection_contract() -> None:
    assert set(['terrain::renderer::aov::output_mask_tests::terrain_pipeline_refuses_incompatible_colour_before_drawing', 'terrain::renderer::pipeline_cache::forward_shader_tests::terrain_pipeline_use_records_atlas_fallback_in_each_capture']) <= _physical_optimization_rust_checks()


def test_physical_lane_executes_material_vt_runtime_reuse_check() -> None:
    case = "terrain::renderer::virtual_texture::bounded_feedback_tests::reused_material_vt_runtime_reports_atlas_fallbacks"
    assert case in _physical_optimization_rust_checks()


def test_isolated_rust_checks_require_one_real_pass_per_process() -> None:
    from io import BytesIO
    from unittest.mock import MagicMock, patch

    import pytest
    from scripts.run_isolated_rust_checks import run

    def child(output: bytes, status: int = 0):
        proc = MagicMock()
        proc.__enter__.return_value = proc
        proc.stdout = BytesIO(output)
        proc.wait.return_value = status
        return proc

    args = ["test binary", "--isolated-checks", "gpu::first", "gpu::second"]
    success = (
        b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 40 filtered out\n"
    )
    log = BytesIO()
    with patch(
        "subprocess.Popen", side_effect=[child(success), child(success)]
    ) as spawn:
        assert run(args, log) == 0
        assert [c.args[0][:4] for c in spawn.call_args_list] == [
            [args[0], name, "--exact", "--nocapture"] for name in args[2:]
        ]
    assert (
        log.getvalue()
        == b"running gpu::first\n" + success + b"running gpu::second\n" + success
    )

    for out in (
        b"",
        success.replace(b"1 passed", b"0 passed"),
        success.replace(b"0 ignored", b"1 ignored"),
        success * 2,
    ):
        with patch("subprocess.Popen", return_value=child(out)) as spawn:
            with pytest.raises(SystemExit, match="exactly one passing test"):
                run(args, BytesIO())
            spawn.assert_called_once()
    with patch("subprocess.Popen", return_value=child(b"GPU error\n", 101)) as spawn:
        assert run(args, BytesIO()) == 101
        spawn.assert_called_once()
    for bad in (
        args[:2],
        [args[0], "--exact", *args[2:]],
        args + [args[2]],
        args + ["--list"],
    ):
        with pytest.raises(SystemExit):
            run(bad, BytesIO())


def test_required_physical_python_receipt_rejects_missing_groups_and_skips(tmp_path) -> None:
    from xml.etree import ElementTree
    import pytest

    from scripts.ci_required_nvidia_python import (
        JUnitValidationError,
        REQUIRED_CASES,
        verify_required_cases,
    )

    suite = ElementTree.Element("testsuite")
    for selector, count in REQUIRED_CASES.items():
        path, _, function = selector.partition("::")
        classname = Path(path).with_suffix("").as_posix().replace("/", ".")
        for index in range(count):
            ElementTree.SubElement(
                suite, "testcase", classname=classname, name=f"{function or 'test_case'}[{index}]"
            )
    report = tmp_path / "junit.xml"
    ElementTree.ElementTree(suite).write(report)
    assert verify_required_cases(report) == 93

    case = suite[0]
    original = case.attrib["classname"]
    case.set("classname", "tests.unrelated")
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(JUnitValidationError, match="test_categoria_gpu.py"):
        verify_required_cases(report)
    case.set("classname", original)
    ElementTree.SubElement(case, "skipped")
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(JUnitValidationError, match="zero-skip"):
        verify_required_cases(report)


def test_full_python_requires_every_shard_and_keeps_the_time_limit(tmp_path, monkeypatch) -> None:
    import json

    jobs = _workflow_data("test-python-wheel.yml")["jobs"]
    run = jobs["test"]
    assert run["timeout-minutes"] == "${{ inputs.physical_windows_gpu && 90 || 45 }}"
    assert run["strategy"]["fail-fast"] == "false"
    shard_matrix = run["strategy"]["matrix"]["shard"]
    assert "inputs.test_mode == 'full' &&" in shard_matrix
    for image in ("ubuntu-", "macos-"):
        assert f"startsWith(inputs.runner, '{image}')" in shard_matrix
    assert "inputs.physical_windows_gpu || startsWith(inputs.runner, 'macos-')" in shard_matrix
    linux, macos_and_physical_windows, unsharded = [
        json.loads(value) for value in re.findall(r"'(\[[^']*\])'", shard_matrix)
    ]
    assert linux == [f"{index}-of-8" for index in range(1, 9)]
    assert macos_and_physical_windows == ["1-of-2", "2-of-2"]
    assert unsharded == ["all"]
    macos_part = run["strategy"]["matrix"]["macos-part"]
    assert "inputs.test_mode == 'full' && !inputs.physical_windows_gpu" in macos_part
    assert "startsWith(inputs.runner, 'macos-')" in macos_part
    assert [json.loads(value) for value in re.findall(r"'(\[[^']*\])'", macos_part)] == [[1, 2], [0]]

    resolve = next(step for step in run["steps"] if step.get("id") == "python-shard")
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    for shard, part, expected in (
        ("1-of-2", "1", "1-of-4"),
        ("2-of-2", "1", "2-of-4"),
        ("1-of-2", "2", "3-of-4"),
        ("2-of-2", "2", "4-of-4"),
        ("2-of-2", "0", "2-of-2"),
        ("8-of-8", "0", "8-of-8"),
    ):
        monkeypatch.setenv("PYTHON_SHARD", shard)
        monkeypatch.setenv("MACOS_PART", part)
        output.write_text("", encoding="utf-8")
        exec(resolve["run"], {})
        assert output.read_text(encoding="utf-8") == f"shard={expected}\n"

    full = next(step for step in run["steps"] if step.get("name") == "Run full default Python lane")
    assert "matrix.shard != 'all' && format('-p scripts.ci_pytest_shards" in full["run"]
    assert "steps.python-shard.outputs.shard" in full["run"]
    receipt = next(step for step in run["steps"] if step.get("name") == "Upload Python collection receipt")
    assert receipt["with"]["path"] == "python-full-shard.json"
    assert receipt["with"]["if-no-files-found"] == "error"
    assert "steps.python-shard.outputs.shard" in receipt["with"]["name"]
    verify = jobs["verify-hosted-full-shards"]
    assert verify["if"] == (
        "inputs.test_mode == 'full' && "
        "(inputs.physical_windows_gpu || startsWith(inputs.runner, 'ubuntu-') || "
        "startsWith(inputs.runner, 'macos-'))"
    )
    assert verify["needs"] == ["test"]
    assert "continue-on-error" not in verify
    download = next(step for step in verify["steps"] if step.get("uses", "").startswith("actions/download-artifact"))
    assert download["with"]["path"] == "python-full-shards"
    assert download["with"]["pattern"] == (
        "python-full-${{ inputs.physical_windows_gpu && 'Windows' || "
        "startsWith(inputs.runner, 'ubuntu-') && 'Linux' || 'macOS' }}-*-*-of-*"
    )

    release_jobs = _workflow_data("ci.yml")["jobs"]
    summary = release_jobs["full-acceptance-summary"]
    for name in ("test-python-full-linux", "test-python-full-macos", "test-python-full-windows"):
        assert name in summary["needs"]
        assert ".github/workflows/test-python-wheel.yml" in release_jobs[name]["uses"]


def test_metal_subprocesses_keep_quarter_coverage_and_propagate_failures(tmp_path, monkeypatch):
    import json
    import sys
    from xml.etree import ElementTree

    from scripts import ci_pytest_lane as lane
    from scripts import ci_pytest_shards as shards

    job = _workflow_data("test-python-wheel.yml")["jobs"]["test"]
    step = next(s for s in job["steps"] if s.get("name") == "Run full default Python lane")
    assert "matrix.macos-part != 0 && '--isolate-metal'" in step["run"]
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    nodes = sorted(f"test_sample.py::test_value[{i}]" for i in range(67))
    child_shards = []

    # The workflow supplies real pytest receipts. Model the children here
    # so the contract test does not launch 32 interpreters on every platform.
    def run_child(profile, cmd):
        assert profile == "full" and "--isolate-metal" not in cmd
        flag, = [arg for arg in cmd if arg.startswith("--forge3d-hosted-shard=")]
        index, count = map(int, flag.split("=", 1)[1].split("-of-"))
        child_shards.append(index)
        assert count == 32
        selected = shards.partition(nodes, count)[index - 1]
        receipt = dict(
            python=version, index=index, count=count, partition=shards.ROUND_ROBIN,
            eligible_count=len(nodes), eligible_sha256=shards._digest(nodes),
            selected=selected,
        )
        (lane.ROOT / shards.RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
        document = ElementTree.Element("testsuites")
        suite = ElementTree.SubElement(document, "testsuite")
        for node in selected:
            module, name = shards._junit_address(node)
            case = ElementTree.SubElement(suite, "testcase", classname=module, name=name)
            if name == "test_value[0]":
                ElementTree.SubElement(case, "failure", message="intentional failure")
        ElementTree.ElementTree(document).write(lane.ROOT / shards.JUNIT, encoding="utf-8")
        return int(index == 1)

    monkeypatch.setattr(lane, "_run", run_child)
    monkeypatch.setattr(lane, "full_lane_files", lambda: ["test_sample.py"])
    for index in range(1, 5):
        work = tmp_path / str(index)
        work.mkdir()
        monkeypatch.setattr(lane, "ROOT", work)
        code = lane.main([
            "--profile", "full", "--isolate-metal", "-p", "scripts.ci_pytest_shards",
            f"--forge3d-hosted-shard={index}-of-4", f"--junitxml={shards.JUNIT}",
        ])
        assert code == (1 if index == 1 else 0)
        report = ElementTree.parse(work / shards.JUNIT)
        assert len(report.findall("testsuite")) == 8
        assert len(report.findall(".//failure")) == (1 if index == 1 else 0)
        receipt = json.loads((work / shards.RECEIPT).read_text(encoding="utf-8"))
        assert (receipt["index"], receipt["count"]) == (index, 4)
        collection = tmp_path / f"{index}-collection"
        collection.mkdir()
        (work / shards.RECEIPT).rename(collection / shards.RECEIPT)
    assert child_shards == [i + offset for i in range(1, 5) for offset in range(0, 32, 4)]
    shards.verify_coverage(tmp_path, [version])


def test_hosted_python_shard_receipts_prove_coverage_after_filters(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys
    from xml.etree import ElementTree

    import pytest

    from scripts.ci_pytest_shards import JUNIT, RECEIPT, verify_coverage

    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\nmarkers = excluded: sample filtered test\n", encoding="utf-8")
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n"
        "def test_a(): pass\n"
        "@pytest.mark.skip(reason='example skip')\n"
        "def test_b(): pass\n"
        "@pytest.mark.parametrize('value', ['a::b'])\n"
        "def test_c(value): pass\n"
        "@pytest.mark.excluded\n"
        "def test_marked(): assert False\n"
        "def test_deselected(): assert False\n",
        encoding="utf-8",
    )
    skipped = tmp_path / "test_module_skip.py"
    skipped.write_text(
        "import pytest\npytest.skip('example collection skip', allow_module_level=True)\n",
        encoding="utf-8",
    )

    reports = tmp_path / "reports"
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    for index in (1, 2):
        checkout = reports / str(index)
        checkout.mkdir(parents=True)
        run = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                "-c", str(config), "--rootdir", str(tmp_path), str(sample), str(skipped),
                "-m", "not excluded", "--deselect=test_sample.py::test_deselected",
                "-p", "scripts.ci_pytest_shards", f"--forge3d-hosted-shard={index}-of-2",
                f"--junitxml={JUNIT}", "-q",
            ],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        collection = reports / f"{index}-collection"
        collection.mkdir()
        (checkout / RECEIPT).rename(collection / RECEIPT)

    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    verify_coverage(reports, [version])
    paths = sorted(reports.rglob(RECEIPT))
    recorded = sorted(
        node for path in paths for node in json.loads(path.read_text(encoding="utf-8"))["selected"]
    )
    assert recorded == [
        "test_sample.py::test_a",
        "test_sample.py::test_b",
        "test_sample.py::test_c[a::b]",
    ]

    report = reports / "1" / JUNIT
    original = report.read_bytes()
    xml = ElementTree.parse(report)
    case = next(
        case for case in xml.iter("testcase") if case.get("name") == "test_c[a::b]"
    )
    case.set("name", "test_replaced")
    xml.write(report)
    with pytest.raises(ValueError, match="JUnit outcomes do not match the selected nodes"):
        verify_coverage(reports, [version])
    report.write_bytes(original)

    paths[0].rename(paths[0].with_suffix(".missing"))
    with pytest.raises(ValueError, match="missing or duplicate shards"):
        verify_coverage(reports, [version])


def test_optional_metal_absence_is_outside_full_verdict() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    assert "test-substratia-gpu" not in jobs["full-acceptance-summary"]["needs"]
    diagnostic = jobs["test-substratia-gpu"]
    assert diagnostic["continue-on-error"] == "true"
    probe = next(step for step in diagnostic["steps"] if step.get("id") == "metal-probe")
    assert "run_optional_terrain_probe.py" in probe["run"]
    controls = next(step for step in diagnostic["steps"] if step.get("name") == "Run optional Metal SUBSTRATIA controls")
    assert controls["if"] == "steps.metal-probe.outputs.probe == 'positive'"
    assert "assert_junit_zero_skips.py" in controls["run"]


def test_publish_requires_full_ci_before_every_other_job() -> None:
    jobs = _workflow_data("publish.yml")["jobs"]
    gate = jobs["release-full-ci"]
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    assert "continue-on-error" not in gate and "if" not in gate
    for step in gate["steps"]:
        assert step.get("with", {}).get("lfs", "false") == "false"
        assert "download-artifact" not in step.get("uses", "")
        assert "maturin" not in step.get("run", "")
    verify = next(step for step in gate["steps"] if "run" in step)
    assert "scripts/require_full_ci.py" in verify["run"]
    for variable in ("GITHUB_REPOSITORY", "GITHUB_SHA", "GITHUB_REF_NAME", "GITHUB_EVENT_NAME", "RELEASE_DRY_RUN"):
        assert f'"${variable}"' in verify["run"]
    assert verify["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert verify["env"]["RELEASE_DRY_RUN"] == "${{ inputs.dry_run }}"
    for name, job in jobs.items():
        if name != "release-full-ci":
            assert "release-full-ci" in job["needs"], name
            assert "always()" not in job.get("if", ""), name
    assert "!(github.event_name == 'workflow_dispatch' && inputs.dry_run == 'true')" in jobs["release-assets"]["if"]


def test_wheel_cache_keeps_exact_head_and_excludes_certificate_refresh() -> None:
    steps = _workflow_data("build-wheel.yml")["jobs"]["build"]["steps"]
    toolchain = next(s for s in steps if s.get("id") == "wheel-rust")
    cache = next(s for s in steps if s.get("uses", "").startswith("Swatinem/rust-cache@"))
    proof = next(s for s in steps if s.get("name") == "Prove exact-head checkout")
    build = next(s for s in steps if s.get("uses") == "PyO3/maturin-action@v1")
    assert steps.index(toolchain) < steps.index(cache) < steps.index(proof) < steps.index(build)
    assert toolchain["if"] == (
        "github.workflow == 'CI' && "
        "(inputs.target == 'x86_64-unknown-linux-gnu' || inputs.target == 'universal2-apple-darwin')"
    )
    assert toolchain["uses"] == "dtolnay/rust-toolchain@" + build["with"]["rust-toolchain"]
    assert cache["if"] == "steps.wheel-rust.outcome == 'success'"
    assert cache["with"]["key"] == "wheel-${{ inputs.target }}"
    assert cache["with"]["cache-workspace-crates"] == "false"
    assert cache["with"]["save-if"] == "${{ github.event_name == 'schedule' && github.ref == 'refs/heads/main' }}"
    assert "if" not in build and "if" not in proof


def test_wheels_use_the_reviewed_full_ci_rust_toolchain() -> None:
    rust = _workflow_data("ci.yml")["jobs"]["test-rust"]
    reviewed = next(step["uses"].split("@", 1)[1] for step in rust["steps"]
                    if step.get("name") == "Install Rust toolchain")
    for workflow, job in (("publish.yml", "build-wheels"), ("build-wheel.yml", "build")):
        steps = _workflow_data(workflow)["jobs"][job]["steps"]
        build = next(step for step in steps
                     if step.get("uses") == "PyO3/maturin-action@v1")
        assert build["with"]["rust-toolchain"] == reviewed == "1.97.1"


def test_full_dispatch_scope_is_recorded_in_summary_metadata() -> None:
    job = _workflow_data("ci.yml")["jobs"]["full-acceptance-summary"]
    step = job["steps"][0]
    scope = "${{ github.event_name == 'schedule' && 'full' || inputs.scope }}"
    assert step["name"] == "Record acceptance scope: " + scope
    assert step["env"]["ACCEPTANCE_SCOPE"] == scope
    assert step["env"]["CANDIDATE_HEAD_SHA"] == "${{ github.sha }}"
    assert "GITHUB_STEP_SUMMARY" in step["run"]
    assert "continue-on-error" not in step and "if" not in step


def test_manual_dispatch_materializes_same_head_ancestor_and_divergent_candidates(tmp_path) -> None:
    import shutil
    import subprocess

    step = next(step for step in _workflow_data("ci.yml")["jobs"]["preflight"]["steps"]
                if step.get("name") == "Materialize manual-dispatch candidate tree")
    bash = str(Path("C:/Program Files/Git/bin/bash.exe")) if os.name == "nt" else shutil.which("bash")
    assert bash, "bash is required to exercise the CI script"
    for relation in ("same", "ancestor", "divergent", "conflict"):
        repo = tmp_path / relation
        repo.mkdir()

        def git(*arguments):
            return subprocess.run(["git", "-C", str(repo), *arguments], check=True,
                                  capture_output=True, text=True).stdout.strip()

        git("init", "-b", "base")
        git("config", "user.name", "CI contract fixture")
        git("config", "user.email", "ci-contract@example.invalid")
        common = repo / "common"
        common.write_text("original\n")
        git("add", "common")
        git("commit", "-m", "initial")
        ancestor = git("rev-parse", "HEAD")
        common.write_text("base\n")
        git("commit", "-am", "policy base")
        base = git("rev-parse", "HEAD")
        candidate = base if relation == "same" else ancestor
        if relation in ("divergent", "conflict"):
            git("checkout", "-b", "candidate", ancestor)
            path = common if relation == "conflict" else repo / "candidate-file"
            path.write_text("candidate\n")
            git("add", str(path))
            git("commit", "-m", "candidate")
            candidate = git("rev-parse", "HEAD")
            git("checkout", "base")
        git("remote", "add", "origin", str(repo))
        report = tmp_path / (relation + "-summary")
        env = {**os.environ, "POLICY_BASE_SHA": base, "CANDIDATE_HEAD_SHA": candidate,
               "GITHUB_STEP_SUMMARY": report.as_posix()}
        result = subprocess.run([bash, "-c", step["run"]], cwd=repo, env=env,
                                capture_output=True, text=True)
        assert (result.returncode == 0) == (relation != "conflict"), result.stdout + result.stderr
        assert git("rev-parse", "HEAD") == base
        if relation == "conflict":
            assert not report.exists()
        else:
            assert f"candidate_head_sha={candidate}" in report.read_text()
            if relation == "divergent":
                assert git("rev-parse", "MERGE_HEAD") == candidate
                assert (repo / "candidate-file").read_text() == "candidate\n"
            else:
                assert git("write-tree") == git("rev-parse", f"{base}^{{tree}}")
                assert not git("status", "--porcelain", "--untracked-files=no")


def test_d02_reuses_the_full_nvidia_lane_without_build_fanout() -> None:
    jobs = _workflow_data("ci.yml")["jobs"]
    owners = [name for name, job in jobs.items()
              if "tests/test_raster_styles_gpu.py" in str(job.get("steps", []))]
    assert owners == ["test-golden-images-nvidia"]
    job = jobs[owners[0]]
    assert job["needs"] in _gpu_needs(["build-wheel-windows", "terrain-golden-paths"])
    assert "inputs.scope == 'full'" in job["if"]
    assert job["env"]["WGPU_BACKEND"] == "vulkan"
    d02 = next(step for step in job["steps"]
               if step.get("name") == "Run D02 thematic raster physical GPU gate")
    assert 'Join-Path $env:FORGE3D_VISUAL_ARTIFACT_DIR "d02"' in d02["run"]
    assert "$env:FORGE3D_D02_ARTIFACT_DIR = $dir" in d02["run"]
    assert "--junitxml=" in d02["run"]
    assert "git lfs" not in d02["run"] and "curl" not in d02["run"]
    evidence = next(step for step in job["steps"]
                    if step.get("with", {}).get("name") == "visual-gpu-evidence")
    assert evidence["if"] == "always()"
    assert evidence["with"]["path"] == "${{ runner.temp }}/forge3d-visual-${{ github.run_id }}-${{ github.run_attempt }}/"
    assert sum(step.get("uses") == "actions/download-artifact@v4"
               and step.get("with", {}).get("name") == "wheels-windows"
               for step in job["steps"]) == 1
    full = next(step for step in _workflow_data("test-python-wheel.yml")["jobs"]["test"]["steps"]
                if step.get("name") == "Run full default Python lane")
    assert "${{ runner.os != 'macOS' && '--deselect=tests/test_raster_styles_gpu.py' || '' }}" in full["run"]


def test_python_wheel_checkout_proof_is_native_and_rejects_wrong_head(tmp_path) -> None:
    import subprocess
    import sys

    steps = _workflow_data("test-python-wheel.yml")["jobs"]["test"]["steps"]
    selectors = {ISOLATED_PYTHON_ACTION} | (
        {"actions/setup-python@v5"} if ACCEPT_LEGACY_RELEASE_WORKFLOW else set())
    setup = next(step for step in steps if step.get("uses") in selectors)
    if setup["uses"] == ISOLATED_PYTHON_ACTION:
        # Equivalent safety: the same matrix interpreter, isolated per leg.
        assert setup["with"]["python-version"] == "${{ matrix.python-version }}"
        assert "matrix.shard" in setup["with"]["leg"] and "matrix.python-version" in setup["with"]["leg"]
        checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
        assert steps.index(checkout) < steps.index(setup)
    proof = next(step for step in steps if step.get("name") == "Prove exact-head checkout")
    assert proof["shell"] == "python"
    assert steps.index(setup) < steps.index(proof)
    assert proof["env"]["EXPECTED_HEAD"] == "${{ inputs.ref }}"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    script = tmp_path / "checkout proof.py"
    script.write_text(proof["run"], encoding="utf-8")
    for expected, cwd, success in ((head, ROOT, True), ("0" * 40, ROOT, False), (head, tmp_path, False)):
        result = subprocess.run(
            [sys.executable, str(script)], cwd=cwd,
            env={**os.environ, "EXPECTED_HEAD": expected, "GIT_CEILING_DIRECTORIES": str(tmp_path.parent)},
            capture_output=True, text=True,
        )
        assert (result.returncode == 0) is success, result.stdout + result.stderr
    # A Windows runner may resolve bash to WSL, which cannot open the native
    # Actions script path. No unconditional setup step may depend on it.
    for step in steps:
        if step.get("shell") == "bash":
            assert "runner.os == 'Linux'" in step.get("if", "")


def _wheel_probe_environments(job: dict):
    # The executable, probe, working directory and parent environment stay fixed.
    # All job and step variables matter, including overrides on later steps.
    seen = set()
    for step in job["steps"]:
        env = {**job.get("env", {}), **step.get("env", {})}
        key = tuple(env.items())
        if key not in seen:
            seen.add(key)
            yield step.get("name", step.get("uses")), env


def test_wheel_probes_keep_distinct_step_overrides():
    job = {
        "env": {"PYTHONNOUSERSITE": "1"},
        "steps": [
            {"name": "inherit"},
            {"name": "same", "env": {"PYTHONNOUSERSITE": "1"}},
            {"name": "override", "env": {"PYTHONNOUSERSITE": ""}},
            {"uses": "action", "env": {"PYTHONPATH": "src"}},
            {"name": "inherit again"},
        ],
    }
    assert list(_wheel_probe_environments(job)) == [
        ("inherit", {"PYTHONNOUSERSITE": "1"}),
        ("override", {"PYTHONNOUSERSITE": ""}),
        ("action", {"PYTHONNOUSERSITE": "1", "PYTHONPATH": "src"}),
    ]


def test_python_wheel_job_excludes_user_site_from_child_processes(tmp_path) -> None:
    import json
    import subprocess

    from tests._base_python import base_interpreter

    job = _workflow_data("test-python-wheel.yml")["jobs"]["test"]
    # A virtual environment never enables user site-packages, so the control
    # and the job probes use the base interpreter the job itself starts from.
    python = str(base_interpreter())
    baseline = {**os.environ, "PYTHONUSERBASE": str(tmp_path / "user-base")}
    baseline.pop("PYTHONNOUSERSITE", None)
    baseline.pop("PYTHONPATH", None)
    user_site = Path(subprocess.check_output(
        [python, "-c", "import site; print(site.getusersitepackages())"],
        env=baseline, cwd=tmp_path, text=True,
    ).strip())
    assert user_site.is_relative_to(tmp_path)
    user_site.mkdir(parents=True)
    (user_site / "forge3d_user_site_sentinel.py").write_text("", encoding="utf-8")
    probe = (
        "import importlib.util, json, site; "
        "print(json.dumps([site.ENABLE_USER_SITE, "
        "importlib.util.find_spec('forge3d_user_site_sentinel') is not None]))"
    )
    # The control proves the temporary user package is discoverable; the job's
    # real environment must prevent discovery in each step and its children.
    control = subprocess.check_output(
        [python, "-c", probe], env=baseline, cwd=tmp_path, text=True,
    )
    assert json.loads(control) == [True, True]
    for name, overrides in _wheel_probe_environments(job):
        result = subprocess.check_output(
            [python, "-c", probe], env={**baseline, **overrides}, cwd=tmp_path, text=True,
        )
        assert json.loads(result) == [False, False], name


def test_python_wheel_install_stops_before_dependencies_when_wheel_fails() -> None:
    import subprocess
    import sys
    from unittest.mock import patch

    steps = _workflow_data("test-python-wheel.yml")["jobs"]["test"]["steps"]
    expected_dependencies = {
        "Install wheel and compatibility dependencies": ["pytest", "numpy"],
        "Install wheel and full-suite dependencies": ["pytest", "pyyaml", "numpy", "pillow", "mypy", "pyproj", "rasterio"],
    }
    for name, dependencies in expected_dependencies.items():
        step = next(step for step in steps if step.get("name") == name)
        assert step["shell"] == "python"
        with patch("subprocess.check_call") as check_call:
            exec(compile(step["run"], name, "exec"), {})
            assert [call.args[0] for call in check_call.call_args_list] == [
                [sys.executable, "scripts/install_compatible_wheel.py", "dist"],
                [sys.executable, "-m", "pip", "install", *dependencies],
            ]
        for failing_call in (1, 2):
            failure = subprocess.CalledProcessError(42, "installation")
            with patch("subprocess.check_call", side_effect=[None] * (failing_call - 1) + [failure]) as check_call:
                try:
                    exec(compile(step["run"], name, "exec"), {})
                except subprocess.CalledProcessError as exc:
                    assert exc.returncode == 42
                else:
                    raise AssertionError("Installation failure must stop the workflow step")
                assert check_call.call_count == failing_call


def test_full_wheel_dependencies_keep_platform_packages_and_propagate_failures() -> None:
    import subprocess
    import sys
    from unittest.mock import call, patch

    import pytest

    from scripts.install_full_wheel_dependencies import main

    steps = _workflow_data("test-python-wheel.yml")["jobs"]["test"]["steps"]
    step = next(
        s for s in steps
        if s.get("name") == "Install full-suite scientific and graphics dependencies"
    )
    assert step["if"] == "inputs.test_mode == 'full'"
    assert step["run"] == "python scripts/install_full_wheel_dependencies.py"
    assert not step.get("continue-on-error")
    apt = [
        call(["sudo", "apt-get", "update"]),
        call([
            "sudo", "apt-get", "install", "-y",
            "fonts-dejavu-core", "libvulkan1", "mesa-vulkan-drivers",
        ]),
    ]
    for platform in ("linux", "win32", "darwin"):
        packages = ["scipy", "shapely"] + (["tzdata"] if platform == "win32" else [])
        for status in (0, 17):
            with (
                patch.object(sys, "platform", platform),
                patch("subprocess.Popen") as pip,
                patch("subprocess.check_call") as run,
            ):
                pip.return_value.__enter__.return_value.wait.return_value = status
                assert main() == status
                pip.assert_called_once_with([sys.executable, "-m", "pip", "install", *packages])
                assert run.call_args_list == (apt if platform == "linux" else [])

    with (
        patch.object(sys, "platform", "linux"),
        patch("subprocess.Popen") as pip,
        patch("subprocess.check_call") as run,
    ):
        run.side_effect = subprocess.CalledProcessError(42, "apt-get")
        with pytest.raises(subprocess.CalledProcessError):
            main()
        pip.return_value.__exit__.assert_called_once()


def test_gpu_scope_requires_the_rerun_admission(monkeypatch) -> None:
    import pytest
    from scripts.gpu_reservation import RERUN_ADMISSION

    scope = "github.event_name == 'schedule' || (a && b)"
    strict = f"({scope}) &&\n ({RERUN_ADMISSION})"
    assert _unwrap("(a) || (b)") == "(a) || (b)"
    monkeypatch.setitem(globals(), "ACCEPT_LEGACY_RELEASE_WORKFLOW", True)
    assert _gpu_scope(scope) == scope
    assert _gpu_scope(strict) == scope

    monkeypatch.setitem(globals(), "ACCEPT_LEGACY_RELEASE_WORKFLOW", False)
    assert _gpu_scope(strict) == scope
    for bypass in (scope, f"({scope}) || ({RERUN_ADMISSION})", f"({scope}) && ({RERUN_ADMISSION} || true)"):
        with pytest.raises(AssertionError, match="lacks the rerun admission"):
            _gpu_scope(bypass)
