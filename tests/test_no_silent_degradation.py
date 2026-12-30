# tests/test_no_silent_degradation.py
# CENSOR Task 13: the CI honesty gate. One test function per lettered gate:
#   (a) committed RenderCertificates carry no un-allowlisted degradation
#   (b) zero raw wgpu allocation sites bypass the tracked ledger
#   (c) every Cargo feature is referenced, and the CI --features list is curated
#   (d) the wheel ships the features its public APIs need; the built-in CRS
#       engine is authoritative, while optional PROJ and GEOS remain honest
#   (e) the full profile accounts for every tracked test, while the routine fast
#       profile retains every mandatory CENSOR truth contract
# RELEVANT FILES: scripts/ci_pytest_lane.py, tests/UNRUN.toml,
#   tests/degradation_allowlist.toml, tests/allocation_allowlist.toml,
#   tests/_toml_compat.py, Cargo.toml, pyproject.toml, .github/workflows/ci.yml
"""Static + behavioural honesty gates for CENSOR."""
from __future__ import annotations

import json
import os
import ast
import re
import shlex
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

_CI_TEXT = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
# Phase one of a contract migration still judges the workflow without the split.
_RESTORATION_JOB = (
    ("test-anamnesis-restoration",)
    if "\n  test-anamnesis-restoration:" in _CI_TEXT or not ACCEPT_LEGACY_RELEASE_WORKFLOW
    else ()
)

import pytest

from _toml_compat import load_toml
from tests._golden_variants import (
    assert_nvidia_vulkan_golden_adapter,
    selected_golden_path,
    selected_golden_variant,
)

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
CERT_DIR = TESTS / "golden" / "certificates"


def _cargo_alias_features(alias: str | list[str]) -> set[str]:
    tokens = shlex.split(alias) if isinstance(alias, str) else alias
    index = tokens.index("--features")
    return set(tokens[index + 1].split(","))

# Make sibling helpers importable regardless of pytest rootdir insertion order.
for _p in (str(TESTS), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_allocation_gate import _raw_sites  # noqa: E402  (reuse the source gate)
import ci_pytest_lane  # noqa: E402  (validation profiles are the source of truth)


# ---------------------------------------------------------------------------
# (a) certificate degradations
# ---------------------------------------------------------------------------
def test_a_committed_certificates_have_no_unallowlisted_degradations():
    certs = sorted(CERT_DIR.glob("*.json"))
    assert certs, "no committed certificates found -- expected tests/golden/certificates/*.json"

    allow = load_toml(TESTS / "degradation_allowlist.toml").get("entries", [])
    allowed = {}
    for entry in allow:
        assert date.fromisoformat(entry["expires"]) >= date.today(), f"expired degradation allowlist entry: {entry}"
        allowed[(entry["kind"], entry["name"])] = entry

    offenders = []
    for cert in certs:
        data = json.loads(cert.read_text(encoding="utf-8"))
        for deg in data.get("degradations", []) or []:
            key = (deg.get("kind"), deg.get("name"))
            if key not in allowed:
                offenders.append(f"{cert.name}: {key} -> {deg.get('consequence')}")

    assert offenders == [], "certificates carry un-allowlisted degradations:\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# (b) source allocation gate (reused)
# ---------------------------------------------------------------------------
def test_b_zero_raw_allocation_sites():
    allow = load_toml(TESTS / "allocation_allowlist.toml")["entries"]
    allowed = {e["site"].rsplit(":", 1)[0] for e in allow}
    stray = [s for s in _raw_sites() if s.rsplit(":", 1)[0] not in allowed]
    assert stray == [], f"raw wgpu allocation sites bypass the tracked ledger: {stray}"


# ---------------------------------------------------------------------------
# (c) feature gate
# ---------------------------------------------------------------------------
# The single source of truth for what CI's `cargo check`/`cargo test`/`cargo doc`
# compile on every Rust CI platform. Platform-bound and wheel-only features are
# exercised by separate commands/jobs and verified below.
PORTABLE_CI_CARGO_FEATURES = {
    "default",  # baseline: images + enable-gpu-instancing + enable-staging-rings
    "async_readback",
    "copc_laz",
    "cog_streaming",
    "gis-remote",
    "geos-topology",
    "weighted-oit",
    "wsI_bigbuf",
    "wsI_double_buf",
    "enable-pbr",
    "enable-tbn",
    "enable-normal-mapping",
    "enable-hdr-offscreen",
    "enable-renderer-config",
    "enable-staging-rings",
    # DIFFERENTIA: the differentiable inverse solver is compiled into every
    # portable CI check/test/doc lane.
    "enable-inverse-pt",
    "shader-contract-asserts",
    "enable-globe",
    # SPLAT-FUSED: the fused splat/LiDAR/terrain integrator, its paging and
    # its CPU kernels are compiled and unit-tested on every portable lane
    # (the GPU acceptance self-skips off the hardware lane).
    "splat-fusion",
}
DEDICATED_SYSTEM_FEATURES = {"proj"}
DEDICATED_ACCEPTANCE_FEATURES = {"atmosphere-bake"}


def _cargo_features() -> set[str]:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    section = re.search(r"\[features\](.*?)(?:\n\[)", text, re.DOTALL)
    assert section, "could not locate [features] in Cargo.toml"
    names = set()
    for line in section.group(1).splitlines():
        stripped = line.split("#", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_\-]+)\s*=", stripped)
        if m:
            names.add(m.group(1))
    return names


def _cargo_feature_table() -> dict[str, list[str]]:
    """Parse Cargo.toml's [features] table with a regex.

    Deliberately NOT load_toml: on Python 3.10 the tiny _toml_compat fallback
    parser only understands the UNRUN/allowlist schema and returns a dict with
    no "features" key, which made this gate error (not fail honestly) on every
    3.10 CI leg — unseen until the exhaustive lane first ran there.
    """
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    section = re.search(r"\[features\](.*?)(?:\n\[)", text, re.DOTALL)
    assert section, "could not locate [features] in Cargo.toml"
    table: dict[str, list[str]] = {}
    for m in re.finditer(
        r"^([A-Za-z0-9_\-]+)\s*=\s*\[([^\]]*)\]", section.group(1), re.MULTILINE
    ):
        table[m.group(1)] = re.findall(r'"([^"]+)"', m.group(2))
    return table


def _feature_closure(features: set[str]) -> set[str]:
    table = _cargo_feature_table()
    closure = set(features)
    pending = list(features)
    while pending:
        feature = pending.pop()
        for dependency in table.get(feature, []):
            if dependency in table and dependency not in closure:
                closure.add(dependency)
                pending.append(dependency)
    return closure


def _rust_feature_references(root: Path) -> set[str]:
    # Keep the exact spelling and name alphabet checked by this gate, but
    # read each Rust file once instead of walking the tree for every feature.
    reference = re.compile(r'feature = "([A-Za-z0-9_-]+)"')
    paths = [root / "build.rs"] if (root / "build.rs").exists() else []
    for base in ("src", "tests", "benches"):
        paths.extend((root / base).rglob("*.rs"))
    return {
        feature
        for path in paths
        for feature in reference.findall(path.read_text(encoding="utf-8", errors="ignore"))
    }


def test_rust_feature_references_cover_only_the_reviewed_sources(tmp_path):
    assert _rust_feature_references(tmp_path) == set()
    for base in ("src", "tests", "benches", "examples"):
        folder = tmp_path / base / "nested"
        folder.mkdir(parents=True)
        (folder / "test.rs").write_text(f'#[cfg(feature = "{base}")]')
    (tmp_path / "src" / "notes.txt").write_text('feature = "not-rust"')
    assert _rust_feature_references(tmp_path) == {"src", "tests", "benches"}
    (tmp_path / "build.rs").write_text(
        'cfg!(any(feature = "foo-1", feature = "foo_B", feature="wrong-spacing"))'
    )
    assert _rust_feature_references(tmp_path) == {"src", "tests", "benches", "foo-1", "foo_B"}
    # A new scan must drop references removed from an existing file.
    (tmp_path / "src" / "nested" / "test.rs").write_text('cfg!(feature = "src-extra")')
    assert _rust_feature_references(tmp_path) == {"src-extra", "tests", "benches", "foo-1", "foo_B"}


def test_c_every_feature_referenced_and_ci_list_curated():
    declared = _cargo_features()

    # Every non-`default` feature must be referenced somewhere in Rust source.
    unreferenced = sorted(declared - {"default"} - _rust_feature_references(ROOT))
    assert unreferenced == [], f"declared Cargo features with no `feature = \"..\"` reference (dead advertising): {unreferenced}"

    assert PORTABLE_CI_CARGO_FEATURES <= declared, (
        f"CI feature set names undeclared features: {PORTABLE_CI_CARGO_FEATURES - declared}"
    )
    assert DEDICATED_SYSTEM_FEATURES <= declared

    # Portable check/test/doc commands must agree exactly, while PROJ has a
    # dedicated Ubuntu check with its system dependencies installed.
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    lists = re.findall(r"--features\s+([A-Za-z0-9_,\-]+)", ci_yml)
    assert lists, "no cargo --features lists found in ci.yml"
    portable_lists = [raw for raw in lists if "default" in raw.split(",") and len(raw.split(",")) > 1]
    assert len(portable_lists) >= 3, "expected portable cargo check/test/doc feature lists"
    for raw in portable_lists:
        got = set(raw.split(","))
        assert got == PORTABLE_CI_CARGO_FEATURES, (
            f"ci.yml --features {sorted(got)} != portable set {sorted(PORTABLE_CI_CARGO_FEATURES)}"
        )
        assert got <= declared, f"ci.yml advertises undeclared features: {got - declared}"
    assert any(set(raw.split(",")) == DEDICATED_SYSTEM_FEATURES for raw in lists), (
        "ci.yml lacks a dedicated native-PROJ compile check"
    )
    for package in ("libproj-dev", "libsqlite3-dev", "sqlite3", "pkg-config"):
        assert package in ci_yml, f"PROJ CI check does not install {package}"

    # The wheel's maturin list is the extension-module compile lane. Together,
    # portable/default closure + system lane + wheel lane must cover everything.
    maturin = _maturin_features()
    wheel_yml = (ROOT / ".github" / "workflows" / "build-wheel.yml").read_text(
        encoding="utf-8"
    )
    assert "uses: ./.github/workflows/build-wheel.yml" in ci_yml
    assert "PyO3/maturin-action" in wheel_yml, (
        "reusable CI wheel builder does not exercise maturin features"
    )
    assert any(
        set(raw.split(",")) == DEDICATED_ACCEPTANCE_FEATURES for raw in lists
    ), "ci.yml lacks a dedicated atmosphere-bake acceptance check"
    assert re.search(r"(?m)^ +cargo check --locked --features resurgam-test-hooks$", ci_yml)
    assert "resurgam-test-hooks" not in _feature_closure(maturin | {"default"}), (
        "production wheels must exclude forced device loss"
    )
    covered = (
        _feature_closure(PORTABLE_CI_CARGO_FEATURES)
        | DEDICATED_SYSTEM_FEATURES
        | DEDICATED_ACCEPTANCE_FEATURES
        | {"resurgam-test-hooks"}
        | maturin
    )
    assert covered == declared, f"declared features not compiled by any CI lane: {sorted(declared - covered)}"

    # Routine linting stays deliberately small. Explicit acceptance linting
    # covers the portable surface plus extension-module without system PROJ.
    #
    # `splat-fusion` is in the routine set because the routine lane is the
    # only lane that compiles ALL TARGETS, and the fused acceptance test is
    # `#![cfg(feature = "splat-fusion")]`. Without the feature the routine
    # gate never compiled that test, so a new field on `FusedRenderDesc`
    # broke it and only surfaced in the nightly matrix — long after
    # "PR Core Success" had gone green. The portable CI feature set already
    # names `splat-fusion` for the same reason (its own comment says the
    # fused integrator is compiled on every portable lane).
    aliases = load_toml(ROOT / ".cargo" / "config.toml")["alias"]
    routine = _cargo_alias_features(aliases["forge3d-clippy"])
    acceptance = _cargo_alias_features(aliases["forge3d-clippy-acceptance"])
    assert routine == {
        "default",
        "extension-module",
        "cog_streaming",
        "shader-contract-asserts",
        "splat-fusion",
    }, (
        f"routine clippy expanded beyond the small contract: {sorted(routine)}"
    )
    assert acceptance == (
        PORTABLE_CI_CARGO_FEATURES
        | DEDICATED_ACCEPTANCE_FEATURES
        | {"extension-module"}
    ), (
        f"acceptance clippy feature drift: {sorted(acceptance)}"
    )


def test_clippy_alias_feature_parser_accepts_string_and_array_forms():
    expected = {"extension-module", "default", "enable-pbr"}
    for alias in [
        "clippy --workspace --features extension-module,default,enable-pbr -- -D warnings",
        [
            "clippy",
            "--workspace",
            "--features",
            "extension-module,default,enable-pbr",
            "--",
            "-D",
            "warnings",
        ],
    ]:
        assert _cargo_alias_features(alias) == expected


# ---------------------------------------------------------------------------
# (d) wheel gate
# ---------------------------------------------------------------------------
# Features the shipped wheel MUST compile in because documented public APIs
# depend on them at runtime.
WHEEL_REQUIRED_FEATURES = {
    "extension-module",
    "enable-tbn",
    "weighted-oit",
    "enable-gpu-instancing",
    "enable-staging-rings",
    "copc_laz",
    "cog_streaming",
    "enable-globe",
    "gis-remote",
    # MENSURA ships real topology ops (pure-Rust `geo` crate) as a wheel
    # feature; the public forge3d.gis topology surface requires it.
    "geos-topology",
    # AETHER exposes an explicit offline bake API in the shipped wheel while
    # normal rendering still consumes its shipped LUT bank.
    "atmosphere-bake",
    # DIFFERENTIA: `inverse_solve`/`inverse_render_primal` are public API.
    "enable-inverse-pt",
    # SPLAT-FUSED: `load_gaussian_splats`/`render_fused` are public API.
    "splat-fusion",
}


def test_d_aether_bake_api_is_feature_gated_and_runtime_surface_is_shipped():
    maturin = _maturin_features()
    assert "atmosphere-bake" in maturin
    init_source = (ROOT / "python" / "forge3d" / "__init__.py").read_text(
        encoding="utf-8"
    )
    assert '"atmosphere_bake_luts"' in init_source
    boundary = (ROOT / "src" / "py_functions" / "atmosphere.rs").read_text(
        encoding="utf-8"
    )
    assert "Custom AETHER LUT inputs require" in boundary
    assert "no nearest shipped table or legacy" in boundary


def _maturin_features() -> set[str]:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(r"\[tool\.maturin\](.*?)(?:\n\[)", text, re.DOTALL)
    assert section, "could not locate [tool.maturin] in pyproject.toml"
    m = re.search(r"features\s*=\s*\[([^\]]*)\]", section.group(1))
    assert m, "could not locate maturin `features` list in pyproject.toml"
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def test_d_wheel_features_and_native_gis_backends_are_honest():
    maturin = _maturin_features()
    missing = WHEEL_REQUIRED_FEATURES - maturin
    assert not missing, f"wheel omits features required by public APIs: {sorted(missing)}"

    # PROJ is deliberately NOT shipped (it links a C library). MENSURA's
    # built-in pure-Rust dispatcher is the authoritative runtime transform
    # engine; optional PROJ is a differential-test oracle only. A wheel must
    # therefore transform a supported pair without pyproj or a degradation.
    # geos-topology IS shipped (pure-Rust `geo` crate) and is asserted present
    # via WHEEL_REQUIRED_FEATURES above.
    assert "proj" not in maturin, (
        "proj is expected to be compiled OUT of the wheel"
    )

    import forge3d.crs as crs
    assert crs.proj_available() is True
    projected = crs.transform_coords([[1.0, 1.0]], "EPSG:4326", "EPSG:3857")
    assert projected.shape == (1, 2)
    assert abs(float(projected[0, 0])) > 100_000.0
    crs_source = (ROOT / "python" / "forge3d" / "crs.py").read_text(encoding="utf-8")
    assert "_native.CrsTransform.from_crs" in crs_source
    assert "never as a transform backend" in crs_source
    transform_source = crs_source.split("def transform_coords(", 1)[1].split(
        "\ndef reproject_geom", 1
    )[0]
    assert "transformer = _crs_transform" in transform_source
    assert "pyproj.Transformer" not in transform_source
    assert "pyproj.transform(" not in transform_source

    # geos-topology: even though the wheel now ships it, the Rust boundary keeps
    # an explicit require_topology_backend / BackendUnavailable gate so a minimal
    # build (feature absent) returns an honest error instead of a silent wrong
    # result. Assert that honest wiring still exists in the source.
    topo = (ROOT / "src" / "gis" / "geometry" / "topology.rs").read_text(encoding="utf-8")
    assert "require_topology_backend" in topo and "BackendUnavailable" in topo, (
        "geos-topology fallback is not visibly diagnostic-bearing in src/gis/geometry/topology.rs"
    )


# ---------------------------------------------------------------------------
# (e) UNRUN accounting
# ---------------------------------------------------------------------------
def _tracked_test_files() -> set[str]:
    working = {path.relative_to(ROOT).as_posix() for path in TESTS.glob("test_*.py")}
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "tests/test_*.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    tracked = {line.strip() for line in out.splitlines() if line.strip()}
    untracked = sorted(working - tracked)
    assert untracked == [], f"test files exist locally but would disappear from CI: {untracked}"
    return working


def _explicit_lane_files() -> set[str]:
    """Files a non-default CI lane runs explicitly (golden lane) or by marker (viewer lane)."""
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    # Golden lane: every `tests/<file>.py` token that appears in a pytest command.
    golden = set(re.findall(r"tests/test_[A-Za-z0-9_]+\.py", ci_yml))
    # Interactive viewer lane runs `pytest tests/ -m interactive_viewer`; the
    # owning files are those carrying the marker.
    viewer = set()
    if "-m interactive_viewer" in ci_yml:
        for path in _tracked_test_files():
            fp = ROOT / path
            if fp.exists() and "interactive_viewer" in fp.read_text(encoding="utf-8", errors="ignore"):
                viewer.add(path)
    return golden | viewer


def test_e_sutura_integrity_gate_runs_in_full_and_hardware_lanes():
    """SUTURA is in the full lane plus a reachable hardware zero-skip gate."""

    targets = {
        "tests/test_mapscene_sutura_integrity.py",
        # Geometric integrity: 3D orientation, sun, target, settings honoured.
        "tests/test_mapscene_geometric_integrity.py",
    }
    full_lane = set(ci_pytest_lane.full_lane_files())
    unrun = set(ci_pytest_lane.unrun_files())
    assert targets <= full_lane
    assert targets.isdisjoint(unrun)

    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    probe = ci_yml.index("- name: Require physical NVIDIA Vulkan terrain adapter")
    sutura = ci_yml.index("- name: Run SUTURA MapScene integrity gate")
    visual = ci_yml.index("- name: Run visual golden tests")
    assert probe < sutura < visual, "SUTURA must run before independent visual-golden failures"
    gate = ci_yml[sutura:visual]
    assert targets <= set(re.findall(r"tests/test_[A-Za-z0-9_]+\.py", gate))
    assert "assert_junit_zero_skips.py" in gate

    filters = ci_yml.index("filters: |")
    filter_start = ci_yml.index("terrain_goldens:", filters)
    filter_end = ci_yml.index("f3dz:", filter_start)
    filter_block = ci_yml[filter_start:filter_end]
    assert all(target in filter_block for target in targets)


def _workflow_job(workflow: str, name: str) -> str:
    match = re.search(
        rf"^  {re.escape(name)}:\n.*?(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    assert match, f"workflow job not found: {name}"
    return match.group(0)


def test_e_validation_profiles_are_exhaustive_and_honest():
    universe = _tracked_test_files()
    unrun = set(ci_pytest_lane.unrun_files())
    explicit = _explicit_lane_files()

    # No UNRUN entry may name a nonexistent / untracked file.
    missing = sorted(f for f in unrun if f not in universe)
    assert missing == [], f"UNRUN names files absent from the tracked suite: {missing}"

    # Quarantine entries are unique, owner-attributed, and non-expired.
    data = load_toml(TESTS / "UNRUN.toml")
    entries = data.get("entries", [])
    files = [entry.get("file") for entry in entries]
    assert len(files) == len(set(files)), f"duplicate UNRUN entries: {files}"
    for entry in entries:
        assert "reason" in entry and entry["reason"], f"UNRUN entry lacks a reason: {entry}"
        assert "owner" in entry and entry["owner"], f"UNRUN entry lacks an owner: {entry}"
        assert date.fromisoformat(entry["expires"]) >= date.today(), f"expired UNRUN entry: {entry}"

    # A file may not be BOTH quarantined and claimed by an explicit lane.
    both = sorted(unrun & explicit)
    assert both == [], f"files are both UNRUN and run by an explicit lane: {both}"

    # The full profile collects everything not UNRUN; the accounting remains
    # total even though routine pull requests use the focused profile.
    script_lane = set(ci_pytest_lane.full_lane_files())
    full_lane = universe - unrun
    unrun_names = {Path(f).name for f in unrun}
    assert {Path(f).name for f in script_lane} & unrun_names == set(), (
        "full profile selects quarantined files"
    )
    assert script_lane == full_lane, (
        "lane script and tracked full-profile accounting differ: "
        f"missing={sorted(full_lane - script_lane)}, extra={sorted(script_lane - full_lane)}"
    )

    fast_lane = set(ci_pytest_lane.fast_lane_files())
    expected_fast = {
        "tests/test_aether_acceptance_evidence.py",
        "tests/test_anamnesis_concurrency.py",
        "tests/test_nephele_acceptance.py",
        "tests/test_nephele_fixture_contracts.py",
        "tests/test_nephele_public_api.py",
        "tests/test_install_smoke.py",
        "tests/test_license.py",
        "tests/test_api_contracts.py",
        "tests/test_bloom_effect.py",
        "tests/test_dem_audit.py",
        "tests/test_publication.py",
        "tests/test_publication_ci.py",
        "tests/test_observation_time.py",
        "tests/test_value_faithful_raster.py",
        "tests/test_scale_bar_projected_units.py",
        "tests/test_native_capabilities.py",
        "tests/test_solar_spa.py",
        "tests/test_capability_negotiation.py",
        "tests/test_budget_enforce.py",
        "tests/test_memory_budget_policy.py",
        "tests/test_device_init_failure.py",
        "tests/test_allocation_gate.py",
        "tests/test_dead_render_structure_gate.py",
        "tests/test_mesh_bvh.py",
        "tests/test_pipeline_validation_gate.py",
        "tests/test_degradation_behavior.py",
        "tests/test_certificate_verifier.py",
        "tests/test_render_certificate.py",
        "tests/test_render_certificate_contract.py",
        "tests/test_astro_ephemeris.py",
        "tests/test_determinism_matrix.py",
        "tests/test_no_silent_degradation.py",
        "tests/test_substratia_evidence_report.py",
        "tests/test_orbis_task6_contracts.py",
        "tests/test_m06_single_rebase_contract.py",
        "tests/test_world_coord_f32_gate.py",
        "tests/test_m06_anchoring_boundary.py",
    }
    if hasattr(os, "fork"):
        expected_fast.add("tests/test_anamnesis_fork.py")
    assert fast_lane == expected_fast, (
        "fast profile changed without updating the architectural-contract lock: "
        f"missing={sorted(expected_fast - fast_lane)}, extra={sorted(fast_lane - expected_fast)}"
    )
    assert fast_lane <= full_lane, (
        f"fast profile selects quarantined or unknown tests: {sorted(fast_lane - full_lane)}"
    )
    conftest = (ROOT / "conftest.py").read_text(encoding="utf-8")
    assert "pytest_ignore_collect" not in conftest, "root conftest silently bypasses test collection"
    assert explicit <= universe


@pytest.mark.parametrize("supports_fork", [False, True])
def test_e_fast_lane_selects_fork_coverage_only_where_supported(monkeypatch, supports_fork):
    platform = SimpleNamespace(fork=None) if supports_fork else SimpleNamespace()
    monkeypatch.setattr(ci_pytest_lane, "os", platform)

    selected = ci_pytest_lane.fast_lane_files()
    assert "tests/test_anamnesis_concurrency.py" in selected
    assert ("tests/test_anamnesis_fork.py" in selected) == supports_fork


def test_e_slow_lane_is_marker_selected_and_accounted():
    default_args = ci_pytest_lane.build_pytest_args("full", [])
    slow_args = ci_pytest_lane.build_pytest_args(
        "full", [ci_pytest_lane.SLOW_LANE_SELECTOR]
    )
    assert default_args[default_args.index("-m") + 1] == (
        "not slow and not interactive_viewer and not wasm"
    )
    assert slow_args[slow_args.index("-m") + 1] == (
        "slow and not interactive_viewer and not wasm"
    )
    assert ci_pytest_lane.SLOW_LANE_SELECTOR not in slow_args

    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    slow_job = ci_yml.split("  test-python-slow:", 1)[1].split(
        "\n  # ============================================================================\n  # TERMINUS", 1
    )[0]
    assert "python scripts/ci_pytest_lane.py --profile full --slow-lane" in slow_job
    pr_core = _workflow_job(ci_yml, "pr-core-success")
    acceptance = _workflow_job(ci_yml, "full-acceptance-summary")
    assert "test-python-slow" not in pr_core.split("\n    runs-on:", 1)[0]
    assert "test-python-slow" in acceptance.split("\n    runs-on:", 1)[0]


def test_e_anamnesis_physical_jobs_are_acceptance_scoped_honestly():
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    paths_job = ci_yml.split("  terrain-golden-paths:", 1)[1].split(
        "\n  # ============================================================================\n  # Rust Tests", 1
    )[0]
    assert "anamnesis: ${{ steps.filter.outputs.anamnesis }}" in paths_job
    anamnesis_paths = paths_job.split("            anamnesis:\n", 1)[1]
    for broad_path in ("'src/**'", "'python/**'"):
        assert broad_path not in anamnesis_paths
    for path in (
        "'src/core/anamnesis/**'",
        "'src/core/framegraph_impl/**'",
        "'src/core/ibl.rs'",
        "'src/core/ibl/**'",
        "'src/core/session.rs'",
        "'src/core/shader_registry.rs'",
        "'src/core/hdr.rs'",
        "'src/core/tonemap.rs'",
        "'src/core/resource_tracker.rs'",
        "'src/core/material.rs'",
        "'src/core/hdr_readback.rs'",
        "'src/core/provenance.rs'",
        "'src/formats/hdr.rs'",
        "'src/lighting/types.rs'",
        "'src/lighting/light_buffer/**'",
        "'src/offscreen/**'",
        "'src/path_tracing/**'",
        "'src/shader_sources.rs'",
        "'src/shadows/**'",
        "'src/py_functions/adjudication.rs'",
        "'src/py_functions/mod.rs'",
        "'src/render/material_set.rs'",
        "'src/render/material_set/**'",
        "'src/terrain/renderer/**'",
        "'src/terrain/render_params/**'",
        "'src/py_module/classes.rs'",
        "'src/py_module/functions/rendering.rs'",
        "'src/py_types/frame.rs'",
        "'src/lib.rs'",
        "'src/util/memory_budget.rs'",
        "'src/py_module/functions/anamnesis.rs'",
        "'python/forge3d/anamnesis.py'",
        "'python/forge3d/determinism.py'",
        "'python/forge3d/_native.py'",
        "'python/forge3d/_gpu.py'",
        "'src/shaders/adjudication_raster.wgsl'",
        "'src/shaders/ao_from_aovs.wgsl'",
        "'src/shaders/pt_*.wgsl'",
        "'src/shaders/terrain_*.wgsl'",
        "'src/shaders/heightfield_*.wgsl'",
        "'src/shaders/brdf/**'",
        "'src/shaders/includes/determinism.wgsl'",
        "'src/shaders/shadow_blur.wgsl'",
        "'scripts/check_anamnesis_portability.py'",
        "'scripts/terrain_ci_probe.py'",
        "'scripts/assert_junit_zero_skips.py'",
        "'tests/anamnesis_gpu_acceptance.py'",
        "'tests/goldens/determinism/**'",
        "'.github/workflows/ci.yml'",
        "'.github/workflows/build-wheel.yml'",
    ):
        assert path in anamnesis_paths

    required = (
        "github.event_name == 'schedule'",
        "inputs.scope == 'full'",
        "inputs.scope == 'anamnesis'",
    )
    for job_name in (
        "test-anamnesis-portability-seed",
        "test-anamnesis-portability",
        "test-anamnesis-production",
        *_RESTORATION_JOB,
        "test-anamnesis-hermeticity",
    ):
        job = ci_yml.split(f"  {job_name}:", 1)[1].split(
            "\n    runs-on:", 1
        )[0]
        for fragment in required:
            assert fragment in job
        for forbidden in (
            "github.event_name == 'push'",
            "github.event_name == 'pull_request'",
            "run-physical",
            "needs.terrain-golden-paths.outputs.anamnesis",
        ):
            assert forbidden not in job
    production = ci_yml.split("  test-anamnesis-production:", 1)[1].split(
        "\n  # ============================================================================\n  # Hosted determinism families", 1
    )[0]
    assert "test_real_gpu_600_frame_acceptance" in production
    hermeticity = ci_yml.split("  test-anamnesis-hermeticity:", 1)[1].split("\n  # ====", 1)[0]
    for test_name in (
        "test_private_label_compositor_matches_scene_and_clears_reused_quads",
        "test_private_label_compositor_reports_real_work_and_releases_allocations",
        "test_private_label_compositor_rejects_invalid_inputs_before_rendering",
        "test_prepared_material_upload_owns_pixels_before_context_wait",
        "test_material_preparation_propagates_context_failure_without_gpu_allocation",
    ):
        assert f"tests/test_anamnesis_scene.py::{test_name}" in hermeticity
    aggregate = ci_yml.split("  full-acceptance-summary:", 1)[1]
    assert "anamnesis_physical_selected=" in aggregate
    for job_name in (
        "test-anamnesis-portability-seed",
        "test-anamnesis-portability",
        "test-anamnesis-production",
        *_RESTORATION_JOB,
        "test-anamnesis-hermeticity",
    ):
        assert (
            f"check_selected \"$anamnesis_physical_selected\" "
            f"'${{{{ needs.{job_name}.result }}}}'"
        ) in aggregate


# ---------------------------------------------------------------------------
# (f) visual-golden lane honesty
# ---------------------------------------------------------------------------
def test_f_backend_golden_variants_are_explicit_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_name = "FORGE3D_TERRAIN_GOLDEN_VARIANT"
    monkeypatch.delenv(env_name, raising=False)
    monkeypatch.delenv("WGPU_BACKEND", raising=False)
    assert selected_golden_variant(env_name, implicit_metal=True) is None

    monkeypatch.setenv("WGPU_BACKEND", "metal")
    assert selected_golden_variant(env_name, implicit_metal=True) == "metal"
    assert selected_golden_path(
        Path("goldens"), "scene", env_name, implicit_metal=True
    ) == Path("goldens/scene.metal.png")

    monkeypatch.setenv("WGPU_BACKEND", "vulkan")
    assert selected_golden_variant(env_name, implicit_metal=True) is None
    assert selected_golden_path(
        Path("goldens"), "scene", env_name, implicit_metal=True
    ) == Path("goldens/scene.png")
    monkeypatch.setenv(env_name, "nvidia-vulkan")
    assert selected_golden_variant(env_name, implicit_metal=True) == "nvidia-vulkan"
    assert selected_golden_path(
        Path("goldens"), "scene", env_name, implicit_metal=True
    ) == Path("goldens/scene.nvidia-vulkan.png")
    assert_nvidia_vulkan_golden_adapter(
        env_name,
        {
            "status": "ok",
            "backend": "Vulkan",
            "device_type": "DiscreteGpu",
            "vendor": 0x10DE,
            "name": "NVIDIA test adapter",
            "software_fallback": False,
        },
    )
    with pytest.raises(AssertionError):
        assert_nvidia_vulkan_golden_adapter(
            env_name,
            {
                "status": "ok",
                "backend": "Vulkan",
                "device_type": "DiscreteGpu",
                "vendor": 0x1002,
                "name": "wrong adapter",
                "software_fallback": False,
            },
        )

    monkeypatch.setenv("WGPU_BACKEND", "metal")
    with pytest.raises(ValueError, match="requires WGPU_BACKEND"):
        selected_golden_variant(env_name, implicit_metal=True)

    monkeypatch.setenv("WGPU_BACKEND", "vulkan")
    monkeypatch.setenv(env_name, "generic-vulkan")
    with pytest.raises(ValueError, match="Unknown golden variant"):
        selected_golden_variant(env_name, implicit_metal=True)


def test_f_nvidia_visual_acceptance_is_physical_and_fail_closed():
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    fast_job = _workflow_job(ci_yml, "test-fast-contract")
    golden_job = _workflow_job(ci_yml, "test-golden-images-nvidia")
    metal_diagnostic = _workflow_job(ci_yml, "test-golden-images")
    pytest_step = golden_job.split("- name: Run visual golden tests", 1)[1].split("\n      - name:", 1)[0]
    sidera_step = golden_job.split("- name: Run SIDERA NVIDIA Vulkan night golden", 1)[1].split(
        "\n      - name:", 1
    )[0]
    probe_step = golden_job.split("- name: Require physical NVIDIA Vulkan terrain adapter", 1)[
        1
    ].split("\n      - name:", 1)[0]
    aggregate = _workflow_job(ci_yml, "full-acceptance-summary")

    assert "github.event_name == 'pull_request'" not in golden_job
    assert "inputs.scope == 'full'" in golden_job
    assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in golden_job
    assert "WGPU_BACKEND: vulkan" in golden_job
    assert "name: wheels-windows" in golden_job
    assert "name: wheels-macos" not in golden_job
    assert "--require-nvidia-vulkan" in probe_step
    assert "continue-on-error" not in probe_step
    assert "FORGE3D_ALLOW_SOFTWARE_GOLDENS" not in golden_job
    assert "FORGE3D_UPDATE_TERRAIN_GOLDENS" not in golden_job
    assert "FORGE3D_UPDATE_RECIPE_GOLDENS" not in golden_job
    assert "FORGE3D_TERRAIN_GOLDEN_VARIANT: nvidia-vulkan" in golden_job
    assert "FORGE3D_RECIPE_GOLDEN_VARIANT: nvidia-vulkan" in golden_job
    assert "FORGE3D_SUBSTRATIA_GOLDEN_VARIANT: nvidia-vulkan" in golden_job
    assert "continue-on-error" not in pytest_step, "golden pytest mismatch is incorrectly non-fatal"
    assert "run_nvidia_visual_acceptance.py --suite visual" in pytest_step
    visual_runner = (ROOT / "scripts/run_nvidia_visual_acceptance.py").read_text(
        encoding="utf-8"
    )
    candidates = ast.parse(visual_runner).body
    visual_tests = next(
        ast.literal_eval(stmt.value)
        for stmt in candidates
        if isinstance(stmt, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "VISUAL_TESTS" for target in stmt.targets)
    )
    assert not any("test_recipe_goldens_render_and_match" in node for node in visual_tests)
    assert any("::test_nvidia_vulkan_recipe_pixel_golden_render_and_match" in node for node in visual_tests)

    assert "tests/test_terrain_shadow_inactive.py" in visual_tests
    for shadow_test in (
        "test_mapscene_shadows_darken_terrain_behind_a_cliff",
        "test_a_saddle_cell_caster_matches_the_visible_mesh",
        "test_screen_mode_shadow_follows_an_off_centre_cliff",
        "test_plain_mesh_caster_uses_the_visible_grid",
    ):
        assert f"tests/test_shadow_techniques.py::{shadow_test}" in visual_tests
    recipe_source = (ROOT / "tests/test_recipe_goldens.py").read_text(encoding="utf-8")
    certificate_test = recipe_source.split(
        "def test_recipe_goldens_render_and_match", 1
    )[1].split("def test_nvidia_vulkan_recipe_pixel_golden_render_and_match", 1)[0]
    nvidia_pixel_test = recipe_source.split(
        "def test_nvidia_vulkan_recipe_pixel_golden_render_and_match", 1
    )[1]
    assert "_render_recipe_golden_pixels" in certificate_test
    assert "_emit_or_verify_certificate(spec)" in certificate_test
    assert "_render_recipe_golden_pixels" in nvidia_pixel_test
    assert "_emit_or_verify_certificate" not in nvidia_pixel_test
    assert "FORGE3D_CERT_SIGNING_KEY" not in golden_job
    assert "FORGE3D_REQUIRE_PRODUCTION_SIGNING" not in golden_job
    assert "assert_junit_zero_skips.py" in pytest_step
    assert "tests/test_astro_night_golden.py" in sidera_step
    assert "assert_junit_zero_skips.py" in sidera_step
    assert "continue-on-error" not in sidera_step
    assert "sidera_lane:" in golden_job
    assert "FORGE3D_EXPECTED_ADAPTER_PROBE" in golden_job
    for path, evidence_name in (
        ("test_terrain_visual_goldens.py", "terrain-render-adapter.json"),
        ("test_terrain_tv10_goldens.py", "tv10-render-adapter.json"),
        ("test_recipe_goldens.py", "recipe-render-adapter.json"),
    ):
        source = (TESTS / path).read_text(encoding="utf-8")
        assert "assert_nvidia_vulkan_golden_adapter" in source
        assert evidence_name in source
        if path != "test_recipe_goldens.py":
            assert "selected_golden_path(" in source
    assert "visual-gpu-evidence" in golden_job and "retention-days: 90" in golden_job
    assert "Require production certificate signing key" not in golden_job
    certificate_refresh = (
        ROOT / ".github/workflows/certificate-refresh.yml"
    ).read_text(encoding="utf-8")
    assert "FORGE3D_CERT_SIGNING_KEY" in certificate_refresh
    assert "FORGE3D_REQUIRE_PRODUCTION_SIGNING" in certificate_refresh
    assert "github.ref == 'refs/heads/main'" in certificate_refresh
    assert "github.ref_protected" in certificate_refresh
    assert "FORGE3D_CERT_SIGNING_KEY" not in fast_job
    assert "FORGE3D_REQUIRE_PRODUCTION_SIGNING" not in fast_job
    assert "FORGE3D_RUN_TERRAIN_GOLDENS" not in fast_job
    assert "test_recipe_goldens.py" not in fast_job
    assert (
        "check_selected \"$full_selected\" "
        "'${{ needs.test-golden-images-nvidia.result }}' visual-goldens-nvidia"
        in aggregate
    )
    assert "needs.test-golden-images-nvidia.outputs.lane" in aggregate
    assert "needs.test-golden-images-nvidia.outputs.sidera_lane" in aggregate
    assert 'if [ "$sidera_lane" != "ran" ]' in aggregate
    assert "SIDERA physical NVIDIA Vulkan lane was selected" in aggregate
    assert "FORGE3D_RUN_METAL_DIAGNOSTIC" in metal_diagnostic
    assert "continue-on-error: true" in metal_diagnostic
    assert "test-golden-images," not in aggregate.split("\n    runs-on:", 1)[0]


def test_f_pr_core_is_lightweight_and_full_profiles_are_acceptance_only():
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    fast_job = _workflow_job(ci_yml, "test-fast-contract")
    pr_core = _workflow_job(ci_yml, "pr-core-success")
    acceptance = _workflow_job(ci_yml, "full-acceptance-summary")

    assert "--profile fast" in fast_job
    pr_needs = pr_core.split("\n    runs-on:", 1)[0]
    assert "test-fast-contract" in pr_needs
    for heavy in (
        "test-golden-images",
        "test-m06-full-geospatial-viewer",
        "test-anamnesis-production",
        *_RESTORATION_JOB,
        "test-anamnesis-hermeticity",
        "test-python-full-linux",
        "test-python-full-windows",
        "test-python-full-macos",
    ):
        assert heavy not in pr_needs, f"PR Core Success depends on heavyweight lane {heavy}"
    assert "FORGE3D_CERT_SIGNING_KEY" not in pr_core
    assert "full acceptance" in acceptance.lower()

    for name in (
        "test-python-full-linux",
        "test-python-full-windows",
        "test-python-full-macos",
    ):
        job = _workflow_job(ci_yml, name)
        assert "test_mode: full" in job, f"{name} does not select the exhaustive profile"
        assert "github.event_name == 'pull_request'" not in job
    reusable_python = (
        ROOT / ".github" / "workflows" / "test-python-wheel.yml"
    ).read_text(encoding="utf-8")
    assert "python scripts/ci_pytest_lane.py --profile full" in reusable_python
    slow_job = _workflow_job(ci_yml, "test-python-slow")
    assert "python scripts/ci_pytest_lane.py --profile full --slow-lane" in slow_job
    assert "github.event_name == 'pull_request'" not in slow_job


def test_substratia_physical_evidence_is_exact_head_and_cannot_be_bypassed():
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = _workflow_job(ci_yml, "test-substratia-gpu-nvidia")
    metal_diagnostic = _workflow_job(ci_yml, "test-substratia-gpu")
    core = _workflow_job(ci_yml, "pr-core-success")
    acceptance = _workflow_job(ci_yml, "full-acceptance-summary")
    probe = (ROOT / "scripts" / "terrain_ci_probe.py").read_text(encoding="utf-8")
    lane = (ROOT / "scripts" / "ci_pytest_lane.py").read_text(encoding="utf-8")
    launcher = (ROOT / "scripts" / "run_nvidia_visual_acceptance.py").read_text(
        encoding="utf-8"
    )

    # Physical acceptance remains outside the stable hosted PR context.
    assert "test-substratia-gpu-nvidia" not in core.split("\n    runs-on:", 1)[0]
    assert "github.event_name == 'pull_request'" not in job
    assert "inputs.scope == 'full'" in job
    assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in job
    assert "WGPU_BACKEND: vulkan" in job
    assert "--require-nvidia-vulkan" in job
    assert "FORGE3D_ALLOW_SOFTWARE_GOLDENS" not in job
    assert "continue-on-error" not in job

    # The lane is bound to an explicit clean candidate and produces exact test,
    # image, adapter, and verifier evidence rather than trusting artifact presence.
    assert "FORGE3D_SUBSTRATIA_CANDIDATE_SHA" in job
    assert 'git status --porcelain --untracked-files=no' in job
    assert "run_nvidia_visual_acceptance.py --suite substratia" in job
    assert "assert_junit_zero_skips.py" in job
    for test_name in (
        "test_normal_family_changes_lighting_ssim",
        "test_all_families_page_within_budget",
        "test_missing_family_is_fatal",
        "test_partial_normal_residency_degrades_gracefully",
    ):
        assert test_name in launcher
    assert "scripts/substratia_evidence_report.py" in job
    assert '--candidate-sha "$env:FORGE3D_SUBSTRATIA_CANDIDATE_SHA"' in job
    assert "--render-adapter" in job
    assert "adapter-probe.json" in job
    assert "lane-ran.json" in job and "verification.json" in job
    assert "if-no-files-found: error" in job
    assert "retention-days: 90" in job

    # Full Acceptance consumes explicit RAN and PASS outputs; a successful upload
    # alone is not sufficient.
    assert "test-substratia-gpu-nvidia" in acceptance.split("\n    runs-on:", 1)[0]
    assert "needs.test-substratia-gpu-nvidia.outputs.lane" in acceptance
    assert "needs.test-substratia-gpu-nvidia.outputs.verifier" in acceptance
    assert "SUBSTRATIA physical lane did not record RAN" in acceptance
    assert "SUBSTRATIA evidence verifier did not record PASS" in acceptance

    # The SUBSTRATIA physical proof excludes virtual devices even though the
    # general CI-safe probe retains main's virtual-GPU support.
    for token in ("software", "virtual", "paravirtual", "virtio", "llvmpipe"):
        assert f'"{token}"' in probe
    assert "return 2" in probe and "return 3" in probe
    assert "tests/test_substratia_evidence_report.py" in lane
    assert "FORGE3D_RUN_METAL_DIAGNOSTIC" in metal_diagnostic
    assert "continue-on-error: true" in metal_diagnostic
    assert "test-substratia-gpu," not in acceptance.split("\n    runs-on:", 1)[0]


def test_nephele_physical_exclusion_is_one_hosted_site_and_six_required_gates():
    import ast

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    slow_job = _workflow_job(workflow, "test-python-slow")
    exclusion = "--deselect=tests/test_nephele_physical.py"
    assert workflow.count(exclusion) == 1
    assert slow_job.count(exclusion) == 1
    assert re.findall(r"--(?:deselect|ignore(?:-glob)?)(?:=|\s+)(\S+)", workflow) == [
        "tests/test_nephele_physical.py"
    ]
    assert re.findall(r"--deselect(?:=|\s+)(\S+)", slow_job) == ["tests/test_nephele_physical.py"]
    assert "--ignore" not in slow_job
    args = ci_pytest_lane.build_pytest_args("full", [], slow=True)
    assert args[args.index("-o") + 1] == "python_functions=test* gate*"
    assert "tests/test_nephele_physical.py" in args
    assert not any(arg.startswith(("--ignore", "--deselect")) for arg in args)
    physical = ast.parse((ROOT / "tests/test_nephele_physical.py").read_text(encoding="utf-8"))
    names = {node.name for node in physical.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    gates = {
        "gate1_estimator_majorant_rr", "gate2_energy", "gate3_realtime_reference",
        "gate4_terrain_coupling", "gate5_compute_shadow_ridgeline", "gate6_determinism_memory",
    }
    assert names == gates | {"physical"}
    assert not any(isinstance(node, ast.ClassDef) for node in physical.body)
    gpu = _workflow_job(workflow, "test-nephele-gpu")
    assert "gpu-nvidia" in gpu and "Windows" in gpu and "X64" in gpu
    assert "tests/test_nephele_physical.py" in gpu
    assert "assert_junit_zero_skips.py" in gpu
    assert "continue-on-error: true" not in gpu
    summary = _workflow_job(workflow, "full-acceptance-summary")
    assert "test-nephele-gpu" in summary.split("runs-on:", 1)[0]
    assert "needs.test-nephele-gpu.result" in summary


def test_hosted_windows_globe_omission_is_explicit_and_scoped():
    import ast

    source = (ROOT / "tests/test_globe_floating_origin.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    condition = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "_HOSTED_WINDOWS_GLOBE_SKIP" for target in node.targets))
    assert ast.unparse(condition.value.args[0]) == "_running_on_unsupported_hosted_windows_ci()"
    reason = next(keyword.value.value for keyword in condition.value.keywords if keyword.arg == "reason")
    assert "software-adapter" in reason and "NVIDIA Vulkan ORBIS acceptance" in reason
    marked = {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and any(isinstance(dec, ast.Name) and dec.id == "_HOSTED_WINDOWS_GLOBE_SKIP" for dec in node.decorator_list)}
    assert marked == {
        "test_snapshot_and_metrics_fail_closed_before_descent",
        "test_constructor_accepts_declared_pathlike_source",
        "test_failed_later_overview_seed_leaves_scene_state_unchanged",
        "test_custom_waypoints_are_validated_before_render",
        "test_entire_custom_path_is_validated_before_any_render",
        "test_extreme_altitude_rejects_without_mutating_scene",
        "test_oblique_camera_distance_is_bounded_before_render",
    }


@pytest.mark.parametrize("code, status, expected", [(0, "passed", 0), (2, "absent", 0), (3, "failed", 3)])
def test_optional_metal_records_absent_without_hiding_crashes(monkeypatch, tmp_path, capsys, code, status, expected):
    import json
    from types import SimpleNamespace
    from scripts import run_optional_terrain_probe as optional

    path = tmp_path / "probe.json"
    path.write_text(json.dumps({"status": status, "probe": {"name": "Apple Paravirtual device"}}))
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(optional.subprocess, "run", lambda command: SimpleNamespace(returncode=code))
    assert optional.run_probe(path) == expected
    if code == 2:
        assert output.read_text() == "probe=absent\n"
        assert "ABSENT" in summary.read_text()
        assert "controls were not run" in capsys.readouterr().out
    elif code == 0:
        assert output.read_text() == "probe=positive\n"
    else:
        assert not output.exists() and not summary.exists()


def test_optional_metal_rejects_unproven_absence(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from scripts import run_optional_terrain_probe as optional

    path = tmp_path / "probe.json"
    path.write_text('{"status":"failed"}')
    monkeypatch.setattr(optional.subprocess, "run", lambda command: SimpleNamespace(returncode=2))
    with pytest.raises(ValueError, match="disagrees"):
        optional.run_probe(path)


def test_release_gate_cli_records_dry_run_and_api_absence():
    import os

    command = [sys.executable, str(ROOT / 'scripts/require_full_ci.py'),
               '--repository', 'milos-agathon/forge3d', '--sha', 'a' * 40,
               '--ref', 'v1.42.0', '--event', 'workflow_dispatch', '--dry-run']
    # No gh executable: an explicit dry run must need no API access, while a
    # production request must fail closed and supply the recovery command.
    environment = {**os.environ, 'PATH': ''}
    dry_run = subprocess.run(command + ['true'], env=environment, text=True, capture_output=True)
    assert dry_run.returncode == 0
    assert 'no full CI claim' in dry_run.stdout
    production = subprocess.run(command + ['false'], env=environment, text=True, capture_output=True)
    assert production.returncode == 1
    assert 'Cannot verify' in production.stdout
    assert 'gh workflow run ci.yml -f scope=full --ref v1.42.0' in production.stdout


def test_d02_full_acceptance_requires_physical_zero_skip_execution():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = _workflow_job(workflow, "test-golden-images-nvidia")
    probe = job.index("- name: Require physical NVIDIA Vulkan terrain adapter")
    d02 = job.index("- name: Run D02 thematic raster physical GPU gate")
    visual = job.index("- name: Run visual golden tests")
    assert probe < d02 < visual
    step = job[d02:].split("\n      - name:", 1)[0]
    assert "tests/test_raster_styles_gpu.py" in step
    assert "--deselect" not in step
    assert "assert_junit_zero_skips.py" in step
    assert "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }" in step
    commands = [line.strip() for line in step.splitlines() if line.startswith("          ")]
    assert commands[-1] == "exit $LASTEXITCODE"
    assert "continue-on-error" not in step and "if:" not in step
    aggregate = _workflow_job(workflow, "full-acceptance-summary")
    assert 'check_selected "$full_selected" \'${{ needs.test-golden-images-nvidia.result }}\' visual-goldens-nvidia' in aggregate


def test_d02_hosted_deselection_records_a_physical_reason(tmp_path):
    import os

    workflow = (ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8")
    job = _workflow_job(workflow, "test")
    record_name = "- name: Record D02 physical-test deselection"
    execute_name = "- name: Run full default Python lane"
    record = job.split(record_name, 1)[1].split("\n      - name:", 1)[0]
    assert "if: inputs.test_mode == 'full' && runner.os != 'macOS'" in record
    command = next(line.strip() for line in record.splitlines()
                   if line.strip().startswith("python -c "))
    args = shlex.split(command)
    assert args[:2] == ["python", "-c"]
    summary = tmp_path / "summary.md"
    result = subprocess.run([sys.executable, *args[1:]],
                            env={**os.environ, "GITHUB_STEP_SUMMARY": str(summary)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "::notice::D02:" in result.stdout
    reason = summary.read_text()
    assert "deselect tests/test_raster_styles_gpu.py (three physical cases)" in reason
    assert "required NVIDIA Vulkan acceptance runs all three with zero skips" in reason
    assert "unchanged physical/pixel assertions" in reason
    assert job.index(record_name) < job.index(execute_name)
    execute = job.split(execute_name, 1)[1].split("\n      - name:", 1)[0]
    selector = "${{ runner.os != 'macOS' && '--deselect=tests/test_raster_styles_gpu.py' || '' }}"
    assert execute.count(selector) == 1
    assert execute.count("--deselect=") == 1
    assert execute.count("${{ steps.physical-test-routing.outputs.args }}") == 1


def test_e_former_mapscene_quarantine_has_required_physical_routing(tmp_path):
    import os
    import textwrap

    targets = {
        "tests/test_mapscene_buildings.py", "tests/test_mapscene_building_anchoring.py",
        "tests/test_mapscene_furniture.py", "tests/test_mapscene_render_png.py",
        "tests/test_mapscene_screen_space_settings.py",
    }
    assert targets.isdisjoint(ci_pytest_lane.unrun_files())
    assert targets <= set(ci_pytest_lane.full_lane_files())
    ci_yml = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    physical_job = _workflow_job(ci_yml, "test-golden-images-nvidia")
    assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in physical_job
    assert "inputs.scope == 'full'" in physical_job
    gate_name = "- name: Run MapScene former-quarantine physical gate"
    assert physical_job.index("- name: Require physical NVIDIA Vulkan terrain adapter") < physical_job.index(gate_name)
    gate = physical_job.split(gate_name, 1)[1].split("\n      - name:", 1)[0]
    assert "FORGE3D_NO_BOOTSTRAP: '1'" in gate
    assert "WGPU_BACKEND: vulkan" in gate and "WGPU_BACKENDS: vulkan" in gate
    assert set(re.findall(r"tests/test_[A-Za-z0-9_]+\.py", gate)) == targets
    assert "--deselect" not in gate and " -k " not in gate
    assert "continue-on-error" not in gate and "if:" not in gate
    assert "assert_junit_zero_skips.py" in gate
    assert "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }" in gate
    commands = [line.strip() for line in gate.splitlines() if line.startswith("          ")]
    assert commands[-1] == "exit $LASTEXITCODE"
    assert '$env:FORGE3D_VISUAL_ARTIFACT_DIR "mapscene-former-quarantine"' in gate
    aggregate = _workflow_job(ci_yml, "full-acceptance-summary")
    assert "needs.test-golden-images-nvidia.result" in aggregate

    cinema = "tests/test_cinema_solver.py"
    assert cinema in ci_pytest_lane.full_lane_files()
    cinema_gate_name = "- name: Run AUTOCHIRON physical terrain cinematography gate"
    assert physical_job.index("- name: Require physical NVIDIA Vulkan terrain adapter") < physical_job.index(cinema_gate_name)
    cinema_gate = physical_job.split(cinema_gate_name, 1)[1].split("\n      - name:", 1)[0]
    assert f"python -m pytest {cinema}" in cinema_gate
    assert "assert_junit_zero_skips.py" in cinema_gate
    assert not any(value in cinema_gate for value in ("--deselect", " -k ", "continue-on-error", "if:"))

    # Main's Windows full matrix already runs on qualified physical hardware.
    # Only matrices without that runtime receive the approved routing flags.
    windows = _workflow_job(ci_yml, "test-python-full-windows")
    assert "physical_windows_gpu: true" in windows
    hosted = _workflow_job((ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8"), "test")
    record_name = "- name: Route physical-only tests on nonphysical Python runners"
    execute_name = "- name: Run full default Python lane"
    assert hosted.index(record_name) < hosted.index(execute_name)
    record = hosted.split(record_name, 1)[1].split("\n      - name:", 1)[0]
    assert "if: inputs.test_mode == 'full' && !inputs.physical_windows_gpu" in record
    assert "id: physical-test-routing" in record and "shell: python" in record
    command = textwrap.dedent(record.split("run: |\n", 1)[1])
    summary = tmp_path / "physical-route-summary.md"
    output = tmp_path / "physical-route-output.txt"
    result = subprocess.run(
        [sys.executable, "-c", command],
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "::notice::MapScene:" in result.stdout
    assert "::notice::AUTOCHIRON:" in result.stdout
    explanation = summary.read_text()
    assert all(path in explanation for path in targets | {cinema})
    assert "zero skips and unchanged assertions" in explanation

    selectors = output.read_text().removeprefix("args=").split()
    assert sorted(selectors) == sorted(f"--deselect={path}" for path in targets | {cinema})
    execute = hosted.split(execute_name, 1)[1].split("\n      - name:", 1)[0]
    assert execute.count("${{ steps.physical-test-routing.outputs.args }}") == 1
    assert execute.count("--deselect=") == 1


def test_autochiron_required_golden_enables_the_qualified_windows_lane(monkeypatch):
    import _terrain_runtime

    workflow = (ROOT / ".github/workflows/determinism-matrix.yml").read_text(encoding="utf-8")
    job = _workflow_job(workflow, "render-nvidia")
    assert "runs-on: [self-hosted, Windows, X64, forge3d-gpu, gpu-nvidia]" in job
    probe = "- name: Require physical NVIDIA Vulkan adapter"
    build = "- name: Build the AUTOCHIRON reference viewer"
    required = "- name: Require AUTOCHIRON physical NVIDIA Vulkan golden"
    assert job.index(probe) < job.index(build) < job.index(required)
    assert "--require-nvidia-vulkan" in job.split(build, 1)[0]
    gate = job.split(required, 1)[1].split("\n      - uses:", 1)[0]
    assert "FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN: '1'" in gate
    assert "FORGE3D_NO_BOOTSTRAP: '1'" in gate
    assert "FORGE3D_REQUIRE_AUTOCHIRON_GOLDEN: '1'" in gate
    assert "FORGE3D_TEST_INSTALLED_WHEEL: '1'" in gate
    assert "FORGE3D_DETERMINISM_TEST_BACKEND: vulkan" in gate
    assert "WGPU_BACKEND: vulkan" in gate and "WGPU_BACKENDS: vulkan" in gate
    assert "assert_junit_zero_skips.py" in gate
    assert "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }" in gate
    assert "continue-on-error" not in gate

    # Reproduce the hosted-Windows classification that caused collection to
    # skip even after the separate physical NVIDIA probe had passed.
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(_terrain_runtime.platform, "system", lambda: "Windows")
    monkeypatch.delenv("FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN", raising=False)
    assert _terrain_runtime._running_on_unsupported_hosted_windows_ci()
    monkeypatch.setenv("FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN", "1")
    assert not _terrain_runtime._running_on_unsupported_hosted_windows_ci()
