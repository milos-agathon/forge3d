"""EUCLIDEA deterministic boolean-topology and source hard gates."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import forge3d.gis as gis
from forge3d._native import NATIVE_AVAILABLE, get_native_module

from _geomfuzz import SeededPolygonCorpus, shrink_failure

if not NATIVE_AVAILABLE:
    pytest.skip("boolean overlay gate requires the native extension", allow_module_level=True)

_native = get_native_module()
ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CORPUS_SHA256 = "d2fe056ce87439e5ac8d5eff579bc183d2bc5fda263df04f30d94960d54601bd"


def test_one_hundred_thousand_pairs_are_valid_conservative_and_deterministic() -> None:
    report = _native._euclidea_boolean_fuzz_report()
    assert report["cases"] == 100_000
    assert report["operations"] == 400_000
    assert report["errors"] == 0, report
    assert report["panics"] == 0, report
    assert report["invalid_outputs"] == 0, report
    assert report["snap_bound_violations"] == 0, report
    assert report["conservation_violations"] == 0, report
    assert report["hash_a"] == report["hash_b"], report
    # The same fixed digest is asserted by every OS/Python wheel lane, turning
    # per-platform replay into a cross-platform byte-determinism gate.
    assert report["hash_a"] == EXPECTED_CORPUS_SHA256, report
    if report["oracle_enabled"]:
        assert report["oracle_cases"] == 2_000
        assert report["oracle_disagreements"] == 0, report
        assert report["benchmark_ratio"] <= 3.0, report


@pytest.mark.parametrize(
    "operation",
    [gis.union, gis.intersection, gis.difference, gis.symmetric_difference],
)
def test_seeded_python_generators_cover_pathological_polygon_families(operation) -> None:
    for left, right in SeededPolygonCorpus().pairs(120):
        if not gis.is_valid(left)["valid"] or not gis.is_valid(right)["valid"]:
            continue
        output = operation([left, right], crs="EPSG:3857")
        assert output["geometry"] is None or gis.is_valid(output["geometry"])["valid"]


@pytest.mark.parametrize("minimum", [(3, 3), (4, 5)])
def test_shrinker_negative_control_reaches_triangles(minimum) -> None:
    def vertex_counts(pair):
        return tuple(len(geometry["coordinates"][0]) - 1 for geometry in pair)

    def failure_persists(pair):
        return all(count >= limit for count, limit in zip(vertex_counts(pair), minimum))

    pair = next(SeededPolygonCorpus().pairs(1))
    shrunk = shrink_failure(pair, failure_persists)

    assert vertex_counts(pair) == (4, 7)
    assert vertex_counts(shrunk) == minimum


def test_validity_checker_rejects_seeded_star_self_intersections() -> None:
    for star in SeededPolygonCorpus().invalid_stars(100):
        report = gis.is_valid(star)
        assert not report["valid"], report
        assert report["reasons"], report


def test_overlay_geometry_decisions_use_exact_ordering_and_ordered_maps() -> None:
    source_dir = ROOT / "src" / "geometry" / "overlay"
    non_decision_files = {"tests.rs", "verification.rs", "verification_oracle.rs"}
    decision_files = sorted(
        path for path in source_dir.glob("*.rs") if path.name not in non_decision_files
    )
    combined = "\n".join(path.read_text(encoding="utf-8") for path in decision_files)
    assert "HashMap" not in combined
    assert "partial_cmp" not in combined
    assert "orient2d_fast" not in combined
    assert "incircle_fast" not in combined
    assert "orient2d(" in combined
    assert "exact_cross(" in combined
    # Raw two-product determinants are forbidden in every production overlay
    # module. The sole shoelace expression is isolated in verification.rs for
    # area measurement and is deliberately excluded above.
    atom = r"[A-Za-z_]\w*(?:\.[xy]|\[\s*\d+\s*\])?"
    raw_cross = re.compile(rf"\b{atom}\s*\*\s*{atom}\s*-\s*{atom}\s*\*\s*{atom}\b")
    assert raw_cross.search(combined) is None
