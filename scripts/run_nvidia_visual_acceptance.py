#!/usr/bin/env python3
"""Run the fixed NVIDIA/Vulkan visual acceptance selections."""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


SUBSTRATIA_TESTS = (
    "tests/test_terrain_vt_pbr_families.py::TestTerrainVTPbrFamilies::test_normal_family_changes_lighting_ssim",
    "tests/test_terrain_vt_pbr_families.py::TestTerrainVTPbrFamilies::test_all_families_page_within_budget",
    "tests/test_terrain_vt_pbr_families.py::TestTerrainVTPbrFamilies::test_missing_family_is_fatal",
    "tests/test_terrain_vt_pbr_families.py::TestTerrainVTPbrFamilies::test_partial_normal_residency_degrades_gracefully",
)
VISUAL_TESTS = (
    "tests/test_shadow_techniques.py::test_mapscene_shadows_darken_terrain_behind_a_cliff",
    "tests/test_shadow_techniques.py::test_a_saddle_cell_caster_matches_the_visible_mesh",
    "tests/test_shadow_techniques.py::test_screen_mode_shadow_follows_an_off_centre_cliff",
    "tests/test_shadow_techniques.py::test_plain_mesh_caster_uses_the_visible_grid",
    "tests/test_terrain_shadow_inactive.py",
    "tests/test_terrain_visual_goldens.py",
    "tests/test_terrain_tv10_goldens.py",
    "tests/test_terrain_water_optics.py",
    "tests/test_terrain_vt_pbr_families.py",
    "tests/test_recipe_goldens.py::test_recipe_golden_gate_rejects_pixel_regression",
    "tests/test_recipe_goldens.py::test_nvidia_vulkan_recipe_pixel_golden_render_and_match",
)
# Every catalog recipe in verification mode: canonical pixels plus the committed
# signed certificate and its shader hashes. The catalog's canonical baselines
# are the protected NVIDIA/Vulkan renders the certificate refresh compares, so
# the NVIDIA-only variant selector is removed for this suite alone.
RECIPE_CERTIFICATE_TEST = "tests/test_recipe_goldens.py::test_recipe_goldens_render_and_match"
RECIPE_CERTIFICATE_TESTS = (RECIPE_CERTIFICATE_TEST,)
# Any of these would turn verification into a rewrite of what it checks.
RECIPE_WRITE_SWITCHES = ("FORGE3D_UPDATE_RECIPE_GOLDENS", "FORGE3D_UPDATE_RECIPE_CERTIFICATES",
                         "FORGE3D_CERT_SIGNING_KEY")
ORBIS_TESTS = (
    "tests/test_globe_floating_origin.py",
    "tests/test_orbis_globe_quality.py",
)


def recipe_catalog_size() -> int:
    """The catalog pytest just collected, not a second import of it."""
    modules = [module for name, module in sys.modules.items()
               if name.rsplit(".", 1)[-1] == "test_recipe_goldens" and hasattr(module, "RECIPE_GOLDENS")]
    if len(modules) != 1:
        raise RuntimeError(f"expected the collected recipe catalog module once, found {len(modules)}")
    return len(modules[0].RECIPE_GOLDENS)


def recipe_certificate_problems(junit: Path, expected: int) -> list[str]:
    """Every catalog recipe must have passed, once, in this JUnit report."""
    prefix = "test_recipe_goldens_render_and_match["
    cases = [case for case in ET.parse(junit).getroot().iter("testcase")
             if case.get("name", "").startswith(prefix)]
    problems = []
    if len(cases) != expected:
        problems.append(f"{len(cases)} recipe certificate cases ran, the catalog has {expected}")
    for case in cases:
        outcome = next((child.tag for child in case if child.tag in ("failure", "error", "skipped")), None)
        if outcome:
            problems.append(f"{case.get('name')} {outcome}")
    if len({case.get("name") for case in cases}) != len(cases):
        problems.append("a recipe certificate case ran more than once")
    return problems


def run_recipe_certificates(junit: Path, environ=os.environ) -> int:
    enabled = [name for name in RECIPE_WRITE_SWITCHES if environ.get(name) not in (None, "", "0")]
    if enabled:
        print(f"recipe certificate verification refuses write switches: {', '.join(enabled)}", file=sys.stderr)
        return 2
    environ.pop("FORGE3D_RECIPE_GOLDEN_VARIANT", None)
    code = int(pytest.main([*RECIPE_CERTIFICATE_TESTS, f"--junitxml={junit}", "-v", "--tb=short"]))
    if code != 0:
        return code
    problems = recipe_certificate_problems(junit, recipe_catalog_size())
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("visual", "substratia", "orbis", "recipe-certificates"), required=True
    )
    parser.add_argument("--junit", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.suite == "recipe-certificates":
        return run_recipe_certificates(args.junit)
    selected = {
        "visual": VISUAL_TESTS,
        "substratia": SUBSTRATIA_TESTS,
        "orbis": ORBIS_TESTS,
    }[args.suite]
    return int(pytest.main([*selected, f"--junitxml={args.junit}", "-v", "--tb=short"]))


if __name__ == "__main__":
    raise SystemExit(main())
