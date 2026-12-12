#!/usr/bin/env python3
"""Run the fixed NVIDIA/Vulkan visual acceptance selections."""

from __future__ import annotations

import argparse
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
ORBIS_TESTS = (
    "tests/test_globe_floating_origin.py",
    "tests/test_orbis_globe_quality.py",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("visual", "substratia", "orbis"), required=True
    )
    parser.add_argument("--junit", type=Path, required=True)
    args = parser.parse_args()
    selected = {
        "visual": VISUAL_TESTS,
        "substratia": SUBSTRATIA_TESTS,
        "orbis": ORBIS_TESTS,
    }[args.suite]
    return int(pytest.main([*selected, f"--junitxml={args.junit}", "-v", "--tb=short"]))


if __name__ == "__main__":
    raise SystemExit(main())
