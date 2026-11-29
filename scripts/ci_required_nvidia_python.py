"""Run the Python cases that require the physical NVIDIA Vulkan lane."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

from scripts.assert_junit_zero_skips import JUnitValidationError, verify_junit


REQUIRED_CASES = {
    "tests/test_categoria_gpu.py": 64,
    "tests/test_littera_surface_agreement.py": 15,
    "tests/test_msdf_fidelity.py::test_physical_gpu_msdf_outline_fidelity": 2,
    "tests/test_msdf_fidelity.py::test_physical_magnified_msdf_sharp_corner_ablation": 2,
    "tests/test_c01_review_gpu.py::test_visible_ridge_classes_use_native_pixel_centre_cells": 3,
    "tests/test_terrain_material_recipes_gpu.py": 2,
    "tests/test_geospatial_materials_gpu.py": 1,
    "tests/test_curved_labels.py::test_physical_mapscene_consumes_curved_arabic_plan_without_mutation": 1,
}


def verify_required_cases(junit: Path) -> int:
    counts = verify_junit(junit)
    cases = [
        (case.attrib.get("classname", ""), case.attrib["name"])
        for case in ElementTree.parse(junit).iter("testcase")
    ]
    if len(set(cases)) != counts.tests:
        raise JUnitValidationError("physical Python receipt contains duplicate cases")
    selected = Counter((module, name.split("[", 1)[0]) for module, name in cases)
    for selector, expected in REQUIRED_CASES.items():
        path, _, function = selector.partition("::")
        module = Path(path).with_suffix("").as_posix().replace("/", ".")
        actual = sum(
            count
            for (actual_module, actual_function), count in selected.items()
            if actual_module == module and (not function or function == actual_function)
        )
        if actual != expected:
            raise JUnitValidationError(f"{selector}: expected {expected} physical cases, got {actual}")
    if counts.tests != sum(REQUIRED_CASES.values()):
        raise JUnitValidationError(f"unexpected physical Python case count: {counts.tests}")
    return counts.tests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", required=True, type=Path)
    args = parser.parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    junit = args.artifact_dir / "junit.xml"
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", *REQUIRED_CASES, "-v", "--tb=short",
            f"--basetemp={args.artifact_dir / 'pytest'}", f"--junitxml={junit}",
        ],
        check=False,
    )
    if result.returncode:
        return result.returncode
    try:
        verified = verify_required_cases(junit)
    except JUnitValidationError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Verified all {verified} required NVIDIA Vulkan Python cases with zero skips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
