from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "python" / "forge3d"
CARTOGRAPHY_MODULES = ("legend", "scale_bar", "north_arrow", "map_plate")


def _top_level_public_symbols(tree: ast.Module) -> tuple[set[str], dict[str, set[str]]]:
    functions: set[str] = set()
    classes: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            functions.add(node.name)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_") or item.name == "__init__":
                        members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if not item.target.id.startswith("_"):
                        members.add(item.target.id)
            classes[node.name] = members
    return functions, classes


@pytest.mark.parametrize("module_name", CARTOGRAPHY_MODULES)
def test_cartography_stubs_cover_public_symbols(module_name: str) -> None:
    src_path = PKG_DIR / f"{module_name}.py"
    stub_path = PKG_DIR / f"{module_name}.pyi"
    assert stub_path.is_file(), f"Missing stub file: {stub_path}"

    src_tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    stub_tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))

    src_funcs, src_classes = _top_level_public_symbols(src_tree)
    stub_funcs, stub_classes = _top_level_public_symbols(stub_tree)

    missing_funcs = sorted(src_funcs - stub_funcs)
    assert not missing_funcs, f"{module_name}.pyi missing functions: {missing_funcs}"

    missing_classes = sorted(set(src_classes) - set(stub_classes))
    assert not missing_classes, f"{module_name}.pyi missing classes: {missing_classes}"

    for class_name, expected_members in src_classes.items():
        missing_members = sorted(expected_members - stub_classes[class_name])
        assert not missing_members, (
            f"{module_name}.pyi class {class_name} missing members: {missing_members}"
        )


def test_cartography_public_api_typechecks_strict(tmp_path: Path) -> None:
    if subprocess.run(
        [sys.executable, "-m", "mypy", "--version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        pytest.skip("mypy is not installed")

    sample = tmp_path / "cartography_typing_sample.py"
    sample.write_text(
        """
from __future__ import annotations

from pathlib import Path
from typing import Any

import forge3d as f3d
import numpy as np
from forge3d.legend import bivariate_legend, categorical_legend
from forge3d.map_plate import (
    InsetElement,
    LegendElement,
    MapPlateDependencyError,
    NorthArrowElement,
    PositionAnchor,
    ScaleBarElement,
    TitleElement,
)
from forge3d.scale_bar import NICE_INTERVALS, UNIT_FACTORS, UNIT_LABELS


def compose_plate(output_png: Path, output_jpg: Path) -> np.ndarray[Any, Any]:
    bbox = f3d.BBox(west=6.0, south=45.8, east=10.5, north=47.8, crs="EPSG:4326")
    _span: tuple[float, float, float] = (bbox.width, bbox.height, bbox.center_lat)

    region = f3d.PlateRegion(0, 0, 800, 600)
    _rect: tuple[int, int, int, int] = region.rect
    _dims: tuple[int, int] = (region.width, region.height)

    cmap = np.zeros((16, 4), dtype=np.float32)
    legend_cfg = f3d.LegendConfig(orientation="vertical", title="Elevation")
    legend = f3d.Legend(cmap, (0.0, 4000.0), legend_cfg)
    _ticks: list[tuple[float, str]] = legend.get_ticks()
    legend_img = legend.render(certificate=False, cache=None)
    _cat: dict[str, Any] = categorical_legend({1: (255, 0, 0, 255)}, {1: "Forest"}, units="class")
    _biv: dict[str, Any] = bivariate_legend(
        {
            "palette": [],
            "right": True,
            "x_label": "X",
            "x_units": "",
            "x_bins": [0, 1],
            "x_labels": ["low"],
            "y_label": "Y",
            "y_units": "",
            "y_bins": [0, 1],
            "y_labels": ["low"],
        }
    )

    mpp: float = f3d.ScaleBar.compute_meters_per_pixel(bbox, 1600, geodesic=True)
    sb_cfg = f3d.ScaleBarConfig(units="km", style="alternating")
    scale_bar = f3d.ScaleBar(mpp, sb_cfg)
    sb_img = scale_bar.render()
    _sb_geom: tuple[np.ndarray[Any, Any], str, tuple[int, int]] = scale_bar.render_geometry()
    _unit_factor: float = UNIT_FACTORS["km"]
    _unit_label: str = UNIT_LABELS["km"]
    _interval: float = NICE_INTERVALS[0]

    na_cfg = f3d.NorthArrowConfig(style="compass", size=64, rotation_deg=5.0)
    north_arrow = f3d.NorthArrow(na_cfg)
    na_img = north_arrow.render()
    _na_geom: tuple[np.ndarray[Any, Any], str | None, tuple[int, int] | None] = (
        north_arrow.render_geometry()
    )

    anchor: PositionAnchor = "bottom-right"
    _title_el = TitleElement(text="Alps", position="top")
    _leg_el = LegendElement(rendered=legend_img)
    _sb_el = ScaleBarElement(rendered=sb_img)
    _na_el = NorthArrowElement(rendered=na_img)
    _inset_el = InsetElement(image=np.zeros((64, 64, 4), dtype=np.uint8), position=anchor)

    plate_cfg = f3d.MapPlateConfig(width=1600, height=1000, compositing_mode="linear_light")
    plate = f3d.MapPlate(plate_cfg)
    plate.set_map_region(np.zeros((600, 800, 4), dtype=np.uint8), bbox)
    plate.add_title("Alps Relief", position="top", font_size=28)
    plate.add_legend(legend_img, position="right")
    plate.add_scale_bar(sb_img, position="bottom-left")
    plate.add_north_arrow(na_img, position="top-right")
    plate.add_inset(np.zeros((64, 64, 4), dtype=np.uint8), position=anchor, size=(120, 120))
    composed = plate.compose()
    plate.export_png(output_png)
    try:
        plate.export_jpeg(output_jpg, quality=92)
    except MapPlateDependencyError:
        pass
    return composed
""".strip()
        + "\n",
        encoding="utf-8",
    )

    repo_python = ROOT / "python"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_python), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--ignore-missing-imports",
            str(sample),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0, result.stdout
