"""Pixel comparison and diagnostics for the two terrain golden suites."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import forge3d as f3d
from tests._ssim import ssim


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    f3d.numpy_to_png(path, image)


def assert_terrain_golden(
    scene_name: str,
    actual: np.ndarray,
    golden_path: Path,
    *,
    suite: str,
    update: bool,
    artifact_dir: Path | None,
) -> None:
    if update:
        _save_png(golden_path, actual)
        return

    assert golden_path.exists(), (
        f"Missing {suite} golden {golden_path}. "
        "Regenerate with FORGE3D_UPDATE_TERRAIN_GOLDENS=1."
    )

    expected = f3d.png_to_numpy(golden_path)
    assert actual.shape == expected.shape

    mean_abs = float(
        np.mean(np.abs(actual[..., :3].astype(np.float32) - expected[..., :3].astype(np.float32)))
    )
    score = ssim(actual[..., :3], expected[..., :3], data_range=255.0)

    if artifact_dir is not None and (score < 0.995 or mean_abs > 2.0):
        diff = np.abs(actual[..., :3].astype(np.int16) - expected[..., :3].astype(np.int16)).astype(
            np.uint8
        )
        diff_rgba = np.concatenate(
            [diff, np.full(diff.shape[:2] + (1,), 255, dtype=np.uint8)], axis=-1
        )
        _save_png(artifact_dir / f"{scene_name}_actual.png", actual)
        _save_png(artifact_dir / f"{scene_name}_expected.png", expected)
        _save_png(artifact_dir / f"{scene_name}_diff.png", diff_rgba)

    assert score >= 0.995, f"{scene_name} SSIM too low: {score:.6f}"
    assert mean_abs <= 2.0, f"{scene_name} mean absolute difference too high: {mean_abs:.4f}"
