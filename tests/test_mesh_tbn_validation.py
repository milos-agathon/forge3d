"""Regression coverage for tangent frame validation and diagnostics."""
import math

import numpy as np
import pytest

from forge3d import mesh


def _frame(angle):
    c, s = math.cos(angle), math.sin(angle)
    return {
        "tangent": [c, 0.0, s],
        "bitangent": [-s, 0.0, c],
        "normal": [0.0, 1.0, 0.0],
        "handedness": -1.0,
    }


def test_rotating_frames_and_inverted_orientation():
    frames = [_frame(i / 90) for i in range(130)]
    for row in frames[::2]:
        row["handedness"] = 1.0
        row["bitangent"] = [-v for v in row["bitangent"]]
    result = mesh.validate_tbn_data(frames)
    assert result == {
        "valid": True, "errors": [], "unit_length_ok": True,
        "orthogonal_ok": True, "handedness_ok": True,
    }


def test_invalid_frames_keep_global_vertex_numbers_and_error_order():
    frames = [_frame(0) for _ in range(8195)]
    frames[4095]["tangent"] = [0.0, 2.0, 0.0]
    frames[4096]["normal"] = [0.0, 0.0, 0.0]
    frames[-1]["handedness"] = 1.0
    result = mesh.validate_tbn_data(frames)
    assert result["errors"] == [
        "Vertex 4095: Tangent length 2.000000 not unit",
        "Vertex 4095: Tangent-normal dot product 2.000000 > tolerance",
        "Vertex 4095: Handedness -1.0 inconsistent with cross product",
        "Vertex 4096: Normal length 0.000000 not unit",
        "Vertex 4096: Handedness -1.0 inconsistent with cross product",
        "Vertex 8194: Handedness 1.0 inconsistent with cross product",
    ]
    assert not any(result[k] for k in ("valid", "unit_length_ok", "orthogonal_ok", "handedness_ok"))


@pytest.mark.parametrize("tolerance", [0.0, 1e-14, 1e-3, 0.5])
def test_borderline_lengths_and_nearly_singular_frames_use_scalar_decisions(tolerance):
    frames = [_frame(0.0) for _ in range(40)]
    frames[0]["tangent"][0] = math.nextafter(1.0 + tolerance, math.inf)
    frames[1]["tangent"][0] = math.nextafter(1.0 + tolerance, 0.0)
    frames[2]["bitangent"] = [1.0, 0.0, 1e-15]
    frames[3]["bitangent"] = [1.0, 0.0, -1e-15]
    expected = mesh.validate_tbn_data(iter(frames), tolerance)
    assert mesh.validate_tbn_data(frames, tolerance) == expected
    assert "Vertex 3: Handedness -1.0 inconsistent with cross product" in expected["errors"]


def test_mixed_arrays_and_missing_keys_preserve_validation_behavior():
    frames = [_frame(0.0) for _ in range(50)]
    frames[1]["tangent"] = np.asarray([1.01, 0, 0], dtype=np.float32)
    assert mesh.validate_tbn_data(frames)["errors"] == ["Vertex 1: Tangent length 1.010000 not unit"]
    del frames[-1]["normal"]
    with pytest.raises(KeyError, match="normal"):
        mesh.validate_tbn_data(frames)
