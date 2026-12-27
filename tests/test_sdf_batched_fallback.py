"""The reference marcher also supports custom scene and primitive evaluation."""
import numpy as np
import pytest

from forge3d import sdf


class ReferenceScene(sdf.SdfScene):
    """Use the custom evaluation path to run the scalar marcher."""


def _reference(scene):
    reference = ReferenceScene()
    reference.primitives = scene.primitives
    reference.operations = scene.operations
    return reference


@pytest.mark.parametrize("case", ["empty", "sphere", "simple", "union", "implicit", "box", "many"])
@pytest.mark.parametrize("shape", [(1, 1), (17, 19), (37, 13)])
def test_cpu_images_match_scalar_evaluation(case, shape):
    renderer = sdf.HybridRenderer(*shape)
    if shape == (37, 13):
        renderer.set_camera((2, 1, 5), (0.25, 0, 0), fov_degrees=57.0)
    scene = sdf.SdfScene()
    if case == "simple":
        scene = sdf.create_simple_scene()
    if case == "box":
        scene.add_primitive(sdf.create_box((0.2, 0, 0), (0.8, 1.1, 0.6), 93))
    if case in {"sphere", "union", "implicit"}:
        scene.add_primitive(sdf.create_sphere((0, 0, 0), 1.0, 1))
    if case in {"union", "implicit"}:
        scene.add_primitive(sdf.create_sphere((0, 0, 0), 1.0, 2))
    if case == "union":
        scene.add_operation(sdf.CsgOperation.UNION, 0, 1)
    if case == "many":
        for i in range(8):
            scene.add_primitive(sdf.create_sphere((i / 2 - 1.75, i % 2 - 0.5, 0), 0.6, i % 4))

    result = renderer._render_cpu_fallback(scene, [])
    expected = renderer._render_cpu_fallback(_reference(scene), [])
    np.testing.assert_array_equal(result, expected)
    if case in {"union", "implicit"} and shape != (37, 13):
        assert result[shape[1] // 2, shape[0] // 2, 1 if case == "union" else 0] == 204


def test_custom_sdf_uses_scalar_calls_and_can_override_a_primitive():
    renderer = sdf.HybridRenderer(17, 9)
    scene = sdf.SdfScene()
    primitive = sdf.create_sphere((0, 0, 0), 1.0, 3)
    calls = []

    def distance(point):
        assert all(np.isscalar(coord) for coord in point)
        calls.append(point)
        return 0.0

    primitive.evaluate = distance
    scene.add_primitive(primitive)
    result = renderer._render_cpu_fallback(scene, [])
    assert len(calls) == 17 * 9
    assert (result == [51, 51, 204, 255]).all()


def test_built_in_spheres_use_bounded_batches(monkeypatch):
    if np.result_type(np.float64(1.0), np.zeros(3, dtype=np.float32)) != np.float64:
        pytest.skip("legacy scalar promotion uses the reference marcher")
    scene = sdf.SdfScene()
    scene.add_primitive(sdf.create_sphere((0, 0, 0), 1.0, 2))
    renderer = sdf.HybridRenderer(137, 65)
    calls = []
    original = np.sqrt

    def counted(squared):
        calls.append(np.size(squared))
        return original(squared)

    monkeypatch.setattr(np, "sqrt", counted)
    result = renderer._render_cpu_fallback(scene, [])
    assert 1 < max(calls) <= 8192
    assert len(calls) <= 2 * 64
    assert (result[..., 3] == 255).all()


def test_class_override_receives_scalar_points(monkeypatch):
    def evaluate(self, point):
        assert isinstance(point, tuple) and all(np.isscalar(c) for c in point)
        return 0.0, 2

    scene = sdf.create_simple_scene()
    monkeypatch.setattr(sdf.SdfScene, "evaluate", evaluate)
    result = sdf.HybridRenderer(4, 3)._render_cpu_fallback(scene, [])
    assert (result == [51, 204, 51, 255]).all()


def test_nonfinite_union_keeps_right_child_on_unordered_comparison():
    scene = sdf.SdfScene()
    scene.add_primitive(sdf.create_sphere((0, 0, 0), 1.0, 1))
    scene.add_primitive(sdf.create_sphere((0, 0, 0), float("nan"), 2))
    scene.add_operation(sdf.CsgOperation.UNION, 0, 1)
    renderer = sdf.HybridRenderer(3, 5)
    np.testing.assert_array_equal(
        renderer._render_cpu_fallback(scene, []),
        renderer._render_cpu_fallback(_reference(scene), []),
    )
