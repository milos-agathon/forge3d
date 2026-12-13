"""Analytic gates for the MapScene linear-light compositors."""

from dataclasses import replace

import numpy as np
import pytest

from forge3d import MapScene, LightingPreset, OutputSpec, TerrainSource, VectorOverlay, anamnesis
from forge3d._map_scene_render import _blend_region, _draw_disc
from forge3d._rgba_composite import RgbaLayer, over, resize, to_linear_premultiplied, to_srgb8
from forge3d.map_scene import _composite_native_vector_layers


def _working(rgba):
    return to_linear_premultiplied(RgbaLayer(np.asarray(rgba, dtype=np.uint8), "srgb", "straight"))


def _decode_sample(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _encode_sample(value):
    encoded = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
    return round(255 * encoded)


def _reference_over(dst, src, coverage):
    # Scalar straight-alpha reference using coverage and opacity as linear quantities.
    source_weight = coverage * src[3] / 255
    destination_weight = (1 - source_weight) * dst[3] / 255
    weight = source_weight + destination_weight
    if weight == 0:
        return (0, 0, 0, 0)
    rgb = []
    for before, paint in zip(dst[:3], src[:3]):
        energy = _decode_sample(paint / 255) * source_weight + _decode_sample(before / 255) * destination_weight
        rgb.append(_encode_sample(energy / weight))
    return (*rgb, round(255 * weight))


@pytest.mark.parametrize(
    ("dst", "src", "coverage"),
    [
        ((0, 0, 0, 255), (255, 255, 255, 255), 0.5),
        ((255, 4, 6, 0), (23, 132, 250, 255), 0.5),
        ((17, 83, 199, 89), (255, 0, 255, 0), 1.0),
        ((200, 40, 190, 0), (255, 255, 0, 0), 1.0),
        ((17, 83, 199, 89), (30, 91, 190, 255), 1.0),
        ((160, 200, 40, 105), (254, 25, 110, 120), 0.625),
    ],
)
def test_coverage_matches_scalar_reference(dst, src, coverage):
    layer = _working([[dst]])
    _blend_region(layer, [[coverage]], src)
    assert tuple(to_srgb8(layer).data[0, 0]) == _reference_over(dst, src, coverage)


def test_half_coverage_and_legacy_baseline():
    rgba = np.array([[[0, 0, 0, 255]]], dtype=np.uint8)
    white = (255, 255, 255, 255)
    working = _working(rgba)
    _blend_region(working, [[0.5]], white)
    assert tuple(to_srgb8(working).data[0, 0]) == (188, 188, 188, 255)
    _blend_region(rgba, [[0.5]], white)
    assert tuple(rgba[0, 0]) == (127, 127, 127, 255)


def test_rgba_requires_explicit_conversion():
    straight = RgbaLayer(np.zeros((1, 1, 4), dtype=np.uint8), "srgb", "straight")
    working = to_linear_premultiplied(straight)
    with pytest.raises(ValueError, match="convert the layer first"):
        over(straight, working)
    with pytest.raises(ValueError, match="convert the layer first"):
        over(working, replace(working, alpha_mode="straight"))
    with pytest.raises(ValueError, match="convert the layer first"):
        resize(straight, (2, 2))


def test_associativity_before_quantization():
    rng = np.random.default_rng(65)
    # One over evaluates subtraction, multiplication and addition in binary64.
    # Each rounding contributes at most u = eps/2 in this range. The inner
    # over's error propagates once on the left (6u total), and through both
    # premultiplied RGB and alpha on the right (9u total).
    bound = 15 * np.finfo(np.float64).eps / 2

    random_layers = [_working(rng.integers(0, 256, (31, 23, 4))) for _ in range(3)]
    a, b, c = random_layers
    left = over(a, over(b, c)).data
    right = over(over(a, b), c).data
    assert np.max(np.abs(left - right)) <= bound

    paints = [tuple(rng.integers(0, 256, 4)) for _ in range(2)]
    coverages = rng.random((2, 31, 23))
    a, b = [
        to_linear_premultiplied(
            RgbaLayer(np.array(color, dtype=np.float64) / 255, "srgb", "straight"),
            coverage=coverage,
        )
        for color, coverage in zip(paints, coverages)
    ]
    through_raster = replace(c, data=c.data.copy())
    for color, coverage in zip(reversed(paints), reversed(coverages)):
        _blend_region(through_raster, coverage, color)
    assert np.array_equal(through_raster.data, over(a, over(b, c)).data)
    assert np.max(np.abs(through_raster.data - over(over(a, b), c).data)) <= bound


def test_white_disc_has_no_fringe_before_or_after_resize():
    disc = _working(np.zeros((13, 13, 4), dtype=np.uint8))
    _draw_disc(disc, 6, 6, (255, 255, 255, 255), 3.75, clip_to_geometry=True)
    for overlay in (disc, resize(disc, (9, 9))):
        alpha = overlay.data[..., 3]
        assert ((alpha > 0) & (alpha < 1)).any()
        white = _working(np.full(overlay.shape, 255, dtype=np.uint8))
        assert np.all(to_srgb8(over(overlay, white)).data == 255)
        black_srgb = np.zeros(overlay.shape, dtype=np.uint8)
        black_srgb[..., 3] = 255
        rgb = to_srgb8(over(overlay, _working(black_srgb))).data[..., :3]
        expected = np.array([_encode_sample(value) for value in alpha.flat]).reshape(alpha.shape)
        assert np.all(rgb == expected[..., None])
        center_y, center_x = (dimension // 2 for dimension in alpha.shape)
        assert np.all(np.diff(rgb[center_y, center_x:, 0].astype(int)) <= 0)


def _line_scene(output):
    return MapScene(
        terrain=TerrainSource(data=np.zeros((4, 4), dtype=np.float32), crs="EPSG:32610"),
        lighting=LightingPreset(),
        output=output,
        layers=[VectorOverlay(
            layer_id="line",
            crs="EPSG:32610",
            width_px=1,
            dash_array=[20, 10],
            features=[{"geometry": {"type": "LineString", "coordinates": [(0, 0.5), (1, 0.5)]}}],
            style={"version": 8, "layers": [{"id": "line", "type": "line",
                                           "paint": {"line-color": "#ffffff", "line-opacity": 0.5}}]},
        )],
    )


def test_precise_line_preserves_float_opacity_until_output():
    scene = _line_scene(OutputSpec(5, 5, precise_vector_blend_mode="linear_light"))
    base = np.zeros((5, 5, 4), dtype=np.uint8)
    base[..., 3] = 255
    rendered, drawn = _composite_native_vector_layers(base, scene.recipe, linear_light=True)
    assert drawn
    assert tuple(rendered[2, 2]) == (188, 188, 188, 255)
    assert tuple(rendered[1, 2]) == (0, 0, 0, 255)

    layer = scene.recipe.layers[0]
    layer.features = (*layer.features, *layer.features)
    rendered, drawn = _composite_native_vector_layers(np.zeros_like(base), scene.recipe, linear_light=True)
    assert drawn
    assert tuple(rendered[2, 2]) == (255, 255, 255, 191)  # (0.5 + 0.5 * 0.5) * 255


@pytest.mark.parametrize("depth_checked", [False, True], ids=["screen", "terrain-depth"])
def test_registered_vector_stack_encodes_after_all_layers(monkeypatch, depth_checked):
    from copy import copy, deepcopy
    from types import SimpleNamespace

    from forge3d import _native
    from forge3d import _map_scene_projection as projection

    if _native.get_native_module() is None:
        reservation = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(_native, "get_native_module", lambda: SimpleNamespace(
            _reserve_label_depth_host_allocation=lambda *_: reservation,
        ))
    scene = _line_scene(OutputSpec(5, 5, compositing_mode="linear_light"))
    scene.recipe.terrain.metadata = {
        "registration": "area", "transform": (0, 1, 0, 4, 0, -1),
    }
    layer = scene.recipe.layers[0]
    layer.style["layers"][0]["paint"]["line-opacity"] = 0.002
    base = np.full((5, 5, 4), (128, 128, 128, 255), dtype=np.uint8)
    if depth_checked:
        # This compositor receives depth and projected pixel coordinates from
        # the terrain renderer. One column of the stroke lies behind terrain.
        layer.metadata = {"coordinate_space": "world"}
        layer.features[0]["geometry"]["coordinates"] = [
            projection.TerrainPixel((0.5, 2.5, 0.5)),
            projection.TerrainPixel((4.5, 2.5, 0.5)),
        ]
        depth = np.full((5, 5), 0.75, dtype=np.float32)
        depth[:, 1] = 0.25
        monkeypatch.setattr(projection, "TerrainProjector",
                            lambda _: SimpleNamespace(depth_image=lambda: depth))

    def render(layers):
        scene.recipe.layers = layers
        projected = (copy(scene.recipe) if depth_checked
                     else projection.project_vector_recipe(scene.recipe))
        assert projected is not scene.recipe
        rgba, drawn = projection.composite_projected_vectors(
            base.copy(), projected, scene.recipe, visibility=None,
        )
        assert drawn
        return rgba

    grouped = deepcopy(layer)
    grouped.features = tuple(layer.features) * 3
    expected = render((grouped,))
    assert tuple(expected[2, 2]) == (129, 129, 129, 255)
    if depth_checked:
        np.testing.assert_array_equal(expected[:, 1], base[:, 1])
    split = [deepcopy(layer) for _ in range(3)]
    for index, individual in enumerate(split):
        individual.layer_id = f"line-{index}"
    np.testing.assert_array_equal(render(tuple(split)), expected)


def test_blend_mode_round_trips_and_separates_public_render_cache(tmp_path, monkeypatch):
    class CacheKeyObserved(Exception):
        pass

    cache_directories = []

    def capture_cache(scene, *, frames, cache):
        cache_directories.append(cache)
        raise CacheKeyObserved

    monkeypatch.setattr(anamnesis, "render_sequence", capture_cache)
    default = OutputSpec(5, 5)
    legacy = OutputSpec(5, 5, precise_vector_blend_mode="legacy")
    linear = OutputSpec(5, 5, precise_vector_blend_mode="linear_light")
    all_linear = OutputSpec(5, 5, compositing_mode="linear_light")
    assert default.to_dict() == legacy.to_dict()
    assert "precise_vector_blend_mode" not in legacy.to_dict()
    assert "compositing_mode" not in legacy.to_dict()
    with pytest.raises(ValueError, match="precise_vector_blend_mode"):
        OutputSpec(5, 5, precise_vector_blend_mode="unknown")
    for index, output in enumerate((default, legacy, linear, all_linear)):
        scene = _line_scene(output)
        reloaded = MapScene._recipe_from_dict(scene.recipe.to_dict())
        assert reloaded.output.precise_vector_blend_mode == output.precise_vector_blend_mode
        assert reloaded.output.compositing_mode == output.compositing_mode
        with pytest.raises(CacheKeyObserved):
            scene.render(str(tmp_path / f"frame-{index}.png"), cache=tmp_path / "cache")
    assert cache_directories[0] == cache_directories[1]
    assert cache_directories[1] != cache_directories[2]
    assert len(set(cache_directories)) == 3


def test_ordered_alpha_pass_routes_linear_light_and_is_associative():
    import json
    from forge3d.render_pass import RenderPassInput, RenderPassSpec, compile_passes, execute_passes

    def run(specs, inputs):
        shape = next(iter(inputs.values())).data.shape[:2]
        return execute_passes(json.dumps(compile_passes(specs, inputs, shape)), shape,
                              compositing_mode="linear_light")

    inputs = {"a": RenderPassInput([[[1.0, 1.0, 1.0, 0.5]]]),
              "b": RenderPassInput([[[0.0, 0.0, 0.0, 1.0]]])}
    # Explicit sRGB operations remain available in compatibility mode. The
    # opt-in evaluates Porter-Duff over in linear values in either color space.
    spec = RenderPassSpec("out", "color", ("b", "a"), color_space="srgb")
    rgba = run([spec], inputs)
    assert tuple(np.rint(rgba[0, 0] * 255).astype(int)) == (188, 188, 188, 255)

    rng = np.random.default_rng(65)
    inputs = {name: RenderPassInput(rng.random((31, 23, 4))) for name in "abc"}
    left = run([RenderPassSpec("bc", "color", ("c", "b")),
                RenderPassSpec("out", "color", ("bc", "a"))], inputs)
    right = run([RenderPassSpec("ab", "color", ("b", "a")),
                 RenderPassSpec("out", "color", ("c", "ab"))], inputs)
    # Compare linear premultiplied values before PNG quantization. This route
    # also encodes and decodes sRGB, so the core's arithmetic bound is tested
    # separately on its inputs, before either transfer.
    left = to_linear_premultiplied(RgbaLayer(left, "srgb", "straight")).data
    right = to_linear_premultiplied(RgbaLayer(right, "srgb", "straight")).data
    bound = 15 * np.finfo(np.float64).eps / 2
    assert np.max(np.abs(left - right)) <= bound


def test_display_overlay_and_label_fade_match_independent_reference():
    from forge3d._map_scene_render import _overlay_rgba
    from forge3d.map_scene import _alpha_composite_rgba, _fade_label_run

    black = np.array([[[0, 0, 0, 255]]], dtype=np.uint8)
    translucent_black = np.array([[[0, 0, 0, 128]]], dtype=np.uint8)
    white = np.array([[[255, 255, 255, 255]]], dtype=np.uint8)
    half_white = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)
    for base in (black, translucent_black):
        expected = _reference_over(base[0, 0], half_white[0, 0], 1.0)
        assert tuple(_alpha_composite_rgba(base, half_white, linear_light=True)[0, 0]) == expected
        destination = _working(base)
        _overlay_rgba(destination, half_white, 0, 0)
        assert tuple(to_srgb8(destination).data[0, 0]) == expected
    assert tuple(_fade_label_run(black, white, 0.5, linear_light=True)[0, 0]) == (188, 188, 188, 255)
    assert tuple(_fade_label_run(black, white, 0.5)[0, 0]) == (128, 128, 128, 255)


@pytest.mark.parametrize("site", ["display_overlay", "furniture", "material", "ordered_pass"])
def test_display_compositors_keep_white_disc_edges(site):
    import json

    from forge3d._map_scene_materials import _blend_surface_working
    from forge3d._map_scene_render import _overlay_rgba
    from forge3d.map_scene import _alpha_composite_rgba
    from forge3d.render_pass import RenderPassInput, RenderPassSpec, compile_passes, execute_passes

    def paint(source, below):
        backdrop = _working(below)
        if site == "furniture":
            _overlay_rgba(backdrop, source, 0, 0)
            return to_srgb8(backdrop).data
        if site == "material":
            valid = np.ones(source.shape[:2], dtype=bool)
            return to_srgb8(_blend_surface_working(backdrop, None, source, valid, 1.0)).data
        if site == "ordered_pass":
            inputs = {"below": RenderPassInput(below.astype(np.float64) / 255),
                      "source": RenderPassInput(source.astype(np.float64) / 255)}
            spec = RenderPassSpec("out", "color", ("below", "source"))
            shape = source.shape[:2]
            plan = json.dumps(compile_passes([spec], inputs, shape))
            return np.rint(execute_passes(plan, shape, compositing_mode="linear_light") * 255).astype(np.uint8)
        return _alpha_composite_rgba(below, source, linear_light=True)

    disc = np.full((13, 13, 4), 255, dtype=np.uint8)
    axis = np.arange(13) - 6
    coverage = np.clip(4.25 - np.sqrt(axis[:, None] ** 2 + axis ** 2), 0, 1)
    disc[..., 3] = np.rint(coverage * 255)
    disc[disc[..., 3] == 0, :3] = (51, 17, 209)
    for size in (13, 9):
        source = to_srgb8(resize(_working(disc), (size, size))).data
        black = np.zeros_like(source)
        black[..., 3] = 255
        white = np.full_like(source, 255)
        transparent = paint(source, np.zeros_like(source))
        assert np.all(paint(transparent, white) == 255)
        on_black = paint(source, black)
        expected = np.asarray([_encode_sample(int(alpha) / 255) for alpha in source[..., 3].flat])
        assert np.all(on_black[..., :3] == expected.reshape(size, size, 1))
        assert np.all(np.diff(on_black[size // 2, size // 2:, 0].astype(int)) <= 0)
        half = np.full_like(source, 255)
        half[..., 3] = 128
        assert tuple(paint(half, black)[0, 0]) == (188, 188, 188, 255)


@pytest.mark.gpu_lane
@pytest.mark.parametrize("producer", ["polygon", "oit", "oit_edl"])
def test_native_vector_layers_keep_half_coverage_before_source_over(producer):
    import forge3d as f3d

    probe = f3d.device_probe()
    if probe["status"] != "ok" or probe["software_fallback"]:
        pytest.skip("physical GPU unavailable")
    if producer == "polygon":
        ring = np.array([(-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)])
        rgba = f3d.vector_render_polygons_fill_py(
            16, 16, [ring], fill_rgba=(1.0, 1.0, 1.0, 0.5),
            coordinates_are_ndc=True, linear_light=True,
        )
        alpha_mode = "premultiplied"
        component = 0.5
    else:
        rasterize = getattr(f3d, f"vector_render_{producer}_py")
        edl = {"edl_strength": 0.0} if producer == "oit_edl" else {}
        rgba = rasterize(
            16, 16, points_xy=[(0.0, 0.0)], point_rgba=[(1.0, 1.0, 1.0, 0.5)],
            point_size=[10.0], linear_light=True, **edl,
        )
        alpha_mode = "straight"
        component = 1.0
    assert rgba.dtype == np.float32
    assert tuple(rgba[8, 8]) == (component, component, component, 0.5)
    layer = to_linear_premultiplied(RgbaLayer(rgba, "linear", alpha_mode))
    rng = np.random.default_rng(65)
    below, base = [to_linear_premultiplied(RgbaLayer(rng.random(rgba.shape), "linear", "straight"))
                   for _ in range(2)]
    left = over(layer, over(below, base))
    right = over(over(layer, below), base)
    assert np.max(np.abs(left.data - right.data)) <= 15 * np.finfo(np.float64).eps / 2
    for dimensions in ((16, 16), (33, 33)):
        sampled = resize(layer, dimensions)
        for gray, expected in ((0, 188), (255, 255)):
            backdrop = np.empty_like(sampled.data, dtype=np.uint8)
            backdrop[..., :3] = gray
            backdrop[..., 3] = 255
            output = to_srgb8(over(sampled, _working(backdrop))).data
            center = tuple(index // 2 for index in dimensions)
            assert tuple(output[center]) == (expected, expected, expected, 255)
            if gray == 255:
                assert np.all(output == 255)


@pytest.mark.gpu_lane
@pytest.mark.parametrize("expression", [False, True], ids=["literal", "feature-expression"])
def test_native_polygon_facade_preserves_sub_byte_style_opacity(expression):
    import forge3d as f3d
    from forge3d.map_scene import _native_polygon_payload_for_layers

    probe = f3d.device_probe()
    if probe["status"] != "ok" or probe["software_fallback"]:
        pytest.skip("physical GPU unavailable")
    scene = _line_scene(OutputSpec(32, 32, compositing_mode="linear_light"))
    base = np.zeros((32, 32, 4), dtype=np.uint8)
    base[..., 3] = 255
    geometry = {
        "type": "Polygon",
        "coordinates": [[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.1, 0.1]]],
    }

    def draw(opacity, count, *, split_layers=False):
        layer = VectorOverlay(
            layer_id="fill", crs="EPSG:32610",
            features=[{"geometry": geometry, "properties": {"opacity": opacity}}] * count,
            style={"version": 8, "layers": [{"id": "fill", "type": "fill", "paint": {
                "fill-color": "#ffffff", "fill-opacity": ["get", "opacity"] if expression else opacity,
            }}]},
        )
        scene.recipe.layers = (
            tuple(replace(layer, layer_id=f"fill-{index}", features=[feature])
                  for index, feature in enumerate(layer.features))
            if split_layers else (layer,)
        )
        image, drawn = _composite_native_vector_layers(base, scene.recipe)
        assert drawn
        assert _native_polygon_payload_for_layers([layer], 32, 32)[2][0][3] == round(opacity * 255) / 255
        return image

    opacity = 0.001
    equivalent = 1.0 - (1.0 - opacity) ** 3
    split = draw(opacity, 3)
    grouped = draw(equivalent, 1)
    expected = _encode_sample(equivalent)
    assert tuple(split[16, 16]) == (expected, expected, expected, 255) == (10, 10, 10, 255)
    np.testing.assert_array_equal(split, grouped)
    np.testing.assert_array_equal(draw(opacity, 3, split_layers=True), grouped)


@pytest.mark.gpu_lane
def test_native_label_facade_keeps_faint_runs_in_one_float_stack():
    from copy import deepcopy

    import forge3d as f3d
    from forge3d._native import get_native_module
    from forge3d.map_scene import _composite_native_label_layers, _mapscene_native_label_batches
    from tests._curved_label_fixture import curved_label_scene

    probe = f3d.device_probe()
    if probe["status"] != "ok" or probe["software_fallback"]:
        pytest.skip("physical GPU unavailable")
    scene = curved_label_scene(0)
    scene.recipe.output = OutputSpec(384, 256, compositing_mode="linear_light")
    scene.recipe.reproducibility_profile = f3d.ReproducibilityProfile(seed=2026)
    original = scene.recipe.layers[0]
    original.typography.update(color="#ffffff", halo_width_px=0, halo_color="#00000000")
    plan = scene.compile_plan().label_plans["river"]
    assert len(plan.accepted) == 1
    gray = np.full((256, 384, 4), (128, 128, 128, 255), dtype=np.uint8)

    # Establish exact coverage from the native attachment before encoding alpha.
    [batch] = _mapscene_native_label_batches(scene.recipe, {"river": plan}, 384, 256)
    native = get_native_module()._anamnesis_prepare_label_scene(384, 256, linear_light=True)
    native.set_native_text_atlas(batch["atlas"], batch["channels"], 1.0, px_range=batch["px_range"])
    native.enable_native_text()
    for index, rect in enumerate(batch["rects"]):
        if index in batch["label_starts"]:
            native.begin_native_text_label()
        native.add_native_text_rect_uv_halo(*rect)
    source = native._render_rgba_linear()
    covered = source[..., 3] == 1.0
    assert np.any(covered)
    assert np.any((source[..., 3] > 0) & ~covered)

    def draw(base, opacities):
        layers = []
        plans = {}
        for index, opacity in enumerate(opacities):
            layer = deepcopy(original)
            layer.layer_id = f"river-{index}"
            layers.append(layer)
            faded_plan = deepcopy(plan)
            faded_plan.accepted[0].typography["chronos_alpha"] = opacity
            plans[layer.layer_id] = faded_plan
        scene.recipe.layers = tuple(layers)
        image, drawn = _composite_native_label_layers(base, scene.recipe, plans)
        assert drawn
        return image

    opacity = 0.002
    equivalent = 1.0 - (1.0 - opacity) ** 3
    transparent = draw(np.zeros_like(gray), [1.0])
    split = draw(gray, [opacity] * 3)
    grouped = draw(gray, [equivalent])
    expected = _reference_over((128, 128, 128, 255), (255, 255, 255, 255), equivalent)
    assert expected == (129, 129, 129, 255)
    assert np.all(split[covered] == expected)
    np.testing.assert_array_equal(split[covered], grouped[covered])

    # Native glyph coverage survives the transparent boundary and resize.
    glyphs = resize(_working(transparent), (192, 128))
    white = _working(np.full((128, 192, 4), 255, dtype=np.uint8))
    assert np.all(to_srgb8(over(glyphs, white)).data == 255)
    black = gray.copy()
    black[..., :3] = 0
    half = draw(black, [0.5])
    colors, indices = np.unique(source[..., :3], return_inverse=True)
    expected_edge = np.array([_encode_sample(float(value) * 0.5) for value in colors])
    np.testing.assert_array_equal(half[..., :3], expected_edge[indices].reshape(half.shape[:2] + (3,)))
    assert np.all(half[..., 3] == 255)
    assert np.all(half[covered] == (188, 188, 188, 255))


def test_flat_fill_preserves_the_hole_without_reconstructing_depth(monkeypatch):
    from forge3d import _map_scene_projection as projection
    from forge3d._map_scene_native_inputs import vector_batches
    from tests._concordia_scene import scene

    recipe = scene(width=128, height=96, effects=("ssao",), cartography=False).recipe
    recipe.terrain.data[:] = 0
    recipe.output = OutputSpec(128, 96, compositing_mode="linear_light")

    def square(r):
        return [[-r, -r], [r, -r], [r, r], [-r, r], [-r, -r]]

    recipe.layers = (VectorOverlay(
        layer_id="area", crs="EPSG:32610",
        features=[{"geometry": {"type": "Polygon", "coordinates": [square(9), square(3)]}}],
        style={"layers": [{"type": "fill", "paint": {"fill-color": "#ffffff"}}]},
    ),)
    # This unit fixture isolates the already projected geometry. A flat
    # ground fill needs terrain depth for occlusion, never its inverse.
    projector = projection.TerrainProjector(recipe)
    projected = projection.project_vector_recipe(recipe, projector=projector)
    depth = projector.depth_image(include_buildings=False)
    monkeypatch.setattr(projector, "depth_image", lambda **kwargs: depth)
    monkeypatch.setattr(projector, "params", None)
    monkeypatch.setattr(projection, "TerrainProjector", lambda _: projector)
    batch, = vector_batches(recipe, projected)
    assert batch["rgba"][48, 64, 3] == 0
    assert np.count_nonzero(batch["rgba"][..., 3]) > 50
    np.testing.assert_array_equal(batch["depth"], depth)


@pytest.mark.gpu_lane
def test_concordia_vector_batches_keep_sub_byte_projected_coverage():
    import forge3d as f3d
    from forge3d._map_scene_native_inputs import vector_batches
    from forge3d._map_scene_projection import TerrainProjector, project_vector_recipe
    from tests._concordia_scene import scene as concordia_scene

    probe = f3d.device_probe()
    if probe["status"] != "ok" or probe["software_fallback"]:
        pytest.skip("physical GPU unavailable")
    scene = concordia_scene(width=128, height=96, effects=("ssao",),
                            cartography=False, height_ao=False)
    projector = TerrainProjector(scene.recipe)

    def anchor(u, v):
        if projector._inverse is not None:
            height, width = projector.heightmap.shape
            return list((~projector._inverse) * (0.5 + u * (width - 1), 0.5 + v * (height - 1)))
        x0, y0, x1, y1 = projector.bounds
        return [x0 + u * (x1 - x0), y1 - v * (y1 - y0)]

    geometry = {
        "type": "Polygon",
        "coordinates": [[anchor(u, v) for u, v in (
            (0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75), (0.25, 0.25),
        )]],
    }

    def batches(opacity, count, mode):
        scene.recipe.output = OutputSpec(128, 96, compositing_mode=mode)
        scene.recipe.layers = (VectorOverlay(
            layer_id="fill", crs="EPSG:32610",
            features=[{"geometry": geometry} for _ in range(count)],
            style={"version": 8, "layers": [{"id": "fill", "type": "fill", "paint": {
                "fill-color": "#ffffff", "fill-opacity": opacity,
            }}]},
        ),)
        return vector_batches(scene.recipe, project_vector_recipe(scene.recipe))

    opacity = 0.001
    equivalent = 1 - (1 - opacity)**3
    solid, = batches(1.0, 1, "linear_light")
    solid_mask = solid["rgba"][..., 3] == 1.0
    assert np.any(solid_mask)
    for total, count in ((opacity, 3), (equivalent, 1)):
        result = batches(total, count, "linear_light")
        assert len(result) == count
        for batch in result:
            rgba = batch["rgba"]
            assert batch["linear_light"] and batch["depth_test"]
            assert rgba.dtype == np.float32 and rgba.flags.c_contiguous
            assert np.all(rgba[solid_mask] == np.float32(total))
            assert np.all(rgba[..., :3] <= rgba[..., 3:4])
    legacy = batches(equivalent, 1, "legacy")
    assert legacy[0]["rgba"].dtype == np.uint8
    assert np.all(legacy[0]["rgba"][solid_mask, 3] == 1)


def test_concordia_furniture_upload_matches_direct_float_composition():
    from forge3d import MapFurnitureLayer
    from forge3d._map_scene_native_inputs import furniture_batches
    from forge3d._map_scene_render import _compose_furniture
    from tests._concordia_scene import scene as concordia_scene

    recipe = concordia_scene(width=128, height=96).recipe
    recipe.output = OutputSpec(128, 96, compositing_mode="linear_light")
    recipe.map_furniture = MapFurnitureLayer(title="CONCORDIA", north_arrow={"style": "simple", "size": 24})
    base = np.full((96, 128, 4), (128, 128, 128, 255), dtype=np.uint8)
    direct = base.copy()
    _compose_furniture(direct, recipe)
    batch, = furniture_batches(recipe)
    assert batch["linear_light"] and batch["rgba"].dtype == np.float32
    source = to_linear_premultiplied(RgbaLayer(batch["rgba"], "linear", "premultiplied"))
    grouped = to_srgb8(over(source, _working(base))).data
    assert np.any(grouped != base)
    np.testing.assert_array_equal(grouped, direct)

    recipe.output.compositing_mode = "legacy"
    legacy, = furniture_batches(recipe)
    assert legacy["rgba"].dtype == np.uint8 and not legacy["linear_light"]


@pytest.mark.parametrize("fault", ["image", "opacity", "geometry"])
def test_screen_landmarks_do_not_disappear_or_stand_in_for_world_geometry(tmp_path, fault):
    from forge3d import map_scene as ms
    from forge3d._map_scene_native_inputs import landmark_batches
    from tests.test_recipe_goldens import _textured_gltf_landmark

    recipe = _textured_gltf_landmark(tmp_path).recipe
    layer, = recipe.layers
    material = layer.metadata["textured_materials"][0]
    if fault == "image":
        material["albedo_texture"] = str(tmp_path / "absent.png")
    elif fault == "opacity":
        material["opacity"] = 1.1
    else:
        layer.features = [{"geometry": {"type": "Point", "coordinates": [0, 0]}}]
    base = np.zeros((recipe.output.height, recipe.output.width, 4), dtype=np.uint8)
    if fault == "geometry":
        # A world feature cannot turn into a floating screen emblem.
        assert landmark_batches(recipe) == ([], {})
        _, drawn, metadata = ms._composite_textured_landmark_layers(base, recipe)
        assert not drawn and not metadata
        return
    for draw in (landmark_batches, lambda r: ms._composite_textured_landmark_layers(base, r)):
        with pytest.raises((ValueError, OSError, RuntimeError), match="absent.png|opacity"):
            draw(recipe)


def test_concordia_landmark_upload_retains_unquantized_resized_coverage(tmp_path):
    from PIL import Image
    from forge3d._map_scene_native_inputs import landmark_batches
    from forge3d._native import NATIVE_AVAILABLE
    from tests.test_recipe_goldens import _textured_gltf_landmark

    if not NATIVE_AVAILABLE:
        pytest.skip("glTF landmark requires the native asset importer")
    recipe = _textured_gltf_landmark(tmp_path).recipe
    layer = recipe.layers[0]
    layer.metadata["screen_rect"] = [0, 0, 1, 1]
    texture = np.full((65, 65, 4), 255, dtype=np.uint8)
    yy, xx = np.indices(texture.shape[:2])
    coverage = np.clip(4.25 - np.hypot(xx - 32, yy - 7), 0, 1)
    texture[..., 3] = np.rint(255 * coverage)
    texture[texture[..., 3] == 0, :3] = (51, 17, 209)
    path = tmp_path / "float-edge.png"
    Image.fromarray(texture).save(path)
    material = layer.metadata["textured_materials"][0]
    material.update(albedo_texture=str(path), opacity=1.0)

    for side in (65, 97):
        recipe.output = OutputSpec(side, side, compositing_mode="linear_light")
        [batch], _ = landmark_batches(recipe)
        assert batch["linear_light"] and batch["rgba"].dtype == np.float32
        alpha = np.asarray(Image.fromarray(texture[..., 3].astype(np.float32) / 255)
                           .resize((side, side), Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(batch["rgba"][..., 3], alpha)
        source = to_linear_premultiplied(RgbaLayer(batch["rgba"], "linear", "premultiplied"))
        white = _working(np.full((side, side, 4), 255, dtype=np.uint8))
        assert np.all(to_srgb8(over(source, white)).data == 255)
        black = white.data.copy()
        black[..., :3] = 0.0
        on_black = to_srgb8(over(source, RgbaLayer(black, "linear", "premultiplied"))).data
        expected = np.array([_encode_sample(float(v)) for v in alpha.flat]).reshape(alpha.shape)
        assert np.all(on_black[..., :3] == expected[..., None])
        if side == 97:
            assert 0 < alpha[5, 43] < 0.5 / 255
            assert on_black[5, 43, 0] == 3

    material["opacity"] = 0.001
    faint, _ = landmark_batches(recipe)
    assert np.max(faint[0]["rgba"][..., 3]) == np.float32(0.001)


def test_furniture_and_material_blends_keep_float_grouping():
    from forge3d._map_scene_materials import _blend_surface_working
    from forge3d._map_scene_render import _overlay_rgba

    rng = np.random.default_rng(65)
    a, b, c = [rng.integers(0, 256, (31, 23, 4), dtype=np.uint8) for _ in range(3)]
    foreground = over(_working(a), _working(b))

    left = _working(c)
    _overlay_rgba(left, b, 0, 0)
    _overlay_rgba(left, a, 0, 0)
    right = _working(c)
    _overlay_rgba(right, foreground, 0, 0)
    bound = 15 * np.finfo(np.float64).eps / 2
    assert np.max(np.abs(left.data - right.data)) <= bound

    valid = np.ones(a.shape[:2], dtype=bool)
    left = _blend_surface_working(_working(c), None, b, valid, 1.0)
    left = _blend_surface_working(left, None, a, valid, 1.0)
    assert np.max(np.abs(left.data - right.data)) <= bound


@pytest.fixture
def drape_host_reservation(monkeypatch):
    from types import SimpleNamespace

    from forge3d import _native

    # Budget reservation is the only isolated native dependency in these
    # texel-level checks. The render test exercises the actual GPU upload.
    if _native.get_native_module() is None:
        reservation = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(_native, "get_native_module", lambda: SimpleNamespace(
            _reserve_label_depth_host_allocation=lambda *_: reservation,
        ))


def test_terrain_raster_drape_composes_two_translucent_images(tmp_path, drape_host_reservation):
    import forge3d.map_scene as ms
    from PIL import Image
    from forge3d._map_scene_rasters import terrain_raster_drape

    dem = np.zeros((4, 4), dtype=np.float32)
    layers = []
    for name, rgba in (("black", (0, 0, 0, 128)), ("white", (255, 255, 255, 128))):
        path = tmp_path / f"{name}.png"
        Image.fromarray(np.broadcast_to(np.array(rgba, dtype=np.uint8), (4, 4, 4))).save(path)
        layers.append(ms.RasterOverlay(layer_id=name, path=path, crs="EPSG:32610"))
    scene = MapScene(
        terrain=TerrainSource(data=dem, crs="EPSG:32610"), lighting=LightingPreset(),
        layers=layers, output=OutputSpec(4, 4, compositing_mode="linear_light"),
    )
    with terrain_raster_drape(scene.recipe, dem) as (path, count):
        assert count == 2
        texture = _read_drape_texels(path)
        alpha = 128 / 255
        expected = np.array([alpha, alpha, alpha, alpha + alpha * (1 - alpha)], dtype=np.float16)
        np.testing.assert_array_equal(texture, np.broadcast_to(expected, (*dem.shape, 4)))


def _read_drape_texels(path):
    import struct
    from pathlib import Path

    header_size = struct.calcsize("<II")
    payload = Path(path).read_bytes()
    width, height = struct.unpack_from("<II", payload)
    return np.frombuffer(payload, dtype="<f2", offset=header_size).reshape(height, width, 4)


def test_terrain_drape_grouping_survives_premultiplied_upload(tmp_path, monkeypatch, drape_host_reservation):
    from PIL import Image
    from forge3d import _map_scene_rasters as rasters
    from forge3d.map_scene import RasterOverlay

    height, width = 31, 23
    rng = np.random.default_rng(65)
    images = {name: rng.integers(0, 256, (height, width, 4), dtype=np.uint8) for name in "abc"}
    layers = {}
    for name, image in images.items():
        path = tmp_path / f"{name}.png"
        Image.fromarray(image).save(path)
        layers[name] = RasterOverlay(layer_id=name, path=str(path), crs="EPSG:32610")
    a, b, c = [_working(images[name]) for name in "abc"]
    foreground = over(a, b)
    layers["ab"] = replace(layers["a"], layer_id="ab")

    load_aligned = rasters._overlay_in_terrain_uv

    def aligned_source(layer, recipe, shape):
        # A grouped source has already been aligned and blended in working
        # space. The three ungrouped sources use the real PNG loader.
        if layer.layer_id == "ab":
            return foreground
        return load_aligned(layer, recipe, shape)

    monkeypatch.setattr(rasters, "_overlay_in_terrain_uv", aligned_source)
    dem = np.zeros((height, width), dtype=np.float32)

    def upload(order):
        model = MapScene(
            terrain=TerrainSource(data=dem, crs="EPSG:32610"), lighting=LightingPreset(),
            layers=[layers[name] for name in order],
            output=OutputSpec(width, height, compositing_mode="linear_light"),
        )
        with rasters.terrain_raster_drape(model.recipe, dem) as (path, count):
            assert count == len(order)
            return _read_drape_texels(path).astype(np.float64)

    sequential = upload(("c", "b", "a"))
    grouped = upload(("c", "ab"))
    reference = over(a, over(b, c)).data
    # Normalized channels use at most half the binary16 spacing at one.
    # Rounding to nearest costs half that spacing at each upload.
    upload_rounding = np.finfo(np.float16).eps / 4
    working_rounding = 15 * np.finfo(np.float64).eps / 2
    assert np.max(np.abs(sequential - reference)) <= upload_rounding
    assert np.max(np.abs(grouped - reference)) <= upload_rounding + working_rounding
    assert np.max(np.abs(sequential - grouped)) <= 2 * upload_rounding + working_rounding


@pytest.mark.parametrize("scale", [1, 2], ids=["native-size", "resized"])
def test_terrain_drape_float_upload_preserves_white_disc_edges(tmp_path, scale, drape_host_reservation):
    from PIL import Image
    from forge3d._map_scene_rasters import terrain_raster_drape
    from forge3d.map_scene import RasterOverlay
    size = 8
    y, x = np.indices((size, size)) - (size - 1) / 2
    radius = np.hypot(2.5, 1.5) + 1 / 255
    coverage = np.rint(255 * np.clip(radius - np.hypot(x, y), 0, 1)).astype(np.uint8)
    disc = np.full((size, size, 4), 255, dtype=np.uint8)
    disc[..., 3] = coverage
    disc[coverage == 0, :3] = [51, 17, 209]
    path = tmp_path / "disc.png"
    Image.fromarray(disc.repeat(scale, axis=0).repeat(scale, axis=1)).save(path)
    dem = np.zeros((size, size), dtype=np.float32)
    layer = RasterOverlay(layer_id="white-disc", path=str(path), crs="EPSG:32610", opacity=0.5)
    model = MapScene(
        terrain=TerrainSource(data=dem, crs="EPSG:32610"), lighting=LightingPreset(),
        layers=[layer], output=OutputSpec(size, size, compositing_mode="linear_light"),
    )
    with terrain_raster_drape(model.recipe, dem) as (texture_path, count):
        assert count == 1
        texture = _read_drape_texels(texture_path).astype(np.float64)
    expected = coverage / 510
    expected_texels = np.broadcast_to(expected[..., None].astype(np.float16), texture.shape)
    np.testing.assert_array_equal(texture, expected_texels)
    for backdrop in (0.0, 1.0):
        joined = texture[..., 0] + backdrop * (1 - texture[..., 3])
        expected_rgb = np.vectorize(_encode_sample)(expected + backdrop * (1 - expected))
        np.testing.assert_array_equal(np.vectorize(_encode_sample)(joined), expected_rgb)
    assert np.count_nonzero(coverage == 1) == 8
    assert _encode_sample(1 / 510) == 6
    assert _encode_sample(texture[..., 0].max()) == 188
