"""D02 hand-computed units, masks, colors, bins, legends and recipe proof."""
import json

import numpy as np
import pytest

import forge3d as f3d
from forge3d.raster_style import raster_style_from_dict

PALETTE = (
    ((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)),
    ((255, 255, 0, 255), (0, 255, 255, 255), (255, 0, 255, 255)),
    ((128, 0, 0, 255), (0, 128, 0, 255), (0, 0, 128, 255)),
)


def bivariate(**kwargs):
    args = dict(x_bins=[1, 2], y_bins=[10, 20], palette=PALETTE,
                x_label="Population", y_label="Temperature", x_units="people/km²", y_units="°C")
    return f3d.BivariateRasterStyle(**(args | kwargs))


def scene(terrain, layers=()):
    return f3d.MapScene(terrain=terrain, layers=layers,
        lighting=f3d.LightingPreset(name="daylight"),
        output=f3d.OutputSpec(width=64, height=64))


def test_population_heights_mask_shade_units():
    style = f3d.RasterHeightSurfaceStyle(2, "people/km²", nodata=-1,
                                       low_color=(0, 0, 0, 255), high_color=(200, 100, 50, 255))
    data = np.array([[0, 10, 20], [-1, np.nan, 15]], np.float32)
    result = style.apply(data, valid_mask=np.array([[1, 1, 1], [1, 1, 0]], bool))
    np.testing.assert_allclose(result.heights, [[0, 20, 40], [np.nan, np.nan, np.nan]], equal_nan=True)
    np.testing.assert_array_equal(result.valid_mask, [[1, 1, 1], [0, 0, 0]])
    np.testing.assert_array_equal(result.rgba[0], [[0, 0, 0, 255], [100, 50, 25, 255], [200, 100, 50, 255]])
    assert not result.rgba[1].any()
    assert result.legend["source_units"] == "people/km²"
    assert result.legend["height_units"] == "m"
    assert result.legend["height_range"] == [0, 40]
    np.testing.assert_array_equal(style.apply(np.ones((2, 2), np.float32)).rgba[0, 0], style.low_color)


def test_categorical_exact_ids_colors_and_legend():
    style = f3d.CategoricalRasterStyle({7: PALETTE[0][2], 0: PALETTE[0][0], 2: PALETTE[0][1]},
                                     {0: "bare", 2: "forest", 7: "water"}, nodata=-1, units="class")
    result = style.apply(np.array([[0, 2, 7], [-1, np.nan, 2]], np.float32))
    np.testing.assert_array_equal(result.rgba[0], PALETTE[0])
    np.testing.assert_array_equal(result.classes, [[1, 2, 3], [0, 0, 2]])
    assert result.legend["entries"] == [
        {"class_id": 0, "label": "bare", "rgba": list(PALETTE[0][0])},
        {"class_id": 2, "label": "forest", "rgba": list(PALETTE[0][1])},
        {"class_id": 7, "label": "water", "rgba": list(PALETTE[0][2])}]
    assert result.legend["nodata_rgba"] == [0, 0, 0, 0]
    assert result.legend["units"] == "class"
    np.testing.assert_array_equal(style.apply(np.array([[0, 2, 7]], np.int16)).rgba, [PALETTE[0]])
    for data in [np.array([[3]], np.float32), np.array([[2.5]], np.float32)]:
        with pytest.raises(ValueError, match="invalid_argument"):
            style.apply(data)


@pytest.mark.parametrize("right,xc,yc", [
    (False, [1, 2, 3, 3], [1, 2, 3, 3]),
    (True, [1, 1, 2, 3], [1, 1, 2, 3]),
])
def test_bivariate_boundary_bins_and_axes(right, xc, yc):
    style = bivariate(right=right)
    result = style.apply(np.array([[0, 1, 2, 3, np.nan]], np.float32),
                         np.array([[0, 10, 20, 30, 0]], np.float32))
    np.testing.assert_array_equal(result.x_classes, [xc + [0]])
    np.testing.assert_array_equal(result.y_classes, [yc + [0]])
    np.testing.assert_array_equal(result.rgba[0, :4], [PALETTE[y - 1][x - 1] for x, y in zip(xc, yc)])
    assert not result.rgba[0, 4].any()
    assert result.legend["x_axis"] == {"label": "Population", "units": "people/km²", "bins": [1., 2.], "labels": ["low", "middle", "high"]}
    assert result.legend["y_axis"]["label"] == "Temperature"
    assert result.legend["right_inclusive"] is right


def test_bivariate_all_nine_cells_and_joint_nodata():
    x = np.array([[0, 1, 2]] * 3, np.float32)
    y = np.array([[0] * 3, [10] * 3, [20] * 3], np.float32)
    result = bivariate().apply(x, y)
    np.testing.assert_array_equal(result.rgba, PALETTE)
    np.testing.assert_array_equal(result.classes, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    mask = np.ones((3, 3), bool)
    mask[0, 1] = False
    y[2, 0] = -99
    result = bivariate(y_nodata=-99).apply(x, y, valid_mask=mask)
    assert not result.valid_mask[0, 1] and not result.valid_mask[2, 0]
    assert not result.rgba[0, 1].any() and not result.rgba[2, 0].any()


@pytest.mark.parametrize("factory", [
    lambda: f3d.RasterHeightSurfaceStyle(0, "people"),
    lambda: f3d.RasterHeightSurfaceStyle(float("nan"), "people"),
    lambda: f3d.RasterHeightSurfaceStyle(1, ""),
    lambda: f3d.CategoricalRasterStyle({1: (256, 0, 0, 255)}),
    lambda: f3d.CategoricalRasterStyle({1: PALETTE[0][0]}, {2: "bad"}),
    lambda: bivariate(x_bins=[1, 1]),
    lambda: bivariate(palette=[[(0, 0, 0, 255)]]),
    lambda: bivariate(x_labels=["one"]),
    lambda: bivariate(palette=None),
    lambda: bivariate(palette=[None, None, None]),
    lambda: bivariate(x_bins=None),
    lambda: bivariate(y_labels=None),
])
def test_invalid_style_diagnoses(factory):
    with pytest.raises(ValueError, match="invalid_argument|shape_mismatch"):
        factory()


@pytest.mark.parametrize("data", [np.array([[-2]], np.float32), np.array([[1e38]], np.float32)])
def test_invalid_population_domain_or_overflow(data):
    with pytest.raises(ValueError, match="invalid_argument"):
        f3d.RasterHeightSurfaceStyle(100, "people").apply(data)


def test_invalid_bivariate_shape_empty_and_bins():
    with pytest.raises(ValueError, match="shape_mismatch"):
        bivariate().apply(np.zeros((2, 2), np.float32), np.zeros((3, 2), np.float32))
    with pytest.raises(ValueError, match="empty_raster"):
        bivariate().apply(np.array([[np.nan, 0]], np.float32), np.array([[0, np.nan]], np.float32))
    for bins in ([1, 1], [2, 1], [1, float("inf")], [1]):
        args = bivariate().to_dict()
        args.pop("kind")
        args["x_bins"] = bins
        with pytest.raises(ValueError, match="invalid_argument"):
            f3d.BivariateRasterStyle(**args)


@pytest.mark.parametrize("kind", ["population", "categorical", "bivariate"])
def test_style_bundle_canonical_parameters_results_legends(tmp_path, kind):
    data = np.array([[0., 1., 2.], [2., np.nan, 0.]], np.float32)
    pop = f3d.RasterHeightSurfaceStyle(2, "people", nodata=-99)
    terrain = f3d.TerrainSource(data=data, style=pop, crs="EPSG:3857", metadata={"source_id": "fixture"})
    layers = []
    if kind != "population":
        style = bivariate() if kind == "bivariate" else f3d.CategoricalRasterStyle({i: PALETTE[0][i] for i in range(3)})
        layers = [f3d.RasterOverlay("thematic", data=data, style=style, secondary_data=data * 10 if kind == "bivariate" else None, crs="EPSG:3857")]
    original = scene(terrain, layers)
    bundle1 = tmp_path / "one.forge3d"
    original.save_bundle(bundle1)
    loaded = f3d.MapScene.load_bundle(bundle1)
    assert loaded.recipe.to_dict() == original.recipe.to_dict()
    bundle2 = tmp_path / "two.forge3d"
    loaded.save_bundle(bundle2)
    for path in bundle1.rglob("*.json"):
        assert path.read_bytes() == (bundle2 / path.relative_to(bundle1)).read_bytes(), path
    before = pop.apply(data)
    after = loaded.recipe.terrain.style.apply(loaded.recipe.terrain.data)
    np.testing.assert_allclose(before.heights, after.heights, equal_nan=True)
    assert before.legend == after.legend
    if layers:
        from forge3d.map_scene import _styled_raster_result
        a, b = _styled_raster_result(layers[0]), _styled_raster_result(loaded.recipe.layers[0])
        np.testing.assert_array_equal(a.classes, b.classes)
        np.testing.assert_array_equal(a.rgba, b.rgba)
        assert a.legend == b.legend
    json.dumps(original.recipe.to_dict(), allow_nan=False)


def test_area_majority_style_identity_and_nodata():
    from types import SimpleNamespace
    from forge3d._map_scene_rasters import raster_content_hashes
    from forge3d.raster_style import raster_style_from_dict

    palette = {97: PALETTE[0][1], 0: PALETTE[0][0]}
    nearest = f3d.CategoricalRasterStyle(palette, nodata=-1)
    majority = f3d.CategoricalRasterStyle(palette, nodata=-1, display_sampling="area_majority")
    assert "display_sampling" not in nearest.to_dict()
    assert raster_style_from_dict(majority.to_dict()).to_dict() == majority.to_dict()
    data = np.array([[97, -1, 0]], dtype=np.int64)
    applied = majority.apply(data)
    np.testing.assert_array_equal(applied.classes, [[2, 0, 1]])
    np.testing.assert_array_equal(applied.valid_mask, [[True, False, True]])
    np.testing.assert_array_equal(majority.apply(data[:, 1:2]).rgba, [[[0, 0, 0, 0]]])
    signatures = []
    for style in (nearest, majority):
        layer = f3d.RasterOverlay("cover", data=data, style=style)
        recipe = SimpleNamespace(terrain=None, layers=(layer,))
        signatures.append(raster_content_hashes(recipe)[0])
    assert signatures[0]["sha256"] == signatures[1]["sha256"]
    assert signatures[1]["categorical_sampling"]["policy"] == "area_majority"
    assert "categorical_sampling" not in signatures[0]


@pytest.mark.parametrize("sampling", ["nearest", "area_majority"])
def test_categorical_int64_masks_and_bundle_keep_distinct_classes(tmp_path, sampling):
    low = 1 << 53
    high = low + 1
    palette = {low: PALETTE[0][0], high: PALETTE[0][1]}
    style = f3d.CategoricalRasterStyle(palette, display_sampling=sampling)
    values = np.array([[low, high, high], [high, low, low]], dtype=np.int64)
    valid = np.array([[True, True, False], [True, False, True]])
    masked = np.ma.array(values, mask=~valid)
    plain = style.apply(values)
    for source in (masked, {"array": values, "mask": valid}, np.ma.array(values, mask=False)):
        result = style.apply(source)
        np.testing.assert_array_equal(result.rgba[result.valid_mask], plain.rgba[result.valid_mask])
        assert len(np.unique(result.classes[result.valid_mask])) == 2
    nodata_style = f3d.CategoricalRasterStyle(palette, nodata=high, display_sampling=sampling)
    np.testing.assert_array_equal(nodata_style.apply(values).valid_mask, values == low)

    terrain = f3d.TerrainSource(data=np.zeros(values.shape, dtype=np.float32), crs="EPSG:3857")
    original = scene(terrain, [f3d.RasterOverlay("cover", data=masked, style=style, crs=terrain.crs)])
    bundle = tmp_path / "masked.forge3d"
    original.save_bundle(bundle)
    loaded = f3d.MapScene.load_bundle(bundle)
    assert loaded.recipe.to_dict() == original.recipe.to_dict()
    np.testing.assert_array_equal(style.apply(loaded.recipe.layers[0].data).classes,
                                  style.apply(masked).classes)


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize(("source_epsg", "target_crs"), [
    (32632, "EPSG:32632"), (4326, "OGC:CRS84"), (4979, "EPSG:4326"),
])
def test_area_majority_uses_exact_clipped_affine_mip_coverage(reflected, source_epsg, target_crs):
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    origin = (500000, 4200000) if source_epsg == 32632 else (-3, 4)
    source_transform = from_origin(*origin, 1, 1)
    target_transform = source_transform * Affine.translation(-0.75, 0.375) * Affine.scale(0.5)
    if reflected:
        target_transform *= Affine.translation(4, 0) * Affine.scale(-1, 1)
    layer = f3d.RasterOverlay("cover", data={"array": np.array([[2, 2], [3, 2], [0, 2]], dtype=np.uint8), "info": {
        "crs_authority": {"name": "EPSG", "code": source_epsg}, "width": 2, "height": 3,
        "transform": tuple(source_transform),
    }}, style=f3d.CategoricalRasterStyle({2: PALETTE[0][0], 3: PALETTE[0][1]},
                                         nodata=0, display_sampling="area_majority"))
    base, levels = categorical_overlay_indices(layer, {
        "crs": target_crs, "width": 4, "height": 4, "transform": target_transform,
    }, "area")
    # The complete clipped footprint contains 9/8 square source cells of
    # class 2 and one square source cell of class 3. Dense IDs are 1 and 2.
    expected = [np.array([[0, 1, 1, 1], [0, 2, 2, 1], [0, 2, 2, 1], [0, 2, 2, 1]]),
                np.array([[1, 1], [2, 2]]), np.array([[1]])]
    for actual, reference in zip((base, *levels), expected, strict=True):
        np.testing.assert_array_equal(actual, reference[:, ::-1] if reflected else reference)


def test_area_majority_uses_original_coverage_at_every_terrain_level():
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    crs = "EPSG:3857"
    values = np.ones((8, 8), dtype=np.int16)
    values[:6, :6] = 2
    values[:4:2, :6] = 1
    values[4:6, 4:6] = 0
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 3857}, "width": 8, "height": 8,
        "transform": tuple(from_origin(0, 8, 1, 1)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]},
                                         nodata=0, display_sampling="area_majority"))
    for x_offset in (0, 0.5):
        target = {"crs": crs, "width": 3, "height": 3,
                  "transform": from_origin(x_offset, 8, 2, 2)}
        base, levels = categorical_overlay_indices(layer, target, "area")
        for block, level in zip((1, 2, 4), (base, *levels), strict=True):
            for row, col in np.ndindex(level.shape):
                y0, y1 = 2 * row * block, min(2 * (row + 1) * block, 6)
                x0, x1 = x_offset + 2 * col * block, x_offset + min(2 * (col + 1) * block, 6)
                areas = {1: 0.0, 2: 0.0}
                for y in range(y0, y1):
                    for x in range(values.shape[1]):
                        if values[y, x] in areas:
                            areas[values[y, x]] += max(0.0, min(x + 1, x1) - max(x, x0))
                winner = max(areas, key=areas.get)
                assert level[row, col] == (winner if areas[winner] else 0)
        if x_offset == 0:
            assert base[2, 2] == 0
            assert np.count_nonzero(base == 1) > np.count_nonzero(base == 2)
            assert levels[-1].item() == 2


def test_area_majority_counts_rotated_cell_overlap_and_resolves_exact_ties():
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    crs = "EPSG:3857"
    values = np.ones((8, 8), dtype=np.uint8)
    values[3, 3] = 2
    palette = {1: PALETTE[0][0], 2: PALETTE[0][1]}
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 3857}, "width": 8, "height": 8,
        "transform": tuple(Affine(1, 1, 0, 1, -1, 8)),
    }}, style=f3d.CategoricalRasterStyle(palette, display_sampling="area_majority"))
    target = {"crs": crs, "width": 2, "height": 2, "transform": from_origin(6, 9, 1, 1)}
    # The class-2 diamond is inscribed in the 2x2 square. It cuts each
    # cell exactly along a diagonal, so each overlap is one half.
    base, levels = categorical_overlay_indices(layer, target, "area")
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(levels[0], [[1]])

    # The same projected geometry expressed in kilometres is still tied.
    kilometres = ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 "
                  "+k=1 +units=km +nadgrids=@null +wktext +no_defs +type=crs")
    base, levels = categorical_overlay_indices(layer, {
        **target, "crs": kilometres, "transform": from_origin(0.006, 0.009, 0.001, 0.001),
    }, "area")
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(levels[0], [[1]])

    # Shifting east by 1/4 yields 11/16 and 9/32 class-2 coverage per
    # left and right cell respectively. Their combined area is under half.
    target["transform"] = from_origin(6.25, 9, 1, 1)
    base, levels = categorical_overlay_indices(layer, target, "area")
    np.testing.assert_array_equal(base, [[2, 1], [2, 1]])
    np.testing.assert_array_equal(levels[0], [[1]])

    # Moving the projection origin changes coordinate labels only. Test
    # both the four exact ties and the coarsest footprint with 31/64 class 2.
    for units, metres in (("m", 1), ("km", 1000)):
        translated_crs = f"+proj=webmerc +R=6378137 +x_0=1000 +y_0=-250 +units={units} +type=crs"
        for shift, expected in ((0, [[1, 1], [1, 1]]), (0.25, [[2, 1], [2, 1]])):
            transform = from_origin((1006 + shift) / metres, -241 / metres, 1 / metres, 1 / metres)
            base, levels = categorical_overlay_indices(layer, {
                **target, "crs": translated_crs, "transform": transform,
            }, "area")
            np.testing.assert_array_equal(base, expected)
            np.testing.assert_array_equal(levels[0], [[1]])

    from pyproj import CRS

    standard_wkt = CRS.from_epsg(3857).to_wkt()
    custom_wkt = standard_wkt.removesuffix(',ID["EPSG",3857]]') + ']'
    custom_wkt = custom_wkt.replace('PARAMETER["False easting",0,', 'PARAMETER["False easting",1000,', 1)
    for wkt, origin in ((standard_wkt, 6), (custom_wkt, 1006)):
        for shift, expected in ((0, [[1, 1], [1, 1]]), (0.25, [[2, 1], [2, 1]])):
            base, levels = categorical_overlay_indices(layer, {
                **target, "crs": wkt, "transform": from_origin(origin + shift, 9, 1, 1),
            }, "area")
            np.testing.assert_array_equal(base, expected)
            np.testing.assert_array_equal(levels[0], [[1]])

    # Cells touching the only valid source cell at a vertex have zero area.
    layer.style = f3d.CategoricalRasterStyle(palette, nodata=1, display_sampling="area_majority")
    target.update(width=3, height=3, transform=from_origin(6, 9, 1, 1))
    base, levels = categorical_overlay_indices(layer, target, "area")
    np.testing.assert_array_equal(base, [[2, 2, 0], [2, 2, 0], [0, 0, 0]])
    np.testing.assert_array_equal(levels[0], [[2, 0], [0, 0]])
    np.testing.assert_array_equal(levels[1], [[2]])


@pytest.mark.parametrize(("epsg", "origin_y", "false_northing"), [(32632, 4200000, 0), (32732, 7000000, 10000000)])
def test_area_majority_uses_exact_utm_false_origin_coverage(epsg, origin_y, false_northing):
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    values = np.ones((8, 8), dtype=np.uint8)
    values[3, 3] = 2
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": epsg}, "width": 8, "height": 8,
        "transform": tuple(Affine(1, 1, 499994, 1, -1, origin_y + 8)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]}, display_sampling="area_majority"))
    target_crs = (f"+proj=tmerc +lat_0=0 +lon_0=9 +k=0.9996 +x_0=501000 +y_0={false_northing + 750} "
                  "+datum=WGS84 +units=m +type=crs")
    for shift, expected in ((0, [[1, 1], [1, 1]]), (0.25, [[2, 1], [2, 1]])):
        base, levels = categorical_overlay_indices(layer, {
            "crs": target_crs, "width": 2, "height": 2,
            "transform": from_origin(501000 + shift, origin_y + 759, 1, 1),
        }, "area")
        np.testing.assert_array_equal(base, expected)
        np.testing.assert_array_equal(levels[-1], [[1]])


@pytest.mark.parametrize("epsg,transform,marked_class,expected_base,expected_mip", [
    (
        32630, (81131.11606062943, 27043.705353543144, 527042.735836588,
                83545.32383378065, -167090.6476675613, 6762890.55270315),
        "diagonal", [[2, 2], [2, 2]], 2,
    ),
    (
        3413, (83974.05277184016, 27991.350923946717, 2167032.1040550205,
               86283.47701426591, -172566.95402853182, -2364900.557245274),
        "west", [[2, 1], [2, 1]], 1,
    ),
])
def test_area_majority_curved_source_footprints(epsg, transform, marked_class, expected_base, expected_mip):
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    y, x = np.indices((8, 8))
    class_two = x + y < 8 if marked_class == "diagonal" else x < 2
    values = np.where(class_two, 2, 1).astype(np.uint8)
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 4326}, "width": 8, "height": 8,
        "transform": tuple(from_origin(-4, 64, 1, 1)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]}, display_sampling="area_majority"))
    base, levels = categorical_overlay_indices(
        layer, {"crs": f"EPSG:{epsg}", "width": 2, "height": 2, "transform": Affine(*transform)}, "area",
    )
    # Independent clipping in longitude and latitude gives class areas
    # 1.236736/1.294869 for the UTM cell and 4.859428/4.033289 for the polar mip.
    np.testing.assert_array_equal(base, expected_base)
    np.testing.assert_array_equal(levels[0], [[expected_mip]])


@pytest.mark.parametrize("priority,expected", [((), 1), ((2,), 2)])
def test_area_majority_curved_central_meridian_tie(priority, expected):
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    values = np.tile(np.array([1, 1, 2, 2], dtype=np.uint8), (4, 1))
    options = {"priority_classes": priority, "priority_min_coverage": 0.5} if priority else {}
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 4326}, "width": 4, "height": 4,
        "transform": tuple(from_origin(-5, 63, 1, 1)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]},
                                         display_sampling="area_majority", **options))
    # UTM zone 30 reflects evenly about 500 km east and longitude 3 W.
    # The destination cell covers the same source area on both sides.
    base, levels = categorical_overlay_indices(
        layer, {"crs": "EPSG:32630", "width": 1, "height": 1,
                "transform": from_origin(420000, 6850000, 160000, 120000)}, "area",
    )
    np.testing.assert_array_equal(base, [[expected]])
    assert not levels


@pytest.mark.parametrize("source_origin,longitude_step", [(-180, 0.5), (360, -0.5)])
def test_area_majority_counts_both_sides_of_antimeridian(source_origin, longitude_step):
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine
    from rasterio.warp import transform

    longitudes = source_origin + (np.arange(720) + 0.5) * longitude_step
    values = np.tile(np.where(longitudes % 360 < 180, 1, 2).astype(np.uint8), (8, 1))
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 4326}, "width": 720, "height": 8,
        "transform": tuple(Affine(longitude_step, 0, source_origin, 0, -1, 64)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]}, display_sampling="area_majority"))
    x, y = transform("EPSG:4326", "EPSG:32660", [178.5], [61])
    terrain = {"crs": "EPSG:32660", "width": 2, "height": 2,
               "transform": Affine(80000, 26700, x[0], 82800, -165600, y[0])}
    base, levels = categorical_overlay_indices(layer, terrain, "area")
    # Independent periodic clipping gives class-1 and class-2 total areas
    # of 3.681001 and 6.339809 square degrees. Class 1 wins on the left.
    np.testing.assert_array_equal(base, [[1, 2], [1, 2]])
    np.testing.assert_array_equal(levels[0], [[2]])


@pytest.mark.parametrize(("source_definition", "central_meridian"), [
    pytest.param("EPSG:3857", 0, id="web-mercator"),
    pytest.param("+proj=webmerc +R=6378137 +x_0=1000 +y_0=-250 +units=km +type=crs", 0,
                 id="shifted-kilometres"),
    pytest.param("EPSG:3395", 0, id="world-mercator"),
    pytest.param("EPSG:4087", 0, id="equidistant-cylindrical"),
    pytest.param("EPSG:6933", 0, id="cylindrical-equal-area"),
    pytest.param("EPSG:3410", 0, id="spherical-equal-area"),
    pytest.param("+proj=merc +ellps=WGS84 +lat_ts=20 +lon_0=35 +type=crs", 35,
                 id="shifted-mercator-standard-parallel"),
    pytest.param("+proj=eqc +ellps=WGS84 +lat_ts=30 +type=crs", 0,
                 id="equidistant-standard-parallel"),
])
def test_area_majority_wraps_projected_source_at_the_antimeridian(source_definition, central_meridian):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin
    from pyproj import Transformer

    values = np.full((12, 360), 2, dtype=np.uint32)
    values[:, :5] = 1
    values[:, -5:] = 3
    project = Transformer.from_crs(4326, source_definition, always_xy=True)
    x, y = project.transform([central_meridian - 179, central_meridian + 179, central_meridian], [0, 0, 4])
    cell_x = (x[1] - x[0]) / 358
    cell_y = y[2] - y[0]
    source = from_origin(x[0] - cell_x, y[0] + 6 * cell_y, cell_x, cell_y)
    terrain = from_origin(central_meridian + 178, 2, 2, 2)
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, terrain,
        categorical_crs(source_definition), categorical_crs("EPSG:4326"), (), None,
    )
    # The western and eastern edges each contribute exactly two longitude
    # degrees in the same latitude bands. Inland class 2 has no overlap.
    np.testing.assert_array_equal(base, [[3, 1], [3, 1]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_keeps_full_longitude_coverage_at_the_coarsest_level():
    from math import pi

    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    values = np.full((12, 360), 2, dtype=np.uint32)
    values[:, :5] = 1
    values[:, -5:] = 3
    cell = 2 * pi * 6378137 / 360
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), from_origin(-180 * cell, 6 * cell, cell, cell),
        from_origin(0, 2, 180, 2), categorical_crs("EPSG:3857"), categorical_crs("EPSG:4326"), (), None,
    )
    # Each half includes 175 degrees of class 2. The full turn covers all
    # 350 degrees of class 2 at both terrain latitudes.
    np.testing.assert_array_equal(base, [[2, 2], [2, 2]])
    np.testing.assert_array_equal(coarse, [[2]])


@pytest.mark.parametrize("hemisphere", [1, -1], ids=["north", "south"])
def test_area_majority_clips_cells_to_finite_mercator_source_coverage(hemisphere):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine
    from pyproj import Transformer

    project = Transformer.from_crs(4326, 3857, always_xy=True)
    (cell_x, _), (bottom, top) = project.transform([1, 0], [75, 89])
    values = np.tile(np.array([1, 1, 1, 2, 2, 2, 2, 2], dtype=np.uint32)[:, None], (1, 2))
    source = Affine(cell_x, 0, 0, 0, -hemisphere * (top - bottom) / 8, hemisphere * top)
    terrain = Affine(1, 0, 0, 0, -8 * hemisphere, 92 * hemisphere)
    web, geographic = map(categorical_crs, ("EPSG:3857", "EPSG:4326"))

    # Analytic intersections of the northing bands give class 1 a majority
    # over 84–89° and class 2 a majority over the full 76–89° footprint.
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, terrain, web, geographic, (), None)
    np.testing.assert_array_equal(base, [[1, 1], [2, 2]])
    np.testing.assert_array_equal(coarse, [[2]])
    empty, = nonlinear_categorical_levels(
        values, (1, 1), source, Affine(1, 0, 0, 0, -4 * hemisphere, 94 * hemisphere),
        web, geographic, (), None,
    )
    np.testing.assert_array_equal(empty, [[0]])


@pytest.mark.parametrize(("longitude", "units", "conversion", "east", "north"), [
    pytest.param(0, "m", 1, 0, 0, id="metres"),
    pytest.param(20, "km", 1000, 1000, -250, id="shifted-kilometres"),
])
def test_area_majority_votes_at_the_orthographic_horizon(longitude, units, conversion, east, north):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    radius = 6378137 / conversion
    geographic = categorical_crs("+proj=longlat +R=6378137 +type=crs")
    projected = categorical_crs(f"+proj=ortho +lat_0=0 +lon_0={longitude} +R=6378137 "
                                f"+x_0={east} +y_0={north} +units={units} +type=crs")
    east, north = east / conversion, north / conversion
    source = from_origin(longitude - 100, 90, 20, 10)
    values = np.tile(np.array([1, 1, 2, 2, 2, 2], dtype=np.uint32)[:, None], (1, 10))
    # Direct integration of the longitude intervals at each latitude gives
    # 3600 versus 3582.78 square degrees in the coarsest footprint.
    terrain = from_origin(east - radius / 2, north + 1.1 * radius, radius / 2, radius / 5)
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, terrain, geographic, projected, (), None)
    np.testing.assert_array_equal(base, [[1, 1], [2, 2]])
    np.testing.assert_array_equal(coarse, [[1]])
    outside = from_origin(east + 1.1 * radius, north + radius / 2, radius / 8, radius / 8)
    blank, = nonlinear_categorical_levels(values, (1, 1), source, outside, geographic, projected, (), None)
    np.testing.assert_array_equal(blank, [[0]])
    full = from_origin(east - 2 * radius, north + 2 * radius, 4 * radius, 4 * radius)
    visible, = nonlinear_categorical_levels(values, (1, 1), source, full, geographic, projected, (), None)
    np.testing.assert_array_equal(visible, [[2]])


@pytest.mark.parametrize(("hemisphere", "central_meridian"), [
    pytest.param(1, 0, id="north"),
    pytest.param(-1, 170, id="south-dateline"),
])
@pytest.mark.parametrize("ellipsoidal", [False, True], ids=["sphere", "ellipsoid"])
def test_area_majority_keeps_oblique_orthographic_horizon_and_pole(hemisphere, central_meridian, ellipsoidal):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine

    radius = 6378137
    source = Affine(30, 0, -180, 0, -10 * hemisphere, 90 * hemisphere)
    terrain = Affine(radius / 2, 0, -radius / 2, 0, -hemisphere * radius / 5, hemisphere * 1.1 * radius)
    globe = "+datum=WGS84" if ellipsoidal else "+R=6378137"
    geographic = categorical_crs(f"+proj=longlat {globe} +type=crs")
    projected = categorical_crs(f"+proj=ortho +lat_0={30 * hemisphere} +lon_0={central_meridian} "
                                f"{globe} +units=m +type=crs")
    values = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint32)[:, None], (1, 12))
    # On both figures, independent source-cell quadrature gives class 1
    # more than half the area in each base cell and in the coarsest cell.
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, terrain, geographic, projected, (), None)
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(coarse, [[1]])


@pytest.mark.parametrize(("epsg", "latitude"), [(3857, 0), (3857, 30), (3395, 30), (4087, 0), (6933, 30)])
def test_area_majority_orthographic_horizon_counts_original_cylindrical_source(epsg, latitude):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import from_origin

    source_crs = f"EPSG:{epsg}"
    project = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)
    east, north = project.transform(180, 80)
    source = from_origin(-east, north, east / 6, north / 8)
    radius = 6378137
    target = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
    destination = categorical_crs(f"+proj=ortho +lat_0={latitude} +lon_0=0 +datum=WGS84 +units=m +type=crs")
    values = np.tile(np.repeat([1, 2], 6).astype(np.uint32), (16, 1))
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, target, categorical_crs(source_crs), destination, (), None,
    )
    # Each half of the visible source contributes valid area to both
    # terrain rows. Reflection about the central meridian fixes the tie.
    np.testing.assert_array_equal(base, [[1, 2], [1, 2]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_cancels_wrapped_horizon_closure_before_counting_area():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import Affine, from_origin

    east, north = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True).transform(180, 80)
    source = from_origin(-east, north, east / 6, north / 9)
    target = Affine.scale(6378137) * Affine(.4, .13, -.68, -.11, -.29, 1.14) * Affine.translation(1, 0)
    destination = categorical_crs("+proj=ortho +lat_0=30 +lon_0=-40 +datum=WGS84 +units=m +type=crs")
    rows, columns = np.indices((18, 12))
    values = ((rows * 7 + columns * 5 + rows * columns) % 4 + 1).astype(np.uint32)
    values[(rows + columns * 3) % 11 == 0] = 0
    base, = nonlinear_categorical_levels(values, (1, 1), source, target, categorical_crs("EPSG:6933"),
                                          destination, (), None)
    # The source-forward reference gives class 2 about 0.605 cells and
    # class 3 about 0.239. Taking absolute areas per turn makes class 3 win.
    np.testing.assert_array_equal(base, [[2]])


def test_area_majority_orthographic_preserves_source_area_through_regional_datum_identity():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    source = from_origin(-150, 80, 100 / 12, 45 / 16)
    radius = 6378137
    target = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
    geographic = categorical_crs("EPSG:4269")
    destination = categorical_crs("+proj=ortho +lat_0=0 +lon_0=-100 +datum=WGS84 +units=m +type=crs")
    values = np.ones((16, 12), dtype=np.uint32)
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, destination, (), None)
    # The source extent lies inside the published area for the PROJ
    # no-op, and source-forward projection reaches all four terrain cells.
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_orthographic_horizon_preserves_transverse_mercator_source_area():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import from_origin

    source = from_origin(350_000, 6_480_000, 25_000, 62_500)
    destination = "+proj=ortho +lat_0=-35 +lon_0=-3 +datum=WGS84 +units=m +type=crs"
    projection = Transformer.from_crs("EPSG:4326", destination, always_xy=True)
    _, upper = projection.transform(-3, 54.99)
    target = from_origin(-120_000, upper + 10_000, 120_000, 20_000)
    values = np.tile(np.repeat([1, 2], 6).astype(np.uint32), (16, 1))
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, target, categorical_crs("EPSG:32630"), categorical_crs(destination), (), None,
    )
    np.testing.assert_array_equal(base, [[1, 2], [1, 2]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_orthographic_preserves_regional_transverse_mercator_datum_operation():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import from_origin

    source = from_origin(170_000, 980_000, 410_000 / 12, 930_000 / 16)
    destination = "+proj=ortho +lat_0=-35 +lon_0=-3 +datum=WGS84 +units=m +type=crs"
    _, upper = Transformer.from_crs("EPSG:4326", destination, always_xy=True).transform(-3, 54.99)
    target = from_origin(-120_000, upper + 10_000, 120_000, 15_000)
    values = np.ones((16, 12), dtype=np.uint32)
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, target, categorical_crs("EPSG:27700"), categorical_crs(destination), (), None,
    )
    # All four cells receive British National Grid source area under
    # the actual regional, nonidentity datum operation.
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_orthographic_preserves_nonidentity_geographic_datum_operation():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import from_origin

    source = from_origin(-110, 62, 20 / 12, 9 / 16)
    destination = "+proj=ortho +lat_0=-31 +lon_0=-100 +datum=WGS84 +units=m +type=crs"
    _, upper = Transformer.from_crs("EPSG:4326", destination, always_xy=True).transform(-100, 58.99)
    target = from_origin(-120_000, upper + 10_000, 120_000, 15_000)
    values = np.ones((16, 12), dtype=np.uint32)
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, target, categorical_crs("EPSG:4267"), categorical_crs(destination), (), None,
    )
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(coarse, [[1]])


@pytest.mark.parametrize("projection", ["orthographic", "azimuthal"])
def test_area_majority_combines_source_areas_across_grid_free_datum_operations(projection):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import Affine, from_origin

    rows, columns = np.indices((16, 12))
    values = ((rows * 11 + columns * 13 + rows * columns) % 4 + 1).astype(np.uint32)
    values[(rows + 3 * columns) % 11 == 0] = 0
    if projection == "orthographic":
        destination = "+proj=ortho +lat_0=-40 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        _, upper = Transformer.from_crs("EPSG:4326", destination, always_xy=True).transform(-100, 49.99)
        source = Affine(1.61, .09, -110, .031, -.54, 51.75)
        target = Affine(105, 12, -158, -3, -12, upper + 7)
        shape = (3, 3)
        expected = ([[2, 2, 4], [2, 2, 2], [2, 2, 4]], [[2, 2], [2, 4]], [[2]])
        preferred = (expected[0], [[2, 4], [2, 4]], [[2]])
    else:
        destination = "+proj=aeqd +lat_0=49 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        source = from_origin(-110, 52, 20 / 12, 9 / 16)
        target = from_origin(-100, 180, 100, 180)
        shape = (2, 2)
        expected = preferred = ([[2, 2], [2, 1]], [[2]])

    # These reference winners come from forward projection of samples in
    # the original source cells, including the truncated coarser footprints.
    for priority, minimum, reference in (((), None, expected), ((4,), .24, preferred)):
        layers = nonlinear_categorical_levels(
            values, shape, source, target, categorical_crs("EPSG:4267"), categorical_crs(destination),
            priority, minimum,
        )
        for observed, expected_level in zip(layers, reference, strict=True):
            np.testing.assert_array_equal(observed, expected_level)


def test_area_majority_combines_grid_shift_and_helmert_source_areas(tmp_path):
    import multiprocessing

    # The synthetic grid changes PROJ's process-wide data path. Keep that
    # state inside a fresh process so later tests can still launch subprocesses.
    process = multiprocessing.get_context("spawn").Process(
        target=_assert_area_majority_combines_grid_shift_and_helmert_source_areas,
        args=(tmp_path,),
    )
    process.start()
    process.join()
    exit_code = process.exitcode
    process.close()
    assert exit_code == 0


def _assert_area_majority_combines_grid_shift_and_helmert_source_areas(tmp_path):
    from os import pathsep
    from pathlib import Path
    from shutil import copyfile

    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    rasterio = _require_rasterio()
    from pyproj import Transformer, datadir
    from rasterio.transform import from_origin

    # Install a small, synthetic GTG only for this process. Its southern edge
    # crosses the source grid, so PROJ switches between the shift and Helmert.
    with rasterio.open(tmp_path / "ca_nrc_ntv2_0.tif", "w", driver="GTiff", width=13, height=6,
                       count=2, dtype="float32", crs="EPSG:4267",
                       transform=from_origin(-106.5, 52.5, 1, 1)) as grid:
        grid.update_tags(AREA_OR_POINT="Point", TYPE="HORIZONTAL_OFFSET", target_crs_epsg_code="4269")
        grid.set_band_description(1, "latitude_offset")
        grid.set_band_description(2, "longitude_offset")
        grid.set_band_unit(1, "arc-second")
        grid.set_band_unit(2, "arc-second")
        grid.update_tags(2, positive_value="east")
        grid.write(np.full((6, 13), 1, dtype=np.float32), 1)
        grid.write(np.full((6, 13), -2, dtype=np.float32), 2)

    previous = datadir.get_data_dir()
    database = Path(previous.split(pathsep)[0]) / "proj.db"
    copyfile(database, tmp_path / database.name)
    datadir.set_data_dir(pathsep.join((str(tmp_path), previous)))
    try:
        datum = Transformer.from_crs("EPSG:4267", "EPSG:4326", always_xy=True, allow_ballpark=False)
        datum.transform(-100, 48, errcheck=True)
        assert "proj=hgridshift" in datum.get_last_used_operation().definition
        datum.transform(-100, 46, errcheck=True)
        assert "proj=helmert" in datum.get_last_used_operation().definition

        destination = "+proj=ortho +lat_0=-40 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        to_terrain = Transformer.from_crs("EPSG:4326", destination, always_xy=True)
        _, upper = to_terrain.transform(-100, 49.99)
        source = from_origin(-110, 52, 20 / 12, 9 / 16)
        target = from_origin(-120, upper + 10, 120, 15)
        # Each output footprint has strictly positive original class-1
        # coverage. In particular the two upper cells meet the horizon.
        x, y = to_terrain.transform(*datum.transform(
            [-101, -99, -101, -99], [49, 49, 46, 46], errcheck=True,
        ), errcheck=True)
        col, row = ~target * (np.asarray(x), np.asarray(y))
        np.testing.assert_array_equal(np.floor(col), [0, 1, 0, 1])
        np.testing.assert_array_equal(np.floor(row), [0, 0, 1, 1])
        base, coarse = nonlinear_categorical_levels(
            np.ones((16, 12), dtype=np.uint32), (2, 2), source, target,
            categorical_crs("EPSG:4267"), categorical_crs(destination), (), None,
        )
        np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
        np.testing.assert_array_equal(coarse, [[1]])
    finally:
        datadir.set_data_dir(previous)


@pytest.mark.parametrize(("projection", "radius_multiplier", "globe", "expected_base"), [
    pytest.param("aeqd", np.pi, "+R=6378137", [[2, 2], [2, 2]], id="equidistant"),
    pytest.param("laea", 2, "+R=6378137", [[2, 2], [1, 1]], id="equal-area"),
    pytest.param("laea", 2, "+datum=WGS84", [[2, 2], [1, 1]], id="ellipsoidal-equal-area"),
])
def test_area_majority_counts_source_coverage_across_azimuthal_rims(projection, radius_multiplier, globe, expected_base):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    radius = 6378137 * radius_multiplier
    source = from_origin(-180, 90, 30, 10)
    target = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
    geographic = categorical_crs(f"+proj=longlat {globe} +type=crs")
    projected = categorical_crs(f"+proj={projection} +lat_0=0 +lon_0=0 {globe} +units=m +type=crs")
    values = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint32)[:, None], (1, 12))
    # The source-cell reference includes valid coverage on both sides of
    # the antimeridian even in cells extending beyond the circular domain.
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, projected, (), None)
    np.testing.assert_array_equal(base, expected_base)
    np.testing.assert_array_equal(coarse, [[2]])


@pytest.mark.parametrize(("projection", "radius_multiplier", "globe"), [
    pytest.param("aeqd", np.pi, "+R=6378137", id="equidistant"),
    pytest.param("laea", 2, "+R=6378137", id="equal-area"),
    pytest.param("laea", 2, "+datum=WGS84", id="ellipsoidal-equal-area"),
])
@pytest.mark.parametrize("latitude", [30, 90], ids=["oblique", "polar"])
def test_area_majority_combines_both_azimuthal_halves_before_priority(projection, radius_multiplier, globe, latitude):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    radius = 6378137 * radius_multiplier
    source = from_origin(-180, 90, 30, 10)
    target = from_origin(-2 * radius, 2 * radius, 4 * radius, 4 * radius)
    geographic = categorical_crs(f"+proj=longlat {globe} +type=crs")
    projected = categorical_crs(f"+proj={projection} +lat_0={latitude} +lon_0=170 {globe} +units=m +type=crs")
    values = np.tile(np.repeat([1, 2], 6).astype(np.uint32), (18, 1))
    # Each class covers exactly half of the original raster. The priority
    # threshold is inclusive even when it is reached across both halves.
    majority, = nonlinear_categorical_levels(values, (1, 1), source, target, geographic, projected, (), None)
    preferred, = nonlinear_categorical_levels(values, (1, 1), source, target, geographic, projected, (2,), 0.5)
    np.testing.assert_array_equal(majority, [[1]])
    np.testing.assert_array_equal(preferred, [[2]])


def test_area_majority_counts_source_area_across_ellipsoidal_polar_equidistant_rim():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin
    from pyproj import Geod

    radius = 2 * Geod(ellps="WGS84").inv(0, 0, 0, 90)[2]
    source = from_origin(-180, 90, 30, 10)
    target = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
    values = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint32)[:, None], (1, 12))
    geographic = categorical_crs("EPSG:4326")
    projected = categorical_crs("+proj=aeqd +lat_0=-90 +lon_0=0 +datum=WGS84 +units=m +type=crs")
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, projected, (), None)
    # Source-forward quadrature through the antipodal circle selects these
    # winners, including class 2 in the full-source, coarsest footprint.
    np.testing.assert_array_equal(base, [[1, 1], [2, 2]])
    np.testing.assert_array_equal(coarse, [[2]])


@pytest.mark.parametrize(("units", "scale"), [("m", 1), ("km", 1000)])
def test_area_majority_equidistant_beyond_the_longest_shortest_geodesic_is_nodata(units, scale):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    geographic = categorical_crs("EPSG:4326")
    projected = categorical_crs(f"+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +x_0=5000 "
                                f"+y_0=1000 +units={units} +type=crs")
    source = from_origin(-180, 3, 1, 1)
    target = from_origin(20_105_000 / scale, 21_000 / scale, 10_000 / scale, 10_000 / scale)
    values = np.ones((6, 10), dtype=np.uint32)
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, projected, (), None)
    # The inverse provides finite coordinates for these cells, but no
    # shortest geodesic on WGS84 can reach a radius of 20,100 km.
    np.testing.assert_array_equal(base, np.zeros((2, 2)))
    np.testing.assert_array_equal(coarse, [[0]])


def test_area_majority_oblate_equidistant_keeps_coverage_only_inside_the_directional_rim():
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import from_origin

    geographic = categorical_crs("EPSG:4326")
    projected = categorical_crs("+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +type=crs")
    source = from_origin(179.3, 0.00002, 0.025, 0.00002)
    target = from_origin(19_968_000, 10_000, 4_000, 10_000)
    values = np.repeat(np.array([[1], [2]], dtype=np.uint32), 8, axis=1)
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, projected, (), None)
    # Source coverage is north-south symmetric and the east edge of the
    # projection crosses the left column, short of the half-meridian.
    np.testing.assert_array_equal(base, [[1, 0], [2, 0]])
    np.testing.assert_array_equal(coarse, [[1]])
    _, preferred = nonlinear_categorical_levels(values, (2, 2), source, target, geographic, projected, (2,), 0.5)
    np.testing.assert_array_equal(preferred, [[2]])


@pytest.mark.parametrize(("epsg", "turn"), [(3857, 0), (3857, -1), (3395, 0), (4087, 0), (6933, 0), (6933, -1)])
def test_area_majority_equidistant_rim_reduces_the_original_cylindrical_source(epsg, turn):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from pyproj import Transformer
    from rasterio.transform import from_origin

    cylindrical = categorical_crs(f"EPSG:{epsg}")
    projected = categorical_crs("+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +type=crs")
    project = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    x, y = project.transform(179.3, 0.00002)
    dx, dy = project.transform(0.025, 0.00002)
    east, _ = project.transform(180, 0)
    source = from_origin(x + turn * 2 * east, y, dx, dy)
    target = from_origin(19_968_000, 10_000, 4_000, 10_000)
    values = np.repeat(np.array([[1], [2]], dtype=np.uint32), 8, axis=1)
    base, coarse = nonlinear_categorical_levels(values, (2, 2), source, target, cylindrical, projected, (), None)
    np.testing.assert_array_equal(base, [[1, 0], [2, 0]])
    np.testing.assert_array_equal(coarse, [[1]])


def test_area_majority_zero_threshold_priority_still_requires_coverage():
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    values = np.ones((8, 8), dtype=np.uint8)
    values[3, 1] = 2
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 4326}, "width": 8, "height": 8,
        "transform": tuple(from_origin(-4, 64, 1, 1)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]},
                                         display_sampling="area_majority", priority_classes=(2,),
                                         priority_min_coverage=0))
    terrain_transform = Affine(81131.11606062943, 27043.705353543144, 527042.735836588,
                               83545.32383378065, -167090.6476675613, 6762890.55270315)
    terrain = {"crs": "EPSG:32630", "width": 1, "height": 1,
               "transform": terrain_transform * Affine.translation(0, 1)}
    base, levels = categorical_overlay_indices(layer, terrain, "area")
    # The class-2 cell is inside the footprint's bounding box, but the
    # independently projected outline passes more than 0.42 degrees away.
    np.testing.assert_array_equal(base, [[1]])
    assert not levels


def test_area_majority_enclosed_pole_votes_from_the_original_grid():
    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    values = np.ones((4, 8), dtype=np.uint8)
    values[:, :3] = 2
    layer = f3d.RasterOverlay("cover", data={"array": values, "info": {
        "crs_authority": {"name": "EPSG", "code": 4326}, "width": 8, "height": 4,
        "transform": tuple(from_origin(-180, 90, 45, 1)),
    }}, style=f3d.CategoricalRasterStyle({1: PALETTE[0][0], 2: PALETTE[0][1]}, display_sampling="area_majority"))
    terrain = {"crs": "EPSG:3413", "width": 2, "height": 2,
               "transform": Affine(70000, 20000, -65000, 18000, -75000, 45000)}
    base, levels = categorical_overlay_indices(layer, terrain, "area")
    # Independent integration along meridians gives class 1 a majority in
    # each cell, including 68.604 versus 57.495 square degrees around the pole.
    np.testing.assert_array_equal(base, [[1, 1], [1, 1]])
    np.testing.assert_array_equal(levels[0], [[1]])


@pytest.mark.parametrize(("epsg", "longitude", "latitude", "row_step", "quadrants", "lower_half"), [
    pytest.param(3413, -45, 90, -1, [[3, 2], [4, 1]], 1, id="north"),
    pytest.param(3031, 0, -90, 1, [[4, 1], [3, 2]], 2, id="south"),
])
def test_area_majority_preserves_the_pole_on_a_vertex_or_edge(
    epsg, longitude, latitude, row_step, quadrants, lower_half,
):
    from forge3d._categorical_coverage import categorical_crs, nonlinear_categorical_levels
    from forge3d.alignment import _require_rasterio

    _require_rasterio()
    from rasterio.transform import Affine, from_origin

    # These source bands are the four exact quadrants of polar stereographic.
    # Rotation by one quadrant preserves source area and the lowest ID wins
    # a tie around the full square or the two quadrants of its lower half.
    values = np.tile(np.arange(1, 5, dtype=np.uint32), (4, 1))
    source = Affine(90, 0, longitude, 0, row_step, latitude)
    geographic = categorical_crs("EPSG:4326")
    polar = categorical_crs(f"EPSG:{epsg}")
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), source, from_origin(-70000, 70000, 70000, 70000), geographic, polar, (), None,
    )
    np.testing.assert_array_equal(base, quadrants)
    np.testing.assert_array_equal(coarse, [[1]])
    rotated = Affine(70000, 70000, -140000, 70000, -70000, 0)
    rotated_source = Affine(90, 0, longitude - 45 * row_step, 0, row_step, latitude)
    base, coarse = nonlinear_categorical_levels(
        values, (2, 2), rotated_source, rotated, geographic, polar, (), None,
    )
    np.testing.assert_array_equal(base, quadrants)
    np.testing.assert_array_equal(coarse, [[1]])
    base, = nonlinear_categorical_levels(
        values, (1, 1), source, from_origin(-70000, 0, 140000, 70000), geographic, polar, (), None,
    )
    np.testing.assert_array_equal(base, [[lower_half]])


def test_area_majority_priority_uses_full_valid_coverage_and_declared_order():
    from forge3d._map_scene_rasters import categorical_overlay_indices, categorical_sampling_evidence

    palette = {1: PALETTE[0][0], 2: PALETTE[0][1], 3: PALETTE[0][2], 4: PALETTE[1][0]}
    values = np.array([[1, 1, 1, 1], [1, 2, 1, 3], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int16)
    for priorities, minimum, winner in (((4, 3, 2), 0, 3), ((3, 2), 0.125, 3), ((2, 3), 0.125, 2), ((3, 2), 0.25, 1)):
        style = f3d.CategoricalRasterStyle(palette, nodata=0, display_sampling="area_majority",
                                          priority_classes=priorities, priority_min_coverage=minimum)
        style = raster_style_from_dict(style.to_dict())
        layer = f3d.RasterOverlay("cover", data=values, style=style)
        base, levels = categorical_overlay_indices(layer, None, "area")
        np.testing.assert_array_equal(base, values)
        np.testing.assert_array_equal(levels[0], [[2, 3], [0, 0]])
        np.testing.assert_array_equal(levels[1], [[winner]])
        sampling = categorical_sampling_evidence(layer)
        assert sampling["priority_classes"] == list(priorities)
        assert sampling["priority_min_coverage"] == minimum

    # A caller may supply the quotient directly. Use the same binary64 ratio
    # comparison as the streamed reducer at its inclusive boundary.
    style = f3d.CategoricalRasterStyle(palette, nodata=0, display_sampling="area_majority",
                                      priority_classes=(2,), priority_min_coverage=2/11)
    values = np.array([[1, 1, 1, 1], [1, 2, 1, 2], [0, 1, 1, 1]], dtype=np.int16)
    layer = f3d.RasterOverlay("cover", data=values, style=style)
    _, levels = categorical_overlay_indices(layer, None, "area")
    np.testing.assert_array_equal(levels[-1], [[2]])


def test_style_serialization_and_public_exports():
    from forge3d import style
    for obj in (f3d.RasterHeightSurfaceStyle(2, "people"), bivariate(), f3d.CategoricalRasterStyle({1: PALETTE[0][0]})):
        assert getattr(style, type(obj).__name__) is type(obj)
        assert type(obj).__name__ in f3d.__all__
        assert raster_style_from_dict(json.loads(json.dumps(obj.to_dict()))).to_dict() == obj.to_dict()
    assert callable(f3d.OverlayLayer.from_raster_rgba)


def test_single_band_population_bundle_is_byte_identical(tmp_path):
    source = np.array([[[0, 10, 20], [20, np.nan, 0]]], np.float32)
    style = f3d.RasterHeightSurfaceStyle(2, "people/km²")
    terrain = f3d.TerrainSource(data=source, style=style, crs="EPSG:3857", metadata={"source_id": "single-band"})
    assert terrain.data.shape == (2, 3)
    assert terrain.to_dict()["data"]["shape"] == [2, 3]
    original = scene(terrain)
    first = tmp_path / "one.forge3d"
    second = tmp_path / "two.forge3d"
    original.save_bundle(first)
    restored = f3d.MapScene.load_bundle(first)
    restored.save_bundle(second)
    files = {path.relative_to(first) for path in first.rglob("*") if path.is_file()}
    assert files == {path.relative_to(second) for path in second.rglob("*") if path.is_file()}
    for path in files:
        assert (first / path).read_bytes() == (second / path).read_bytes(), path
    before = style.apply(source)
    after = restored.recipe.terrain.style.apply(restored.recipe.terrain.data)
    np.testing.assert_allclose(before.heights, after.heights, equal_nan=True)
    np.testing.assert_array_equal(before.valid_mask, after.valid_mask)
    np.testing.assert_array_equal(before.rgba, after.rgba)
    assert before.legend == after.legend


def test_native_raster_constructor_rejects_invalid_inputs_before_gpu():
    with pytest.raises(ValueError, match="shape"):
        f3d.OverlayLayer.from_raster_rgba(np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(ValueError, match="strength"):
        f3d.OverlayLayer.from_raster_rgba(np.zeros((2, 2, 4), np.uint8), strength=float("nan"))


def test_local_geotiff_nodata_preserved(tmp_path):
    source = np.array([[0, 10], [-99, 20]], np.float32)
    path = tmp_path / "population.tif"
    f3d.gis.write_raster(path, source, crs="EPSG:3857", transform=(0, 1, 0, 2, 0, -1), nodata=-99)
    style = f3d.RasterHeightSurfaceStyle(2, "people/km²")
    result = style.apply(path)
    np.testing.assert_allclose(result.heights, [[0, 20], [np.nan, 40]], equal_nan=True)
    terrain = f3d.TerrainSource(path=path, style=style)
    from forge3d.map_scene import _load_native_heightmap
    np.testing.assert_allclose(_load_native_heightmap(terrain), result.heights, equal_nan=True)


def test_style_decode_rejects_nonfinite_parameters_and_canonicalizes_zero():
    from forge3d.raster_style import raster_values_from_dict
    with pytest.raises(ValueError, match="invalid_argument"):
        raster_values_from_dict({"dtype": "float32", "values": [[float("nan")]]})
    encoded = f3d.TerrainSource(data=np.array([[-0.0, np.nan]], np.float32),
                              style=f3d.RasterHeightSurfaceStyle(1, "people")).to_dict()
    assert encoded["values"]["values"] == [[0, None]]
    assert "NaN" not in json.dumps(encoded, allow_nan=False)


def test_mapscene_invalid_style_blocks_explicitly(tmp_path):
    terrain = f3d.TerrainSource(data=np.ones((2, 2), np.float32), style=f3d.RasterHeightSurfaceStyle(1, "people"), metadata={"source_id": "fixture"})
    bad = f3d.RasterOverlay("bad", data=np.full((2, 2), 5, np.float32), style=f3d.CategoricalRasterStyle({1: PALETTE[0][0]}))
    s = scene(terrain, [bad])
    report = s.validate()
    assert any(d.code == "invalid_raster_style" and d.layer_id == "bad" for d in report.diagnostics)
    assert report.render_blocked(s.render_policy)
    with pytest.raises(Exception, match="invalid_raster_style|diagnostic"):
        s.render(str(tmp_path / "blocked.png"))
    assert not (tmp_path / "blocked.png").exists()
