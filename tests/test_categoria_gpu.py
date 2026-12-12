"""Physical MapScene proof and a replayable baseline flyover for CATEGORIA."""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
import pytest

import forge3d as f3d


ROOT = Path(__file__).resolve().parents[1]
CRS = "EPSG:3857"


def _adapter():
    probe = f3d.device_probe(os.environ.get("WGPU_BACKEND"))
    assert probe["status"] == "ok", probe
    assert probe["device_type"].lower() in {"discretegpu", "integratedgpu"}, probe
    assert not probe.get("software_fallback"), probe
    return probe


def _scene(cells, palette, *, camera_mode, camera, size, policy=None, continuous=False, priority=()):
    terrain = f3d.TerrainSource(
        data=np.zeros_like(cells, dtype=np.float32) if not continuous else cells,
        crs=CRS, elevation_sampling_available=True,
        style=f3d.RasterHeightSurfaceStyle(1, "m"),
        metadata={"width": cells.shape[1], "height": cells.shape[0], "resolution": [1, 1]},
    )
    layers = []
    if not continuous:
        options = {} if policy is None else {"display_sampling": policy}
        if priority:
            options.update(priority_classes=priority, priority_min_coverage=0.5)
        layers.append(f3d.RasterOverlay(
            "land-cover", data=cells, crs=CRS,
            style=f3d.CategoricalRasterStyle(palette, nodata=-1, **options),
        ))
    return f3d.MapScene(
        terrain=terrain, layers=layers, camera=f3d.OrbitCamera(**camera),
        lighting=f3d.LightingPreset(name="daylight", settings={
            "unlit_albedo": True, "cli_params": {"camera_mode": camera_mode},
        }),
        output=f3d.OutputSpec(
            width=size, height=size, aovs=("class_id",) if policy == "area_majority" else (),
        ),
    )


def _render(scene, path, **render_options):
    scene.render(str(path), **render_options)
    assert scene.last_render_backend == "gpu_terrain"
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA"))


def _class_ids(scene):
    path = scene.last_render_metadata["aov_paths"]["class_id"]
    with np.load(path, allow_pickle=False) as output:
        return output["class_id"], output["valid"]


def _decoded_palette(rgba, palette):
    ids = np.full(rgba.shape[:2], -1, dtype=np.int64)
    for class_id, color in palette.items():
        ids[np.all(rgba == color, axis=-1)] = class_id
    return ids


def _palette_counts(rgba, ids, valid, palette):
    shown = _decoded_palette(rgba, palette)
    matches = valid & (shown == ids)
    return {
        "valid": int(np.count_nonzero(valid)),
        "matched": int(np.count_nonzero(matches)),
        "mismatched": int(np.count_nonzero(valid & ~matches)),
        "palette_without_id": int(np.count_nonzero(~valid & (shown != -1))),
    }


@pytest.mark.gpu_lane
def test_categoria_unlit_palette_and_id(tmp_path, monkeypatch):
    from forge3d import certificate

    _adapter()
    payloads = []

    def observe_before_signing(payload):
        payloads.append(payload)
        return payload

    monkeypatch.setattr(certificate, "sign_certificate", observe_before_signing)
    palette = {0: (39, 89, 221, 255), 97: (212, 124, 47, 255)}
    camera = {"distance": 150, "azimuth_deg": -90, "elevation_deg": 60}
    # At one source cell per pixel, the middle nodata patch stays explicit.
    cells = np.full((96, 96), 0, dtype=np.int16)
    cells[32:64, 32:64] = -1
    cells[:32, :32] = 97
    scene = _scene(cells, palette, camera_mode="screen", camera=camera, size=96,
                   policy="area_majority", priority=(97,))
    rgba = _render(scene, tmp_path / "screen.png", certificate=True)
    ids, valid = _class_ids(scene)
    counts = _palette_counts(rgba, ids, valid, palette)
    assert counts["valid"] > 0 and not counts["mismatched"] and not counts["palette_without_id"], counts
    assert valid[16, 16] and ids[16, 16] == 97
    assert valid[80, 80] and ids[80, 80] == 0
    assert not valid[48, 48]
    sampling = scene.last_render_metadata["categorical_sampling"]
    assert sampling["policy"] == "area_majority"
    assert sampling["priority_classes"] == [97] and sampling["priority_min_coverage"] == 0.5
    assert len(payloads) == 1
    payload = payloads[0]
    labels = [entry["label"] for entry in payload["passes"]]
    assert labels[-1] == "mapscene.finalize"
    assert any(label.startswith("terrain.") for label in labels)
    assert payload["categorical_sampling"] == sampling
    assert scene.last_render_metadata["certificate_payload_sha256"] == certificate.payload_sha256(payload)
    (tmp_path / "unsigned-render-evidence.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
@pytest.mark.parametrize("fixture", ["terrain-alignment", "coarser-level", "rotated-tie", "rotated-kilometres",
                                     "rotated-false-easting", "rotated-utm-origin", "rotated-wkt-origin",
                                     "rotated-priority"])
def test_categoria_geotiff_alignment_renders_majority_source_class(tmp_path, fixture):
    from forge3d.alignment import _require_rasterio

    adapter = _adapter()
    rasterio = _require_rasterio()
    from rasterio.transform import Affine, from_origin

    path = tmp_path / "source.tif"
    if fixture == "coarser-level":
        # Three 2x2 footprints tie and select ID 1. Their combined original
        # coverage with the fourth footprint selects ID 2 at the next level.
        pattern = [[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 2, 2], [2, 2, 2, 2]]
        source = np.tile(np.array(pattern, dtype=np.uint8), (96, 96))
        expected = 2
    elif fixture.startswith("rotated-"):
        source = np.ones((8, 8), dtype=np.uint8)
        source[3, 3] = 2
        expected = 2 if fixture == "rotated-priority" else 1
    else:
        source = np.tile(np.array([[1, 1], [1, 2]], dtype=np.uint8), (2, 2))
        expected = 1
    size = source.shape[0]
    terrain_size = size // 2
    source_transform = from_origin(0, size, 1, 1)
    terrain_transform = from_origin(0, size, 2, 2)
    source_crs = CRS
    terrain_crs = CRS
    if fixture.startswith("rotated-"):
        source_transform = Affine(1, 1, 0, 1, -1, 8)
        terrain_transform = from_origin(6, 9, 1, 1)
        terrain_size = 2
        if fixture == "rotated-kilometres":
            terrain_crs = ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 "
                           "+k=1 +units=km +nadgrids=@null +wktext +no_defs +type=crs")
            terrain_transform = from_origin(0.006, 0.009, 0.001, 0.001)
        elif fixture == "rotated-false-easting":
            terrain_crs = "+proj=webmerc +R=6378137 +x_0=1000 +units=m +type=crs"
            terrain_transform = from_origin(1006, 9, 1, 1)
        elif fixture == "rotated-utm-origin":
            source_crs = "EPSG:32632"
            source_transform = Affine(1, 1, 499994, 1, -1, 4200008)
            terrain_crs = ("+proj=tmerc +lat_0=0 +lon_0=9 +k=0.9996 +x_0=501000 +y_0=750 "
                           "+datum=WGS84 +units=m +type=crs")
            terrain_transform = from_origin(501000, 4200759, 1, 1)
        elif fixture == "rotated-wkt-origin":
            from pyproj import CRS as ProjCrs

            wkt = ProjCrs.from_epsg(3857).to_wkt().removesuffix(',ID["EPSG",3857]]') + ']'
            terrain_crs = wkt.replace('PARAMETER["False easting",0,', 'PARAMETER["False easting",1000,', 1)
            terrain_transform = from_origin(1006, 9, 1, 1)
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1,
                       dtype=source.dtype, crs=source_crs, transform=source_transform) as dst:
        dst.write(source, 1)
    palette = {1: (230, 30, 30, 255), 2: (20, 50, 230, 255)}
    terrain = f3d.TerrainSource(data=np.zeros((terrain_size, terrain_size), dtype=np.float32), crs=terrain_crs, metadata={
        "transform": terrain_transform.to_gdal(), "width": terrain_size, "height": terrain_size,
    })
    priority = {"priority_classes": (2,), "priority_min_coverage": 0.5} if fixture == "rotated-priority" else {}
    style = f3d.CategoricalRasterStyle(palette, display_sampling="area_majority", **priority)
    metadata = {"crs_policy": "explicit_transform"} if terrain_crs != source_crs else None
    scene = f3d.MapScene(
        terrain=terrain, layers=[f3d.RasterOverlay("cover", path=str(path), crs=source_crs, style=style, metadata=metadata)],
        camera=f3d.OrbitCamera(distance=150, azimuth_deg=-90, elevation_deg=60),
        lighting=f3d.LightingPreset(name="daylight", settings={
            "unlit_albedo": True, "cli_params": {"camera_mode": "screen"},
        }),
        output=f3d.OutputSpec(width=64, height=64, aovs=("class_id",)),
    )
    rgba = _render(scene, tmp_path / "source-majority.png")
    ids, valid = _class_ids(scene)
    assert valid.all() and (ids == expected).all()
    assert (rgba == palette[expected]).all()
    _record_reproduction(tmp_path, adapter, scene, _palette_counts(rgba, ids, valid, palette))


@pytest.mark.gpu_lane
@pytest.mark.parametrize(
    "compositing_mode,opacity", [("legacy", 1.0), ("linear_light", 1.0), ("linear_light", 0.8)]
)
@pytest.mark.parametrize("case", ["uint8", "int64", "int64-nodata"])
def test_categoria_viewer_geotiff_preserves_exact_class_ids(
    tmp_path, monkeypatch, case, compositing_mode, opacity
):
    from forge3d.alignment import _require_rasterio
    from forge3d.viewer import open_viewer_async

    rasterio = _require_rasterio()
    from rasterio.transform import from_origin

    transform = from_origin(500000, 5200000, 8, 8)
    crs = "EPSG:32631"
    dem = tmp_path / "terrain.tif"
    f3d.gis.write_raster(dem, np.zeros((9, 9), dtype=np.float32), crs=crs,
                         transform=tuple(transform)[:6], registration="area")
    low, high = (10, 11) if case == "uint8" else (2**53, 2**53 + 1)
    palette = {low: (211, 31, 45, 255), high: (35, 189, 63, 255)}
    cells = np.full((9, 9), high, dtype=np.uint8 if case == "uint8" else np.int64)
    cells[:, :4] = low
    mask = np.ones(cells.shape, dtype=bool)
    mask[2, 2] = False
    source = tmp_path / "classes.tif"
    has_nodata = case == "int64-nodata"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(source, "w", driver="GTiff", width=9, height=9, count=1,
                           dtype=cells.dtype, crs=crs, transform=transform,
                           nodata=low if has_nodata else None) as dataset:
            dataset.write(cells, 1)
            dataset.write_mask(mask.astype(np.uint8) * 255)
    if has_nodata:
        # Preserve the exact TIFF marker across Rasterio's double setter.
        raw = source.read_bytes()
        tag = f"{low}\0".encode("ascii")
        assert raw.count(tag) == 1
        source.write_bytes(raw.replace(tag, f"{high}\0".encode("ascii")))
        mask &= cells != high
    style = f3d.CategoricalRasterStyle(palette, display_sampling="area_majority")
    spec = tmp_path / "cover.categoria.json"
    spec.write_text(json.dumps({"source": source.name, "style": style.to_dict()}), encoding="utf-8")
    snapshot = tmp_path / "view.tif"
    monkeypatch.setenv("FORGE3D_VIEWER_COMPOSITING_MODE", compositing_mode)
    with open_viewer_async(width=128, height=96, terrain_path=dem) as viewer:
        viewer.load_overlay("Exact class IDs", spec, opacity=opacity, preserve_colors=True)
        viewer.snapshot_geotiff(snapshot, 16, 16)
        stats = viewer.get_stats()
    single_colour = {}
    if opacity < 1:
        for class_id, colour in palette.items():
            control_spec = tmp_path / f"control-{class_id}.categoria.json"
            control_style = f3d.CategoricalRasterStyle(
                dict.fromkeys(palette, colour), display_sampling="area_majority"
            )
            control_spec.write_text(json.dumps({
                "source": source.name, "style": control_style.to_dict(),
            }), encoding="utf-8")
            control = tmp_path / f"control-{class_id}.tif"
            with open_viewer_async(width=128, height=96, terrain_path=dem) as viewer:
                viewer.load_overlay("Exact class IDs", control_spec, opacity=opacity, preserve_colors=True)
                viewer.snapshot_geotiff(control, 16, 16)
            with rasterio.open(control) as image:
                single_colour[class_id] = np.moveaxis(image.read(), 0, -1)
    companion = tmp_path / "view_aov-class_id.tif"
    with rasterio.open(snapshot) as colour, rasterio.open(companion) as classes:
        assert colour.crs == classes.crs and colour.transform == classes.transform
        dtype = "uint32" if case == "uint8" else "int64"
        assert classes.dtypes == (dtype, dtype)
        ids, valid = classes.read()
        col, row = np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5)
        sx, sy = (~transform) * (colour.transform * (col, row))
        xy = (np.floor(sy).astype(int), np.floor(sx).astype(int))
        expected_valid = mask[xy]
        np.testing.assert_array_equal(valid, expected_valid)
        np.testing.assert_array_equal(ids[expected_valid], cells[xy][expected_valid])
        rgba = np.moveaxis(colour.read(), 0, -1)
        counts = _palette_counts(rgba, ids, expected_valid, palette)
        if opacity == 1:
            assert counts["matched"] == expected_valid.sum() and counts["mismatched"] == 0
            assert counts["palette_without_id"] == 0
        else:
            # The flat terrain and validity are identical in the controls.
            # Each pixel must match the control with its selected class colour.
            for class_id, colour in palette.items():
                selected = expected_valid & (ids == class_id)
                if selected.any():
                    np.testing.assert_array_equal(rgba[selected], single_colour[class_id][selected])
                    assert np.any(rgba[selected] != colour)
            counts = {"valid": int(expected_valid.sum()), "palette_controls_matched": True}
    (tmp_path / "render-evidence.json").write_text(json.dumps({
        "adapter": stats["adapter_name"], "backend": stats["adapter_backend"],
        "driver": stats["adapter_driver_info"], "dtype": dtype, **counts,
    }, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
@pytest.mark.parametrize("opacity,expected_id,expected_code", [
    (float(np.nextafter(np.float32(0.01), np.float32(0))), 0, 25),
    (float(np.nextafter(np.float32(0.01), np.float32(1))), 1, 25),
    (0.5, 1, 188),
], ids=["below-class-cutoff", "above-class-cutoff", "half-coverage"])
def test_categoria_viewer_linear_color_is_independent_of_class_visibility(
    tmp_path, monkeypatch, opacity, expected_id, expected_code
):
    from forge3d.alignment import _require_rasterio
    from forge3d.viewer import open_viewer_async
    from rasterio.transform import from_origin

    rasterio = _require_rasterio()
    transform = from_origin(500000, 5200000, 8, 8)
    crs = "EPSG:32631"
    dem = tmp_path / "terrain.tif"
    f3d.gis.write_raster(dem, np.zeros((9, 9), dtype=np.float32), crs=crs,
                         transform=tuple(transform)[:6], registration="area")
    source = tmp_path / "classes.tif"
    with rasterio.open(source, "w", driver="GTiff", width=9, height=9, count=1,
                       dtype="uint8", crs=crs, transform=transform) as dataset:
        dataset.write(np.ones((9, 9), dtype=np.uint8), 1)

    monkeypatch.setenv("FORGE3D_VIEWER_COMPOSITING_MODE", "linear_light")
    for palette_code in (0, 255):
        style = f3d.CategoricalRasterStyle(
            {1: (palette_code, palette_code, palette_code, 255)}, display_sampling="area_majority",
        )
        spec = tmp_path / f"palette-{palette_code}.categoria.json"
        spec.write_text(json.dumps({"source": source.name, "style": style.to_dict()}), encoding="utf-8")
        snapshot = tmp_path / f"palette-{palette_code}.tif"
        with open_viewer_async(width=128, height=96, terrain_path=dem) as viewer:
            viewer.load_overlay("Coverage over black", spec, opacity=opacity, preserve_colors=True)
            viewer._send_command({"cmd": "set_terrain_pbr", "exposure": 0.0})
            viewer.snapshot_geotiff(snapshot, 16, 16)
            stats = viewer.get_stats()
        with rasterio.open(snapshot) as color:
            np.testing.assert_array_equal(color.read()[:3], expected_code if palette_code else 0)
        with rasterio.open(tmp_path / f"palette-{palette_code}_aov-class_id.tif") as identity:
            class_ids, valid = identity.read()
            np.testing.assert_array_equal(class_ids[valid != 0], expected_id)
            assert int(np.count_nonzero(valid)) == (256 if expected_id else 0)
        (tmp_path / "adapter.json").write_text(json.dumps({
            "adapter": stats["adapter_name"], "backend": stats["adapter_backend"],
            "driver": stats["adapter_driver_info"],
        }), encoding="utf-8")


@pytest.mark.gpu_lane
@pytest.mark.parametrize("georeferenced", [True, False], ids=["georeferenced", "sample-aligned"])
def test_categoria_geotiff_preserves_wide_nodata_and_explicit_mask(tmp_path, georeferenced):
    from forge3d.alignment import _require_rasterio
    from rasterio.transform import from_origin

    adapter = _adapter()
    rasterio = _require_rasterio()
    low, high = 2**53, 2**53 + 1
    source = np.array([[low, high], [low, high]], dtype=np.int64)
    path = tmp_path / "wide-nodata.tif"
    transform = from_origin(0, 2, 1, 1)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                           dtype=source.dtype, nodata=low, crs=CRS, transform=transform) as dst:
            dst.write(source, 1)
            dst.write_mask(np.array([[255, 255], [0, 255]], dtype=np.uint8))
    # Write the exact decimal TIFF tag without passing the marker through
    # Rasterio's floating-point nodata setter.
    original = path.read_bytes()
    tag = f"{low}\0".encode("ascii")
    assert original.count(tag) == 1
    path.write_bytes(original.replace(tag, f"{high}\0".encode("ascii")))
    palette = {low: (230, 30, 30, 255), high: (20, 50, 230, 255)}
    terrain_metadata = {"width": 2, "height": 2, "resolution": [1, 1]}
    if georeferenced:
        terrain_metadata["transform"] = transform.to_gdal()
    terrain = f3d.TerrainSource(data=np.zeros(source.shape, dtype=np.float32), crs=CRS,
                               metadata=terrain_metadata)
    scene = f3d.MapScene(
        terrain=terrain, layers=[f3d.RasterOverlay("cover", path=str(path), crs=CRS,
            style=f3d.CategoricalRasterStyle(palette, display_sampling="area_majority"))],
        camera=f3d.OrbitCamera(distance=150, azimuth_deg=-90, elevation_deg=60),
        lighting=f3d.LightingPreset(name="daylight", settings={
            "unlit_albedo": True, "cli_params": {"camera_mode": "screen"},
        }),
        output=f3d.OutputSpec(width=64, height=64, aovs=("class_id",)),
    )
    rgba = _render(scene, tmp_path / "wide-nodata.png")
    ids, valid = _class_ids(scene)
    expected = np.zeros(valid.shape, dtype=bool)
    expected[:32, :32] = True
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(ids[valid], low)
    counts = _palette_counts(rgba, ids, valid, palette)
    assert counts == {"valid": 1024, "matched": 1024, "mismatched": 0, "palette_without_id": 0}
    _record_reproduction(tmp_path, adapter, scene, counts)


@pytest.mark.gpu_lane
@pytest.mark.parametrize("terrain_units", [None, "m", "km"], ids=["standard", "offset-metres", "offset-kilometres"])
def test_categoria_rotated_web_mercator_uses_geographic_source_area(tmp_path, terrain_units):
    from math import asinh, pi, radians, tan

    from forge3d._map_scene_rasters import categorical_overlay_indices
    from forge3d.alignment import _require_rasterio

    adapter = _adapter()
    rasterio = _require_rasterio()
    from rasterio.transform import Affine, from_origin

    radius = 6378137
    metres_per_degree = radius * pi / 180
    mercator_y = radius * asinh(tan(radians(61)))
    dy = radius * asinh(tan(radians(62))) - mercator_y
    transform = Affine(1.5 * metres_per_degree, 0.5 * metres_per_degree, -2.5 * metres_per_degree,
                       0.75 * dy, -1.5 * dy, mercator_y)
    source = np.ones((8, 8), dtype=np.uint8)
    source[:, :3] = 2
    source_path = tmp_path / "wgs84-classes.tif"
    with rasterio.open(source_path, "w", driver="GTiff", width=8, height=8, count=1, dtype=source.dtype,
                       crs="EPSG:4326", transform=from_origin(-4, 64, 1, 1)) as dst:
        dst.write(source, 1)

    palette = {1: (230, 30, 30, 255), 2: (20, 50, 230, 255)}
    terrain_crs = "EPSG:3857"
    if terrain_units is not None:
        terrain_crs = f"+proj=webmerc +R=6378137 +x_0=1000 +y_0=750 +units={terrain_units} +type=crs"
        units_per_metre = 1 if terrain_units == "m" else 0.001
        transform = Affine.scale(units_per_metre) * Affine.translation(1000, 750) * transform
    scene = f3d.MapScene(
        terrain=f3d.TerrainSource(data=np.zeros((2, 2), dtype=np.float32), crs=terrain_crs,
                                 metadata={"width": 2, "height": 2, "transform": transform.to_gdal()}),
        layers=[f3d.RasterOverlay("cover", path=str(source_path), crs="EPSG:4326",
                 metadata={"crs_policy": "explicit_transform"},
                 style=f3d.CategoricalRasterStyle(palette, display_sampling="area_majority"))],
        camera=f3d.OrbitCamera(distance=150, azimuth_deg=-90, elevation_deg=60),
        lighting=f3d.LightingPreset(name="daylight", settings={
            "unlit_albedo": True, "cli_params": {"camera_mode": "screen"},
        }),
        output=f3d.OutputSpec(width=64, height=64, aovs=("class_id",)),
    )
    rgba = _render(scene, tmp_path / "result.png")
    ids, valid = _class_ids(scene)
    # Independent integration over longitude in the source grid gives class 2
    # 1.419738 square degrees in the lower-left cell versus 1.411106 for class 1.
    assert valid.all()
    expected_base = np.array([[2, 1], [2, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(ids, expected_base.repeat(32, axis=0).repeat(32, axis=1))
    counts = _palette_counts(rgba, ids, valid, palette)
    assert counts == {"valid": 4096, "matched": 4096, "mismatched": 0, "palette_without_id": 0}
    _, levels = categorical_overlay_indices(
        scene.recipe.layers[0], {"crs": terrain_crs, "width": 2, "height": 2, "transform": transform}, "area",
    )
    # The four base winners tie by count, but class 1 covers 7.260916 square
    # degrees versus class 2's 3.670105 in the independent coarsest reference.
    np.testing.assert_array_equal(levels[0], [[1]])
    _record_reproduction(tmp_path, adapter, scene, counts)


@pytest.mark.gpu_lane
@pytest.mark.parametrize("fixture", [
    "interior", "antimeridian", "projected-antimeridian", "world-mercator-antimeridian",
    "equidistant-antimeridian", "equal-area-antimeridian", "pole", "pole-boundary", "mercator-domain",
    "orthographic-horizon", "oblique-orthographic", "ellipsoidal-orthographic",
    "azimuthal-equidistant-rim", "azimuthal-equal-area-rim", "ellipsoidal-azimuthal-equal-area-rim",
    "ellipsoidal-polar-equidistant-rim", "ellipsoidal-equidistant-exterior",
    "ellipsoidal-equidistant-directional-rim", "ellipsoidal-equidistant-mercator-source",
    "ellipsoidal-equidistant-eqc-source", "ellipsoidal-equidistant-equal-area-source",
    "ellipsoidal-equidistant-equal-area-source-exterior",
    "orthographic-mercator-source", "oblique-orthographic-mercator-source",
    "rotated-orthographic-equal-area-source", "orthographic-regional-datum-source", "orthographic-utm-source",
    "orthographic-british-national-grid-source", "orthographic-nonidentity-geographic-source",
    "orthographic-mixed-geographic-datum-source",
])
def test_categoria_curved_geotiff_source_areas_drive_colour_and_id(tmp_path, fixture):
    from forge3d.alignment import _require_rasterio

    adapter = _adapter()
    rasterio = _require_rasterio()
    from rasterio.transform import Affine, from_origin

    projected_sources = {
        "projected-antimeridian": "EPSG:3857",
        "world-mercator-antimeridian": "EPSG:3395",
        "equidistant-antimeridian": "EPSG:4087",
        "equal-area-antimeridian": "EPSG:6933",
    }
    azimuthal_sources = {
        "ellipsoidal-equidistant-mercator-source": "EPSG:3857",
        "ellipsoidal-equidistant-eqc-source": "EPSG:4087",
        "ellipsoidal-equidistant-equal-area-source": "EPSG:6933",
        "ellipsoidal-equidistant-equal-area-source-exterior": "EPSG:6933",
    }
    source_crs = "EPSG:4326"
    if fixture == "antimeridian":
        from rasterio.warp import transform as transform_coordinates

        crs = "EPSG:32660"
        x, y = transform_coordinates("EPSG:4326", crs, [178.5], [61])
        transform = Affine(80000, 26700, x[0], 82800, -165600, y[0])
        source_transform = from_origin(-180, 64, 0.5, 1)
        source = np.tile(np.where(np.arange(720) < 360, 2, 1).astype(np.uint8), (8, 1))
        expected = np.array([[1, 2], [1, 2]])
    elif fixture in projected_sources:
        from pyproj import Transformer

        crs = "EPSG:4326"
        source_crs = projected_sources[fixture]
        transform = from_origin(178, 2, 2, 2)
        project = Transformer.from_crs(crs, source_crs, always_xy=True)
        x, y = project.transform([-179, 179, 0], [0, 0, 4])
        cell_x = (x[1] - x[0]) / 358
        cell_y = y[2] - y[0]
        source_transform = from_origin(x[0] - cell_x, y[0] + 6 * cell_y, cell_x, cell_y)
        source = np.full((12, 360), 2, dtype=np.uint8)
        source[:, :5] = source[:, -5:] = 1
        expected = np.ones((2, 2), dtype=np.int64)
    elif fixture == "pole":
        crs = "EPSG:3413"
        transform = Affine(70000, 20000, -65000, 18000, -75000, 45000)
        source_transform = from_origin(-180, 90, 45, 1)
        source = np.ones((4, 8), dtype=np.uint8)
        source[:, :3] = 2
        expected = np.ones((2, 2), dtype=np.int64)
    elif fixture == "pole-boundary":
        crs = "EPSG:3413"
        transform = from_origin(-70000, 70000, 70000, 70000)
        source_transform = from_origin(-45, 90, 90, 1)
        source = np.tile(np.array([1, 1, 2, 2], dtype=np.uint8), (4, 1))
        # The outer columns touch the source pole from opposite half planes.
        expected = np.array([[2, 1], [2, 1]])
    elif fixture == "mercator-domain":
        from pyproj import Transformer

        crs, source_crs = "EPSG:4326", "EPSG:3857"
        transform = from_origin(0, 92, 1, 8)
        project = Transformer.from_crs(crs, source_crs, always_xy=True)
        (cell_x, _), (bottom, top) = project.transform([1, 0], [75, 89])
        source_transform = from_origin(0, top, cell_x, (top - bottom) / 8)
        source = np.tile(np.array([1, 1, 1, 2, 2, 2, 2, 2], dtype=np.uint8)[:, None], (1, 2))
        expected = np.array([[1, 1], [2, 2]])
    elif fixture == "orthographic-horizon":
        radius = 6378137
        source_crs = "+proj=longlat +R=6378137 +type=crs"
        crs = "+proj=ortho +lat_0=0 +lon_0=0 +R=6378137 +units=m +type=crs"
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        source_transform = from_origin(-100, 90, 20, 10)
        source = np.tile(np.array([1, 1, 2, 2, 2, 2], dtype=np.uint8)[:, None], (1, 10))
        expected = np.array([[1, 1], [2, 2]])
    elif fixture in ("oblique-orthographic", "ellipsoidal-orthographic"):
        radius = 6378137
        globe = "+datum=WGS84" if fixture == "ellipsoidal-orthographic" else "+R=6378137"
        source_crs = f"+proj=longlat {globe} +type=crs"
        crs = f"+proj=ortho +lat_0=30 +lon_0=0 {globe} +units=m +type=crs"
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        source_transform = from_origin(-180, 90, 30, 10)
        source = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint8)[:, None], (1, 12))
        expected = np.ones((2, 2), dtype=np.uint8)
    elif fixture in ("orthographic-mercator-source", "oblique-orthographic-mercator-source"):
        from pyproj import Transformer

        source_crs = "EPSG:3857"
        project = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)
        east, north = project.transform(180, 80)
        source_transform = from_origin(-east, north, east / 6, north / 8)
        source = np.tile(np.repeat([1, 2], 6).astype(np.uint8), (16, 1))
        radius = 6378.137
        latitude = 30 if fixture == "oblique-orthographic-mercator-source" else 0
        crs = f"+proj=ortho +lat_0={latitude} +lon_0=0 +datum=WGS84 +units=km +type=crs"
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        expected = np.array([[1, 2], [1, 2]])
    elif fixture == "rotated-orthographic-equal-area-source":
        from pyproj import Transformer

        source_crs = "EPSG:6933"
        east, north = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True).transform(180, 80)
        source_transform = from_origin(-east, north, east / 6, north / 9)
        rows, columns = np.indices((18, 12))
        source = ((rows * 7 + columns * 5 + rows * columns) % 4 + 1).astype(np.uint8)
        source[(rows + columns * 3) % 11 == 0] = 0
        crs = "+proj=ortho +lat_0=30 +lon_0=-40 +datum=WGS84 +units=km +type=crs"
        transform = Affine.scale(6378.137) * Affine(.4, .13, -.68, -.11, -.29, 1.14)
        expected = np.array([[2, 2], [4, 2]])
    elif fixture == "orthographic-regional-datum-source":
        source_crs = "EPSG:4269"
        source_transform = from_origin(-150, 80, 100 / 12, 45 / 16)
        source = np.ones((16, 12), dtype=np.uint8)
        crs = "+proj=ortho +lat_0=0 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        radius = 6378.137
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        expected = np.ones((2, 2), dtype=np.uint8)
    elif fixture == "orthographic-nonidentity-geographic-source":
        from pyproj import Transformer

        source_crs = "EPSG:4267"
        source_transform = from_origin(-110, 62, 20 / 12, 9 / 16)
        source = np.ones((16, 12), dtype=np.uint8)
        crs = "+proj=ortho +lat_0=-31 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        _, upper = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(-100, 58.99)
        transform = from_origin(-120, upper + 10, 120, 15)
        expected = np.ones((2, 2), dtype=np.uint8)
    elif fixture == "orthographic-mixed-geographic-datum-source":
        from pyproj import Transformer

        source_crs = "EPSG:4267"
        source_transform = from_origin(-110, 52, 20 / 12, 9 / 16)
        source = np.ones((16, 12), dtype=np.uint8)
        crs = "+proj=ortho +lat_0=-40 +lon_0=-100 +datum=WGS84 +units=km +type=crs"
        _, upper = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(-100, 49.99)
        transform = from_origin(-120, upper + 10, 120, 15)
        expected = np.ones((2, 2), dtype=np.uint8)
    elif fixture in ("orthographic-utm-source", "orthographic-british-national-grid-source"):
        from pyproj import Transformer

        if fixture == "orthographic-british-national-grid-source":
            source_crs = "EPSG:27700"
            source_transform = from_origin(170_000, 980_000, 410_000 / 12, 930_000 / 16)
            source = np.ones((16, 12), dtype=np.uint8)
            expected = np.ones((2, 2), dtype=np.uint8)
            stride_y = 15
        else:
            source_crs = "EPSG:32630"
            source_transform = from_origin(350_000, 6_480_000, 25_000, 62_500)
            source = np.tile(np.repeat([1, 2], 6).astype(np.uint8), (16, 1))
            expected = np.array([[1, 2], [1, 2]])
            stride_y = 20
        crs = "+proj=ortho +lat_0=-35 +lon_0=-3 +datum=WGS84 +units=km +type=crs"
        projection = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        _, upper = projection.transform(-3, 54.99)
        transform = from_origin(-120, upper + 10, 120, stride_y)
    elif fixture.endswith("azimuthal-equal-area-rim") or fixture == "azimuthal-equidistant-rim":
        equal_area = fixture.endswith("equal-area-rim")
        globe = "+datum=WGS84" if fixture == "ellipsoidal-azimuthal-equal-area-rim" else "+R=6378137"
        projection = "laea" if equal_area else "aeqd"
        # Author the same footprint in kilometres to fit the native
        # terrain camera's certified coordinate range.
        radius = 6378.137 * (2 if equal_area else np.pi)
        source_crs = f"+proj=longlat {globe} +type=crs"
        crs = f"+proj={projection} +lat_0=0 +lon_0=0 {globe} +units=km +type=crs"
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        source_transform = from_origin(-180, 90, 30, 10)
        source = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint8)[:, None], (1, 12))
        expected = np.array([[2, 2], [1, 1] if equal_area else [2, 2]])
    elif fixture == "ellipsoidal-polar-equidistant-rim":
        from pyproj import Geod

        radius = 2 * Geod(ellps="WGS84").inv(0, 0, 0, 90)[2] / 1000
        crs = "+proj=aeqd +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km +type=crs"
        transform = from_origin(-radius / 2, 1.1 * radius, radius / 2, radius / 5)
        source_transform = from_origin(-180, 90, 30, 10)
        source = np.tile(np.where(np.arange(18) < 2, 1, 2).astype(np.uint8)[:, None], (1, 12))
        expected = np.array([[1, 1], [2, 2]])
    elif fixture == "ellipsoidal-equidistant-exterior":
        crs = "+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +units=km +type=crs"
        transform = from_origin(20100, 20, 10, 10)
        source_transform = from_origin(-180, 3, 1, 1)
        source = np.ones((6, 10), dtype=np.uint8)
        expected = np.zeros((2, 2), dtype=np.uint8)
    elif fixture == "ellipsoidal-equidistant-directional-rim" or fixture in azimuthal_sources:
        crs = "+proj=aeqd +lat_0=0 +lon_0=0 +datum=WGS84 +units=km +type=crs"
        if fixture == "ellipsoidal-equidistant-equal-area-source-exterior":
            transform = from_origin(19990, 10, 2, 2)
            origin, stride = (178, 3), (0.5, 1)
            source = np.ones((6, 4), dtype=np.uint8)
            expected = np.zeros((2, 2), dtype=np.uint8)
        else:
            transform = from_origin(19968, 10, 4, 10)
            origin, stride = (179.3, 0.00002), (0.025, 0.00002)
            source = np.repeat(np.array([[1], [2]], dtype=np.uint8), 8, axis=1)
            expected = np.array([[1, 0], [2, 0]])
        if fixture in azimuthal_sources:
            from pyproj import Transformer

            source_crs = azimuthal_sources[fixture]
            project = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)
            origin, stride = project.transform(*origin), project.transform(*stride)
        source_transform = from_origin(*origin, *stride)
    else:
        crs = "EPSG:32630"
        transform = Affine(81131.11606062943, 27043.705353543144, 527042.735836588,
                           83545.32383378065, -167090.6476675613, 6762890.55270315)
        source_transform = from_origin(-4, 64, 1, 1)
        y, x = np.indices((8, 8))
        source = np.where(x + y < 8, 2, 1).astype(np.uint8)
        expected = np.array([[2, 2], [2, 2]])
    source_path = tmp_path / "classes.tif"
    height, width = source.shape
    with rasterio.open(source_path, "w", driver="GTiff", width=width, height=height, count=1, dtype=source.dtype,
                       crs=source_crs, transform=source_transform) as dst:
        dst.write(source, 1)

    palette = {1: (230, 30, 30, 255), 2: (20, 50, 230, 255)}
    if fixture == "rotated-orthographic-equal-area-source":
        palette.update({3: (20, 190, 40, 255), 4: (245, 210, 30, 255)})
    scene = f3d.MapScene(
        terrain=f3d.TerrainSource(data=np.zeros((2, 2), dtype=np.float32), crs=crs,
                                 metadata={"width": 2, "height": 2, "transform": transform.to_gdal()}),
        layers=[f3d.RasterOverlay("cover", path=str(source_path), crs=source_crs,
                 metadata={"crs_policy": "explicit_transform"},
                 style=f3d.CategoricalRasterStyle(palette, nodata=0, display_sampling="area_majority"))],
        camera=f3d.OrbitCamera(distance=150, azimuth_deg=-90, elevation_deg=60),
        lighting=f3d.LightingPreset(name="daylight", settings={
            "unlit_albedo": True, "cli_params": {"camera_mode": "screen"},
        }),
        output=f3d.OutputSpec(width=64, height=64, aovs=("class_id",)),
    )
    rgba = _render(scene, tmp_path / "result.png")
    ids, valid = _class_ids(scene)
    expected = expected.repeat(32, axis=0).repeat(32, axis=1)
    expected_valid = expected != 0
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(ids[valid], expected[expected_valid])
    counts = _palette_counts(rgba, ids, valid, palette)
    expected_count = int(expected_valid.sum())
    assert counts == {"valid": expected_count, "matched": expected_count, "mismatched": 0, "palette_without_id": 0}
    _record_reproduction(tmp_path, adapter, scene, counts)


@pytest.mark.gpu_lane
def test_categoria_masked_int64_renders_and_exports_both_classes(tmp_path):
    adapter = _adapter()
    low = 1 << 53
    high = low + 1
    palette = {low: (230, 30, 30, 255), high: (20, 50, 230, 255)}
    values = np.ma.array([[low, high], [low, high]], mask=False, dtype=np.int64)
    scene = _scene(values, palette, camera_mode="screen", size=64, policy="area_majority",
                   camera={"distance": 150, "azimuth_deg": -90, "elevation_deg": 60})
    rgba = _render(scene, tmp_path / "masked-int64.png")
    ids, valid = _class_ids(scene)
    counts = _palette_counts(rgba, ids, valid, palette)
    assert valid.all() and (ids[:, :32] == low).all() and (ids[:, 32:] == high).all()
    assert counts["matched"] == 4096 and counts["mismatched"] == 0
    _record_reproduction(tmp_path, adapter, scene, counts)


@pytest.mark.gpu_lane
def test_categoria_certificate_binds_class_grid_and_palette(tmp_path, monkeypatch):
    from forge3d import certificate

    _adapter()
    observed = []

    def observe(payload):
        observed.append(payload)
        return payload

    monkeypatch.setattr(certificate, "sign_certificate", observe)
    palette = {11: (211, 31, 45, 255), 19: (35, 189, 63, 255)}
    cells = np.full((128, 128), 19, dtype=np.int16)
    cells[::2, ::2] = 11
    changed_cells = cells.copy()
    changed_cells[0, 0] = 19
    camera = {"distance": 150, "azimuth_deg": -90, "elevation_deg": 60}
    cases = [
        ("resident", "baseline", cells, palette),
        ("streamed", "baseline", cells, palette),
        ("streamed", "changed-source", changed_cells, palette),
        ("streamed", "changed-palette", cells, {**palette, 11: (41, 85, 219, 255)}),
    ]
    frames, payloads = {}, {}
    for storage, name, source, colors in cases:
        scene = _scene(source, colors, camera_mode="screen", camera=camera, size=64,
                       policy="area_majority", priority=(11,))
        if storage == "streamed":
            scene.recipe.terrain.metadata["virtual_texture"] = {
                "tile_size": 16, "tile_border": 0, "atlas_size": 256,
            }
            scene.recipe.layers[0].metadata = {"categorical_storage": storage}
        frame = _render(scene, tmp_path / f"{storage}-{name}.png", certificate=True)
        ids, valid = _class_ids(scene)
        assert valid.all()
        np.testing.assert_array_equal(ids, 19)
        payload = observed[-1]
        rule = payload["categorical_sampling"]
        assert rule == scene.last_render_metadata["categorical_sampling"]
        assert rule["storage"] == storage and rule["priority_classes"] == [11]
        assert rule["priority_min_coverage"] == 0.5 and rule["tie_break"] == "lowest class ID"
        assert payload["engine"]["wgsl_module_hashes"]["terrain_pbr_pom.aov.shader"]
        frames[storage, name] = frame
        payloads[storage, name] = payload

    baseline = payloads["streamed", "baseline"]["categorical_sampling"]
    resident = payloads["resident", "baseline"]["categorical_sampling"]
    source_change = payloads["streamed", "changed-source"]["categorical_sampling"]
    palette_change = payloads["streamed", "changed-palette"]["categorical_sampling"]
    assert baseline["source_sha256"] == resident["source_sha256"] == palette_change["source_sha256"]
    assert baseline["palette_sha256"] == resident["palette_sha256"] == source_change["palette_sha256"]
    assert baseline["source_sha256"] != source_change["source_sha256"]
    assert baseline["palette_sha256"] != palette_change["palette_sha256"]
    digests = {f"{storage}-{name}": certificate.payload_sha256(payload)
               for (storage, name), payload in payloads.items()}
    assert len(set(digests.values())) == len(cases)
    for frame in frames.values():
        np.testing.assert_array_equal(frame, frames["streamed", "baseline"])
    (tmp_path / "unsigned-payload-digests.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
def test_categoria_ordered_history_certificate_and_reset(tmp_path, monkeypatch):
    from dataclasses import replace
    from forge3d import certificate
    from forge3d.map_scene import _shared_terrain_render_context

    _adapter()
    observed = []

    def observe(payload):
        observed.append(payload)
        return payload

    monkeypatch.setattr(certificate, "sign_certificate", observe)
    palette = {11: (211, 31, 45, 255), 19: (35, 189, 63, 255)}
    cells = np.full((128, 128), 19, dtype=np.int16)
    cells[::2, ::2] = 11
    cells[1::4, 1::4] = -1
    scene = _scene(cells, palette, camera_mode="screen", size=64, policy="area_majority",
                   camera={"distance": 150, "azimuth_deg": -90, "elevation_deg": 60})
    with _shared_terrain_render_context():
        first = _render(scene, tmp_path / "first.png", certificate=True, categorical_history=True)
        first_ids, first_valid = _class_ids(scene)
        first_hash = scene._categorical_history_frame._class_history_sha256()
        next_frame = _render(scene, tmp_path / "next.png", certificate=True, categorical_history=True)
        next_ids, next_valid = _class_ids(scene)
        _render(scene, tmp_path / "standalone.png")
        reset = _render(scene, tmp_path / "reset.png", certificate=True, categorical_history=True)
        layer = scene.recipe.layers[0]
        layer.data = np.where(cells > 0, cells + 100, cells)
        layer.style = replace(layer.style, palette={key + 100: color for key, color in palette.items()},
                              labels=None)
        remapped = _render(scene, tmp_path / "remapped.png", certificate=True, categorical_history=True)
        remapped_ids, remapped_valid = _class_ids(scene)

    np.testing.assert_array_equal(next_frame, first)
    np.testing.assert_array_equal(next_ids, first_ids)
    np.testing.assert_array_equal(next_valid, first_valid)
    np.testing.assert_array_equal(reset, first)
    np.testing.assert_array_equal(remapped, first)
    np.testing.assert_array_equal(remapped_valid, first_valid)
    np.testing.assert_array_equal(remapped_ids[remapped_valid], first_ids[first_valid] + 100)
    counts = _palette_counts(next_frame, next_ids, next_valid, palette)
    assert counts["valid"] and counts["mismatched"] == counts["palette_without_id"] == 0
    assert [payload["categorical_sampling"]["temporal_history"]["supplied_history_sha256"]
            for payload in observed] == [None, first_hash, None, None]
    assert all(payload["engine"]["wgsl_module_hashes"]["terrain_pbr_pom.aov.categorical_history.shader"]
               for payload in observed)


@pytest.mark.gpu_lane
@pytest.mark.parametrize("minified", [False, True], ids=["base-pages", "minified-pages"])
def test_categoria_streamed_integer_pages_drive_colour_and_ids(tmp_path, minified):
    adapter = _adapter()
    palette = {1: (230, 30, 30, 255), 2: (20, 50, 230, 255)}
    if minified:
        pattern = [[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 2, 2], [2, 2, 2, 2]]
        classes = np.tile(np.array(pattern, dtype=np.uint8), (96, 96))
        size = 64
        expected = np.full((size, size), 2, dtype=np.int64)
    else:
        size = 64
        classes = np.ones((size, size), dtype=np.uint8)
        classes[:, size // 2:] = 2
        expected = classes
    scene = _scene(classes, palette, camera_mode="screen", size=size, policy="area_majority",
                   camera={"distance": 150, "azimuth_deg": -90, "elevation_deg": 60})
    # Minification exercises bordered slots of 24 texels. The atlas is a
    # multiple of that footprint, so compile-time and render-time validation agree.
    scene.recipe.terrain.metadata["virtual_texture"] = {
        "tile_size": 16, "tile_border": 4 if minified else 0, "atlas_size": 384 if minified else 256,
    }
    scene.recipe.layers[0].metadata = {"categorical_storage": "streamed"}
    rgba = _render(scene, tmp_path / "streamed.png")
    ids, valid = _class_ids(scene)
    assert valid.all()
    np.testing.assert_array_equal(ids, expected)
    counts = _palette_counts(rgba, ids, valid, palette)
    assert counts["matched"] == size * size and counts["mismatched"] == 0
    stats = scene.last_render_metadata["material_vt_stats"]
    assert stats["categorical_atlas"] == 1 and stats["store_pages_fetched_distinct"] > 1
    assert scene.last_render_metadata["categorical_sampling"]["storage"] == "streamed"
    (tmp_path / "render-evidence.json").write_text(json.dumps({
        "adapter": adapter, "backend": scene.last_render_backend, "size": [size, size],
        "aa_seed": scene.last_render_metadata["aa_seed"], "palette_counts": counts, "material_vt_stats": stats,
    }, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
def test_categoria_streamed_oblique_matches_resident_when_pyramid_fits(tmp_path):
    adapter = _adapter()
    palette = {1: (232, 43, 50, 255), 2: (23, 91, 205, 255), 3: (34, 182, 59, 255)}
    y, x = np.mgrid[:261, :387]
    classes = (1 + ((x // 11 + y // 9) % 3)).astype(np.int16)
    classes[(x < 20) | (y < 20)] = -1
    camera = {"distance": 400, "azimuth_deg": -90, "elevation_deg": 54}
    frames = {}
    for storage in ("resident", "streamed"):
        scene = _scene(classes, palette, camera_mode="mesh:zup", size=192,
                       policy="area_majority", camera=camera)
        if storage == "streamed":
            scene.recipe.terrain.metadata["virtual_texture"] = {
                "tile_size": 16, "tile_border": 4, "atlas_size": 768,
            }
            scene.recipe.layers[0].metadata = {"categorical_storage": storage}
        rgba = _render(scene, tmp_path / f"{storage}.png")
        ids, valid = _class_ids(scene)
        counts = _palette_counts(rgba, ids, valid, palette)
        assert counts["matched"] > 0 and not counts["mismatched"] and not counts["palette_without_id"]
        frames[storage] = (rgba, ids, valid)

    resident_rgba, resident_ids, resident_valid = frames["resident"]
    streamed_rgba, streamed_ids, streamed_valid = frames["streamed"]
    np.testing.assert_array_equal(streamed_rgba, resident_rgba)
    np.testing.assert_array_equal(streamed_valid, resident_valid)
    np.testing.assert_array_equal(streamed_ids[streamed_valid], resident_ids[resident_valid])
    stats = scene.last_render_metadata["material_vt_stats"]
    assert stats["categorical_atlas"] == 1
    assert stats["resident_pages"] == stats["total_pages"]
    assert stats["uploaded_bytes"] <= stats["upload_budget_bytes"]
    (tmp_path / "render-evidence.json").write_text(json.dumps({
        "adapter": adapter, "palette_counts": counts, "material_vt_stats": stats,
    }, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
def test_categoria_streamed_rejects_upload_cap_smaller_than_first_page(tmp_path, monkeypatch):
    from forge3d import terrain_params

    _adapter()
    tile_size = 16
    page_bytes = tile_size * tile_size * 4
    original_config = terrain_params.make_terrain_params_config

    def cap_uploads(*args, **kwargs):
        kwargs["vt_upload_budget_bytes"] = page_bytes - 1
        return original_config(*args, **kwargs)

    monkeypatch.setattr(terrain_params, "make_terrain_params_config", cap_uploads)
    scene = _scene(np.ones((64, 64), dtype=np.int16), {1: (232, 43, 50, 255)},
                   camera_mode="screen", size=64, policy="area_majority",
                   camera={"distance": 150, "azimuth_deg": -90, "elevation_deg": 60})
    scene.recipe.terrain.metadata["virtual_texture"] = {
        "tile_size": tile_size, "tile_border": 0, "atlas_size": 256,
    }
    scene.recipe.layers[0].metadata = {"categorical_storage": "streamed"}
    path = tmp_path / "over-budget.png"
    with pytest.raises(RuntimeError, match="categorical VT upload budget cannot fit its coarsest page"):
        scene.render(str(path))
    assert not path.exists()


def _record_reproduction(directory, adapter, scene, counts):
    (directory / "render-evidence.json").write_text(json.dumps({
        "adapter": adapter, "forge3d": f3d.__version__, "backend": scene.last_render_backend,
        "aa_seed": scene.last_render_metadata["aa_seed"], "size": [64, 64], "palette_counts": counts,
    }, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
@pytest.mark.parametrize("priority", [False, True], ids=["majority", "priority"])
def test_categoria_traced_integer_albedo_matches_class_aov(tmp_path, priority, monkeypatch):
    from forge3d import certificate

    adapter = _adapter()
    payloads = []

    def observe_before_signing(payload):
        payloads.append(payload)
        return payload

    monkeypatch.setattr(certificate, "sign_certificate", observe_before_signing)
    # The shared reducer sees a stable 3:1 majority while the camera pixel
    # footprint spans several source cells. Priority reverses that decision.
    small_id, dominant_id = 2**53, 2**53 + 1
    palette = {small_id: (211, 49, 131, 255), dominant_id: (21, 163, 73, 255)}
    source = np.full((128, 128), dominant_id, dtype=np.int64)
    source[::2, ::2] = small_id
    # Treat an all-valid mask as an independent validity plane.
    classes = np.ma.array(source, mask=np.zeros_like(source, dtype=bool))
    expected = small_id if priority else dominant_id
    options = {"priority_classes": [small_id], "priority_min_coverage": 0.25} if priority else {}
    style = f3d.CategoricalRasterStyle(palette, display_sampling="area_majority", **options)
    camera = {"origin": (0, 100, 0), "look_at": (0, 0, 0), "up": (0, 0, -1), "half_height": 56}
    output = f3d.hybrid_render_terrain_reference(
        np.zeros_like(source, dtype=np.float32), 32, 32, camera,
        camera_model="orthographic", min_frames=2, max_frames=2, spp=2,
        categorical_albedo=(classes, style), categorical_unlit=True, certificate=priority,
    )
    assert output["class_valid"].all()
    np.testing.assert_array_equal(output["class_id"], np.full((32, 32), expected))
    matches = _palette_counts(output["rgba"], output["class_id"], output["class_valid"], palette)
    assert matches == {"valid": 1024, "matched": 1024, "mismatched": 0, "palette_without_id": 0}
    if priority:
        rule = json.loads(payloads[-1]["inputs"]["categorical_sampling"])
        assert rule["priority_classes"] == [small_id] and rule["priority_min_coverage"] == 0.25
        assert rule["tie_break"] == "lowest_source_class_id"
    Image.fromarray(output["rgba"], mode="RGBA").save(tmp_path / "traced.png")
    np.savez(tmp_path / "traced_aov-class_id.npz", class_id=output["class_id"], valid=output["class_valid"])
    (tmp_path / "render-evidence.json").write_text(json.dumps({
        "adapter": adapter, "source_id": expected, "palette_counts": matches, "frames": output["frames"],
    }, indent=2), encoding="utf-8")


@pytest.mark.gpu_lane
def test_categoria_traced_orthographic_exact_two_texel_footprint():
    _adapter()
    source = np.full((128, 128), 2, dtype=np.uint8)
    source[1::2, 1::2] = 1
    palette = {1: (211, 31, 45, 255), 2: (35, 189, 63, 255)}
    style = f3d.CategoricalRasterStyle(palette, display_sampling="area_majority")
    # The 48-pixel sensor has an exact pitch of two source cells, so every
    # ray should select the first mip even when its world origin rounds.
    camera = {"origin": (0.25, 100, 0.25), "look_at": (0.25, 0, 0.25), "up": (0, 0, -1), "half_height": 48}
    output = f3d.hybrid_render_terrain_reference(
        np.zeros_like(source, dtype=np.float32), 48, 48, camera,
        camera_model="orthographic", min_frames=2, max_frames=2, spp=1,
        categorical_albedo=(source, style), categorical_unlit=True,
    )
    assert output["class_valid"].all()
    np.testing.assert_array_equal(output["class_id"], 2)
    np.testing.assert_array_equal(output["rgba"], np.broadcast_to(palette[2], (48, 48, 4)))


@pytest.mark.gpu_lane
def test_categoria_traced_orthographic_tile_uses_full_sensor_footprint():
    _adapter()
    codes = np.array([2**53, 2**53 + 1], dtype=np.int64)
    palette = {int(codes[0]): (211, 31, 45, 255), int(codes[1]): (35, 189, 63, 255)}
    style = f3d.CategoricalRasterStyle(palette, display_sampling="area_majority")
    # A checkerboard of two-source-cell blocks becomes a tie at the next mip.
    # A tile using its local height would round the footprint up to that mip.
    block_row, block_col = np.mgrid[:64, :64]
    winners = codes[(block_row + block_col) % 2]
    source = winners.repeat(2, axis=0).repeat(2, axis=1)
    source[::2, ::2] = np.roll(winners, 1, axis=1)
    dem = np.zeros_like(source, dtype=np.float32)
    camera = {"origin": (0.25, 100, 0.25), "look_at": (0.25, 0, 0.25), "up": (0, 0, -1), "half_height": 48}
    options = dict(camera_model="orthographic", min_frames=2, max_frames=2, spp=1,
                   categorical_albedo=(source, style), categorical_unlit=True)
    width, height = 50, 48
    whole = f3d.hybrid_render_terrain_reference(dem, width, height, camera, **options)
    first_row = (winners.shape[0] - height) // 2
    first_col = (winners.shape[1] - width) // 2
    expected = winners[first_row:first_row + height, first_col:first_col + width]
    np.testing.assert_array_equal(whole["class_id"], expected)
    x, y, tile_width, tile_height = 11, 9, 23, 17
    tile = f3d.hybrid_render_terrain_reference(
        dem, tile_width, tile_height, camera, full_width=width, full_height=height,
        pixel_offset=(x, y), **options,
    )
    crop = np.s_[y:y + tile_height, x:x + tile_width]
    assert tile["class_valid"].all()
    np.testing.assert_array_equal(np.unique(tile["class_id"]), codes)
    for key in ("class_id", "class_valid", "rgba"):
        np.testing.assert_array_equal(tile[key], whole[key][crop])


def _flyover_fixture(track):
    settings = json.loads((ROOT / "tests" / "fixtures" / "categoria" / "swiss_cameras.json").read_text(encoding="utf-8"))
    trajectory = settings["tracks"][track]
    poses = [dict(trajectory["camera"], target=(float(frame * trajectory["target_step_metres"]), 0.0, 0.0))
             for frame in range(trajectory["frames"])]
    return settings, poses


def run_flyover(directory, mode, *, track="oblique"):
    """Render baseline (before patch) or all comparison modes (after patch)."""
    from forge3d.map_scene import _shared_terrain_render_context

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    probe = _adapter()
    settings, flyover = _flyover_fixture(track)
    source_window = settings["source_window"]
    if track == "alias_control":
        # One minority class in each 2×2 cell, with a spatially varying
        # position to distinguish temporal aliasing from coverage changes.
        width, height = source_window[2:]
        y, x = np.mgrid[:height, :width]
        minority = ((x & 1) == ((x // 2 ^ y // 4) & 1)) & ((y & 1) == ((x // 8 ^ y // 2) & 1))
        classes = np.where(minority, 2, np.where(x < width // 2, 0, 1)).astype(np.int16)
        palette = {0: (42, 146, 67, 255), 1: (198, 157, 63, 255), 2: (47, 83, 189, 255)}
        labels = {0: "Trees", 1: "Crops", 2: "Water"}
        source_window = [0, 0, width, height]
    else:
        import rasterio
        from rasterio.windows import Window

        fixture = ROOT / settings["raster"]
        recipe = runpy.run_path(str(ROOT / "examples" / "swiss_terrain_landcover_viewer.py"))
        with rasterio.open(fixture) as source:
            rgb = np.moveaxis(source.read((1, 2, 3), window=Window(*source_window)), 0, -1)
        classes = recipe["rgb_to_classes"](np.nan_to_num(rgb))
        palette = {i: (*map(int, rgb), 255) for i, rgb in enumerate(recipe["LANDCOVER_BASE_PALETTE_RGB"])}
        labels = dict(enumerate(recipe["LANDCOVER_LABELS"]))
    size = settings["size"]
    # mesh:zup reads this field as the polar angle from vertical.
    far_view = settings["far_camera"]
    configurations = {"nearest": None}
    if mode == "after":
        configurations["area_majority"] = "area_majority"
    manifest = {
        "adapter": probe, "forge3d": f3d.__version__, "size": size,
        "source_window": source_window, "camera": flyover, "far_camera": far_view,
        "class_hash": hashlib.sha256(classes.tobytes()).hexdigest(),
        "labels": labels,
        "source_counts": {i: int(np.count_nonzero(classes == i)) for i in palette},
    }
    for name, policy in configurations.items():
        ids_frames = []
        rgba_frames = []
        scene = None
        with _shared_terrain_render_context() if policy is not None else nullcontext():
            for i, camera in enumerate([*flyover, far_view]):
                ordered = policy is not None and i < len(flyover)
                if ordered and scene is not None:
                    scene.recipe.camera = f3d.OrbitCamera(**camera)
                else:
                    scene = _scene(classes, palette, camera_mode=settings["camera_mode"], camera=camera, size=size, policy=policy)
                path = directory / f"{name}-{i:02d}.png"
                rgba = _render(scene, path, categorical_history=True) if ordered else _render(scene, path)
                seed = scene.last_render_metadata["aa_seed"]
                assert manifest.setdefault("aa_seed", seed) == seed
                rgba_frames.append(rgba)
                if policy is None:
                    ids = _decoded_palette(rgba, palette)
                else:
                    ids, valid = _class_ids(scene)
                    counts = _palette_counts(rgba, ids, valid, palette)
                    assert counts["valid"] and not counts["mismatched"] and not counts["palette_without_id"], counts
                    manifest.setdefault("palette_counts", []).append(counts)
                    evidence_key = "motion_render_evidence" if ordered else "render_evidence"
                    manifest[evidence_key] = scene.last_render_metadata["categorical_sampling"]
                    ids = np.where(valid, ids, -1)
                assert np.any(ids != -1)
                ids_frames.append(ids)
        np.save(directory / f"{name}-ids.npy", np.stack(ids_frames), allow_pickle=False)
        np.save(directory / f"{name}-rgba.npy", np.stack(rgba_frames), allow_pickle=False)
    gradient = np.mgrid[:96, :96].sum(axis=0).astype(np.float32)
    continuous = _scene(
        gradient, {}, camera_mode="screen", camera=far_view, size=96, continuous=True,
    )
    _render(continuous, directory / "continuous.png")
    (directory / "inputs.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def compare_flyovers(before, after):
    """Compare unchanged nearest and continuous pixels and report class statistics."""
    before, after = Path(before), Path(after)
    baseline = json.loads((before / "inputs.json").read_text(encoding="utf-8"))
    current = json.loads((after / "inputs.json").read_text(encoding="utf-8"))
    assert baseline == {key: current[key] for key in baseline}
    old_rgba = np.load(before / "nearest-rgba.npy", allow_pickle=False)
    default_rgba = np.load(after / "nearest-rgba.npy", allow_pickle=False)
    assert old_rgba.shape == default_rgba.shape
    default_mismatch = int(np.count_nonzero(np.any(old_rgba != default_rgba, axis=-1)))
    before_continuous = before / "continuous.png"
    after_continuous = after / "continuous.png"
    continuous_png_byte_identical = before_continuous.read_bytes() == after_continuous.read_bytes()
    with Image.open(before_continuous) as source, Image.open(after_continuous) as result:
        assert source.size == result.size and source.mode == result.mode
        continuous_mismatch = int(np.count_nonzero(np.any(np.asarray(source) != np.asarray(result), axis=-1)))

    nearest = np.load(before / "nearest-ids.npy", allow_pickle=False)
    majority = np.load(after / "area_majority-ids.npy", allow_pickle=False)
    # The last frame is the independent far view. Compare every output ID
    # state, including a class appearing or disappearing at a nodata pixel.
    old, new = nearest[:-1], majority[:-1]
    old_difference, new_difference = old[1:] != old[:-1], new[1:] != new[:-1]
    count = old_difference.size
    assert count > 0 and new_difference.shape == old_difference.shape
    old_changes = int(np.count_nonzero(old_difference))
    new_changes = int(np.count_nonzero(new_difference))
    # Also expose transitions between two named classes on common support.
    joint = (old[1:] != -1) & (old[:-1] != -1) & (new[1:] != -1) & (new[:-1] != -1)
    valid_count = int(np.count_nonzero(joint))
    assert valid_count > 0
    old_valid_changes = int(np.count_nonzero(joint & old_difference))
    new_valid_changes = int(np.count_nonzero(joint & new_difference))
    old_coverage_changes = int(np.count_nonzero((old[1:] == -1) != (old[:-1] == -1)))
    new_coverage_changes = int(np.count_nonzero((new[1:] == -1) != (new[:-1] == -1)))

    old_far, new_far = nearest[-1], majority[-1]
    old_valid, new_valid = np.count_nonzero(old_far != -1), np.count_nonzero(new_far != -1)
    total = sum(baseline["source_counts"].values())
    report = {
        "default_pixel_mismatches": default_mismatch,
        "continuous_pixel_mismatches": continuous_mismatch,
        "continuous_png_byte_identical": continuous_png_byte_identical,
        "consecutive_pixel_pairs": count,
        "nearest_changes": old_changes, "nearest_change_rate": old_changes / count,
        "area_majority_changes": new_changes, "area_majority_change_rate": new_changes / count,
        "nearest_coverage_changes": old_coverage_changes,
        "area_majority_coverage_changes": new_coverage_changes,
        "source_nodata_cells": baseline["source_window"][2] * baseline["source_window"][3] - total,
        "consecutive_valid_pixel_pairs": valid_count,
        "nearest_class_to_class_changes": old_valid_changes,
        "nearest_class_to_class_rate": old_valid_changes / valid_count,
        "area_majority_class_to_class_changes": new_valid_changes,
        "area_majority_class_to_class_rate": new_valid_changes / valid_count,
        "valid_far_pixels": {"nearest": int(old_valid), "area_majority": int(new_valid)},
        "shares": {
            label: {
                "reference": baseline["source_counts"][class_id] / total,
                "nearest": np.count_nonzero(old_far == int(class_id)) / old_valid,
                "area_majority": np.count_nonzero(new_far == int(class_id)) / new_valid,
            }
            for class_id, label in baseline["labels"].items()
        },
        "palette_counts": current["palette_counts"],
        "render_evidence": current["render_evidence"],
        "adapter": current["adapter"],
    }
    if "motion_render_evidence" in current:
        report["motion_render_evidence"] = current["motion_render_evidence"]
    (after / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert default_mismatch == continuous_mismatch == 0, report
    assert continuous_png_byte_identical, report
    assert new_changes < old_changes, report
    assert new_valid_changes < old_valid_changes, (
        f"named-class changes on {valid_count} jointly valid pairs must fall below "
        f"the nearest baseline of {old_valid_changes}, got {new_valid_changes}"
    )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render or compare the CATEGORIA Swiss camera fixture")
    parser.add_argument("mode", choices=("before", "after", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, help="baseline render directory for comparison")
    parser.add_argument("--track", default="oblique", choices=("oblique", "near_nadir", "alias_control"))
    args = parser.parse_args()
    if args.mode == "compare":
        if args.baseline is None:
            parser.error("compare requires --baseline")
        compare_flyovers(args.baseline, args.directory)
    else:
        run_flyover(args.directory, args.mode, track=args.track)
