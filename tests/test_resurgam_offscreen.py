"""Physical recovery across native offscreen objects and MapScene's cache."""

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

import forge3d as f3d
from forge3d.determinism import canonical_heightmap
from forge3d.terrain_params import make_terrain_params_config

from _terrain_runtime import _build_heightmap, _write_test_hdr
from test_continua import _poster
from test_resurgam import _assert_identical, _assert_recovery, _recovery_records


pytestmark = pytest.mark.skipif(
    os.environ.get("FORGE3D_RUN_RESURGAM_GPU") != "1",
    reason="requires a physical adapter and the resurgam-test-hooks build",
)


def _session():
    session = f3d.Session()
    assert session.device_type in {"DiscreteGpu", "IntegratedGpu"}
    return session


def _lose_device():
    return f3d._forge3d._test_destroy_terrain_device()


def _certificate(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["passes"]
    return result


def _assert_stale(calls):
    for name, call in calls.items():
        with pytest.raises(RuntimeError) as error:
            call()
        assert error.value.code == "stale_device_generation", name
        print(f"{name} returned {error.value.code}")


def test_adjudication_recovery_is_recorded_on_the_pair_and_not_the_next_poster(tmp_path):
    _session()
    before_pt, before_raster, _ = f3d.render_adjudication_pair(8, 8, 1)
    loss = _lose_device()

    pair_path = tmp_path / "recovering-pair.json"
    after_pt, after_raster, _ = f3d.render_adjudication_pair(8, 8, 1, certificate=str(pair_path))
    _assert_identical(before_pt, after_pt, "adjudication-pt", tmp_path)
    _assert_identical(before_raster, after_raster, "adjudication-raster", tmp_path)
    pair = _certificate(pair_path)
    assert [p["label"] for p in pair["passes"]] == ["adjudication.path_trace", "adjudication.raster"]
    _assert_recovery(pair, loss)

    poster_path = tmp_path / "following-poster.json"
    _poster(certificate=str(poster_path))
    poster = _certificate(poster_path)
    assert not _recovery_records(poster)
    assert "gpu_device_generation" not in poster.get("inputs", {})


def test_recovering_poster_owns_transition_across_callback_renders(tmp_path):
    _session()
    before = _poster()["rgba"]
    loss = _lose_device()
    callbacks = []

    def render_from_progress(event):
        # Exercise both an in-flight tile and the first published tile.
        if event.tile != (0, 0) or event.tile_complete in callbacks:
            return
        callbacks.append(event.tile_complete)
        path = tmp_path / f"callback-{event.tile_complete}.json"
        f3d.render_adjudication_pair(8, 8, 1, certificate=str(path))
        callback = _certificate(path)
        assert not _recovery_records(callback)
        assert "gpu_device_generation" not in callback.get("inputs", {})

    path = tmp_path / "recovering-poster.json"
    after = _poster(certificate=str(path), on_progress=render_from_progress)["rgba"]
    assert callbacks == [False, True]
    _assert_identical(before, after, "callback-poster", tmp_path)
    _assert_recovery(_certificate(path), loss)


def test_aborted_capture_releases_its_recovery_record(tmp_path):
    _session()
    loss = _lose_device()
    aborted = tmp_path / "aborted.json"

    def cancel(_event):
        raise ValueError("cancel the recovering poster")

    with pytest.raises(ValueError, match="cancel the recovering poster"):
        _poster(certificate=str(aborted), on_progress=cancel)
    assert not aborted.exists()
    following = tmp_path / "following.json"
    f3d.render_adjudication_pair(8, 8, 1, certificate=str(following))
    _assert_recovery(_certificate(following), loss)


def test_aether_reference_recovers_after_loss(tmp_path):
    session = _session()
    heightmap = np.zeros((8, 8), dtype=np.float32)
    camera = {
        "origin": (0.0, 2.0, 0.0),
        "look_at": (1.0, 2.0, 0.0),
        "up": (0.0, 1.0, 0.0),
        "fov_y": 8.0,
    }
    render = f3d._forge3d.hybrid_render_aether_spectral_reference

    def capture(path):
        return render(
            heightmap, 1, 1, camera, spacing=(1000.0, 1000.0),
            sun_azimuth_deg=60.0, spp=8, seed=17, certificate=str(path),
        )

    before_path = tmp_path / "aether-before.json"
    before = capture(before_path)
    assert np.any(before["linear_rgb"] > 0)

    loss = _lose_device()
    assert _session().adapter_name == session.adapter_name
    after_path = tmp_path / "aether-after.json"
    after = capture(after_path)
    for key in ("linear_rgb", "mean_xyz"):
        assert before[key].tobytes() == after[key].tobytes()
    assert before["variance"] == after["variance"]
    _assert_recovery(_certificate(after_path), loss)
    print("AETHER linear RGB SHA-256:", hashlib.sha256(after["linear_rgb"].tobytes()).hexdigest())


def test_volumetric_reference_recovers_after_loss(tmp_path):
    from forge3d.media import Medium, render_volumetric_reference

    session = _session()
    medium = Medium((0.03, 0.04, 0.05), (0.18, 0.19, 0.21))
    heightmap = np.zeros((4, 4), dtype=np.float32)
    camera = {
        "fov_y": 45.0,
        "terrain_camera": {
            "target": (1.0, 0.0, 1.0),
            "radius": 6.0,
            "phi_deg": 45.0,
            "theta_deg": 50.0,
            "mode": "mesh:yup",
        },
    }

    def capture(path):
        return render_volumetric_reference(
            medium, heightmap, 1, 1, camera, samples_per_pixel=2,
            homogeneous_medium_reach=8.0, seed=17, certificate=str(path),
        )

    before = capture(tmp_path / "media-before.json")
    assert np.any(before["beauty"] > 0)
    assert np.any(before["terrain_hit"])

    loss = _lose_device()
    assert _session().adapter_name == session.adapter_name
    after_path = tmp_path / "media-after.json"
    after = capture(after_path)
    for key in (
        "beauty", "transmittance", "in_scatter", "cloud_shadow", "optical_depth",
        "terrain_slice", "terrain_hit", "media_lighting_visibility",
    ):
        assert before[key].tobytes() == after[key].tobytes(), key
    _assert_recovery(_certificate(after_path), loss)
    print("Volumetric beauty SHA-256:", hashlib.sha256(after["beauty"].tobytes()).hexdigest())


def test_scene_and_compositor_after_loss(tmp_path):
    session = _session()
    scene = f3d.Scene(32, 32)
    scene.set_msaa_samples(4)
    compositor_class = f3d._forge3d._anamnesis_prepare_label_scene
    compositor = compositor_class(32, 32)
    overlay = np.full((32, 32, 4), 128, dtype=np.uint8)
    compositor.set_raster_overlay(overlay, 1.0)
    expected_composite = compositor.render_rgba()
    linear = compositor_class(32, 32, linear_light=True)
    linear.set_raster_overlay(overlay, 1.0)
    expected_linear = linear.render_rgba()
    effects = f3d._forge3d.ScreenSpaceGI(32, 32)
    resident = f3d._forge3d._ResidentRasterRecipe()
    values = np.zeros((2, 2), dtype=np.float32)
    mask = np.ones((2, 2), dtype=np.uint8)
    before = scene.render_rgba()

    loss = _lose_device()
    stale_path = tmp_path / "stale-scene.json"
    _assert_stale({
        "Session to TerrainRenderer": lambda: f3d.TerrainRenderer(session),
        "Scene.render_rgba": lambda: scene.render_rgba(certificate=str(stale_path)),
        "Scene.set_msaa_samples": lambda: scene.set_msaa_samples(1),
        "Scene.set_raster_overlay": lambda: scene.set_raster_overlay(overlay),
        "ScreenSpaceGI.resize": lambda: effects.resize(64, 64),
        "ResidentRasterRecipe.replace": lambda: resident.replace(values, values, mask, (None, None)),
        "_LabelCompositor.render_rgba": compositor.render_rgba,
        "_LabelCompositor.set_raster_overlay": lambda: compositor.set_raster_overlay(overlay),
        "linear _LabelCompositor.render_rgba": linear.render_rgba,
        "linear _LabelCompositor.set_raster_overlay": lambda: linear.set_raster_overlay(overlay),
    })
    assert not stale_path.exists()
    assert _session().adapter_name == session.adapter_name
    f3d._forge3d.ScreenSpaceGI(32, 32).resize(64, 64)

    fresh = f3d.Scene(32, 32)
    fresh.set_msaa_samples(4)
    certificate = tmp_path / "recovered-scene.json"
    after = fresh.render_rgba(certificate=str(certificate))
    _assert_identical(before, after, "scene", tmp_path)
    _assert_recovery(_certificate(certificate), loss)
    fresh_compositor = compositor_class(32, 32)
    fresh_compositor.set_raster_overlay(overlay, 1.0)
    np.testing.assert_array_equal(expected_composite, fresh_compositor.render_rgba())
    fresh_linear = compositor_class(32, 32, linear_light=True)
    fresh_linear.set_raster_overlay(overlay, 1.0)
    np.testing.assert_array_equal(expected_linear, fresh_linear.render_rgba())

    next_certificate = tmp_path / "next-scene.json"
    fresh.render_rgba(certificate=str(next_certificate))
    assert _recovery_records(_certificate(next_certificate)) == []


def test_terrain_retains_material_and_hdr_descriptions(tmp_path, monkeypatch):
    session = _session()
    renderer = f3d.TerrainRenderer(session)
    hdr_path = tmp_path / "environment.hdr"
    _write_test_hdr(hdr_path)
    texture_path = tmp_path / "rock_albedo.png"
    Image.new("RGB", (8, 8), (254, 31, 71)).save(texture_path)
    monkeypatch.setenv("FORGE3D_MATERIAL_DIR", str(tmp_path))
    config = make_terrain_params_config(
        size_px=(96, 64), render_scale=1.0, terrain_span=2.8,
        msaa_samples=1, z_scale=1.35, exposure=1.0, domain=(0.0, 1.0), cam_radius=4.6,
    )
    arguments = dict(
        material_set=f3d.MaterialSet.terrain_default(),
        env_maps=f3d.IBL.from_hdr(str(hdr_path)),
        params=f3d.TerrainRenderParams(config),
        heightmap=_build_heightmap(),
    )
    frame, aov = renderer.render_with_aov(**arguments)
    before = renderer.render_terrain_pbr_pom(**arguments).to_numpy()
    hdr = renderer.upload_hdr_frame(np.ones((2, 2, 4), dtype=np.float32), (2, 2))
    color_map = f3d.Colormap1D.from_stops(
        [(0., "#123456"), (1., "#abcdef")], (0., 1.),
    )
    raster_layer = f3d.OverlayLayer.from_raster_rgba(np.full((2, 2, 4), 128, dtype=np.uint8))
    stale_params = f3d.TerrainRenderParams(replace(config, overlays=[raster_layer]))
    classes = np.ones((2, 2), dtype=np.uint32)
    palette = np.array([[0, 0, 0, 0], [35, 189, 63, 255]], dtype=np.uint8)
    category = f3d.OverlayLayer._from_categorical_ids(classes, palette, temporal=True)
    assert category.kind == "CategoricalRaster"
    category_params = f3d.TerrainRenderParams(replace(config, overlays=[category]))
    _, category_aov = renderer.render_with_aov(**{**arguments, "params": category_params})
    assert category_aov._class_indices().shape == (64, 96)
    assert category_aov._class_history_sha256()
    png_path = tmp_path / "stale-beauty.png"
    hdr_export_path = tmp_path / "stale-hdr.exr"
    albedo_path = tmp_path / "stale-albedo.png"
    mixed_exr_path = tmp_path / "stale-mixed.exr"
    loss = _lose_device()
    hdr_path.unlink()
    texture_path.unlink()

    assert frame.size == aov.size == (96, 64)
    assert hdr.size == (2, 2)
    _assert_stale({
        "TerrainRenderer.render_terrain_pbr_pom": lambda: renderer.render_terrain_pbr_pom(**arguments),
        "TerrainRenderer.render_with_aov": lambda: renderer.render_with_aov(**arguments),
        "Frame.to_numpy": frame.to_numpy,
        "Frame.save": lambda: frame.save(str(png_path)),
        "AovFrame.albedo": aov.albedo,
        "AovFrame.save_albedo": lambda: aov.save_albedo(str(albedo_path)),
        "AovFrame categorical indices": category_aov._class_indices,
        "AovFrame categorical history": category_aov._class_history_sha256,
        "HdrFrame.to_numpy_f32": hdr.to_numpy_f32,
        "HdrFrame.save": lambda: hdr.save(str(hdr_export_path)),
        "OverlayLayer.from_colormap1d": lambda: f3d.OverlayLayer.from_colormap1d(color_map),
    })

    new_renderer = f3d.TerrainRenderer(_session())
    certificate = tmp_path / "recovered-terrain.json"
    after = new_renderer.render_terrain_pbr_pom(**arguments, certificate=str(certificate)).to_numpy()
    _assert_identical(before, after, "terrain", tmp_path)
    _assert_recovery(_certificate(certificate), loss)
    new_frame, new_aov = new_renderer.render_with_aov(**arguments)
    _assert_stale({
        "TerrainRenderer.tonemap_offline_hdr": lambda: new_renderer.tonemap_offline_hdr(hdr),
        "TerrainRenderer with a stale raster overlay": lambda: new_renderer.render_terrain_pbr_pom(
            **{**arguments, "params": stale_params},
        ),
        "TerrainRenderer with a stale categorical overlay": lambda: new_renderer.render_terrain_pbr_pom(
            **{**arguments, "params": category_params},
        ),
        "Categorical overlay with stale history": lambda: f3d.OverlayLayer._from_categorical_ids(
            classes, palette, temporal=True, previous=category_aov,
        ),
        "AovFrame.save_exr with a stale beauty frame": lambda: new_aov.save_exr(
            str(mixed_exr_path), frame,
        ),
        "AovFrame.save_exr with a stale AOV": lambda: aov.save_exr(
            str(mixed_exr_path), new_frame,
        ),
    })
    assert not any(path.exists() for path in (png_path, hdr_export_path, albedo_path, mixed_exr_path))
    new_aov.save_exr(str(mixed_exr_path), new_frame)
    assert mixed_exr_path.stat().st_size > 0


def test_mapscene_renders_fresh_and_replays_after_loss(tmp_path):
    _session()
    scene = f3d.MapScene(
        terrain=f3d.TerrainSource(
            data=np.ascontiguousarray(canonical_heightmap(), dtype=np.float32),
            crs="EPSG:32610",
            metadata={"source_id": "resurgam-test"},
        ),
        camera=f3d.OrbitCamera(target=(0., 0., 0.), distance=900.),
        lighting=f3d.LightingPreset(name="daylight"),
        output=f3d.OutputSpec(width=64, height=64, format="png", path=str(tmp_path / "map.png")),
    )

    def capture(filename, **kwargs):
        image = tmp_path / filename
        scene.render(str(image), **kwargs)
        with Image.open(image) as decoded:
            return np.asarray(decoded.convert("RGBA"))

    before = capture("original-map.png", certificate=str(tmp_path / "original-map.json"))
    cache = tmp_path / "cache"
    capture("prime-map-cache.png", cache=cache)
    loss = _lose_device()
    certificate = tmp_path / "recovered-map.json"
    after = capture("fresh-map.png", certificate=str(certificate))
    _assert_identical(before, after, "map", tmp_path)
    _assert_recovery(_certificate(certificate), loss)

    # Exercise both restoration of old validated data and population of a
    # cache with no prior outputs after the loss has entered diagnostics.
    np.testing.assert_array_equal(before, capture("warm-map.png", cache=cache))
    assert scene.last_render_metadata["cache_hit"]
    new_cache = tmp_path / "empty-cache"
    np.testing.assert_array_equal(before, capture("cold-map.png", cache=new_cache))
    assert not scene.last_render_metadata["cache_hit"]
    np.testing.assert_array_equal(before, capture("replay-map.png", cache=new_cache))
    assert scene.last_render_metadata["cache_hit"]


def test_mapscene_vector_layers_recover_after_loss(tmp_path):
    _session()

    def scene():
        return f3d.MapScene(
            terrain=f3d.TerrainSource(
                data=np.ascontiguousarray(canonical_heightmap(), dtype=np.float32),
                crs="EPSG:32610",
                metadata={"source_id": "resurgam-vector-review"},
            ),
            layers=[f3d.VectorOverlay(
                layer_id="point", crs="EPSG:32610", line_join="round",
                features=[{"id": "p", "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}],
            )],
            camera=f3d.OrbitCamera(target=(0., 0., 0.), distance=900.),
            lighting=f3d.LightingPreset(name="daylight"),
            output=f3d.OutputSpec(width=64, height=64, format="png", path=str(tmp_path / "map-vector.png")),
        )

    def capture(map_scene, name):
        image = tmp_path / f"{name}.png"
        certificate = tmp_path / f"{name}.json"
        map_scene.render(str(image), certificate=str(certificate))
        assert map_scene.last_render_backend == "gpu_terrain"
        report = _certificate(certificate)
        assert "vector.oit" in {item["label"] for item in report["passes"]}
        with Image.open(image) as decoded:
            return np.array(decoded.convert("RGBA")), report

    original = scene()
    before, _ = capture(original, "vector-before")
    loss = _lose_device()
    after, report = capture(original, "vector-same-after")
    _assert_identical(before, after, "vector", tmp_path)
    _assert_recovery(report, loss)
    fresh, _ = capture(scene(), "vector-fresh-after")
    np.testing.assert_array_equal(before, fresh)

    # Exercise the same compositor as the first render after a loss, without
    # MapScene's terrain pass recording the generation for it.
    def draw_point():
        return f3d.vector_render_oit_py(
            32, 32, points_xy=[(0.0, 0.0)], point_rgba=[(1.0, 0.0, 0.0, 1.0)],
            point_size=[8.0], certificate=True,
        )

    point = draw_point()
    assert np.any(point[..., 3])
    loss = _lose_device()
    _assert_identical(point, draw_point(), "vector-direct", tmp_path)
    _assert_recovery(json.loads(f3d._forge3d.render_execution_report()), loss)


def test_brdf_first_use_and_reuse_after_device_loss(tmp_path):
    script = textwrap.dedent("""
        import json
        from pathlib import Path
        import sys

        import forge3d as f3d
        from PIL import Image

        output = Path(sys.argv[1])
        session = f3d.Session()
        assert session.device_type in {"DiscreteGpu", "IntegratedGpu"}

        def tile(name):
            rgba = f3d.render_brdf_tile("lambert", 0.4, 32, 32, certificate=str(output / f"{name}.json"))
            Image.fromarray(rgba).save(output / f"{name}.png")
            return rgba.tobytes()

        cold_loss = f3d._forge3d._test_destroy_terrain_device()
        first = tile("first-brdf")
        warm_loss = f3d._forge3d._test_destroy_terrain_device()
        assert tile("reused-brdf") == first
        (output / "brdf-losses.json").write_text(json.dumps([cold_loss, warm_loss]), encoding="utf-8")
    """)
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    losses = json.loads((tmp_path / "brdf-losses.json").read_text(encoding="utf-8"))
    for filename, loss in zip(("first-brdf", "reused-brdf"), losses, strict=True):
        report = _certificate(tmp_path / f"{filename}.json")
        assert [item["label"] for item in report["passes"]] == ["brdf.tile"]
        _assert_recovery(report, loss)


@pytest.mark.skipif(sys.platform != "win32", reason="requires both DX12 and Vulkan")
def test_backend_transition_requires_explicit_opt_in():
    script = textwrap.dedent("""
        import json
        import os
        import forge3d as f3d

        before = f3d.Session(backend="vulkan")
        assert before.device_type in {"DiscreteGpu", "IntegratedGpu"}
        f3d.Scene(32, 32).render_rgba()
        loss = f3d._forge3d._test_destroy_terrain_device()
        try:
            f3d.Session(backend="dx12")
        except RuntimeError as error:
            assert error.code == "device_recovery_adapter_changed"
        else:
            raise AssertionError("recovered on DX12 without an opt-in")
        os.environ["FORGE3D_ALLOW_RECOVERY_ADAPTER_CHANGE"] = "1"
        assert f3d.Session(backend="dx12").device_type in {"DiscreteGpu", "IntegratedGpu"}
        f3d.Scene(32, 32).render_rgba()
        certificate = json.loads(f3d._forge3d.render_execution_report())
        assert certificate["adapter"]["backend"] == "dx12"
        assert certificate["inputs"]["gpu_device_generation"] == str(loss["generation"] + 1)
        records = [row["kind"] for row in certificate["degradations"]
                   if row["kind"] in {"device_lost", "device_recovered"}]
        assert records == ["device_lost", "device_recovered"]
        print(json.dumps({"loss": loss, "adapter": certificate["adapter"], "records": records}))
    """)
    env = os.environ.copy()
    env.pop("FORGE3D_ALLOW_RECOVERY_ADAPTER_CHANGE", None)
    env["WGPU_BACKENDS"] = env["WGPU_BACKEND"] = "vulkan"
    process = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    print(process.stdout)


def test_coarse_ao_rebuilt_on_replacement_device(tmp_path):
    from forge3d.terrain_params import HeightAoSettings

    hdr_path = tmp_path / "coarse-ao.hdr"
    _write_test_hdr(hdr_path)
    renderer = f3d.TerrainRenderer(_session())
    config = make_terrain_params_config(
        size_px=(96, 64), render_scale=1.0, terrain_span=2.8, msaa_samples=1,
        z_scale=1.0, exposure=1.0, domain=(0.0, 1.0), camera_mode="mesh:zup",
        cam_radius=5.0, cam_theta_deg=63.0, clip=(0.1, 100.0),
        height_ao=HeightAoSettings(enabled=False), debug_mode=28,
    )
    heights = np.ascontiguousarray(1.0 - np.roll(_build_heightmap(64), 17, axis=1))
    args = (f3d.MaterialSet.terrain_default(), f3d.IBL.from_hdr(str(hdr_path)),
            f3d.TerrainRenderParams(config), heights)
    before = renderer.render_terrain_pbr_pom(*args).to_numpy()
    _lose_device()
    _assert_stale({"renderer with resident AO": lambda: renderer.render_terrain_pbr_pom(*args)})
    replacement = f3d.TerrainRenderer(_session())
    after = replacement.render_terrain_pbr_pom(*args).to_numpy()
    assert f3d.diagnostics.render_certificate(sign=False)["allocations"]["by_label"]["terrain.coarse_ao"] == heights.nbytes
    np.testing.assert_array_equal(before, after)
