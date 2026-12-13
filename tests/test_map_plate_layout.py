"""P4: Map plate layout, legend, and scale bar tests."""
from __future__ import annotations


import numpy as np
import pytest

from forge3d._png import decode_png
from forge3d.map_plate import BBox, MapPlate, MapPlateConfig, MapPlateDependencyError, PlateRegion
from forge3d.legend import Legend, LegendConfig
from forge3d.scale_bar import ScaleBar, ScaleBarConfig

pytestmark = pytest.mark.usefixtures("pro_license")


@pytest.mark.parametrize("metadata", [None, {"domain": (0, 4000), "meters_per_pixel": 30}])
def test_interactive_plate_preserves_the_view_without_guessing_geography(
    tmp_path, monkeypatch, capsys, metadata
):
    from forge3d import interactive
    from forge3d._png import load_png_rgba, save_png

    monkeypatch.chdir(tmp_path)
    captures = []

    def snapshot(sock, command):
        assert command["cmd"] == "snapshot"
        h, w = command["height"], command["width"]
        rgba = np.full((h, w, 4), (30, 70, 90, 255), np.uint8)
        rgba[:, w // 2:] = (230, 215, 170, 255)
        captures.append(rgba)
        save_png(command["path"], rgba)
        return {"ok": True}

    monkeypatch.setattr(interactive, "send_ipc", snapshot)
    assert interactive.handle_map_plate_command(
        None, 'view.png title="Two slopes" width=800 height=600', metadata
    )
    saved = load_png_rgba(tmp_path / "view.png")
    assert saved.shape == (600, 800, 4)
    frame, = captures
    # Find the actual capture on the page, then check every pixel, including
    # the corners where a guessed scale or north arrow used to obscure data.
    y, x = np.argwhere(np.all(saved == frame[0, 0], axis=2))[0]
    np.testing.assert_array_equal(saved[y:y + len(frame), x:x + frame.shape[1]], frame)
    assert x == saved.shape[1] - x - frame.shape[1]
    assert np.any(saved[:y, :, 0] < 100)  # Title
    message = capsys.readouterr().out.lower()
    assert all(word in message for word in ("legend", "scale", "north"))


def test_interactive_plate_rejects_bad_size_and_preserves_a_previous_export(tmp_path, monkeypatch):
    from pathlib import Path
    from forge3d import interactive

    monkeypatch.chdir(tmp_path)
    saved = tmp_path / "existing.png"
    saved.write_bytes(b"previous")
    requests = []

    def refused(sock, command):
        requests.append(Path(command["path"]))
        return {"ok": False, "error": "no terrain"}

    monkeypatch.setattr(interactive, "send_ipc", refused)
    assert interactive.handle_map_plate_command(None, "existing.png width=0")
    assert not requests
    assert interactive.handle_map_plate_command(None, "existing.png")
    assert len(requests) == 1 and not requests[0].exists()
    assert saved.read_bytes() == b"previous"


def test_snapshot_callback_sees_a_finished_file_in_a_path_with_spaces(tmp_path, monkeypatch):
    from pathlib import Path
    from forge3d import interactive
    from forge3d._png import save_png

    monkeypatch.chdir(tmp_path)
    callbacks = []

    def snapshot(sock, command):
        assert (command["width"], command["height"]) == (100, 80)
        save_png(command["path"], np.full((80, 100, 4), 255, np.uint8))
        return {"ok": True}

    def finished(path: Path):
        assert path.is_file()
        callbacks.append(path)

    monkeypatch.setattr(interactive, "send_ipc", snapshot)
    assert interactive.handle_snapshot_command(None, '"view #1.png" 100x80', finished)
    assert callbacks == [tmp_path / "view #1.png"]


def test_viewer_loop_keeps_camera_sun_and_terrain_controls(monkeypatch):
    from types import SimpleNamespace
    from forge3d import interactive

    commands = iter(["set phi=45 sun_az=135 bg=0.1,0.2,0.3", "cam 3 4 5 6", "sun 7 8 9",
                     "pbr on", 'pbr shadows=pcss exposure=1.5 ibl=2 normal=3 msaa=4 shadow_res=512',
                     "params", "q"])
    sent = []

    def receive(sock, message):
        sent.append(message)
        return {"ok": True}

    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    monkeypatch.setattr(interactive, "send_ipc", receive)
    interactive.run_interactive_loop(None, SimpleNamespace(poll=lambda: None))
    assert sent == [
        {"cmd": "set_terrain", "phi": 45, "sun_azimuth": 135, "background": [0.1, 0.2, 0.3]},
        {"cmd": "set_terrain_camera", "phi_deg": 3, "theta_deg": 4, "radius": 5, "fov_deg": 6},
        {"cmd": "set_terrain_sun", "azimuth_deg": 7, "elevation_deg": 8, "intensity": 9},
        {"cmd": "set_terrain_pbr", "enabled": True},
        {"cmd": "set_terrain_pbr", "shadow_technique": "pcss", "exposure": 1.5,
         "ibl_intensity": 2, "normal_strength": 3, "msaa": 4, "shadow_map_res": 512},
        {"cmd": "get_terrain_params"}, {"cmd": "close"},
    ]


def test_viewer_survives_bad_input_and_unlicensed_plate(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    from forge3d import interactive, map_plate
    from forge3d._license import LicenseError

    commands = iter(["set bg=1,bad,0", "pbr msaa=bad", "map_plate out.png", "quit"])
    sent = []

    def denied(feature):
        raise LicenseError(feature)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(map_plate, "_check_pro_access", denied)
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    monkeypatch.setattr(interactive, "send_ipc", lambda sock, message: sent.append(message))
    interactive.run_interactive_loop(None, SimpleNamespace(poll=lambda: None))
    assert sent == [{"cmd": "close"}]
    assert "Pro license" in capsys.readouterr().out
    assert not (tmp_path / "out.png").exists()


def test_linear_light_plate_keeps_resized_white_edges():
    from PIL import Image

    axis = np.arange(13) - 6
    coverage = np.clip(4.25 - np.sqrt(axis[:, None] ** 2 + axis ** 2), 0, 1)
    disc = np.full((13, 13, 4), 255, dtype=np.uint8)
    disc[..., 3] = np.rint(coverage * 255).astype(np.uint8)
    disc[disc[..., 3] == 0, :3] = (41, 11, 200)
    bbox = BBox(0, 0, 1, 1)

    def plate(image, size, background, mode="linear_light"):
        output = MapPlate(MapPlateConfig(size, size, (0, 0, 0, 0), background, compositing_mode=mode))
        output.set_map_region(image, bbox)
        result = output.compose()
        assert output.last_render_metadata == {"compositing_mode": mode}
        return result

    for size in (13, 9):
        transparent = plate(disc, size, (0, 0, 0, 0))
        assert (transparent[..., 3] > 0).any()
        assert np.all(transparent[transparent[..., 3] > 0, :3] == 255)
        assert np.all(plate(transparent, size, (255, 255, 255, 255)) == 255)
        black = plate(disc, size, (0, 0, 0, 255))
        assert np.all(np.diff(black[size // 2, size // 2:, 0].astype(int)) <= 0)
        # Filter just the independent scalar alpha oracle and encode the
        # expected linear coverage of white. No plate RGB enters the oracle.
        alpha = disc[..., 3].astype(np.float32) / 255
        alpha = np.asarray(Image.fromarray(alpha).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64)
        encoded = np.where(alpha <= 0.0031308, 12.92 * alpha, 1.055 * alpha ** (1 / 2.4) - 0.055)
        assert np.all(black[..., :3] == np.rint(encoded * 255)[..., None])
    legacy = plate(disc, 13, (0, 0, 0, 0), mode="legacy")
    assert (plate(legacy, 13, (255, 255, 255, 255), mode="legacy")[..., :3] < 255).any()

    half_white = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)
    assert tuple(plate(half_white, 1, (0, 0, 0, 255))[0, 0]) == (188, 188, 188, 255)
    assert tuple(plate(half_white, 1, (0, 0, 0, 128))[0, 0]) == (213, 213, 213, 192)


def test_plate_blits_are_associative_before_output():
    from forge3d._rgba_composite import RgbaLayer, to_linear_premultiplied

    plate = MapPlate(MapPlateConfig(compositing_mode="linear_light"))
    rng = np.random.default_rng(65)
    a, b, c = [to_linear_premultiplied(RgbaLayer(
        rng.integers(0, 256, (31, 23, 4), dtype=np.uint8), "srgb", "straight")) for _ in range(3)]
    left = RgbaLayer(c.data.copy(), "linear", "premultiplied")
    plate._blit(left, b, 0, 0)
    plate._blit(left, a, 0, 0)
    plate._blit(b, a, 0, 0)
    plate._blit(c, b, 0, 0)
    bound = 15 * np.finfo(np.float64).eps / 2
    assert np.max(np.abs(left.data - c.data)) <= bound


class TestBBox:
    def test_bbox_properties(self):
        bbox = BBox(west=-122.0, south=46.0, east=-121.0, north=47.0)
        assert bbox.width == pytest.approx(1.0)
        assert bbox.height == pytest.approx(1.0)
        assert bbox.center_lat == pytest.approx(46.5)

    def test_bbox_immutable(self):
        bbox = BBox(west=0, south=0, east=1, north=1)
        with pytest.raises(Exception):
            bbox.west = 10


class TestPlateRegion:
    def test_region_dimensions(self):
        region = PlateRegion(x0=10, y0=20, x1=110, y1=220)
        assert region.width == 100
        assert region.height == 200
        assert region.rect == (10, 20, 110, 220)


class TestMapPlateConfig:
    def test_default_config(self):
        cfg = MapPlateConfig()
        assert cfg.width == 1600
        assert cfg.height == 1000
        assert cfg.margin == (60, 200, 80, 40)
        assert cfg.background == (255, 255, 255, 255)

    def test_custom_config(self):
        cfg = MapPlateConfig(width=800, height=600, margin=(10, 10, 10, 10))
        assert cfg.width == 800
        assert cfg.height == 600


class TestMapPlateLayout:
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_legend_stays_in_the_requested_margin(self, side):
        plate = MapPlate(MapPlateConfig(400, 200, (20, 100, 20, 100)))
        plate.add_legend(np.full((80, 60, 4), (0, 40, 100, 255), np.uint8), position=side)
        ys, xs = np.nonzero(plate.compose()[..., 0] == 0)
        assert len(xs) == 80 * 60
        assert (ys.min(), ys.max()) == (60, 139)
        assert xs.max() < 100 if side == "left" else xs.min() >= 300

    def test_oversized_legend_cannot_cover_the_map_or_run_off_the_page(self):
        plate = MapPlate(MapPlateConfig(400, 200, (20, 100, 20, 100)))
        plate.add_legend(np.full((80, 120, 4), 255, np.uint8))
        with pytest.raises(ValueError, match="legend"):
            plate.compose()

    def test_plate_dimensions(self):
        plate = MapPlate(MapPlateConfig(width=800, height=600))
        composed = plate.compose()
        assert composed.shape == (600, 800, 4)
        assert composed.dtype == np.uint8

    def test_default_background_white(self):
        plate = MapPlate(MapPlateConfig(width=100, height=100))
        composed = plate.compose()
        assert np.all(composed[50, 50] == [255, 255, 255, 255])

    def test_custom_background(self):
        plate = MapPlate(MapPlateConfig(
            width=100, height=100,
            background=(128, 64, 32, 255)
        ))
        composed = plate.compose()
        assert composed[50, 50, 0] == 128
        assert composed[50, 50, 1] == 64
        assert composed[50, 50, 2] == 32

    def test_map_region_blitted(self):
        plate = MapPlate(MapPlateConfig(
            width=200, height=200,
            margin=(20, 20, 20, 20),
            background=(255, 255, 255, 255)
        ))
        map_img = np.zeros((100, 100, 4), dtype=np.uint8)
        map_img[..., 0] = 200
        map_img[..., 3] = 255
        plate.set_map_region(map_img, BBox(0, 0, 1, 1))
        composed = plate.compose()
        center = composed[100, 100]
        assert center[0] == 200

    def test_rgb_image_converted_to_rgba(self):
        plate = MapPlate(MapPlateConfig(width=100, height=100, margin=(10, 10, 10, 10)))
        rgb_img = np.zeros((50, 50, 3), dtype=np.uint8)
        rgb_img[..., 1] = 128
        plate.set_map_region(rgb_img, BBox(0, 0, 1, 1))
        assert plate._map_image.shape[2] == 4

    def test_grayscale_image_converted_to_rgba(self):
        plate = MapPlate(MapPlateConfig(width=100, height=100, margin=(10, 10, 10, 10)))
        gray_img = np.full((50, 50), 100, dtype=np.uint8)
        plate.set_map_region(gray_img, BBox(0, 0, 1, 1))
        assert plate._map_image.shape[2] == 4


class TestMapPlateTitle:
    def test_add_title(self):
        plate = MapPlate(MapPlateConfig(width=400, height=300))
        plate.add_title("Test Title", font_size=20)
        assert plate._title is not None
        assert plate._title.text == "Test Title"
        assert plate._title.font_size == 20

    def test_title_allocation_uses_native_outline_bounds(self):
        narrow = MapPlate(MapPlateConfig(width=400, height=300))
        wide = MapPlate(MapPlateConfig(width=400, height=300))
        narrow.add_title("iiiiii", font_size=32)
        wide.add_title("WWWWWW", font_size=32)

        narrow_title = narrow._render_title()
        wide_title = wide._render_title()

        assert narrow_title is not None
        assert wide_title is not None
        assert wide_title.shape[1] > narrow_title.shape[1] * 2


class TestMapPlateExport:
    def test_export_png(self, tmp_path):
        plate = MapPlate(MapPlateConfig(width=200, height=150))
        output_path = tmp_path / "test_plate.png"
        plate.export_png(output_path)
        assert output_path.exists()
        assert decode_png(output_path.read_bytes()).shape == (150, 200, 4)

    def test_export_jpeg(self, tmp_path):
        plate = MapPlate(MapPlateConfig(width=200, height=150))
        output_path = tmp_path / "test_plate.jpg"
        plate.export_jpeg(output_path)
        assert output_path.exists()

    def test_png_and_resize_work_without_pillow(self, tmp_path, monkeypatch):
        import builtins

        original_import = builtins.__import__

        def block_pil(name, *args, **kwargs):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("blocked")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_pil)
        plate = MapPlate(MapPlateConfig(width=40, height=30, margin=(5, 5, 5, 5)))
        source = np.zeros((4, 4, 4), dtype=np.uint8)
        source[..., 0] = 200
        source[..., 3] = 255
        plate.set_map_region(source, BBox(0, 0, 1, 1))
        inset = np.zeros((2, 2, 4), dtype=np.uint8)
        inset[..., 1] = 255
        inset[..., 3] = 255
        plate.add_inset(inset, size=(8, 6), border_width=0)

        output = plate.compose()
        path = tmp_path / "plate.png"
        plate.export_png(path)

        assert output[15, 20, 0] == 200
        assert np.count_nonzero(output[..., 1] == 255) >= 8 * 6
        assert decode_png(path.read_bytes()).shape == (30, 40, 4)

    def test_jpeg_missing_pillow_is_structured(self, tmp_path, monkeypatch):
        import builtins

        original_import = builtins.__import__

        def block_pil(name, *args, **kwargs):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("blocked")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_pil)
        plate = MapPlate(MapPlateConfig(width=20, height=10))

        with pytest.raises(MapPlateDependencyError, match="JPEG export requires Pillow"):
            plate.export_jpeg(tmp_path / "plate.jpg")


class TestLegendConfig:
    def test_default_config(self):
        cfg = LegendConfig()
        assert cfg.orientation == "vertical"
        assert cfg.tick_count == 5
        assert cfg.bar_height == 250

    def test_custom_config(self):
        cfg = LegendConfig(orientation="horizontal", tick_count=10, bar_height=100)
        assert cfg.orientation == "horizontal"
        assert cfg.tick_count == 10


class TestLegendGeneration:
    @pytest.fixture
    def sample_colormap(self):
        n = 256
        rgba = np.zeros((n, 4), dtype=np.float32)
        rgba[:, 0] = np.linspace(0, 1, n)
        rgba[:, 1] = np.linspace(0.5, 0.5, n)
        rgba[:, 2] = np.linspace(1, 0, n)
        rgba[:, 3] = 1.0
        return rgba

    def test_legend_ticks_count(self, sample_colormap):
        legend = Legend(sample_colormap, domain=(0, 1000), config=LegendConfig(tick_count=5))
        ticks = legend.get_ticks()
        assert len(ticks) == 5

    def test_legend_ticks_values(self, sample_colormap):
        legend = Legend(sample_colormap, domain=(0, 4000), config=LegendConfig(tick_count=5))
        ticks = legend.get_ticks()
        values = [t[0] for t in ticks]
        assert values[0] == pytest.approx(0)
        assert values[-1] == pytest.approx(4000)

    def test_legend_ticks_labels(self, sample_colormap):
        legend = Legend(
            sample_colormap,
            domain=(0, 1000),
            config=LegendConfig(tick_count=3, label_format="{:.1f}", label_suffix=" m")
        )
        ticks = legend.get_ticks()
        assert ticks[0][1] == "0.0 m"
        assert ticks[1][1] == "500.0 m"
        assert ticks[2][1] == "1000.0 m"

    def test_legend_render_shape(self, sample_colormap):
        legend = Legend(
            sample_colormap,
            domain=(0, 1000),
            config=LegendConfig(bar_height=200, bar_width=20)
        )
        img = legend.render()
        assert img.ndim == 3
        assert img.shape[2] == 4
        assert img.dtype == np.uint8

    def test_legend_render_vertical(self, sample_colormap):
        legend = Legend(
            sample_colormap,
            domain=(0, 100),
            config=LegendConfig(orientation="vertical", bar_height=100, bar_width=15)
        )
        img = legend.render()
        assert img.shape[0] >= 100

    def test_legend_render_horizontal(self, sample_colormap):
        legend = Legend(
            sample_colormap,
            domain=(0, 100),
            config=LegendConfig(orientation="horizontal", bar_height=100, bar_width=15)
        )
        img = legend.render()
        assert img.shape[1] >= 100

    def test_legend_allocation_uses_native_outline_bounds(self, sample_colormap):
        narrow = Legend(
            sample_colormap,
            domain=(0, 0),
            config=LegendConfig(tick_count=1, label_format="iiiiii", label_suffix="", font_size=32),
        ).render()
        wide = Legend(
            sample_colormap,
            domain=(0, 0),
            config=LegendConfig(tick_count=1, label_format="WWWWWW", label_suffix="", font_size=32),
        ).render()

        assert wide.shape[1] > narrow.shape[1] * 1.2

    def test_legend_gradient_converts_linear_rgb_to_display_srgb(self):
        linear_gray = np.tile(np.array([[0.25, 0.25, 0.25, 1.0]], dtype=np.float32), (2, 1))
        legend = Legend(
            linear_gray,
            domain=(0, 1),
            config=LegendConfig(bar_height=4, bar_width=1),
        )
        bar = legend._render_gradient_bar()
        assert int(bar[0, 0, 0]) == 137
        assert int(bar[0, 0, 1]) == 137
        assert int(bar[0, 0, 2]) == 137
        assert int(bar[0, 0, 3]) == 255

    def test_two_stop_gradient_has_the_same_linear_midpoint_in_both_directions(self):
        colours = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
        cfg = LegendConfig(bar_height=5, bar_width=1)
        legend = Legend(colours, (0, 100), cfg)
        vertical = legend._render_gradient_bar()[:, 0]
        cfg.orientation = "horizontal"
        horizontal = legend._render_gradient_bar()[0]
        np.testing.assert_array_equal(horizontal, vertical[::-1])
        np.testing.assert_array_equal(horizontal[:, 0], [0, 137, 188, 225, 255])
        np.testing.assert_array_equal(horizontal[:, 3], [0, 64, 128, 191, 255])

    @pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
    def test_short_bar_keeps_every_label_and_the_title_visible(self, sample_colormap, orientation, monkeypatch):
        from forge3d import _map_scene_render as text

        draw = text._draw_text
        boxes = []

        def measure(image, label, anchor, **kwargs):
            size = kwargs["font_size"]
            x, y = anchor
            x0, y0, x1, y1 = text._text_outline_metrics(label, size)[2]
            rect = (x + x0, y + size + y0, x + x1, y + size + y1)
            assert 0 <= rect[0] < rect[2] <= image.shape[1]
            assert 0 <= rect[1] < rect[3] <= image.shape[0]
            for left, top, right, bottom in boxes:
                assert rect[0] >= right or rect[1] >= bottom or rect[2] <= left or rect[3] <= top
            boxes.append(rect)
            draw(image, label, anchor, **kwargs)

        monkeypatch.setattr(text, "_draw_text", measure)
        cfg = LegendConfig(orientation=orientation, bar_height=50, tick_count=5,
                           title="Elevation above sea level", label_suffix=" metres", padding=3)
        image = Legend(sample_colormap, (-1200, 4800), cfg).render()
        assert len(boxes) == 6
        assert not image[[0, -1], :, 3].any() and not image[:, [0, -1], 3].any()

    def test_single_value_has_one_swatch_and_one_tick(self, sample_colormap):
        legend = Legend(sample_colormap, (25, 25))
        assert legend.get_ticks() == [(25, "25 m")]
        gradient = legend._render_gradient_bar()
        assert np.all(gradient == gradient[0, 0])

    def test_fractional_ticks_keep_distinct_values(self, sample_colormap):
        legend = Legend(sample_colormap, (0, 1), LegendConfig(label_suffix=""))
        assert [label for _, label in legend.get_ticks()] == ["0", "0.25", "0.5", "0.75", "1"]
        legend.domain = (0.25, 4.25)
        assert [label for _, label in legend.get_ticks()] == ["0.25", "1.25", "2.25", "3.25", "4.25"]
        legend.domain = (0.1, 0.5)
        assert [label for _, label in legend.get_ticks()] == ["0.1", "0.2", "0.3", "0.4", "0.5"]

    def test_explicit_tick_format_is_respected(self, sample_colormap):
        cfg = LegendConfig(label_format="{:.0f}", label_suffix="")
        ticks = Legend(sample_colormap, (0.25, 4.25), cfg).get_ticks()
        assert [label for _, label in ticks] == ["0", "1", "2", "3", "4"]


class TestScaleBarConfig:
    def test_default_config(self):
        cfg = ScaleBarConfig()
        assert cfg.units == "km"
        assert cfg.style == "alternating"
        assert cfg.divisions == 4

    def test_custom_units(self):
        cfg = ScaleBarConfig(units="mi")
        assert cfg.units == "mi"


class TestScaleBarGeodetic:
    def test_meters_per_pixel_equator(self):
        bbox = BBox(west=0, south=0, east=1, north=1)
        mpp = ScaleBar.compute_meters_per_pixel(bbox, 1000)
        assert 100 < mpp < 120

    def test_meters_per_pixel_mid_latitude(self):
        bbox = BBox(west=0, south=45, east=1, north=46)
        mpp = ScaleBar.compute_meters_per_pixel(bbox, 1000)
        assert 70 < mpp < 90

    def test_meters_per_pixel_high_latitude(self):
        bbox = BBox(west=0, south=70, east=1, north=71)
        mpp = ScaleBar.compute_meters_per_pixel(bbox, 1000)
        assert 30 < mpp < 50

    def test_meters_per_pixel_scales_with_width(self):
        bbox = BBox(west=0, south=0, east=1, north=1)
        mpp_1000 = ScaleBar.compute_meters_per_pixel(bbox, 1000)
        mpp_2000 = ScaleBar.compute_meters_per_pixel(bbox, 2000)
        assert mpp_1000 == pytest.approx(mpp_2000 * 2, rel=0.01)


class TestScaleBarRender:
    def test_scale_bar_renders(self):
        sb = ScaleBar(meters_per_pixel=100, config=ScaleBarConfig())
        img = sb.render()
        assert img.ndim == 3
        assert img.shape[2] == 4
        assert img.dtype == np.uint8

    def test_scale_bar_simple_style(self):
        sb = ScaleBar(meters_per_pixel=100, config=ScaleBarConfig(style="simple"))
        img = sb.render()
        assert img.shape[0] > 0
        assert img.shape[1] > 0

    def test_scale_bar_different_units(self):
        for units in ["m", "km", "mi", "ft"]:
            sb = ScaleBar(meters_per_pixel=100, config=ScaleBarConfig(units=units))
            img = sb.render()
            assert img.shape[0] > 0

    def test_scale_bar_allocation_uses_native_outline_bounds(self, monkeypatch):
        from forge3d import scale_bar as scale_bar_module

        monkeypatch.setattr(scale_bar_module, "UNIT_LABELS", {**scale_bar_module.UNIT_LABELS, "m": "iiiiii"})
        narrow = ScaleBar(
            meters_per_pixel=100,
            config=ScaleBarConfig(units="m", width_px=10, font_size=32, padding=4),
        ).render_geometry()[0]
        monkeypatch.setattr(scale_bar_module, "UNIT_LABELS", {**scale_bar_module.UNIT_LABELS, "m": "WWWWWW"})
        wide = ScaleBar(
            meters_per_pixel=100,
            config=ScaleBarConfig(units="m", width_px=10, font_size=32, padding=4),
        ).render_geometry()[0]

        assert wide.shape[1] > narrow.shape[1] * 2


class TestMapPlateIntegration:
    @pytest.fixture
    def sample_colormap(self):
        n = 256
        rgba = np.zeros((n, 4), dtype=np.float32)
        rgba[:, 0] = np.linspace(0, 1, n)
        rgba[:, 1] = 0.5
        rgba[:, 2] = np.linspace(1, 0, n)
        rgba[:, 3] = 1.0
        return rgba

    def test_full_plate_composition(self, sample_colormap, tmp_path):
        plate = MapPlate(MapPlateConfig(
            width=800,
            height=600,
            margin=(50, 150, 50, 30),
        ))
        map_img = np.zeros((400, 500, 4), dtype=np.uint8)
        map_img[..., 1] = 128
        map_img[..., 3] = 255
        bbox = BBox(west=-122, south=46, east=-121, north=47)
        plate.set_map_region(map_img, bbox)
        plate.add_title("Integration Test Map")
        legend = Legend(sample_colormap, domain=(0, 1000), config=LegendConfig(bar_height=200))
        plate.add_legend(legend.render())
        mpp = ScaleBar.compute_meters_per_pixel(bbox, 500)
        sb = ScaleBar(mpp, config=ScaleBarConfig())
        plate.add_scale_bar(sb.render())
        composed = plate.compose()
        assert composed.shape == (600, 800, 4)
        output_path = tmp_path / "integration_test.png"
        plate.export_png(output_path)
        assert output_path.exists()
