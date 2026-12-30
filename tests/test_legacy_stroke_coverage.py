"""Legacy zero-coverage passes still quantize straight RGBA8 pixels."""

import numpy as np
import pytest

from forge3d import _map_scene_render as draw


def _reference(image, points, color, width, dash):
    for a, b in draw._dash_segments(points, dash):
        draw._draw_line(
            image, tuple(map(round, a)), tuple(map(round, b)), color, width_px=width, cap="butt",
        )
    if not dash:
        for a, b, c in zip(points, points[1:], points[2:]):
            draw._draw_polyline_join(
                image, a, b, c, color, radius=max(0.5, width / 2), join="miter", miter_limit=4,
            )


@pytest.mark.parametrize("dash,width", [(None, 1), (None, 2.5), ([7.5, 6], 1.5)])
def test_legacy_segments_bound_work_without_changing_uncovered_pixels(monkeypatch, dash, width):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (256, 288, 4), dtype=np.uint8)
    image[0:4, :, 3] = 0
    before = image.copy()
    expected = image.copy()
    points = [(12 + 10 * i, 110 + (i % 3)) for i in range(24)]
    points[11] = points[10]
    color = (24, 24, 24, 90)
    _reference(expected, points, color, width, dash)
    assert np.any(expected[:40] != before[:40])
    sizes = []
    original = draw._blend_region

    def observe(target, coverage, ink):
        sizes.append(coverage.size)
        return original(target, coverage, ink)

    monkeypatch.setattr(draw, "_blend_region", observe)
    draw._draw_polyline(image, points, color, width_px=width, dash_array=dash)
    np.testing.assert_array_equal(image, expected)
    assert sizes and max(sizes) < image.shape[0] * image.shape[1] // 4


def test_repeated_legacy_rounding_covers_every_alpha_and_channel():
    image = np.zeros((256, 257, 4), dtype=np.uint8)
    image[:, :256, :3] = np.arange(256, dtype=np.uint8)[None, :, None]
    image[:, :256, 3] = np.arange(256, dtype=np.uint8)[:, None]
    image[:, 256, :] = (17, 100, 50, 128)
    expected = image.copy()
    color = (88, 23, 0, 37)
    points = [(256, i * 6) for i in range(34)]
    _reference(expected, points, color, 1, None)
    draw._draw_polyline(image, points, color)
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("limit,bytes_per_pixel", [(255, 1), (256, 2), (65535, 2), (65536, 4)])
def test_last_stroke_fits_at_each_counter_boundary(limit, bytes_per_pixel):
    steps = draw._zero_coverage_steps()
    assert steps is not None and not steps.flags.writeable
    image = np.full((2, 2, 4), (143, 111, 7, 96), dtype=np.uint8)
    strokes = draw._LegacyStrokes(image, steps, limit)
    assert strokes.last.nbytes == 4 * bytes_per_pixel
    strokes.count = limit - 1
    strokes.last[0, 0] = limit - 1
    expected = image.copy()
    for channel in range(3):
        expected[1, 1, channel] = steps[-1, 96, image[1, 1, channel]]
    region = draw._image_region(strokes, slice(1), slice(1))
    mask = np.ones((1, 1), dtype=np.float32)
    paint = (115, 36, 225, 133)
    draw._blend_region_legacy(expected[:1, :1], mask, paint)
    draw._blend_region(region, mask, paint)
    strokes.finish()
    assert int(strokes.last[0, 0]) == limit
    np.testing.assert_array_equal(image[0, 0], expected[0, 0])
    np.testing.assert_array_equal(image[1, 1], expected[1, 1])


def test_empty_masks_do_not_count_but_transparent_strokes_do(monkeypatch):
    color = (99, 221, 100, 0)
    points = [(i * 20, 1) for i in range(9)]
    image = np.random.default_rng(16).integers(0, 256, (256, 256, 4), dtype=np.uint8)
    expected = image.copy()
    _reference(expected, points, color, 1, None)
    assert np.any(image[10:] != expected[10:])
    original = draw._draw_line

    def line_with_empty_mask(target, start, end, paint, **options):
        original(target, start, end, paint, **options)
        region = draw._image_region(target, slice(1, 4), slice(1, 4))
        draw._blend_region(region, np.zeros((3, 3), dtype=np.float32), paint)

    monkeypatch.setattr(draw, "_draw_line", line_with_empty_mask)
    draw._draw_polyline(image, points, color)
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("case", ["unavailable", "offset", "fractional", "short", "unusual_width"])
def test_legacy_full_frame_fallback(monkeypatch, case):
    image = np.zeros((256, 256, 4), dtype=np.uint8)
    points = [(i * 20, 90) for i in range(9)]
    width = 1.0
    if case == "unavailable":
        monkeypatch.setattr(draw, "_zero_coverage_steps", lambda: None)
    elif case == "offset":
        points[0] = (-1, 90)
    elif case == "fractional":
        points[0] = (0.25, 90)
    elif case == "short":
        points.pop()
    else:
        width = float("inf")
    masks = []
    monkeypatch.setattr(draw, "_blend_region", lambda target, mask, paint: masks.append(mask.shape))
    draw._draw_polyline(image, points, (40, 100, 190, 128), width_px=width)
    assert masks == [image.shape[:2]] * (len(points) - 1)
