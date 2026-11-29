"""PNG colour declarations and the MapScene beauty producer."""
from __future__ import annotations

import ast
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import struct
import zlib

import numpy as np
import pytest
from PIL import Image, ImageCms

import forge3d as f3d
from forge3d._png import decode_png, encode_png, read_png_colour
from forge3d.helpers.offscreen import rgba_to_png_bytes, save_png_deterministic, save_png_with_exif
from test_raster_registration import terrain_fixture


def _chunks(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks = {}
    while pos < len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        payload = data[pos + 8:pos + 8 + size]
        crc, = struct.unpack_from(">I", data, pos + 8 + size)
        assert crc == zlib.crc32(kind + payload)
        assert kind not in chunks
        chunks[kind] = payload
        pos += size + 12
    assert pos == len(data)
    return chunks


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize(("colour", "cicp", "ancillary"), [
    ("srgb", (1, 13, 0, 1), (b"gAMA", b"cHRM", b"sRGB")),
    ("gamma-2.2", (1, 4, 0, 1), (b"gAMA", b"cHRM", b"iCCP")),
    ("gamma-1.8", None, (b"gAMA", b"cHRM", b"iCCP")),
    ("linear", (1, 8, 0, 1), (b"gAMA", b"cHRM", b"iCCP")),
    ("display-p3", (12, 13, 0, 1), (b"iCCP",)),
    ("data", None, ()),
])
def test_colour_chunks_preserve_samples(tmp_path, dtype, colour, cicp, ancillary):
    samples = np.array([[[0, 1, 42, 63], [99, 128, 253, 255]]], dtype=dtype)
    if dtype == np.uint16:
        samples = samples * 257 + np.array([[[0, 1, 2, 3], [4, 5, 6, 0]]], dtype=dtype)

    original = encode_png(samples, colour="data")
    data = encode_png(samples, colour=colour)
    chunks = _chunks(data)
    expected_colour_chunks = (b"cICP", *ancillary) if cicp is not None else ancillary
    assert tuple(chunks) == (b"IHDR", *expected_colour_chunks, b"IDAT", b"IEND")
    assert chunks[b"IDAT"] == _chunks(original)[b"IDAT"]
    raw = zlib.decompress(chunks[b"IDAT"])
    assert raw[0] == 0
    np.testing.assert_array_equal(
        np.frombuffer(raw[1:], dtype=">u2" if dtype == np.uint16 else "u1"),
        samples.ravel(),
    )
    np.testing.assert_array_equal(decode_png(data), decode_png(original))
    np.testing.assert_array_equal(decode_png(data, preserve_bit_depth=True), samples)

    path = tmp_path / "colour.png"
    path.write_bytes(data)
    declaration = read_png_colour(path)
    loaded, loaded_declaration = f3d.png_to_numpy(path, return_colour=True)
    assert loaded_declaration == declaration
    np.testing.assert_array_equal(loaded, f3d.png_to_numpy(path))
    with Image.open(path) as independent:
        if colour == "data":
            assert declaration is None
            assert not independent.info
            assert data == original
        else:
            assert declaration.cicp == cicp
            if cicp is not None:
                assert tuple(chunks[b"cICP"]) == cicp
            assert declaration.encoding == ("icc" if colour == "gamma-1.8" else colour)
            if b"gAMA" in ancillary:
                gamma = {"linear": 1.0, "gamma-1.8": 0.55556}.get(colour, 0.45455)
                assert independent.info["gamma"] == declaration.gamma == gamma
                assert independent.info["chromaticity"] == declaration.chromaticities == (
                    0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06,
                )
            assert independent.info.get("srgb") == declaration.srgb_intent == (
                1 if colour == "srgb" else None
            )
            if b"iCCP" in ancillary:
                assert independent.info["icc_profile"] == declaration.icc_profile
                profile = ImageCms.getOpenProfile(BytesIO(independent.info["icc_profile"]))
                descriptions = {
                    "linear": "Linear Rec.709",
                    "gamma-1.8": "Rec.709 power transfer",
                    "gamma-2.2": "Rec.709 gamma 2.2",
                    "display-p3": "Display P3",
                }
                assert ImageCms.getProfileDescription(profile).strip() == descriptions[colour]


@pytest.mark.parametrize("colour", ["srgb", "linear", "gamma-1.8", "data"])
def test_pillow_export_keeps_original_encoded_samples_and_options(tmp_path, colour):
    from forge3d._png import save_pillow_image

    samples = np.arange(256, dtype=np.uint8).reshape(8, 8, 4)
    original = Image.fromarray(samples)
    baseline = BytesIO()
    options = {"compress_level": 0, "dpi": (144, 144)}
    original.save(baseline, format="PNG", **options)
    path = tmp_path / "export.png"
    save_pillow_image(original, path, colour=colour, **options)
    chunks = _chunks(path.read_bytes())
    assert {k: v for k, v in chunks.items() if k not in {b"iCCP", b"cICP", b"gAMA", b"cHRM", b"sRGB"}} == _chunks(baseline.getvalue())
    declaration = read_png_colour(path)
    with Image.open(path) as output:
        np.testing.assert_array_equal(np.asarray(output), samples)
        if colour == "srgb":
            assert output.info["srgb"] == declaration.srgb_intent == 1
        elif colour == "data":
            assert declaration is None
        else:
            assert output.info["icc_profile"] == declaration.icc_profile


@pytest.mark.parametrize(("encoding", "keep", "expected"), [
    ("gamma-1.8", {b"gAMA"}, 146),
    ("srgb", {b"cICP"}, 128),
])
def test_export_makes_partial_source_declarations_readable(tmp_path, encoding, keep, expected):
    from forge3d._png import _chunk, save_pillow_image

    samples = np.full((4, 4, 3), 128, dtype=np.uint8)
    original = encode_png(samples, colour=encoding)
    source = tmp_path / "source.png"
    source.write_bytes(original[:8] + b"".join(
        _chunk(kind, value) for kind, value in _chunks(original).items()
        if kind in keep or kind in {b"IHDR", b"IDAT", b"IEND"}
    ))
    output = tmp_path / "composite.png"
    with Image.open(source) as panel:
        save_pillow_image(panel.copy(), output, colour="srgb", sources=(source,))
    declaration = read_png_colour(output)
    with Image.open(output) as finished:
        np.testing.assert_array_equal(np.asarray(finished), samples)
        if encoding == "srgb":
            assert finished.info["srgb"] == declaration.srgb_intent == 1
        else:
            assert finished.info["gamma"] == declaration.gamma == 0.55556
            profile = ImageCms.getOpenProfile(BytesIO(finished.info["icc_profile"]))
            converted = ImageCms.profileToProfile(finished, profile, ImageCms.createProfile("sRGB"))
            assert converted.getpixel((0, 0)) == (expected,) * 3


def test_direct_png_writer_inventory(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from audit_png_writers import inventory, reviewed

    actual, expected = inventory(), reviewed()
    assert actual == expected, {"needs_review": actual - expected, "stale": expected - actual}


def test_product_png_codec_calls_declare_colour():
    root = Path(__file__).resolve().parents[1]
    writers = {
        "encode_png", "save_png", "save_png_deterministic", "save_png_with_exif",
        "rgba_to_png_bytes", "numpy_to_png", "capture_frame", "dump_frame_sequence",
        "save_pillow_image", "_save_figure",
    }
    undecided = []
    sources = (
        root / "python" / "forge3d", root / "examples", root / "tools",
        root / "scripts", root / "docs" / "examples", root / "tests",
    )
    for path in (file for source in sources for file in source.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # Tests intentionally exercise omitted arguments on public wrappers.
        selected = {"encode_png", "save_png"} if path.is_relative_to(root / "tests") else writers
        names = set(selected)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names.update(alias.asname for alias in node.names if alias.name in selected and alias.asname)
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            if isinstance(call.func, ast.Name):
                name = call.func.id
            elif isinstance(call.func, ast.Attribute):
                name = call.func.attr
            else:
                continue
            if name not in names:
                continue
            if not any(kw.arg == "colour" and not (
                isinstance(kw.value, ast.Constant) and kw.value.value is None
            ) for kw in call.keywords):
                undecided.append(f"{path.relative_to(root)}:{call.lineno} {name}")
    assert not undecided, undecided

    native = root / "src"
    legacy = re.compile(r"\bwrite_png_rgba(?:8|16)(?:_small)?\s*\(")
    undecided_native = [
        str(path.relative_to(native)) for path in native.rglob("*.rs")
        if path != native / "util" / "image_write.rs"
        and legacy.search(path.read_text(encoding="utf-8"))
    ]
    assert not undecided_native, undecided_native

    raw_save = re.compile(
        r"\.\s*(?:save(?:_with_format)?|write_to)\s*\(|\bimage::save_buffer(?:_with_format)?\s*\("
    )
    for entrypoint in ("terrain/spike/render.rs", "scene/render_paths/png.rs"):
        source = (native / entrypoint).read_text(encoding="utf-8")
        assert re.search(r"\bwrite_rgba8_image\s*\(", source), entrypoint
        assert not raw_save.search(source), entrypoint


@pytest.mark.parametrize(("writer", "writes_file"), [
    pytest.param(f3d.numpy_to_png, True, id="numpy_to_png"),
    pytest.param(rgba_to_png_bytes, False, id="rgba_to_png_bytes"),
    pytest.param(save_png_deterministic, True, id="save_png_deterministic"),
    pytest.param(save_png_with_exif, True, id="save_png_with_exif"),
])
@pytest.mark.parametrize("colour", ["linear", "gamma-1.8"])
def test_public_png_writer_requires_the_producer_encoding(tmp_path, writer, writes_file, colour):
    samples = np.arange(256, dtype=np.uint8).reshape(8, 8, 4)
    samples[0, 0] = (128, 128, 128, 255)
    path = tmp_path / "frame.png"
    args = (path, samples) if writes_file else (samples,)

    with pytest.raises(TypeError, match="colour"):
        writer(*args)
    assert not path.exists()

    encoded = writer(*args, colour=colour)
    if not writes_file:
        path.write_bytes(encoded)
    declaration = read_png_colour(path)
    assert declaration.encoding == ("linear" if colour == "linear" else "icc")
    with Image.open(path) as image:
        assert image.info["gamma"] == declaration.gamma == (1.0 if colour == "linear" else 0.55556)
        assert image.info["icc_profile"] == declaration.icc_profile
        np.testing.assert_array_equal(np.asarray(image), samples)
        if colour == "gamma-1.8":
            profile = ImageCms.getOpenProfile(BytesIO(image.info["icc_profile"]))
            srgb = ImageCms.profileToProfile(image.convert("RGB"), profile, ImageCms.createProfile("sRGB"))
            linear = (128 / 255) ** 1.8
            expected = round((1.055 * linear ** (1 / 2.4) - 0.055) * 255)
            assert srgb.getpixel((0, 0)) == (expected,) * 3


@pytest.mark.parametrize("gamma", [1.8, 1.9, 100_000])
def test_custom_gray_gamma_profile(tmp_path, gamma):
    samples = np.array([[128, 255]], dtype=np.uint8)
    path = tmp_path / "gray.png"
    path.write_bytes(encode_png(samples, colour=f"gamma-{gamma}"))
    with Image.open(path) as image:
        np.testing.assert_array_equal(np.asarray(image), samples)
        profile = ImageCms.getOpenProfile(BytesIO(image.info["icc_profile"]))
        srgb = ImageCms.profileToProfile(image, profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
        assert srgb.getpixel((1, 0)) == (255,) * 3
        linear = (128 / 255) ** gamma
        encoded = 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055
        expected = round(encoded * 255)
        assert srgb.getpixel((0, 0)) == (expected,) * 3

        if gamma == 100_000:
            # Test the fixed-point ICC curve at the full 16-bit sample resolution.
            exponent, scale, offset = (value / 65536 for value in struct.unpack(">iii", image.info["icc_profile"][-12:]))
            inputs = np.arange(65536) / 65535
            profile_values = np.maximum(scale * inputs + offset, 0) ** exponent
            np.testing.assert_allclose(profile_values, inputs ** gamma, atol=1 / 65535, rtol=0)


@pytest.mark.parametrize(("gamma", "fallback"), [
    (40_000.0, 3),  # Exact 2.5 rounds up.
    (200_000.0, 1),  # Exact 0.5 rounds up.
    (math.nextafter(200_000.0, math.inf), None),
    (float(np.nextafter(np.float32(200_000), np.float32(np.inf))), None),
    (100_000 / (2**31 - 1), 2**31 - 1),
    (100_000 / 2**31, None),
    (float(np.finfo(np.float64).max), None),
    (math.nextafter(0.0, math.inf), None),
])
def test_custom_gamma_preserves_icc_at_gama_limits(tmp_path, gamma, fallback):
    samples = np.array([[[0, 0, 0, 63], [128, 128, 128, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    path = tmp_path / "gamma-boundary.png"
    f3d.numpy_to_png(path, samples, colour=f"gamma-{gamma}")
    chunks = _chunks(path.read_bytes())
    fallback_chunks = (b"gAMA", b"cHRM") if fallback is not None else ()
    assert tuple(chunks) == (b"IHDR", *fallback_chunks, b"iCCP", b"IDAT", b"IEND")
    assert chunks[b"IDAT"] == _chunks(encode_png(samples, colour="data"))[b"IDAT"]
    if fallback is not None:
        assert struct.unpack(">I", chunks[b"gAMA"]) == (fallback,)
    with Image.open(path) as image:
        assert image.info.get("gamma") == (None if fallback is None else fallback / 100_000)
        np.testing.assert_array_equal(np.asarray(image), samples)
        profile = ImageCms.getOpenProfile(BytesIO(image.info["icc_profile"]))
        srgb = ImageCms.profileToProfile(image.convert("RGB"), profile, ImageCms.createProfile("sRGB"))
        assert srgb.getpixel((0, 0)) == (0,) * 3
        assert srgb.getpixel((2, 0)) == (255,) * 3


def test_frame_sequence_forwards_producer_encoding(tmp_path):
    first = np.array([[[128, 64, 32, 255]]], dtype=np.uint8)
    second = np.array([[[32, 64, 128, 127]]], dtype=np.uint8)

    sequence = tmp_path / "sequence"
    with pytest.raises(TypeError, match="colour"):
        f3d.dump_frame_sequence([first, second], sequence)
    assert not sequence.exists()

    captures = tmp_path / "captures"
    dumper = f3d.FrameDumper(captures)
    dumper.start_recording()
    with pytest.raises(TypeError, match="colour"):
        dumper.capture_frame(first)
    assert dumper.get_frame_count() == 0
    captured = dumper.capture_frame(first, colour="linear")
    assert dumper.stop_recording() == 1
    assert read_png_colour(captured).encoding == "linear"

    assert f3d.dump_frame_sequence([first, second], tmp_path, colour="linear") == 2
    for path, frame in zip(sorted(tmp_path.glob("*.png")), (first, second), strict=True):
        assert read_png_colour(path).encoding == "linear"
        with Image.open(path) as image:
            assert image.info["gamma"] == 1.0
            np.testing.assert_array_equal(np.asarray(image), frame)


@pytest.mark.parametrize("colour", ["srgb", "gamma-1.8"])
def test_ridge_sky_export_preserves_colour(tmp_path, monkeypatch, colour):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from ridge_labels_optimal import SKY_HORIZON, SKY_TOP, _paint_sky

    path = tmp_path / "ridge.png"
    rgb = np.array([[[0, 0, 0], [17, 33, 51]], [[42, 61, 82], [0, 0, 0]]], dtype=np.uint8)
    path.write_bytes(encode_png(rgb, colour=colour))
    source = read_png_colour(path)
    _paint_sky(path)

    expected = rgb.copy()
    expected[0, 0] = SKY_TOP
    expected[1, 1] = SKY_HORIZON
    assert read_png_colour(path) == source
    with Image.open(path) as output:
        if colour == "srgb":
            assert output.info["srgb"] == 1
        else:
            assert output.info["icc_profile"] == source.icc_profile
            assert output.info["gamma"] == 0.55556
        np.testing.assert_array_equal(np.asarray(output), expected)


@pytest.mark.parametrize("colour", ["gamma-1.8", "data"])
def test_c05_contact_sheet_keeps_the_frame_encoding(tmp_path, monkeypatch, colour):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from c05_render import _write_contact_sheet

    frames = []
    expected = np.full((2160, 1280, 3), (245, 244, 240), dtype=np.uint8)
    for index, brightness in enumerate((32, 128, 192)):
        path = tmp_path / f"frame-{index}.png"
        pixels = np.full((2, 3, 3), brightness, dtype=np.uint8)
        path.write_bytes(encode_png(pixels, colour=colour))
        frames.append(path)
        expected[index * 720:index * 720 + 2, :3] = pixels
    path = tmp_path / "contact-sheet.png"
    _write_contact_sheet(frames, path)

    with Image.open(path) as output:
        if colour == "data":
            assert output.info["srgb"] == 1  # Legacy viewer snapshots are sRGB.
        else:
            source = read_png_colour(frames[0])
            assert read_png_colour(path) == source
            assert output.info["icc_profile"] == source.icc_profile
            assert output.info["gamma"] == 0.55556
        np.testing.assert_array_equal(np.asarray(output), expected)


def test_matplotlib_comparison_png_preserves_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from forge3d.helpers import mpl_display as mpl

    arrays = [np.arange(256, dtype=np.uint8).reshape(8, 8, 4)]
    options = dict(titles=["Terrain"], figsize=(3, 2), dpi=72)
    fig, _ = mpl.imshow_rgba_subplots(arrays, **options)
    original = BytesIO()
    try:
        fig.savefig(original, format="png", bbox_inches="tight", dpi=72)
    finally:
        mpl.plt.close(fig)
    path = tmp_path / "comparison.png"
    mpl.save_rgba_comparison(arrays, path, **options)
    assert read_png_colour(path).encoding == "srgb"
    with Image.open(original) as previous, Image.open(path) as tagged:
        assert tagged.info["srgb"] == 1
        assert tagged.info["Software"] == previous.info["Software"]
        assert tagged.info["dpi"] == previous.info["dpi"]
        np.testing.assert_array_equal(np.asarray(tagged), np.asarray(previous))


def test_c05_report_sheets_and_dixie_plate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import dixie_observation_map as dixie
    from c05_render import _write_contact_sheet

    frames = []
    arrays = []
    for i in range(3):
        rgb = np.full((720, 1280, 3), (40 * i, 128, 211), dtype=np.uint8)
        path = tmp_path / f"frame_{i:08d}.png"
        path.write_bytes(encode_png(rgb, colour="gamma-1.8"))
        frames.append(path)
        arrays.append(rgb)
    declaration = read_png_colour(frames[0])
    for filename, selected in (("contact-sheet.png", slice(None)), ("largest-transition.png", slice(1, 3))):
        path = tmp_path / filename
        _write_contact_sheet(frames[selected], path, background="white")
        assert read_png_colour(path) == declaration
        with Image.open(path) as image:
            assert image.info["icc_profile"] == declaration.icc_profile
            np.testing.assert_array_equal(np.asarray(image), np.concatenate(arrays[selected]))
    monkeypatch.setattr(dixie.subprocess, "run", lambda *args, **kwargs: None)
    dixie.write_outputs(tmp_path, 2, 1)
    path = tmp_path / "comparison-plate.png"
    assert read_png_colour(path) == declaration
    with Image.open(path) as image:
        assert image.info["icc_profile"] == declaration.icc_profile
        np.testing.assert_array_equal(np.asarray(image), np.concatenate(arrays[:2], axis=1))


def test_california_fire_sequence_pngs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import california_fire_smoke_effect as fire

    fire._write_sequence_pngs(tmp_path, 1, 32, fire.default_bounds(), fire.default_hotspots(), 7)
    for name in ("base", "smoke_0000", "fire_0000", "composite_0000"):
        path = tmp_path / f"{name}.png"
        assert read_png_colour(path).encoding == "srgb"
        with Image.open(path) as image:
            assert image.mode == "RGBA" and image.info["srgb"] == 1
    with (Image.open(tmp_path / "base.png") as base, Image.open(tmp_path / "smoke_0000.png") as smoke,
          Image.open(tmp_path / "fire_0000.png") as hotspot, Image.open(tmp_path / "composite_0000.png") as output):
        expected = Image.alpha_composite(Image.alpha_composite(base, smoke), hotspot)
        np.testing.assert_array_equal(np.asarray(expected), np.asarray(output))


def test_yellowstone_relief_map_declares_palette_encoding(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import platte_rem_forge3d as relief

    rem = np.arange(64, dtype=np.float32).reshape(8, 8)
    base = relief._build_base_plate(rem, output_size=(8, 8))
    shading = np.repeat((rem * 4).astype(np.uint8)[..., None], 4, axis=2)
    expected = relief._compose_final_rgb(base, shading)
    path = tmp_path / "relief.png"
    relief._write_relief_map(path, base, shading)
    assert tuple(_chunks(path.read_bytes())) == (b"IHDR", b"cICP", b"gAMA", b"cHRM", b"sRGB", b"IDAT", b"IEND")
    with Image.open(path) as image:
        assert image.mode == "RGB"
        assert image.info["srgb"] == 1
        np.testing.assert_array_equal(np.asarray(image), expected)


@pytest.mark.parametrize("colour", ["srgb", "gamma-1.8", "data"], ids=["srgb", "icc", "legacy-viewer"])
def test_bryce_frame_and_preview_keep_snapshot_encoding(tmp_path, monkeypatch, colour):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import bryce_canyon_storm_timelapse as storm

    base = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
    snapshot = tmp_path / "terrain.png"
    snapshot.write_bytes(encode_png(base, colour=colour))
    terrain = np.ones((8, 8), dtype=np.float32)
    terrain[:3] = 0
    fields = ("clouds", "dark_core", "horizon", "sun_halo", "edges", "sun_core", "shadow",
              "rain_sheet", "rain_mask", "streaks", "rain_front", "mist")
    weather = {name: np.full_like(terrain, 0.25) for name in fields}
    weather["sky"] = 1 - terrain
    expected = storm._composite_frame(base, terrain_mask=terrain, weather=weather, progress=0.92)
    frame, preview = tmp_path / "frame.png", tmp_path / "preview.png"
    storm._write_storm_frame(snapshot, frame, preview, terrain_mask=terrain, weather=weather, progress=0.92)
    assert frame.read_bytes() == preview.read_bytes()
    for path in (frame, preview):
        with Image.open(path) as image:
            assert image.mode == "RGB"
            if colour == "gamma-1.8":
                assert image.info["icc_profile"] == read_png_colour(snapshot).icc_profile
                assert image.info["gamma"] == 0.55556
            else:
                assert image.info["srgb"] == 1
            np.testing.assert_array_equal(np.asarray(image), expected)


def test_contact_sheet_rejects_incompatible_profiles(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from c05_render import _write_contact_sheet

    rgb = np.full((1, 1, 3), 128, dtype=np.uint8)
    frames = [tmp_path / f"{colour}.png" for colour in ("linear", "srgb")]
    for frame, colour in zip(frames, ("linear", "srgb"), strict=True):
        frame.write_bytes(encode_png(rgb, colour=colour))
    path = tmp_path / "contact-sheet.png"
    with pytest.raises(ValueError, match="different source declarations"):
        _write_contact_sheet(frames, path)
    assert not path.exists()


def test_icc_profile_is_embedded_without_colour_conversion(tmp_path):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    samples = np.array([[[28, 128, 240]]], dtype=np.uint8)
    path = tmp_path / "profile.png"
    data = encode_png(samples, colour=icc)
    assert tuple(_chunks(data)) == (b"IHDR", b"iCCP", b"IDAT", b"IEND")
    path.write_bytes(data)
    declaration = read_png_colour(path)
    assert declaration.encoding == "icc"
    assert declaration.icc_profile == icc
    with Image.open(path) as independent:
        assert independent.info["icc_profile"] == icc
        np.testing.assert_array_equal(np.array(independent), samples)
    with pytest.raises(ValueError, match="ICC profile header"):
        encode_png(samples[..., 0], colour=icc)


def test_triangle_png_certificate_declares_encoding(tmp_path):
    from forge3d import certificate

    image_path = tmp_path / "triangle.png"
    receipt_path = tmp_path / "triangle.json"
    f3d.Renderer(8, 8).render_triangle_png(image_path, certificate=receipt_path)
    with Image.open(image_path) as image:
        assert image.info["srgb"] == 1
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["output"] == {"format": "png", "encoding": "srgb"}
    assert certificate.verify(receipt, receipt["signature"]["pubkey"])
    receipt["output"]["encoding"] = "linear"
    assert not certificate.verify(receipt, receipt["signature"]["pubkey"])


@pytest.mark.offscreen
def test_legacy_scene_overlay_declares_display_srgb(tmp_path):
    from forge3d import _forge3d as native

    grey = round(255 * (1.055 * 0.5 ** (1 / 2.4) - 0.055))
    samples = np.full((8, 8, 4), grey, dtype=np.uint8)
    samples[..., 3] = 255
    scene = f3d.Scene(8, 8, grid=2)
    scene.disable_terrain()
    scene.set_raster_overlay(samples, alpha=1.0)
    path = tmp_path / "scene-midgrey.png"
    scene.render_png(str(path))
    assert scene.colour_encoding == "srgb"
    assert json.loads(native._calling_thread_execution_report())["output"] == {
        "format": "png", "encoding": "srgb",
    }
    with Image.open(path) as image:
        assert image.info["srgb"] == 1
        assert image.getpixel((4, 4)) == (grey, grey, grey, 255)
        np.testing.assert_array_equal(np.asarray(image), scene.render_rgba())


@pytest.mark.offscreen
def test_terrain_spike_declares_srgb_for_terrain_and_background(tmp_path):
    from forge3d import _forge3d as native, certificate

    def to_srgb(linear):
        return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)

    background_path = tmp_path / "background.PNG"
    native.TerrainSpike(64, 64).render_png(str(background_path))
    assert json.loads(native._calling_thread_execution_report())["output"] == {
        "format": "png", "encoding": "srgb",
    }
    with Image.open(background_path) as image:
        assert image.info["srgb"] == 1
        assert image.getpixel((0, 0)) == (39, 39, 48, 255)

    spike = native.TerrainSpike(65, 65, 2)
    spike.set_camera_look_at(
        (0.0, 2.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 45.0, 0.1, 100.0,
    )
    path, receipt_path = tmp_path / "spike.png", tmp_path / "spike.json"
    spike.render_png(str(path), certificate=str(receipt_path))

    # The two-by-two grid has one plane across the central pixel: the x sine
    # cancels at the centre and both z edges have the same cosine term.
    uniforms = spike.debug_uniforms_f32()
    unlit_height = 0.25 * math.cos(1.1 * 1.5)
    u = 0.5 + unlit_height / (2 * uniforms[37])
    palette_path = Path(__file__).resolve().parents[1] / "src/colormap/assets/viridis_256x1.png"
    with Image.open(palette_path) as palette_image:
        palette = np.asarray(palette_image.convert("RGB"))[0] / 255
    lut = np.where(palette <= 0.04045, palette / 12.92, ((palette + 0.055) / 1.055) ** 2.4)
    if spike.debug_lut_format() == "Rgba8Unorm":
        lut = np.rint(lut * 255) / 255
    if os.environ.get("FORGE3D_DETERMINISTIC", "").lower() in {"1", "true", "yes", "on"}:
        albedo = lut[int(u * len(lut))]
    else:
        texel = u * len(lut) - 0.5
        left = math.floor(texel)
        albedo = lut[left] + (texel - left) * (lut[left + 1] - lut[left])
    lit = albedo * (0.5 + 0.5 * uniforms[33])
    mapped = lit / (1 + lit)
    expected = to_srgb(mapped) * 255

    assert tuple(_chunks(path.read_bytes())) == (
        b"IHDR", b"cICP", b"gAMA", b"cHRM", b"sRGB", b"IDAT", b"IEND",
    )
    with Image.open(path) as image:
        *rgb, alpha = image.getpixel((32, 32))
        # Allow the two adjacent UNORM codes around the analytical values.
        assert np.all((np.floor(expected) <= rgb) & (rgb <= np.ceil(expected)))
        assert alpha == 255
        assert image.info["srgb"] == 1
    assert read_png_colour(path).encoding == "srgb"

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["output"] == {"format": "png", "encoding": "srgb"}
    assert receipt["adapter"]["device"] and receipt["adapter"]["backend"]
    assert certificate.verify(receipt, receipt["signature"]["pubkey"])


@pytest.mark.offscreen
def test_public_mapscene_beauty_declares_midgrey_transfer(tmp_path):
    grid, heights, _ = terrain_fixture("area")
    # A texture sample of 188 in sRGB represents a linear value near 0.5.
    # The native renderer samples it as linear albedo before beauty encoding.
    grey = 188
    scene = f3d.MapScene(
        terrain=f3d.TerrainSource(data=heights, crs=grid.crs, metadata=grid.to_dict()),
        layers=[f3d.RasterOverlay(
            "grey", data=np.zeros_like(heights, dtype=np.uint8), crs=grid.crs,
            metadata=grid.to_dict(),
            style=f3d.CategoricalRasterStyle({0: (grey, grey, grey, 255)}),
        )],
        lighting=f3d.LightingPreset(settings={"unlit_albedo": True}),
        output=f3d.OutputSpec(64, 48),
        reproducibility_profile=f3d.ReproducibilityProfile(seed=7),
    )
    path = tmp_path / "beauty.png"
    scene.render(str(path))
    assert scene.last_render_backend == "gpu_terrain"
    assert scene.last_render_metadata["color_space"] == "srgb"
    assert read_png_colour(path).cicp == (1, 13, 0, 1)
    expected = round(255 * (1.055 * 0.5 ** (1 / 2.4) - 0.055))
    with Image.open(path) as independent:
        assert independent.info["srgb"] == 1
        assert independent.getpixel((32, 24)) == (expected, expected, expected, 255)


@pytest.mark.offscreen
def test_mapscene_forward_and_offline_declare_the_executed_transfer(tmp_path, monkeypatch):
    from forge3d import certificate, map_scene, offline, terrain_params

    grid, heights, _ = terrain_fixture("area")
    heights = np.zeros_like(heights)

    def scene(exposure, count):
        return f3d.MapScene(
            terrain=f3d.TerrainSource(data=heights, crs=grid.crs, metadata=grid.to_dict()),
            layers=[f3d.RasterOverlay(
                "grey", data=np.zeros_like(heights, dtype=np.uint8), crs=grid.crs,
                metadata=grid.to_dict(), style=f3d.CategoricalRasterStyle({0: (188, 188, 188, 255)}),
            )],
            lighting=f3d.LightingPreset(
                intensity=3.0, sun_direction=(0.0, 0.0, 1.0),
                settings={
                    "albedo_mode": "colormap",
                    "sun": {"color": (1.0, 1.0, 1.0)},
                    "renderer_config": {
                        "lighting": {"exposure": exposure},
                        "shadows": {"enabled": False},
                        "gi": {"modes": []},
                    },
                    "tonemap": {"operator": "exposure"},
                },
            ),
            output=f3d.OutputSpec(64, 48, samples=count),
            reproducibility_profile=f3d.ReproducibilityProfile(seed=7),
        )

    original_offline = offline.render_offline
    exposed_hdr = []

    def observe_offline(*args, **kwargs):
        result = original_offline(*args, **kwargs)
        hdr = result.hdr_frame.to_numpy_f32()
        if hdr.shape[:2] != (48, 64):
            hdr = map_scene._resize_nearest_array(hdr, (48, 64), pixel_centres=True)
        exposed_hdr.append(hdr[24, 32, :3].astype(float))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(offline, "render_offline", observe_offline)
        calibration = scene(1, 2)
        calibration.render(str(tmp_path / "calibration.png"))
        assert calibration.last_render_backend == "gpu_terrain"
        np.testing.assert_array_equal(exposed_hdr[0], np.repeat(exposed_hdr[0][0], 3))
        assert exposed_hdr[0][0] > 0

        # The exposure operator computes 1 - exp(-HDR). Target the center of
        # linear code 128 so the two transfer predictions quantize differently.
        offline_path = tmp_path / "offline.png"
        receipt_path = tmp_path / "offline.json"
        target = scene(-math.log1p(-128 / 255) / exposed_hdr[0][0], 2)
        target.render(str(offline_path), certificate=str(receipt_path))
        assert target.last_render_backend == "gpu_terrain"
        assert target.last_render_metadata["samples_used"] == 2
    linear = -np.expm1(-exposed_hdr[1])
    np.testing.assert_array_equal(np.rint(linear * 255), [128, 128, 128])
    srgb = np.rint(255 * (1.055 * linear ** (1 / 2.4) - 0.055))
    assert np.all(srgb != np.rint(255 * linear ** (1 / 2.2)))
    with Image.open(offline_path) as image:
        np.testing.assert_array_equal(image.getpixel((32, 24))[:3], srgb)
        assert image.info["srgb"] == 1
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["output"] == {"format": "png", "encoding": "srgb"}
    pubkey = receipt["signature"]["pubkey"]
    assert certificate.verify(receipt, pubkey)
    receipt["output"]["encoding"] = "linear"
    assert not certificate.verify(receipt, pubkey)

    # Invert the forward filmic operator at 0.5 to choose its exposure. The
    # gamma-one render then measures the real input to the forward transfer.
    a, b, c, d, e, f, white = 0.22, 0.30, 0.10, 0.20, 0.01, 0.30, 11.2
    white_curve = (white * (a * white + c * b) + d * e) / (white * (a * white + b) + d * f)
    q = (white_curve + e / f) / 2
    quadratic, slope, intercept = a * (1 - q), b * (c - q), d * (e - q * f)
    filmic_mid = (-slope + math.sqrt(slope**2 - 4 * quadratic * intercept)) / (2 * quadratic)
    forward = scene(filmic_mid / exposed_hdr[0][0], 1)
    plan = forward.compile_plan()
    make_params = terrain_params.make_terrain_params_config

    def linear_output(**kwargs):
        params = make_params(**kwargs)
        params.gamma = 1.0
        return params

    with monkeypatch.context() as patch:
        patch.setattr(terrain_params, "make_terrain_params_config", linear_output)
        control = map_scene._render_native_offscreen_result(forward.recipe, plan)
    middle = control.rgba[24, 32, :3].astype(int)
    assert np.all((middle == 127) | (middle == 128))
    limits = np.stack((middle - .5, middle + .5)) / 255
    expected = np.rint(255 * limits ** (1 / 2.2))
    srgb_limits = np.rint(255 * (1.055 * limits ** (1 / 2.4) - 0.055))
    assert np.all(expected[1] < srgb_limits[0])
    forward_path = tmp_path / "forward.png"
    forward.render(str(forward_path))
    assert forward.last_render_backend == "gpu_terrain"
    assert read_png_colour(forward_path).cicp == (1, 4, 0, 1)
    with Image.open(forward_path) as image:
        codes = np.array(image.getpixel((32, 24))[:3])
        assert np.all((codes >= expected[0]) & (codes <= expected[1]))
        assert ImageCms.getProfileDescription(BytesIO(image.info["icc_profile"])).strip() == "Rec.709 gamma 2.2"
        bare_pixels = np.array(image)

    # Map furniture is the final display compositor in linear-light mode.
    forward.recipe.output.compositing_mode = "linear_light"
    forward.recipe.map_furniture = f3d.MapFurnitureLayer(title="Mid-grey")
    composited_path = tmp_path / "forward-furniture.png"
    forward.render(str(composited_path))
    assert forward.last_render_backend == "gpu_terrain"
    assert forward.last_render_metadata["color_space"] == "srgb"
    assert read_png_colour(composited_path).cicp == (1, 13, 0, 1)
    with Image.open(composited_path) as image:
        assert image.info["srgb"] == 1
        np.testing.assert_array_equal(image.getpixel((32, 35)), bare_pixels[35, 32])
        assert np.any(np.asarray(image) != bare_pixels)
