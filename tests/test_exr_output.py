"""M2: Tests for EXR output and HDR save paths."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest


def _read_cstring(data: bytes, offset: int) -> tuple[str, int]:
    end = data.find(b"\x00", offset)
    if end < 0:
        raise ValueError("unterminated string in EXR header")
    return data[offset:end].decode("ascii"), end + 1


def _parse_channel_list(payload: bytes) -> list[str]:
    names: list[str] = []
    offset = 0
    while True:
        name, offset = _read_cstring(payload, offset)
        if name == "":
            break
        if offset + 16 > len(payload):
            raise ValueError("truncated EXR channel entry")
        offset += 16
        names.append(name)
    return names


def _parse_data_window(payload: bytes) -> tuple[int, int]:
    if len(payload) < 16:
        raise ValueError("truncated EXR dataWindow")
    min_x, min_y, max_x, max_y = struct.unpack("<iiii", payload[:16])
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    return width, height


def _read_exr_attributes(path: Path) -> dict[str, tuple[str, bytes]]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("invalid EXR header")
    magic, _version = struct.unpack("<II", data[:8])
    if magic != 20000630:
        raise ValueError("invalid EXR magic")

    offset = 8
    attributes = {}

    while True:
        name, offset = _read_cstring(data, offset)
        if name == "":
            break
        attr_type, offset = _read_cstring(data, offset)
        if offset + 4 > len(data):
            raise ValueError("truncated EXR attribute size")
        size = struct.unpack("<I", data[offset:offset + 4])[0]
        offset += 4
        if offset + size > len(data):
            raise ValueError("truncated EXR attribute payload")
        payload = data[offset:offset + size]
        offset += size

        attributes[name] = (attr_type, payload)

    return attributes


def _read_exr_header(path: Path) -> tuple[list[str], int, int]:
    attributes = _read_exr_attributes(path)
    channels = _parse_channel_list(attributes["channels"][1])
    width, height = _parse_data_window(attributes["dataWindow"][1])
    return channels, width, height


def _require_native_exr(tmp_path: Path):
    try:
        import forge3d._forge3d as native
    except Exception:
        pytest.skip("native module not available")
    if not hasattr(native, "numpy_to_exr"):
        pytest.skip("numpy_to_exr not exported")

    probe = tmp_path / "_probe.exr"
    try:
        native.numpy_to_exr(str(probe), np.zeros((1, 1, 3), dtype=np.float32), channel_prefix="beauty")
    except Exception as exc:
        if "images" in str(exc).lower() and "feature" in str(exc).lower():
            pytest.skip("native EXR writer not enabled")
        raise
    return native


def _create_test_hdr(path: str, width: int = 8, height: int = 4) -> None:
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\n")
        f.write(b"FORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {height} +X {width}\n".encode())
        for _ in range(height):
            for _ in range(width):
                f.write(bytes([128, 128, 128, 128]))


def test_numpy_to_exr_beauty_channels(tmp_path: Path) -> None:
    native = _require_native_exr(tmp_path)
    path = tmp_path / "beauty.exr"
    data = np.zeros((2, 3, 4), dtype=np.float32)
    native.numpy_to_exr(str(path), data, channel_prefix="beauty")

    channels, width, height = _read_exr_header(path)
    assert width == 3
    assert height == 2
    assert set(channels) == {"beauty.R", "beauty.G", "beauty.B", "beauty.A"}
    attributes = _read_exr_attributes(path)
    assert attributes["chromaticities"] == (
        "chromaticities", struct.pack("<8f", 0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290),
    )
    assert attributes["forge3dColourChannels"] == (
        "string", b"beauty.B=linear,beauty.G=linear,beauty.R=linear",
    )


@pytest.mark.parametrize(
    ("shape", "prefix", "expected_channels"),
    [
        ((2, 3, 3), "albedo", {"albedo.R", "albedo.G", "albedo.B"}),
        ((2, 3, 3), "normal", {"normal.X", "normal.Y", "normal.Z"}),
        ((2, 3), "depth", {"depth.Z"}),
        ((2, 3), "roughness", {"roughness"}),
        ((2, 3), "metallic", {"metallic"}),
        ((2, 3), "ao", {"ao"}),
        ((2, 3), "sun_vis", {"sun_vis"}),
        ((2, 3), "id", {"id"}),
        ((2, 3), "mask", {"mask"}),
    ],
)
def test_numpy_to_exr_channel_naming(
    tmp_path: Path,
    shape: tuple[int, ...],
    prefix: str,
    expected_channels: set[str],
) -> None:
    native = _require_native_exr(tmp_path)
    path = tmp_path / f"{prefix}.exr"
    data = np.zeros(shape, dtype=np.float32)
    native.numpy_to_exr(str(path), data, channel_prefix=prefix)

    channels, width, height = _read_exr_header(path)
    assert width == shape[1]
    assert height == shape[0]
    assert set(channels) == expected_channels
    attributes = _read_exr_attributes(path)
    assert ("chromaticities" in attributes) == (prefix == "albedo")
    assert ("forge3dColourChannels" in attributes) == (prefix == "albedo")


def test_save_aovs_without_exr_support_keeps_visibility_as_data(tmp_path, monkeypatch):
    from PIL import Image
    from forge3d import path_tracing as pt

    monkeypatch.setattr(pt, "get_native_symbol", lambda name: None)
    mask = np.array([[0, 255]], dtype=np.uint8)
    paths = pt.save_aovs(
        {"direct": np.ones((1, 2, 3), dtype=np.float32), "visibility": mask},
        basename="frame", output_dir=tmp_path,
    )
    assert set(paths) == {"visibility"}
    assert not list(tmp_path.glob("*.exr"))
    with Image.open(paths["visibility"]) as image:
        assert not image.info
        np.testing.assert_array_equal(np.asarray(image), mask)


def test_save_aovs_exr_channels(tmp_path: Path) -> None:
    _require_native_exr(tmp_path)
    import forge3d.path_tracing as pt

    aovs = pt.render_aovs(
        4,
        3,
        scene=None,
        camera=None,
        aovs=("albedo", "normal", "depth", "direct", "indirect", "emission"),
        seed=3,
        frames=1,
        use_gpu=False,
        synthetic_ok=True,
    )
    out_paths = pt.save_aovs(aovs, basename="frame0001", output_dir=str(tmp_path))

    for name in ("albedo", "direct", "indirect", "emission"):
        path = Path(out_paths[name])
        channels, width, height = _read_exr_header(path)
        assert (width, height) == (4, 3)
        assert set(channels) == {f"{name}.{channel}" for channel in "RGB"}
        attributes = _read_exr_attributes(path)
        assert attributes["chromaticities"] == (
            "chromaticities", struct.pack("<8f", 0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290),
        )
        assert attributes["forge3dColourChannels"] == (
            "string", ",".join(f"{name}.{channel}=linear" for channel in "BGR").encode(),
        )

    normal_path = Path(out_paths["normal"])
    depth_path = Path(out_paths["depth"])

    for path in (normal_path, depth_path):
        attributes = _read_exr_attributes(path)
        assert "chromaticities" not in attributes
        assert "forge3dColourChannels" not in attributes

    channels, width, height = _read_exr_header(normal_path)
    assert (width, height) == (4, 3)
    assert set(channels) == {"normal.X", "normal.Y", "normal.Z"}

    channels, width, height = _read_exr_header(depth_path)
    assert (width, height) == (4, 3)
    assert set(channels) == {"depth.Z"}


def test_terrain_aov_save_exr_channels(tmp_path: Path) -> None:
    _require_native_exr(tmp_path)

    try:
        import forge3d as f3d
        from _terrain_runtime import terrain_rendering_available
        from forge3d.terrain_params import make_terrain_params_config
    except Exception:
        pytest.skip("forge3d terrain bindings not available")

    if not terrain_rendering_available():
        pytest.skip("terrain-capable hardware-backed forge3d runtime required")

    height_y, height_x = np.mgrid[0:64, 0:64].astype(np.float32)
    heightmap = (
        np.sin(height_x / 6.0) * 16.0
        + np.cos(height_y / 9.0) * 10.0
        + height_x * 0.8
        + height_y * 0.5
        + 20.0
    ).astype(np.float32)

    session = f3d.Session(window=False)
    renderer = f3d.TerrainRenderer(session)
    material_set = f3d.MaterialSet.terrain_default()

    with tempfile.NamedTemporaryFile(suffix=".hdr", delete=False) as tmp:
        tmp.close()
        _create_test_hdr(tmp.name)
        ibl = f3d.IBL.from_hdr(tmp.name, intensity=1.0)
    Path(tmp.name).unlink()

    config = make_terrain_params_config(
        size_px=(72, 64),
        render_scale=1.25,
        terrain_span=160.0,
        msaa_samples=4,
        z_scale=1.3,
        exposure=1.0,
        domain=(0.0, 120.0),
    )
    params = f3d.TerrainRenderParams(config)

    beauty_frame, aov_frame = renderer.render_with_aov(
        material_set, ibl, params, heightmap
    )

    path = tmp_path / "terrain_multichannel.exr"
    aov_frame.save_exr(str(path), beauty_frame)

    channels, width, height = _read_exr_header(path)
    assert (width, height) == (72, 64)
    assert set(channels) == {
        "beauty.R",
        "beauty.G",
        "beauty.B",
        "beauty.A",
        "albedo.R",
        "albedo.G",
        "albedo.B",
        "normal.X",
        "normal.Y",
        "normal.Z",
        "depth.Z",
    }
