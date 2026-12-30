"""C03: `forge3d.io.write_hdr` writes deterministic Radiance RGBE files.

The decoder in this file is written from the Radiance format description
(header lines, a ``-Y H +X W`` resolution line, then flat RGBE quads decoded
as ``mantissa * 2**(exponent - 136)``). It shares no code with the writer.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forge3d.io import RADIANCE_HEADER, rgbe_quantization_step, write_hdr

CANONICAL_2X2 = (
    b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n"
    + bytes([180, 190, 205, 128]) * 4
)


def _independent_read(data: bytes) -> np.ndarray:
    """Decode a flat (non-RLE) Radiance file into float64 RGB."""
    lines = data.split(b"\n")
    assert lines[0] == b"#?RADIANCE", lines[0]
    index = 1
    while lines[index] != b"":
        index += 1
    resolution = lines[index + 1].split()
    assert resolution[0] == b"-Y" and resolution[2] == b"+X", resolution
    height, width = int(resolution[1]), int(resolution[3])
    offset = sum(len(line) + 1 for line in lines[: index + 2])
    quads = np.frombuffer(data[offset:], dtype=np.uint8)
    assert quads.size == height * width * 4, (quads.size, height, width)
    quads = quads.reshape(height, width, 4).astype(np.float64)
    scale = np.where(quads[..., 3] > 0, np.exp2(quads[..., 3] - 136.0), 0.0)
    return quads[..., :3] * scale[..., None]


def test_the_2x2_fixture_is_byte_exact(tmp_path):
    path = tmp_path / "fixture.hdr"
    pixel = np.array([180, 190, 205], dtype=np.float32) / 256.0
    write_hdr(path, np.broadcast_to(pixel, (2, 2, 3)))
    assert path.read_bytes() == CANONICAL_2X2


def test_the_header_constant_is_the_documented_one():
    assert RADIANCE_HEADER == b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n"


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_round_trip_through_an_independent_reader_is_within_one_rgbe_step(tmp_path, dtype):
    rng = np.random.default_rng(1234)
    # An HDR ramp over many octaves, black pixels and a saturated sun.
    image = (rng.random((7, 11, 3)) * np.exp2(rng.integers(-12, 12, (7, 11, 1)))).astype(dtype)
    image[0, 0] = 0.0
    image[1, 2] = (0.0, 0.0, 0.0)
    image[3, 4] = (0.0, 40000.0 if dtype != np.float16 else 4000.0, 0.0)
    path = tmp_path / "ramp.hdr"
    write_hdr(path, image)
    decoded = _independent_read(path.read_bytes())
    source = image.astype(np.float64)
    step = rgbe_quantization_step(source)[..., None]
    assert decoded.shape == source.shape
    assert np.all(decoded <= source), "truncating RGBE never decodes above the input"
    assert np.all(source - decoded < step), np.max((source - decoded) / step)
    assert np.all(decoded[0, 0] == 0.0) and np.all(decoded[1, 2] == 0.0)


def test_identical_input_writes_identical_bytes(tmp_path):
    image = np.linspace(0.0, 3.0, 5 * 4 * 3, dtype=np.float32).reshape(5, 4, 3)
    first, second = tmp_path / "a.hdr", tmp_path / "b.hdr"
    write_hdr(first, image)
    write_hdr(second, image.copy())
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes().startswith(RADIANCE_HEADER + b"-Y 5 +X 4\n")


def test_integer_radiance_is_accepted(tmp_path):
    path = tmp_path / "int.hdr"
    write_hdr(path, np.ones((1, 1, 3), dtype=np.int32))
    np.testing.assert_array_equal(_independent_read(path.read_bytes()), np.ones((1, 1, 3)))


def test_strided_input_keeps_row_order_across_strips(tmp_path):
    # The first channel fixes the shared exponent at zero. Vary the other
    # channels along each axis to catch any reordering at strip boundaries.
    quads = np.empty((257, 259, 4), dtype=np.uint8)
    quads[..., 0] = 192
    quads[..., 1] = np.arange(257)[:, None] % 256
    quads[..., 2] = np.arange(259) % 256
    quads[..., 3] = 128
    image = quads[..., :3].astype(np.float32) / 256
    path = tmp_path / "strided.hdr"
    write_hdr(path, image[::-1, ::-1])
    assert path.read_bytes() == RADIANCE_HEADER + b"-Y 257 +X 259\n" + quads[::-1, ::-1].tobytes()


def test_invalid_final_strip_is_checked_before_opening_a_file(tmp_path):
    image = np.zeros((257, 256, 3), dtype=np.float32)
    image[0, 0, 0] = -1
    image[-1, -1, -1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        write_hdr(tmp_path / "missing" / "bad.hdr", image)


def test_late_encoding_failure_cleans_up_partial_file(tmp_path, monkeypatch):
    from forge3d import io

    destination = tmp_path / "keep.hdr"
    destination.write_bytes(b"sentinel")
    encode = io._encode_rgbe
    calls = 0

    def fail_second(strip):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return encode(strip)

    monkeypatch.setattr(io, "_encode_rgbe", fail_second)
    with pytest.raises(RuntimeError, match="interrupted"):
        write_hdr(destination, np.zeros((257, 256, 3), dtype=np.float32))
    assert destination.read_bytes() == b"sentinel"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.zeros((2, 2)), "shape"),
        (np.zeros((2, 2, 4)), "shape"),
        (np.zeros((2, 2, 3, 1)), "shape"),
        (np.zeros((0, 2, 3)), "1x1"),
        (np.zeros((2, 0, 3)), "1x1"),
        (np.full((2, 2, 3), np.nan), "finite"),
        (np.full((2, 2, 3), np.inf), "finite"),
        (np.full((2, 2, 3), -1.0), "non-negative"),
        (np.full((1, 1, 3), 2.0 ** 128), "2\\*\\*127"),
        (np.zeros((2, 2, 3), dtype=bool), "real numbers"),
        (np.zeros((2, 2, 3), dtype=np.complex64), "real numbers"),
        (np.array([[["a", "b", "c"]]]), "real numbers"),
    ],
)
def test_invalid_input_never_touches_the_destination(tmp_path, bad, message):
    destination = tmp_path / "keep.hdr"
    destination.write_bytes(b"sentinel")
    with pytest.raises(ValueError, match=message):
        write_hdr(destination, bad)
    assert destination.read_bytes() == b"sentinel"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.hdr"], "no temporary file may remain"


def test_invalid_input_creates_no_file(tmp_path):
    with pytest.raises(ValueError):
        write_hdr(tmp_path / "absent.hdr", np.full((1, 1, 3), np.nan))
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_leaves_the_destination_and_no_temporary(tmp_path, monkeypatch):
    destination = tmp_path / "keep.hdr"
    destination.write_bytes(b"sentinel")

    def refuse(*_args, **_kwargs):
        raise OSError("replace refused")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="replace refused"):
        write_hdr(destination, np.zeros((1, 1, 3)))
    assert destination.read_bytes() == b"sentinel"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.hdr"]


def test_an_existing_destination_is_replaced(tmp_path):
    destination = tmp_path / "env.hdr"
    destination.write_bytes(b"old contents that are longer than the new file" * 10)
    pixel = np.array([180, 190, 205], dtype=np.float32) / 256.0
    write_hdr(str(destination), np.broadcast_to(pixel, (2, 2, 3)))
    assert destination.read_bytes() == CANONICAL_2X2


def test_mapscene_minimal_environment_uses_the_shared_writer(tmp_path):
    from forge3d import map_scene

    path = tmp_path / "minimal.hdr"
    map_scene._write_minimal_hdr(path)
    assert path.read_bytes() == CANONICAL_2X2


@pytest.mark.skipif(
    os.environ.get("FORGE3D_TEST_INSTALLED_WHEEL") != "1",
    reason="clean-interpreter import is only meaningful against an installed wheel",
)
def test_installed_wheel_writes_the_fixture_from_a_clean_interpreter(tmp_path):
    # -I: no PYTHONPATH, no user site, no script directory on sys.path, so
    # this can only import the installed package. Run from an empty folder.
    script = (
        "import sys, numpy as np, forge3d, forge3d.io as io;"
        "io.write_hdr(sys.argv[1], np.broadcast_to("
        "np.array([180, 190, 205], dtype=np.float32) / 256.0, (2, 2, 3)));"
        "print(forge3d.__file__)"
    )
    target = tmp_path / "clean.hdr"
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    source_tree = Path(__file__).resolve().parents[1] / "python"
    assert source_tree not in Path(result.stdout.strip()).resolve().parents
    assert target.read_bytes() == CANONICAL_2X2
