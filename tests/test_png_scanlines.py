"""Sample-accurate PNG row reconstruction without an optional decoder."""
import struct
import zlib

import numpy as np
import pytest

from forge3d import _png as png


@pytest.mark.parametrize("color_type,channels", [(0, 1), (2, 3), (4, 2), (6, 4)])
@pytest.mark.parametrize("depth", [8, 16])
def test_sub_and_up_wrap_each_byte_independently(color_type, channels, depth):
    width, height = 37, 5
    stride = channels * (depth // 8)
    rng = np.random.default_rng(42)
    rows = [rng.bytes(width * stride) for _ in range(height)]
    raw = bytearray()
    for y, filter_type in enumerate((2, 1, 2, 0, 1)):
        raw.append(filter_type)
        for i, value in enumerate(rows[y]):
            predicted = 0
            if filter_type == 1 and i >= stride:
                predicted = rows[y][i - stride]
            if filter_type == 2 and y:
                predicted = rows[y - 1][i]
            raw.append((value - predicted) % 256)
    unfiltered = b"".join(b"\0" + row for row in rows)
    expected = png.decode_png(_image(width, height, unfiltered, color_type, depth), preserve_bit_depth=True)
    actual = png.decode_png(_image(width, height, bytes(raw), color_type, depth), preserve_bit_depth=True)
    np.testing.assert_array_equal(actual, expected)


def _image(width, height, raw, color_type=6, depth=8, *, interlace=0):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, interlace)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("interlace", [0, 1])
def test_unfiltered_rgba_passes_skip_only_filter_bytes(interlace):
    w, h = 17, 9
    expected = np.arange(w * h * 4, dtype=np.uint8).reshape(h, w, 4)
    passes = png._ADAM7_PASSES if interlace else ((0, 0, 1, 1),)
    raw = b"".join(
        b"\0" + row.tobytes()
        for x, y, dx, dy in passes for row in expected[y::dy, x::dx]
    )
    out = png.decode_png(_image(w, h, raw, interlace=interlace), require_rgba8=True)
    np.testing.assert_array_equal(out, expected)
    assert out.flags.c_contiguous and out.flags.writeable
    with pytest.raises(ValueError, match="truncated"):
        png.decode_png(_image(w, h, raw[:-1], interlace=interlace))
    with pytest.raises(ValueError, match="trailing"):
        png.decode_png(_image(w, h, raw + b"\0", interlace=interlace))
    with pytest.raises(ValueError, match="Unsupported PNG filter type"):
        png.decode_png(_image(w, h, b"\x05" + raw[1:], interlace=interlace))
