"""Compatibility checks for the built-in PNG codec without a Pillow dependency."""

import struct
import zlib

import numpy as np
import pytest

from forge3d._png import _as_png_writable_array, decode_png, encode_png


def _chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def _png(width, height, depth, kind, blocks, *, interlace=0):
    ihdr = struct.pack(">IIBBBBB", width, height, depth, kind, 0, 0, interlace)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + b"".join(_chunk(b"IDAT", block) for block in blocks)
        + _chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("channels,kind", [(1, 0), (3, 2), (4, 6)])
@pytest.mark.parametrize("depth", [8, 16])
def test_encoded_bytes_match_one_shot_zlib(channels, kind, depth):
    # Even the grayscale case crosses a stored DEFLATE block boundary.
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 2**depth, (257, 263, channels), dtype=f"uint{depth}")
    if channels == 1:
        pixels = pixels[:, :, 0]
    pixels = pixels[::-1, ::-1]
    pixels.setflags(write=False)
    samples = pixels.astype(">u2" if depth == 16 else "u1")
    raw = b"".join(b"\0" + row.tobytes() for row in samples)
    for level in range(-1, 10):
        expected = _png(263, 257, depth, kind, [zlib.compress(raw, level)])
        actual = encode_png(pixels, compress_level=level)
        assert actual == expected, level
    decoded = decode_png(actual, preserve_bit_depth=True)
    assert decoded.dtype == pixels.dtype
    assert np.array_equal(decoded[..., :channels], pixels.reshape(257, 263, channels))
    if channels != 4:
        assert np.all(decoded[..., 3] == 2**depth - 1)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_transposed_strided_channels_are_packed_by_row(dtype):
    source = np.arange(53 * 27 * 4).reshape(53, 27, 4).astype(dtype)
    view = source.swapaxes(0, 1)[::2, ::-1, ::-1]
    view.setflags(write=False)
    prepared, _, _ = _as_png_writable_array(view)
    assert np.shares_memory(prepared, source)
    expected = encode_png(np.ascontiguousarray(view))
    assert encode_png(view) == expected
    np.testing.assert_array_equal(decode_png(expected, preserve_bit_depth=True), view)


@pytest.mark.parametrize("level", [-2, 10])
def test_invalid_level_preserves_zlib_error(level):
    with pytest.raises(zlib.error):
        encode_png(np.zeros((1, 1), dtype=np.uint8), compress_level=level)


def test_interlaced_rgba16_with_split_compressed_stream():
    pixels = np.random.default_rng(91).integers(0, 65536, (9, 13, 4), dtype=np.uint16)
    raw = bytearray()
    # Adam7. Use the Up filter to check previous-row state resets at every pass.
    passes = [
        (0, 0, 8, 8), (0, 4, 8, 8), (4, 0, 8, 4), (0, 2, 4, 4),
        (2, 0, 4, 2), (0, 1, 2, 2), (1, 0, 2, 1),
    ]
    for y, x, dy, dx in passes:
        previous = 0
        for row in pixels[y::dy, x::dx]:
            current = row.astype(">u2").view(np.uint8)
            raw.append(2)
            raw.extend((current - previous).tobytes())
            previous = current
    stream = zlib.compress(raw)
    png = _png(13, 9, 16, 6, [stream[:1], stream[1:-1], stream[-1:]], interlace=1)
    assert np.array_equal(decode_png(png, preserve_bit_depth=True), pixels)
    assert np.array_equal(decode_png(png), (pixels.astype(np.uint32) * 255 + 32767) // 65535)


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"\x00\x01", "truncated"),
        (b"\x00\x01\x00\x02\x03", "trailing bytes"),
        (b"\x00\x01\x05\x02", "Unsupported PNG filter"),
    ],
)
def test_rejects_bad_scanlines(raw, reason):
    with pytest.raises(ValueError, match=reason):
        decode_png(_png(1, 2, 8, 0, [zlib.compress(raw)]))


def test_rejects_bad_crc_before_inflating():
    png = bytearray(_png(1, 1, 8, 0, [zlib.compress(b"\x00\x01")]))
    png[png.index(b"IDAT") + 4] ^= 0xFF
    with pytest.raises(ValueError, match="CRC mismatch for IDAT"):
        decode_png(bytes(png))
