from __future__ import annotations

import io
import operator
import struct
import zlib
from collections.abc import Iterable, Iterator

import numpy as np

from ._checks import reject_if as _reject_if

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)
_SAMPLES_PER_PIXEL = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _write_chunk(output: io.BytesIO, chunk_type: bytes, blocks: Iterable[bytes]) -> None:
    # Patch the length once the compressor has finished. This preserves one
    # IDAT chunk without keeping a second copy of the compressed image.
    start = output.tell()
    output.write(b"\0\0\0\0" + chunk_type)
    crc = zlib.crc32(chunk_type)
    for block in blocks:
        output.write(block)
        crc = zlib.crc32(block, crc)
    size = output.tell() - start - 8
    output.write(struct.pack(">I", crc))
    output.seek(start)
    output.write(struct.pack(">I", size))
    output.seek(0, io.SEEK_END)


def _as_png_writable_array(array: np.ndarray) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(array)
    if arr.dtype == np.uint8:
        bit_depth = 8
    elif arr.dtype == np.uint16:
        bit_depth = 16
    else:
        raise ValueError("PNG encoder requires uint8 or uint16 data")
    if arr.ndim == 2:
        return arr, 0, bit_depth
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr, 2, bit_depth
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr, 6, bit_depth
    raise ValueError(f"Unsupported array shape: {arr.shape}")


def _compress_rows(rows: np.ndarray, level: int) -> Iterator[bytes]:
    level = operator.index(level)
    dtype = rows.dtype.newbyteorder(">")
    scanlines = (b"\0" + row.astype(dtype, copy=False).tobytes() for row in rows)
    # Level zero's stored DEFLATE block boundaries depend on input chunking.
    # Keep one-shot compression there and let zlib report invalid levels as before.
    if level == 0 or not -1 <= level <= 9:
        raw = bytearray()
        for line in scanlines:
            raw.extend(line)
        yield zlib.compress(raw, level)
        return
    compressor = zlib.compressobj(level)
    for line in scanlines:
        block = compressor.compress(line)
        if block:
            yield block
    yield compressor.flush()


def encode_png(array: np.ndarray, *, compress_level: int = 6) -> bytes:
    arr, color_type, bit_depth = _as_png_writable_array(array)
    height, width = arr.shape[:2]
    # Flatten only when it is a view. For cropped, transposed or reversed
    # pixels, tobytes() packs each scanline in C order as it is consumed.
    rows = arr.reshape(height, -1) if arr.ndim == 3 and arr.flags.c_contiguous else arr
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    output = io.BytesIO()
    output.write(_PNG_SIGNATURE)
    _write_chunk(output, b"IHDR", (ihdr,))
    _write_chunk(output, b"IDAT", _compress_rows(rows, compress_level))
    _write_chunk(output, b"IEND", ())
    return output.getvalue()


def save_png(path, array: np.ndarray, *, compress_level: int = 6) -> None:
    with open(path, "wb") as fh:
        fh.write(encode_png(array, compress_level=compress_level))


def _row_byte_count(width: int, bit_depth: int, color_type: int) -> int:
    samples = _SAMPLES_PER_PIXEL[color_type]
    return (width * samples * bit_depth + 7) // 8


def _filter_bpp(bit_depth: int, color_type: int) -> int:
    samples = _SAMPLES_PER_PIXEL[color_type]
    return max(1, (samples * bit_depth + 7) // 8)


def _paeth(left: int, up: int, up_left: int) -> int:
    p = left + up - up_left
    pa = abs(p - left)
    pb = abs(p - up)
    pc = abs(p - up_left)
    if pa <= pb and pa <= pc:
        return left
    return up if pb <= pc else up_left


def _unfilter_rows(
    raw: memoryview,
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
) -> Iterator[bytes]:
    from ._native import get_native_symbol

    unfilter = get_native_symbol("_png_unfilter_row")
    row_size = _row_byte_count(width, bit_depth, color_type)
    bpp = _filter_bpp(bit_depth, color_type)
    pos = 0
    prev = bytes(row_size)

    for _ in range(height):
        _reject_if(pos >= len(raw), "PNG scanline data is truncated")
        filter_type = raw[pos]
        pos += 1
        filtered = raw[pos : pos + row_size]
        pos += row_size
        _reject_if(len(filtered) != row_size, "PNG scanline data is truncated")

        if filter_type in (3, 4) and unfilter is not None:
            # Average and Paeth depend on already decoded bytes to the left.
            prev = unfilter(bytes(filtered), prev, bpp, filter_type)
            yield prev
            continue

        row = bytearray(filtered)
        if filter_type == 1:
            # Sub is a separate modulo-256 prefix sum for each byte in a
            # pixel (including the high and low bytes of 16-bit samples).
            values = np.frombuffer(row, dtype=np.uint8).reshape(-1, bpp)
            np.add.accumulate(values, axis=0, dtype=np.uint8, out=values)
        elif filter_type == 2:
            values = np.frombuffer(row, dtype=np.uint8)
            np.add(values, np.frombuffer(prev, dtype=np.uint8), out=values)
        elif filter_type == 3:
            for i in range(row_size):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) // 2)) & 0xFF
        elif filter_type == 4:
            for i in range(row_size):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, up_left)) & 0xFF
        elif filter_type != 0:
            raise ValueError(f"Unsupported PNG filter type: {filter_type}")

        prev = bytes(row)
        yield prev

    _reject_if(pos != len(raw), "PNG scanline data has trailing bytes")


def _unpack_samples(row: bytes, width: int, bit_depth: int) -> np.ndarray:
    if bit_depth == 8:
        return np.frombuffer(row, dtype=np.uint8, count=width)
    if bit_depth == 16:
        return np.frombuffer(row, dtype=">u2", count=width).astype(np.uint16)

    data = np.frombuffer(row, dtype=np.uint8)
    if bit_depth == 1:
        return np.unpackbits(data, count=width)
    if bit_depth not in (2, 4):
        raise ValueError(f"Unsupported PNG sample depth: {bit_depth}")
    shifts = np.arange(0, 8, bit_depth, dtype=np.uint8)[::-1]
    return ((data[:, None] >> shifts) & ((1 << bit_depth) - 1)).ravel()[:width]


def _scale_to_u8(values: np.ndarray, bit_depth: int) -> np.ndarray:
    if bit_depth == 8:
        return values.astype(np.uint8, copy=False)
    if bit_depth == 16:
        scaled = (values.astype(np.uint32) * 255 + 32767) // 65535
        return scaled.astype(np.uint8)
    max_value = (1 << bit_depth) - 1
    scaled = (values.astype(np.uint16) * 255 + (max_value // 2)) // max_value
    return scaled.astype(np.uint8)


def _decode_row_to_rgba(
    row: bytes,
    width: int,
    bit_depth: int,
    color_type: int,
    palette_rgba: np.ndarray | None,
    trns: bytes | None,
) -> np.ndarray:
    if color_type == 0:
        raw = _unpack_samples(row, width, bit_depth)
        gray = _scale_to_u8(raw, bit_depth)
        rgba = np.empty((width, 4), dtype=np.uint8)
        rgba[:, :3] = gray[:, None]
        rgba[:, 3] = 255
        if trns is not None:
            transparent = int(np.frombuffer(trns, dtype=">u2", count=1)[0])
            rgba[raw == transparent, 3] = 0
        return rgba

    if color_type == 2:
        dtype = np.uint8 if bit_depth == 8 else ">u2"
        raw = np.frombuffer(row, dtype=dtype).reshape(width, 3)
        if bit_depth == 16:
            raw = raw.astype(np.uint16)
        rgb = _scale_to_u8(raw, bit_depth)
        rgba = np.empty((width, 4), dtype=np.uint8)
        rgba[:, :3] = rgb
        rgba[:, 3] = 255
        if trns is not None:
            transparent = np.frombuffer(trns, dtype=">u2", count=3).astype(raw.dtype)
            rgba[np.all(raw == transparent, axis=1), 3] = 0
        return rgba

    if color_type == 3:
        _reject_if(palette_rgba is None, "Indexed PNG is missing a PLTE chunk")
        indices = _unpack_samples(row, width, bit_depth).astype(np.uint16)
        _reject_if(np.any(indices >= palette_rgba.shape[0]), "PNG palette index is out of range")
        return palette_rgba[indices]

    if color_type == 4:
        dtype = np.uint8 if bit_depth == 8 else ">u2"
        raw = np.frombuffer(row, dtype=dtype).reshape(width, 2)
        if bit_depth == 16:
            raw = raw.astype(np.uint16)
        gray = _scale_to_u8(raw[:, 0], bit_depth)
        alpha = _scale_to_u8(raw[:, 1], bit_depth)
        rgba = np.empty((width, 4), dtype=np.uint8)
        rgba[:, :3] = gray[:, None]
        rgba[:, 3] = alpha
        return rgba

    if color_type == 6:
        dtype = np.uint8 if bit_depth == 8 else ">u2"
        raw = np.frombuffer(row, dtype=dtype).reshape(width, 4)
        if bit_depth == 16:
            raw = raw.astype(np.uint16)
        return _scale_to_u8(raw, bit_depth)

    raise ValueError(f"Unsupported PNG color type: {color_type}")


def _decode_row_rgba16(row: bytes, width: int, color_type: int, trns: bytes | None) -> np.ndarray:
    samples = _SAMPLES_PER_PIXEL[color_type]
    raw = np.frombuffer(row, dtype=">u2").reshape(width, samples)
    if color_type == 6:
        return raw.astype(np.uint16)
    rgba = np.empty((width, 4), dtype=np.uint16)
    rgba[:, :3] = raw[:, :1] if color_type in (0, 4) else raw
    if color_type == 4:
        rgba[:, 3] = raw[:, 1]
    else:
        rgba[:, 3] = 65535
        if trns is not None:
            transparent = np.frombuffer(trns, dtype=">u2", count=samples)
            rgba[np.all(raw == transparent, axis=1), 3] = 0
    return rgba


def decode_png(data: bytes, *, require_rgba8: bool = False, preserve_bit_depth: bool = False) -> np.ndarray:
    _reject_if(data[:8] != _PNG_SIGNATURE, "Not a PNG file")

    width = height = bit_depth = color_type = interlace = None
    palette_rgba = None
    trns = None
    idat: bytearray | memoryview = bytearray()
    pos = 8

    while pos < len(data):
        _reject_if(pos + 12 > len(data), "PNG chunk header is truncated")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        _reject_if(pos + 12 + length > len(data), "PNG chunk data is truncated")
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data = memoryview(data)[pos + 8 : pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        if zlib.crc32(chunk_data, zlib.crc32(chunk_type)) != crc:
            raise ValueError(f"PNG chunk CRC mismatch for {chunk_type.decode('ascii', 'replace')}")
        pos += length + 12

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if compression != 0 or filter_method != 0:
                raise ValueError("Unsupported PNG compression or filter method")
            if color_type not in _SAMPLES_PER_PIXEL:
                raise ValueError(f"Unsupported PNG color type: {color_type}")
            if interlace not in (0, 1):
                raise ValueError(f"Unsupported PNG interlace method: {interlace}")
        elif chunk_type == b"PLTE":
            palette = np.frombuffer(chunk_data, dtype=np.uint8)
            _reject_if(palette.size % 3 != 0, "Invalid PNG palette length")
            palette_rgba = np.empty((palette.size // 3, 4), dtype=np.uint8)
            palette_rgba[:, :3] = palette.reshape(-1, 3)
            palette_rgba[:, 3] = 255
        elif chunk_type == b"tRNS":
            trns = bytes(chunk_data)
            if palette_rgba is not None:
                alpha = np.frombuffer(trns, dtype=np.uint8, count=min(len(trns), palette_rgba.shape[0]))
                palette_rgba[: alpha.size, 3] = alpha
        elif chunk_type == b"IDAT":
            # Our encoder emits one IDAT. Only coalesce split streams.
            if not idat:
                idat = chunk_data
            else:
                if isinstance(idat, memoryview):
                    idat = bytearray(idat)
                idat.extend(chunk_data)
        elif chunk_type == b"IEND":
            break
        elif chunk_type[:1].isupper():
            raise ValueError(f"Unsupported PNG critical chunk: {chunk_type.decode('ascii', 'replace')}")

    if width is None or height is None or bit_depth is None or color_type is None or interlace is None:
        raise ValueError("PNG is missing an IHDR chunk")
    if require_rgba8 and (color_type != 6 or bit_depth != 8):
        raise ValueError("Expected an 8-bit RGBA PNG")

    raw = memoryview(zlib.decompress(idat))
    del idat
    keep_16bit = preserve_bit_depth and bit_depth == 16
    if keep_16bit and color_type not in (0, 2, 4, 6):
        raise ValueError("Invalid color type for a 16-bit PNG")
    output = np.empty((height, width, 4), dtype=np.uint16 if keep_16bit else np.uint8)
    passes = ((0, 0, 1, 1),) if interlace == 0 else _ADAM7_PASSES

    # Decode each possible packed byte once, including transparency. A short
    # palette must validate only the indices actually used, excluding padding.
    packed_rgba = None
    if bit_depth in (1, 2, 4) and (
        color_type == 0
        or (color_type == 3 and palette_rgba is not None and len(palette_rgba) >= 1 << bit_depth)
    ):
        packed_rgba = _decode_row_to_rgba(
            bytes(range(256)), 256 * (8 // bit_depth), bit_depth, color_type, palette_rgba, trns,
        ).reshape(256, -1, 4)

    offset = 0
    for x0, y0, dx, dy in passes:
        pass_width = 0 if width <= x0 else (width - x0 + dx - 1) // dx
        pass_height = 0 if height <= y0 else (height - y0 + dy - 1) // dy
        if pass_width == 0 or pass_height == 0:
            continue

        row_size = _row_byte_count(pass_width, bit_depth, color_type)
        scan_size = pass_height * (1 + row_size)
        if (color_type == 6 and bit_depth == 8 and offset + scan_size <= len(raw)
                and not any(raw[offset : offset + scan_size : row_size + 1])):
            # Our encoder writes unfiltered RGBA rows. Skip the filter bytes
            # and copy the samples straight into this pass of the output.
            rows_rgba = np.frombuffer(raw, dtype=np.uint8, count=scan_size, offset=offset)
            pixels = rows_rgba.reshape(pass_height, row_size + 1)[:, 1:]
            output[y0:height:dy, x0:width:dx] = pixels.reshape(pass_height, pass_width, 4)
            offset += scan_size
            continue
        rows = _unfilter_rows(raw[offset : offset + scan_size], pass_width, pass_height, bit_depth, color_type)
        offset += scan_size

        decoded = output[y0:height:dy, x0:width:dx]
        for row_index, row in enumerate(rows):
            if packed_rgba is not None:
                indices = np.frombuffer(row, dtype=np.uint8)
                pixels = np.take(packed_rgba, indices, axis=0)
                decoded[row_index] = pixels.reshape(-1, 4)[:pass_width]
                continue
            if keep_16bit:
                decoded[row_index] = _decode_row_rgba16(row, pass_width, color_type, trns)
                continue
            decoded[row_index] = _decode_row_to_rgba(
                row,
                pass_width,
                bit_depth,
                color_type,
                palette_rgba,
                trns,
            )

    _reject_if(offset != len(raw), "PNG image data has trailing bytes")
    return output


def load_png_rgba(path) -> np.ndarray:
    try:
        from PIL import Image
    except Exception:
        with open(path, "rb") as fh:
            return decode_png(fh.read())

    with Image.open(path) as img:
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        return np.array(img, dtype=np.uint8)
