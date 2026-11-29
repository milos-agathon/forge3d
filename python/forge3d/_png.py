from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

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

# Names include gamma-<number> for a power transfer, or bytes for a raw ICC profile.
PngColour = str | bytes
# PNG Third Edition uses H.273 code points, with identity matrix and full range.
_CICP = {
    "srgb": (1, 13, 0, 1),
    "linear": (1, 8, 0, 1),
    "display-p3": (12, 13, 0, 1),
    "gamma-2.2": (1, 4, 0, 1),
}
_REC709_CHROMATICITIES = (31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)


@dataclass(frozen=True)
class PngColourMetadata:
    """Colour declarations as stored in a PNG, in decoder precedence order."""

    cicp: tuple[int, int, int, int] | None = None
    icc_profile: bytes | None = None
    srgb_intent: int | None = None
    gamma: float | None = None
    chromaticities: tuple[float, ...] | None = None

    @property
    def encoding(self) -> str:
        if self.cicp is not None:
            return next((name for name, codes in _CICP.items() if codes == self.cicp), "cICP")
        if self.icc_profile is not None:
            return "icc"
        if self.srgb_intent is not None:
            return "srgb"
        return "gAMA/cHRM"


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", crc)
    )


def _as_png_writable_array(array: np.ndarray) -> tuple[np.ndarray, int, int]:
    arr = np.ascontiguousarray(array)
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


def _insert_colour_chunks(png: bytes, chunks: tuple[bytes, ...]) -> bytes:
    """Insert colour declarations immediately after the fixed-size PNG header."""
    header_end = len(_PNG_SIGNATURE) + 12 + 13
    return b"".join((png[:header_end], *chunks, png[header_end:]))


def _icc_chunk(profile: bytes) -> bytes:
    return _chunk(b"iCCP", b"ICC profile\x00\x00" + zlib.compress(profile))


@cache
def _icc_asset(colour: str, grayscale: bool) -> bytes:
    suffix = "-gray" if grayscale else ""
    path = Path(__file__).with_name("data") / "icc" / f"{colour}{suffix}.icc"
    return path.read_bytes()


@cache
def _standard_icc_chunk(colour: str, grayscale: bool) -> bytes:
    return _icc_chunk(_icc_asset(colour, grayscale))


def _round_positive(value: float) -> float:
    fraction, whole = math.modf(value)
    return whole + (fraction >= 0.5)


def _power_icc_profile(gamma: float, grayscale: bool) -> bytes:
    profile = bytearray(_icc_asset("power", grayscale))
    exponent = _round_positive(gamma * 65536)
    scale = 65536
    if exponent > 0x7FFFFFFF:
        # Beyond this gamma, every non-white 16-bit input rounds to black.
        max_sample = 65535
        gamma = min(gamma, math.log(0.5 / max_sample) / math.log1p(-1 / max_sample))
        # Approximate x**gamma by matching white and the slope at white.
        exponent = 0x7FFFFFFF
        scale = int(_round_positive(gamma * 65536**2 / exponent))
    struct.pack_into(">iii", profile, len(profile) - 12, max(1, int(exponent)), scale, 65536 - scale)
    return bytes(profile)


def _power_gamma(colour: str) -> float:
    gamma = float(colour[len("gamma-"):])
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"Invalid power transfer: {colour!r}")
    return gamma


def _rgb_icc_profile(colour: PngColour) -> bytes | None:
    if colour == "data":
        return None
    if isinstance(colour, bytes):
        return colour
    if isinstance(colour, str):
        if colour in _CICP:
            return _icc_asset(colour, False)
        if colour.startswith("gamma-"):
            return _power_icc_profile(_power_gamma(colour), False)
    raise ValueError(f"Unsupported RGB colour encoding: {colour!r}")


def _colour_chunks(colour: PngColour, color_type: int) -> tuple[bytes, ...]:
    if colour == "data":
        return ()
    if isinstance(colour, bytes):
        colour_space = b"GRAY" if color_type == 0 else b"RGB "
        if (len(colour) < 132 or colour[36:40] != b"acsp"
                or int.from_bytes(colour[:4], "big") != len(colour)
                or colour[16:20] != colour_space):
            raise ValueError("ICC profile header must match the PNG colour type and profile size")
        return (_icc_chunk(colour),)
    if isinstance(colour, str) and colour.startswith("gamma-") and colour not in _CICP:
        gamma = _power_gamma(colour)
        stored = _round_positive(100000 / gamma)
        fallback = ()
        # PNG four-byte unsigned integers are limited to 2**31 - 1.
        if 1 <= stored <= 0x7FFFFFFF:
            fallback = (
                _chunk(b"gAMA", struct.pack(">I", int(stored))),
                _chunk(b"cHRM", struct.pack(">8I", *_REC709_CHROMATICITIES)),
            )
        return (*fallback, _icc_chunk(_power_icc_profile(gamma, color_type == 0)))
    if not isinstance(colour, str) or colour not in _CICP:
        raise ValueError(f"Unsupported PNG colour encoding: {colour!r}")

    chunks = (_chunk(b"cICP", bytes(_CICP[colour])),)
    if colour in ("srgb", "gamma-2.2", "linear"):
        gamma = 100000 if colour == "linear" else 45455
        chunks += (
            _chunk(b"gAMA", struct.pack(">I", gamma)),
            _chunk(b"cHRM", struct.pack(">8I", *_REC709_CHROMATICITIES)),
        )
    if colour == "srgb":
        chunks += (_chunk(b"sRGB", b"\x01"),)  # Relative colorimetric for display swatches.
    else:
        chunks += (_standard_icc_chunk(colour, color_type == 0),)
    return chunks


def _pillow_source_colour(source) -> tuple[tuple[bytes, bytes], ...]:
    from PIL import Image

    if isinstance(source, (str, Path)):
        if Path(source).suffix.lower() == ".png":
            return _read_png_colour_chunks(source)
        with Image.open(source) as opened:
            return _pillow_source_colour(opened)
    if source.format == "PNG" and getattr(source, "filename", None):
        return _read_png_colour_chunks(source.filename)
    # JPEG/TIFF inputs and converted Pillow images can still carry ICC, gamma or intent.
    info = source.info
    values = []
    if info.get("icc_profile"):
        values.append((b"iCCP", b"ICC profile\x00\x00" + zlib.compress(info["icc_profile"])))
    if "gamma" in info:
        values.append((b"gAMA", struct.pack(">I", round(info["gamma"] * 100000))))
    if "chromaticity" in info:
        coords = (round(v * 100000) for v in info["chromaticity"])
        values.append((b"cHRM", struct.pack(">8I", *coords)))
    if "srgb" in info:
        values.append((b"sRGB", bytes([info["srgb"]])))
    return tuple(values)


def save_pillow_image(image, path, format=None, *, colour: PngColour | None, sources=(), **options) -> None:
    """Save a Pillow image, retaining PNG compression options and source colour declarations.

    The producer supplies the encoding of untagged samples. Composites can name the
    source PNGs whose colour space they share. Other formats use Pillow unchanged.
    """
    if (format or Path(path).suffix.lstrip(".")).upper() != "PNG":
        image.save(path, format=format, **options)
        return
    from io import BytesIO

    chunks = None
    for source in sources:
        declaration = _pillow_source_colour(source)
        if chunks is not None and _decode_png_colour_chunks(chunks) != _decode_png_colour_chunks(declaration):
            raise ValueError("Cannot preserve colour in a composite with different source declarations")
        chunks = declaration

    color_type = 0 if image.mode in ("1", "L", "LA", "I", "I;16") else 2
    supplied_profile = options.pop("icc_profile", image.info.get("icc_profile"))
    if colour == "data":
        encoded_chunks = ()
    elif chunks:
        metadata = _decode_png_colour_chunks(chunks)
        if metadata.icc_profile is not None:
            _colour_chunks(metadata.icc_profile, color_type)
        encoded_chunks = tuple(_chunk(kind, payload) for kind, payload in chunks)
        if metadata.icc_profile is None and metadata.srgb_intent is None:
            if metadata.cicp is not None:
                transfer = metadata.encoding
            else:
                primaries = dict(chunks).get(b"cHRM")
                if primaries not in (None, struct.pack(">8I", *_REC709_CHROMATICITIES)):
                    raise ValueError("A source with custom PNG primaries needs a matching ICC profile")
                if metadata.gamma is not None:
                    if metadata.gamma <= 0:
                        raise ValueError("Source PNG gamma must be positive")
                    transfer = f"gamma-{1 / metadata.gamma}"
                else:
                    transfer = colour
            # Keep the source declaration and add its independently readable equivalent.
            extra = _colour_chunks(transfer, color_type)
            encoded_chunks += tuple(chunk for chunk in extra if chunk[4:8] in (b"iCCP", b"sRGB"))
    else:
        # Pillow carries an embedded ICC profile through conversions and crops.
        fallback = supplied_profile or colour
        if fallback is None:
            raise ValueError("The source PNG has no colour declaration")
        encoded_chunks = _colour_chunks(fallback, color_type)
    output = BytesIO()
    image.save(output, format="PNG", icc_profile=None, **options)
    payload = _insert_colour_chunks(output.getvalue(), encoded_chunks)
    if hasattr(path, "write"):
        path.write(payload)
    else:
        Path(path).write_bytes(payload)


def encode_png(array: np.ndarray, *, colour: PngColour, compress_level: int = 6) -> bytes:
    """Encode samples as supplied. Use 'data' for non-colour samples."""
    arr, color_type, bit_depth = _as_png_writable_array(array)
    colour_chunks = _colour_chunks(colour, color_type)
    height, width = arr.shape[:2]
    raw = bytearray()
    if arr.ndim == 2:
        for row in arr:
            raw.append(0)
            raw.extend(row.astype(">u2", copy=False).tobytes() if bit_depth == 16 else row.tobytes())
    else:
        flat = arr.reshape(height, -1)
        for row in flat:
            raw.append(0)
            raw.extend(row.astype(">u2", copy=False).tobytes() if bit_depth == 16 else row.tobytes())

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return b"".join(
        (
            _PNG_SIGNATURE,
            _chunk(b"IHDR", ihdr),
            *colour_chunks,
            _chunk(b"IDAT", zlib.compress(bytes(raw), level=compress_level)),
            _chunk(b"IEND", b""),
        )
    )


def save_png(path, array: np.ndarray, *, colour: PngColour, compress_level: int = 6) -> None:
    data = encode_png(array, colour=colour, compress_level=compress_level)
    with open(path, "wb") as fh:
        fh.write(data)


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
    if pb <= pc:
        return up
    return up_left


def _unfilter_rows(
    raw: bytes,
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
) -> list[bytes]:
    row_size = _row_byte_count(width, bit_depth, color_type)
    bpp = _filter_bpp(bit_depth, color_type)
    rows: list[bytes] = []
    pos = 0
    prev = bytearray(row_size)

    for _ in range(height):
        if pos >= len(raw):
            raise ValueError("PNG scanline data is truncated")
        filter_type = raw[pos]
        pos += 1
        row = bytearray(raw[pos : pos + row_size])
        pos += row_size
        if len(row) != row_size:
            raise ValueError("PNG scanline data is truncated")

        if filter_type == 1:
            for i in range(row_size):
                row[i] = (row[i] + (row[i - bpp] if i >= bpp else 0)) & 0xFF
        elif filter_type == 2:
            for i in range(row_size):
                row[i] = (row[i] + prev[i]) & 0xFF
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

        rows.append(bytes(row))
        prev = row

    if pos != len(raw):
        raise ValueError("PNG scanline data has trailing bytes")
    return rows


def _unpack_samples(row: bytes, width: int, bit_depth: int) -> np.ndarray:
    if bit_depth == 8:
        return np.frombuffer(row, dtype=np.uint8, count=width)
    if bit_depth == 16:
        return np.frombuffer(row, dtype=">u2", count=width).astype(np.uint16)

    mask = (1 << bit_depth) - 1
    shift_reset = 8 - bit_depth
    shift = shift_reset
    byte_index = 0
    values = np.empty(width, dtype=np.uint8)
    for i in range(width):
        values[i] = (row[byte_index] >> shift) & mask
        if shift == 0:
            byte_index += 1
            shift = shift_reset
        else:
            shift -= bit_depth
    return values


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
        if palette_rgba is None:
            raise ValueError("Indexed PNG is missing a PLTE chunk")
        indices = _unpack_samples(row, width, bit_depth).astype(np.uint16)
        if np.any(indices >= palette_rgba.shape[0]):
            raise ValueError("PNG palette index is out of range")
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


def _png_chunks(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    if data[:8] != _PNG_SIGNATURE:
        raise ValueError("Not a PNG file")

    pos = 8
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("PNG chunk header is truncated")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        if pos + 12 + length > len(data):
            raise ValueError("PNG chunk data is truncated")
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        if zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF != crc:
            raise ValueError(f"PNG chunk CRC mismatch for {chunk_type.decode('ascii', 'replace')}")
        pos += length + 12
        yield chunk_type, chunk_data
        if chunk_type == b"IEND":
            break


def _png_colour_chunks(data: bytes) -> tuple[tuple[bytes, bytes], ...]:
    chunks = []
    for kind, payload in _png_chunks(data):
        if kind == b"IDAT":
            break
        if kind in {b"cICP", b"iCCP", b"sRGB", b"gAMA", b"cHRM"}:
            chunks.append((kind, payload))
    return tuple(chunks)


def _read_png_colour_chunks(path) -> tuple[tuple[bytes, bytes], ...]:
    with open(path, "rb") as stream:
        return _png_colour_chunks(stream.read())


def _decode_png_colour_chunks(chunks: tuple[tuple[bytes, bytes], ...]) -> PngColourMetadata | None:
    metadata = {}
    for kind, payload in chunks:
        if kind == b"cICP":
            metadata["cicp"] = struct.unpack("4B", payload)
        elif kind == b"iCCP":
            _, sep, profile = payload.partition(b"\x00")
            if not sep or profile[:1] != b"\x00":
                raise ValueError("Invalid PNG ICC profile header")
            metadata["icc_profile"] = zlib.decompress(profile[1:])
        elif kind == b"sRGB":
            metadata["srgb_intent"], = struct.unpack("B", payload)
        elif kind == b"gAMA":
            metadata["gamma"] = struct.unpack(">I", payload)[0] / 100000
        elif kind == b"cHRM":
            metadata["chromaticities"] = tuple(v / 100000 for v in struct.unpack(">8I", payload))
    return PngColourMetadata(**metadata) if metadata else None


def read_png_colour(path) -> PngColourMetadata | None:
    """Read colour declarations without decoding or converting pixel samples."""
    return _decode_png_colour_chunks(_read_png_colour_chunks(path))


def decode_png(data: bytes, *, require_rgba8: bool = False, preserve_bit_depth: bool = False) -> np.ndarray:
    width = height = bit_depth = color_type = interlace = None
    palette_rgba = None
    trns = None
    idat = bytearray()

    for chunk_type, chunk_data in _png_chunks(data):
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
            if palette.size % 3 != 0:
                raise ValueError("Invalid PNG palette length")
            palette_rgba = np.empty((palette.size // 3, 4), dtype=np.uint8)
            palette_rgba[:, :3] = palette.reshape(-1, 3)
            palette_rgba[:, 3] = 255
        elif chunk_type == b"tRNS":
            trns = bytes(chunk_data)
            if palette_rgba is not None:
                alpha = np.frombuffer(trns, dtype=np.uint8, count=min(len(trns), palette_rgba.shape[0]))
                palette_rgba[: alpha.size, 3] = alpha
        elif chunk_type == b"IDAT":
            idat.extend(chunk_data)
        elif chunk_type == b"IEND":
            break
        elif chunk_type[:1].isupper():
            raise ValueError(f"Unsupported PNG critical chunk: {chunk_type.decode('ascii', 'replace')}")

    if width is None or height is None or bit_depth is None or color_type is None or interlace is None:
        raise ValueError("PNG is missing an IHDR chunk")
    if require_rgba8 and (color_type != 6 or bit_depth != 8):
        raise ValueError("Expected an 8-bit RGBA PNG")

    raw = zlib.decompress(bytes(idat))
    keep_16bit = preserve_bit_depth and bit_depth == 16
    if keep_16bit and color_type not in (0, 2, 4, 6):
        raise ValueError("Invalid color type for a 16-bit PNG")
    output = np.empty((height, width, 4), dtype=np.uint16 if keep_16bit else np.uint8)
    passes = ((0, 0, 1, 1),) if interlace == 0 else _ADAM7_PASSES

    offset = 0
    for x0, y0, dx, dy in passes:
        pass_width = 0 if width <= x0 else (width - x0 + dx - 1) // dx
        pass_height = 0 if height <= y0 else (height - y0 + dy - 1) // dy
        if pass_width == 0 or pass_height == 0:
            continue

        row_size = _row_byte_count(pass_width, bit_depth, color_type)
        scan_size = pass_height * (1 + row_size)
        rows = _unfilter_rows(raw[offset : offset + scan_size], pass_width, pass_height, bit_depth, color_type)
        offset += scan_size

        decoded = np.empty((pass_height, pass_width, 4), dtype=output.dtype)
        for row_index, row in enumerate(rows):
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
        output[y0:height:dy, x0:width:dx] = decoded

    if offset != len(raw):
        raise ValueError("PNG image data has trailing bytes")
    return output


def load_png_rgba(
    path, *, return_colour: bool = False,
) -> np.ndarray | tuple[np.ndarray, PngColourMetadata | None]:
    if return_colour:
        from io import BytesIO

        if hasattr(path, "read"):
            data = path.read()
        else:
            with open(path, "rb") as stream:
                data = stream.read()
        declaration = _decode_png_colour_chunks(_png_colour_chunks(data))
        return load_png_rgba(BytesIO(data)), declaration
    try:
        from PIL import Image
    except Exception:
        if hasattr(path, "read"):
            return decode_png(path.read())
        with open(path, "rb") as fh:
            return decode_png(fh.read())

    with Image.open(path) as img:
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        return np.array(img, dtype=np.uint8)
