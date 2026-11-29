"""Generate ICC v4 profiles for Forge3D image declarations.

ICC.1 defines the profile header and matrix/TRC tags. CSS Color 4 defines
the D65 RGB spaces and transfer curves. Keep the profiles usable by ICC
decoders which do not read cICP.
"""
from pathlib import Path
import struct

import numpy as np


D65 = (0.3127, 0.3290)
D50 = np.array([0xF6D6, 0x10000, 0xD32D]) / 65536
REC709 = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
DISPLAY_P3 = ((0.68, 0.32), (0.265, 0.69), (0.15, 0.06))
BRADFORD = np.array([[0.8951, 0.2664, -0.1614],
                     [-0.7502, 1.7135, 0.0367],
                     [0.0389, -0.0685, 1.0296]])


def xyz(xy):
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def fixed(values):
    integers = [round(float(value) * 65536) for value in values]
    return struct.pack(f">{len(integers)}i", *integers)


def xyz_tag(values):
    return b"XYZ \0\0\0\0" + fixed(values)


def text_tag(value):
    encoded = value.encode("utf-16-be")
    return b"mluc\0\0\0\0" + struct.pack(">II4sII", 1, 12, b"enUS", len(encoded), 28) + encoded


def profile(description, primaries, curve, *, curve_last=False):
    d65 = xyz(D65)
    adaptation = np.linalg.solve(BRADFORD, np.diag((BRADFORD @ D50) / (BRADFORD @ d65)) @ BRADFORD)
    tags = {
        b"desc": text_tag(description),
        b"cprt": text_tag("Forge3D. See the project license."),
        b"wtpt": xyz_tag(D50),
        b"chad": b"sf32\0\0\0\0" + fixed(adaptation.ravel()),
    }
    if primaries is None:
        tags[b"kTRC"] = curve
    else:
        columns = np.column_stack([xyz(xy) for xy in primaries])
        columns = adaptation @ (columns * np.linalg.solve(columns, d65))
        for prefix, primary in zip((b"r", b"g", b"b"), columns.T):
            tags[prefix + b"XYZ"] = xyz_tag(primary)
            if not curve_last:
                tags[prefix + b"TRC"] = curve
        if curve_last:
            tags.update({channel + b"TRC": curve for channel in (b"r", b"g", b"b")})
    table = bytearray(struct.pack(">I", len(tags)))
    payload = bytearray()
    blobs = {}
    for signature, value in tags.items():
        if value not in blobs:
            blobs[value] = 128 + 4 + 12 * len(tags) + len(payload)
            payload.extend(value + b"\0" * (-len(value) % 4))
        table.extend(struct.pack(">4sII", signature, blobs[value], len(value)))
    header = bytearray(128)
    struct.pack_into(">I4xI4s4s4s6H4s", header, 0, 128 + len(table) + len(payload),
                     0x04300000, b"mntr", b"GRAY" if primaries is None else b"RGB ",
                     b"XYZ ", 2000, 1, 1, 0, 0, 0, b"acsp")
    struct.pack_into(">I", header, 64, 1)  # Relative colorimetric.
    header[68:80] = fixed(D50)
    return bytes(header + table + payload)


def main():
    output = Path(__file__).resolve().parents[1] / "python" / "forge3d" / "data" / "icc"
    output.mkdir(parents=True, exist_ok=True)
    linear = b"curv" + bytes(8)
    gamma = b"para" + bytes(8) + fixed([2.2])
    srgb = b"para\0\0\0\0\0\x04\0\0" + fixed([2.4, 1 / 1.055, .055 / 1.055, 1 / 12.92, .04045, 0, 0])
    (output / "srgb.icc").write_bytes(profile("sRGB", REC709, srgb))
    for encoding, name, primaries, curve in (
        ("linear", "Linear Rec.709", REC709, linear),
        ("gamma-2.2", "Rec.709 gamma 2.2", REC709, gamma),
        ("display-p3", "Display P3", DISPLAY_P3, srgb),
    ):
        (output / f"{encoding}.icc").write_bytes(profile(name, primaries, curve))
        (output / f"{encoding}-gray.icc").write_bytes(profile(name + " neutral gray", None, curve))
    # Keep the shared ICC type 1 curve at the end for runtime parameter updates.
    power = b"para\0\0\0\0\0\x01\0\0" + fixed([2.2, 1, 0])
    (output / "power.icc").write_bytes(profile("Rec.709 power transfer", REC709, power, curve_last=True))
    (output / "power-gray.icc").write_bytes(profile("Rec.709 power transfer neutral gray", None, power))


if __name__ == "__main__":
    main()
