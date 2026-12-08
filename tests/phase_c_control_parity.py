"""Render the pre-existing behaviour Phase C must not change, and hash it.

Run the same script under the control wheel and the candidate wheel, then
compare the two JSON digest maps: every entry must match byte for byte.

    python tests/phase_c_control_parity.py OUT_DIR

Covered: default lighting with every file AOV export (png + exr), the four
analytic sky models, a scene with no IBL path (the built-in 2x2 environment),
and the legacy no-camera GPU mesh instancing call.

EXR container bytes are not reproducible run to run even on the control (the
encoder's output varies), so each AOV export is also recorded as the digest
of the exact float32 array handed to the EXR writer (``<file>.array``) and
saved as ``.npy`` for tolerance comparison. The natively saved HDR beauty is
recorded the same way from its ``hdr_frame`` (``<file>.hdr_frame.array``).
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import forge3d as f3d  # noqa: E402
from _engine_contract_scenes import flat_recipe, ramp_hdr  # noqa: E402


def _hill():
    rows, cols = np.mgrid[:64, :64]
    return (12.0 * np.exp(-((rows - 30) ** 2 + (cols - 36) ** 2) / 160.0)).astype(np.float32)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    hdr = ramp_hdr(out / "env.hdr")
    digests: dict[str, str] = {}

    from forge3d import map_scene as _ms

    original_writer = _ms._write_exr_array

    def recording_writer(path, array, *, channel_prefix):
        values = np.ascontiguousarray(array, dtype=np.float32)
        np.save(Path(path).with_suffix(".npy"), values)
        digests[Path(path).name + ".array"] = hashlib.sha256(
            repr((values.shape, values.dtype.str)).encode() + values.tobytes()).hexdigest()
        return original_writer(path, array, channel_prefix=channel_prefix)

    _ms._write_exr_array = recording_writer

    original_finalize = _ms.MapScene._finalize_native_result

    def recording_finalize(self, target, compiled, native_result, **kwargs):
        # The HDR beauty is saved natively (hdr_frame.save); hash its pixels.
        if native_result.hdr_frame is not None:
            values = np.ascontiguousarray(native_result.hdr_frame.to_numpy_f32(), dtype=np.float32)
            digests[Path(target).name + ".hdr_frame.array"] = hashlib.sha256(
                repr((values.shape, values.dtype.str)).encode() + values.tobytes()).hexdigest()
        return original_finalize(self, target, compiled, native_result, **kwargs)

    _ms.MapScene._finalize_native_result = recording_finalize

    def render(name: str, recipe, suffix: str = ".png") -> None:
        target = out / f"{name}{suffix}"
        f3d.MapScene(recipe=recipe).render(str(target))
        for produced in sorted(out.glob(f"{name}*")):
            if produced.suffix != ".npy":
                digests[produced.name] = _digest(produced)

    base = flat_recipe(hdr_path=hdr, heights=_hill(), size=(112, 72), distance=110.0, elevation_deg=55.0,
                       azimuth_deg=135.0, aovs=("albedo", "normal", "depth"))
    render("default_lighting_aovs", base)
    exr = replace(base, output=replace(base.output, format="exr", path=None, hdr=True))
    render("hdr_exr_aovs", exr, ".exr")
    for model in ("preetham", "hosek-wilkie", "approximate", "aether"):
        render(f"sky_{model}", flat_recipe(hdr_path=hdr, sky={"enabled": True, "model": model,
                                                              "aerial_perspective": False}))
    render("sky_hosek_aerial", flat_recipe(hdr_path=hdr, sky={"enabled": True, "model": "hosek-wilkie"}))
    no_ibl = flat_recipe(hdr_path=None)
    settings = dict(no_ibl.lighting.settings)
    settings["renderer_config"] = {"shadows": {"enabled": False}}
    render("builtin_environment", replace(no_ibl, lighting=replace(no_ibl.lighting, settings=settings)))

    from forge3d.geometry import instance_mesh_gpu_render, primitive_mesh

    transforms = np.array([[0.5, 0, 0, 0.3, 0, 0.5, 0, 0.2, 0, 0, 0.5, -0.4, 0, 0, 0, 1]], dtype=np.float32)
    mesh = instance_mesh_gpu_render(primitive_mesh("sphere"), transforms, 160, 96)
    digests["legacy_mesh_no_camera.rgba"] = hashlib.sha256(np.ascontiguousarray(mesh).tobytes()).hexdigest()

    (out / "digests.json").write_text(json.dumps(digests, indent=2, sort_keys=True), encoding="utf-8")
    return digests


if __name__ == "__main__":
    result = main(Path(sys.argv[1]))
    print(json.dumps(result, indent=2, sort_keys=True))
