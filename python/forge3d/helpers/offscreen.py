# python/forge3d/helpers/offscreen.py
# Workstream I2: Offscreen + Jupyter helpers (offscreen half)
# - Headless render wrappers returning numpy RGBA
# - Deterministic PNG writer for stable hashing
# RELEVANT FILES: python/forge3d/path_tracing.py, python/forge3d/__init__.py

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, TYPE_CHECKING
import sys
import numpy as np

from .._canonical_json import canonical_json_bytes
from .._png import PngColour, _colour_chunks, save_pillow_image
from .._png import encode_png as _encode_png
from .._png import save_png as _save_png
from ..path_tracing import render_rgba as _fallback_render_rgba

from .._native import get_native_symbol

if TYPE_CHECKING:
    from PIL.Image import Image

# Keep recognizing existing objects if refresh changes the Scene class.
_ImportedNativeScene = get_native_symbol("Scene")
# Preserve the historical importable name without changing live dispatch.
_NativeScene = _ImportedNativeScene


def _is_native_scene(obj: Any) -> bool:
    """Return True if *obj* is a native (Rust/PyO3) Scene instance."""
    native_scene = get_native_symbol("Scene")
    return (
        (native_scene is not None and isinstance(obj, native_scene))
        or (_ImportedNativeScene is not None and isinstance(obj, _ImportedNativeScene))
    )


def render_offscreen_rgba(
    width: int,
    height: int,
    *,
    scene: Any | None = None,
    camera: Optional[Mapping[str, Any]] = None,
    seed: int = 1,
    frames: int = 1,
    denoiser: str = "off",
    certificate: bool | str = False,
    cache: str | None = None,
) -> np.ndarray:
    """Render an RGBA image offscreen and return a numpy array.

    When *scene* is a native ``Scene`` instance, delegates to
    ``scene.render_rgba()`` (GPU path).  The native Scene owns its
    framebuffer dimensions, so *width*/*height* are only used by the
    CPU fallback path.  A warning is emitted if the caller supplies
    explicit dimensions that will be ignored on the native path.

    Otherwise, falls back to the deterministic CPU path tracer
    (``forge3d.path_tracing.render_rgba``).
    """
    if cache is not None and _is_native_scene(scene) and int(width) > 0 and int(height) > 0:
        from .._cache_policy import report_cache_bypass

        report_cache_bypass(cache, "helpers.offscreen.render_offscreen_rgba")
    return _render_offscreen_rgba_with_colour(
        width, height, scene=scene, camera=camera, seed=seed, frames=frames,
        denoiser=denoiser, certificate=certificate, cache=cache,
    )[0]


def _render_offscreen_rgba_with_colour(
    width: int,
    height: int,
    *,
    scene: Any | None = None,
    camera: Optional[Mapping[str, Any]] = None,
    seed: int = 1,
    frames: int = 1,
    denoiser: str = "off",
    certificate: bool | str = False,
    cache: str | None = None,
) -> tuple[np.ndarray, PngColour]:
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError("width and height must be positive")

    # --- Native path: Scene.render_rgba() is an instance method. ---
    if _is_native_scene(scene):
        try:
            rgba = scene.render_rgba(certificate=certificate, cache=None)
            return rgba, getattr(scene, "colour_encoding", "gamma-2.2")
        except (RuntimeError, OSError) as exc:
            print(
                f"[forge3d] native render_rgba failed, using CPU fallback: {exc}",
                file=sys.stderr,
            )

    def render_cpu() -> np.ndarray:
        return _fallback_render_rgba(
            w,
            h,
            scene=scene,
            camera=camera,
            seed=int(seed),
            frames=int(frames),
            denoiser=str(denoiser),
            certificate=certificate,
        )

    if cache is None or certificate or (scene is not None and not isinstance(scene, Mapping)):
        return render_cpu(), "linear"

    from ..anamnesis import render_sequence

    recipe = {
        "terrain": {},
        "camera": dict(camera or {}),
        "scene": dict(scene) if isinstance(scene, Mapping) else None,
        "anamnesis_state": {"seed": int(seed), "backend": "reference-cpu"},
        "output": {
            "width": w,
            "height": h,
            "frames": int(frames),
            "denoiser": str(denoiser),
            "dtype": "uint8",
        },
    }
    result = render_sequence(
        recipe,
        frames=[0],
        cache=cache,
        render_frame=lambda _recipe, _frame: np.ascontiguousarray(render_cpu(), dtype=np.uint8).tobytes(),
        render_frame_fingerprint=b"forge3d.path_tracing.render_rgba/v1",
        render_frame_context=canonical_json_bytes(
            recipe, error_context="offscreen ANAMNESIS callback context"
        ),
        capabilities={},
    )
    return np.frombuffer(result.frame_blobs[0], dtype=np.uint8).reshape(h, w, 4).copy(), "linear"


def _png_array_for_bit_depth(rgba: np.ndarray, bit_depth: int) -> np.ndarray:
    if bit_depth not in {8, 16}:
        raise ValueError("bit_depth must be 8 or 16")
    data = rgba
    if bit_depth == 8:
        if data.dtype == np.uint8:
            return data
        if data.dtype in (np.float32, np.float64):
            return (np.clip(data, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if data.dtype == np.uint16:
            return ((data.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
        return data.astype(np.uint8)
    if data.dtype == np.uint16:
        return data
    if data.dtype == np.uint8:
        return (data.astype(np.uint16) * 257).astype(np.uint16)
    if data.dtype in (np.float32, np.float64):
        return (np.clip(data, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    return data.astype(np.uint16)


def save_png_deterministic(
    path: str | bytes | "os.PathLike[str]", rgba: np.ndarray, *,
    bit_depth: int = 8, colour: PngColour,
) -> None:
    """Save RGBA as PNG with deterministic bytes for hashing.

    Supply the producer's encoding, or use ``colour="data"`` for numeric samples.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] not in (3, 4):
        raise ValueError("rgba must be numpy array with shape (H,W,3|4)")

    arr = _png_array_for_bit_depth(rgba, int(bit_depth))
    _save_png(path, arr, colour=colour, compress_level=6)


def rgba_to_png_bytes(
    rgba: np.ndarray, *, bit_depth: int = 8, colour: PngColour,
) -> bytes:
    """Convert RGBA to deterministic PNG bytes in the supplied encoding."""
    arr = _png_array_for_bit_depth(rgba, int(bit_depth))
    return _encode_png(arr, colour=colour, compress_level=6)


def _save_rgb_png_preserving_colour(
    path: Path, image: Image, sources: Sequence[Path], *, colour_if_untagged: PngColour | None,
) -> None:
    """Save an RGB composite in the common encoding of its source PNGs."""
    save_pillow_image(image, path, colour=colour_if_untagged, sources=sources)



def save_png_with_exif(
    path: str | bytes | "os.PathLike[str]", rgba: np.ndarray,
    metadata: Optional[Mapping[str, Any]] = None, *, colour: PngColour,
) -> None:
    """Save RGBA as PNG with EXIF metadata.

    Embeds camera and exposure metadata in PNG for reproducibility and documentation.

    Args:
        path: Output path for PNG file
        rgba: RGBA array (H, W, 3|4) uint8 or float32
        metadata: Optional dict with keys:
            - camera: dict with eye, target, up, fov_deg
            - exposure: dict with mode, stops, gamma
        colour: Encoding supplied by the frame producer

    Example:
        metadata = {
            "camera": {
                "eye": [10.0, 20.0, 30.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "fov_deg": 45.0
            },
            "exposure": {
                "mode": "ACES",
                "stops": 0.0,
                "gamma": 2.2
            }
        }
        save_png_with_exif("render.png", rgba, metadata, colour="srgb")
    """
    try:
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("Pillow is required for save_png_with_exif()") from exc

    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] not in (3, 4):
        raise ValueError("rgba must be numpy array with shape (H,W,3|4)")

    data = rgba
    if data.dtype == np.uint8:
        arr = data
    elif data.dtype in (np.float32, np.float64):
        arr = (np.clip(data, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    else:
        arr = data.astype(np.uint8)

    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    img = Image.fromarray(arr, mode=mode)

    # Embed metadata as PNG text chunks (tEXt/zTXt)
    pnginfo = PngInfo()

    if metadata:
        # Camera metadata
        if "camera" in metadata:
            cam = metadata["camera"]
            if "eye" in cam:
                pnginfo.add_text("forge3d:camera:eye", str(cam["eye"]))
            if "target" in cam:
                pnginfo.add_text("forge3d:camera:target", str(cam["target"]))
            if "up" in cam:
                pnginfo.add_text("forge3d:camera:up", str(cam["up"]))
            if "fov_deg" in cam:
                pnginfo.add_text("forge3d:camera:fov_deg", str(cam["fov_deg"]))

        # Exposure metadata
        if "exposure" in metadata:
            exp = metadata["exposure"]
            if "mode" in exp:
                pnginfo.add_text("forge3d:exposure:mode", str(exp["mode"]))
            if "stops" in exp:
                pnginfo.add_text("forge3d:exposure:stops", str(exp["stops"]))
            if "gamma" in exp:
                pnginfo.add_text("forge3d:exposure:gamma", str(exp["gamma"]))

        # General metadata
        if "description" in metadata:
            pnginfo.add_text("Description", str(metadata["description"]))
        if "software" in metadata:
            pnginfo.add_text("Software", str(metadata["software"]))

    # Pillow writes the existing text chunks. Insert the same colour
    # declaration used by the in-tree encoder immediately after IHDR.
    buffer = BytesIO()
    img.save(buffer, format="PNG", pnginfo=pnginfo, optimize=False, compress_level=6)
    payload = buffer.getvalue()
    chunks = _colour_chunks(colour, 6 if mode == "RGBA" else 2)
    with open(path, "wb") as file:
        file.write(b"".join((payload[:33], *chunks, payload[33:])))
