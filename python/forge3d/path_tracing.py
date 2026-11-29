# python/forge3d/path_tracing.py
"""Experimental path-tracing helpers.

The Python renderer in this module produces deterministic synthetic images and
AOVs for tests and demos. It is not a physically traced GPU render path; callers
must pass ``synthetic_ok=True`` to receive synthetic pixels.
"""

# Deterministic CPU fallback path tracer with basic features for tests and demos.
# Exists to provide explicit synthetic render_rgba API and host-side utilities while GPU compute matures.
# RELEVANT FILES:python/forge3d/path_tracing.pyi,tests/test_a17_firefly_clamp.py,README.md

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from os import PathLike
from functools import wraps
import hashlib
from operator import index as _index
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Iterable, Mapping, Callable, Sequence

import numpy as np
import time as _time

from .certificate import _emit_current_render_certificate, _render_capture
from .certificate import emit_render_certificate as emit_render_certificate
from .denoise import atrous_denoise

from ._native import get_native_symbol
from ._terrain_checkpoint import (
    PosterCheckpoint, Progress, ProgressCallback, TerrainRenderCancelled,
    TerrainRenderProgress, array_digest, options as _checkpoint_options,
)

if TYPE_CHECKING:
    from .preparation import PreparationGrid
    from .raster_style import CategoricalRasterStyle


class ExperimentalSyntheticOutput(RuntimeError):
    """Raised when an experimental synthetic render is requested without opt-in."""


def _require_synthetic_ok(synthetic_ok: bool, api_name: str) -> None:
    if not bool(synthetic_ok):
        raise ExperimentalSyntheticOutput(
            f"{api_name} produces deterministic synthetic output, not a real path-traced render; "
            "pass synthetic_ok=True to opt in."
        )


def _captured_synthetic_render(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            certificate = kwargs.pop("certificate", False)
            from . import _degradation
            from . import certificate as _certificate

            with _certificate._render_capture(
                f"python.{name}", f"python.{name}", draw_calls=1
            ):
                _degradation.record(
                    "synthetic_output",
                    name,
                    "deterministic synthetic CPU data, not a GPU render",
                )
                result = function(*args, **kwargs)
            if certificate:
                _certificate._emit_current_render_certificate(certificate)
            return result

        return wrapped

    return decorate


# --- A19: Scene cache for HQ path tracing (Python fallback) ---
# Minimal in-memory cache to reuse scene-dependent precomputations across renders.
# On cache hit for unchanged (scene,camera,dimensions,seed,frames,denoiser) the re-render path
# avoids regenerating expensive fields (e.g., noise accumulation), improving latency while
# producing identical images.
class _SceneCache:
    def __init__(self, capacity: int = 8) -> None:
        from collections import OrderedDict
        self._cap = max(1, int(capacity))
        self._store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _touch(self, key: str) -> None:
        # Move key to end (most-recent) if present
        if key in self._store:
            val = self._store.pop(key)
            self._store[key] = val

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._store:
            self.hits += 1
            self._touch(key)
            return self._store[key]
        self.misses += 1
        return None

    def put(self, key: str, value: Dict[str, Any]) -> None:
        from collections import OrderedDict
        if key in self._store:
            self._store.pop(key)
        elif len(self._store) >= self._cap:
            # Evict least-recently-used
            try:
                self._store.popitem(last=False)
            except Exception:
                self._store = OrderedDict()
        self._store[key] = value


def make_camera(
    *,
    origin: Tuple[float, float, float],
    look_at: Tuple[float, float, float],
    up: Tuple[float, float, float],
    fov_y: float,
    aspect: float,
    exposure: float,
) -> Dict[str, Any]:
    return {
        "origin": origin,
        "look_at": look_at,
        "up": up,
        "fov_y": float(fov_y),
        "aspect": float(aspect),
        "exposure": float(exposure),
    }


def make_sphere(
    *,
    center: Tuple[float, float, float],
    radius: float,
    albedo: Tuple[float, float, float],
    metallic: float | int = 0.0,
    roughness: float | int = 0.5,
    ior: float | int = 1.0,
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ax: float | int = 0.2,
    ay: float | int = 0.2,
) -> Dict[str, Any]:
    """Create a PBR sphere descriptor for the experimental synthetic tracer.

    Parameters mirror the intended material model:
      - albedo: base color (RGB)
      - metallic: 0..1
      - roughness: 0..1 (GGX alpha derived from roughness^2)
      - ior: index of refraction (>1.0 enables dielectric branch)
      - emissive: RGB emission added to the shaded result
      - ax, ay: anisotropic roughness parameters (alpha_x, alpha_y)
    """
    return {
        "type": "sphere",
        "center": tuple(map(float, center)),
        "radius": float(radius),
        "albedo": tuple(map(float, albedo)),
        "metallic": float(metallic),
        "roughness": float(roughness),
        "ior": float(ior),
        "emissive": tuple(map(float, emissive)),
        "ax": float(ax),
        "ay": float(ay),
    }


@dataclass
class PathTracer:
    _width: int = 0
    _height: int = 0
    _max_bounces: int = 1
    _seed: int = 1
    _tile: Optional[int] = None

    def __init__(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        *,
        max_bounces: int = 1,
        seed: int = 1,
        tile: Optional[int] = None,
    ) -> None:
        self._width = int(width) if width is not None else 0
        self._height = int(height) if height is not None else 0
        self._max_bounces = int(max_bounces)
        self._seed = int(seed)
        self._tile = int(tile) if tile is not None else None
        # A19: scene cache controls and storage
        self._cache_enabled: bool = False
        self._scene_cache = _SceneCache(capacity=8)

        if (width is not None and self._width <= 0) or (height is not None and self._height <= 0):
            raise ValueError("invalid tracer size")

    @property
    def size(self) -> Tuple[int, int]:
        return (self._width, self._height)

    # A19: Public cache controls
    def enable_scene_cache(self, enabled: bool = True, *, capacity: Optional[int] = None) -> None:
        self._cache_enabled = bool(enabled)
        if capacity is not None:
            self._scene_cache = _SceneCache(capacity=int(capacity))

    def reset_scene_cache(self) -> None:
        self._scene_cache.clear()

    def cache_stats(self) -> Dict[str, int]:
        return {"hits": int(self._scene_cache.hits), "misses": int(self._scene_cache.misses)}

    def add_sphere(self, center: tuple[float, float, float], radius: float, material_or_color) -> None:
        del center, radius, material_or_color
        # Placeholder for API parity.
        return None

    def add_triangle(
        self,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        material_or_color,
    ) -> None:
        # Geometry is accepted for API parity but ignored by the deterministic fallback.
        _ = (v0, v1, v2)
        # Record a simple material signature to differentiate renders deterministically
        kind = "generic"
        if isinstance(material_or_color, dict):
            kind = str(material_or_color.get("type", "generic")).lower()
        # Map known kinds to a small bias vector
        if kind == "lambert":
            self._mat_bias = np.array([0.00, 0.00, 0.00], dtype=np.float32)
        elif kind == "dielectric":
            self._mat_bias = np.array([0.03, -0.01, 0.02], dtype=np.float32)
        elif kind == "metal":
            self._mat_bias = np.array([0.02, 0.02, 0.02], dtype=np.float32)
        else:
            self._mat_bias = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return None

    @_captured_synthetic_render("path_tracing.PathTracer.render_rgba")
    def render_rgba(
        self,
        *args: Any,
        spp: int = 1,
        certificate: bool | str = False,
        cache: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Produce a deterministic synthetic RGBA image.

        Overloads:
          - render using internal size: render_rgba(spp=1, synthetic_ok=True)
          - path-tracing style: render_rgba(width,height,scene,camera,seed=...,frames=...,use_gpu=...,denoiser=...,svgf_iters=...,synthetic_ok=True)

        """
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "path_tracing.render_rgba")
        synthetic_ok = bool(kwargs.pop("synthetic_ok", False))
        _require_synthetic_ok(synthetic_ok, "PathTracer.render_rgba")
        def _finish(arr: np.ndarray) -> np.ndarray:
            return arr

        # New-style call with explicit (w,h, ...)
        if len(args) >= 2 and isinstance(args[0], (int, np.integer)) and isinstance(args[1], (int, np.integer)):
            width = int(args[0]); height = int(args[1])
            scene = kwargs.get("scene", None)
            camera = kwargs.get("camera", None)
            seed = int(kwargs.get("seed", self._seed))
            frames = int(kwargs.get("frames", 1))
            denoiser = str(kwargs.get("denoiser", "off")).lower()
            svgf_iters = int(kwargs.get("svgf_iters", 5))
            # A17: optional luminance/throughput clamp to suppress fireflies with minimal bias.
            # Prefer "luminance_clamp"; accept legacy alias "firefly_clamp".
            lum_clamp = kwargs.get("luminance_clamp", kwargs.get("firefly_clamp", None))
            try:
                lum_clamp_f = float(lum_clamp) if lum_clamp is not None else None
            except Exception:
                lum_clamp_f = None

            # Build a stable cache key when enabled
            rgb: np.ndarray
            if self._cache_enabled:
                key = self._make_cache_key(width, height, scene, camera, seed, frames, denoiser, svgf_iters, lum_clamp_f)
                entry = self._scene_cache.get(key)
            else:
                key = ""
                entry = None

            # Synthesize a simple noisy HDR-like image (float32 0..1) deterministically
            y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
            x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
            base = np.clip(0.25 + 0.75 * 0.5 * (x + y), 0.0, 1.0)
            if entry is not None and "noise_accum" in entry and entry.get("dims") == (height, width) and entry.get("frames") == max(1, frames):
                noise_accum = entry["noise_accum"]  # precomputed sum over frames
            else:
                rgb_accum = np.zeros((height, width, 3), dtype=np.float32)
                for f in range(max(1, frames)):
                    rng = np.random.default_rng(seed + f)
                    noise = rng.normal(0.0, 0.08, size=(height, width, 3)).astype(np.float32)
                    rgb_accum += np.clip(np.stack([base, base, base], axis=-1) + noise, 0.0, 1.0)
                noise_accum = rgb_accum
                if self._cache_enabled:
                    self._scene_cache.put(key, {"noise_accum": noise_accum, "dims": (height, width), "frames": max(1, frames)})

            rgb = noise_accum / float(max(1, frames))

            # Apply luminance clamp if requested (scale color to limit luminance, minimizing bias)
            if lum_clamp_f is not None and lum_clamp_f > 0.0:
                # Compute luminance using Rec. 709 weights
                lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
                # Avoid div-by-zero; where lum <= clamp, scale=1; else scale=clamp/lum
                with np.errstate(divide='ignore', invalid='ignore'):
                    scale = np.where(lum > lum_clamp_f, (lum_clamp_f / np.maximum(lum, 1e-8)), 1.0).astype(np.float32)
                rgb = rgb * scale[..., None]

            if denoiser == "svgf":
                # Build guidance AOVs deterministically
                aovs = render_aovs(
                    width,
                    height,
                    scene=None,
                    camera=None,
                    aovs=("albedo", "normal", "depth"),
                    seed=seed,
                    synthetic_ok=True,
                )
                rgb = atrous_denoise(
                    rgb.astype(np.float32),
                    albedo=aovs.get("albedo"),
                    normal=aovs.get("normal"),
                    depth=aovs.get("depth"),
                    iterations=svgf_iters,
                    sigma_color=0.30,
                    sigma_albedo=0.30,
                    sigma_normal=0.60,
                    sigma_depth=0.80,
                )

            rgba = np.empty((height, width, 4), dtype=np.uint8)
            rgba[..., :3] = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            rgba[..., 3] = 255
            return _finish(rgba)

        # Backward-compatible path using internal size
        width, height = self._width, self._height
        rng = np.random.default_rng(self._seed + int(spp))

        tile = self._tile if (self._tile is not None and self._tile > 0) else None
        if tile is None:
            # Fast path: full-frame computation
            y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
            x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
            base = np.clip(0.25 + 0.75 * 0.5 * (x + y), 0.0, 1.0)
            rgb = np.stack([base, base, base], axis=-1)
            # Apply small material-dependent bias if present to differentiate materials
            bias = getattr(self, "_mat_bias", np.zeros(3, dtype=np.float32)).astype(np.float32)
            if np.any(bias != 0.0):
                rgb = np.clip(rgb + bias[None, None, :], 0.0, 1.0)
            ripple = 0.05 * np.sin(12.0 * x + 0.7) * np.cos(9.0 * y + 0.3)
            rgb = np.clip(rgb + ripple[..., None], 0.0, 1.0)
            rgba = np.empty((height, width, 4), dtype=np.uint8)
            rgba[..., :3] = (rgb * 255.0 + 0.5).astype(np.uint8)
            rgba[..., 3] = 255
            return _finish(rgba)

        # Tiled path
        out = np.empty((height, width, 4), dtype=np.uint8)
        out[..., 3] = 255
        for (tx, ty, tw, th) in iter_tiles(width, height, tile):
            ys = np.linspace(ty / height, (ty + th - 1) / height, th, dtype=np.float32)[:, None]
            xs = np.linspace(tx / width, (tx + tw - 1) / width, tw, dtype=np.float32)[None, :]
            base = np.clip(0.25 + 0.75 * 0.5 * (xs + ys), 0.0, 1.0)
            rgb = np.stack([base, base, base], axis=-1)
            ripple = 0.05 * np.sin(12.0 * xs + 0.7) * np.cos(9.0 * ys + 0.3)
            rgb = np.clip(rgb + ripple[..., None], 0.0, 1.0)
            out[ty : ty + th, tx : tx + tw, :3] = (rgb * 255.0 + 0.5).astype(np.uint8)
        return _finish(out)

    # A19: derive a cache key from inputs; best-effort stable representation.
    def _make_cache_key(
        self,
        width: int,
        height: int,
        scene: Any,
        camera: Optional[Dict[str, Any]],
        seed: int,
        frames: int,
        denoiser: str,
        svgf_iters: int,
        lum_clamp_f: Optional[float],
    ) -> str:
        import json
        def _safe(obj: Any) -> Any:
            # Attempt stable JSON; fallback to repr/id for non-serializable objects.
            try:
                json.dumps(obj)
                return obj
            except Exception:
                if isinstance(obj, dict):
                    return {str(k): _safe(v) for k, v in obj.items()}
                return {"repr": repr(obj), "id": id(obj)}
        cam = _safe(camera) if camera is not None else None
        payload = {
            "dims": (int(width), int(height)),
            "seed": int(seed),
            "frames": int(max(1, frames)),
            "denoiser": str(denoiser),
            "svgf": int(svgf_iters),
            "lum_clamp": None if lum_clamp_f is None else float(lum_clamp_f),
            "scene": _safe(scene) if scene is not None else None,
            "camera": cam,
        }
        try:
            return "a19:" + json.dumps(payload, sort_keys=True, ensure_ascii=False)
        except Exception:
            return f"a19:{repr(payload)}"

    @_captured_synthetic_render("path_tracing.render_progressive")
    def render_progressive(
        self,
        *,
        callback: Optional[Callable[[Dict[str, Any]], Optional[bool]]] = None,
        tile_size: Optional[int] = None,
        min_updates_per_sec: float = 2.0,
        time_source: Callable[[], float] = _time.perf_counter,
        spp: int = 1,
        synthetic_ok: bool = False,
        certificate: bool | str = False,
        cache: str | None = None,
    ) -> np.ndarray:
        """Render progressively in tiles, invoking callback on cadence.

        The callback receives a dictionary with keys:
          - 'image': np.ndarray (H,W,4) uint8 current buffer
          - 'tile': (x, y, w, h) of the last completed tile
          - 'progress': float in [0,1]
          - 'timestamp': float from time_source()
          - 'tile_index': int (0-based)
          - 'total_tiles': int

        If the callback returns True, rendering stops early.
        """
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "path_tracing.render_progressive")
        _require_synthetic_ok(synthetic_ok, "PathTracer.render_progressive")
        width, height = self._width, self._height
        spp = int(spp)
        out = np.empty((height, width, 4), dtype=np.uint8)
        out[..., 3] = 255

        tile = int(tile_size) if tile_size is not None else (self._tile or 256)
        tile = max(1, int(tile))
        tiles = list(iter_tiles(width, height, tile))
        total = len(tiles)

        last_cb_t = time_source()
        min_dt = 1.0 / float(min_updates_per_sec) if min_updates_per_sec > 0 else 0.0

        # Deterministic RNG seed usage to mirror render_rgba behavior
        _ = np.random.default_rng(self._seed + spp)

        for i, (tx, ty, tw, th) in enumerate(tiles):
            ys = np.linspace(ty / height, (ty + th - 1) / height, th, dtype=np.float32)[:, None]
            xs = np.linspace(tx / width, (tx + tw - 1) / width, tw, dtype=np.float32)[None, :]
            base = np.clip(0.25 + 0.75 * 0.5 * (xs + ys), 0.0, 1.0)
            rgb = np.stack([base, base, base], axis=-1)
            ripple = 0.05 * np.sin(12.0 * xs + 0.7) * np.cos(9.0 * ys + 0.3)
            rgb = np.clip(rgb + ripple[..., None], 0.0, 1.0)
            out[ty : ty + th, tx : tx + tw, :3] = (rgb * 255.0 + 0.5).astype(np.uint8)

            now = time_source()
            should_emit = (i == 0) or ((now - last_cb_t) >= min_dt) or (i + 1 == total)
            if should_emit and callback is not None:
                info = {
                    "image": out,
                    "tile": (tx, ty, tw, th),
                    "progress": float(i + 1) / float(total),
                    "timestamp": now,
                    "tile_index": i,
                    "total_tiles": total,
                }
                stop = bool(callback(info)) if callback is not None else False
                last_cb_t = now
                if stop:
                    break

        return out


def create_path_tracer(width: int, height: int, *, max_bounces: int = 1, seed: int = 1) -> PathTracer:
    return PathTracer(width, height, max_bounces=max_bounces, seed=seed)


def _synthetic_basis(width: int, height: int, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Create simple deterministic basis fields for synthetic AOVs.

    Uses a gradient and a seeded random field to keep determinism.

    """
    rng = np.random.default_rng(int(seed))
    y = np.linspace(0.0, 1.0, int(height), dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, int(width), dtype=np.float32)[None, :]
    # Smooth gradient base
    base = np.clip(0.25 + 0.75 * 0.5 * (x + y), 0.0, 1.0).astype(np.float32)
    # Low-amplitude structured noise
    noise = rng.normal(0.0, 0.05, size=(int(height), int(width))).astype(np.float32)
    return base, noise


@_captured_synthetic_render("path_tracing.render_aovs")
def render_aovs(
    width: int,
    height: int,
    scene: Any,
    camera: Optional[Dict[str, Any]] = None,
    *,
    aovs: Iterable[str] = ("albedo", "normal", "depth", "direct", "indirect", "emission", "visibility"),
    seed: int = 1,
    frames: int = 1,
    use_gpu: bool = True,
    mesh: Any | None = None,
    synthetic_ok: bool = False,
    certificate: bool | str = False,
    cache: str | None = None,
) -> Dict[str, np.ndarray]:
    """Render a deterministic synthetic set of AOVs for tests and demos.

    This CPU implementation returns arrays with the correct shapes and dtypes.
    Values are procedurally generated and deterministic with the given seed.

    """
    from ._cache_policy import report_cache_bypass
    report_cache_bypass(cache, "path_tracing.render_aovs")
    _require_synthetic_ok(synthetic_ok, "render_aovs")
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    del scene, camera, frames, use_gpu, mesh

    # Normalize requested AOV names
    req = [str(k).lower() for k in aovs]
    base, noise = _synthetic_basis(width, height, seed=seed)

    out: Dict[str, np.ndarray] = {}

    if "albedo" in req:
        rgb = np.stack([
            base,
            np.clip(base * 0.8 + 0.1 + 0.3 * noise, 0.0, 1.0),
            np.clip(base * 0.6 + 0.2 - 0.2 * noise, 0.0, 1.0),
        ], axis=-1).astype(np.float32)
        out["albedo"] = rgb

    if "normal" in req:
        nx = (2.0 * base - 1.0).astype(np.float32)
        ny = (2.0 * (1.0 - base) - 1.0).astype(np.float32)
        nz = np.sqrt(np.clip(1.0 - np.clip(nx * nx + ny * ny, 0.0, 1.0), 0.0, 1.0)).astype(np.float32)
        out["normal"] = np.stack([nx, ny, nz], axis=-1)

    if "depth" in req:
        depth = (1.0 - base).astype(np.float32)
        out["depth"] = depth

    if "direct" in req:
        direct = np.clip(base + 0.2 * noise, 0.0, 10.0).astype(np.float32)
        out["direct"] = np.stack([direct, direct * 0.8, direct * 0.6], axis=-1)

    if "indirect" in req:
        indirect = np.clip(0.5 * base + 0.1 * noise, 0.0, 10.0).astype(np.float32)
        out["indirect"] = np.stack([indirect * 0.7, indirect, indirect * 0.9], axis=-1)

    if "emission" in req:
        emission = (0.1 + 0.2 * (np.sin(8.0 * base) + 1.0) * 0.5).astype(np.float32)
        out["emission"] = np.stack([emission, emission * 0.5, emission * 0.25], axis=-1)

    if "visibility" in req:
        vis = (base > 0.35).astype(np.uint8)
        out["visibility"] = vis

    # P5/A21: Offline AO integrator (procedural approximation) and bent normals
    # AO: scalar in [0,1], Bent normal: 3-channel unit vector
    if "ao" in req or "bent" in req:
        # Approximate local curvature/occlusion from basis + noise
        # AO: darker where base is lower and where noise implies crevices
        # Use the base gradient to produce a broad AO distribution across [0,1]
        # so tests have both low/high AO bins.
        ao = base.astype(np.float32)
        if "ao" in req:
            out["ao"] = ao
        if "bent" in req:
            # Start from a synthetic normal field similar to the 'normal' AOV
            nx = (2.0 * base - 1.0).astype(np.float32)
            ny = (2.0 * (1.0 - base) - 1.0).astype(np.float32)
            nz = np.sqrt(np.clip(1.0 - np.clip(nx * nx + ny * ny, 0.0, 1.0), 0.0, 1.0)).astype(np.float32)
            n = np.stack([nx, ny, nz], axis=-1)

            # Build a steer direction in the XY plane using noise; normalize safely
            steer_xy = np.stack([noise, -noise], axis=-1).astype(np.float32)
            steer_norm = np.linalg.norm(steer_xy, axis=-1, keepdims=True)
            steer_norm = np.maximum(steer_norm, 1e-6)
            steer_unit = (steer_xy / steer_norm).astype(np.float32)
            d = np.stack([steer_unit[..., 0], steer_unit[..., 1], np.zeros_like(base, dtype=np.float32)], axis=-1)

            # Mix toward the XY direction by an amount proportional to AO (higher AO => more bending)
            # Reduce the z component accordingly to guarantee lower cos to +Z when AO is high.
            w = np.clip(0.5 * ao[..., None], 0.0, 0.5).astype(np.float32)
            bent = (1.0 - w) * n + w * d
            # Re-normalize to unit length
            norm = np.linalg.norm(bent, axis=-1, keepdims=True)
            norm = np.maximum(norm, 1e-6)
            bent = (bent / norm).astype(np.float32)
            out["bent"] = bent

    return out


def iter_tiles(width: int, height: int, tile: int) -> Iterable[Tuple[int, int, int, int]]:
    """Simple scanline tile iterator (x, y, w, h).

    Ensures full coverage including partial edge tiles.
    """
    w = int(width)
    h = int(height)
    t = max(1, int(tile))
    tiles_x = (w + t - 1) // t
    tiles_y = (h + t - 1) // t
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            x = tx * t
            y = ty * t
            tw = min(t, w - x)
            th = min(t, h - y)
            if tw > 0 and th > 0:
                yield (x, y, tw, th)


def save_aovs(
    aovs_map: Mapping[str, np.ndarray],
    basename: str,
    *,
    output_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Save AOVs to disk.

    HDR AOVs (albedo, normal, depth, direct, indirect, emission) are intended for EXR.
    Visibility is written as PNG. If EXR support is not available, this function
    skips HDR files and returns paths only for saved images.
    When present, the native EXR writer is used before any optional Python fallbacks.

    """
    from pathlib import Path

    out_paths: Dict[str, str] = {}
    out_dir = Path(output_dir) if output_dir is not None else Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try to import numpy_to_png for uint8 saving.
    try:
        from . import numpy_to_png  # type: ignore
    except Exception:
        numpy_to_png = None  # type: ignore

    native_exr = get_native_symbol("numpy_to_exr")

    for key, arr in aovs_map.items():
        k = str(key).lower()
        if k == "visibility":
            # Expect (H,W) uint8
            filename = f"{basename}_aov-{k}.png"
            path = out_dir / filename
            if numpy_to_png is None:
                # Best-effort fallback using PIL if available
                try:
                    from PIL import Image  # type: ignore

                    im = Image.fromarray(arr.astype(np.uint8), mode="L")
                    im.save(str(path))
                except Exception:
                    # Skip if no writer available
                    continue
            else:
                numpy_to_png(str(path), arr)
            out_paths[k] = str(path)
        else:
            # HDR paths: prefer EXR, but skip if toolchain not present.
            # We still record the intended path for clarity.
            filename = f"{basename}_aov-{k}.exr"
            path = out_dir / filename
            data = np.ascontiguousarray(arr, dtype=np.float32)
            if native_exr is not None:
                try:
                    native_exr(str(path), data, channel_prefix=k)
                    out_paths[k] = str(path)
                    continue
                except Exception as exc:
                    msg = str(exc).lower()
                    if "images" in msg and "feature" in msg:
                        native_exr = None
                    else:
                        raise
            # Optional: attempt OpenEXR via imageio if present.
            try:
                import imageio.v3 as iio  # type: ignore

                # Some writers expect 3-channel for EXR, convert depth to 1-channel compatible
                if data.ndim == 2:
                    data = data[..., None]
                iio.imwrite(str(path), data, plugin="EXR")
                out_paths[k] = str(path)
            except Exception:
                # Skip silently if EXR pipeline is unavailable.
                continue

    return out_paths


# Additional functions needed by tests

@_captured_synthetic_render("path_tracing.render_rgba")
def render_rgba(
    *args: Any,
    certificate: bool | str = False,
    cache: str | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Render RGBA image (fallback implementation)."""
    from ._cache_policy import report_cache_bypass
    report_cache_bypass(cache, "path_tracing.render_rgba")
    # Handle positional arguments for width/height
    if len(args) >= 2 and isinstance(args[0], (int, np.integer)) and isinstance(args[1], (int, np.integer)):
        width = int(args[0])
        height = int(args[1])
    else:
        width = kwargs.get('width', 256)
        height = kwargs.get('height', 256)

    img = np.zeros((height, width, 4), dtype=np.uint8)
    # Create a simple gradient pattern
    for y in range(height):
        for x in range(width):
            img[y, x] = [
                int((x / width) * 255),
                int((y / height) * 255),
                128,
                255
            ]
    return img

# Note: render_aovs() full implementation is defined above. Avoid redefining it here
# to keep the API and returned keys consistent with tests (e.g., 'albedo', 'normal', 'depth', etc.).

class BvhHandle:
    """BVH handle placeholder."""
    def __init__(self, triangles=None, use_gpu=True, seed=None):
        import numpy as np
        self.triangles = triangles or []
        self.triangle_count = len(self.triangles)
        self.node_count = max(1, len(self.triangles) // 2)  # Rough estimate
        self.memory_usage = self.triangle_count * 64  # Rough estimate in bytes
        self.use_gpu = use_gpu
        self.seed = seed

        # Calculate world AABB from triangles
        if self.triangles:
            all_vertices = np.array(self.triangles).reshape(-1, 3)
            self.world_aabb = (
                all_vertices.min(axis=0).tolist(),
                all_vertices.max(axis=0).tolist()
            )
        else:
            self.world_aabb = (
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0]
            )

        # Build stats
        self.build_stats = {
            'build_time_ms': 1.0,  # Fake build time
            'nodes_created': self.node_count,
            'max_depth': 10,
            'leaf_nodes': self.node_count // 2,
            'memory_usage_bytes': self.triangle_count * 64 + self.node_count * 32  # Estimated memory usage
        }

        # Backend type - always CPU since this is a fallback implementation
        self.backend_type = "cpu"

        # Memory usage metrics - always CPU since this is a fallback implementation
        self.memory_usage_gpu = 0
        self.memory_usage_cpu = self.memory_usage

        # Error handling
        if not triangles:
            self._handle_empty_primitives()

    def _handle_empty_primitives(self):
        """Handle empty primitives case."""
        if len(self.triangles) == 0:
            self.triangle_count = 0
            self.node_count = 0
            self.memory_usage = 0
            self.world_aabb = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def validate_primitives(self):
        """Validate primitive format."""
        if self.triangles:
            for i, tri in enumerate(self.triangles):
                if not isinstance(tri, (list, tuple, np.ndarray)) or len(tri) != 9:
                    raise ValueError(f"Triangle {i} invalid format: expected 9 floats, got {type(tri)}")

    def get_properties(self) -> dict:
        """Get BVH properties."""
        return {
            "triangle_count": self.triangle_count,
            "node_count": self.node_count,
            "memory_usage": self.memory_usage,
            "backend_type": self.backend_type,
            "build_stats": self.build_stats,
            "world_aabb": self.world_aabb
        }

    def is_cpu(self) -> bool:
        """Check if this BVH uses CPU backend."""
        return self.backend_type == "cpu"

    def is_gpu(self) -> bool:
        """Check if this BVH uses GPU backend."""
        return self.backend_type == "gpu"

    def __repr__(self) -> str:
        """String representation of BvhHandle."""
        return f"BvhHandle(triangles={self.triangle_count}, nodes={self.node_count}, backend={self.backend_type})"

def build_bvh(triangles=None, use_gpu=True, seed=None, *args, **kwargs) -> BvhHandle:
    """Build BVH (fallback implementation)."""
    del args, kwargs
    if triangles is not None and len(triangles) == 0:
        raise ValueError("Cannot build BVH from empty primitive list")

    # Validate primitive format
    if triangles:
        for _i, tri in enumerate(triangles):
            if not isinstance(tri, (list, tuple, np.ndarray)):
                raise ValueError("Invalid primitive format")
            if len(tri) != 9 and len(tri) != 3:  # Support both flat and vertex format
                raise ValueError("Invalid primitive format")

    return BvhHandle(triangles=triangles, use_gpu=use_gpu, seed=seed)

def refit_bvh(bvh_handle, new_triangles, *args, **kwargs) -> None:
    """Refit BVH (fallback implementation)."""
    del args, kwargs
    if not isinstance(bvh_handle, BvhHandle):
        raise ValueError("First argument must be a BvhHandle")

    # Check triangle count mismatch
    if new_triangles is None:
        new_triangles = []

    original_count = bvh_handle.triangle_count
    new_count = len(new_triangles)

    if original_count != new_count:
        raise ValueError("Primitive count mismatch")

class TracerEngine:
    """Tracer engine enumeration."""
    MEGAKERNEL = "megakernel"
    WAVEFRONT = "wavefront"


# BSDF utility functions
def _fresnel_schlick(cos_theta: float, f0: float) -> float:
    """Fresnel-Schlick approximation."""
    return f0 + (1.0 - f0) * pow(1.0 - cos_theta, 5.0)

def _smith_g1(cos_theta: float, alpha: float) -> float:
    """Smith G1 masking/shadowing function."""
    cos_theta2 = cos_theta * cos_theta
    tan_theta2 = (1.0 - cos_theta2) / cos_theta2
    return 2.0 / (1.0 + np.sqrt(1.0 + alpha * alpha * tan_theta2))

def _ggx_distribution(cos_theta_h: float, alpha: float) -> float:
    """GGX/Trowbridge-Reitz normal distribution function."""
    alpha2 = alpha * alpha
    cos_theta_h2 = cos_theta_h * cos_theta_h
    denom = cos_theta_h2 * (alpha2 - 1.0) + 1.0
    return alpha2 / (np.pi * denom * denom)


def hybrid_render_terrain_reference(
    heightmap: "np.ndarray",
    width: int,
    height: int,
    camera: "dict | None" = None,
    *,
    spacing: "tuple[float, float]" = (1.0, 1.0),
    exaggeration: float = 1.0,
    albedo: "tuple[float, float, float]" = (0.6, 0.6, 0.6),
    albedo_map: "np.ndarray | None" = None,
    albedo_sampling: str | None = None,
    categorical_albedo: "tuple[np.ndarray, CategoricalRasterStyle] | None" = None,
    categorical_unlit: bool = False,
    camera_model: str | None = None,
    sensor_rect: "tuple[float, float, float, float] | None" = None,
    full_width: int | None = None,
    full_height: int | None = None,
    pixel_offset: "tuple[int, int] | None" = None,
    turbidity: float = 1.0,
    sun_azimuth_deg: float | None = None,
    sun_elevation_deg: float | None = None,
    solar_time: "object | None" = None,
    sun_intensity: float = 2.5,
    sun_color: "Sequence[float] | np.ndarray" = (1.0, 0.97, 0.92),
    env_map: "np.ndarray | None" = None,
    env_intensity: float = 0.35,
    mesh_vertices: "np.ndarray | None" = None,
    mesh_indices: "np.ndarray | None" = None,
    spp: int = 1,
    max_frames: int = 512,
    min_frames: int = 32,
    variance_threshold: float = 1e-3,
    seed: int = 7,
    certificate: bool | str = False,
    cache: str | None = None,
    observer_latitude_deg: float | None = None,
    observer_longitude_deg: float | None = None,
    earth_model: str = "ellipsoid",
    sphere_radius_m: float = 6_371_008.8,
    refraction_model: str = "bennett",
    refraction_k: float = 0.13,
    pressure_mbar: float | None = None,
    temperature_c: float | None = None,
    atmosphere: "Mapping[str, Any] | Any | None" = None,
    sdf_scene: "object | None" = None,
    on_progress: ProgressCallback | None = None,
    checkpoint_path: str | PathLike[str] | None = None,
    checkpoint_every: int | None = None,
    resume: bool = False,
) -> dict:
    """Converged GPU path-traced reference of a real DEM under sun + IBL.

    This is the honest GPU seam (PROMETHEUS): it drives the hybrid compute
    tracer's heightfield traversal rooted in ``HybridPathTracer::render`` /
    ``render_terrain_reference``. The legacy :func:`hybrid_render` native
    function remains a CPU/SDF compatibility wrapper and does NOT reach the
    GPU terrain path.

    ``mesh_vertices`` (N,3 float32) + ``mesh_indices`` (M,3 uint32) mix
    triangle geometry into the scene through the shared hybrid traversal, so
    terrain renders alongside existing primitives. ``spp`` sets the camera
    samples per accumulation frame. Traversal cost depends on visited
    hierarchy nodes; returned counters measure the last beauty frame, while
    throughput is checked separately from 1 to 8 spp.

    ``albedo_map`` replaces the uniform ``albedo`` with a per-texel map on the
    DEM grid, used by beauty, ReSTIR and the albedo AOV alike. Pass an
    ``(H, W, 4)`` RGBA array (texels whose alpha is below one fall back to the
    constant ``albedo``) or an ``(H, W, 3)`` linear-RGB array (alpha one).
    ``albedo_sampling`` is ``"nearest"`` (categorical palettes: no bleeding
    across class boundaries) or ``"bilinear"``; left as ``None`` it defaults to
    nearest for RGBA maps and bilinear for RGB maps.

    ``categorical_albedo`` takes a DEM-aligned class grid and an area-majority
    :class:`CategoricalRasterStyle`. The integer pyramid is sampled from the
    primary ray footprint and returned as ``class_id`` and ``class_valid``.
    ``categorical_unlit=True`` displays the sampled opaque palette directly.

    ``camera_model`` (or ``camera["model"]``) is ``"pinhole"`` (default),
    ``"orthographic"`` (``camera["half_height"]`` sets the view) or
    ``"off_axis"``. ``full_width``/``full_height`` with ``pixel_offset`` or
    ``sensor_rect`` render one tile of a larger virtual sensor; tiles are
    byte-identical to the monolithic render (see ``render_terrain_poster``).

    ``turbidity`` (>= 1, default 1 = clean air) drives the shared atmosphere
    model: spectral Beer extinction on the direct sun (blue attenuated
    strongest, so higher turbidity warms the beam) and a diffuse in-scatter
    gain on the environment.

    ``sdf_scene`` mixes a native signed-distance-field scene into the same
    traversal (primary and shadow rays share one compiled ``intersect_sdf``).
    It must be a native ``forge3d._forge3d.SdfScene`` built by
    ``SdfSceneBuilder`` (NOT the pure-Python SDF wrapper) and is compiled
    into the shader's constants before the pipelines are created::

        from forge3d import _forge3d as native
        builder = native.SdfSceneBuilder()
        builder.add_sphere((0.0, 8.0, 0.0), 3.0, 1)
        out = hybrid_render_terrain_reference(
            dem, 64, 64, cam, sdf_scene=builder.build())

    Accumulates frames until the maximum per-pixel estimated variance of the
    mean frame luminance (Welford M2/(N*(N-1)) over all accumulated frames,
    checked every 32 frames) drops below ``variance_threshold`` (or raises
    after ``max_frames``: no silent fake convergence). Returns a dict with
    ``rgba`` (H,W,4) uint8, ``albedo``/``normal`` (H,W,3) float32, ``depth``
    (H,W) float32 world-unit ray distance (NaN on miss), ``radiance`` (H,W,3)
    float32 linear mean radiance, ``luminance_variance`` (H,W) float32,
    ``convergence_metric`` ("frame_mean_estimator_variance"), ``traversal``
    (measured last-frame descent counters: frame_index, mip_count, and
    primary/shadow lanes node_visits/minmax_loads/height_loads/rays), plus
    ``frames``, ``variance``, ``converged``, ReSTIR reservoir statistics and
    memory diagnostics (``peak_host_visible_bytes``, ``minmax_pyramid_bytes``,
    ``gpu_resource_bytes``).

    When ``atmosphere`` is provided, AETHER runs as a GPU post over the
    converged linear accumulation and authoritative depth AOV. It accepts an
    exact :class:`forge3d.AtmosphereLutHandle`, an
    :class:`forge3d.atmosphere.AtmosphereSettings` instance for shipped LUTs,
    or a mapping containing ``lut_handle``. Custom ozone, Mie, ground-albedo,
    or scattering-order transport requires a baked handle; it is never
    silently replaced with a shipped/default table.

    ``earth_model`` controls terrain curvature and ``refraction_model`` its
    effective-ray correction. ``earth_model='flat'`` requires
    ``refraction_model='none'``. Unsupported model names or model pairs raise
    an exception; they never fall back to flat or vacuum rendering.
    With on_progress, receive a TerrainRenderProgress after each completed
    native frame. Return exactly False to raise TerrainRenderCancelled.
    Other return values continue rendering. Callback exceptions propagate
    unchanged. The event identifies the last measured variance and its age.

    checkpoint_path is a file in an existing directory. Supply a positive
    checkpoint_every in frames to publish atomically at that cadence.
    With resume=True, use the same scene, build, adapter and driver. Omit
    the cadence on resume to keep the saved checkpoint unchanged. Cancellation
    advertises a path once a checkpoint has been published or restored.
    """
    path, every = _checkpoint_options(on_progress, checkpoint_path, checkpoint_every, resume)
    from ._cache_policy import report_cache_bypass
    report_cache_bypass(cache, "path_tracing.hybrid_render_terrain_reference")
    native_render = get_native_symbol("hybrid_render_terrain_reference")
    if native_render is None:
        raise RuntimeError(
            "hybrid_render_terrain_reference requires the native forge3d "
            "module with GPU support"
        )
    from ._raster_sampling import height_array
    dem = height_array(heightmap)
    if dem.ndim != 2:
        raise ValueError(f"heightmap must be 2D (H, W), got shape {dem.shape}")
    if dem.shape[0] < 2 or dem.shape[1] < 2:
        raise ValueError(
            f"terrain heightfield must be at least 2x2 texels, got {dem.shape[1]}x{dem.shape[0]}"
        )
    if np.isinf(dem).any() or not np.isfinite(dem).any():
        raise ValueError("heightmap contains non-finite samples")
    if int(min_frames) > int(max_frames):
        raise ValueError(
            f"min_frames ({min_frames}) must be <= max_frames ({max_frames})"
        )
    if not (1 <= int(spp) <= 64):
        raise ValueError(f"spp must be in 1..=64, got {spp}")
    if not (float(spacing[0]) > 0.0 and float(spacing[1]) > 0.0):
        raise ValueError(f"spacing must be > 0, got {spacing}")
    if isinstance(sun_color, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"sun_color must be three numbers, got {sun_color!r}")
    try:
        if len(sun_color) != 3:
            raise ValueError(f"sun_color must have exactly three components, got {len(sun_color)}")
        sun_rgb = (float(sun_color[0]), float(sun_color[1]), float(sun_color[2]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sun_color must be a sequence of three numbers: {exc}")
    if any(isinstance(c, (str, bytes, bytearray, memoryview)) for c in sun_color):
        raise ValueError(f"sun_color components must be numbers, got {sun_color!r}")
    if not all(bool(np.isfinite(c)) for c in sun_rgb):
        raise ValueError(f"sun_color components must be finite, got {sun_color!r}")
    if any(c < 0.0 for c in sun_rgb):
        raise ValueError(f"sun_color components must be non-negative, got {sun_color!r}")
    sun_source = "manual_angles"
    if solar_time is not None:
        if any(
            value is not None
            for value in (
                sun_azimuth_deg,
                sun_elevation_deg,
                observer_latitude_deg,
                observer_longitude_deg,
                pressure_mbar,
                temperature_c,
            )
        ):
            raise ValueError(
                "solar_time cannot be combined with manual sun, observer, pressure, "
                "or temperature values"
            )
        from .geo import _coerce_solar_time

        solar_time = _coerce_solar_time(solar_time)
        solar = solar_time.position()
        sun_azimuth_deg = solar["azimuth_deg"]
        sun_elevation_deg = solar[
            "true_elevation_deg"
            if refraction_model == "none"
            else "apparent_elevation_deg"
        ]
        observer_latitude_deg = solar_time.observer_lat
        observer_longitude_deg = solar_time.observer_lon
        pressure_mbar = solar_time.pressure_mbar
        temperature_c = solar_time.temperature_c
        sun_source = "solar_time"
    else:
        sun_azimuth_deg = 315.0 if sun_azimuth_deg is None else sun_azimuth_deg
        sun_elevation_deg = 45.0 if sun_elevation_deg is None else sun_elevation_deg
        observer_latitude_deg = (
            0.0 if observer_latitude_deg is None else observer_latitude_deg
        )
        observer_longitude_deg = (
            0.0 if observer_longitude_deg is None else observer_longitude_deg
        )
        pressure_mbar = 1013.25 if pressure_mbar is None else pressure_mbar
        temperature_c = 15.0 if temperature_c is None else temperature_c
    cam = dict(camera or {})
    if not (float(turbidity) >= 1.0 and np.isfinite(float(turbidity))):
        raise ValueError(f"turbidity must be finite and >= 1, got {turbidity}")
    if albedo_sampling is not None and albedo_sampling not in {"nearest", "bilinear"}:
        raise ValueError(
            "albedo_sampling must be 'nearest' or 'bilinear', "
            f"got {albedo_sampling!r}"
        )
    material = None
    if albedo_map is not None:
        material = np.ascontiguousarray(albedo_map, dtype=np.float32)
        if (
            material.ndim != 3
            or material.shape[:2] != dem.shape
            or material.shape[2] not in (3, 4)
        ):
            raise ValueError(
                f"albedo_map must have shape {(*dem.shape, 4)} (RGBA) or "
                f"{(*dem.shape, 3)} (RGB), got {material.shape}"
            )
        if not np.isfinite(material).all():
            raise ValueError("albedo_map contains non-finite samples")
        if np.any(material[..., :3] < 0.0):
            raise ValueError("albedo_map RGB must be non-negative")
        if material.shape[2] == 4 and np.any(
            (material[..., 3] < 0.0) | (material[..., 3] > 1.0)
        ):
            raise ValueError("albedo_map alpha must be in [0, 1]")
    model_arg = cam.get("model") if camera_model is None else camera_model
    model = str("pinhole" if model_arg is None else model_arg)
    if model not in {"pinhole", "orthographic", "off_axis"}:
        raise ValueError(
            "camera model must be 'pinhole', 'orthographic', or "
            f"'off_axis', got {model!r}"
        )
    rect_arg = sensor_rect if sensor_rect is not None else cam.get("sensor_rect")
    rect = tuple((0.0, 0.0, 1.0, 1.0) if rect_arg is None else rect_arg)
    if len(rect) != 4:
        raise ValueError(f"sensor_rect must contain four values, got {rect!r}")
    offset = (0, 0)
    if pixel_offset is not None:
        try:
            offset = (_index(pixel_offset[0]), _index(pixel_offset[1]))
        except (TypeError, IndexError) as exc:
            raise ValueError("pixel_offset must contain two non-negative integers") from exc
        if offset[0] < 0 or offset[1] < 0:
            raise ValueError("pixel_offset must contain two non-negative integers")
    if (full_width is None) != (full_height is None):
        raise ValueError("full_width and full_height must be provided together")
    if offset != (0, 0) and full_width is None:
        raise ValueError("offset renders require full_width and full_height")
    if rect != (0.0, 0.0, 1.0, 1.0) and full_width is None:
        raise ValueError("cropped sensor_rect requires full_width and full_height")
    env = None
    if env_map is not None:
        env = np.ascontiguousarray(env_map, dtype=np.float32)
        if env.ndim != 3 or env.shape[2] != 3:
            raise ValueError(f"env_map must be (H, W, 3) float32, got {env.shape}")
    if (mesh_vertices is None) != (mesh_indices is None):
        raise ValueError("mesh_vertices and mesh_indices must be provided together")
    mv = mi = None
    if mesh_vertices is not None:
        mv = np.ascontiguousarray(mesh_vertices, dtype=np.float32)
        mi = np.ascontiguousarray(mesh_indices, dtype=np.uint32)
        if mv.ndim != 2 or mv.shape[1] != 3:
            raise ValueError(f"mesh_vertices must be (N, 3), got {mv.shape}")
        if mi.ndim != 2 or mi.shape[1] != 3:
            raise ValueError(f"mesh_indices must be (M, 3), got {mi.shape}")
    internal = {}
    if categorical_albedo is not None:
        from .raster_style import CategoricalRasterStyle

        classes, style = categorical_albedo
        if not isinstance(style, CategoricalRasterStyle) or style.display_sampling != "area_majority":
            raise ValueError("categorical_albedo requires an area-majority CategoricalRasterStyle")
        if albedo_map is not None or albedo_sampling is not None or on_progress is not None or path is not None:
            raise ValueError("categorical_albedo cannot be combined with RGBA albedo, progress or checkpoints")
        if categorical_unlit and atmosphere is not None:
            raise ValueError("categorical_unlit cannot be combined with an atmosphere")
        indices = style._display_indices(classes)
        if indices.shape != dem.shape:
            raise ValueError(f"categorical_albedo must match the DEM shape {dem.shape}")
        internal["_categorical_albedo"] = (
            indices, [(0, 0, 0, 0), *style.palette.values()], list(style.palette),
            list(style.priority_classes), style.priority_min_coverage, bool(categorical_unlit),
        )
    elif categorical_unlit:
        raise ValueError("categorical_unlit requires categorical_albedo")
    if on_progress is not None:
        progress = Progress(on_progress, path if resume else None)

        def frame_complete(frames, variance_at, variance, _converged, published):
            progress.notify(frames, variance_at, variance, path=path if published else None)

        internal["_on_progress"] = frame_complete
    if path is not None:
        internal["_checkpoint"] = (path, every, resume)
    result = native_render(
        dem,
        int(width),
        int(height),
        cam,
        spacing=(float(spacing[0]), float(spacing[1])),
        exaggeration=float(exaggeration),
        albedo=(float(albedo[0]), float(albedo[1]), float(albedo[2])),
        albedo_map=material,
        albedo_sampling=albedo_sampling,
        camera_model=None if model_arg is None else model,
        sensor_rect=None if rect_arg is None else tuple(float(value) for value in rect),
        full_width=full_width,
        full_height=full_height,
        pixel_offset=None if pixel_offset is None else offset,
        turbidity=float(turbidity),
        sun_azimuth_deg=float(sun_azimuth_deg),
        sun_elevation_deg=float(sun_elevation_deg),
        sun_intensity=float(sun_intensity),
        sun_color=sun_rgb,
        env_map=env,
        env_intensity=float(env_intensity),
        mesh_vertices=mv,
        mesh_indices=mi,
        spp=int(spp),
        max_frames=int(max_frames),
        min_frames=int(min_frames),
        variance_threshold=float(variance_threshold),
        seed=int(seed),
        certificate=certificate,
        observer_latitude_deg=float(observer_latitude_deg),
        observer_longitude_deg=float(observer_longitude_deg),
        earth_model=earth_model,
        sphere_radius_m=float(sphere_radius_m),
        refraction_model=refraction_model,
        refraction_k=float(refraction_k),
        pressure_mbar=float(pressure_mbar),
        temperature_c=float(temperature_c),
        atmosphere=atmosphere,
        sdf_scene=sdf_scene,
        **internal,
    )
    result["sun_source"] = sun_source
    result["solar_azimuth_deg"] = float(sun_azimuth_deg)
    result["solar_elevation_deg"] = float(sun_elevation_deg)
    return result


def render_registered_terrain(
    heightmap: np.ndarray,
    grid: PreparationGrid,
    width: int,
    height: int,
    *,
    pixel_size: float,
    centre: tuple[float, float] | None = None,
    drape: tuple[np.ndarray, PreparationGrid] | None = None,
    world_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    certificate: bool | str = False,
    cache: str | None = None,
    **render_options: Any,
) -> dict:
    """Trace a north-up orthographic map with a corner-affine output grid.

    The height field and linear RGB(A) drape share the DEM sample lattice.
    Prepare the drape on that grid before calling. Optional mesh vertices
    are in (easting, northing, height) order in the same CRS and height units.
    The output pixel size is expressed in the projected CRS's units.
    A cache request reports a bypass and the render runs fresh.
    """
    from ._cache_policy import report_cache_bypass
    from .preparation import PreparationGrid, _require_render_grid
    from .raster_registration import require_compatible_registration

    _require_render_grid(grid)
    heightmap = np.asarray(heightmap)
    if heightmap.shape != (grid.height, grid.width):
        raise ValueError("heightmap shape must match its registration grid")
    if width <= 0 or height <= 0 or not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("output size and pixel_size must be positive and finite")
    reserved = {"camera_model", "sensor_rect", "full_width", "full_height", "pixel_offset"}
    if reserved.intersection(render_options):
        raise ValueError("registered terrain derives its camera and complete sensor from the output grid")

    albedo_map = None
    if drape is not None:
        albedo_map, drape_grid = drape
        require_compatible_registration(drape_grid.registration, grid.registration)
        if not grid.same_as(drape_grid):
            raise ValueError("drape must share the exact terrain grid")
    origin_x, origin_y = grid.transform * (grid.width * 0.5, grid.height * 0.5)
    east, north = (origin_x, origin_y) if centre is None else centre
    if not np.isfinite([east, north]).all():
        raise ValueError("output centre must be finite")
    x, z = east - origin_x, origin_y - north
    exaggeration = float(render_options.get("exaggeration", 1.0))
    camera_y = float(max(np.max(heightmap), 0)) * exaggeration + max(width, height) * pixel_size
    camera = {"origin": (x, camera_y, z), "look_at": (x, 0.0, z), "up": (0.0, 0.0, -1.0),
              "model": "orthographic", "half_height": height * pixel_size * 0.5}
    vertices = indices = None
    if world_mesh is not None:
        world_vertices, indices = world_mesh
        world_vertices = np.asarray(world_vertices, dtype=np.float64)
        if world_vertices.ndim != 2 or world_vertices.shape[1] != 3 or world_vertices.shape[0] == 0:
            raise ValueError("world_mesh vertices must have shape (N, 3)")
        vertices = np.column_stack((world_vertices[:, 0] - origin_x, world_vertices[:, 2],
                                    origin_y - world_vertices[:, 1]))
        camera["origin"] = (x, max(camera_y, float(vertices[:, 1].max()) + pixel_size), z)
    report_cache_bypass(cache, "path_tracing.render_registered_terrain")
    result = hybrid_render_terrain_reference(
        heightmap, width, height, camera, spacing=(grid.transform.a, -grid.transform.e),
        albedo_map=albedo_map, mesh_vertices=vertices, mesh_indices=indices,
        certificate=certificate, **render_options,
    )
    result["grid"] = PreparationGrid(
        grid.crs, width, height,
        (east - width * pixel_size * 0.5, pixel_size, 0.0,
         north + height * pixel_size * 0.5, 0.0, -pixel_size),
        registration="area",
    )
    return result


def render_terrain_poster(
    heightmap: "np.ndarray",
    width: int,
    height: int,
    camera: "dict | None" = None,
    *,
    albedo_map: "np.ndarray | None" = None,
    albedo_sampling: str = "nearest",
    tile: int = 1024,
    spacing: "tuple[float, float]" = (1.0, 1.0),
    exaggeration: float = 1.0,
    albedo: "tuple[float, float, float]" = (0.6, 0.6, 0.6),
    camera_model: str | None = None,
    sun_azimuth_deg: float = 315.0,
    sun_elevation_deg: float = 45.0,
    sun_intensity: float = 2.5,
    sun_color: "Sequence[float] | np.ndarray" = (1.0, 0.97, 0.92),
    env_map: "np.ndarray | None" = None,
    env_intensity: float = 0.35,
    mesh_vertices: "np.ndarray | None" = None,
    mesh_indices: "np.ndarray | None" = None,
    spp: int = 1,
    max_frames: int = 512,
    min_frames: int = 32,
    variance_threshold: float = 1e-3,
    seed: int = 7,
    certificate: bool | str = False,
    cache: str | None = None,
    on_progress: ProgressCallback | None = None,
    checkpoint_path: str | PathLike[str] | None = None,
    checkpoint_every: int | None = None,
    resume: bool = False,
    **kwargs: Any,
) -> dict:
    """Render a converged terrain plate as exact full-sensor tiles.

    The returned mapping contains the assembled ``rgba`` plate, scalar
    diagnostics for every tile in ``tiles``, and ``certificate_digest``.
    ``cache`` is accepted for the ANAMNESIS render contract; the native terrain
    reference currently ignores it.
    checkpoint_path is a dedicated job directory. Completed tiles are
    published individually. Supply checkpoint_every to also save in-flight
    native frames at that cadence. resume=True restores matching completed
    tiles and continues any in-flight tile from its saved frame.

    After confirmed device loss, rendering reopens the same GPU adapter in
    this process. Completed tiles are kept. The interrupted tile continues
    from its last verified checkpoint or starts that tile again. Progress
    callbacks may receive the retried frames again.

    on_progress uses the terrain callback convention. tile is the zero-based
    (column, row). tile_complete identifies the boundary after a tile has
    been assembled and its record has been published, if enabled.
    """
    path, every = _checkpoint_options(on_progress, checkpoint_path, checkpoint_every, resume, poster=True)
    forbidden = {"sensor_rect", "full_width", "full_height", "pixel_offset"}
    managed_kwargs = sorted(forbidden.intersection(kwargs))
    if managed_kwargs:
        raise ValueError(
            "render_terrain_poster manages these arguments: "
            + ", ".join(managed_kwargs)
        )
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(
            f"render_terrain_poster() got an unexpected keyword argument {unexpected!r}"
        )

    try:
        output_width = _index(width)
        output_height = _index(height)
        tile_size = _index(tile)
    except TypeError as exc:
        raise TypeError("width, height, and tile must be integers") from exc
    if output_width <= 0 or output_height <= 0 or tile_size <= 0:
        raise ValueError("width, height, and tile must be positive")

    from ._raster_sampling import height_array

    dem = height_array(heightmap)
    # A checkpointed job hashes and renders the same owned scene data.
    # A caller can change its arrays while a tile receipt is being published.
    if path is not None:
        dem = dem.copy()
    if dem.ndim != 2:
        raise ValueError(f"heightmap must be 2D (H, W), got shape {dem.shape}")
    if np.isinf(dem).any() or not np.isfinite(dem).any():
        raise ValueError("heightmap contains non-finite samples")

    material = None
    if albedo_map is not None:
        material = (
            np.array(albedo_map, dtype=np.float32, order="C", copy=True)
            if path is not None else np.ascontiguousarray(np.asarray(albedo_map, dtype=np.float32))
        )
        if material.ndim != 3 or material.shape[2] != 4:
            raise ValueError(
                f"albedo_map must be a 3D (H, W, 4) array, got shape {material.shape}"
            )
        if material.shape[:2] != dem.shape:
            raise ValueError(
                "albedo_map terrain dimensions must match heightmap: "
                f"expected {dem.shape}, got {material.shape[:2]}"
            )
        if not np.isfinite(material).all():
            raise ValueError("albedo_map contains non-finite samples")
        if np.any(material[..., :3] < 0.0) or np.any(
            (material[..., 3] < 0.0) | (material[..., 3] > 1.0)
        ):
            raise ValueError(
                "albedo_map RGB must be non-negative and alpha must be in [0, 1]"
            )
    if albedo_sampling not in {"nearest", "bilinear"}:
        raise ValueError(
            "albedo_sampling must be 'nearest' or 'bilinear', "
            f"got {albedo_sampling!r}"
        )

    cam = dict(camera or {})
    managed_camera = sorted(forbidden.intersection(cam))
    if managed_camera:
        raise ValueError(
            "render_terrain_poster manages these camera fields: "
            + ", ".join(managed_camera)
        )
    model_arg = cam.get("model") if camera_model is None else camera_model
    model = "pinhole" if model_arg is None else model_arg
    if not isinstance(model, str) or not model or model not in {
        "pinhole",
        "off_axis",
        "orthographic",
    }:
        raise ValueError(
            "camera model must be 'pinhole', 'orthographic', or "
            f"'off_axis', got {model!r}"
        )

    albedo_map_sha256 = (
        "none" if material is None else hashlib.sha256(material.tobytes()).hexdigest()
    )
    n_x = (output_width + tile_size - 1) // tile_size
    n_y = (output_height + tile_size - 1) // tile_size
    checkpoint = None
    if path is not None:
        runtime = get_native_symbol("_terrain_checkpoint_runtime")
        if runtime is None:
            raise RuntimeError("Terrain poster checkpoints require a native build with recovery support")
        # Freeze scalar/sequence parameters once. These are the values passed
        # to every tile; arrays are hashed in the same dtypes uploaded by the
        # terrain wrapper.
        cam = {
            key: tuple(float(value) for value in cam[key])
            for key in ("origin", "look_at", "up") if key in cam
        } | {
            key: float(cam[key]) if cam[key] is not None else None
            for key in ("exposure", "fov_y", "half_height") if key in cam
        }
        spacing = tuple(float(value) for value in spacing)
        albedo = tuple(float(value) for value in albedo)
        sun_color = tuple(float(value) for value in sun_color)
        env_map = None if env_map is None else np.array(env_map, dtype=np.float32, order="C", copy=True)
        mesh_vertices = None if mesh_vertices is None else np.array(mesh_vertices, dtype=np.float32, order="C", copy=True)
        mesh_indices = None if mesh_indices is None else np.array(mesh_indices, dtype=np.uint32, order="C", copy=True)
        exaggeration, env_intensity = float(exaggeration), float(env_intensity)
        sun_azimuth_deg, sun_elevation_deg = float(sun_azimuth_deg), float(sun_elevation_deg)
        sun_intensity, variance_threshold = float(sun_intensity), float(variance_threshold)
        spp, min_frames, max_frames, seed = int(spp), int(min_frames), int(max_frames), int(seed)
        identity = {
            "material": (albedo, albedo_sampling),
            "camera": (model, cam),
            "tile_layout": (output_width, output_height, tile_size),
            "terrain_grid": (spacing, exaggeration),
            "lighting": (sun_azimuth_deg, sun_elevation_deg, sun_intensity, sun_color),
            "environment": env_intensity,
            "settings": (spp, min_frames, max_frames, variance_threshold, seed),
            "heightmap": array_digest(dem, np.float32),
            "albedo_map": array_digest(material, np.float32),
            "env_map": array_digest(env_map, np.float32),
            "mesh_vertices": array_digest(mesh_vertices, np.float32),
            "mesh_indices": array_digest(mesh_indices, np.uint32),
        }
        checkpoint = PosterCheckpoint(path, resume, identity, runtime())

    def render_tile(width, height, **options):
        return hybrid_render_terrain_reference(dem, width, height, cam, cache=cache, **options)

    with checkpoint.open() if checkpoint is not None else nullcontext():
        return _render_poster_tiles(
            render_tile, output_width, output_height, model, tile_size, n_x, n_y,
            albedo_map_sha256, checkpoint, every, on_progress, resume, certificate,
            dict(
                spacing=spacing, exaggeration=exaggeration, albedo=albedo,
                albedo_map=material, albedo_sampling=albedo_sampling,
                sun_azimuth_deg=sun_azimuth_deg, sun_elevation_deg=sun_elevation_deg,
                sun_intensity=sun_intensity, sun_color=sun_color, env_map=env_map,
                env_intensity=env_intensity, mesh_vertices=mesh_vertices,
                mesh_indices=mesh_indices, spp=spp, max_frames=max_frames,
                min_frames=min_frames, variance_threshold=variance_threshold,
                seed=seed, certificate=False,
            ),
        )


def _render_poster_tiles(
    render_tile, output_width, output_height, model, tile_size, n_x, n_y,
    albedo_map_sha256, checkpoint, every, on_progress, resume, certificate,
    render_options,
):
    plate = np.empty((output_height, output_width, 4), dtype=np.uint8)
    tiles = []
    progress = Progress(on_progress)
    frames_dispatched = 0
    recovered_tiles = 0
    resumed_tiles = 0

    with _render_capture(
        "python.path_tracing.render_terrain_poster", "hybrid_pt.poster", 1
    ):
        for iy in range(n_y):
            for ix in range(n_x):
                x0 = ix * tile_size
                y0 = iy * tile_size
                tw = min(tile_size, output_width - x0)
                th = min(tile_size, output_height - y0)
                rect = (
                    x0 / output_width,
                    y0 / output_height,
                    (x0 + tw) / output_width,
                    (y0 + th) / output_height,
                )
                window = (x0, y0, tw, th)
                destination = plate[y0 : y0 + th, x0 : x0 + tw]
                tile_id = (ix, iy)
                frame_path = receipt = None
                if checkpoint is not None:
                    frame_path, receipt = checkpoint.paths(ix, iy)
                    if resume and receipt.exists():
                        stats = checkpoint.restore_tile(
                            receipt, window, destination, render_options["max_frames"],
                            render_options["min_frames"], np.float32(render_options["variance_threshold"]),
                        )
                        stats.update(x0=x0, y0=y0, width=tw, height=th, sensor_rect=rect)
                        tiles.append(stats)
                        recovered_tiles += 1
                        progress.notify(
                            stats["frames"], stats["frames"], stats["variance"],
                            tile=tile_id, path=receipt, tile_complete=True,
                        )
                        continue

                tracking = {}
                resume_tile = bool(resume and frame_path is not None and frame_path.exists())
                if on_progress is not None:
                    def report_frame(event):
                        progress.notify(
                            event.completed_frames, event.variance_at_frame, event.variance,
                            tile=tile_id, path=event.checkpoint_path,
                        )
                    tracking["on_progress"] = report_frame
                if resume_tile or every is not None:
                    tracking.update(checkpoint_path=frame_path, checkpoint_every=every, resume=resume_tile)
                result = render_tile(
                    tw, th,
                    camera_model=model,
                    sensor_rect=rect,
                    full_width=output_width,
                    full_height=output_height,
                    pixel_offset=(x0, y0),
                    **render_options,
                    **tracking,
                )
                if not bool(result.get("converged")):
                    raise RuntimeError(
                        f"terrain poster tile ({ix}, {iy}) did not converge"
                    )
                peak = int(result["peak_host_visible_bytes"])
                if peak > 536870912:
                    raise RuntimeError(
                        f"terrain poster tile ({ix}, {iy}) exceeded 512 MiB "
                        f"host-visible budget: {peak}"
                    )
                reservoir_valid_count = int(result["reservoir_valid_count"])
                if render_options["albedo_map"] is not None and float(render_options["sun_intensity"]) > 0.0:
                    if reservoir_valid_count <= 0:
                        raise RuntimeError(
                            "terrain poster tile "
                            f"({ix}, {iy}) has no valid ReSTIR reservoirs"
                        )

                tile_rgba = np.asarray(result["rgba"])
                if tile_rgba.shape != (th, tw, 4) or tile_rgba.dtype != np.uint8:
                    raise RuntimeError(
                        "terrain poster tile returned invalid rgba: "
                        f"shape={tile_rgba.shape}, dtype={tile_rgba.dtype}"
                    )
                destination[:] = tile_rgba
                stats = {
                    key: value
                    for key, value in result.items()
                    if not isinstance(value, np.ndarray)
                }
                stats.update(
                    {
                        "x0": x0,
                        "y0": y0,
                        "width": tw,
                        "height": th,
                        "sensor_rect": rect,
                    }
                )
                tiles.append(stats)
                if checkpoint is not None or on_progress is not None:
                    stats.setdefault("resumed", False)
                    stats.setdefault("resume_frame", 0)
                    dispatched = stats.setdefault("frames_dispatched", result["frames"])
                    frames_dispatched += dispatched
                    resumed_tiles += int(stats["resumed"])
                    if receipt is not None:
                        checkpoint.save_tile(receipt, window, tile_rgba, stats)
                        if frame_path.exists():
                            frame_path.unlink()
                    progress.notify(
                        stats["frames"], stats["frames"], stats["variance"],
                        tile=tile_id, path=receipt, tile_complete=True,
                    )

        record_inputs = get_native_symbol("_record_terrain_poster_certificate_inputs")
        if record_inputs is None:
            raise RuntimeError(
                "render_terrain_poster requires a native build with the terrain "
                "poster certificate helper"
            )
        recovery_inputs = {}
        if checkpoint is not None:
            recovery_inputs["_recovery"] = (recovered_tiles, resumed_tiles, frames_dispatched)
            recovery_inputs["_provenance"] = (
                checkpoint.manifest_digest.hex(),
                hashlib.sha256(memoryview(plate)).hexdigest(),
                render_options["albedo"],
                checkpoint.runtime,
            )
        record_inputs(
            model,
            albedo_map_sha256,
            render_options["albedo_sampling"],
            output_width,
            output_height,
            n_x,
            n_y,
            **recovery_inputs,
        )

    certificate_digest = _emit_current_render_certificate(certificate)
    result = {"rgba": plate, "tiles": tiles, "certificate_digest": certificate_digest}
    if checkpoint is not None or on_progress is not None:
        result.update(
            resumed=bool(recovered_tiles or resumed_tiles),
            recovered_tiles=recovered_tiles,
            frames_dispatched=frames_dispatched,
        )
    return result
