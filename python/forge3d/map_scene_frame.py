# python/forge3d/map_scene_frame.py
# The per-render result of MapScene.render: buffers plus the exact projection
# Exists so callers that composite over a frame read the frame, never a rebuild
# RELEVANT FILES: python/forge3d/map_scene.py, src/py_types/aov.rs, src/terrain/render_params/py_api.rs
"""Versioned per-render result of `MapScene.render`.

After every successful native render, ``MapScene.last_frame`` holds one
`MapSceneFrame`: the published beauty, every requested AOV plane and the
terrain projection the renderer actually drew with. Everything in it describes
that one render:

* Planes are host copies taken from the native `AovFrame` that produced the
  beauty, resampled to the output size exactly as the exported files are, so a
  plane equals the pixels of its ``_aov-<name>.exr`` export.
* The frame owns its arrays (read-only views of private copies). A later render
  of the same or another scene never changes or replaces them. The frame stays
  valid until `MapSceneFrame.release` is called or the last reference goes away.
* A scene retains at most one frame. `MapScene.render` clears
  ``last_frame`` before it starts, so a render that raises leaves ``None``,
  never the previous frame. `MapScene.release_frame` drops it explicitly.

Plane conventions (version ``forge3d.mapscene.frame/1``), all row-major with
row 0 at the top of the image and column 0 at the left:

``beauty``
    ``uint8 (H, W, 4)`` RGBA, display-referred sRGB, straight alpha: the bytes
    of the published image.
``albedo``
    ``float32 (H, W, 3)`` RGB, linear, the material colour before lighting.
    Background pixels are ``0``.
``normal``
    ``float32 (H, W, 3)`` unit world-space shading normals in the environment
    frame (+X east, +Y up, +Z south). Background pixels are ``(0, 0, 0)``.
``depth``
    ``float32 (H, W)`` linear view depth normalized to the terrain clip range:
    ``(z_view - near) / (far - near)`` in ``[0, 1]``. ``0.0`` is the declared
    background sentinel (nothing drawn).

The projection (`TerrainFrameProjection`) is present for every native terrain
frame, whether or not any AOV was exported.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Version tag of the frame result layout and plane conventions.
FRAME_RESULT_VERSION = "forge3d.mapscene.frame/1"

#: AOV planes a frame can carry, in their canonical order.
FRAME_PLANES = ("albedo", "normal", "depth")

#: The value a depth plane holds where nothing was drawn.
DEPTH_BACKGROUND = 0.0


@dataclass(frozen=True)
class PlaneSpec:
    """The declared layout of one frame plane."""

    name: str
    dtype: str
    channels: int
    color_space: str
    convention: str
    background: Tuple[float, ...]


PLANE_SPECS: Mapping[str, PlaneSpec] = MappingProxyType({
    "beauty": PlaneSpec("beauty", "uint8", 4, "srgb-display", "RGBA straight alpha", (0.0, 0.0, 0.0, 0.0)),
    "albedo": PlaneSpec("albedo", "float32", 3, "linear", "material RGB before lighting", (0.0, 0.0, 0.0)),
    "normal": PlaneSpec("normal", "float32", 3, "none",
                        "unit world normal, +X east +Y up +Z south", (0.0, 0.0, 0.0)),
    "depth": PlaneSpec("depth", "float32", 1, "none",
                       "(z_view - near) / (far - near), 0 = background", (DEPTH_BACKGROUND,)),
})


class FrameReleasedError(RuntimeError):
    """A released `MapSceneFrame` was read."""


class MissingFramePlaneError(KeyError):
    """A plane was read that the render did not request or did not produce."""

    def __str__(self) -> str:  # KeyError quotes its argument; keep the message plain.
        return str(self.args[0]) if self.args else "missing frame plane"


def _frozen_copy(array: Any, dtype: Any) -> np.ndarray:
    copy = np.array(array, dtype=dtype, order="C", copy=True)
    copy.setflags(write=False)
    return copy


def validate_plane(name: str, array: Any, height: int, width: int) -> np.ndarray:
    """Check one plane against `PLANE_SPECS` and return a frozen private copy.

    Raises ``ValueError`` for a wrong shape, a non-finite sample or (for
    depth) a value outside ``[0, 1]``.
    """
    spec = PLANE_SPECS.get(name)
    if spec is None:
        raise ValueError(f"unknown frame plane {name!r}; expected one of {tuple(PLANE_SPECS)}")
    values = np.asarray(array)
    expected = (height, width) if spec.channels == 1 else (height, width, spec.channels)
    if spec.channels == 1 and values.ndim == 3 and values.shape[2] >= 1:
        values = values[..., 0]
    elif spec.channels == 3 and values.ndim == 3 and values.shape[2] == 4:
        values = values[..., :3]
    if tuple(values.shape) != expected:
        raise ValueError(f"frame plane {name!r} has shape {tuple(values.shape)}, expected {expected}")
    if spec.dtype == "uint8":
        if values.dtype != np.uint8:
            raise ValueError(f"frame plane {name!r} must be uint8, got {values.dtype}")
        return _frozen_copy(values, np.uint8)
    floats = np.asarray(values, dtype=np.float32)
    if not np.isfinite(floats).all():
        raise ValueError(f"frame plane {name!r} contains non-finite samples")
    if name == "depth" and ((floats < 0.0).any() or (floats > 1.0).any()):
        raise ValueError("frame plane 'depth' must lie in [0, 1]")
    return _frozen_copy(floats, np.float32)


class TerrainFrameProjection:
    """The terrain projection one render drew with.

    Wraps the exact native ``TerrainRenderParams`` of the frame and the camera
    route it used, so projected points match the frame's pixels. ``uv`` follows
    the terrain grid (``u`` east, ``v`` south, row 0 north), ``height`` is the
    raw DEM sample and ``offset`` an extra elevation, in the units of the
    heightmap the frame rendered.
    """

    def __init__(self, params: Any, *, width: int, height: int, shared_frame: bool) -> None:
        if not callable(getattr(params, "project_terrain_points", None)):
            raise ValueError("terrain projection requires native TerrainRenderParams")
        self._params = params
        self.width = int(width)
        self.height = int(height)
        self.shared_frame = bool(shared_frame)
        # The renderer may draw at a larger internal size (outputs under 64 px
        # render at 64 and are resampled); native points are in that space.
        render_size = getattr(params, "size_px", None)
        render_width, render_height = (
            (int(render_size[0]), int(render_size[1])) if render_size is not None else (self.width, self.height)
        )
        self.render_size = (max(1, render_width), max(1, render_height))
        self._scale = (self.width / self.render_size[0], self.height / self.render_size[1])
        clip = getattr(params, "clip", None)
        self.clip: Optional[Tuple[float, float]] = (
            (float(clip[0]), float(clip[1])) if clip is not None and len(clip) == 2 else None
        )
        self.camera_mode = str(getattr(params, "camera_mode", "") or "")

    @property
    def params(self) -> Any:
        """The native ``TerrainRenderParams`` the frame was drawn with."""
        return self._params

    @property
    def size(self) -> Tuple[int, int]:
        """``(width, height)`` of the frame in pixels."""
        return (self.width, self.height)

    def project_points(
        self, points: Iterable[Sequence[float]]
    ) -> list[Optional[Tuple[float, float, float]]]:
        """Project ``(u, v, height, offset)`` points to ``(x, y, device_depth)``.

        ``x``/``y`` are pixels from the top-left corner of the frame (pixel
        centres at ``+0.5``); ``device_depth`` is the wgpu depth in ``[0, 1]``.
        Points behind the camera project to ``None``.
        """
        batch = [[float(value) for value in point] for point in points]
        for point in batch:
            if len(point) != 4:
                raise ValueError("terrain projection points are (u, v, height, offset)")
        projected = self._params.project_terrain_points(batch, shared_frame=self.shared_frame)
        sx, sy = self._scale
        return [None if item is None else (float(item[0]) * sx, float(item[1]) * sy, float(item[2]))
                for item in projected]

    def normalized_depth(self, device_depth: float) -> float:
        """Convert a projected device depth to the depth plane's normalized value."""
        if self.clip is None:
            raise ValueError("this projection carries no clip range")
        near, far = self.clip
        linear = near * far / max(1e-12, far - float(device_depth) * (far - near))
        return min(1.0, max(0.0, (linear - near) / max(far - near, 1e-12)))

    def __repr__(self) -> str:
        return (f"TerrainFrameProjection({self.width}x{self.height}, camera_mode={self.camera_mode!r}, "
                f"shared_frame={self.shared_frame}, clip={self.clip})")


_RENDER_IDS = itertools.count(1)


class MapSceneFrame:
    """One render's beauty, requested planes and terrain projection."""

    version = FRAME_RESULT_VERSION

    def __init__(
        self,
        *,
        beauty: Any,
        planes: Mapping[str, Any],
        requested: Sequence[str],
        projection: Optional[TerrainFrameProjection],
        backend: str,
    ) -> None:
        image = np.asarray(beauty)
        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"frame beauty must be (H, W, 4) RGBA, got {tuple(image.shape)}")
        height, width = int(image.shape[0]), int(image.shape[1])
        requested_planes = tuple(dict.fromkeys(str(name) for name in requested))
        unknown = sorted(set(requested_planes) - set(FRAME_PLANES))
        if unknown:
            raise ValueError(f"unknown frame planes {unknown}; expected a subset of {FRAME_PLANES}")
        missing = [name for name in requested_planes if name not in planes]
        if missing:
            raise MissingFramePlaneError(
                f"the render did not produce requested frame plane(s) {missing}"
            )
        extra = sorted(set(planes) - set(requested_planes))
        if extra:
            raise ValueError(f"frame planes {extra} were not requested")
        if projection is not None and projection.size != (width, height):
            raise ValueError(
                f"frame projection is {projection.size}, but the beauty is {(width, height)}"
            )
        self._width = width
        self._height = height
        self._beauty: Optional[np.ndarray] = validate_plane("beauty", image, height, width)
        self._planes: Optional[dict[str, np.ndarray]] = {
            name: validate_plane(name, planes[name], height, width) for name in requested_planes
        }
        self._requested = requested_planes
        self._projection = projection
        self._backend = str(backend)
        self._render_id = next(_RENDER_IDS)

    def _require_live(self) -> None:
        if self._planes is None:
            raise FrameReleasedError(f"MapSceneFrame #{self._render_id} was released")

    @property
    def render_id(self) -> int:
        """A process-unique, increasing identifier of the render."""
        return self._render_id

    @property
    def released(self) -> bool:
        return self._planes is None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def size(self) -> Tuple[int, int]:
        """``(width, height)`` in pixels."""
        return (self._width, self._height)

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def requested_planes(self) -> Tuple[str, ...]:
        """The AOV planes the render was asked for, in request order."""
        return self._requested

    @property
    def beauty(self) -> np.ndarray:
        self._require_live()
        assert self._beauty is not None
        return self._beauty

    def has_plane(self, name: str) -> bool:
        self._require_live()
        assert self._planes is not None
        return name in self._planes

    def plane(self, name: str) -> np.ndarray:
        """The named plane. A plane that was not requested raises explicitly."""
        self._require_live()
        assert self._planes is not None
        if name == "beauty":
            return self.beauty
        try:
            return self._planes[name]
        except KeyError:
            raise MissingFramePlaneError(
                f"frame plane {name!r} was not requested for render #{self._render_id}; "
                f"requested: {list(self._requested)}"
            ) from None

    @property
    def albedo(self) -> np.ndarray:
        return self.plane("albedo")

    @property
    def normal(self) -> np.ndarray:
        return self.plane("normal")

    @property
    def depth(self) -> np.ndarray:
        return self.plane("depth")

    @property
    def projection(self) -> TerrainFrameProjection:
        """The terrain projection of this frame (present for native terrain frames)."""
        self._require_live()
        if self._projection is None:
            raise MissingFramePlaneError(
                f"render #{self._render_id} ({self._backend}) carries no terrain projection"
            )
        return self._projection

    def release(self) -> None:
        """Drop the buffers and the projection now. Later reads raise `FrameReleasedError`."""
        self._beauty = None
        self._planes = None
        self._projection = None

    def __repr__(self) -> str:
        state = "released" if self.released else f"planes={list(self._requested)}"
        return f"MapSceneFrame(#{self._render_id}, {self._width}x{self._height}, {state})"


__all__ = [
    "DEPTH_BACKGROUND",
    "FRAME_PLANES",
    "FRAME_RESULT_VERSION",
    "FrameReleasedError",
    "MapSceneFrame",
    "MissingFramePlaneError",
    "PLANE_SPECS",
    "PlaneSpec",
    "TerrainFrameProjection",
    "validate_plane",
]
