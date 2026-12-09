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
frame, whether or not any AOV was exported. A render served from the
ANAMNESIS frame cache publishes a frame too (``replayed`` is ``True``): its
beauty is the replayed image and its projection is rebuilt from the same
recipe, camera, terrain and output size, so it projects exactly as the render
that first produced the image. A replay carries no AOV planes, because a
cacheable render requests none.

Crop and roll (`FrameView`): `MapSceneFrame.view` returns a derived frame
whose planes are resampled into a cropped and/or rolled image, and whose
projection maps terrain points into that same image. The roll turns the image
clockwise on screen about the centre of the crop, with the convention of an
affine "output pixel samples the source" transform::

    x_source = c * X + s * Y + tx        y_source = -s * X + c * Y + ty

for ``c = cos(roll)``, ``s = sin(roll)``, centred so the crop centre lands on
the output centre. Pixel coordinates are continuous, origin at the top-left
corner of the image, pixel centres at ``+0.5``.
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


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class FrameView:
    """A crop followed by a roll of a ``source_size`` image into ``size``.

    ``crop`` is ``(x, y, width, height)`` in source pixels (``None`` keeps the
    whole image). ``roll_deg`` turns the cropped image clockwise on screen
    about its centre; ``size`` is the ``(width, height)`` of the result, whose
    centre receives the crop centre (default: the crop size).
    """

    source_size: Tuple[int, int]
    crop: Optional[Tuple[int, int, int, int]] = None
    roll_deg: float = 0.0
    size: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        if len(self.source_size) != 2:
            raise ValueError("source_size is (width, height)")
        source_w = _positive_int(self.source_size[0], "source width")
        source_h = _positive_int(self.source_size[1], "source height")
        object.__setattr__(self, "source_size", (source_w, source_h))
        if self.crop is None:
            crop = (0, 0, source_w, source_h)
        else:
            if len(self.crop) != 4:
                raise ValueError("crop is (x, y, width, height)")
            for name, value in (("crop x", self.crop[0]), ("crop y", self.crop[1])):
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
                    raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
            crop = (int(self.crop[0]), int(self.crop[1]), _positive_int(self.crop[2], "crop width"),
                    _positive_int(self.crop[3], "crop height"))
            if crop[0] + crop[2] > source_w or crop[1] + crop[3] > source_h:
                raise ValueError(f"crop {crop} exceeds the {source_w}x{source_h} frame")
        object.__setattr__(self, "crop", crop)
        if isinstance(self.roll_deg, bool):
            raise ValueError("roll_deg must be a finite number of degrees")
        roll = float(self.roll_deg)
        if not np.isfinite(roll):
            raise ValueError(f"roll_deg must be finite, got {self.roll_deg!r}")
        object.__setattr__(self, "roll_deg", roll)
        if self.size is None:
            size = (crop[2], crop[3])
        else:
            if len(self.size) != 2:
                raise ValueError("size is (width, height)")
            size = (_positive_int(self.size[0], "view width"), _positive_int(self.size[1], "view height"))
        object.__setattr__(self, "size", size)

    def _terms(self) -> Tuple[float, float, float, float, float, float]:
        assert self.crop is not None and self.size is not None
        x0, y0, crop_w, crop_h = self.crop
        angle = np.radians(self.roll_deg)
        c, s = float(np.cos(angle)), float(np.sin(angle))
        return c, s, x0 + crop_w / 2.0, y0 + crop_h / 2.0, self.size[0] / 2.0, self.size[1] / 2.0

    def forward(self, x: Any, y: Any) -> Tuple[Any, Any]:
        """Map source pixel coordinates to view pixel coordinates."""
        c, s, cx, cy, ox, oy = self._terms()
        dx, dy = np.asarray(x, dtype=np.float64) - cx, np.asarray(y, dtype=np.float64) - cy
        return c * dx - s * dy + ox, s * dx + c * dy + oy

    def inverse(self, x: Any, y: Any) -> Tuple[Any, Any]:
        """Map view pixel coordinates back to source pixel coordinates."""
        c, s, cx, cy, ox, oy = self._terms()
        dx, dy = np.asarray(x, dtype=np.float64) - ox, np.asarray(y, dtype=np.float64) - oy
        return c * dx + s * dy + cx, -s * dx + c * dy + cy

    def sample(self, array: Any, *, nearest: bool, background: Any = 0) -> np.ndarray:
        """Resample a ``(H, W[, C])`` source image into this view.

        Every view pixel centre is mapped back to the source; outside the
        source it takes ``background``. ``nearest`` takes the source pixel that
        contains the point (for AOV planes, which must not blend across
        silhouettes). Otherwise samples are bilinear between source pixel
        centres, clamped at the edge, and integer images round to nearest.
        """
        source = np.asarray(array)
        height, width = source.shape[0], source.shape[1]
        if (width, height) != self.source_size:
            raise ValueError(f"view expects a {self.source_size} source, got {(width, height)}")
        assert self.size is not None
        out_w, out_h = self.size
        grid_x, grid_y = np.meshgrid(np.arange(out_w, dtype=np.float64) + 0.5,
                                     np.arange(out_h, dtype=np.float64) + 0.5)
        sx, sy = self.inverse(grid_x, grid_y)
        # Snap round-off (cos 90 deg is 6e-17, not 0) so exact pixel maps stay exact.
        sx, sy = np.round(sx, 9), np.round(sy, 9)
        inside = (sx >= 0.0) & (sx < width) & (sy >= 0.0) & (sy < height)
        result = np.empty((out_h, out_w) + source.shape[2:], dtype=source.dtype)
        result[...] = np.asarray(background, dtype=source.dtype)
        if nearest:
            ix = np.clip(np.floor(sx).astype(np.int64), 0, width - 1)
            iy = np.clip(np.floor(sy).astype(np.int64), 0, height - 1)
            result[inside] = source[iy[inside], ix[inside]]
            return result
        fx, fy = np.clip(sx - 0.5, 0.0, width - 1.0), np.clip(sy - 0.5, 0.0, height - 1.0)
        x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        wx, wy = fx - x0, fy - y0
        if source.ndim == 3:
            wx, wy = wx[..., None], wy[..., None]
        values = source.astype(np.float64)
        top = values[y0, x0] * (1.0 - wx) + values[y0, x1] * wx
        bottom = values[y1, x0] * (1.0 - wx) + values[y1, x1] * wx
        blended = top * (1.0 - wy) + bottom * wy
        if np.issubdtype(source.dtype, np.integer):
            info = np.iinfo(source.dtype)
            blended = np.clip(np.floor(blended + 0.5), info.min, info.max)
        result[inside] = blended[inside].astype(source.dtype)
        return result


class TerrainFrameProjection:
    """The terrain projection one render drew with.

    Wraps the exact native ``TerrainRenderParams`` of the frame and the camera
    route it used, so projected points match the frame's pixels. ``uv`` follows
    the terrain grid (``u`` east, ``v`` south, row 0 north), ``height`` is the
    raw DEM sample and ``offset`` an extra elevation, in the units of the
    heightmap the frame rendered.
    """

    def __init__(
        self, params: Any, *, width: int, height: int, shared_frame: bool, view: Optional[FrameView] = None,
    ) -> None:
        if not callable(getattr(params, "project_terrain_points", None)):
            raise ValueError("terrain projection requires native TerrainRenderParams")
        self._params = params
        self.shared_frame = bool(shared_frame)
        #: The size of the rendered frame, before any `FrameView`.
        self.frame_size = (int(width), int(height))
        if view is not None and view.source_size != self.frame_size:
            raise ValueError(f"view source {view.source_size} is not the {self.frame_size} frame")
        #: The crop and roll applied after the render, or ``None``.
        self.frame_view = view
        assert view is None or view.size is not None
        self.width, self.height = view.size if view is not None else self.frame_size
        # The renderer may draw at a larger internal size (outputs under 64 px
        # render at 64 and are resampled); native points are in that space.
        render_size = getattr(params, "size_px", None)
        render_width, render_height = (
            (int(render_size[0]), int(render_size[1])) if render_size is not None else self.frame_size
        )
        self.render_size = (max(1, render_width), max(1, render_height))
        self._scale = (self.frame_size[0] / self.render_size[0], self.frame_size[1] / self.render_size[1])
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
        result: list[Optional[Tuple[float, float, float]]] = []
        for item in projected:
            if item is None:
                result.append(None)
                continue
            x, y = float(item[0]) * sx, float(item[1]) * sy
            if self.frame_view is not None:
                vx, vy = self.frame_view.forward(x, y)
                x, y = float(vx), float(vy)
            result.append((x, y, float(item[2])))
        return result

    def view(self, view: FrameView) -> "TerrainFrameProjection":
        """This projection seen through ``view`` (a crop and roll of the frame).

        ``view.source_size`` must be the size of the image this projection
        currently describes; views compose by applying the new one last.
        """
        if not isinstance(view, FrameView):
            raise TypeError("view must be a FrameView")
        if view.source_size != self.size:
            raise ValueError(f"view source {view.source_size} is not this {self.size} projection")
        if self.frame_view is None:
            composed = view
        else:
            composed = _ComposedView(self.frame_view, view)
        return TerrainFrameProjection(self._params, width=self.frame_size[0], height=self.frame_size[1],
                                      shared_frame=self.shared_frame, view=composed)

    def normalized_depth(self, device_depth: float) -> float:
        """Convert a projected device depth to the depth plane's normalized value."""
        if self.clip is None:
            raise ValueError("this projection carries no clip range")
        near, far = self.clip
        linear = near * far / max(1e-12, far - float(device_depth) * (far - near))
        return min(1.0, max(0.0, (linear - near) / max(far - near, 1e-12)))

    def __repr__(self) -> str:
        view = "" if self.frame_view is None else f", view={self.frame_view}"
        return (f"TerrainFrameProjection({self.width}x{self.height}, camera_mode={self.camera_mode!r}, "
                f"shared_frame={self.shared_frame}, clip={self.clip}{view})")


class _ComposedView(FrameView):
    """Two views applied in order (``first``, then ``second``)."""

    def __init__(self, first: FrameView, second: FrameView) -> None:
        if first.size != second.source_size:
            raise ValueError("views do not chain: the second view's source is not the first view's output")
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "source_size", first.source_size)
        object.__setattr__(self, "crop", None)
        object.__setattr__(self, "roll_deg", first.roll_deg + second.roll_deg)
        object.__setattr__(self, "size", second.size)

    def forward(self, x: Any, y: Any) -> Tuple[Any, Any]:
        return self.second.forward(*self.first.forward(x, y))

    def inverse(self, x: Any, y: Any) -> Tuple[Any, Any]:
        return self.first.inverse(*self.second.inverse(x, y))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, _ComposedView) and self.first == other.first  # type: ignore[attr-defined]
                and self.second == other.second)  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((self.first, self.second))  # type: ignore[attr-defined]

    def __repr__(self) -> str:
        return f"_ComposedView({self.first!r}, {self.second!r})"  # type: ignore[attr-defined]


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
        replayed: bool = False,
        frame_view: Optional[FrameView] = None,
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
        self._replayed = bool(replayed)
        self._frame_view = frame_view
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
    def replayed(self) -> bool:
        """``True`` when the image was served from the frame cache, not drawn now."""
        return self._replayed

    @property
    def frame_view(self) -> Optional[FrameView]:
        """The crop and roll this frame was derived with (`MapSceneFrame.view`), or ``None``."""
        return self._frame_view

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

    def view(
        self,
        *,
        crop: Optional[Tuple[int, int, int, int]] = None,
        roll_deg: float = 0.0,
        size: Optional[Tuple[int, int]] = None,
    ) -> "MapSceneFrame":
        """A new frame: this one cropped, rolled clockwise by ``roll_deg`` and fit into ``size``.

        The beauty is sampled bilinearly. Every AOV plane takes the nearest
        source pixel, so each keeps its declared conventions: no sample blends
        terrain with the background sentinel, and normals stay unit length.
        Pixels that fall outside this frame hold each plane's background value
        (transparent beauty, ``0`` planes). The projection maps terrain points
        into the new image. This frame is left unchanged.
        """
        self._require_live()
        assert self._beauty is not None and self._planes is not None
        view = FrameView(source_size=self.size, crop=crop, roll_deg=roll_deg, size=size)
        planes = {
            name: view.sample(array, nearest=True, background=0)
            for name, array in self._planes.items()
        }
        projection = None if self._projection is None else self._projection.view(view)
        composed = view if self._frame_view is None else _ComposedView(self._frame_view, view)
        return MapSceneFrame(
            beauty=view.sample(self._beauty, nearest=False, background=0),
            planes=planes,
            requested=self._requested,
            projection=projection,
            backend=self._backend,
            replayed=self._replayed,
            frame_view=composed,
        )

    def release(self) -> None:
        """Drop the buffers and the projection now. Later reads raise `FrameReleasedError`."""
        self._beauty = None
        self._planes = None
        self._projection = None

    def __repr__(self) -> str:
        state = "released" if self.released else f"planes={list(self._requested)}"
        replay = ", replayed" if self._replayed else ""
        return f"MapSceneFrame(#{self._render_id}, {self._width}x{self._height}, {state}{replay})"


__all__ = [
    "DEPTH_BACKGROUND",
    "FRAME_PLANES",
    "FRAME_RESULT_VERSION",
    "FrameReleasedError",
    "FrameView",
    "MapSceneFrame",
    "MissingFramePlaneError",
    "PLANE_SPECS",
    "PlaneSpec",
    "TerrainFrameProjection",
    "validate_plane",
]
