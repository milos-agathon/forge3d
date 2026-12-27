from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable as _Callable, Iterable, Sequence, TypeVar as _TypeVar

import numpy as np

from ._checks import reject_if as _reject_if
from .geometry import MeshBuffers, _mesh_to_py


def _as_float32_2d(array: np.ndarray, expected_cols: int, *, name: str) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(f"{name} must have shape (N, {expected_cols})")
    return np.ascontiguousarray(arr)


def _as_color(color: Sequence[float]) -> tuple[float, float, float, float]:
    _reject_if(len(color) != 4, "color must contain 4 float components")
    values = tuple(float(component) for component in color)
    if not all(np.isfinite(component) for component in values):
        raise ValueError("color must contain only finite float components")
    return values  # type: ignore[return-value]


def _positive_finite_or_none(value: float | None, *, name: str) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite float when provided")
    return value


def _non_negative_finite(value: float, *, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float")
    return value


def _positive_finite(value: float, *, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite float")
    return value


def _unit_interval(value: float, *, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0]")
    return value


def _validate_lod_distances(levels: Sequence["TerrainScatterLevel"]) -> None:
    previous_max_distance = 0.0
    for index, level in enumerate(levels):
        max_distance = _positive_finite_or_none(
            level.max_distance,
            name=f"levels[{index}].max_distance",
        )
        if max_distance is None:
            _reject_if(index != len(levels) - 1, "only the final LOD level may omit max_distance")
            continue
        if max_distance <= previous_max_distance:
            raise ValueError("LOD max_distance values must be strictly increasing")
        previous_max_distance = max_distance


def bilinear_sample(field: np.ndarray, row: float, col: float) -> float:
    arr = np.asarray(field, dtype=np.float32)
    _reject_if(arr.ndim != 2, "bilinear_sample field must be a 2D array")

    max_row = max(arr.shape[0] - 1, 0)
    max_col = max(arr.shape[1] - 1, 0)
    row = float(np.clip(row, 0.0, max_row))
    col = float(np.clip(col, 0.0, max_col))

    row0 = int(np.floor(row))
    col0 = int(np.floor(col))
    row1 = min(row0 + 1, max_row)
    col1 = min(col0 + 1, max_col)

    tr = row - row0
    tc = col - col0

    v00 = float(arr[row0, col0])
    v01 = float(arr[row0, col1])
    v10 = float(arr[row1, col0])
    v11 = float(arr[row1, col1])

    if not all(np.isfinite(v) for v in (v00, v01, v10, v11)):
        taps = zip((v00, v01, v10, v11),
                   ((1-tr)*(1-tc), (1-tr)*tc, tr*(1-tc), tr*tc))
        valid = [(v,w) for v,w in taps if np.isfinite(v)]
        support = sum(w for _,w in valid)
        return sum(v*w for v,w in valid)/support if support >= 0.5 else float("nan")
    top = (1.0 - tc) * v00 + tc * v01
    bottom = (1.0 - tc) * v10 + tc * v11
    return float((1.0 - tr) * top + tr * bottom)


def make_transform_row_major(
    translation: Sequence[float],
    *,
    yaw_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    _reject_if(len(translation) != 3, "translation must contain 3 float components")
    tx, ty, tz = (float(value) for value in translation)
    scale = float(scale)
    yaw = np.deg2rad(float(yaw_deg))
    cos_yaw = float(np.cos(yaw))
    sin_yaw = float(np.sin(yaw))
    return np.asarray(
        [
            [cos_yaw * scale, 0.0, sin_yaw * scale, tx],
            [0.0, scale, 0.0, ty],
            [-sin_yaw * scale, 0.0, cos_yaw * scale, tz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    ).reshape(16)


_WIND_FLOAT_FIELDS = (
    "direction_deg", "speed", "amplitude", "rigidity", "bend_start", "bend_extent",
    "gust_strength", "gust_frequency", "fade_start", "fade_end",
)


@dataclass(frozen=True)
class ScatterWindSettings:
    """Per-batch wind animation controls for scatter vegetation."""

    enabled: bool = False
    direction_deg: float = 0.0
    speed: float = 1.0
    amplitude: float = 0.0
    rigidity: float = 0.5
    bend_start: float = 0.0
    bend_extent: float = 1.0
    gust_strength: float = 0.0
    gust_frequency: float = 0.3
    fade_start: float = 0.0
    fade_end: float = 0.0

    def __post_init__(self) -> None:
        # Normalize all fields to plain Python scalars (np.float32 â†’ float, np.bool_ â†’ bool)
        # so json.dumps in the viewer path does not choke on NumPy types.
        object.__setattr__(self, "enabled", bool(self.enabled))
        for _field_name in _WIND_FLOAT_FIELDS:
            object.__setattr__(self, _field_name, float(getattr(self, _field_name)))

        # Finite checks for all float fields
        for _field_name in _WIND_FLOAT_FIELDS:
            if not np.isfinite(getattr(self, _field_name)):
                raise ValueError(f"{_field_name} must be finite")

        for name in ("speed", "amplitude"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("rigidity", "bend_start"):
            if not (0.0 <= getattr(self, name) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        _reject_if(self.bend_extent <= 0.0, "bend_extent must be > 0")
        for name in ("gust_strength", "gust_frequency", "fade_start", "fade_end"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class TerrainScatterFilters:
    min_slope_deg: float | None = None
    max_slope_deg: float | None = None
    min_elevation: float | None = None
    max_elevation: float | None = None


class TerrainScatterSource:
    def __init__(
        self,
        heightmap: np.ndarray,
        *,
        z_scale: float = 1.0,
        terrain_width: float | None = None,
    ) -> None:
        from ._raster_sampling import height_array
        heights = height_array(heightmap)
        _reject_if(heights.ndim != 2, "heightmap must be a 2D float32 array")
        _reject_if(heights.size == 0, "heightmap must not be empty")

        finite = heights[np.isfinite(heights)]
        _reject_if(finite.size == 0, "heightmap must contain at least one finite sample")
        heights = np.where(np.isfinite(heights), heights, np.nan)

        self.heightmap = np.ascontiguousarray(heights)
        self.z_scale = float(z_scale)
        if not np.isfinite(self.z_scale) or self.z_scale <= 0.0:
            raise ValueError("z_scale must be a positive finite float")
        self.height = int(self.heightmap.shape[0])
        self.width = int(self.heightmap.shape[1])
        self.terrain_width = float(terrain_width) if terrain_width is not None else float(max(self.heightmap.shape))
        if not np.isfinite(self.terrain_width) or self.terrain_width <= 0.0:
            raise ValueError("terrain_width must be a positive finite float")
        self.min_height = float(finite.min())
        self.max_height = float(finite.max())

        with np.errstate(over="ignore", invalid="ignore"):
            scaled_heights = (self.heightmap - self.min_height) * self.z_scale
        if not np.all(np.isfinite(scaled_heights[np.isfinite(heights)])):
            raise ValueError("z_scale produces non-finite scaled heights")
        self._scaled_heights = np.ascontiguousarray(scaled_heights)
        x_step = self.terrain_width / max(self.width - 1, 1)
        z_step = self.terrain_width / max(self.height - 1, 1)
        if finite.size == heights.size:
            dz_dz, dz_dx = np.gradient(self._scaled_heights, z_step, x_step)
        else:
            from ._raster_sampling import gradient
            dz_dz, dz_dx = gradient(self._scaled_heights)
            dz_dz /= z_step
            dz_dx /= x_step
        slope = np.degrees(np.arctan(np.sqrt(dz_dx * dz_dx + dz_dz * dz_dz)))
        self._slope_degrees = np.ascontiguousarray(slope.astype(np.float32))

    @property
    def slope_degrees(self) -> np.ndarray:
        return self._slope_degrees

    @property
    def normalized_elevation(self) -> np.ndarray:
        span = max(self.max_height - self.min_height, 1e-6)
        return np.ascontiguousarray(((self.heightmap - self.min_height) / span).astype(np.float32))

    def contract_to_pixel(self, x: float, z: float) -> tuple[float, float]:
        row = (float(z) / max(self.terrain_width, 1e-6)) * max(self.height - 1, 1)
        col = (float(x) / max(self.terrain_width, 1e-6)) * max(self.width - 1, 1)
        return row, col

    def pixel_to_contract_xz(self, row: float, col: float) -> tuple[float, float]:
        x = (float(col) / max(self.width - 1, 1)) * self.terrain_width
        z = (float(row) / max(self.height - 1, 1)) * self.terrain_width
        return (float(x), float(z))

    def pixel_to_contract(self, row: float, col: float) -> tuple[float, float, float]:
        x, z = self.pixel_to_contract_xz(row, col)
        y = bilinear_sample(self._scaled_heights, row, col)
        return (float(x), float(y), float(z))

    def sample_height(self, row: float, col: float) -> float:
        return bilinear_sample(self.heightmap, row, col)

    def sample_scaled_height(self, row: float, col: float) -> float:
        return bilinear_sample(self._scaled_heights, row, col)

    def sample_slope_degrees(self, row: float, col: float) -> float:
        return bilinear_sample(self._slope_degrees, row, col)


def viewer_orbit_radius(
    source_or_width: TerrainScatterSource | float,
    *,
    scale: float = 1.9,
    minimum: float = 5.0,
) -> float:
    """Return a terrain-viewer orbit radius in terrain-width units."""
    if isinstance(source_or_width, TerrainScatterSource):
        terrain_width = source_or_width.terrain_width
    else:
        terrain_width = float(source_or_width)

    scale = float(scale)
    minimum = float(minimum)
    if not np.isfinite(terrain_width) or terrain_width <= 0.0:
        raise ValueError("terrain_width must be a positive finite float")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a positive finite float")
    if not np.isfinite(minimum) or minimum < 0.0:
        raise ValueError("minimum must be a non-negative finite float")
    return float(max(terrain_width * scale, minimum))


@dataclass(frozen=True)
class HLODPolicy:
    """Configuration for HLOD cluster generation."""
    hlod_distance: float
    cluster_radius: float
    simplify_ratio: float = 0.1


@dataclass(frozen=True)
class TerrainScatterLevel:
    mesh: MeshBuffers
    max_distance: float | None = None


_BLEND_FIELDS = {"bury_depth": _non_negative_finite, "fade_distance": _positive_finite}
_CONTACT_FIELDS = {"distance": _positive_finite, "strength": _unit_interval, "vertical_weight": _unit_interval}


def _normalize_effect(settings: Any, prefix: str, fields: dict[str, _Callable[..., float]]) -> None:
    object.__setattr__(settings, "enabled", bool(settings.enabled))
    for name, validate in fields.items():
        value = validate(getattr(settings, name), name=f"{prefix}.{name}")
        object.__setattr__(settings, name, value)


def _effect_dict(settings: Any, fields: Iterable[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"enabled": bool(settings.enabled)}
    for name in fields:
        result[name] = float(getattr(settings, name))
    return result


@dataclass(frozen=True)
class TerrainMeshBlendSettings:
    enabled: bool = False
    bury_depth: float = 0.75
    fade_distance: float = 2.5

    def __post_init__(self) -> None:
        _normalize_effect(self, "terrain_blend", _BLEND_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        return _effect_dict(self, _BLEND_FIELDS)


@dataclass(frozen=True)
class TerrainContactSettings:
    enabled: bool = False
    distance: float = 3.0
    strength: float = 0.35
    vertical_weight: float = 0.65

    def __post_init__(self) -> None:
        _normalize_effect(self, "terrain_contact", _CONTACT_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        return _effect_dict(self, _CONTACT_FIELDS)


_Effect = _TypeVar("_Effect", TerrainMeshBlendSettings, TerrainContactSettings)


def _coerce_effect(value: _Effect | dict[str, Any] | None, cls: type[_Effect], name: str) -> _Effect:
    if value is None:
        return cls()
    if isinstance(value, cls):
        return value
    if isinstance(value, dict):
        return cls(**value)
    raise TypeError(f"{name} must be a {cls.__name__} or dict")


@dataclass
class TerrainScatterBatch:
    levels: Sequence[TerrainScatterLevel]
    transforms: np.ndarray
    name: str | None = None
    color: Sequence[float] = (0.85, 0.85, 0.85, 1.0)
    max_draw_distance: float | None = None
    wind: ScatterWindSettings = field(default_factory=ScatterWindSettings)
    hlod: HLODPolicy | None = None
    terrain_blend: TerrainMeshBlendSettings | dict[str, Any] | None = field(
        default_factory=TerrainMeshBlendSettings
    )
    terrain_contact: TerrainContactSettings | dict[str, Any] | None = field(
        default_factory=TerrainContactSettings
    )

    def __post_init__(self) -> None:
        _reject_if(not self.levels, "TerrainScatterBatch requires at least one LOD level")
        self.transforms = _as_float32_2d(self.transforms, 16, name="transforms")
        _reject_if(not np.isfinite(self.transforms).all(), "transforms must contain only finite values")
        self.color = _as_color(self.color)
        self.max_draw_distance = _positive_finite_or_none(
            self.max_draw_distance,
            name="max_draw_distance",
        )
        self.terrain_blend = _coerce_effect(self.terrain_blend, TerrainMeshBlendSettings, "terrain_blend")
        self.terrain_contact = _coerce_effect(self.terrain_contact, TerrainContactSettings, "terrain_contact")
        _validate_lod_distances(self.levels)
        _reject_if(self.transforms.shape[0] == 0, "TerrainScatterBatch requires at least one transform")
        if not isinstance(self.wind, ScatterWindSettings):
            raise TypeError(
                f"wind must be a ScatterWindSettings instance, got {type(self.wind).__name__}"
            )
        if self.hlod is not None:
            if not isinstance(self.hlod, HLODPolicy):
                raise ValueError("hlod must be an HLODPolicy instance or None")
            if self.hlod.hlod_distance <= 0 or not np.isfinite(self.hlod.hlod_distance):
                raise ValueError("hlod_distance must be a positive finite float")
            if self.hlod.cluster_radius <= 0 or not np.isfinite(self.hlod.cluster_radius):
                raise ValueError("cluster_radius must be a positive finite float")
            if self.hlod.simplify_ratio <= 0 or self.hlod.simplify_ratio > 1.0:
                raise ValueError("simplify_ratio must be in (0.0, 1.0]")
            if self.max_draw_distance is not None and self.hlod.hlod_distance >= self.max_draw_distance:
                raise ValueError(
                    f"hlod_distance ({self.hlod.hlod_distance}) must be less than "
                    f"max_draw_distance ({self.max_draw_distance})"
                )

    @property
    def instance_count(self) -> int:
        return int(self.transforms.shape[0])

    def _wind_dict(self) -> dict[str, Any]:
        return {name: getattr(self.wind, name) for name in ("enabled", *_WIND_FLOAT_FIELDS)}

    def _batch_settings(self, color_type: type[list] | type[tuple]) -> dict[str, Any]:
        return {
            "name": self.name,
            "color": color_type(self.color),
            "max_draw_distance": self.max_draw_distance,
            "terrain_blend": self.terrain_blend.to_dict(),
            "terrain_contact": self.terrain_contact.to_dict(),
        }

    def _hlod_dict(self) -> dict[str, float] | None:
        if self.hlod is None:
            return None
        return {name: getattr(self.hlod, name) for name in ("hlod_distance", "cluster_radius", "simplify_ratio")}

    def to_native_dict(self) -> dict[str, Any]:
        payload = self._batch_settings(tuple)
        payload["transforms"] = self.transforms
        payload["levels"] = [
            {"mesh": _mesh_to_py(level.mesh), "max_distance": level.max_distance}
            for level in self.levels
        ]
        payload["wind"] = self._wind_dict()
        payload["hlod"] = self._hlod_dict()
        return payload

    def to_viewer_payload(self) -> dict[str, Any]:
        levels: list[dict[str, Any]] = []
        for level in self.levels:
            indices = np.asarray(level.mesh.indices, dtype=np.uint32).reshape(-1)
            levels.append(
                {
                    "positions": _as_float32_2d(level.mesh.positions, 3, name="mesh.positions").tolist(),
                    "normals": _as_float32_2d(level.mesh.normals, 3, name="mesh.normals").tolist()
                    if np.asarray(level.mesh.normals).size
                    else [],
                    "indices": np.ascontiguousarray(indices).tolist(),
                    "max_distance": level.max_distance,
                }
            )

        payload = self._batch_settings(list)
        payload.update(transforms=self.transforms.tolist(), levels=levels, wind=self._wind_dict())
        hlod = self._hlod_dict()
        if hlod is not None:
            payload["hlod"] = hlod
        return payload


def _passes_filters(
    source: TerrainScatterSource,
    row: float,
    col: float,
    filters: TerrainScatterFilters,
) -> bool:
    slope = source.sample_slope_degrees(row, col)
    height = source.sample_height(row, col)
    if not np.isfinite(height) or not np.isfinite(slope):
        return False

    if filters.min_slope_deg is not None and slope < float(filters.min_slope_deg):
        return False
    if filters.max_slope_deg is not None and slope > float(filters.max_slope_deg):
        return False
    if filters.min_elevation is not None and height < float(filters.min_elevation):
        return False
    if filters.max_elevation is not None and height > float(filters.max_elevation):
        return False
    return True


def _randomized_transform(
    source: TerrainScatterSource,
    row: float,
    col: float,
    *,
    rng: np.random.Generator,
    yaw_range_deg: tuple[float, float],
    scale_range: tuple[float, float],
) -> np.ndarray:
    position = source.pixel_to_contract(row, col)
    yaw = float(rng.uniform(float(yaw_range_deg[0]), float(yaw_range_deg[1])))
    scale = float(rng.uniform(float(scale_range[0]), float(scale_range[1])))
    return make_transform_row_major(position, yaw_deg=yaw, scale=scale)


def _normalize_scale_range(scale_range: tuple[float, float]) -> tuple[float, float]:
    lo = float(scale_range[0])
    hi = float(scale_range[1])
    if lo <= 0.0 or hi <= 0.0:
        raise ValueError("scale_range values must be positive")
    _reject_if(hi < lo, "scale_range must be ordered (min, max)")
    return (lo, hi)


def _normalize_spacing(spacing: float) -> float:
    spacing = float(spacing)
    _reject_if(spacing <= 0.0, "spacing must be positive")
    return spacing


def _normalize_jitter(jitter: float) -> float:
    jitter = float(jitter)
    _reject_if(jitter < 0.0, "jitter must be non-negative")
    return jitter


def _normalize_edge_margin(source: TerrainScatterSource, edge_margin: float) -> float:
    edge_margin = float(edge_margin)
    if not np.isfinite(edge_margin) or edge_margin < 0.0:
        raise ValueError("edge_margin must be a non-negative finite float")
    max_margin = max(source.terrain_width * 0.5 - 1e-6, 0.0)
    _reject_if(edge_margin > max_margin, "edge_margin must be smaller than half the terrain width")
    return edge_margin


def _inside_edge_margin(
    source: TerrainScatterSource,
    row: float,
    col: float,
    edge_margin: float,
) -> bool:
    if edge_margin <= 0.0:
        return True
    x, z = source.pixel_to_contract_xz(row, col)
    max_coord = source.terrain_width - edge_margin
    return edge_margin <= x <= max_coord and edge_margin <= z <= max_coord


def _validate_density_mask(density_mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(density_mask, dtype=np.float32)
    _reject_if(arr.ndim != 2, "density_mask must be a 2D array")
    _reject_if(arr.size == 0, "density_mask must not be empty")
    _reject_if(not np.isfinite(arr).all(), "density_mask must contain only finite values")
    return np.ascontiguousarray(arr)


def _zero_transforms_error(
    name: str,
    source: TerrainScatterSource,
    *,
    detail: str,
) -> ValueError:
    return ValueError(
        f"{name} generated zero accepted transforms on {source.width}x{source.height} terrain; "
        f"{detail}. Loosen filters, reduce edge_margin, or adjust spacing/density."
    )


def _sample_mask(mask: np.ndarray, source: TerrainScatterSource, row: float, col: float) -> float:
    mask_row = (float(row) / max(source.height - 1, 1)) * max(mask.shape[0] - 1, 1)
    mask_col = (float(col) / max(source.width - 1, 1)) * max(mask.shape[1] - 1, 1)
    return float(np.clip(bilinear_sample(mask, mask_row, mask_col), 0.0, 1.0))


def _unfiltered_transforms(source, count, rng, filters, yaw_range, scale_range, *, grid=None):
    """Batch placements that consume exactly four consecutive draws per instance."""
    if (count < 64 or type(source) is not TerrainScatterSource
            or type(filters) is not TerrainScatterFilters
            or any(value is not None for value in vars(filters).values())):
        return None
    # Keep custom sampling and coordinate conversions on the public hooks.
    if any(name in vars(source) for name in (
        "sample_height", "sample_slope_degrees", "contract_to_pixel",
        "pixel_to_contract", "pixel_to_contract_xz",
    )):
        return None
    fields = (source.heightmap, source.slope_degrees, source._scaled_heights)
    if any(type(field) is not np.ndarray or field.dtype != np.float32
           or field.shape != (source.height, source.width) for field in fields):
        return None
    if type(yaw_range) not in (tuple, list) or len(yaw_range) != 2:
        return None
    if any(type(value) not in (int, float) for value in yaw_range):
        return None
    yaw_min, yaw_max = map(float, yaw_range)
    if (not np.isfinite(yaw_max - yaw_min) or yaw_max < yaw_min
            or not np.isfinite(scale_range).all()):
        return None

    max_row, max_col = source.height - 1, source.width - 1
    if max_row < 1 or max_col < 1:
        return None
    if grid is None:
        low, high = (0.0, 0.0), (max_row, max_col)
    else:
        side, spacing, jitter = grid
        if not np.isfinite(2.0 * jitter):
            return None
        low, high = (-jitter, -jitter), (jitter, jitter)

    # A missing tap may reject a candidate, changing the draw order. Restore
    # the initial generator state before handing that case to the scalar loop.
    initial = rng.bit_generator.state
    transforms = np.zeros((count, 16), dtype=np.float32)
    for first in range(0, count, 4096):
        block = transforms[first:first + 4096]
        a, b, yaw, scale = rng.uniform(
            (*low, yaw_min, scale_range[0]), (*high, yaw_max, scale_range[1]),
            size=(len(block), 4),
        ).T
        if grid is None:
            row, col = a, b
        else:
            indices = np.arange(first, first + len(block))
            x = np.clip((indices % side + 0.5) * spacing + a, 0.0, source.terrain_width)
            z = np.clip((indices // side + 0.5) * spacing + b, 0.0, source.terrain_width)
            row = (z / max(source.terrain_width, 1e-6)) * max_row
            col = (x / max(source.terrain_width, 1e-6)) * max_col

        r, c = row.astype(np.intp), col.astype(np.intp)
        r1, c1 = np.minimum(r + 1, max_row), np.minimum(c + 1, max_col)
        taps = ((r, c), (r, c1), (r1, c), (r1, c1))
        if any(not np.isfinite(field[tap]).all() for field in fields for tap in taps):
            rng.bit_generator.state = initial
            return None
        # Match the order of the scalar bilinear_sample operations in float64.
        tr, tc = row - r, col - c
        v00, v01, v10, v11 = (source._scaled_heights[tap].astype(np.float64) for tap in taps)
        top = (1.0 - tc) * v00 + tc * v01
        bottom = (1.0 - tc) * v10 + tc * v11
        angle = np.deg2rad(yaw)
        block[:, 0] = block[:, 10] = np.cos(angle) * scale
        block[:, 2] = np.sin(angle) * scale
        block[:, 8] = -block[:, 2]
        block[:, 5] = scale
        block[:, 3] = (col / max_col) * source.terrain_width
        block[:, 7] = (1.0 - tr) * top + tr * bottom
        block[:, 11] = (row / max_row) * source.terrain_width
        block[:, 15] = 1.0
    return transforms


def seeded_random_transforms(
    source: TerrainScatterSource,
    *,
    count: int,
    seed: int,
    filters: TerrainScatterFilters | None = None,
    yaw_range_deg: tuple[float, float] = (0.0, 360.0),
    scale_range: tuple[float, float] = (1.0, 1.0),
    edge_margin: float = 0.0,
    max_attempts: int | None = None,
) -> np.ndarray:
    count = int(count)
    _reject_if(count <= 0, "count must be positive")

    filters = filters or TerrainScatterFilters()
    scale_range = _normalize_scale_range(scale_range)
    edge_margin = _normalize_edge_margin(source, edge_margin)
    rng = np.random.default_rng(int(seed))
    limit = int(max_attempts) if max_attempts is not None else max(count * 10, count + 1)
    _reject_if(limit <= 0, "max_attempts must be positive when provided")

    if not edge_margin and limit >= count:
        batched = _unfiltered_transforms(source, count, rng, filters, yaw_range_deg, scale_range)
        if batched is not None:
            return batched

    transforms: list[np.ndarray] = []
    attempts = 0
    while len(transforms) < count and attempts < limit:
        row = float(rng.uniform(0.0, max(source.height - 1, 1)))
        col = float(rng.uniform(0.0, max(source.width - 1, 1)))
        attempts += 1
        if not _passes_filters(source, row, col, filters):
            continue
        if not _inside_edge_margin(source, row, col, edge_margin):
            continue
        transforms.append(
            _randomized_transform(
                source,
                row,
                col,
                rng=rng,
                yaw_range_deg=yaw_range_deg,
                scale_range=scale_range,
            )
        )

    if not transforms:
        raise _zero_transforms_error(
            "seeded_random_transforms",
            source,
            detail=f"accepted 0 of {attempts} attempts",
        )

    if len(transforms) < count:
        raise ValueError(
            f"seeded_random_transforms accepted only {len(transforms)} of {count} requested "
            f"transforms after {attempts} attempts on {source.width}x{source.height} terrain. "
            f"Loosen filters, reduce edge_margin, or increase max_attempts."
        )

    return np.ascontiguousarray(np.vstack(transforms).astype(np.float32))


def grid_jitter_transforms(
    source: TerrainScatterSource,
    *,
    spacing: float,
    seed: int,
    jitter: float = 0.5,
    filters: TerrainScatterFilters | None = None,
    yaw_range_deg: tuple[float, float] = (0.0, 360.0),
    scale_range: tuple[float, float] = (1.0, 1.0),
    edge_margin: float = 0.0,
) -> np.ndarray:
    spacing = _normalize_spacing(spacing)
    jitter = _normalize_jitter(jitter)
    return _grid_transforms(source, spacing, jitter, seed, filters, yaw_range_deg, scale_range, edge_margin)


def mask_density_transforms(
    source: TerrainScatterSource,
    density_mask: np.ndarray,
    *,
    spacing: float,
    seed: int,
    jitter: float = 0.5,
    density_scale: float = 1.0,
    filters: TerrainScatterFilters | None = None,
    yaw_range_deg: tuple[float, float] = (0.0, 360.0),
    scale_range: tuple[float, float] = (1.0, 1.0),
    edge_margin: float = 0.0,
) -> np.ndarray:
    spacing = _normalize_spacing(spacing)
    jitter = _normalize_jitter(jitter)
    density_scale = float(density_scale)
    _reject_if(density_scale < 0.0, "density_scale must be non-negative")

    density_mask = _validate_density_mask(density_mask)
    return _grid_transforms(
        source, spacing, jitter, seed, filters, yaw_range_deg, scale_range, edge_margin,
        density_mask=density_mask, density_scale=density_scale,
    )


def _grid_transforms(
    source: TerrainScatterSource,
    spacing: float,
    jitter: float,
    seed: int,
    filters: TerrainScatterFilters | None,
    yaw_range_deg: tuple[float, float],
    scale_range: tuple[float, float],
    edge_margin: float,
    *,
    density_mask: np.ndarray | None = None,
    density_scale: float = 1.0,
) -> np.ndarray:
    filters = filters or TerrainScatterFilters()
    scale_range = _normalize_scale_range(scale_range)
    edge_margin = _normalize_edge_margin(source, edge_margin)
    rng = np.random.default_rng(int(seed))
    half_jitter = spacing * 0.5 * jitter
    cells = int(np.ceil(source.terrain_width / spacing))

    if density_mask is None and not edge_margin:
        # The final cell in either dimension may have its centre outside the grid.
        side = cells - int((cells - 0.5) * spacing > source.terrain_width)
        batched = _unfiltered_transforms(
            source, side * side, rng, filters, yaw_range_deg, scale_range,
            grid=(side, spacing, half_jitter),
        )
        if batched is not None:
            return batched

    transforms: list[np.ndarray] = []
    for z_index in range(cells):
        for x_index in range(cells):
            x = (x_index + 0.5) * spacing
            z = (z_index + 0.5) * spacing
            if x > source.terrain_width or z > source.terrain_width:
                continue
            x = float(np.clip(x + rng.uniform(-half_jitter, half_jitter), 0.0, source.terrain_width))
            z = float(np.clip(z + rng.uniform(-half_jitter, half_jitter), 0.0, source.terrain_width))
            row, col = source.contract_to_pixel(x, z)
            if not _inside_edge_margin(source, row, col, edge_margin):
                continue
            if density_mask is not None:
                density = np.clip(_sample_mask(density_mask, source, row, col) * density_scale, 0.0, 1.0)
                if float(rng.random()) > float(density):
                    continue
            if not _passes_filters(source, row, col, filters):
                continue
            transforms.append(
                _randomized_transform(
                    source,
                    row,
                    col,
                    rng=rng,
                    yaw_range_deg=yaw_range_deg,
                    scale_range=scale_range,
                )
            )

    if not transforms:
        raise _zero_transforms_error(
            "mask_density_transforms" if density_mask is not None else "grid_jitter_transforms",
            source,
            detail=f"accepted 0 of {cells * cells} grid cells at spacing={spacing:g}",
        )

    return np.ascontiguousarray(np.vstack(transforms).astype(np.float32))


def auto_lod_levels(
    mesh,  # MeshBuffers from forge3d.geometry
    *,
    lod_count: int = 3,
    lod_distances: list[float | None] | None = None,
    ratios: list[float] | None = None,
    draw_distance: float | None = None,
    min_triangles: int = 8,
) -> list[TerrainScatterLevel]:
    """Generate LOD levels from one high-detail mesh."""
    from forge3d.geometry import generate_lod_chain

    _reject_if(lod_count < 1, "lod_count must be >= 1")

    # Resolve ratios: geometric series in (0, 1] with guaranteed strict descent.
    # For N levels, space ratios evenly in log space between 1.0 and a minimum
    # floor (0.01). E.g. lod_count=6 â†’ [1.0, 0.398, 0.158, 0.063, 0.025, 0.01].
    if ratios is None:
        ratios = [1.0]
        if lod_count > 1:
            min_ratio = 0.01
            for i in range(1, lod_count):
                # Linearly interpolate the exponent between 0 and log(min_ratio)
                t = i / (lod_count - 1)
                r = float(10.0 ** (t * np.log10(min_ratio)))
                ratios.append(max(r, min_ratio))
    if len(ratios) != lod_count:
        raise ValueError(f"ratios length ({len(ratios)}) must equal lod_count ({lod_count})")

    # Generate LOD chain
    chain = generate_lod_chain(mesh, ratios, min_triangles=min_triangles)
    actual_count = len(chain)

    # Resolve distances
    if lod_distances is not None:
        if len(lod_distances) != lod_count:
            raise ValueError(
                f"lod_distances length ({len(lod_distances)}) must equal lod_count ({lod_count})"
            )
        distances = list(lod_distances[:actual_count])
    elif draw_distance is not None:
        geo_ratio = 0.33
        distances = []
        for i in range(actual_count):
            if i == actual_count - 1:
                distances.append(None)
            else:
                d = draw_distance * geo_ratio ** (actual_count - 1 - i)
                distances.append(float(d))
    else:
        default_dists = [30.0, 100.0, 300.0, 600.0, 1000.0]
        distances = []
        for i in range(actual_count):
            if i == actual_count - 1:
                distances.append(None)
            elif i < len(default_dists):
                distances.append(default_dists[i])
            else:
                distances.append(None)

    # Ensure final is open-ended
    if distances and distances[-1] is not None:
        distances[-1] = None

    # Build levels
    levels = []
    for i, lod_mesh in enumerate(chain):
        max_dist = distances[i] if i < len(distances) else None
        levels.append(TerrainScatterLevel(mesh=lod_mesh, max_distance=max_dist))

    return levels


def serialize_batches_for_native(batches: Iterable[TerrainScatterBatch]) -> list[dict[str, Any]]:
    return [batch.to_native_dict() for batch in batches]


def serialize_batches_for_viewer(batches: Iterable[TerrainScatterBatch]) -> list[dict[str, Any]]:
    return [batch.to_viewer_payload() for batch in batches]


def apply_to_renderer(renderer: Any, batches: Iterable[TerrainScatterBatch]) -> None:
    renderer.set_scatter_batches(serialize_batches_for_native(batches))


def clear_renderer(renderer: Any) -> None:
    renderer.clear_scatter_batches()


def apply_to_viewer(viewer: Any, batches: Iterable[TerrainScatterBatch]) -> None:
    payload = serialize_batches_for_viewer(batches)
    if hasattr(viewer, "set_terrain_scatter"):
        viewer.set_terrain_scatter(payload)
        return
    viewer.send_ipc({"cmd": "set_terrain_scatter", "batches": payload})


def clear_viewer(viewer: Any) -> None:
    if hasattr(viewer, "clear_terrain_scatter"):
        viewer.clear_terrain_scatter()
        return
    viewer.send_ipc({"cmd": "clear_terrain_scatter"})


__all__ = [
    "ScatterWindSettings",
    "HLODPolicy",
    "TerrainScatterBatch",
    "TerrainContactSettings",
    "TerrainScatterFilters",
    "TerrainScatterLevel",
    "TerrainMeshBlendSettings",
    "TerrainScatterSource",
    "apply_to_renderer",
    "apply_to_viewer",
    "auto_lod_levels",
    "bilinear_sample",
    "clear_renderer",
    "clear_viewer",
    "grid_jitter_transforms",
    "make_transform_row_major",
    "mask_density_transforms",
    "seeded_random_transforms",
    "serialize_batches_for_native",
    "serialize_batches_for_viewer",
    "viewer_orbit_radius",
]
