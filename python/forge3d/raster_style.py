"""Typed thematic rasters. Classification/normalization use the native GIS API."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ._checks import reject_if as _reject_if
from . import gis
from .legend import categorical_legend, bivariate_legend

__all__ = ["RasterHeightSurfaceStyle", "CategoricalRasterStyle", "BivariateRasterStyle", "RasterStyleResult"]


def _finite(value: Any, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid_argument: {name} must be a finite number") from exc
    if not np.isfinite(value):
        raise ValueError(f"invalid_argument: {name} must be finite")
    return 0.0 if value == 0 else value


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid_argument: {name} must be nonempty text")
    return value


def _rgba(color: Sequence[int]) -> tuple[int, int, int, int]:
    try:
        valid = len(color) == 4 and all(not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, np.integer)) and 0 <= v <= 255 for v in color)
    except TypeError:
        valid = False
    _reject_if(not valid, "invalid_argument: palette colors must be four integer RGBA bytes in [0, 255]")
    return tuple(int(v) for v in color)


def _nodata(value: float | None) -> float | None:
    return None if value is None else _finite(value, "nodata")


def _single_samples(source: Any) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        source = gis.read_raster(source, masked=True)
    decoded = source if isinstance(source, Mapping) else {}
    raw = decoded["array"] if decoded else source
    arr = np.asarray(np.ma.getdata(raw))
    valid = ~np.ma.getmaskarray(raw) if np.ma.isMaskedArray(raw) else None
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
        if valid is not None:
            valid = valid[0]
    if arr.ndim != 2 or not arr.size:
        raise ValueError("shape_mismatch: thematic sources must be nonempty single-band 2D rasters")
    mask = decoded.get("mask")
    info = decoded.get("info")
    nodata = info.get("nodata_per_band") if isinstance(info, Mapping) else None
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape == (1, *arr.shape):
            mask = mask[0]
        _reject_if(mask.shape != arr.shape, "shape_mismatch: thematic raster mask must match its values")
        valid = mask if valid is None else valid & mask
    if nodata and nodata[0] is not None:
        from ._raster_sampling import source_validity

        covered = source_validity(arr, nodata[0])
        valid = covered if valid is None else valid & covered
    return arr, valid


def _single(source: Any) -> np.ndarray:
    arr, valid = _single_samples(source)
    return arr if valid is None else np.where(valid, arr.astype(np.float64), np.nan)


def _normalized(source: Any, nodata: float | None, valid_mask: Any) -> tuple[np.ndarray, np.ndarray, dict]:
    arr = _single(source)
    result = gis.normalize_raster(arr, nodata=nodata, valid_mask=valid_mask)
    return arr, np.isfinite(result["array"][0]), result


@dataclass(frozen=True)
class RasterStyleResult:
    rgba: np.ndarray
    valid_mask: np.ndarray
    legend: dict[str, Any]
    heights: np.ndarray | None = None
    classes: np.ndarray | None = None
    x_classes: np.ndarray | None = None
    y_classes: np.ndarray | None = None


@dataclass(frozen=True)
class RasterHeightSurfaceStyle:
    """Height = population × height_scale (height_units per source_units).

    Shade interpolates low/high RGBA using native minmax normalization.
    Constant sources receive the low color; invalid cells are holes.
    """
    height_scale: float
    source_units: str
    height_units: str = "m"
    nodata: float | None = None
    low_color: tuple[int, int, int, int] = (32, 32, 32, 255)
    high_color: tuple[int, int, int, int] = (240, 240, 240, 255)

    if TYPE_CHECKING:
        def __init__(self, height_scale: float, source_units: str, height_units: str = ...,
                     nodata: float | None = ..., low_color: Sequence[int] = ...,
                     high_color: Sequence[int] = ...) -> None: ...

    def __post_init__(self) -> None:
        scale = _finite(self.height_scale, "height_scale")
        _reject_if(scale <= 0, "invalid_argument: height_scale must be positive")
        object.__setattr__(self, "height_scale", scale)
        _text(self.source_units, "source_units")
        _text(self.height_units, "height_units")
        object.__setattr__(self, "nodata", _nodata(self.nodata))
        for key in ("low_color", "high_color"):
            object.__setattr__(self, key, _rgba(getattr(self, key)))

    def apply(self, source: Any, *, valid_mask: Any = None) -> RasterStyleResult:
        arr, valid, result = _normalized(source, self.nodata, valid_mask)
        if np.any(arr[valid] < 0):
            raise ValueError("invalid_argument: population values must be nonnegative outside nodata")
        with np.errstate(over="ignore", invalid="ignore"):
            heights64 = arr.astype(np.float64) * self.height_scale
        if np.any(~np.isfinite(heights64[valid])) or np.any(heights64[valid] > np.finfo(np.float32).max):
            raise ValueError("invalid_argument: population heights exceed finite float32 range")
        heights = np.full(arr.shape, np.nan, dtype=np.float32)
        heights[valid] = heights64[valid]
        t = np.nan_to_num(result["array"][0])[..., None]
        low, high = np.asarray(self.low_color), np.asarray(self.high_color)
        rgba = np.rint(low + t * (high - low)).astype(np.uint8)
        rgba[~valid] = 0
        legend = {"kind": "population_height_shade", "source_units": self.source_units,
                  "height_units": self.height_units, "height_scale": self.height_scale,
                  "source_range": [result["min"], result["max"]],
                  "height_range": [float(heights[valid].min()), float(heights[valid].max())],
                  "low_rgba": list(self.low_color), "high_rgba": list(self.high_color)}
        return RasterStyleResult(rgba, valid, legend, heights=heights)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "population_height_shade", "height_scale": self.height_scale,
                "source_units": self.source_units, "height_units": self.height_units,
                "nodata": self.nodata, "low_color": list(self.low_color), "high_color": list(self.high_color)}


@dataclass(frozen=True)
class CategoricalRasterStyle:
    palette: Mapping[int, Sequence[int]]
    if TYPE_CHECKING:
        labels: Mapping[int, str]
        def __init__(self, palette: Mapping[int, Sequence[int]], labels: Mapping[int, str] | None = ...,
                     nodata: float | None = ..., units: str = ..., display_sampling: str = ...,
                     priority_classes: Sequence[int] = ..., priority_min_coverage: float | None = ...) -> None: ...
    else:
        labels: Mapping[int, str] | None = None
    nodata: float | None = None
    units: str = ""
    display_sampling: str = "nearest"
    priority_classes: Sequence[int] = ()
    priority_min_coverage: float | None = None

    def __deepcopy__(self, memo: dict) -> CategoricalRasterStyle:
        # All fields are frozen scalars or read-only mappings of immutable
        # values. Native cache snapshots may safely share this style; Python
        # cannot otherwise deepcopy its MappingProxyType fields.
        return self

    def __post_init__(self) -> None:
        from types import MappingProxyType
        if not self.palette or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in self.palette):
            raise ValueError("invalid_argument: categorical palette needs integer class IDs")
        palette = {int(k): _rgba(v) for k, v in sorted(self.palette.items())}
        labels = dict(self.labels) if self.labels is not None else {k: str(k) for k in palette}
        if labels.keys() != palette.keys():
            raise ValueError("invalid_argument: categorical labels must match palette class IDs")
        for label in labels.values():
            _text(label, "class label")
        _reject_if(not isinstance(self.units, str), "invalid_argument: units must be text")
        if self.display_sampling not in ("nearest", "area_majority"):
            raise ValueError("invalid_argument: display_sampling must be nearest or area_majority")
        if self.display_sampling == "area_majority" and not (
            -(1 << 63) <= min(palette) and max(palette) < (1 << 63)
        ):
            raise ValueError("invalid_argument: area-majority class IDs must fit signed int64")
        priority = tuple(self.priority_classes)
        if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k not in palette for k in priority):
            raise ValueError("invalid_argument: priority_classes must contain palette class IDs")
        if len(set(priority)) != len(priority):
            raise ValueError("invalid_argument: priority_classes must be unique")
        minimum = self.priority_min_coverage
        if bool(priority) != (minimum is not None) or (priority and self.display_sampling != "area_majority"):
            raise ValueError("invalid_argument: priority classes and their coverage require area_majority")
        if minimum is not None:
            minimum = _finite(minimum, "priority_min_coverage")
            _reject_if(not 0 <= minimum <= 1, "invalid_argument: priority_min_coverage must be in [0, 1]")
        object.__setattr__(self, "priority_classes", tuple(map(int, priority)))
        object.__setattr__(self, "priority_min_coverage", minimum)
        object.__setattr__(self, "palette", MappingProxyType(palette))
        object.__setattr__(self, "labels", MappingProxyType(labels))
        nodata = _nodata(self.nodata)
        if isinstance(self.nodata, (int, np.integer)) and int(self.nodata) != int(nodata):
            nodata = int(self.nodata)
        object.__setattr__(self, "nodata", nodata)

    def legend(self) -> dict[str, Any]:
        return categorical_legend(self.palette, self.labels, units=self.units)

    def _display_indices(self, source: Any, *, valid_mask: Any = None) -> np.ndarray:
        """Return sorted palette indices, with a dedicated index for nodata."""
        from ._raster_sampling import source_validity

        arr, source_mask = _single_samples(source)
        if arr.dtype.kind not in "iuf":
            raise ValueError("unsupported_dtype: categorical raster values must be numeric")
        valid = source_validity(arr, self.nodata)
        if source_mask is not None:
            valid &= source_mask
        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != arr.shape:
                raise ValueError("shape_mismatch: categorical raster mask must match its values")
            valid &= mask
        values = arr[valid]
        if arr.dtype.kind == "f" and np.any(values != np.floor(values)):
            raise ValueError("invalid_argument: categorical raster must contain integer class IDs")
        fits_i64 = (-(1 << 63) <= min(self.palette) and max(self.palette) < (1 << 63)
                    and (arr.dtype.kind == "i" or not np.any((values < -(1 << 63)) | (values >= (1 << 63)))))
        if self.display_sampling == "area_majority" and not fits_i64:
            raise ValueError("invalid_argument: categorical raster must contain signed int64 class IDs")
        if fits_i64:
            values = values.astype(np.int64, copy=False)
            keys = np.fromiter(self.palette, dtype=np.int64, count=len(self.palette))
        else:
            # Nearest palettes can also contain integer keys beyond signed int64.
            values = np.array([int(value) for value in values], dtype=object)
            keys = np.array(list(self.palette), dtype=object)
        positions = np.searchsorted(keys, values)
        known = keys[np.minimum(positions, len(keys) - 1)] == values
        if not np.all(known):
            raise ValueError(f"invalid_argument: categorical palette has no class IDs {np.unique(values[~known]).tolist()}")
        classes = np.zeros(arr.shape, dtype=np.uint32)
        classes[valid] = positions + 1
        return classes

    def apply(self, source: Any, *, valid_mask: Any = None) -> RasterStyleResult:
        return self._result_from_indices(self._display_indices(source, valid_mask=valid_mask))

    def _result_from_indices(self, classes: np.ndarray) -> RasterStyleResult:
        if self.display_sampling == "nearest" and len(self.palette) <= np.iinfo(np.uint16).max:
            classes = classes.astype(np.uint16)
        colors = np.asarray([(0, 0, 0, 0), *self.palette.values()], dtype=np.uint8)
        return RasterStyleResult(colors[classes], classes != 0, self.legend(), classes=classes)

    def to_dict(self) -> dict[str, Any]:
        result = {"kind": "categorical", "classes": self.legend()["entries"], "nodata": self.nodata, "units": self.units}
        if self.display_sampling != "nearest":
            result["display_sampling"] = self.display_sampling
        if self.priority_classes:
            result["priority_classes"] = list(self.priority_classes)
            result["priority_min_coverage"] = self.priority_min_coverage
        return result


@dataclass(frozen=True)
class BivariateRasterStyle:
    """Fixed 3×3: palette[y_bin][x_bin], low to high on both axes."""
    x_bins: Sequence[float]
    y_bins: Sequence[float]
    palette: Sequence[Sequence[Sequence[int]]]
    x_label: str
    y_label: str
    x_labels: Sequence[str] = ("low", "middle", "high")
    y_labels: Sequence[str] = ("low", "middle", "high")
    x_units: str = ""
    y_units: str = ""
    right: bool = False
    x_nodata: float | None = None
    y_nodata: float | None = None

    def __post_init__(self) -> None:
        for key in ("x_bins", "y_bins"):
            try:
                bins = tuple(_finite(v, key) for v in getattr(self, key))
            except TypeError as exc:
                raise ValueError(f"invalid_argument: {key} must contain two increasing finite boundaries for 3 bins") from exc
            if len(bins) != 2 or bins[0] >= bins[1]:
                raise ValueError(f"invalid_argument: {key} must contain two increasing finite boundaries for 3 bins")
            object.__setattr__(self, key, bins)
        try:
            matrix_valid = len(self.palette) == 3 and all(len(row) == 3 for row in self.palette)
        except TypeError:
            matrix_valid = False
        _reject_if(not matrix_valid, "shape_mismatch: bivariate palette must be 3x3, indexed [y][x]")
        object.__setattr__(self, "palette", tuple(tuple(_rgba(c) for c in row) for row in self.palette))
        for key in ("x_label", "y_label"):
            _text(getattr(self, key), key)
        for key in ("x_labels", "y_labels"):
            try:
                labels = tuple(getattr(self, key))
            except TypeError as exc:
                raise ValueError(f"invalid_argument: {key} needs three bin labels") from exc
            if len(labels) != 3:
                raise ValueError(f"invalid_argument: {key} needs three bin labels")
            for label in labels:
                _text(label, key)
            object.__setattr__(self, key, labels)
        for key in ("x_units", "y_units"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"invalid_argument: {key} must be text")
        _reject_if(not isinstance(self.right, bool), "invalid_argument: right must be boolean")
        for key in ("x_nodata", "y_nodata"):
            object.__setattr__(self, key, _nodata(getattr(self, key)))

    def legend(self) -> dict[str, Any]:
        return bivariate_legend(self.to_dict())

    def apply(self, x: Any, y: Any, *, valid_mask: Any = None) -> RasterStyleResult:
        x, y = _single(x), _single(y)
        _reject_if(x.shape != y.shape, "shape_mismatch: bivariate raster axes must have identical grids")
        x_result = gis.classify_raster(x, bins=self.x_bins, labels=self.x_labels, right=self.right, nodata=self.x_nodata, valid_mask=valid_mask)
        y_result = gis.classify_raster(y, bins=self.y_bins, labels=self.y_labels, right=self.right, nodata=self.y_nodata, valid_mask=valid_mask)
        xc, yc = x_result["array"][0], y_result["array"][0]
        valid = (xc != 0) & (yc != 0)
        _reject_if(not valid.any(), "empty_raster: bivariate axes have no jointly valid cells")
        xc, yc = np.where(valid, xc, 0), np.where(valid, yc, 0)
        rgba = np.zeros((*x.shape, 4), dtype=np.uint8)
        rgba[valid] = np.asarray(self.palette, dtype=np.uint8)[yc[valid] - 1, xc[valid] - 1]
        return RasterStyleResult(rgba, valid, self.legend(), classes=np.where(valid, (yc - 1) * 3 + xc, 0), x_classes=xc, y_classes=yc)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "bivariate", "x_bins": list(self.x_bins), "y_bins": list(self.y_bins),
                "palette": [[list(c) for c in row] for row in self.palette],
                "x_label": self.x_label, "y_label": self.y_label,
                "x_labels": list(self.x_labels), "y_labels": list(self.y_labels),
                "x_units": self.x_units, "y_units": self.y_units, "right": self.right,
                "x_nodata": self.x_nodata, "y_nodata": self.y_nodata}


def raster_style_from_dict(data: Mapping[str, Any] | None):
    if data is None:
        return None
    values = dict(data)
    kind = values.pop("kind")
    if kind == "population_height_shade":
        return RasterHeightSurfaceStyle(**values)
    if kind == "categorical":
        rows = values.pop("classes")
        return CategoricalRasterStyle(palette={r["class_id"]: r["rgba"] for r in rows}, labels={r["class_id"]: r["label"] for r in rows}, **values)
    if kind == "bivariate":
        return BivariateRasterStyle(**values)
    if kind == "terrain_material":
        from .terrain_materials import TerrainMaterialStyle
        return TerrainMaterialStyle.from_dict(values)
    if kind == "geospatial_material_raster":
        from .geospatial_materials import MaterialRasterStyle
        return MaterialRasterStyle.from_dict(values)
    raise ValueError(f"invalid_argument: unknown raster style {kind!r}")


def _raster_grid_payload(info: Mapping[str, Any]) -> dict[str, Any]:
    from .raster_registration import pixel_registration

    # The decoded raster is self-contained. Keep its grid and omit the source
    # path. Invalid cells travel as null values in the existing numeric payload.
    grid = {name: info[name] for name in ("width", "height", "crs_wkt", "crs_authority")
            if info.get(name) is not None}
    if info.get("transform") is not None:
        grid["transform"] = list(info["transform"])
    grid["registration"] = pixel_registration(info.get("registration", "area"))
    return grid


def raster_values_to_dict(data: Any, *, exact_integers: bool = False) -> dict | None:
    """Encode nonfinite source cells as null holes, never JSON NaN."""
    if data is None:
        return None
    arr, valid = _single_samples(data)
    if valid is not None:
        # Keep the existing float/null encoding where it can preserve every ID.
        # Float64 exactly represents all integers through 2**53 in magnitude.
        needs_integer_dtype = exact_integers and arr.dtype.kind in "iu" and np.any(
            valid & ((arr < -(1 << 53)) | (arr > (1 << 53)))
        )
        if not needs_integer_dtype:
            arr = np.where(valid, arr.astype(np.float64), np.nan)
            valid = None
    _reject_if(arr.dtype.kind not in "iuf", "unsupported_dtype: thematic raster values must be numeric")
    values = arr.astype(object)
    values[arr == 0] = 0  # canonical negative zero
    values[~np.isfinite(arr)] = None
    if valid is not None:
        values[~valid] = None
    result = {"dtype": str(arr.dtype), "values": values.tolist()}
    info = data.get("info") if isinstance(data, Mapping) else None
    if isinstance(info, Mapping):
        result["info"] = _raster_grid_payload(info)
    return result


def raster_values_from_dict(data: Mapping | None):
    if data is None:
        return None
    # Serialized parameters cannot smuggle JSON NaN or Infinity into a recipe.
    raw = np.asarray(data["values"], dtype=object)
    finite_input = np.fromiter((v is not None for v in raw.flat), dtype=bool).reshape(raw.shape)
    dtype = np.dtype(data["dtype"])
    integer_mask = dtype.kind in "iu" and not finite_input.all()
    values = np.asarray(np.where(finite_input, raw, 0) if integer_mask else raw, dtype=dtype)
    if np.any(~np.isfinite(values[finite_input])):
        raise ValueError("invalid_argument: nonfinite raster values must be encoded as null nodata cells")
    info = data.get("info")
    if info is not None:
        decoded = {"array": values, "info": _raster_grid_payload(info)}
        if integer_mask:
            decoded["mask"] = finite_input
        return decoded
    return np.ma.array(values, mask=~finite_input) if integer_mask else values
