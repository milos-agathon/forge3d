from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TypedDict, overload
from typing_extensions import Required, Unpack
import numpy as np
from numpy.typing import NDArray
from .geo import SolarTime

# Model contract for every HELIOS function below: ``earth_model="flat"``
# requires ``refraction_model="none"``; unsupported names or pairs raise
# an exception and never silently fall back.

class _SurfaceModelOptions(TypedDict, total=False):
    bounds: Required[tuple[float, float, float, float]]
    height_system: Required[Literal['ellipsoidal', 'orthometric_egm96']]
    earth_model: Literal['flat', 'sphere', 'ellipsoid', 'wgs84']
    sphere_radius_m: float
    refraction_model: Literal['none', 'bennett', 'saemundsson', 'effective_radius']
    refraction_k: float

class _ViewshedOptions(_SurfaceModelOptions, total=False):
    observer_height: float
    target_height: float
    max_distance: float | None
    pressure_mbar: float
    temperature_c: float


@overload
def viewshed(
    dem: NDArray[np.floating],
    observer: tuple[float, float] | tuple[float, float, float],
    *,
    return_diagnostics: Literal[False] = ...,
    **options: Unpack[_ViewshedOptions],
) -> NDArray[np.bool_]: ...

@overload
def viewshed(
    dem: NDArray[np.floating],
    observer: tuple[float, float] | tuple[float, float, float],
    *,
    return_diagnostics: Literal[True],
    **options: Unpack[_ViewshedOptions],
) -> dict[str, NDArray[np.bool_] | NDArray[np.float32]]: ...

def shadow_mask(
    dem: NDArray[np.floating],
    solar_time: SolarTime | Mapping[str, object],
    **options: Unpack[_SurfaceModelOptions],
) -> NDArray[np.bool_]: ...

def shadow_tip(
    dem: NDArray[np.floating],
    peak_lat: float,
    peak_lon: float,
    solar_time: SolarTime | Mapping[str, object],
    **options: Unpack[_SurfaceModelOptions],
) -> dict[str, float]: ...
