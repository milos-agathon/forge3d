"""Static signatures for the native smoke render methods."""

from pathlib import Path

import numpy as np

from .smoke import SmokeRenderSettings

class _SmokeRenderMethods:
    def render_rgba(
        self,
        width: int,
        height: int,
        camera_pos: tuple[float, float, float],
        target: tuple[float, float, float],
        up: tuple[float, float, float] = ...,
        fovy_deg: float = ...,
        sun_direction: tuple[float, float, float] = ...,
        settings: SmokeRenderSettings | None = ...,
        certificate: bool | str | Path = ...,
        cache: str | Path | None = ...,
    ) -> np.ndarray: ...
    def render_projection_rgba(
        self,
        width: int,
        height: int,
        view_direction: tuple[float, float, float] = ...,
        sun_direction: tuple[float, float, float] = ...,
        settings: SmokeRenderSettings | None = ...,
        certificate: bool | str | Path = ...,
        cache: str | Path | None = ...,
    ) -> np.ndarray: ...
