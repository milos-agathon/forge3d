"""
python/forge3d/presets.py
High-level rendering presets for Python UX polish (P7-01).

Each preset returns a plain dict compatible with
python/forge3d/config.py::RendererConfig.from_mapping(), covering
lighting/shading/shadows/gi/atmosphere keys. Values are chosen to be
validation-friendly (e.g., GI modes empty by default to avoid HDRI
requirements; shadow map sizes are powers of two; CSM cascades 2..4).

Example
-------
>>> from forge3d import Renderer
>>> from forge3d import presets
>>> r = Renderer(1280, 720)
>>> cfg = presets.get("outdoor_sun")
>>> # Optionally add overrides (e.g., enable GI IBL once HDR is provided)
>>> cfg["gi"] = {"modes": ["ibl"]}
>>> cfg["atmosphere"]["hdr_path"] = "assets/sky.hdr"
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _dir_light(
    *,
    direction: tuple[float, float, float],
    intensity: float = 5.0,
    color: tuple[float, float, float] = (1.0, 0.97, 0.94),
) -> Dict[str, Any]:
    """Build a directional light mapping compatible with LightConfig.from_mapping()."""
    return {
        "type": "directional",
        "direction": [float(direction[0]), float(direction[1]), float(direction[2])],
        "intensity": float(intensity),
        "color": [float(color[0]), float(color[1]), float(color[2])],
    }


def _normalize_name(name: str) -> str:
    return "".join(c for c in str(name).strip().lower() if c not in {"-", "_", " ", "."})


# -----------------------------------------------------------------------------
# Preset definitions (schema-aligned with python/forge3d/config.py)
# -----------------------------------------------------------------------------

def _pbr_shading(brdf: str, roughness: float) -> Dict[str, Any]:
    return {"brdf": brdf, "roughness": roughness, "metallic": 0.0, "normal_maps": True}


def _render_preset(
    light: Dict[str, Any],
    *,
    shading: Dict[str, Any],
    exposure: float = 1.0,
    technique: str = "pcf",
    map_size: int = 2048,
    cascades: int = 1,
    sky: bool = False,
) -> Dict[str, Any]:
    return {
        "lighting": {"exposure": exposure, "lights": [light]},
        "shading": shading,
        "shadows": {"enabled": True, "technique": technique, "map_size": map_size, "cascades": cascades},
        "gi": {"modes": []},
        "atmosphere": {"enabled": True, "sky": "hosek-wilkie"} if sky else {"enabled": False},
    }


def _rainier_preset(
    light: Dict[str, Any],
    *,
    exposure: float,
    roughness: float,
    ambient_occlusion: float,
    radius_scale: float,
    camera_azimuth: float,
    camera_elevation: float,
    sun_azimuth: float,
    sun_elevation: float,
    ibl_intensity: float,
    exaggeration: float,
    seed: int,
) -> Dict[str, Any]:
    preset = _render_preset(
        light, shading=_pbr_shading("cooktorrance-ggx", roughness), exposure=exposure,
        technique="pcss", map_size=4096, cascades=4, sky=True,
    )
    preset.update(
        gi={"modes": ["ibl", "ssao"], "ambient_occlusion_strength": ambient_occlusion},
        camera={
            "target": [0.0, 0.0, 0.0],
            "radius_scale": radius_scale,
            "azimuth_deg": camera_azimuth,
            "elevation_deg": camera_elevation,
            "fov_deg": 55.0,
        },
        sun={
            "azimuth_deg": sun_azimuth,
            "elevation_deg": sun_elevation,
            "intensity": light["intensity"],
            "color": list(light["color"]),
            "direction": list(light["direction"]),
        },
        ibl={"builtin": "clear_sky", "intensity": ibl_intensity},
        exaggeration=exaggeration,
        reproducibility={"seed": seed, "renderer_backend": "gpu_terrain", "pixel_tolerance": 0.005},
    )
    return preset


def studio_pbr() -> Dict[str, Any]:
    """Studio preset: directional key, Disney BRDF, PCF shadows.

    Notes
    -----
    - GI modes are left empty to avoid HDR asset requirements by default.
    - Atmosphere is disabled; users may enable HDR sky via overrides later.
    """
    return _render_preset(
        _dir_light(direction=(-0.30, -0.95, -0.20), intensity=6.0, color=(1.0, 0.98, 0.95)),
        shading=_pbr_shading("disney-principled", 0.35),
    )


def outdoor_sun() -> Dict[str, Any]:
    """Outdoor preset: Hosek–Wilkie sky, sun as directional light, CSM, GGX."""
    return _render_preset(
        _dir_light(direction=(-0.35, -1.00, -0.25), intensity=5.0, color=(1.0, 0.97, 0.92)),
        shading=_pbr_shading("cooktorrance-ggx", 0.5), cascades=3, sky=True,
    )


def toon_viz() -> Dict[str, Any]:
    """Toon visualization: toon BRDF, hard shadows, no GI, flat background."""
    return _render_preset(
        _dir_light(direction=(-0.40, -0.90, -0.10), intensity=4.0, color=(1.0, 1.0, 1.0)),
        shading={"brdf": "toon", "normal_maps": False}, technique="hard", map_size=1024,
    )


def rainier_showcase() -> Dict[str, Any]:
    """Terrain showcase preset optimized for dramatic mountain lighting.
    
    Designed to avoid the "flat Rainier" problem by:
    - Offsetting sun azimuth ~90° from typical camera angles for cross-lighting
    - Using lower sun elevation (25°) for longer shadows
    - Reducing IBL intensity to 0.3 to let shadows dominate
    - Increasing sun intensity to 4.0 to compensate for reduced fill
    - Using 4 CSM cascades at high resolution for detailed shadows
    
    Includes camera, sun, IBL, and terrain exaggeration values so MapScene can
    consume the preset without hidden command-line parameters.
    """
    # Retain the preset's rounded direction for the 135° azimuth and 25° elevation.
    return _rainier_preset(
        _dir_light(direction=(0.64, 0.42, -0.64), intensity=4.0, color=(1.0, 0.95, 0.90)),
        exposure=1.0, roughness=0.6, ambient_occlusion=0.35,
        radius_scale=2.4, camera_azimuth=135.0, camera_elevation=45.0,
        sun_azimuth=135.0, sun_elevation=25.0, ibl_intensity=0.3,
        exaggeration=1.35, seed=1350,
    )


def rainier_relief() -> Dict[str, Any]:
    """Rainier relief preset: low sun + perspective mesh for strong terrain relief.
    
    Constraints:
    1. Sun elevation is low (18 deg < 30) for long shadows.
    2. Camera defaults to a perspective mesh view (theta 65 deg, phi 45 deg, fov 55).
    3. Relief comes from low-angle sun plus high-resolution PCSS shadows.
    4. Camera, sun, IBL, and terrain exaggeration values are included in the
       returned mapping for MapScene and terrain-demo parity.
    """
    import math

    sun_az_rad = math.radians(225.0)
    sun_el_rad = math.radians(18.0)
    sun_x = math.cos(sun_el_rad) * math.sin(sun_az_rad)
    sun_y = math.sin(sun_el_rad)
    sun_z = math.cos(sun_el_rad) * math.cos(sun_az_rad)

    preset = _rainier_preset(
        _dir_light(direction=(sun_x, sun_y, sun_z), intensity=5.0, color=(1.0, 0.92, 0.85)),
        exposure=1.2, roughness=0.55, ambient_occlusion=0.45,
        radius_scale=2.1, camera_azimuth=45.0, camera_elevation=65.0,
        sun_azimuth=225.0, sun_elevation=18.0, ibl_intensity=0.25,
        exaggeration=1.5, seed=1818,
    )
    preset["shadows"]["light_size"] = 2.0
    camera = preset["camera"]
    preset["cli_params"] = {
        "camera_mode": "mesh",
        "cam_theta": camera["elevation_deg"],
        "cam_phi": camera["azimuth_deg"],
        "cam_fov": camera["fov_deg"],
    }
    return preset



# -----------------------------------------------------------------------------
# Registry and lookup helpers
# -----------------------------------------------------------------------------

_PRESETS: Dict[str, Callable[[], Dict[str, Any]]] = {
    "studiopbr": studio_pbr,
    "outdoorsun": outdoor_sun,
    "toonviz": toon_viz,
    "rainiershowcase": rainier_showcase,
    "rainierrelief": rainier_relief,
}

_ALIASES: Dict[str, str] = {
    "studio": "studiopbr",
    "pbr": "studiopbr",
    "sun": "outdoorsun",
    "outdoor": "outdoorsun",
    "toon": "toonviz",
    "rainier": "rainiershowcase",
    "showcase": "rainiershowcase",
    "terrain": "rainiershowcase",
    "relief": "rainierrelief",
    "lowangle": "rainierrelief",
}


def available() -> List[str]:
    """List available preset names."""
    return sorted(_PRESETS.keys())


def get(name: str) -> Dict[str, Any]:
    """Resolve a preset by name (case-insensitive; supports common aliases).

    Raises
    ------
    ValueError
        If the preset name is unknown.
    """
    key = _normalize_name(name)
    if key in _ALIASES:
        key = _ALIASES[key]
    if key not in _PRESETS:
        raise ValueError(f"Unknown preset: {name!r}. Available: {', '.join(available())}")
    # Return a shallow copy to avoid accidental mutation of registry entries
    out = _PRESETS[key]()
    assert isinstance(out, dict)
    return copy.deepcopy(out)


__all__ = [
    "studio_pbr",
    "outdoor_sun",
    "toon_viz",
    "rainier_showcase",
    "rainier_relief",
    "available",
    "get",
]
