# python/forge3d/config.py
# Renderer configuration parsing utilities for lighting and shading
# Exists to keep Python and Rust renderer config structures aligned
# RELEVANT FILES: python/forge3d/__init__.py, src/render/params.rs, examples/terrain_demo.py, tests/test_renderer_config.py
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, fields as _fields
from pathlib import Path
from typing import Callable as _Callable
from typing import Any, Mapping, MutableMapping, Sequence, Union, Optional, Tuple, Dict, List

ConfigSource = Union["RendererConfig", Mapping[str, Any], str, Path, None]

def _choice_aliases(groups: Mapping[str, tuple[str, ...]]) -> Dict[str, str]:
    return {alias: name for name, aliases in groups.items() for alias in aliases}


_LIGHT_TYPES: Dict[str, str] = _choice_aliases({
    "directional": ("directional", "dir", "sun"),
    "point": ("point", "pointlight"),
    "spot": ("spot", "spotlight"),
    "area-rect": ("arearect", "rect", "rectlight"),
    "area-disk": ("areadisk", "disk", "disklight"),
    "area-sphere": ("areasphere", "sphere", "spherelight"),
    "environment": ("environment", "env", "hdri"),
})

_BRDF_MODELS: Dict[str, str] = _choice_aliases({
    "lambert": ("lambert",),
    "phong": ("phong",),
    "blinn-phong": ("blinnphong", "blinn-phong"),
    "oren-nayar": ("orennayar", "oren-nayar"),
    "cooktorrance-ggx": ("cooktorranceggx", "cooktorrance-ggx", "ggx"),
    "cooktorrance-beckmann": ("cooktorrancebeckmann", "cooktorrance-beckmann", "beckmann"),
    "disney-principled": ("disneyprincipled", "disney-principled", "disney"),
    "ashikhmin-shirley": ("ashikhminshirley", "ashikhmin-shirley"),
    "ward": ("ward",),
    "toon": ("toon",),
    "minnaert": ("minnaert",),
    "subsurface": ("subsurface", "sss"),
    "hair": ("hair", "kajiyakay", "kajiya-kay"),
})

# Supported shadow techniques for terrain rendering
# P0.2/M3: VSM/EVSM/MSM now fully supported with moment-based shadow maps
_SHADOW_TECHNIQUES: Dict[str, str] = {
    "none": "none",  # P0: Disable shadows entirely
    "hard": "hard",  # Single-sample, hard-edged shadows
    "pcf": "pcf",    # Percentage-closer filtering (soft edges)
    "pcss": "pcss",  # Percentage-closer soft shadows (variable penumbra)
    "vsm": "vsm",    # Variance shadow maps (soft shadows, potential light leaks)
    "evsm": "evsm",  # Exponential variance shadow maps (reduced light leaks)
    "msm": "msm",    # Moment shadow maps (high quality, 4 moments)
}

# CSM is a pipeline, not a filter technique - provide clear error message
_UNSUPPORTED_SHADOW_TECHNIQUES: set = {"csm"}

def validate_shadow_technique(technique: str) -> str:
    """Validate shadow technique and provide clear error for unsupported ones."""
    key = _normalize_key(technique)
    if key in _UNSUPPORTED_SHADOW_TECHNIQUES:
        supported = ", ".join(sorted(_SHADOW_TECHNIQUES.keys()))
        raise ValueError(
            f"Shadow technique 'csm' is not a valid filter option. "
            f"CSM (Cascaded Shadow Maps) is the underlying pipeline used by all techniques. "
            f"Use --shadow-technique with one of: {supported}"
        )
    return _normalize_choice(technique, _SHADOW_TECHNIQUES, "shadow technique")


def _plain_mapping(value: Any, name: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return copy.deepcopy(dict(value))

_GI_MODES: Dict[str, str] = _choice_aliases({
    "none": ("none",),
    "ibl": ("ibl",),
    "irradiance-probes": ("irradianceprobes", "irradiance-probes", "probes"),
    "ddgi": ("ddgi",),
    "voxel-cone-tracing": ("voxelconetracing", "voxel-cone-tracing", "vct"),
    "ssao": ("ssao",),
    "gtao": ("gtao",),
    "ssgi": ("ssgi",),
    "ssr": ("ssr",),
})

_SKY_MODELS: Dict[str, str] = _choice_aliases({
    "hosek-wilkie": ("hosekwilkie", "hosek-wilkie"),
    "preetham": ("preetham",),
    "hdri": ("hdri", "environment", "envmap"),
})

_PHASE_FUNCTIONS: Dict[str, str] = _choice_aliases({
    "isotropic": ("isotropic",),
    "henyey-greenstein": ("henyeygreenstein", "henyey-greenstein", "hg"),
})


def _normalize_key(value: Any) -> str:
    return "".join(
        c
        for c in str(value).strip().lower()
        if c not in {"-", "_", " ", "."}
    )


def _normalize_choice(value: Any, mapping: Mapping[str, str], label: str) -> str:
    key = _normalize_key(value)
    if key not in mapping:
        raise ValueError(f"Unknown {label}: {value!r}")
    return mapping[key]


def _to_float3(value: Any, label: str) -> Tuple[float, float, float]:
    if value is None:
        raise ValueError(f"{label} requires three floats")
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    raise ValueError(f"{label} must be a sequence of three numeric values")


def _to_float2(value: Any, label: str) -> Tuple[float, float]:
    if value is None:
        raise ValueError(f"{label} requires two floats")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise ValueError(f"{label} must be a sequence of two numeric values")


def _maybe_float3(value: Any) -> Optional[Tuple[float, float, float]]:
    return None if value is None else _to_float3(value, "vector")


def _maybe_float2(value: Any) -> Optional[Tuple[float, float]]:
    return None if value is None else _to_float2(value, "vector")


def _apply_options(target: Any, data: Mapping[str, Any], **converters: _Callable[[Any], Any]) -> None:
    for name, convert in converters.items():
        if name in data:
            setattr(target, name, convert(data[name]))


def _settings_dict(settings: Any, schema: type, *, list_fields: tuple[str, ...] = ()) -> dict:
    """Serialize the base configuration fields in their declared order."""
    result = {}
    for setting in _fields(schema):
        value = getattr(settings, setting.name)
        result[setting.name] = list(value) if setting.name in list_fields else value
    return result


@dataclass
class LightConfig:
    type: str = "directional"
    intensity: float = 5.0
    color: Tuple[float, float, float] = (1.0, 0.97, 0.94)
    direction: Optional[Tuple[float, float, float]] = (-0.35, -1.0, -0.25)
    position: Optional[Tuple[float, float, float]] = None
    cone_angle: Optional[float] = None
    area_extent: Optional[Tuple[float, float]] = None
    hdr_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "intensity": self.intensity,
            "color": list(self.color),
            "direction": list(self.direction) if self.direction is not None else None,
            "position": list(self.position) if self.position is not None else None,
            "cone_angle": self.cone_angle,
            "area_extent": list(self.area_extent) if self.area_extent is not None else None,
            "hdr_path": self.hdr_path,
        }

    def validate(self, index: int) -> None:
        label = f"lights[{index}]"
        if self.type == "directional":
            if self.direction is None:
                raise ValueError(f"{label}.direction required for directional lights")
        if self.type in {"point", "spot", "area-rect", "area-disk", "area-sphere"}:
            if self.position is None:
                raise ValueError(f"{label}.position required for {self.type} lights")
        if self.type == "environment":
            if self.hdr_path is None:
                raise ValueError(f"{label}.hdr_path required for environment lights")
        if self.cone_angle is not None and not (0.0 <= float(self.cone_angle) <= 180.0):
            raise ValueError(f"{label}.cone_angle must be within [0, 180]")
        if self.area_extent is not None:
            if self.area_extent[0] <= 0.0 or self.area_extent[1] <= 0.0:
                raise ValueError(f"{label}.area_extent entries must be positive")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["LightConfig"] = None) -> "LightConfig":
        base = copy.deepcopy(default) if default is not None else cls()
        if "type" in data:
            base.type = _normalize_choice(data["type"], _LIGHT_TYPES, "light type")
        _apply_options(
            base, data, intensity=float, color=lambda value: _to_float3(value, "color"),
            direction=_maybe_float3, position=_maybe_float3,
        )
        if "cone_angle" in data:
            base.cone_angle = None if data["cone_angle"] is None else float(data["cone_angle"])
        if "area_extent" in data:
            base.area_extent = _maybe_float2(data["area_extent"])
        if "hdr" in data and "hdr_path" not in data:
            base.hdr_path = data.get("hdr")
        if "hdr_path" in data:
            base.hdr_path = None if data["hdr_path"] is None else str(data["hdr_path"])
        if default is None and "direction" not in data and base.type == "directional":
            base.direction = None
        return base


@dataclass
class LightingParams:
    lights: List[LightConfig] = field(default_factory=lambda: [LightConfig()])
    exposure: float = 1.0

    def to_dict(self) -> dict:
        return {
            "lights": [light.to_dict() for light in self.lights],
            "exposure": self.exposure,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["LightingParams"] = None) -> "LightingParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "exposure" in data:
            base.exposure = float(data["exposure"])
        lights_value = data.get("lights", data.get("light"))
        if lights_value is not None:
            lights_list: List[LightConfig] = []
            items = lights_value if isinstance(lights_value, Sequence) and not isinstance(lights_value, (str, bytes)) else [lights_value]
            for item in items:
                if isinstance(item, Mapping):
                    lights_list.append(LightConfig.from_mapping(item))
                else:
                    raise TypeError("lighting.lights entries must be mappings")
            if not lights_list:
                raise ValueError("lighting.lights requires at least one light definition")
            base.lights = lights_list
        return base


@dataclass
class ShadingParams:
    brdf: str = "cooktorrance-ggx"
    normal_maps: bool = True
    metallic: float = 0.0
    roughness: float = 0.5
    sheen: float = 0.0
    clearcoat: float = 0.0
    
    def to_dict(self) -> dict:
        return _settings_dict(self, ShadingParams)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["ShadingParams"] = None) -> "ShadingParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "brdf" in data:
            base.brdf = _normalize_choice(data["brdf"], _BRDF_MODELS, "BRDF model")
        _apply_options(
            base, data,
            normal_maps=bool,
            metallic=float,
            roughness=float,
            sheen=float,
            clearcoat=float,
        )
        return base

@dataclass
class VolumetricParams:
    density: float = 0.02
    phase: str = "isotropic"
    anisotropy: float = 0.0
    mode: str = "raymarch"  # or "froxels"
    max_steps: int = 64
    height_falloff: float = 0.0
    start_distance: float = 0.0
    max_distance: float = 1000.0
    absorption: float = 0.0
    scattering_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ambient_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    temporal_alpha: float = 0.2
    use_shadows: bool = False
    jitter_strength: float = 0.25
    preset: Optional[str] = None

    def to_dict(self) -> dict:
        return _settings_dict(self, VolumetricParams, list_fields=("scattering_color", "ambient_color"))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["VolumetricParams"] = None) -> "VolumetricParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "density" in data:
            base.density = float(data["density"])
        if "phase" in data:
            base.phase = _normalize_choice(data["phase"], _PHASE_FUNCTIONS, "volumetric phase")
        if "anisotropy" in data:
            base.anisotropy = float(data["anisotropy"])
        if "g" in data:
            base.anisotropy = float(data["g"])
        if "mode" in data:
            m = str(data["mode"]).strip().lower()
            if m in {"raymarch", "rm", "0"}:
                base.mode = "raymarch"
            elif m in {"froxels", "fx", "1"}:
                base.mode = "froxels"
        _apply_options(
            base, data,
            max_steps=int,
            height_falloff=float,
            start_distance=float,
            max_distance=float,
            absorption=float,
        )
        for color in ("scattering_color", "ambient_color"):
            if color in data:
                setattr(base, color, _to_float3(data[color], color))
        _apply_options(base, data, temporal_alpha=float, use_shadows=bool, jitter_strength=float)
        return base

@dataclass
class AtmosphereParams:
    enabled: bool = True
    sky: str = "hosek-wilkie"
    hdr_path: Optional[str] = None
    volumetric: Optional[VolumetricParams] = None

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "sky": self.sky,
            "hdr_path": self.hdr_path,
            "volumetric": self.volumetric.to_dict() if self.volumetric is not None else None,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["AtmosphereParams"] = None) -> "AtmosphereParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "enabled" in data:
            base.enabled = bool(data["enabled"])
        if "sky" in data:
            base.sky = _normalize_choice(data["sky"], _SKY_MODELS, "sky model")
        if "hdr_path" in data:
            base.hdr_path = None if data["hdr_path"] is None else str(data["hdr_path"])
        if "hdr" in data and "hdr_path" not in data:
            base.hdr_path = None if data["hdr"] is None else str(data["hdr"])
        if "volumetric" in data:
            if data["volumetric"] is None:
                base.volumetric = None
            elif isinstance(data["volumetric"], Mapping):
                base.volumetric = VolumetricParams.from_mapping(data["volumetric"])
            else:
                raise TypeError("atmosphere.volumetric must be a mapping or None")
        return base


@dataclass
class ShadowParams:
    enabled: bool = True
    technique: str = "pcf"
    map_size: int = 2048
    cascades: int = 1
    contact_hardening: bool = False
    pcss_blocker_radius: float = 6.0
    pcss_filter_radius: float = 4.0
    light_size: float = 1.0
    moment_bias: float = 5e-4

    def to_dict(self) -> dict:
        return _settings_dict(self, ShadowParams)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["ShadowParams"] = None) -> "ShadowParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "enabled" in data:
            base.enabled = bool(data["enabled"])
        if "technique" in data:
            base.technique = validate_shadow_technique(data["technique"])
            # P0: 'none' technique means shadows disabled
            if base.technique == "none":
                base.enabled = False
        _apply_options(
            base, data,
            map_size=int,
            cascades=int,
            contact_hardening=bool,
            pcss_blocker_radius=float,
            pcss_filter_radius=float,
            light_size=float,
            moment_bias=float,
        )
        return base

    def requires_moments(self) -> bool:
        """Return True if technique requires moment-based shadow maps (VSM/EVSM/MSM)."""
        return self.technique in {"vsm", "evsm", "msm"}

    def atlas_memory_bytes(self) -> int:
        # Depth32Float (4) plus the Rgba16Float moment atlas (8) and its
        # persistent separable-blur intermediate (8).
        bpp = 20 if self.requires_moments() else 4
        return int(self.map_size) * int(self.map_size) * bpp * max(1, int(self.cascades))


@dataclass
class GiParams:
    modes: List[str] = field(default_factory=list)
    ambient_occlusion_strength: float = 0.0

    def to_dict(self) -> dict:
        return _settings_dict(self, GiParams, list_fields=("modes",))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["GiParams"] = None) -> "GiParams":
        base = copy.deepcopy(default) if default is not None else cls()
        if "modes" in data:
            raw = data["modes"]
            items = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else [raw]
            out: List[str] = []
            for item in items:
                if item is None:
                    continue
                m = _normalize_choice(item, _GI_MODES, "gi mode")
                if m != "none" and m not in out:
                    out.append(m)
            base.modes = out
        if "ambient_occlusion_strength" in data:
            base.ambient_occlusion_strength = float(data["ambient_occlusion_strength"])
        return base


@dataclass
class RendererConfig:
    lighting: LightingParams = field(default_factory=LightingParams)
    shading: ShadingParams = field(default_factory=ShadingParams)
    shadows: ShadowParams = field(default_factory=ShadowParams)
    gi: GiParams = field(default_factory=GiParams)
    atmosphere: AtmosphereParams = field(default_factory=AtmosphereParams)
    camera: Dict[str, Any] = field(default_factory=dict)
    sun: Dict[str, Any] = field(default_factory=dict)
    ibl: Dict[str, Any] = field(default_factory=dict)
    exaggeration: Optional[float] = None
    brdf_override: Optional[str] = None

    def to_dict(self) -> dict:
        data = {
            name: getattr(self, name).to_dict()
            for name in ("lighting", "shading", "shadows", "gi", "atmosphere")
        }
        for name in ("camera", "sun", "ibl"):
            if getattr(self, name):
                data[name] = copy.deepcopy(getattr(self, name))
        if self.exaggeration is not None:
            data["exaggeration"] = float(self.exaggeration)
        if self.brdf_override is not None:
            data["brdf_override"] = self.brdf_override
        return data

    def copy(self) -> "RendererConfig":
        return copy.deepcopy(self)

    def validate(self) -> None:
        for idx, light in enumerate(self.lighting.lights):
            light.validate(idx)
        if self.shadows.enabled:
            if self.shadows.map_size <= 0:
                raise ValueError(
                    "shadows.map_size must be greater than zero when shadows are enabled"
                )
            if self.shadows.map_size & (self.shadows.map_size - 1):
                raise ValueError("shadows.map_size must be a power of two")
            if (
                self.shadows.technique in {"pcss", "pcf", "vsm", "evsm", "msm"}
                and self.shadows.map_size < 256
            ):
                raise ValueError(
                    "shadows.map_size should be at least 256 for filtered techniques"
                )
            if not (1 <= self.shadows.cascades <= 4):
                raise ValueError("shadows.cascades must be within [1, 4]")
            if self.shadows.technique == "pcss":
                if self.shadows.pcss_blocker_radius < 0.0:
                    raise ValueError("shadows.pcss_blocker_radius must be non-negative")
                if self.shadows.pcss_filter_radius < 0.0:
                    raise ValueError("shadows.pcss_filter_radius must be non-negative")
                if self.shadows.light_size <= 0.0:
                    raise ValueError("shadows.light_size must be positive for PCSS")
            if self.shadows.requires_moments() and self.shadows.moment_bias <= 0.0:
                raise ValueError("shadows.moment_bias must be positive for moment-based techniques")
            max_bytes = 256 * 1024 * 1024
            if self.shadows.atlas_memory_bytes() > max_bytes:
                raise ValueError(
                    f"shadow atlas exceeds 256 MiB budget (map_size={self.shadows.map_size}, cascades={self.shadows.cascades})"
                )
        if self.atmosphere.enabled and self.atmosphere.sky == "hdri":
            if self.atmosphere.hdr_path is None and not any(light.type == "environment" and light.hdr_path for light in self.lighting.lights):
                raise ValueError("atmosphere.sky=hdri requires atmosphere.hdr_path or an environment light with hdr_path")
        if self.atmosphere.volumetric is not None:
            if self.atmosphere.volumetric.density < 0.0:
                raise ValueError("atmosphere.volumetric.density must be non-negative")
            if self.atmosphere.volumetric.phase == "henyey-greenstein":
                if not (-0.999 <= self.atmosphere.volumetric.anisotropy <= 0.999):
                    raise ValueError("atmosphere.volumetric.anisotropy must be within [-0.999, 0.999] for Henyey-Greenstein")
        for mode in self.gi.modes:
            if mode == "ibl":
                has_env = any(light.type == "environment" and light.hdr_path for light in self.lighting.lights)
                has_ibl_path = any(self.ibl.get(key) for key in ("path", "hdr_path", "environment_path"))
                builtin = str(self.ibl.get("builtin") or "").lower().replace("_", "").replace("-", "")
                has_builtin = builtin in {"clear", "clearsky"}
                if builtin and not has_builtin:
                    raise ValueError(f"unknown built-in IBL source: {self.ibl['builtin']!r}")
                if not has_env and self.atmosphere.hdr_path is None and not has_ibl_path and not has_builtin:
                    raise ValueError(
                        "gi mode 'ibl' requires an environment light, atmosphere.hdr_path, "
                        "ibl path, or recognized built-in IBL source"
                    )
        if self.exaggeration is not None and float(self.exaggeration) <= 0.0:
            raise ValueError("exaggeration must be positive")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default: Optional["RendererConfig"] = None) -> "RendererConfig":
        base = copy.deepcopy(default) if default is not None else cls()
        for name, section in (
            ("lighting", LightingParams),
            ("shading", ShadingParams),
            ("shadows", ShadowParams),
            ("gi", GiParams),
            ("atmosphere", AtmosphereParams),
        ):
            if name in data:
                if isinstance(data[name], Mapping):
                    payload = data[name]
                elif name == "gi":
                    payload = {"modes": data[name]}
                else:
                    raise TypeError(f"{name} must be a mapping")
                setattr(base, name, section.from_mapping(payload, getattr(base, name)))
        for name in ("camera", "sun", "ibl"):
            if name in data:
                setattr(base, name, _plain_mapping(data[name], name))
        if "exaggeration" in data:
            value = data["exaggeration"]
            base.exaggeration = None if value is None else float(value)
        if "brdf_override" in data:
            value = data["brdf_override"]
            base.brdf_override = None if value is None else _normalize_choice(value, _BRDF_MODELS, "BRDF model")
        return base


def _load_from_path(path: Path) -> Mapping[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in {".json", ""}:
        return json.loads(text)
    raise ValueError(f"Unsupported renderer config file format: {path}")


_OVERRIDE_FIELDS = {
    "light": ("lighting", "lights"),
    "lights": ("lighting", "lights"),
    "exposure": ("lighting", "exposure"),
    "brdf": ("shading", "brdf"),
    "shadows": ("shadows", "technique"),
    "shadow_technique": ("shadows", "technique"),
    "shadow_map_res": ("shadows", "map_size"),
    "shadow_map_resolution": ("shadows", "map_size"),
    "shadow_map_size": ("shadows", "map_size"),
    "cascades": ("shadows", "cascades"),
    "contact_hardening": ("shadows", "contact_hardening"),
    "pcss_blocker_radius": ("shadows", "pcss_blocker_radius"),
    "pcss_search_radius": ("shadows", "pcss_blocker_radius"),
    "pcss_filter_radius": ("shadows", "pcss_filter_radius"),
    "pcss_filter_size": ("shadows", "pcss_filter_radius"),
    "pcss_light_size": ("shadows", "light_size"),
    "light_size": ("shadows", "light_size"),
    "shadow_light_size": ("shadows", "light_size"),
    "moment_bias": ("shadows", "moment_bias"),
    "shadow_moment_bias": ("shadows", "moment_bias"),
    "gi": ("gi", "modes"),
    "gi_modes": ("gi", "modes"),
    "ambient_occlusion_strength": ("gi", "ambient_occlusion_strength"),
    "sky": ("atmosphere", "sky"),
    "hdr": ("atmosphere", "hdr_path"),
    "hdr_path": ("atmosphere", "hdr_path"),
}
_MAPPING_OVERRIDES = {"atmosphere", "camera", "sun", "ibl"}
_SCALAR_OVERRIDES = {"exaggeration", "brdf_override"}
_RENDERER_KEYWORDS = _OVERRIDE_FIELDS.keys() | _MAPPING_OVERRIDES | _SCALAR_OVERRIDES | {"volumetric"}


def _build_override_mapping(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in overrides.items():
        # This legacy alias is accepted by the config loader only.
        if key == "shadow_contact_hardening":
            key = "contact_hardening"
        if key in _OVERRIDE_FIELDS:
            section, field_name = _OVERRIDE_FIELDS[key]
            out.setdefault(section, {})[field_name] = value
        elif key == "volumetric":
            # The terrain CLI parses its own string spec; config mappings merge here.
            if isinstance(value, Mapping):
                out.setdefault("atmosphere", {})["volumetric"] = value
        elif key in _MAPPING_OVERRIDES:
            if not isinstance(value, Mapping):
                raise TypeError(f"{key} override must be a mapping")
            out.setdefault(key, {}).update(value)
        elif key in _SCALAR_OVERRIDES:
            out[key] = value
    return out


def load_renderer_config(config: ConfigSource = None, overrides: Optional[Mapping[str, Any]] = None) -> RendererConfig:
    if isinstance(config, RendererConfig):
        cfg = config.copy()
    elif isinstance(config, Mapping):
        cfg = RendererConfig.from_mapping(config)
    elif isinstance(config, (str, Path)):
        cfg = RendererConfig.from_mapping(_load_from_path(Path(config)))
    elif config is None:
        cfg = RendererConfig()
    else:
        raise TypeError("config must be RendererConfig, mapping, path, or None")

    if overrides:
        merged = _build_override_mapping(overrides)
        if merged:
            cfg = RendererConfig.from_mapping(merged, cfg)
    cfg.validate()
    return cfg


def split_renderer_overrides(kwargs: MutableMapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    overrides: Dict[str, Any] = {}
    remaining: Dict[str, Any] = {}
    for key, value in list(kwargs.items()):
        if key in _RENDERER_KEYWORDS:
            overrides[key] = kwargs.pop(key)
        else:
            remaining[key] = value
    return overrides, remaining
