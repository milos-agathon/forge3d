"""Recipe-family manifest metadata and provenance helpers."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass, field, fields as _fields
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ._canonical_json import canonical_json_value
from ._map_scene_common import _layer_id, _stable_hash

__all__ = [
    "RecipeManifest",
    "RecipeInput",
    "RecipeOutput",
    "RecipeLayer",
    "SourceEvidence",
    "GoldenFixtureIntent",
    "manifest_from_dict",
    "manifest_to_dict",
    "manifest_to_json",
    "manifest_from_json",
    "validate_manifest",
    "load_manifest",
    "save_manifest",
]

_SCHEMA_VERSION = "1"

_ALLOWED_FAMILIES = frozenset(
    {
        "terrain_demo",
        "terrain_label",
        "landcover_esri_terrain_viewer",
        "climate_bivariate",
        "hydrology_river",
        "mapscene_showcases",
        "terrain_relief_rem",
        "population_spike_worldpop",
        "population_ghsl_3d",
        "builtup_cover_3d",
        "pointcloud_cog",
        "urban_osm_city",
        "luxembourg_rail_overlay",
    }
)

_ALLOWED_STATUSES = frozenset(
    {
        "proven_in_forge3d",
        "partially_proven",
        "exists_only_as_example_or_script_logic",
        "exists_but_not_exposed_as_public_api",
        "exists_but_not_tested",
        "not_found",
        "evidence_missing",
        "unclear_requires_human_confirmation",
    }
)

_ALLOWED_LAYER_TYPES = frozenset(
    {
        "terrain_dem",
        "raster_continuous",
        "raster_categorical",
        "raster_bivariate",
        "vector_polygon",
        "vector_line",
        "label_annotation",
        "map_furniture",
        "mapscene_recipe",
        "pointcloud",
        "cog_raster",
        "building_footprint",
        "temporal_sequence",
        "globe_raster",
    }
)

_DIAGNOSTIC_TOKENS = (
    "recipe_manifest_missing_field",
    "recipe_manifest_invalid_field",
    "recipe_manifest_invalid_status",
    "recipe_manifest_unknown_family",
    "recipe_manifest_missing_source",
    "recipe_manifest_unsupported_layer",
    "recipe_manifest_alignment_unspecified",
    "recipe_manifest_render_path_unspecified",
    "recipe_manifest_golden_not_selected",
    "recipe_manifest_mapscene_partial",
    "recipe_manifest_example_only",
    "recipe_manifest_schema_version_unsupported",
)
_DIAGNOSTIC_SET = frozenset(_DIAGNOSTIC_TOKENS)
_GOLDEN_STATUSES = frozenset({"exists", "missing", "deferred"})

_MAPPING_FIELDS = (
    "alignment",
    "preprocessing",
    "camera_defaults",
    "lighting_defaults",
    "styling_defaults",
    "annotations_defaults",
    "render_export_defaults",
)

_IDENTITY_FIELDS = ("recipe_family", "recipe_id", "status")

_SPATIAL_INPUT_HINTS = (
    "dem",
    "heightfield",
    "raster",
    "vector",
    "pointcloud",
    "point_cloud",
    "cog",
    "terrain",
    "overlay",
    "label",
)


@dataclass
class RecipeInput:
    name: str
    kind: str
    crs: str | None = None
    shape: Any | None = None
    format: str | None = None
    role: str | None = None


@dataclass
class RecipeOutput:
    kind: str
    format: str
    path: str | None = None
    deterministic: bool | None = None


@dataclass
class RecipeLayer:
    layer_id: str
    layer_type: str
    role: str
    required: bool
    style_ref: str | None = None


@dataclass
class SourceEvidence:
    path: str
    line_start: int | None = None
    line_end: int | None = None
    note: str | None = None


@dataclass
class GoldenFixtureIntent:
    status: str
    source_test: str | None = None
    source_file: str | None = None
    note: str | None = None


@dataclass
class RecipeManifest:
    schema_version: str = _SCHEMA_VERSION
    recipe_family: str = ""
    recipe_id: str = ""
    status: str = ""
    source_examples: Sequence[str] = field(default_factory=tuple)
    source_evidence: Sequence[SourceEvidence | Mapping[str, Any]] = field(default_factory=tuple)
    required_inputs: Sequence[RecipeInput | Mapping[str, Any]] = field(default_factory=tuple)
    optional_inputs: Sequence[RecipeInput | Mapping[str, Any]] = field(default_factory=tuple)
    produced_outputs: Sequence[RecipeOutput | Mapping[str, Any]] = field(default_factory=tuple)
    layers: Sequence[RecipeLayer | Mapping[str, Any]] = field(default_factory=tuple)
    alignment: Mapping[str, Any] = field(default_factory=dict)
    preprocessing: Mapping[str, Any] = field(default_factory=dict)
    camera_defaults: Mapping[str, Any] = field(default_factory=dict)
    lighting_defaults: Mapping[str, Any] = field(default_factory=dict)
    styling_defaults: Mapping[str, Any] = field(default_factory=dict)
    annotations_defaults: Mapping[str, Any] = field(default_factory=dict)
    render_export_defaults: Mapping[str, Any] = field(default_factory=dict)
    support_status: Mapping[str, str] = field(default_factory=dict)
    diagnostics: Sequence[str] = field(default_factory=tuple)
    tests: Sequence[str] = field(default_factory=tuple)
    golden_fixture_intent: GoldenFixtureIntent | Mapping[str, Any] = field(
        default_factory=lambda: GoldenFixtureIntent(status="missing")
    )
    non_goals: Sequence[str] = field(default_factory=tuple)
    open_questions: Sequence[str] = field(default_factory=tuple)
    # SUTURA: frozen compile-phase state. ``compiled_label_plans`` maps
    # layer_id -> LabelPlan payload; ``depth_cull`` records the deterministic
    # depth-occlusion decisions (per-label visibility flags keyed by the
    # camera+terrain hash) so a reloaded bundle reproduces the identical cull.
    compiled_label_plans: Mapping[str, Any] = field(default_factory=dict)
    depth_cull: Mapping[str, Any] = field(default_factory=dict)
    compiled_render_passes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source_examples = [str(path) for path in self.source_examples]
        for name, (record_type, defaults, _) in _RECORD_LIST_FIELDS.items():
            records = [_read_record(item, record_type, **defaults) for item in getattr(self, name)]
            setattr(self, name, records)
        for name in _MAPPING_FIELDS:
            setattr(self, name, _dict(getattr(self, name)))
        self.support_status = {str(key): str(value) for key, value in _dict(self.support_status).items()}
        self.diagnostics = [str(token) for token in self.diagnostics]
        self.tests = [str(test) for test in self.tests]
        self.golden_fixture_intent = _read_record(self.golden_fixture_intent, GoldenFixtureIntent, status="missing")
        self.non_goals = [str(goal) for goal in self.non_goals]
        self.open_questions = [str(question) for question in self.open_questions]
        self.compiled_label_plans = _dict(self.compiled_label_plans)
        self.depth_cull = _dict(self.depth_cull)
        self.compiled_render_passes = canonical_json_value(
            _dict(self.compiled_render_passes), error_context="Compiled render passes")


def manifest_from_dict(data: Mapping[str, Any]) -> RecipeManifest:
    return RecipeManifest(
        schema_version=str(data.get("schema_version", _SCHEMA_VERSION)),
        **{name: str(data.get(name, "")) for name in _IDENTITY_FIELDS},
        **{name: _list(data.get(name)) for name in ("source_examples", *_RECORD_LIST_FIELDS)},
        **{name: _dict(data.get(name)) for name in _MAPPING_FIELDS},
        support_status=_dict(data.get("support_status")),
        diagnostics=_list(data.get("diagnostics")),
        tests=_list(data.get("tests")),
        golden_fixture_intent=_dict(data.get("golden_fixture_intent")),
        non_goals=_list(data.get("non_goals")),
        open_questions=_list(data.get("open_questions")),
        compiled_label_plans=_dict(data.get("compiled_label_plans")),
        depth_cull=_dict(data.get("depth_cull")),
        compiled_render_passes=_dict(data.get("compiled_render_passes")),
    )


def manifest_to_dict(manifest: RecipeManifest) -> dict[str, Any]:
    payload = {
        "schema_version": str(manifest.schema_version),
        **{name: str(getattr(manifest, name)) for name in _IDENTITY_FIELDS},
        "source_examples": [str(path) for path in manifest.source_examples],
        **{
            name: [encode(item) for item in getattr(manifest, name)]
            for name, (_, _, encode) in _RECORD_LIST_FIELDS.items()
        },
        **{name: _json_value(getattr(manifest, name)) for name in _MAPPING_FIELDS},
        "support_status": _json_value(manifest.support_status),
        "diagnostics": [str(token) for token in manifest.diagnostics],
        "tests": [str(test) for test in manifest.tests],
        "golden_fixture_intent": _golden_fixture_intent_to_dict(manifest.golden_fixture_intent),
        "non_goals": [str(goal) for goal in manifest.non_goals],
        "open_questions": [str(question) for question in manifest.open_questions],
    }
    # SUTURA compiled-plan fields are serialized only when present so legacy
    # (non-compiled) manifests keep their existing byte format; a compiled
    # manifest always carries both keys and round-trips byte-identically.
    if manifest.compiled_label_plans or manifest.depth_cull:
        payload["compiled_label_plans"] = _json_value(manifest.compiled_label_plans)
        payload["depth_cull"] = _json_value(manifest.depth_cull)
    if manifest.compiled_render_passes:
        payload["compiled_render_passes"] = _json_value(manifest.compiled_render_passes)
    return payload


def manifest_to_json(manifest: RecipeManifest) -> str:
    payload = canonical_json_value(
        manifest_to_dict(manifest), error_context="RecipeManifest serialization"
    )
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def manifest_from_json(text: str) -> RecipeManifest:
    return manifest_from_dict(json.loads(text))


def load_manifest(path: str | Path) -> RecipeManifest:
    return manifest_from_json(Path(path).read_text(encoding="utf-8"))


def save_manifest(manifest: RecipeManifest, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest_to_json(manifest), encoding="utf-8")


def recipe_manifest(value: Any, *, golden_fixture_intent: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a deterministic, JSON-safe summary for a MapScene recipe."""

    recipe = dict(_recipe_payload(value))
    terrain = dict(recipe.get("terrain") or {})
    output = dict(recipe.get("output") or {})
    layers = []
    for index, layer in enumerate(recipe.get("layers") or ()):
        if not isinstance(layer, Mapping):
            continue
        layer_id = str(layer.get("layer_id") or _layer_id(layer, f"layer_{index}"))
        metadata = layer.get("metadata")
        layers.append(
            {
                "layer_id": layer_id,
                "kind": str(layer.get("kind") or type(layer).__name__),
                "crs": layer.get("crs"),
                "path": layer.get("path") or layer.get("source"),
                "source_id": metadata.get("source_id") if isinstance(metadata, Mapping) else None,
                "hash": _stable_hash(layer),
            }
        )
    terrain_metadata = terrain.get("metadata")
    manifest = {
        "kind": "mapscene_recipe_manifest",
        "schema": "forge3d.mapscene.recipe_manifest.v1",
        "recipe_hash": _stable_hash(recipe),
        "terrain": {
            "path": terrain.get("path"),
            "crs": terrain.get("crs"),
            "source_id": terrain_metadata.get("source_id") if isinstance(terrain_metadata, Mapping) else None,
            "hash": _stable_hash(terrain),
        },
        "output": {
            "width": int(output.get("width", 0) or 0),
            "height": int(output.get("height", 0) or 0),
            "format": str(output.get("format", "png")),
            "samples": int(output.get("samples", 1) or 1),
            "aovs": list(output.get("aovs") or ()),
            "hdr": bool(output.get("hdr", False)),
        },
        "layers": layers,
    }
    if recipe.get("render_passes"):
        manifest["render_passes"] = canonical_json_value(
            recipe["render_passes"], error_context="Render pass summary")
    golden_payload = _golden_fixture_payload(golden_fixture_intent)
    if golden_payload is not None:
        manifest["golden_fixture_intent"] = golden_payload
    return manifest


def validate_manifest(manifest: RecipeManifest | Mapping[str, Any], *, repo_root: str | Path | None = None) -> list[str]:
    data = manifest_to_dict(manifest) if isinstance(manifest, RecipeManifest) else dict(manifest)
    emitted: set[str] = set()

    emit = emitted.add

    for field_name in _REQUIRED_FIELDS:
        if field_name not in data:
            emit("recipe_manifest_missing_field")

    schema_version = data.get("schema_version")
    if not isinstance(schema_version, str):
        emit("recipe_manifest_invalid_field")
    elif schema_version != _SCHEMA_VERSION:
        emit("recipe_manifest_schema_version_unsupported")

    family = data.get("recipe_family")
    if not isinstance(family, str) or not family:
        emit("recipe_manifest_invalid_field")
    elif family not in _ALLOWED_FAMILIES:
        emit("recipe_manifest_unknown_family")

    status = data.get("status")
    if not isinstance(status, str) or not status:
        emit("recipe_manifest_invalid_field")
    elif status not in _ALLOWED_STATUSES:
        emit("recipe_manifest_invalid_status")
    elif status == "exists_only_as_example_or_script_logic":
        emit("recipe_manifest_example_only")

    _validate_string(data.get("recipe_id"), emit)
    _validate_string_list(data.get("source_examples"), emit)
    _validate_records(data.get("source_evidence"), emit, _validate_evidence)
    inputs: list[Mapping[str, Any]] = []
    for field_name in ("required_inputs", "optional_inputs"):
        _validate_records(data.get(field_name), emit, _validate_input, inputs)
    _validate_records(data.get("produced_outputs"), emit, _validate_output, data.get("render_export_defaults"))
    _validate_records(data.get("layers"), emit, _validate_layer)
    for name in _MAPPING_FIELDS:
        _validate_mapping(data.get(name), emit)
    _validate_support_status(data.get("support_status"), emit)
    _validate_diagnostics(data.get("diagnostics"), emit)
    _validate_string_list(data.get("tests"), emit)
    _validate_golden(data.get("golden_fixture_intent"), emit)
    _validate_string_list(data.get("non_goals"), emit)
    _validate_string_list(data.get("open_questions"), emit)
    _validate_sources(data, Path(repo_root) if repo_root is not None else Path.cwd(), emit)

    if _spatial_input_count(inputs) > 1 and not _has_alignment(data.get("alignment")):
        emit("recipe_manifest_alignment_unspecified")

    support_status = data.get("support_status")
    if isinstance(support_status, Mapping):
        if support_status.get("mapscene_compatibility") == "partially_proven":
            emit("recipe_manifest_mapscene_partial")
        if any(value == "exists_only_as_example_or_script_logic" for value in support_status.values()):
            emit("recipe_manifest_example_only")

    return [token for token in _DIAGNOSTIC_TOKENS if token in emitted]


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return list(value) if isinstance(value, tuple) else []


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _recipe_payload(value: Any) -> Mapping[str, Any]:
    if hasattr(value, "recipe"):
        value = value.recipe
    if hasattr(value, "to_dict") and callable(value.to_dict):
        from inspect import signature

        # Detect the serializer's explicit capability without importing any
        # scene/native backend into this offline manifest module.
        try:
            compact = "include_pass_data" in signature(value.to_dict).parameters
        except (TypeError, ValueError):
            compact = False  # Opaque serializers retain their existing call.
        payload = value.to_dict(include_pass_data=False) if compact else value.to_dict()
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:
        raise TypeError("recipe_manifest expects a MapScene, SceneRecipe, or recipe mapping")
    recipe = payload.get("recipe") if isinstance(payload.get("recipe"), Mapping) else payload
    if not isinstance(recipe, Mapping):
        raise TypeError("recipe_manifest could not find a recipe mapping")
    # Self-contained mapping inputs necessarily carry pixels. Normalize each
    # inline snapshot once so all public representations hash the same recipe.
    passes = recipe.get("render_passes") or {}
    images = passes.get("inputs") or {}
    if any("rgba" in image for image in images.values()):
        from .render_pass import RenderPassInput

        recipe = dict(recipe)
        recipe["render_passes"] = dict(passes, inputs={
            name: RenderPassInput.from_dict(image)._asset_descriptor() if "rgba" in image else dict(image)
            for name, image in images.items()})
    return recipe


def _golden_fixture_payload(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    payload = dict(value)
    tolerance = dict(payload.get("tolerance") or {})
    if "ssim_min" not in tolerance:
        tolerance["ssim_min"] = 0.995
    if "mean_abs_max" not in tolerance:
        tolerance["mean_abs_max"] = 2.0
    return {
        "schema": "forge3d.mapscene.golden_fixture_intent.v1",
        "scene_id": str(payload.get("scene_id") or payload.get("id") or ""),
        "family": str(payload.get("family") or ""),
        "status": str(payload.get("status") or "active"),
        "golden_path": str(payload.get("golden_path") or ""),
        "command": str(payload.get("command") or ""),
        "backend": str(payload.get("backend") or "mapscene"),
        "tolerance": {
            "ssim_min": float(tolerance["ssim_min"]),
            "mean_abs_max": float(tolerance["mean_abs_max"]),
        },
    }


def _read_record(value: Any, record_type: type, **required_defaults: Any) -> Any:
    """Coerce required fields to their default's type and keep optional values as supplied."""
    if isinstance(value, record_type):
        return value
    values = {}
    for member in _fields(record_type):
        name = member.name
        if name in required_defaults:
            default = required_defaults[name]
            values[name] = type(default)(value.get(name, default))
        else:
            values[name] = value.get(name)
    return record_type(**values)


def _with_optional_fields(data: dict[str, Any], item: Any, **converters: type) -> dict[str, Any]:
    for name, convert in converters.items():
        if getattr(item, name) is not None:
            data[name] = convert(getattr(item, name))
    return data


def _source_evidence_to_dict(item: SourceEvidence) -> dict[str, Any]:
    return _with_optional_fields({"path": str(item.path)}, item, line_start=int, line_end=int, note=str)


def _recipe_input_to_dict(item: RecipeInput) -> dict[str, Any]:
    data: dict[str, Any] = {"name": str(item.name), "kind": str(item.kind)}
    for key in ("crs", "shape", "format", "role"):
        value = getattr(item, key)
        if value is not None:
            data[key] = _json_value(value)
    return data


def _recipe_output_to_dict(item: RecipeOutput) -> dict[str, Any]:
    return _with_optional_fields(
        {"kind": str(item.kind), "format": str(item.format)}, item, path=str, deterministic=bool,
    )


def _recipe_layer_to_dict(item: RecipeLayer) -> dict[str, Any]:
    data: dict[str, Any] = {
        "layer_id": str(item.layer_id),
        "layer_type": str(item.layer_type),
        "role": str(item.role),
        "required": bool(item.required),
    }
    return _with_optional_fields(data, item, style_ref=str)


def _golden_fixture_intent_to_dict(item: GoldenFixtureIntent) -> dict[str, Any]:
    data: dict[str, Any] = {"status": str(item.status)}
    for key in ("source_test", "source_file", "note"):
        value = getattr(item, key)
        if value is not None:
            data[key] = str(value)
    return data


_INPUT_RECORD = (RecipeInput, {"name": "", "kind": ""}, _recipe_input_to_dict)
_RECORD_LIST_FIELDS: dict[str, tuple[type, Mapping[str, Any], Callable[[Any], dict[str, Any]]]] = {
    "source_evidence": (SourceEvidence, {"path": ""}, _source_evidence_to_dict),
    "required_inputs": _INPUT_RECORD,
    "optional_inputs": _INPUT_RECORD,
    "produced_outputs": (RecipeOutput, {"kind": "", "format": ""}, _recipe_output_to_dict),
    "layers": (
        RecipeLayer,
        {"layer_id": "", "layer_type": "", "role": "", "required": False},
        _recipe_layer_to_dict,
    ),
}

_REQUIRED_FIELDS = (
    "schema_version",
    *_IDENTITY_FIELDS,
    "source_examples",
    *_RECORD_LIST_FIELDS,
    *_MAPPING_FIELDS,
    "support_status",
    "diagnostics",
    "tests",
    "golden_fixture_intent",
    "non_goals",
    "open_questions",
)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    return value


def _validate_string(value: Any, emit: Any) -> None:
    if not isinstance(value, str) or not value:
        emit("recipe_manifest_invalid_field")


def _validate_string_list(value: Any, emit: Any) -> None:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        emit("recipe_manifest_invalid_field")


def _validate_mapping(value: Any, emit: Any) -> None:
    if not isinstance(value, Mapping):
        emit("recipe_manifest_invalid_field")


def _validate_records(value: Any, emit: Any, validate: Any, *args: Any) -> None:
    if not isinstance(value, list):
        emit("recipe_manifest_invalid_field")
        return
    for item in value:
        if isinstance(item, Mapping):
            validate(item, emit, *args)
        else:
            emit("recipe_manifest_invalid_field")


def _validate_evidence(item: Mapping[str, Any], emit: Any) -> None:
    if not isinstance(item.get("path"), str) or not item.get("path"):
        emit("recipe_manifest_invalid_field")
        return
    for key in ("line_start", "line_end"):
        if item.get(key) is not None and not isinstance(item.get(key), int):
            emit("recipe_manifest_invalid_field")
    if item.get("note") is not None and not isinstance(item.get("note"), str):
        emit("recipe_manifest_invalid_field")


def _validate_input(item: Mapping[str, Any], emit: Any, inputs: list[Mapping[str, Any]]) -> None:
    if not isinstance(item.get("name"), str) or not isinstance(item.get("kind"), str):
        emit("recipe_manifest_invalid_field")
        return
    inputs.append(item)
    for key in ("crs", "format", "role"):
        if item.get(key) is not None and not isinstance(item.get(key), str):
            emit("recipe_manifest_invalid_field")


def _validate_output(item: Mapping[str, Any], emit: Any, render_defaults: Any) -> None:
    if not isinstance(item.get("kind"), str) or not isinstance(item.get("format"), str):
        emit("recipe_manifest_invalid_field")
        return
    path = item.get("path")
    if path is not None and not isinstance(path, str):
        emit("recipe_manifest_invalid_field")
    if item.get("deterministic") is not None and not isinstance(item.get("deterministic"), bool):
        emit("recipe_manifest_invalid_field")
    if _requires_render_path(item) and path is None and not _has_example_defined_path_policy(render_defaults):
        emit("recipe_manifest_render_path_unspecified")


def _validate_layer(item: Mapping[str, Any], emit: Any) -> None:
    for key in ("layer_id", "layer_type", "role"):
        if not isinstance(item.get(key), str) or not item.get(key):
            emit("recipe_manifest_invalid_field")
    if not isinstance(item.get("required"), bool):
        emit("recipe_manifest_invalid_field")
    layer_type = item.get("layer_type")
    if isinstance(layer_type, str) and layer_type not in _ALLOWED_LAYER_TYPES:
        emit("recipe_manifest_unsupported_layer")


def _validate_support_status(value: Any, emit: Any) -> None:
    if not isinstance(value, Mapping):
        emit("recipe_manifest_invalid_field")
        return
    for status in value.values():
        if not isinstance(status, str):
            emit("recipe_manifest_invalid_field")
        elif status not in _ALLOWED_STATUSES:
            emit("recipe_manifest_invalid_status")


def _validate_diagnostics(value: Any, emit: Any) -> None:
    if not isinstance(value, list):
        emit("recipe_manifest_invalid_field")
        return
    for token in value:
        if not isinstance(token, str) or token not in _DIAGNOSTIC_SET:
            emit("recipe_manifest_invalid_field")


def _validate_golden(value: Any, emit: Any) -> None:
    if not isinstance(value, Mapping):
        emit("recipe_manifest_invalid_field")
        return
    status = value.get("status")
    if not isinstance(status, str) or status not in _GOLDEN_STATUSES:
        emit("recipe_manifest_invalid_field")
    elif status != "exists":
        emit("recipe_manifest_golden_not_selected")


def _validate_sources(data: Mapping[str, Any], repo_root: Path, emit: Any) -> None:
    for source in data.get("source_examples") if isinstance(data.get("source_examples"), list) else []:
        if isinstance(source, str) and source and not _is_repo_relative_path(source):
            emit("recipe_manifest_invalid_field")
            continue
        if isinstance(source, str) and source and not _local_path_exists(repo_root, source):
            emit("recipe_manifest_missing_source")
    evidence = data.get("source_evidence")
    if isinstance(evidence, list):
        for item in evidence:
            path = item.get("path") if isinstance(item, Mapping) else None
            if isinstance(path, str) and path and not _is_repo_relative_path(path):
                emit("recipe_manifest_invalid_field")
                continue
            if isinstance(path, str) and path and not _local_path_exists(repo_root, path):
                emit("recipe_manifest_missing_source")


def _is_repo_relative_path(path: str) -> bool:
    candidate = Path(path)
    return not candidate.is_absolute() and not candidate.drive and ".." not in candidate.parts


def _local_path_exists(repo_root: Path, path: str) -> bool:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.exists()


def _spatial_input_count(inputs: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for item in inputs:
        text = " ".join(str(item.get(key, "")).lower() for key in ("name", "kind", "role"))
        if any(hint in text for hint in _SPATIAL_INPUT_HINTS):
            count += 1
    return count


def _has_alignment(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return any(value.get(key) not in (None, "", [], {}) for key in ("crs", "extent", "resolution", "transform", "notes"))


def _requires_render_path(output: Mapping[str, Any]) -> bool:
    kind = str(output.get("kind", "")).lower()
    fmt = str(output.get("format", "")).lower()
    return kind in {"render", "export", "snapshot", "poster", "bundle"} or fmt in {"png", "rgba", "jpg", "jpeg", "tif", "tiff"}


def _has_example_defined_path_policy(render_defaults: Any) -> bool:
    return isinstance(render_defaults, Mapping) and (
        render_defaults.get("path") == "example_defined"
        or render_defaults.get("path_policy") == "example_defined"
    )


class _CallableRecipeManifestModule(types.ModuleType):
    def __call__(
        self,
        value: Any,
        *,
        golden_fixture_intent: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return recipe_manifest(value, golden_fixture_intent=golden_fixture_intent)


sys.modules[__name__].__class__ = _CallableRecipeManifestModule
