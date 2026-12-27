# python/forge3d/geometry.py
# High-level geometry API exposing extrusion, primitives, validation, and welding
# Exists to provide a typed Python surface over Forge3D geometry core for Workstream F
# RELEVANT FILES:src/geometry/mod.rs,src/geometry/extrude.rs,src/geometry/primitives.rs,tests/test_f1_extrude.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ._native import require_native_module as _ensure_native


@dataclass
class MeshBuffers:
    """Simple mesh container mirroring the Rust MeshBuffers struct."""

    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    tangents: np.ndarray | None = None

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        if self.indices.ndim == 2:
            return int(self.indices.shape[0])
        return int(self.indices.size // 3)


def _to_float32(array: np.ndarray, expected_cols: int, *, allow_empty: bool = False) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if allow_empty and not arr.size:
        return np.empty((0, expected_cols), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(f"expected array with shape (N, {expected_cols})")
    return np.ascontiguousarray(arr)


def _to_uint32(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.uint32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("indices must have shape (M, 3) or flat multiple of three")
    return np.ascontiguousarray(arr)


def _tangent_array(values: np.ndarray) -> np.ndarray:
    tangents = np.asarray(values, dtype=np.float32)
    if tangents.size and (tangents.ndim != 2 or tangents.shape[1] != 4):
        raise ValueError("tangents must have shape (N, 4)")
    return tangents


def _mesh_from_py(obj: Dict[str, Any]) -> MeshBuffers:
    tangents = obj.get("tangents")
    tarr = None if tangents is None else _tangent_array(tangents)
    return MeshBuffers(
        positions=np.asarray(obj["positions"], dtype=np.float32),
        normals=np.asarray(obj["normals"], dtype=np.float32),
        uvs=np.asarray(obj["uvs"], dtype=np.float32),
        indices=np.asarray(obj["indices"], dtype=np.uint32).reshape(-1, 3),
        tangents=tarr,
    )


def _mesh_to_py(mesh: MeshBuffers) -> Dict[str, Any]:
    payload = {
        "positions": _to_float32(mesh.positions, 3),
        "normals": _to_float32(mesh.normals, 3, allow_empty=True),
        "uvs": _to_float32(mesh.uvs, 2, allow_empty=True),
        "indices": _to_uint32(mesh.indices),
        "tangents": None,
    }
    if getattr(mesh, "tangents", None) is not None:
        tangents = _tangent_array(mesh.tangents)
        payload["tangents"] = np.ascontiguousarray(tangents) if tangents.size else np.empty((0, 4), dtype=np.float32)
    return payload


def _native_mesh(mesh: MeshBuffers) -> Tuple[Any, Dict[str, Any]]:
    return _ensure_native(), _mesh_to_py(mesh)


def extrude_polygon(polygon: np.ndarray, height: float, cap_uv_scale: float = 1.0) -> MeshBuffers:
    """Extrude a planar polygon into a prism mesh."""

    _forge3d = _ensure_native()
    poly = _to_float32(np.asarray(polygon), 2)
    result = _forge3d.geometry_extrude_polygon_py(poly, float(height), float(cap_uv_scale))
    return _mesh_from_py(result)  # type: ignore[arg-type]


def primitive_mesh(kind: str, **kwargs: Any) -> MeshBuffers:
    """Generate a unit primitive mesh (plane, box, sphere, cylinder, cone, torus)."""

    _forge3d = _ensure_native()
    params: Dict[str, Any] = {}
    for key in (
        "resolution",
        "radial_segments",
        "rings",
        "height_segments",
        "tube_segments",
        "radius",
        "tube_radius",
        "include_caps",
    ):
        if key in kwargs and kwargs[key] is not None:
            params[key] = kwargs[key]
    result = _forge3d.geometry_generate_primitive_py(kind, params if params else None)
    return _mesh_from_py(result)  # type: ignore[arg-type]


def validate_mesh(positions: np.ndarray, indices: np.ndarray) -> Dict[str, Any]:
    """Run topology validation on a mesh."""

    _forge3d = _ensure_native()
    pos = _to_float32(positions, 3)
    idx = _to_uint32(indices)
    return _forge3d.geometry_validate_mesh_py(pos, idx)


def weld_mesh(
    positions: np.ndarray,
    indices: np.ndarray,
    uvs: Optional[np.ndarray] = None,
    *,
    position_epsilon: float = 1e-5,
    uv_epsilon: float = 1e-4,
) -> Tuple[MeshBuffers, np.ndarray, int]:
    """Weld vertices within the provided tolerances and recompute normals."""

    _forge3d = _ensure_native()
    pos = _to_float32(positions, 3)
    idx = _to_uint32(indices)
    uv_array = None
    if uvs is not None:
        uv_array = _to_float32(uvs, 2)
    result = _forge3d.geometry_weld_mesh_py(
        pos,
        idx,
        uv_array,
        {
            "position_epsilon": float(position_epsilon),
            "uv_epsilon": float(uv_epsilon),
        },
    )
    mesh = _mesh_from_py(result["mesh"])  # type: ignore[arg-type]
    remap = np.asarray(result["remap"], dtype=np.uint32)
    collapsed = int(result["collapsed"])
    return mesh, remap, collapsed


def center_mesh(
    mesh: MeshBuffers,
    target: Optional[Tuple[float, float, float]] = None,
) -> Tuple[MeshBuffers, np.ndarray]:
    """Translate the mesh so that its bounding-box center matches ``target``.

    Returns the transformed mesh and the original center.
    """

    _forge3d, payload = _native_mesh(mesh)
    target_tuple = None if target is None else (float(target[0]), float(target[1]), float(target[2]))
    transformed_dict, previous_center = _forge3d.geometry_transform_center_py(payload, target_tuple)
    transformed_mesh = _mesh_from_py(transformed_dict)
    return transformed_mesh, np.asarray(previous_center, dtype=np.float32)


def scale_mesh(
    mesh: MeshBuffers,
    scale: Tuple[float, float, float],
    pivot: Optional[Tuple[float, float, float]] = None,
) -> Tuple[MeshBuffers, bool]:
    """Apply a non-uniform scale about the given pivot.

    Returns the transformed mesh and whether winding was flipped.
    """

    _forge3d, payload = _native_mesh(mesh)
    scale_tuple = (float(scale[0]), float(scale[1]), float(scale[2]))
    pivot_tuple = None if pivot is None else (float(pivot[0]), float(pivot[1]), float(pivot[2]))
    transformed_dict, flipped = _forge3d.geometry_transform_scale_py(payload, scale_tuple, pivot_tuple)
    return _mesh_from_py(transformed_dict), bool(flipped)


def flip_mesh_axis(mesh: MeshBuffers, axis: int) -> Tuple[MeshBuffers, bool]:
    """Flip the mesh across the specified axis (0=X, 1=Y, 2=Z).

    Returns the transformed mesh and whether winding was flipped.
    """

    _forge3d, payload = _native_mesh(mesh)
    transformed_dict, flipped = _forge3d.geometry_transform_flip_axis_py(payload, int(axis))
    return _mesh_from_py(transformed_dict), bool(flipped)


def swap_mesh_axes(mesh: MeshBuffers, axis_a: int, axis_b: int) -> Tuple[MeshBuffers, bool]:
    """Swap the specified coordinate axes on the mesh.

    Returns the transformed mesh and whether winding was flipped.
    """

    _forge3d, payload = _native_mesh(mesh)
    transformed_dict, flipped = _forge3d.geometry_transform_swap_axes_py(
        payload,
        int(axis_a),
        int(axis_b),
    )
    return _mesh_from_py(transformed_dict), bool(flipped)


def mesh_bounds(mesh: MeshBuffers) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return the axis-aligned bounding box of the mesh as ``(min, max)`` arrays."""

    _forge3d, payload = _native_mesh(mesh)
    bounds = _forge3d.geometry_transform_bounds_py(payload)
    if bounds is None:
        return None
    min_bounds, max_bounds = bounds
    return (
        np.asarray(min_bounds, dtype=np.float32),
        np.asarray(max_bounds, dtype=np.float32),
    )


def unwrap_planar(mesh: MeshBuffers, axis: int = 2) -> MeshBuffers:
    """Planar UV unwrap dropping the specified axis (0=X, 1=Y, 2=Z).

    Generates UVs in [0,1] based on the mesh AABB projected onto the remaining axes.
    """
    _forge3d, payload = _native_mesh(mesh)
    out = _forge3d.uv_planar_unwrap_py(payload, int(axis))
    return _mesh_from_py(out)  # type: ignore[arg-type]


def _instance_transforms(transforms: np.ndarray) -> np.ndarray:
    arr = np.asarray(transforms, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 16:
        raise ValueError("transforms must have shape (N,16) row-major 4x4")
    return arr


def instance_mesh(mesh: MeshBuffers, transforms: np.ndarray) -> MeshBuffers:
    """Instance a base mesh by a set of 4x4 row-major transforms.

    Parameters
    ----------
    mesh: MeshBuffers
        Base geometry to instance.
    transforms: (N,16) float32
        Row-major 4x4 transforms; one per instance.
    """
    _forge3d, payload = _native_mesh(mesh)
    arr = _instance_transforms(transforms)
    out = _forge3d.geometry_instance_mesh_py(payload, arr)
    return _mesh_from_py(out)  # type: ignore[arg-type]


def gpu_instancing_available() -> bool:
    """Return True if the native GPU instancing path is available in this build.

    Notes
    -----
    - In CPU-only environments, this will typically return False.
    - When available, GPU instancing enables per-instance transforms with indirect draws.
    """
    _forge3d = _ensure_native()
    fn = getattr(_forge3d, "gpu_instancing_available_py", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def instance_mesh_gpu_render(
    mesh: MeshBuffers,
    transforms: np.ndarray,
    width: int = 512,
    height: int = 512,
    *,
    certificate: bool | str = False,
    cache: str | None = None,
    pbr: Dict[str, Any] | None = None,
    camera: Dict[str, Any] | None = None,
    return_depth: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Render an instanced mesh via the native GPU instancing path, returning an RGBA8 image.

    Parameters
    ----------
    mesh : MeshBuffers
        Base mesh to instance.
    transforms : (N,16) float32
        Row-major 4x4 transforms, one per instance.
    width, height : int
        Output image dimensions.
    pbr : dict, optional
        Solid-material PBR mode: base_color (RGBA), roughness, metallic,
        environment (constant linear RGB radiance), and sun_color (RGB).
        Uses precomputed IBL and requires enable-pbr/enable-tbn. The default
        remains legacy lighting. This entry point has no shadow-caster pass.
    camera : dict, optional
        An orbit camera ``{"eye": (x, y, z), "target": (x, y, z),
        "up": (x, y, z), "fov_deg": 45.0, "aspect": width / height,
        "near": 0.1, "far": 100.0}`` in the transforms' world units. Only
        ``eye`` is required; an omitted key or ``None`` takes the default
        shown (``aspect`` defaults to ``width / height``). The view is
        right-handed look-at, ``fov_deg`` is the vertical field of view in
        degrees and the projection uses the wgpu depth range, as for every
        engine camera. Pixel (0, 0) is the image's top-left corner. Pass the
        terrain's own ``near``/``far`` (metres) when compositing over a still.
        Omitting ``camera`` keeps the renderer's original fixed view (eye
        (3, 2, 3) looking at the origin, +Y up, 45 degrees, 0.1..100).
        The camera is validated before anything is drawn: non-finite values,
        eye equal to target, a zero or view-parallel ``up``, ``fov_deg``
        outside [0.01, 179], a non-positive ``aspect`` or ``near``, ``near >=
        far`` and unknown keys raise ``ValueError``.
    return_depth : bool, default False
        Also return the mesh's depth in the terrain depth AOV's convention
        (``AovFrame.depth()``): view depth mapped linearly from near..far to
        0..1, and 0 where nothing is drawn. With the terrain's camera, near and
        far, the mesh pixels that terrain does not hide are
        ``(depth > 0) & ((terrain == 0) | (depth <= terrain))``. The terrain
        AOV is stored in half precision, so surfaces closer than about
        ``(far - near) / 2048`` may not separate.

    Returns
    -------
    np.ndarray or (np.ndarray, np.ndarray)
        Image array of shape (height, width, 4), dtype=uint8 (RGBA). With
        ``return_depth``, also the float32 depth of shape (height, width).

    Notes
    -----
    - Requires the crate to be built with Cargo feature ``enable-gpu-instancing``.
    - In environments without GPU support, prefer the CPU ``instance_mesh`` and external rendering.
    """
    _forge3d = _ensure_native()
    from ._cache_policy import report_cache_bypass
    report_cache_bypass(cache, "geometry.instance_mesh_gpu_render")
    fn = getattr(_forge3d, "geometry_instance_mesh_gpu_render_py", None)
    if fn is None:
        raise RuntimeError(
            "GPU instanced renderer is not available. Build with Cargo feature 'enable-gpu-instancing'."
        )
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive")
    arr = _instance_transforms(transforms)
    native_camera = None if camera is None else mesh_camera_payload(camera, int(width), int(height))
    payload = _mesh_to_py(mesh)
    options = {} if pbr is None else {"pbr": pbr}
    if native_camera is not None:
        options["camera"] = native_camera
    if return_depth:
        options["return_depth"] = True
    return fn(int(width), int(height), payload, arr, certificate=certificate, **options)


#: Keys `instance_mesh_gpu_render(camera=...)` accepts.
MESH_CAMERA_KEYS = ("eye", "target", "up", "fov_deg", "aspect", "near", "far")
#: The renderer's original fixed camera; also the default of each omitted key
#: (``aspect`` defaults to the output's ``width / height``).
MESH_CAMERA_DEFAULTS: Dict[str, Any] = {
    "eye": (3.0, 2.0, 3.0),
    "target": (0.0, 0.0, 0.0),
    "up": (0.0, 1.0, 0.0),
    "fov_deg": 45.0,
    "near": 0.1,
    "far": 100.0,
}


def mesh_camera_payload(camera: Any, width: int, height: int) -> Dict[str, Any]:
    """Validate an `instance_mesh_gpu_render` camera and resolve its defaults.

    Returns the complete camera the native pass draws with (every key of
    `MESH_CAMERA_KEYS`, as Python floats). Raises ``ValueError`` for anything
    the renderer would refuse, so a bad camera never reaches the GPU. The
    native entry point repeats these checks for direct callers.
    """
    if not isinstance(camera, Mapping):
        raise ValueError("camera must be a mapping with at least an 'eye' position")
    unknown = sorted(str(key) for key in camera if key not in MESH_CAMERA_KEYS)
    if unknown:
        raise ValueError(
            f"unknown camera key(s) {unknown}; expected a subset of {list(MESH_CAMERA_KEYS)}"
        )
    if camera.get("eye") is None:
        raise ValueError("camera must include an 'eye' position")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive")

    def vector(key: str) -> Tuple[float, float, float]:
        raw = camera.get(key)
        value = MESH_CAMERA_DEFAULTS[key] if raw is None else raw
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"camera '{key}' must be three numbers") from error
        if array.shape != (3,) or not np.all(np.isfinite(array)):
            raise ValueError(f"camera '{key}' must be a finite 3D vector")
        return (float(array[0]), float(array[1]), float(array[2]))

    def scalar(key: str, default: float) -> float:
        raw = camera.get(key)
        if raw is None:
            return float(default)
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(f"camera '{key}' must be a number")
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"camera '{key}' must be a number") from error
        if not np.isfinite(value):
            raise ValueError(f"camera '{key}' must be finite")
        return value

    eye, target, up = vector("eye"), vector("target"), vector("up")
    fov_deg = scalar("fov_deg", MESH_CAMERA_DEFAULTS["fov_deg"])
    aspect = scalar("aspect", float(width) / float(height))
    near = scalar("near", MESH_CAMERA_DEFAULTS["near"])
    far = scalar("far", MESH_CAMERA_DEFAULTS["far"])
    if not 0.01 <= fov_deg <= 179.0:
        raise ValueError(f"camera 'fov_deg' must be in [0.01, 179] degrees, got {fov_deg}")
    if aspect <= 0.0:
        raise ValueError(f"camera 'aspect' must be positive, got {aspect}")
    if near <= 0.0:
        raise ValueError(f"camera 'near' must be positive, got {near}")
    if near >= far:
        raise ValueError(f"camera 'near' ({near}) must be less than 'far' ({far})")
    # Degeneracy is judged at float32, the precision the native pass draws in.
    eye32, target32, up32 = (
        np.asarray(value, dtype=np.float32).astype(np.float64) for value in (eye, target, up)
    )
    forward = target32 - eye32
    forward_length = float(np.linalg.norm(forward))
    if not forward_length > float(np.finfo(np.float32).eps) * max(1.0, float(np.linalg.norm(eye32))):
        raise ValueError("camera 'eye' and 'target' must be distinct")
    up_length = float(np.linalg.norm(up32))
    if not up_length > 0.0:
        raise ValueError("camera 'up' must be a nonzero vector")
    if not float(np.linalg.norm(np.cross(forward / forward_length, up32 / up_length))) > 1e-4:
        raise ValueError("camera 'up' must not be parallel to the view direction (eye -> target)")
    return {
        "eye": eye,
        "target": target,
        "up": up,
        "fov_deg": fov_deg,
        "aspect": aspect,
        "near": near,
        "far": far,
    }


def generate_thick_polyline(
    path: np.ndarray,
    width_world: float,
    *,
    depth_offset: float = 0.0,
    join_style: str = "miter",
    miter_limit: float = 4.0,
) -> MeshBuffers:
    """Generate a thick 3D polyline as a ribbon with constant world-space width.

    Notes
    -----
    To achieve constant pixel width on screen for a camera at distance `z` and vertical FOV `fov_y`
    rendering to a height `H` in pixels, use:

    width_world ≈ pixel_width * (2*z*tan(fov_y/2) / H)
    """
    _forge3d = _ensure_native()
    arr = _to_float32(path, 3)
    out = _forge3d.geometry_generate_thick_polyline_py(
        arr, float(width_world), float(depth_offset), str(join_style), float(miter_limit)
    )
    return _mesh_from_py(out)  # type: ignore[arg-type]


def unwrap_spherical(mesh: MeshBuffers) -> MeshBuffers:
    """Spherical UV unwrap around the AABB center.

    Projects vertices onto a sphere and computes UVs from (phi, theta).
    """
    _forge3d, payload = _native_mesh(mesh)
    out = _forge3d.uv_spherical_unwrap_py(payload)
    return _mesh_from_py(out)  # type: ignore[arg-type]


# -----------------------------
# Phase 4: Subdivision (F11)
# -----------------------------

def _crease_edges(creases: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if creases is None:
        return None
    edges = np.asarray(creases, dtype=np.uint32)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("creases must have shape (K, 2)")
    return edges


def subdivide_mesh(
    mesh: MeshBuffers,
    levels: int = 1,
    *,
    creases: Optional[np.ndarray] = None,
    preserve_boundary: bool = True,
) -> MeshBuffers:
    """Refine a triangle mesh with Loop subdivision and optional crease/boundary preservation.

    Notes
    -----
    - Each level splits triangles and applies Loop vertex smoothing.
    - Crease edges (and boundaries if ``preserve_boundary``) keep mid-edge points and edge-aware smoothing.
    - UVs are interpolated with the same weights; normals are recomputed.
    """
    _forge3d, payload = _native_mesh(mesh)
    crease_arr = _crease_edges(creases)
    out = _forge3d.geometry_subdivide_py(payload, int(levels), crease_arr, bool(preserve_boundary))
    return _mesh_from_py(out)  # type: ignore[arg-type]


# -----------------------------
# Phase 4: Displacement (F12)
# -----------------------------

def displace_heightmap(
    mesh: MeshBuffers,
    heightmap: np.ndarray,
    scale: float = 1.0,
    *,
    uv_space: bool = False,
) -> MeshBuffers:
    """Displace vertices along normals using a heightmap sampled in XY or UV space.

    Parameters
    ----------
    heightmap: np.ndarray
        2D float32 array. Values are sampled bilinearly and multiplied by `scale`.
    scale: float
        Displacement scale.
    uv_space: bool
        If True, sample the heightmap using vertex UVs; otherwise sample over the mesh XY bounds.
    """
    _forge3d, payload = _native_mesh(mesh)
    from ._raster_sampling import height_array
    hm = height_array(heightmap)
    if hm.ndim != 2:
        raise ValueError("heightmap must be a 2D array")
    out = _forge3d.geometry_displace_heightmap_py(payload, hm, float(scale), bool(uv_space))
    return _mesh_from_py(out)  # type: ignore[arg-type]


def displace_procedural(mesh: MeshBuffers, amplitude: float = 1.0, frequency: float = 1.0) -> MeshBuffers:
    """Apply a simple procedural displacement along normals using sin/cos on XY.

    Parameters
    ----------
    amplitude: float
        Displacement amplitude.
    frequency: float
        Frequency in world units.
    """
    _forge3d, payload = _native_mesh(mesh)
    out = _forge3d.geometry_displace_procedural_py(payload, float(amplitude), float(frequency))
    return _mesh_from_py(out)  # type: ignore[arg-type]


# -----------------------------
# Phase 4: Curves & Tubes (F17)
# -----------------------------

def generate_ribbon(
    path: np.ndarray,
    width_start: float,
    width_end: float,
    *,
    join_style: str = "miter",
    miter_limit: float = 4.0,
    join_styles: Optional[np.ndarray] = None,
) -> MeshBuffers:
    """Generate a ribbon mesh (two-sided strip) along a 3D path with configurable join styles.

    Parameters
    ----------
    path: (N,3) float32 array of points.
    width_start, width_end: start/end width for tapering.
    join_style: one of {"miter", "bevel", "round"}.
    miter_limit: clamps miter length at sharp angles.
    """
    _forge3d = _ensure_native()
    arr = _to_float32(path, 3)
    js = None
    if join_styles is not None:
        js = np.asarray(join_styles, dtype=np.uint8)
    out = _forge3d.geometry_generate_ribbon_py(
        arr, float(width_start), float(width_end), str(join_style), float(miter_limit), js
    )
    return _mesh_from_py(out)  # type: ignore[arg-type]


def generate_tube(
    path: np.ndarray,
    radius_start: float,
    radius_end: float,
    *,
    radial_segments: int = 16,
    cap_ends: bool = True,
) -> MeshBuffers:
    """Generate a tube mesh along a 3D path.

    Parameters
    ----------
    path: (N,3) float32 array of points.
    radius_start, radius_end: start/end radius for tapering.
    radial_segments: number of segments around the tube (>=3).
    cap_ends: add end caps if True.
    """
    _forge3d = _ensure_native()
    arr = _to_float32(path, 3)
    out = _forge3d.geometry_generate_tube_py(arr, float(radius_start), float(radius_end), int(radial_segments), bool(cap_ends))
    return _mesh_from_py(out)  # type: ignore[arg-type]


def generate_tangents(mesh: MeshBuffers) -> np.ndarray:
    """Generate per-vertex tangents as (N, 4) float32 array [tx, ty, tz, w].

    Requires valid UVs and normals for best results. `w` encodes handedness (+1/-1).
    """
    _forge3d, payload = _native_mesh(mesh)
    return _forge3d.geometry_generate_tangents_py(payload)


def attach_tangents(mesh: MeshBuffers) -> MeshBuffers:
    """Generate and attach tangents to the mesh, returning a new mesh with `tangents` field set."""
    _forge3d, payload = _native_mesh(mesh)
    out = _forge3d.geometry_attach_tangents_py(payload)
    return _mesh_from_py(out)  # type: ignore[arg-type]


def subdivide_adaptive(
    mesh: MeshBuffers,
    *,
    edge_length_limit: Optional[float] = None,
    curvature_threshold: Optional[float] = None,
    max_levels: int = 3,
    creases: Optional[np.ndarray] = None,
    preserve_boundary: bool = True,
) -> MeshBuffers:
    """Adaptive subdivision selecting levels based on edge length and/or curvature thresholds.

    Parameters
    ----------
    edge_length_limit: optional float
        Target max edge length in world units.
    curvature_threshold: optional float (radians)
        Max dihedral angle across edges; if exceeded, refinement level increases.
    max_levels: int
        Clamp on maximum subdivision levels.
    creases: Optional[(K,2) uint32]
        Edge list for creases (preserve as sharp).
    preserve_boundary: bool
        Treat boundary edges as creases.
    """
    _forge3d, payload = _native_mesh(mesh)
    crease_arr = _crease_edges(creases)
    out = _forge3d.geometry_subdivide_adaptive_py(
        payload,
        None if edge_length_limit is None else float(edge_length_limit),
        None if curvature_threshold is None else float(curvature_threshold),
        int(max_levels),
        crease_arr,
        bool(preserve_boundary),
    )
    return _mesh_from_py(out)  # type: ignore[arg-type]


def simplify_mesh(mesh: MeshBuffers, target_ratio: float) -> MeshBuffers:
    """Simplify a mesh to approximately target_ratio of its original triangle count.

    Uses QEM edge-collapse. Normals are recomputed; UVs are best-effort.
    """
    _forge3d, payload = _native_mesh(mesh)
    result = _forge3d.geometry_simplify_mesh_py(payload, float(target_ratio))
    return _mesh_from_py(result)


def generate_lod_chain(
    mesh: MeshBuffers,
    ratios: list[float],
    *,
    min_triangles: int = 8,
) -> list[MeshBuffers]:
    """Generate a LOD chain from one high-detail mesh.

    Each level is simplified from the *original* mesh (not cascaded).
    ``ratios[0]`` must be 1.0. Ratios must be in strictly descending order in (0.0, 1.0].

    If a ratio produces fewer than ``min_triangles``, that level and all coarser
    levels are dropped. Duplicate outputs (same triangle count as a prior level)
    are also dropped.
    """
    if not ratios:
        raise ValueError("ratios must be a non-empty list")
    if abs(ratios[0] - 1.0) > 1e-6:
        raise ValueError("ratios[0] must be 1.0 — LOD 0 is always the original mesh")
    for i in range(1, len(ratios)):
        if ratios[i] >= ratios[i - 1]:
            raise ValueError(
                f"ratios must be in strictly descending order, "
                f"but ratios[{i}]={ratios[i]} >= ratios[{i-1}]={ratios[i-1]}"
            )
        if ratios[i] <= 0.0 or ratios[i] > 1.0:
            raise ValueError(f"ratios[{i}]={ratios[i]} must be in (0.0, 1.0]")

    chain: list[MeshBuffers] = [mesh]  # LOD 0 is always the original
    prev_tri_count = mesh.triangle_count

    for ratio in ratios[1:]:
        simplified = simplify_mesh(mesh, ratio)  # always from original
        tri_count = simplified.triangle_count
        if tri_count < min_triangles:
            break
        if tri_count >= prev_tri_count:
            continue  # deduplicate
        chain.append(simplified)
        prev_tri_count = tri_count

    return chain
