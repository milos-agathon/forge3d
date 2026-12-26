# python/forge3d/sdf.py
# Python bindings for SDF (Signed Distance Function) primitives and CSG operations
# Provides high-level interface for creating and rendering SDF scenes

import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from enum import Enum
import warnings
import os

from ._native import get_native_module as _get_native_module
from ._native import get_native_symbol as _get_native_symbol
from ._native import require_native_module as _require_native_module


def __getattr__(name):
    """Keep legacy native attributes importable while resolving them live."""
    if name == "__all__":
        native_exports = ["forge3d_native"] if _get_native_module() is not None else []
        return _SDF_EXPORTS + native_exports
    if name == "NATIVE_AVAILABLE":
        return _get_native_module() is not None
    if name == "forge3d_native":
        native = _get_native_module()
        if native is not None:
            return native
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if _get_native_module() is None:
    warnings.warn("Native SDF module not available, using fallback implementation")
    try:
        from . import _degradation as _degradation_sink

        _degradation_sink.record(
            "cpu_fallback",
            "sdf",
            "native SDF module unavailable; pure-Python evaluation",
        )
    except Exception:
        pass

# Opt-in to native SDF via env var; default to CPU fallback for broader compatibility
USE_NATIVE_SDF = os.environ.get("F3D_USE_NATIVE_SDF", "0") == "1"


class SdfPrimitiveType(Enum):
    """SDF primitive types"""
    SPHERE = 0
    BOX = 1
    CYLINDER = 2
    PLANE = 3
    TORUS = 4
    CAPSULE = 5


class CsgOperation(Enum):
    """CSG (Constructive Solid Geometry) operation types"""
    UNION = 0
    INTERSECTION = 1
    SUBTRACTION = 2
    SMOOTH_UNION = 3
    SMOOTH_INTERSECTION = 4
    SMOOTH_SUBTRACTION = 5


def _float_tuple(values):
    return tuple(float(value) for value in values)


# Native builder argument order and conversion for each Python record.
_NATIVE_PRIMITIVES = (
    (SdfPrimitiveType.SPHERE, "add_sphere", True, (("radius", float),)),
    (SdfPrimitiveType.BOX, "add_box", True, (("extents", _float_tuple),)),
    (SdfPrimitiveType.CYLINDER, "add_cylinder", True, (("radius", float), ("height", float))),
    (SdfPrimitiveType.PLANE, "add_plane", False, (("normal", _float_tuple), ("distance", float))),
    (SdfPrimitiveType.TORUS, "add_torus", True, (("major_radius", float), ("minor_radius", float))),
    (SdfPrimitiveType.CAPSULE, "add_capsule", False,
     (("point_a", _float_tuple), ("point_b", _float_tuple), ("radius", float))),
)
_NATIVE_OPERATIONS = (
    (CsgOperation.UNION, "union", False),
    (CsgOperation.INTERSECTION, "intersect", False),
    (CsgOperation.SUBTRACTION, "subtract", False),
    (CsgOperation.SMOOTH_UNION, "smooth_union", True),
    (CsgOperation.SMOOTH_INTERSECTION, "smooth_intersection", True),
    (CsgOperation.SMOOTH_SUBTRACTION, "smooth_subtraction", True),
)


class TraversalMode(Enum):
    """Hybrid traversal modes"""
    HYBRID = 0      # Both SDF and mesh
    SDF_ONLY = 1    # Only SDF geometry
    MESH_ONLY = 2   # Only mesh geometry


class SdfPrimitive:
    """SDF primitive wrapper"""

    def __init__(self, primitive_type: SdfPrimitiveType, center: Tuple[float, float, float],
                 material_id: int, **kwargs):
        """
        Create an SDF primitive

        Args:
            primitive_type: Type of primitive (sphere, box, etc.)
            center: Center position (x, y, z)
            material_id: Material identifier
            **kwargs: Primitive-specific parameters
        """
        self.primitive_type = primitive_type
        self.center = np.array(center, dtype=np.float32)
        self.material_id = material_id
        self.params = kwargs

    @classmethod
    def sphere(cls, center: Tuple[float, float, float], radius: float, material_id: int = 1) -> 'SdfPrimitive':
        """Create a sphere primitive"""
        return cls(SdfPrimitiveType.SPHERE, center, material_id, radius=radius)

    @classmethod
    def box(cls, center: Tuple[float, float, float], extents: Tuple[float, float, float],
            material_id: int = 1) -> 'SdfPrimitive':
        """Create a box primitive"""
        return cls(SdfPrimitiveType.BOX, center, material_id, extents=extents)

    @classmethod
    def cylinder(cls, center: Tuple[float, float, float], radius: float, height: float,
                 material_id: int = 1) -> 'SdfPrimitive':
        """Create a cylinder primitive"""
        return cls(SdfPrimitiveType.CYLINDER, center, material_id, radius=radius, height=height)

    @classmethod
    def plane(cls, normal: Tuple[float, float, float], distance: float,
              material_id: int = 1) -> 'SdfPrimitive':
        """Create a plane primitive"""
        return cls(SdfPrimitiveType.PLANE, (0, 0, 0), material_id, normal=normal, distance=distance)

    @classmethod
    def torus(cls, center: Tuple[float, float, float], major_radius: float, minor_radius: float,
              material_id: int = 1) -> 'SdfPrimitive':
        """Create a torus primitive"""
        return cls(SdfPrimitiveType.TORUS, center, material_id,
                  major_radius=major_radius, minor_radius=minor_radius)

    @classmethod
    def capsule(cls, point_a: Tuple[float, float, float], point_b: Tuple[float, float, float],
                radius: float, material_id: int = 1) -> 'SdfPrimitive':
        """Create a capsule primitive"""
        center = ((point_a[0] + point_b[0]) / 2, (point_a[1] + point_b[1]) / 2, (point_a[2] + point_b[2]) / 2)
        return cls(SdfPrimitiveType.CAPSULE, center, material_id,
                  point_a=point_a, point_b=point_b, radius=radius)

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        """Evaluate SDF at a point (CPU fallback)"""
        px, py, pz = point
        cx, cy, cz = self.center
        dx, dy, dz = px - cx, py - cy, pz - cz

        if self.primitive_type == SdfPrimitiveType.SPHERE:
            r = self.params['radius']
            return np.sqrt(dx*dx + dy*dy + dz*dz) - r

        elif self.primitive_type == SdfPrimitiveType.BOX:
            ex, ey, ez = self.params['extents']
            qx = abs(dx) - ex
            qy = abs(dy) - ey
            qz = abs(dz) - ez
            low, high = (np.minimum, np.maximum) if isinstance(qx, np.ndarray) else (min, max)
            return (np.sqrt(high(qx, 0)**2 + high(qy, 0)**2 + high(qz, 0)**2) +
                    low(high(high(qx, qy), qz), 0))

        elif self.primitive_type == SdfPrimitiveType.CYLINDER:
            r = self.params['radius']
            h = self.params['height'] / 2
            xz_dist = np.sqrt(dx*dx + dz*dz)
            radial_dist = xz_dist - r
            vertical_dist = abs(dy) - h
            return (np.sqrt(max(radial_dist, 0)**2 + max(vertical_dist, 0)**2) +
                   min(max(radial_dist, vertical_dist), 0))

        elif self.primitive_type == SdfPrimitiveType.PLANE:
            nx, ny, nz = self.params['normal']
            d = self.params['distance']
            return px * nx + py * ny + pz * nz + d

        elif self.primitive_type == SdfPrimitiveType.TORUS:
            major_r = self.params['major_radius']
            minor_r = self.params['minor_radius']
            xz_dist = np.sqrt(dx*dx + dz*dz)
            q_dist = np.sqrt((xz_dist - major_r)**2 + dy*dy)
            return q_dist - minor_r

        elif self.primitive_type == SdfPrimitiveType.CAPSULE:
            ax, ay, az = self.params['point_a']
            bx, by, bz = self.params['point_b']
            r = self.params['radius']
            # Simplified capsule SDF
            pa_x, pa_y, pa_z = px - ax, py - ay, pz - az
            ba_x, ba_y, ba_z = bx - ax, by - ay, bz - az
            h = np.clip(np.dot([pa_x, pa_y, pa_z], [ba_x, ba_y, ba_z]) /
                       np.dot([ba_x, ba_y, ba_z], [ba_x, ba_y, ba_z]), 0, 1)
            closest_x = ax + ba_x * h
            closest_y = ay + ba_y * h
            closest_z = az + ba_z * h
            return np.sqrt((px - closest_x)**2 + (py - closest_y)**2 + (pz - closest_z)**2) - r

        else:
            return float('inf')  # Unknown primitive


class SdfScene:
    """SDF scene containing multiple primitives and CSG operations"""

    def __init__(self):
        self.primitives: List[SdfPrimitive] = []
        self.operations: List[Dict[str, Any]] = []
        self._bounds: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None

    def add_primitive(self, primitive: SdfPrimitive) -> int:
        """Add a primitive to the scene, returns its index"""
        self.primitives.append(primitive)
        return len(self.primitives) - 1

    def add_operation(self, operation: CsgOperation, left: int, right: int,
                     smoothing: float = 0.0, material_id: int = 0) -> int:
        """Add a CSG operation between two nodes"""
        op_dict = {
            'operation': operation,
            'left': left,
            'right': right,
            'smoothing': smoothing,
            'material_id': material_id
        }
        self.operations.append(op_dict)
        return len(self.operations) - 1 + len(self.primitives)

    def set_bounds(self, min_point: Tuple[float, float, float],
                   max_point: Tuple[float, float, float]):
        """Set scene bounds for optimization"""
        self._bounds = (min_point, max_point)

    def get_bounds(self) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
        """Get scene bounds"""
        return self._bounds

    def evaluate(self, point: Tuple[float, float, float]) -> Tuple[float, int]:
        """
        Evaluate the SDF scene at a point (CPU fallback)

        Returns:
            Tuple of (distance, material_id)
        """
        if not self.primitives:
            return (float('inf'), 0)

        # If no operations, use simple union
        if not self.operations:
            if len(self.primitives) == 1:
                distance = self.primitives[0].evaluate(point)
                return (distance, self.primitives[0].material_id)

            # For multiple primitives, use simple union
            best_distance = float('inf')
            best_material = 0

            for prim in self.primitives:
                distance = prim.evaluate(point)
                if distance < best_distance:
                    best_distance = distance
                    best_material = prim.material_id

            return (best_distance, best_material)

        # Evaluate CSG tree
        return self._evaluate_csg_tree(point)

    def _evaluate_csg_tree(self, point: Tuple[float, float, float]) -> Tuple[float, int]:
        """Evaluate the full CSG tree at a point."""
        # Create evaluation results for all nodes (primitives + operations)
        results = {}

        # Evaluate all primitives first
        for i, prim in enumerate(self.primitives):
            distance = prim.evaluate(point)
            results[i] = (distance, prim.material_id)

        # Evaluate all operations in order
        for i, op in enumerate(self.operations):
            op_id = len(self.primitives) + i
            left_result = results[op['left']]
            right_result = results[op['right']]

            left_dist, left_mat = left_result
            right_dist, right_mat = right_result

            if op['operation'] == CsgOperation.UNION:
                if left_dist < right_dist:
                    result_dist = left_dist
                    result_mat = left_mat
                else:
                    result_dist = right_dist
                    result_mat = right_mat
            elif op['operation'] == CsgOperation.SUBTRACTION:
                # Subtract right from left: max(left, -right)
                result_dist = max(left_dist, -right_dist)
                result_mat = left_mat if result_dist == left_dist else op['material_id']
            elif op['operation'] == CsgOperation.INTERSECTION:
                result_dist = max(left_dist, right_dist)
                result_mat = left_mat if left_dist > right_dist else right_mat
            elif op['operation'] == CsgOperation.SMOOTH_UNION:
                smoothing = float(op['smoothing'])
                if smoothing <= 0.0:
                    result_dist = min(left_dist, right_dist)
                    result_mat = left_mat if left_dist < right_dist else right_mat
                else:
                    blend = float(np.clip(
                        0.5 + 0.5 * (right_dist - left_dist) / smoothing,
                        0.0,
                        1.0,
                    ))
                    result_dist = (
                        right_dist * (1.0 - blend)
                        + left_dist * blend
                        - smoothing * blend * (1.0 - blend)
                    )
                    result_mat = left_mat if blend >= 0.5 else right_mat
            elif op['operation'] in {
                CsgOperation.SMOOTH_INTERSECTION,
                CsgOperation.SMOOTH_SUBTRACTION,
            }:
                smoothing = float(op['smoothing'])
                rhs = -right_dist if op['operation'] == CsgOperation.SMOOTH_SUBTRACTION else right_dist
                if smoothing <= 0.0:
                    result_dist = max(left_dist, rhs)
                else:
                    blend = float(np.clip(
                        0.5 - 0.5 * (rhs - left_dist) / smoothing,
                        0.0,
                        1.0,
                    ))
                    result_dist = (
                        rhs * (1.0 - blend)
                        + left_dist * blend
                        + smoothing * blend * (1.0 - blend)
                    )
                result_mat = left_mat if result_dist == left_dist else op['material_id']
            else:
                raise ValueError(f"unsupported CSG operation: {op['operation']!r}")

            results[op_id] = (result_dist, result_mat)

        # Return the result of the last operation
        if self.operations:
            last_op_id = len(self.primitives) + len(self.operations) - 1
            return results[last_op_id]
        else:
            # Fallback to simple union
            return self.evaluate(point)

    def primitive_count(self) -> int:
        """Get number of primitives"""
        return len(self.primitives)

    def operation_count(self) -> int:
        """Get number of operations"""
        return len(self.operations)


class SdfSceneBuilder:
    """Builder pattern for constructing SDF scenes"""

    def __init__(self):
        self.scene = SdfScene()

    def add_sphere(self, center: Tuple[float, float, float], radius: float,
                   material_id: int = 1) -> Tuple['SdfSceneBuilder', int]:
        """Add a sphere primitive"""
        primitive = SdfPrimitive.sphere(center, radius, material_id)
        idx = self.scene.add_primitive(primitive)
        return self, idx

    def add_box(self, center: Tuple[float, float, float], extents: Tuple[float, float, float],
                material_id: int = 1) -> Tuple['SdfSceneBuilder', int]:
        """Add a box primitive"""
        primitive = SdfPrimitive.box(center, extents, material_id)
        idx = self.scene.add_primitive(primitive)
        return self, idx

    def add_cylinder(self, center: Tuple[float, float, float], radius: float, height: float,
                     material_id: int = 1) -> Tuple['SdfSceneBuilder', int]:
        """Add a cylinder primitive"""
        primitive = SdfPrimitive.cylinder(center, radius, height, material_id)
        idx = self.scene.add_primitive(primitive)
        return self, idx

    def add_torus(self, center: Tuple[float, float, float], major_radius: float,
                  minor_radius: float, material_id: int = 1) -> Tuple['SdfSceneBuilder', int]:
        """Add a torus primitive"""
        primitive = SdfPrimitive.torus(center, major_radius, minor_radius, material_id)
        idx = self.scene.add_primitive(primitive)
        return self, idx

    def union(self, left: int, right: int, material_id: int = 0) -> Tuple['SdfSceneBuilder', int]:
        """Union two nodes"""
        idx = self.scene.add_operation(CsgOperation.UNION, left, right, 0.0, material_id)
        return self, idx

    def smooth_union(self, left: int, right: int, smoothing: float,
                     material_id: int = 0) -> Tuple['SdfSceneBuilder', int]:
        """Smooth union two nodes"""
        idx = self.scene.add_operation(CsgOperation.SMOOTH_UNION, left, right, smoothing, material_id)
        return self, idx

    def subtract(self, left: int, right: int, material_id: int = 0) -> Tuple['SdfSceneBuilder', int]:
        """Subtract right node from left node"""
        idx = self.scene.add_operation(CsgOperation.SUBTRACTION, left, right, 0.0, material_id)
        return self, idx

    def intersect(self, left: int, right: int, material_id: int = 0) -> Tuple['SdfSceneBuilder', int]:
        """Intersect two nodes"""
        idx = self.scene.add_operation(CsgOperation.INTERSECTION, left, right, 0.0, material_id)
        return self, idx

    def with_bounds(self, min_point: Tuple[float, float, float],
                    max_point: Tuple[float, float, float]) -> 'SdfSceneBuilder':
        """Set scene bounds"""
        self.scene.set_bounds(min_point, max_point)
        return self

    def build(self) -> SdfScene:
        """Build the final scene"""
        return self.scene


_DEFAULT_EVALUATORS = (SdfScene.evaluate, SdfScene._evaluate_csg_tree, SdfPrimitive.evaluate)


def _batch_primitives(scene):
    """Return built-in solids in tie order, or leave evaluation to the scene."""
    if type(scene) is not SdfScene or "evaluate" in vars(scene) or "_evaluate_csg_tree" in vars(scene):
        return None
    if (SdfScene.evaluate, SdfScene._evaluate_csg_tree, SdfPrimitive.evaluate) != _DEFAULT_EVALUATORS:
        return None
    solids = scene.primitives
    for solid in solids:
        if (type(solid) is not SdfPrimitive or "evaluate" in vars(solid)
                or type(solid.material_id) is not int):
            return None
        if solid.primitive_type == SdfPrimitiveType.SPHERE:
            values = (solid.params["radius"],)
        elif solid.primitive_type == SdfPrimitiveType.BOX:
            values = solid.params["extents"]
            if type(values) not in (tuple, list):
                return None
        else:
            return None
        if (type(solid.center) is not np.ndarray or solid.center.shape != (3,)
                or solid.center.dtype != np.float32 or not np.isfinite(solid.center).all()
                or any(type(value) not in (int, float)
                       or (type(value) is int and abs(value) > 2**53) or not np.isfinite(value)
                       for value in values)):
            return None
    if not scene.operations:
        return solids
    if len(scene.operations) == 1 and len(solids) == 2:
        op = scene.operations[0]
        if (op["operation"] == CsgOperation.UNION
                and type(op["left"]) is int and type(op["right"]) is int
                and {op["left"], op["right"]} == {0, 1}):
            # Explicit union selects its right child on ties. The implicit
            # union above selects the first primitive instead.
            return [solids[op["right"]], solids[op["left"]]]
    return None


_CPU_COLORS = np.array([
    [0.6, 0.7, 0.9],  # sky
    [0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8], [0.9, 0.6, 0.3],
])


class HybridRenderer:
    """Hybrid renderer combining SDF raymarching with mesh BVH traversal"""

    def __init__(self, width: int = 512, height: int = 512):
        self.width = width
        self.height = height
        self.traversal_mode = TraversalMode.HYBRID
        self.early_exit_distance = 0.01
        self.shadow_softness = 4.0

        # Camera parameters
        self.camera_origin = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        self.camera_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.camera_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.fov_degrees = 45.0
        self.exposure = 1.0

        self._prepare_camera()

    def set_camera(self, origin: Tuple[float, float, float], target: Tuple[float, float, float],
                   up: Tuple[float, float, float] = (0, 1, 0), fov_degrees: float = 45.0):
        """Set camera parameters"""
        self.camera_origin = np.array(origin, dtype=np.float32)
        self.camera_target = np.array(target, dtype=np.float32)
        self.camera_up = np.array(up, dtype=np.float32)
        self.fov_degrees = fov_degrees
        self._prepare_camera()

    def set_traversal_mode(self, mode: TraversalMode):
        """Set traversal mode (hybrid, SDF only, or mesh only)"""
        self.traversal_mode = mode

    def set_performance_params(self, early_exit_distance: float = 0.01, shadow_softness: float = 4.0):
        """Set performance optimization parameters"""
        self.early_exit_distance = early_exit_distance
        self.shadow_softness = shadow_softness

    def _prepare_camera(self):
        """Prepare camera vectors"""
        forward = self.camera_target - self.camera_origin
        forward = forward / np.linalg.norm(forward)

        right = np.cross(forward, self.camera_up)
        right = right / np.linalg.norm(right)

        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        self.camera_forward = forward
        self.camera_right = right
        self.camera_up = up

    def render_sdf_scene(
        self,
        scene: SdfScene,
        spheres: Optional[List] = None,
        *,
        certificate: bool | str | os.PathLike[str] = False,
        cache: str | os.PathLike[str] | None = None,
    ) -> np.ndarray:
        """
        Render an SDF scene to RGBA8 image

        Args:
            scene: SDF scene to render
            spheres: Optional legacy spheres for compatibility

        Returns:
            RGBA8 image as numpy array with shape (height, width, 4)
        """
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "sdf.render_sdf_scene")
        from . import _degradation
        from . import certificate as _certificate

        if USE_NATIVE_SDF and _get_native_symbol("hybrid_render") is not None:
            try:
                with _certificate._render_capture(
                    "python.sdf.render", "sdf.native_cpu", draw_calls=1
                ):
                    image = self._render_native(scene, spheres or [])
            except Exception as e:
                warnings.warn(f"Native rendering failed: {e}, falling back to CPU")
            else:
                if certificate:
                    _certificate._emit_current_render_certificate(certificate)
                return image

        # CPU fallback implementation. Capture at the point the fallback is
        # actually selected so imports and unused renderer objects cannot leak
        # a degradation into an unrelated certificate.
        with _certificate._render_capture(
            "python.sdf.render", "sdf.python_cpu", draw_calls=1
        ):
            _degradation.record(
                "cpu_fallback",
                "sdf.render",
                "native SDF rendering unavailable or failed; pure-Python raymarching used",
            )
            image = self._render_cpu_fallback(scene, spheres or [])
        if certificate:
            _certificate._emit_current_render_certificate(certificate)
        return image

    def _render_native(self, scene: SdfScene, spheres: List) -> np.ndarray:
        """Render using native Rust implementation"""
        del spheres
        forge3d_native = _require_native_module()
        builder = forge3d_native.SdfSceneBuilder()
        node_handles: Dict[int, int] = {}

        for index, primitive in enumerate(scene.primitives):
            center = _float_tuple(primitive.center)
            material_id = int(primitive.material_id)
            for kind, method, uses_center, parameters in _NATIVE_PRIMITIVES:
                if primitive.primitive_type == kind:
                    create = getattr(builder, method)
                    prefix = (center,) if uses_center else ()
                    args = [convert(primitive.params[name]) for name, convert in parameters]
                    node = create(*prefix, *args, material_id)
                    break
            else:
                raise ValueError(f"unsupported SDF primitive: {primitive.primitive_type!r}")
            node_handles[index] = int(node)

        primitive_count = len(scene.primitives)
        for index, operation in enumerate(scene.operations):
            try:
                left = node_handles[int(operation['left'])]
                right = node_handles[int(operation['right'])]
            except KeyError as exc:
                raise ValueError(f"CSG operation references unknown node {exc.args[0]}") from exc
            material_id = int(operation['material_id'])
            kind = operation['operation']
            for operation_kind, method, smooth in _NATIVE_OPERATIONS:
                if kind == operation_kind:
                    combine = getattr(builder, method)
                    extra = (float(operation['smoothing']),) if smooth else ()
                    node = combine(left, right, *extra, material_id)
                    break
            else:
                raise ValueError(f"unsupported CSG operation: {kind!r}")
            node_handles[primitive_count + index] = int(node)

        native_scene = builder.build()
        camera = {
            "origin": _float_tuple(self.camera_origin),
            "target": _float_tuple(self.camera_target),
            "up": _float_tuple(self.camera_up),
            "fov_degrees": float(self.fov_degrees),
        }
        try:
            return forge3d_native.hybrid_render(  # type: ignore[attr-defined]
                int(self.width), int(self.height), native_scene, camera
            )
        except Exception as e:
            # Surface a clear error so the caller can fall back to CPU path
            raise RuntimeError(f"native hybrid_render failed: {e}")

    def _march_batches(self, solids, image):
        """March only the rays still in flight, with bounded temporary arrays."""
        pixels = image.reshape(-1, 4)
        pixels[:, 3] = 255
        colors = (_CPU_COLORS * 255).astype(np.uint8)
        pixels[:, :3] = colors[0]
        if not solids or not len(pixels):
            return image
        half_h = np.tan(np.radians(self.fov_degrees) * 0.5)
        half_w = (self.width / self.height) * half_h
        for start in range(0, len(pixels), 8192):
            live = np.arange(start, min(start + 8192, len(pixels)))
            y, x = np.divmod(live, self.width)
            dx = ((x + 0.5) / self.width * 2.0 - 1.0) * half_w
            dy = ((1.0 - (y + 0.5) / self.height) * 2.0 - 1.0) * half_h
            rays = (dx[:, None] * self.camera_right + dy[:, None] * self.camera_up
                    + self.camera_forward)
            # Keep the reference's three-component dot product. A reduction
            # over an axis can round differently near a grazing intersection.
            length = np.fromiter(map(np.linalg.norm, rays), dtype=np.float64, count=len(rays))
            rays /= length[:, None]
            t = np.full(len(live), 0.001)
            for _ in range(64):
                points = (self.camera_origin + rays * t[:, None]).T
                distance = np.full(len(live), np.inf)
                material = np.zeros(len(live), dtype=np.uint8)
                for solid in solids:
                    d = solid.evaluate(points)
                    nearer = d < distance
                    distance[nearer] = d[nearer]
                    mid = solid.material_id
                    material[nearer] = mid if mid in (1, 2, 3) else 4
                hit = distance < 0.001
                pixels[live[hit], :3] = colors[material[hit]]
                # All surviving distances are >= 0.001, above the scalar
                # marcher's minimum step of 0.0001.
                t += distance
                active = ~hit & (t < 100.0)
                if not active.any():
                    break
                live, rays, t = live[active], rays[active], t[active]
        return image

    def _render_cpu_fallback(self, scene: SdfScene, spheres: List) -> np.ndarray:
        """CPU fallback raymarching implementation"""
        del spheres
        image = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        if not image.size:
            return image
        # NumPy's legacy scalar promotion can make the original directions
        # float32. Leave that arithmetic and custom evaluators untouched.
        if (type(self.fov_degrees) in (float, int)
                and np.result_type(np.float64(1.0), self.camera_right) == np.float64):
            solids = _batch_primitives(scene)
            if solids is not None:
                return self._march_batches(solids, image)

        # Simple CPU raymarching
        for y in range(self.height):
            for x in range(self.width):
                # Generate ray
                ndc_x = ((x + 0.5) / self.width) * 2.0 - 1.0
                ndc_y = (1.0 - (y + 0.5) / self.height) * 2.0 - 1.0

                aspect = self.width / self.height
                half_h = np.tan(np.radians(self.fov_degrees) * 0.5)
                half_w = aspect * half_h

                ray_dir = np.array([ndc_x * half_w, ndc_y * half_h, -1.0])
                ray_dir = (ray_dir[0] * self.camera_right +
                          ray_dir[1] * self.camera_up +
                          ray_dir[2] * (-self.camera_forward))
                ray_dir = ray_dir / np.linalg.norm(ray_dir)

                # Raymarch
                t = 0.001
                max_t = 100.0
                max_steps = 64
                min_distance = 0.001

                color = _CPU_COLORS[0]

                for _ in range(max_steps):
                    if t >= max_t:
                        break

                    point = self.camera_origin + ray_dir * t
                    distance, material_id = scene.evaluate(tuple(point))

                    if distance < min_distance:
                        if material_id == 1:
                            color = _CPU_COLORS[1]
                        elif material_id == 2:
                            color = _CPU_COLORS[2]
                        elif material_id == 3:
                            color = _CPU_COLORS[3]
                        else:
                            color = _CPU_COLORS[4]
                        break

                    t += max(abs(distance), min_distance * 0.1)

                # Convert to 8-bit color
                color = np.clip(color * 255, 0, 255).astype(np.uint8)
                image[y, x, :3] = color
                image[y, x, 3] = 255  # Alpha

        return image

    def get_performance_metrics(self) -> Dict[str, float]:
        """Get performance metrics from last render"""
        return {
            'sdf_steps': 0,
            'bvh_nodes_visited': 0,
            'triangle_tests': 0,
            'total_rays': self.width * self.height,
            'sdf_hits': 0,
            'mesh_hits': 0,
            'performance_overhead': 0.0
        }


# Convenience functions
def create_sphere(center: Tuple[float, float, float], radius: float, material_id: int = 1) -> SdfPrimitive:
    """Create a sphere primitive"""
    return SdfPrimitive.sphere(center, radius, material_id)


def create_box(center: Tuple[float, float, float], extents: Tuple[float, float, float],
               material_id: int = 1) -> SdfPrimitive:
    """Create a box primitive"""
    return SdfPrimitive.box(center, extents, material_id)


def create_simple_scene() -> SdfScene:
    """Create a simple test scene with a few primitives"""
    builder = SdfSceneBuilder()

    # Add a sphere and box
    builder, sphere_idx = builder.add_sphere((0, 0, 0), 1.0, 1)
    builder, box_idx = builder.add_box((2, 0, 0), (0.8, 0.8, 0.8), 2)

    # Union them
    builder, _ = builder.union(sphere_idx, box_idx)

    return builder.build()


def render_simple_scene(
    width: int = 512,
    height: int = 512,
    *,
    certificate: bool | str | os.PathLike[str] = False,
    cache: str | os.PathLike[str] | None = None,
) -> np.ndarray:
    """Render a simple test scene"""
    scene = create_simple_scene()
    renderer = HybridRenderer(width, height)
    return renderer.render_sdf_scene(scene, certificate=certificate, cache=cache)


# Preserve wildcard imports of the legacy availability flag. Native helpers
# remain private; __getattr__ selects the native alias at the time of import.
_SDF_EXPORTS = [name for name in globals() if not name.startswith("_")] + ["NATIVE_AVAILABLE"]


# Example usage
if __name__ == "__main__":
    # Create a simple scene
    scene = create_simple_scene()
    print(f"Scene has {scene.primitive_count()} primitives and {scene.operation_count()} operations")

    # Test evaluation
    distance, material = scene.evaluate((0, 0, 0))
    print(f"Distance at origin: {distance}, material: {material}")

    # Render scene
    print("Rendering scene...")
    image = render_simple_scene(256, 256)
    print(f"Rendered image shape: {image.shape}")
