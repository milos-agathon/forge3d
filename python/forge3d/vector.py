"""Vector graphics API for forge3d.

This module provides high-level Python wrappers around the vector graphics
functionality, including polygons, lines, points, and graphs.
"""

import json
import numpy as np
from typing import Any, Mapping, Optional, List, Tuple
from ._checks import reject_if as _reject_if
from ._forge3d import (
    add_polygons_py,
    add_lines_py, 
    add_points_py,
    add_graph_py,
    clear_vectors_py,
    get_vector_counts_py,
)

__all__ = [
    'add_polygons',
    'add_lines',
    'add_points',
    'add_graph',
    'clear_vectors',
    'get_vector_counts',
    'render_analytic',
    'coverage_report',
    'VectorScene',
]


def _analytic_scene_json(scene: Mapping[str, Any]) -> str:
    _reject_if(not isinstance(scene, Mapping), "scene must be a mapping", TypeError)
    width = int(scene.get("width", 0))
    height = int(scene.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError("scene width and height must be positive")
    layers = scene.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("scene must contain at least one vector layer")
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"scene layer {index} must be a mapping")
        if layer.get("quality", "default") != "analytic":
            raise ValueError(
                f"scene layer {index} must explicitly set quality='analytic'; "
                "the existing vector pipelines remain the default"
            )
    return json.dumps(scene, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _render_analytic_details(
    scene: Mapping[str, Any],
    *,
    include_coverage: bool,
    include_records: bool,
    certificate: bool | str = False,
) -> dict[str, Any]:
    from . import vector_render_analytic_py as _render

    return _render(
        _analytic_scene_json(scene),
        include_coverage=bool(include_coverage),
        include_records=bool(include_records),
        certificate=certificate,
    )


def render_analytic(
    scene: Mapping[str, Any],
    *,
    certificate: bool | str = False,
) -> np.ndarray:
    """Render an explicitly analytic vector-layer scene to an RGBA snapshot.

    Every layer must set ``quality="analytic"``. This explicit opt-in keeps
    the existing polygon and feathered-line pipelines as unchanged defaults.
    Coordinates and stroke widths are in output pixels.
    """

    result = _render_analytic_details(
        scene,
        include_coverage=False,
        include_records=False,
        certificate=certificate,
    )
    return np.asarray(result["rgba"], dtype=np.uint8)


def coverage_report(
    scene: Mapping[str, Any],
    *,
    certificate: bool | str = False,
) -> dict[str, Any]:
    """Render an analytic scene and return measured coverage/debug statistics."""

    result = _render_analytic_details(
        scene,
        include_coverage=False,
        include_records=False,
        certificate=certificate,
    )
    report = dict(result["report"])
    execution_json = report.pop("execution_report_json")
    report["execution_report"] = json.loads(execution_json)
    return report


def _coordinates(
    values: np.ndarray, name: str, minimum: int, too_few: str, dimension: str = "N"
) -> np.ndarray:
    coords = np.asarray(values, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"{name} must have shape ({dimension}, 2), got {coords.shape}")
    if coords.shape[0] < minimum:
        raise ValueError(too_few)
    return np.ascontiguousarray(coords)


def _validate_color(color: Optional[Tuple[float, float, float, float]], name: str) -> None:
    if color is None:
        return
    if len(color) != 4:
        raise ValueError(f"{name} must be (r, g, b, a) tuple")
    if any(c < 0 or c > 1 for c in color):
        raise ValueError(f"{name} components must be in [0, 1]")


def add_polygons(
    exterior_coords: np.ndarray,
    holes: Optional[List[np.ndarray]] = None,
    fill_color: Optional[Tuple[float, float, float, float]] = None,
    stroke_color: Optional[Tuple[float, float, float, float]] = None,
    stroke_width: float = 1.0
) -> List[int]:
    """Add polygons to the vector scene.
    
    Parameters
    ----------
    exterior_coords : np.ndarray
        Exterior ring coordinates as (N, 2) array of [x, y] positions.
        Must be C-contiguous and float64.
    holes : List[np.ndarray], optional
        List of hole ring coordinates, each as (M, 2) arrays.
    fill_color : tuple of float, optional
        RGBA fill color [0,1]. Default is (0.2, 0.4, 0.8, 1.0).
    stroke_color : tuple of float, optional
        RGBA stroke color [0,1]. Default is (0.0, 0.0, 0.0, 1.0).
    stroke_width : float
        Stroke width in world units. Default is 1.0.
        
    Returns
    -------
    List[int]
        List of polygon IDs for later reference.
        
    Raises
    ------
    ValueError
        If arrays have wrong shape or non-finite values.
    RuntimeError
        If array is not C-contiguous or validation fails.
    """
    exterior_coords = _coordinates(
        exterior_coords, "exterior_coords", 3, "Polygon exterior must have at least 3 vertices"
    )
    
    # Validate holes if provided
    validated_holes = None
    if holes is not None:
        validated_holes = []
        for i, hole in enumerate(holes):
            validated_holes.append(_coordinates(
                hole, f"Hole {i}", 3, f"Hole {i} must have at least 3 vertices", "M"
            ))
    
    # Validate colors
    _validate_color(fill_color, "fill_color")
    
    _validate_color(stroke_color, "stroke_color")
            
    _reject_if(stroke_width <= 0, "stroke_width must be positive")
    
    return add_polygons_py(
        exterior_coords,
        validated_holes,
        list(fill_color) if fill_color else None,
        list(stroke_color) if stroke_color else None,
        stroke_width
    )


def add_lines(
    path_coords: np.ndarray,
    stroke_color: Optional[Tuple[float, float, float, float]] = None,
    stroke_width: float = 1.0
) -> List[int]:
    """Add lines to the vector scene.
    
    Parameters
    ----------
    path_coords : np.ndarray
        Line path coordinates as (N, 2) array of [x, y] positions.
        Must be C-contiguous and float64.
    stroke_color : tuple of float, optional
        RGBA stroke color [0,1]. Default is (0.0, 0.0, 0.0, 1.0).
    stroke_width : float
        Stroke width in world units. Default is 1.0.
        
    Returns
    -------
    List[int]
        List of line IDs for later reference.
        
    Raises
    ------
    ValueError
        If arrays have wrong shape or non-finite values.
    RuntimeError
        If array is not C-contiguous or validation fails.
    """
    path_coords = _coordinates(
        path_coords, "path_coords", 2, "Line path must have at least 2 vertices"
    )
    
    # Validate color
    _validate_color(stroke_color, "stroke_color")
            
    _reject_if(stroke_width <= 0, "stroke_width must be positive")
    
    return add_lines_py(
        path_coords,
        list(stroke_color) if stroke_color else None,
        stroke_width
    )


def add_points(
    positions: np.ndarray,
    fill_color: Optional[Tuple[float, float, float, float]] = None,
    point_size: float = 4.0
) -> List[int]:
    """Add points to the vector scene.
    
    Parameters
    ----------
    positions : np.ndarray
        Point positions as (N, 2) array of [x, y] coordinates.
        Must be C-contiguous and float64.
    fill_color : tuple of float, optional
        RGBA fill color [0,1]. Default is (1.0, 0.0, 0.0, 1.0).
    point_size : float
        Point size in pixels. Default is 4.0.
        
    Returns
    -------
    List[int]
        List of point IDs for later reference.
        
    Raises
    ------
    ValueError
        If arrays have wrong shape or non-finite values.
    RuntimeError
        If array is not C-contiguous or validation fails.
    """
    positions = _coordinates(
        positions, "positions", 1, "Must provide at least one point"
    )
    
    # Validate color
    _validate_color(fill_color, "fill_color")
            
    _reject_if(point_size <= 0, "point_size must be positive")
    
    return add_points_py(
        positions,
        list(fill_color) if fill_color else None,
        point_size
    )


def add_graph(
    nodes: np.ndarray,
    edges: np.ndarray,
    node_fill_color: Optional[Tuple[float, float, float, float]] = None,
    node_size: float = 4.0,
    edge_stroke_color: Optional[Tuple[float, float, float, float]] = None,
    edge_width: float = 1.0
) -> int:
    """Add a graph to the vector scene.
    
    Parameters
    ----------
    nodes : np.ndarray
        Node positions as (N, 2) array of [x, y] coordinates.
        Must be C-contiguous and float64.
    edges : np.ndarray
        Edge connections as (M, 2) array of [from_node, to_node] indices.
        Must be C-contiguous and uint32.
    node_fill_color : tuple of float, optional
        RGBA node fill color [0,1]. Default is (1.0, 0.0, 0.0, 1.0).
    node_size : float
        Node size in pixels. Default is 4.0.
    edge_stroke_color : tuple of float, optional
        RGBA edge stroke color [0,1]. Default is (0.0, 0.0, 0.0, 1.0).
    edge_width : float
        Edge width in world units. Default is 1.0.
        
    Returns
    -------
    int
        Graph ID for later reference.
        
    Raises
    ------
    ValueError
        If arrays have wrong shape or non-finite values.
    RuntimeError
        If array is not C-contiguous or validation fails.
    """
    nodes = _coordinates(
        nodes, "nodes", 1, "Graph must have at least one node"
    )
    
    # Validate edges
    edges = np.asarray(edges, dtype=np.uint32)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"edges must have shape (M, 2), got {edges.shape}")
    
    # Ensure C-contiguous
    if not edges.flags.c_contiguous:
        edges = np.ascontiguousarray(edges)
    
    # Validate edge indices
    node_count = nodes.shape[0]
    if edges.size > 0:  # Only check if there are edges
        max_edge_index = edges.max()
        if max_edge_index >= node_count:
            raise ValueError(f"Edge index {max_edge_index} exceeds node count {node_count}")
    
    # Validate colors
    _validate_color(node_fill_color, "node_fill_color")
    
    _validate_color(edge_stroke_color, "edge_stroke_color")
            
    _reject_if(node_size <= 0, "node_size must be positive")
    _reject_if(edge_width <= 0, "edge_width must be positive")
    
    return add_graph_py(
        nodes,
        edges,
        list(node_fill_color) if node_fill_color else None,
        node_size,
        list(edge_stroke_color) if edge_stroke_color else None,
        edge_width
    )


def clear_vectors() -> None:
    """Clear all vector primitives from the scene.
    
    This removes all previously added polygons, lines, points, and graphs.
    """
    clear_vectors_py()


def get_vector_counts() -> Tuple[int, int, int, int]:
    """Get the count of vector primitives in the scene.
    
    Returns
    -------
    tuple of int
        (polygons, lines, points, graphs) counts.
    """
    return get_vector_counts_py()


class VectorScene:
    """High-level batched vector scene for OIT rendering and GPU picking.

    Collect points and polylines, then render using weighted blended OIT
    or generate a full R32Uint picking map using Python helpers that call
    into the native extension.
    """

    def __init__(self) -> None:
        # Points
        self._points: list[tuple[float, float]] = []
        self._point_rgba: list[tuple[float, float, float, float]] = []
        self._point_size: list[float] = []
        # Polylines
        self._polylines: list[list[tuple[float, float]]] = []
        self._polyline_rgba: list[tuple[float, float, float, float]] = []
        self._stroke_width: list[float] = []

        # Defaults
        self._default_point_rgba: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
        self._default_point_size: float = 8.0
        self._default_polyline_rgba: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        self._default_stroke_width: float = 2.0

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._points.clear(); self._point_rgba.clear(); self._point_size.clear()
        self._polylines.clear(); self._polyline_rgba.clear(); self._stroke_width.clear()

    def add_point(self, x: float, y: float, rgba: tuple[float, float, float, float] | None = None, size: float | None = None) -> None:
        _reject_if(not (np.isfinite(x) and np.isfinite(y)), "point coordinates must be finite")
        col = rgba if rgba is not None else self._default_point_rgba
        _reject_if(len(col) != 4, "rgba must be (r,g,b,a)")
        _reject_if(any((c < 0.0 or c > 1.0) for c in col), "rgba components must be in [0,1]")
        s = float(size) if size is not None else float(self._default_point_size)
        _reject_if(s <= 0.0, "point size must be positive")
        self._points.append((float(x), float(y)))
        self._point_rgba.append((float(col[0]), float(col[1]), float(col[2]), float(col[3])))
        self._point_size.append(s)

    def add_polyline(self, path: list[tuple[float, float]] | tuple[tuple[float, float], ...], rgba: tuple[float, float, float, float] | None = None, width: float | None = None) -> None:
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            raise ValueError("polyline path must be a sequence of at least 2 (x,y) points")
        p2: list[tuple[float, float]] = []
        for (x, y) in path:
            _reject_if(not (np.isfinite(x) and np.isfinite(y)), "polyline coordinates must be finite")
            p2.append((float(x), float(y)))
        col = rgba if rgba is not None else self._default_polyline_rgba
        _reject_if(len(col) != 4, "rgba must be (r,g,b,a)")
        _reject_if(any((c < 0.0 or c > 1.0) for c in col), "rgba components must be in [0,1]")
        w = float(width) if width is not None else float(self._default_stroke_width)
        _reject_if(w <= 0.0, "stroke width must be positive")
        self._polylines.append(p2)
        self._polyline_rgba.append((float(col[0]), float(col[1]), float(col[2]), float(col[3])))
        self._stroke_width.append(w)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render_oit(
        self,
        width: int,
        height: int,
        *,
        quality: str = "default",
        certificate: bool | str = False,
        cache: str | None = None,
    ) -> np.ndarray:
        """Render collected vectors to an RGBA image.

        ``quality="default"`` preserves weighted OIT and its existing
        feathered-line semantics. ``quality="analytic"`` opts every collected
        polyline into LIMES's exact analytic stroke coverage path; this
        collector always emits round caps and round joins.
        """
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "vector.render_oit")
        _reject_if(quality not in {"default", "analytic"}, "quality must be 'default' or 'analytic'")
        if quality == "analytic":
            _reject_if(self._points, "analytic vector coverage does not render points")
            _reject_if(not self._polylines, "analytic vector coverage requires at least one polyline")
            layers = []
            for index, path in enumerate(self._polylines):
                layers.append(
                    {
                        "name": f"polyline-{index}",
                        "quality": "analytic",
                        "fill_rule": "nonzero",
                        "color": list(self._polyline_rgba[index]),
                        "polygons": [],
                        "polylines": [
                            {
                                "path": [list(point) for point in path],
                                "width": self._stroke_width[index],
                                "cap": "round",
                                "join": "round",
                            }
                        ],
                    }
                )
            return render_analytic(
                {"width": int(width), "height": int(height), "layers": layers},
                certificate=certificate,
            )
        from . import vector_render_oit_py as _render
        result = _render(
            int(width), int(height),
            points_xy=self._points or None,
            point_rgba=self._point_rgba or None,
            point_size=self._point_size or None,
            polylines=self._polylines or None,
            polyline_rgba=self._polyline_rgba or None,
            stroke_width=self._stroke_width or None,
            certificate=certificate,
            cache=None,
        )
        return result

    def render_snapshot(
        self,
        width: int,
        height: int,
        *,
        quality: str = "default",
        certificate: bool | str = False,
        cache: str | None = None,
    ) -> np.ndarray:
        """Render the vector snapshot through the selected quality path."""

        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "vector.render_snapshot")
        return self.render_oit(
            width,
            height,
            quality=quality,
            certificate=certificate,
            cache=None,
        )

    def render_pick_map(
        self,
        width: int,
        height: int,
        base_pick_id: int = 1,
        *,
        certificate: bool | str = False,
        cache: str | None = None,
    ) -> np.ndarray:
        """Render full R32Uint picking map for the collected vectors."""
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "vector.render_pick_map")
        from . import vector_render_pick_map_py as _pick
        result = _pick(
            int(width), int(height),
            points_xy=self._points or None,
            polylines=self._polylines or None,
            base_pick_id=int(base_pick_id),
            certificate=certificate,
            cache=None,
        )
        return result

    def render_oit_and_pick(
        self,
        width: int,
        height: int,
        base_pick_id: int = 1,
        *,
        certificate: bool | str = False,
        cache: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render combined OIT RGBA and full pick map in one call.

        Returns (rgba: np.ndarray(H,W,4) uint8, picks: np.ndarray(H,W) uint32)
        """
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "vector.render_oit_and_pick")
        from . import vector_render_oit_and_pick_py as _both
        result = _both(
            int(width), int(height),
            points_xy=self._points or None,
            point_rgba=self._point_rgba or None,
            point_size=self._point_size or None,
            polylines=self._polylines or None,
            polyline_rgba=self._polyline_rgba or None,
            stroke_width=self._stroke_width or None,
            base_pick_id=int(base_pick_id),
            certificate=certificate,
            cache=None,
        )
        return result
