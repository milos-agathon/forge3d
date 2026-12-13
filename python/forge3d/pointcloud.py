"""P5: Point Cloud support for forge3d.

This module provides Python bindings for loading and rendering point cloud datasets.
Supports COPC (Cloud Optimized Point Cloud) and EPT (Entwine Point Tile) formats.

Usage:
    from forge3d.pointcloud import open_copc, open_ept, PointCloudRenderer

    # COPC
    dataset = open_copc("path/to/pointcloud.copc.laz")
    print(f"Points: {dataset.total_points}, Nodes: {dataset.node_count}")

    # EPT
    dataset = open_ept("path/to/ept.json")

    # Rendering
    renderer = PointCloudRenderer(point_budget=5_000_000)
    visible = renderer.get_visible_nodes(dataset, camera_position)
"""

from __future__ import annotations

import heapq
import itertools
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple
from typing import Protocol as _Protocol
import numpy as np

from . import _pointcloud_octree as _octree


@dataclass
class OctreeKey:
    """Octree node key (Morton code style: D-X-Y-Z)."""
    depth: int
    x: int
    y: int
    z: int

    @staticmethod
    def root() -> "OctreeKey":
        return OctreeKey(0, 0, 0, 0)

    def child(self, octant: int) -> "OctreeKey":
        return OctreeKey(
            depth=self.depth + 1,
            x=(self.x << 1) | (octant & 1),
            y=(self.y << 1) | ((octant >> 1) & 1),
            z=(self.z << 1) | ((octant >> 2) & 1),
        )

    def __str__(self) -> str:
        return f"{self.depth}-{self.x}-{self.y}-{self.z}"

    @staticmethod
    def from_str(s: str) -> Optional["OctreeKey"]:
        parts = s.split("-")
        if len(parts) != 4:
            return None
        try:
            return OctreeKey(int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
        except ValueError:
            return None


@dataclass
class OctreeBounds:
    """Axis-aligned bounding box for octree nodes."""
    min: Tuple[float, float, float]
    max: Tuple[float, float, float]

    def center(self) -> Tuple[float, float, float]:
        return (
            (self.min[0] + self.max[0]) / 2,
            (self.min[1] + self.max[1]) / 2,
            (self.min[2] + self.max[2]) / 2,
        )

    def size(self) -> Tuple[float, float, float]:
        return (
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        )

    def radius(self) -> float:
        s = self.size()
        return np.sqrt(s[0]**2 + s[1]**2 + s[2]**2) / 2


@dataclass
class OctreeNode:
    """Octree node with metadata."""
    key: OctreeKey
    bounds: OctreeBounds
    point_count: int
    spacing: float
    children: List[OctreeKey] = field(default_factory=list)


class _PointCloudHierarchy(_Protocol):
    """Spatial facts required by LOD traversal, without decoding capabilities."""

    def root_node(self) -> OctreeNode:
        ...

    def children(self, key: OctreeKey) -> List[OctreeNode]:
        ...


@dataclass
class PointData:
    """Decoded point data."""
    positions: np.ndarray  # (N, 3) float64 world coordinates
    colors: Optional[np.ndarray] = None  # (N, 3) uint8
    intensities: Optional[np.ndarray] = None  # (N,) uint16
    classifications: Optional[np.ndarray] = None  # (N,) uint8

    @property
    def point_count(self) -> int:
        return len(self.positions)


def _las_header(stream: BinaryIO) -> dict[str, Any]:
    """Read the common LAS/LAZ header and leave the stream at the first VLR."""
    data = stream.read(227)
    if data[:4] != b"LASF":
        raise ValueError("Not a valid LAS file")
    if len(data) < 227:
        raise ValueError("Truncated LAS header")
    major, minor = data[24:26]
    size, offset, vlrs, fmt, length, count = struct.unpack_from("<HIIBHI", data, 94)
    extended = (major, minor) >= (1, 4)
    if size < (375 if extended else 227):
        raise ValueError("Invalid LAS header size")
    data += stream.read(size - len(data))
    if len(data) != size:
        raise ValueError("Truncated LAS header")
    if extended:
        count, = struct.unpack_from("<Q", data, 247)
    geometry = struct.unpack_from("<12d", data, 131)
    return {
        "version": f"{major}.{minor}", "point_count": count,
        "point_format": fmt, "point_record_length": length,
        "point_data_offset": offset, "vlr_count": vlrs,
        "scale": list(geometry[:3]), "offset": list(geometry[3:6]),
        "min_bounds": list(geometry[7::2]), "max_bounds": list(geometry[6::2]),
    }


class LazDataset:
    """Simple LAZ/LAS dataset handle (non-hierarchical)."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as stream:
            self._header = _las_header(stream)
        self._root_bounds = OctreeBounds(
            min=tuple(self._header["min_bounds"]), max=tuple(self._header["max_bounds"]),
        )

    @property
    def version(self) -> str:
        return self._header["version"]

    @property
    def total_points(self) -> int:
        return self._header.get("point_count", 0)

    @property
    def node_count(self) -> int:
        return 1  # Single node for non-hierarchical

    @property
    def bounds(self) -> Optional[OctreeBounds]:
        return self._root_bounds

    @property
    def is_copc(self) -> bool:
        return False

    def root_node(self) -> OctreeNode:
        bounds = self._root_bounds
        return OctreeNode(
            key=OctreeKey.root(),
            bounds=bounds,
            point_count=self.total_points,
            spacing=bounds.size()[0] / 128,
        )

    def children(self, key: OctreeKey) -> List[OctreeNode]:
        del key
        return []  # No hierarchy


class CopcDataset:
    """COPC dataset handle."""

    def __init__(self, path: Path):
        self.path = path
        self._header: Dict[str, Any] = {}
        self._info: Dict[str, Any] = {}
        self._hierarchy: Dict[str, Dict] = {}
        self._root_bounds: Optional[OctreeBounds] = None
        self._is_copc = False
        self._load()

    def _load(self) -> None:
        with open(self.path, "rb") as stream:
            self._header = _las_header(stream)
            if not self._header["vlr_count"]:
                return
            # The COPC info record must be the first variable-length record.
            header = stream.read(54)
            if len(header) < 54:
                raise ValueError("Truncated LAS variable-length record header")
            user, record, size = struct.unpack_from("<16sHH", header, 2)
            if user.rstrip(b"\0") != b"copc":
                return
            info = stream.read(size)
            if record != 1 or len(info) != size or size < 56:
                raise ValueError("Invalid COPC info record")
            x, y, z, half, spacing, offset, length = struct.unpack_from("<5dQQ", info)
            self._is_copc = True
            self._info = {
                "center": [x, y, z], "halfsize": half, "spacing": spacing,
                "root_hier_offset": offset, "root_hier_size": length,
            }
            self._root_bounds = OctreeBounds(
                min=(x - half, y - half, z - half), max=(x + half, y + half, z + half),
            )
            self._load_hierarchy_pages(stream)

    def _load_hierarchy_pages(self, stream):
        """Follow hierarchy page references and reject cycles or truncated pages."""
        pending = [(self._info["root_hier_offset"], self._info["root_hier_size"])]
        seen = set()
        stream.seek(0, 2)
        file_size = stream.tell()
        while pending:
            offset, size = pending.pop()
            if offset in seen:
                raise ValueError("Duplicate or cyclic COPC hierarchy page")
            seen.add(offset)
            if size <= 0 or size % 32 or offset < 0 or offset + size > file_size:
                raise ValueError("Invalid COPC hierarchy page extent")
            stream.seek(offset)
            pending.extend(self._parse_hierarchy(stream.read(size), file_size))

    def _parse_hierarchy(self, data: bytes, file_size: int):
        """Parse one complete hierarchy page and return child page references."""
        if len(data) % 32:
            raise ValueError("Truncated COPC hierarchy page")
        pages = []
        for d, x, y, z, offset, size, count in struct.iter_unpack("<iiiiQii", data):
            if (not 0 <= d <= 31 or min(x, y, z) < 0 or max(x, y, z) >= 1 << d
                    or count < -1 or size < 0 or offset + size > file_size):
                raise ValueError("Invalid COPC hierarchy entry")
            if count == -1:
                pages.append((offset, size))
            else:
                key = f"{d}-{x}-{y}-{z}"
                if key in self._hierarchy:
                    raise ValueError("Duplicate COPC hierarchy node")
                self._hierarchy[key] = {"offset": offset, "byte_size": size, "point_count": count}
        return pages

    @property
    def total_points(self) -> int:
        return self._header.get("point_count", 0)

    @property
    def node_count(self) -> int:
        return len(self._hierarchy)

    @property
    def bounds(self) -> Optional[OctreeBounds]:
        return self._root_bounds

    def root_node(self) -> OctreeNode:
        """Get root node."""
        key = OctreeKey.root()
        entry = self._hierarchy.get(str(key), {})
        point_count = entry.get("point_count", 0)
        bounds = self._root_bounds or OctreeBounds((0, 0, 0), (1, 1, 1))
        spacing = self._info.get("spacing", 1.0)
        return OctreeNode(key=key, bounds=bounds, point_count=point_count, spacing=spacing)

    def children(self, key: OctreeKey) -> List[OctreeNode]:
        """Get child nodes."""
        return _octree.child_nodes(key, self._hierarchy, self._node_for_key)

    def _node_for_key(self, key: OctreeKey) -> OctreeNode:
        entry = self._hierarchy[str(key)]
        return OctreeNode(
            key=key,
            bounds=self._bounds_for_key(key),
            point_count=entry["point_count"],
            spacing=self._info.get("spacing", 1.0) / (2 ** key.depth),
        )

    def _bounds_for_key(self, key: OctreeKey) -> OctreeBounds:
        """Compute bounds for a key."""
        return _octree.bounds_for_key(self._root_bounds, key)

    def read_points(self, key: OctreeKey | None = None, budget: int | None = None) -> PointData:
        """Read decoded points for a COPC node through the native decoder."""
        from ._native import get_native_module

        native = get_native_module()
        if native is None:
            raise RuntimeError("CopcDataset.read_points requires the compiled native extension")
        fn = getattr(native, "copc_read_node_points", None)
        if fn is None:
            raise RuntimeError("native copc_read_node_points is unavailable")

        node_key = key or OctreeKey.root()
        result = fn(
            str(self.path),
            int(node_key.depth),
            int(node_key.x),
            int(node_key.y),
            int(node_key.z),
            None if budget is None else int(budget),
        )
        positions = np.asarray(result["positions"], dtype=np.float64).reshape((-1, 3))
        colors = result.get("colors")
        intensities = result.get("intensities")
        classifications = result.get("classifications")
        return PointData(
            positions=positions,
            colors=None if colors is None else np.asarray(colors, dtype=np.uint8).reshape((-1, 3)),
            intensities=None if intensities is None else np.asarray(intensities, dtype=np.uint16),
            classifications=None if classifications is None else np.asarray(classifications, dtype=np.uint8),
        )


class EptDataset:
    """EPT dataset handle."""

    def __init__(self, path: Path):
        self.path = path
        self.base_path = path.parent
        self._info: Dict[str, Any] = {}
        self._hierarchy: Dict[str, int] = {}
        self._root_bounds: Optional[OctreeBounds] = None
        self._load()

    def _load(self):
        """Load EPT metadata and hierarchy."""
        with open(self.path) as f:
            self._info = json.load(f)

        bounds = self._info.get("bounds", [0, 0, 0, 1, 1, 1])
        self._root_bounds = OctreeBounds(
            min=(bounds[0], bounds[1], bounds[2]),
            max=(bounds[3], bounds[4], bounds[5]),
        )

        # Load hierarchy
        self._load_hierarchy(OctreeKey.root())

    def _load_hierarchy(self, key: OctreeKey):
        """Load hierarchy JSON for a node."""
        hier_path = self.base_path / "ept-hierarchy" / f"{key}.json"
        if not hier_path.exists():
            return

        with open(hier_path) as f:
            hier = json.load(f)

        for key_str, count in hier.items():
            if count > 0:
                self._hierarchy[key_str] = count
            elif count == -1:
                node_key = OctreeKey.from_str(key_str)
                if node_key:
                    self._load_hierarchy(node_key)

    @property
    def total_points(self) -> int:
        return self._info.get("points", 0)

    @property
    def node_count(self) -> int:
        return len(self._hierarchy)

    @property
    def bounds(self) -> Optional[OctreeBounds]:
        return self._root_bounds

    def root_node(self) -> OctreeNode:
        """Get root node."""
        key = OctreeKey.root()
        point_count = self._hierarchy.get(str(key), 0)
        bounds = self._root_bounds or OctreeBounds((0, 0, 0), (1, 1, 1))
        span = self._info.get("span", 128)
        spacing = bounds.size()[0] / span
        return OctreeNode(key=key, bounds=bounds, point_count=point_count, spacing=spacing)

    def children(self, key: OctreeKey) -> List[OctreeNode]:
        """Get child nodes."""
        return _octree.child_nodes(key, self._hierarchy, self._node_for_key)

    def _node_for_key(self, key: OctreeKey) -> OctreeNode:
        bounds = self._bounds_for_key(key)
        return OctreeNode(
            key=key,
            bounds=bounds,
            point_count=self._hierarchy[str(key)],
            spacing=bounds.size()[0] / self._info.get("span", 128),
        )

    def _bounds_for_key(self, key: OctreeKey) -> OctreeBounds:
        """Compute bounds for a key."""
        return _octree.bounds_for_key(self._root_bounds, key)


def open_laz(path: str | Path) -> LazDataset:
    """Open a LAZ/LAS file (non-hierarchical)."""
    return LazDataset(Path(path))


def read_laz_point_attributes(path: str | Path, sample_count: int = 3) -> Dict[str, Any]:
    """Read up to sample_count points in file order, with RGB8 or None, intensity and class."""
    from ._native import get_native_module

    native = get_native_module()
    if native is None:
        raise RuntimeError("read_laz_point_attributes requires the compiled native extension")
    fn = getattr(native, "read_laz_point_attributes", None)
    if fn is None:
        raise RuntimeError("native read_laz_point_attributes is unavailable")

    result = dict(fn(str(path), int(sample_count)))
    result["coords"] = np.asarray(result["coords"], dtype=np.float64).reshape((-1, 3))
    if result.get("colors") is not None:
        result["colors"] = np.asarray(result["colors"], dtype=np.uint8).reshape((-1, 3))
    result["intensities"] = np.asarray(result["intensities"], dtype=np.uint16)
    result["classifications"] = np.asarray(result["classifications"], dtype=np.uint8)
    return result


def _sample_points(dataset: LazDataset | CopcDataset | EptDataset, budget: int) -> PointData:
    """Sample a file, keeping read_points(key) a single-node operation."""
    if budget <= 0:
        raise ValueError("point_budget must be positive")
    if isinstance(dataset, EptDataset):
        raise ValueError("EPT hierarchy has no point decoder")
    # A COPC root can be small or even empty. Read the underlying LAS
    # stream when a single node cannot supply the requested file sample.
    if isinstance(dataset, LazDataset) or (
        isinstance(dataset, CopcDataset) and dataset.root_node().point_count < min(budget, dataset.total_points)
    ):
        sample = read_laz_point_attributes(dataset.path, min(budget, dataset.total_points))
        if sample["has_rgb"] and sample.get("colors") is None:
            raise RuntimeError("native LAS reader did not return the source RGB")
        return PointData(sample["coords"], sample.get("colors"), sample["intensities"], sample["classifications"])
    return dataset.read_points(budget=budget)


def open_copc(path: str | Path) -> CopcDataset | LazDataset:
    """Open a COPC dataset or a plain LAS stream. Invalid COPC is an error."""
    path = Path(path)
    dataset = CopcDataset(path)
    return dataset if dataset._is_copc else LazDataset(path)


def open_ept(path: str | Path) -> EptDataset:
    """Open an EPT dataset."""
    return EptDataset(Path(path))


def open_pointcloud(path: str | Path) -> LazDataset | CopcDataset | EptDataset:
    """Auto-detect and open a point cloud file.
    
    Supports: .laz, .las, .copc.laz, ept.json
    """
    path = Path(path)
    name = path.name.lower()
    
    if name == "ept.json":
        return open_ept(path)
    if name.endswith(".copc.laz"):
        return open_copc(path)
    return open_laz(path)


@dataclass
class VisibleNode:
    """Result of traversal for a visible node."""
    key: OctreeKey
    bounds: OctreeBounds
    point_count: int
    priority: float


class PointCloudRenderer:
    """Point cloud renderer with LOD traversal."""

    def __init__(
        self,
        point_budget: int = 5_000_000,
        viewport_height: float = 1080.0,
        fov_y: float = 0.785398,
        max_depth: int = 20,
    ):
        self.point_budget = point_budget
        self.viewport_height = viewport_height
        self.fov_y = fov_y
        self.max_depth = max_depth

    def set_point_budget(self, budget: int):
        self.point_budget = budget

    def set_viewport(self, height: float, fov_y: float):
        self.viewport_height = height
        self.fov_y = fov_y

    def get_visible_nodes(
        self,
        dataset: _PointCloudHierarchy,
        camera_position: Tuple[float, float, float],
    ) -> List[VisibleNode]:
        """Get visible nodes using only ``root_node()`` and ``children(key)``.

        Any dataset supplying these spatial facts can participate in traversal;
        point decoding remains a separate, format-specific capability.
        """
        result = []
        remaining = self.point_budget
        scale = self.viewport_height / (2 * np.tan(self.fov_y / 2))
        order = itertools.count()
        candidates: list[tuple[float, int, float, OctreeNode]] = []

        def enqueue(node: OctreeNode) -> None:
            # Keep the existing rounding order. A one-bit change can swap
            # which of two equidistant nodes fits the last available slot.
            x, y, z = node.bounds.center()
            dx, dy, dz = x - camera_position[0], y - camera_position[1], z - camera_position[2]
            distance = np.sqrt(dx * dx + dy * dy + dz * dz)
            radius = node.bounds.radius()
            size = radius / max(distance, 0.001) * scale
            priority = math.inf if distance < radius else radius / distance if distance else 0.0
            # Keep source order for ties, including nodes containing the camera.
            heapq.heappush(candidates, (-priority, next(order), size, node))

        enqueue(dataset.root_node())
        while candidates and remaining > 0:
            priority, _, size, node = heapq.heappop(candidates)
            if node.key.depth > self.max_depth or node.point_count > remaining:
                continue
            if node.key.depth < self.max_depth and (not node.point_count or size > 1):
                children = dataset.children(node.key)
                for child in children:
                    enqueue(child)
                # EPT keeps samples at each level. COPC traversal selects the
                # refined level. Empty ancestors only link to deeper nodes.
                if children and not isinstance(dataset, EptDataset):
                    continue
            if node.point_count:
                result.append(VisibleNode(node.key, node.bounds, node.point_count, -priority))
                remaining -= node.point_count
        return result
