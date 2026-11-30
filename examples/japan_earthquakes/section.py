"""Catalog, map distances, slab depths and view selection for the Japan example."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import hypot, isfinite
from pathlib import Path

import numpy as np
from pyproj import CRS, Geod, Transformer

LonLat = tuple[float, float]
XY = tuple[float, float]
MAP_CRS = CRS.from_proj4("+proj=aeqd +lat_0=38.5 +lon_0=138 +datum=WGS84 +units=km")
PROJECT = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
UNPROJECT = Transformer.from_crs(MAP_CRS, "EPSG:4326", always_xy=True)
GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class Event:
    id: str
    longitude: float
    latitude: float
    time: datetime
    depth: float
    magnitude: float | None

    @property
    def lonlat(self) -> LonLat:
        return self.longitude, self.latitude


@dataclass(frozen=True)
class Catalog:
    events: tuple[Event, ...]
    missing_depth: int

    @classmethod
    def read(cls, path: Path) -> Catalog:
        events = []
        ids = set()
        missing = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                event_id = row["id"].strip()
                if not event_id or event_id in ids:
                    raise ValueError(f"Empty or repeated catalog ID: {event_id!r}")
                ids.add(event_id)
                longitude, latitude = float(row["longitude"]), float(row["latitude"])
                _check_position((longitude, latitude))
                time = utc_timestamp(row["time"])
                if time.utcoffset() is None:
                    raise ValueError(f"Origin time has no time zone for {event_id}")
                value = row["depth"].strip()
                if not value or value.lower() in {"nan", "null", "na"}:
                    missing += 1
                    continue
                depth = float(value)
                mag_value = row.get("mag", "").strip()
                magnitude = float(mag_value) if mag_value else None
                if not isfinite(depth) or (magnitude is not None and not isfinite(magnitude)):
                    raise ValueError(f"Nonfinite catalog measurement for {event_id}")
                events.append(Event(event_id, longitude, latitude, time, depth, magnitude))
        if not events:
            raise ValueError("Catalog has no earthquakes with a reported depth")
        return cls(tuple(events), missing)


def utc_timestamp(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def _check_position(position: LonLat) -> None:
    lon, lat = position
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError(f"Invalid WGS84 position: {position}")


@dataclass(frozen=True)
class Transect:
    start: LonLat
    end: LonLat
    width: float
    min_depth: float
    max_depth: float

    def __post_init__(self) -> None:
        _check_position(self.start)
        _check_position(self.end)
        if self.start == self.end:
            raise ValueError("Choose two different transect endpoints")
        if not isfinite(self.width) or self.width <= 0:
            raise ValueError("Width must be a positive distance in km")
        if not all(map(isfinite, (self.min_depth, self.max_depth))) or self.min_depth >= self.max_depth:
            raise ValueError("Depth range must have a finite minimum below its maximum value")

    @property
    def azimuth(self) -> float:
        return GEOD.inv(*self.start, *self.end)[0] % 360


@dataclass(frozen=True)
class SectionEvent:
    event: Event
    map_xy: XY
    distance: float
    offset: float


@dataclass(frozen=True)
class Section:
    transect: Transect
    start: XY
    end: XY
    direction: XY
    length: float
    events: tuple[SectionEvent, ...]

    def at(self, distance: float, offset: float = 0) -> XY:
        dx, dy = self.direction
        return self.start[0] + distance * dx - offset * dy, self.start[1] + distance * dy + offset * dx

    @property
    def outline(self) -> tuple[XY, ...]:
        half = self.transect.width / 2
        return tuple(self.at(d, o) for d, o in
                     ((0, -half), (self.length, -half), (self.length, half), (0, half), (0, -half)))


def make_section(catalog: Catalog, transect: Transect) -> Section:
    start = PROJECT.transform(*transect.start)
    end = PROJECT.transform(*transect.end)
    length = hypot(end[0] - start[0], end[1] - start[1])
    if not isfinite(length) or length == 0:
        raise ValueError("Transect endpoints must resolve to different map positions")
    dx, dy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    sx, sy = PROJECT.transform(
        [e.longitude for e in catalog.events], [e.latitude for e in catalog.events],
        errcheck=True,
    )
    members = []
    for event, x, y in zip(catalog.events, sx, sy, strict=True):
        vx, vy = x - start[0], y - start[1]
        distance, offset = vx * dx + vy * dy, -vx * dy + vy * dx
        if (0 <= distance <= length and abs(offset) <= transect.width / 2
                and transect.min_depth <= event.depth <= transect.max_depth):
            members.append(SectionEvent(event, (x, y), distance, offset))
    return Section(transect, start, end, (dx, dy), length, tuple(members))


def atlas_band(catalog: Catalog) -> tuple[Event, ...]:
    """Reference latitude band, independent of the transect and depth controls."""
    return tuple(e for e in catalog.events if 38 <= e.latitude < 39)


class SlabGrid:
    """Rectilinear slab top with positive-down depth in km and NaN outside coverage."""

    def __init__(self, longitude, latitude, depth):
        self.longitude = np.asarray(longitude, dtype=float)
        self.latitude = np.asarray(latitude, dtype=float)
        self.depth = np.asarray(depth, dtype=float)
        if (self.longitude.ndim != 1 or self.latitude.ndim != 1
                or min(len(self.longitude), len(self.latitude)) < 2
                or not np.all(np.diff(self.longitude) > 0)
                or not np.all(np.diff(self.latitude) > 0)
                or self.depth.shape != (len(self.latitude), len(self.longitude))
                or np.isinf(self.depth).any()):
            raise ValueError("Invalid slab grid axes or depth raster")

    @classmethod
    def read(cls, path: Path) -> SlabGrid:
        with np.load(path, allow_pickle=False) as grid:
            return cls(grid["longitude"], grid["latitude"], grid["depth_km"])

    @classmethod
    def from_dataset(cls, folder, sources):
        path = folder / "slab.npz"
        grid = cls.read(path)
        grid.hirose = sources.get("slab_depth_reference") == "EGM96"
        if grid.hirose:
            from hashlib import sha256
            if sha256(path.read_bytes()).hexdigest() != sources.get("slab_grid_sha256"):
                raise ValueError("Hirose depth grid differs from its recorded source")
        grid.shared_zero = grid.hirose and sources["catalog_depth_reference"] == "wgs84-geoid"
        return grid

    hirose = False
    shared_zero = False

    def sample(self, longitude, latitude):
        lon, lat = np.broadcast_arrays(longitude, latitude)
        x = np.searchsorted(self.longitude, lon, side="right") - 1
        y = np.searchsorted(self.latitude, lat, side="right") - 1
        x = np.clip(x, 0, len(self.longitude) - 2)
        y = np.clip(y, 0, len(self.latitude) - 2)
        u = (lon - self.longitude[x]) / (self.longitude[x + 1] - self.longitude[x])
        v = (lat - self.latitude[y]) / (self.latitude[y + 1] - self.latitude[y])
        values = np.stack((self.depth[y, x], self.depth[y, x + 1],
                           self.depth[y + 1, x], self.depth[y + 1, x + 1]))
        weights = np.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v))
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        covered = np.all(np.isfinite(values) | (weights == 0), axis=0)
        result = np.sum(np.where(weights == 0, 0, values) * weights, axis=0)
        return np.where(inside & covered, result, np.nan)

    def trace(self, section: Section):
        # Sample densely enough to show missing cells, even on diagonal traversals.
        spacing = min(np.min(np.diff(self.latitude)), np.min(np.diff(self.longitude)))
        step_km = spacing * 25
        distance = np.linspace(0, section.length, int(np.ceil(section.length / step_km)) + 1)
        dx, dy = section.direction
        lon, lat = UNPROJECT.transform(section.start[0] + dx * distance,
                                      section.start[1] + dy * distance)
        return distance, self.sample(lon, lat)


@dataclass(frozen=True)
class Ray:
    station: str
    phase: str
    model: str
    origin: datetime
    observed: datetime
    travel_time: float
    path: tuple[XY, ...]

    @property
    def predicted(self) -> datetime:
        return self.origin + timedelta(seconds=self.travel_time)

    @property
    def residual(self) -> float:
        return (self.observed - self.predicted).total_seconds()


def read_rays(path: Path, catalog: Catalog) -> dict[str, Ray]:
    events = {event.id: event for event in catalog.events}
    rays = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        key = row["event_id"]
        event = events.get(key)
        origin = utc_timestamp(row["origin_time"])
        if event is None or (event.time, *event.lonlat, event.depth) != (
                origin, row["longitude"], row["latitude"], row["depth_km"]):
            raise ValueError(f"Ray origin does not match catalog event {key}")
        if key in rays:
            raise ValueError(f"Repeated ray for event {key}")
        path_km = tuple(tuple(pair) for pair in row["path_km"])
        travel_time = float(row["travel_time_s"])
        observed = utc_timestamp(row["observed_time"])
        if (len(path_km) < 2 or any(not all(map(isfinite, pair)) for pair in path_km)
                or not isfinite(travel_time) or travel_time <= 0 or observed.utcoffset() is None):
            raise ValueError(f"Invalid phase prediction or observed pick for {key}")
        rays[key] = Ray(row["station"], row["phase"], row["model"], origin, observed,
                        travel_time, path_km)
    return rays
