"""Build world-space scene data for the native Japan example."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from pyproj import Geod
from shapely import box, constrained_delaunay_triangles, get_parts, union_all
from shapely.geometry import Point, shape
from shapely.ops import transform

from section import Catalog, PROJECT, SlabGrid, make_section, read_rays
from japan import DEFAULT

JAPAN = (123, 25, 152, 49)
AK135_RADIUS_M = 6_371_000
SPHERE = Geod(a=AK135_RADIUS_M, b=AK135_RADIUS_M)
PALETTE = ((0.43, 0.91, 0.89), (0.41, 0.76, 0.99), (0.67, 0.64, 1), (0.85, 0.57, 0.89))


def world(longitude, latitude, depth) -> tuple[float, float, float]:
    x, y = PROJECT.transform(longitude, latitude, errcheck=True)
    return x, -depth, -y


def make_land(path):
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    bounds = box(*JAPAN)
    land = union_all([shape(f["geometry"]).intersection(bounds) for f in features])
    projected = transform(PROJECT.transform, land)
    triangles = []
    for polygon in get_parts(projected):
        for triangle in get_parts(constrained_delaunay_triangles(polygon)):
            triangles.extend((x, 0, -y) for x, y in tuple(triangle.exterior.coords)[:3])
    return projected, triangles


def slab_mesh(slab):
    lon, lat = np.meshgrid(slab.longitude, slab.latitude)
    x, y = PROJECT.transform(lon, lat)
    points = np.stack((x, -slab.depth, -y), axis=-1)
    valid = (np.isfinite(slab.depth) & (lon >= JAPAN[0]) & (lon <= JAPAN[2])
             & (lat >= JAPAN[1]) & (lat <= JAPAN[3]))
    # Skip any cell touched by nodata, just as in the bilinear event lookup.
    keep = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = points[:-1, :-1][keep], points[:-1, 1:][keep], points[1:, :-1][keep], points[1:, 1:][keep]
    return np.stack((a, b, d, a, d, c), axis=1).reshape(-1, 3).round(4).tolist()


def phase_data(folder, catalog):
    if not (folder / "rays.json").is_file():
        return {}
    validated = read_rays(folder / "rays.json", catalog)
    phases = {}
    for row in json.loads((folder / "rays.json").read_text(encoding="utf-8")):
        key = row["event_id"]
        ray = validated[key]
        lon, lat = row["longitude"], row["latitude"]
        end_lon, end_lat = row["station_lonlat"]
        azimuth, _, distance = SPHERE.inv(lon, lat, end_lon, end_lat)
        d_model = ray.path[-1][0]
        line = []
        for d, depth in ray.path:
            ray_lon, ray_lat, _ = SPHERE.fwd(lon, lat, azimuth, distance * d / d_model)
            line.append(world(ray_lon, ray_lat, depth))
        line[0] = world(lon, lat, row["depth_km"])
        line[-1] = world(end_lon, end_lat, row["receiver_depth_km"])
        phases[key] = {
            "station": ray.station, "phase": ray.phase, "model": ray.model,
            "observed_utc": ray.observed.isoformat(), "predicted_utc": ray.predicted.isoformat(),
            "observed_minus_predicted_s": ray.residual, "line": line,
        }
    return phases


def prepare(folder, output, relief=False):
    catalog = Catalog.read(folder / "catalog.csv")
    sources = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    sources["print_catalog_sha256"] = sha256((folder / "catalog.csv").read_bytes()).hexdigest()
    if relief:
        sources["terrain"] = json.loads((output.parent / "japan-relief.json").read_text(encoding="utf-8"))
    if sources.get("catalog_depth_reference") not in {"wgs84-geoid", "mean-sea-level"}:
        raise ValueError("A common geoid or mean-sea-level catalog depth reference is required")
    slab = SlabGrid.from_dataset(folder, sources)
    land, land_vertices = make_land(folder / "land.geojson")
    section = make_section(catalog, DEFAULT)
    phases = phase_data(folder, catalog)
    events = []
    modeled = slab.sample([e.longitude for e in catalog.events], [e.latitude for e in catalog.events])
    for event, depth in zip(catalog.events, modeled, strict=True):
        mag = event.magnitude if event.magnitude is not None else 4.5
        events.append({
            "id": event.id, "position": world(*event.lonlat, event.depth),
            "reported_depth": event.depth, "origin_utc": event.time.isoformat(),
            "longitude": event.longitude, "latitude": event.latitude,
            "slab_depth": float(depth) if np.isfinite(depth) else None,
            "color": PALETTE[sum(event.depth >= threshold for threshold in (70, 150, 300))],
            "size": 5.8 + max(0, mag - 4.5), "ray": phases.get(event.id),
        })

    # The occlusion witness is a real center well inside a registered land polygon.
    candidates = [item for item in section.events if land.contains(Point(item.map_xy))]
    witness = max(candidates, key=lambda item: land.boundary.distance(Point(item.map_xy)), default=None)
    payload = {
        "catalog": sources["catalog_label"],
        "sources": sources, "missing_depth_count": catalog.missing_depth,
        "world_reference": "easting, up, negative northing in km, WGS84 AEQD 138E 38.5N",
        "featured_event": sources.get("featured_event"),
        "land_witness": witness.event.id if witness else None,
        "start": world(*DEFAULT.start, 0), "end": world(*DEFAULT.end, 0), "width": DEFAULT.width,
        "land": land_vertices, "slab": slab_mesh(slab), "events": events,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(events)} earthquakes, {len(land_vertices) // 3} land triangles, "
          f"{len(payload['slab']) // 3} slab triangles. Land witness {payload['land_witness']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relief", action="store_true", help="Use the registered Mapzen relief beside the output")
    args = parser.parse_args()
    prepare(args.data, args.output, args.relief)


if __name__ == "__main__":
    main()
