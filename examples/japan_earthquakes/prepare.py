"""Prepare the example from a catalog CSV, the Slab2 release and a held-out pick."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from section import Catalog


def clip_land(src: Path, output: Path):
    features = json.loads(src.read_text(encoding="utf-8"))["features"]
    polygons = []
    for feature in features:
        shape = feature["geometry"]
        parts = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        for rings in parts:
            lons, lats = zip(*rings[0])
            if max(lons) >= 115 and min(lons) <= 165 and max(lats) >= 15 and min(lats) <= 57:
                polygons.append(rings)
    geometry = {"type": "MultiPolygon", "coordinates": polygons}
    output.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": geometry, "properties": {}},
    ]}, separators=(",", ":")), encoding="utf-8")


def slab_grid(src: Path, output: Path):
    # Published gridded slab-top elevations for the Pacific plate under Japan.
    with tarfile.open(src) as archive:
        files = [path for path in archive.getnames() if "kur_slab2_dep_" in Path(path).name
                 and Path(path).suffix == ".xyz"]
        if len(files) != 1:
            raise ValueError(f"Expected one Kuril/Japan depth grid in {src}, got {files}")
        with archive.extractfile(files[0]) as stream:
            nodes = np.loadtxt(stream, delimiter=",", ndmin=2)
    if nodes.shape[1] != 3:
        raise ValueError("Slab2 depth file must contain longitude, latitude, depth")
    nodes = nodes[(nodes[:, 0] >= 115) & (nodes[:, 0] <= 163)
                  & (nodes[:, 1] >= 20) & (nodes[:, 1] <= 53)]
    longitude, ix = np.unique(nodes[:, 0], return_inverse=True)
    latitude, iy = np.unique(nodes[:, 1], return_inverse=True)
    depth = np.full((len(latitude), len(longitude)), np.nan, dtype=np.float32)
    depth[iy, ix] = -nodes[:, 2]
    np.savez_compressed(output, longitude=longitude, latitude=latitude, depth_km=depth)
    return Path(files[0]).name


def held_out_ray(event, spec, quakeml: Path, station_text: Path):
    from obspy import __version__ as obspy_version
    from obspy.geodetics import locations2degrees
    from obspy.taup import TauPyModel

    namespace = {"b": "http://quakeml.org/xmlns/bed/1.2"}
    qml = ET.parse(quakeml)
    origin_id = spec["origin_public_id"]
    origin = qml.find(f".//b:origin[@publicID='{origin_id}']", namespace)
    pick_id = spec["pick_public_id"]
    if origin is None:
        raise ValueError(f"Origin {origin_id} is absent in {quakeml}")
    arrival = next(a for a in origin.findall("b:arrival", namespace)
                   if a.findtext("b:pickID", namespaces=namespace) == pick_id)
    if float(arrival.findtext("b:timeWeight", namespaces=namespace)) != 0:
        raise ValueError(f"Station pick {pick_id} was used to fit the published origin")
    phase = arrival.findtext("b:phase", namespaces=namespace)
    pick = qml.find(f".//b:pick[@publicID='{pick_id}']", namespace)
    observed = pick.findtext("b:time/b:value", namespaces=namespace)
    network, station = spec["station"].split(".")
    if pick.find("b:waveformID", namespace).get("stationCode") != station:
        raise ValueError(f"Station {station} does not match the held-out pick")
    with station_text.open(encoding="utf-8", newline="") as stream:
        record = next(row for row in csv.reader(stream, delimiter="|")
                      if row[:2] == [network, station])
    latitude, longitude, elevation = map(float, record[2:5])
    model = TauPyModel(model="ak135")
    angle = locations2degrees(event.latitude, event.longitude, latitude, longitude)
    ray = model.get_ray_paths(event.depth, angle, phase_list=[phase])[0]

    return {
        "event_id": event.id,
        "origin_time": event.time.isoformat(),
        "latitude": event.latitude,
        "longitude": event.longitude,
        "depth_km": event.depth,
        "station": spec["station"],
        "station_lonlat": [longitude, latitude],
        "station_elevation_m": elevation,
        "receiver_depth_km": 0,
        "observed_time": observed,
        "observed_pick_id": pick_id,
        "observed_origin_id": origin_id,
        "observed_time_weight": 0,
        "phase": ray.name,
        "model": "ak135",
        "engine": f"ObsPy TauP {obspy_version}",
        "distance_degrees": float(angle),
        "travel_time_s": float(ray.time),
        "path_km": [[round(float(dist * model.model.radius_of_planet), 6), round(float(z), 6)]
                    for dist, z in zip(ray.path["dist"], ray.path["depth"], strict=True)],
    }


def normalize_catalog(src: Path, output: Path):
    opener = gzip.open if src.suffix == ".gz" else Path.open
    fields = ("id", "longitude", "latitude", "time", "depth", "mag")
    with opener(src, "rt" if src.suffix == ".gz" else "r", encoding="utf-8-sig", newline="") as stream:
        with output.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fields)
            writer.writeheader()
            for row in csv.DictReader(stream):
                writer.writerow({f: row[f] for f in fields if f in row})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-label", required=True)
    parser.add_argument("--catalog-source", required=True)
    parser.add_argument("--slab", type=Path, required=True)
    parser.add_argument("--land", type=Path, required=True)
    parser.add_argument("--catalog-depth-reference", choices=("wgs84-geoid", "mean-sea-level"),
                        required=True, help="Documented zero of reported catalog depth")
    parser.add_argument("--featured-event", help="Catalog ID selected on launch")
    parser.add_argument("--tohoku-event", help="Catalog ID for the atlas regression")
    parser.add_argument("--ray-spec", type=Path, help="JSON list of event/pick/station records")
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    normalize_catalog(args.catalog, folder / "catalog.csv")
    catalog = Catalog.read(folder / "catalog.csv")
    clip_land(args.land, folder / "land.geojson")
    slab_member = slab_grid(args.slab, folder / "slab.npz")
    metadata = {
        "catalog_label": args.catalog_label,
        "catalog_source": args.catalog_source,
        "catalog_depth_reference": args.catalog_depth_reference,
        "vertical_reference": "Depth positive down in km. Slab2 vertical datum unverified. Event minus slab is a nominal difference assuming a shared zero.",
        "slab_datum_source": "https://data.usgs.gov/datacatalog/metadata/USGS.5aa4060de4b0b1c392eaaee2.xml",
        "land_source": "Natural Earth v5.1.2 ne_50m_land",
        "slab_source": "USGS Slab2 March 2018, doi:10.5066/F7PV6JNV",
        "slab_grid": slab_member,
    }
    raw = {"catalog": args.catalog, "land": args.land, "slab_archive": args.slab}
    events = {e.id: e for e in catalog.events}
    for name, event_id in (("featured_event", args.featured_event), ("tohoku_event", args.tohoku_event)):
        if event_id:
            if event_id not in events:
                parser.error(f"{event_id} is absent in the catalog")
            metadata[name] = event_id
    if args.ray_spec:
        specs = json.loads(args.ray_spec.read_text(encoding="utf-8-sig"))
        if not specs:
            parser.error("Ray specification is empty")
        raw["ray_spec"] = args.ray_spec
        rays = []
        pick_sources = {}
        for spec in specs:
            event_id = spec["event_id"]
            qml = args.ray_spec.parent / spec["quakeml"]
            station = args.ray_spec.parent / spec["station_metadata"]
            rays.append(held_out_ray(events[event_id], spec, qml, station))
            pick_sources[event_id] = {"phase_data": spec["phase_data_url"], "station": spec["station_url"]}
            raw.update({f"{event_id}_quakeml": qml, f"{event_id}_station": station})
        (folder / "rays.json").write_text(json.dumps(rays, indent=2) + "\n", encoding="utf-8")
        metadata["ray_model"] = f"ak135 via {rays[0]['engine']}"
        metadata["picks_source"] = pick_sources
    hashes = {}
    for key, path in raw.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[key] = digest.hexdigest()
    metadata["source_sha256"] = hashes
    (folder / "sources.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
