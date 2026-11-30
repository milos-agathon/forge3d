"""Check native scene receipts against independent geographic and seismic queries."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tarfile
import zipfile
from functools import lru_cache
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from hashlib import sha256
from math import acos, cos, radians, sin
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from netCDF4 import Dataset
from PIL import Image
from pyproj import Transformer
from scipy.optimize import brentq
from shapely.geometry import LineString, Point, shape

from section import MAP_CRS

RADIUS = 6371.0
# The ak135 table has two values at each velocity discontinuity. The 66
# mantle layers stop at the 2,891.5 km core–mantle boundary.
MANTLE_BOTTOM = 2891.5
COLUMNS = re.compile(r"^\s*(\d+\.\d+)\s+(\d+\.\d+)\s+\d+\.\d+\s+\d+\.\d+", re.M)
QML = {"b": "http://quakeml.org/xmlns/bed/1.2"}


def raw_slab_interpolator(archive):
    member = "Slab2Distribute_Mar2018/kur_slab2_dep_02.24.18.grd"
    with tarfile.open(archive) as tar:
        data = tar.extractfile(member).read()
    with Dataset("slab2.grd", memory=data) as nc:
        return RegularGridInterpolator(
            (nc.variables["y"][:], nc.variables["x"][:]), -nc.variables["z"][:].filled(np.nan),
            bounds_error=False, fill_value=np.nan,
        )


def hirose_interpolator(raw):
    """Independently interpolate the edges on each published KML meridian."""
    source = raw / "hirose-source"
    with tarfile.open(source / "plate_data.tar.gz") as tar:
        xyz = np.loadtxt(tar.extractfile("plate_data/PAC/plate_combine.dat"))
    axis_x, axis_y = np.unique(xyz[:, 0]), np.unique(xyz[:, 1])
    node_depth = {(x, y): z for x, y, z in xyz}
    footprint = raw_slab_interpolator(raw / "Slab2Distribute_Mar2018.tar.gz")

    @lru_cache(None)
    def column(lon):
        files = list((source / "exports").glob(f"pac-{lon:.1f}-*.zip"))
        if not files:
            return {}
        if len(files) != 1:
            raise ValueError(f"Ambiguous KML meridian at {lon}")
        edges = set()
        with zipfile.ZipFile(files[0]) as archive:
            with archive.open("chika_data_request/PAC_Hirose_3D_plt.kml") as stream:
                for _, pm in ET.iterparse(stream):
                    if pm.tag.rsplit("}", 1)[-1] != "Placemark":
                        continue
                    if pm.findtext("{*}name") != "PAC_Hirose.plt3":
                        assert pm.findtext("{*}Polygon/{*}altitudeMode") == "absolute"
                        pts = [tuple(map(float, v.split(","))) for v in pm.findtext(".//{*}coordinates").split()]
                        for a, b in zip(pts, pts[1:]):
                            if a[0] == b[0] == lon and a[1] != b[1]:
                                edges.add(tuple(sorted(((a[1], a[2]), (b[1], b[2])))))
                    pm.clear()
        values = {}
        for (south, low_z), (north, high_z) in edges:
            for y in axis_y[np.searchsorted(axis_y, south):np.searchsorted(axis_y, north, side="right")]:
                if 0 <= node_depth.get((lon, y), -1) <= 410 and np.isfinite(footprint([y, lon])).all():
                    values[y] = -float(np.interp(y, [south, north], [low_z, high_z])) / 1000
        return values

    def sample(coords):
        lat, lon = coords
        ix, iy = np.searchsorted(axis_x, lon, side="right") - 1, np.searchsorted(axis_y, lat, side="right") - 1
        if not (axis_x[0] <= lon <= axis_x[-1] and axis_y[0] <= lat <= axis_y[-1]):
            return np.array([np.nan])
        x = axis_x[min(ix, len(axis_x) - 2):][:2]
        y = axis_y[min(iy, len(axis_y) - 2):][:2]
        depths = [[column(a).get(b, np.nan) for a in x] for b in y]
        return RegularGridInterpolator((y, x), depths)([coords])
    return sample


def check_relief(scene, scene_dir, raw):
    manifest = scene["sources"].get("terrain")
    if manifest is None:
        return None
    atlas = scene_dir / "japan-relief.png"
    assert sha256(atlas.read_bytes()).hexdigest() == manifest["sha256"]
    h = np.array(Image.open(atlas), dtype=np.int32) - 32768
    project = Transformer.from_crs(4326, MAP_CRS, always_xy=True)
    mercator = Transformer.from_crs(MAP_CRS, 3857, always_xy=True)
    extent = manifest["extent_km"]
    zoom = manifest["zoom"]
    world = 2 * np.pi * 6378137
    scale = 256 * 2**zoom
    paths = {}
    for url, digest in manifest["tiles"].items():
        z, x, y = url.split("/")[-3:]
        path = raw / "terrarium" / f"{z}-{x}-{y}"
        assert sha256(path.read_bytes()).hexdigest() == digest
        paths[int(x), int(y.split(".")[0])] = path
    def sample(x, y):
        with Image.open(paths[x // 256, y // 256]) as tile:
            r, g, b = tile.getpixel((x % 256, y % 256))[:3]
        return r*256 + g + b/256 - 32768
    probes = {}
    for name, lon, lat in [("Fuji",138.73,35.36), ("Hokkaido",142.85,43.66),
                           ("Japan Trench",143.8,38.7), ("Sea of Japan",136.5,39.5)]:
        x, north = project.transform(lon, lat)
        i = int((x + extent) / manifest["pixel_km"])
        j = int((extent - north) / manifest["pixel_km"])
        mx, my = mercator.transform((i+0.5)*manifest["pixel_km"]-extent,
                                    extent-(j+0.5)*manifest["pixel_km"])
        px, py = (0.5 + mx/world)*scale-0.5, (0.5-my/world)*scale-0.5
        ix, iy = int(px), int(py)
        fx, fy = px-ix, py-iy
        value = sum(sample(ix+di,iy+dj)*wx*wy for di,wx in enumerate((1-fx,fx))
                    for dj,wy in enumerate((1-fy,fy)))
        height = int(h[j, i])
        # The stored relief rounds the bilinear source sample to a whole metre.
        assert abs(value-height) <= 0.5 + 1e-4, name
        probes[name] = {"scene_metres": height, "source_metres":round(value,3)}
    return {"source_tiles":len(paths), "probes":probes}


def first_p(model, source_depth, delta):
    """Solve for mantle-turning P branches by integrating Snell's law in radius."""
    knots = np.array(COLUMNS.findall(model.read_text(encoding="utf-8")), dtype=float)
    starts, stops = knots[:-1], knots[1:]
    keep = (starts[:, 0] < stops[:, 0]) & (stops[:, 0] <= MANTLE_BOTTOM)
    z0, v0 = starts[keep].T
    z1, v1 = stops[keep].T
    slopes = (v1 - v0) / (z1 - z0)
    nodes, weights = np.polynomial.legendre.leggauss(48)

    def integrals(turn, layer):
        p = (RADIUS - turn) / (v0[layer] + slopes[layer] * (turn - z0[layer]))
        top = z0[:layer + 1]
        bottom = z1[:layer + 1].copy()
        bottom[-1] = turn
        upper_speed = v0[:layer + 1]
        slope = slopes[:layer + 1]
        # Any critical crossing above the turn makes this branch inaccessible.
        bottom_speed = upper_speed + slope * (bottom - top)
        if np.any(RADIUS - bottom[:-1] - p * bottom_speed[:-1] <= 0):
            return np.nan, np.nan

        def leg(shallow):
            left = np.maximum(top, shallow)
            live = left < bottom
            first_u = np.sqrt(turn - bottom[live])
            last_u = np.sqrt(turn - left[live])
            half = (last_u - first_u) / 2
            u = (first_u + last_u)[:, None] / 2 + half[:, None] * nodes
            z = turn - u * u
            velocity = upper_speed[live, None] + slope[live, None] * (z - top[live, None])
            radius = RADIUS - z
            difference = radius - p * velocity
            difference[-1] = u[-1] ** 2 * (1 + p * slope[live][-1])
            denom = np.sqrt(difference * (radius + p * velocity))
            sample = half[:, None] * weights * (2 * u / denom)
            return np.sum(sample * p * velocity / radius), np.sum(sample * radius / velocity)

        a, t = leg(0)
        b, s = leg(source_depth)
        return a + b, t + s

    candidates = []
    for layer, (lo, hi) in enumerate(zip(z0, z1, strict=True)):
        lo = max(lo, source_depth)
        if lo >= hi:
            continue
        # Probe within each smooth layer so the solver never crosses a discontinuity.
        turn_depths = np.linspace(np.nextafter(lo, hi), np.nextafter(hi, lo), 9)
        residual = [integrals(z, layer)[0] - delta for z in turn_depths]
        for a, b, fa, fb in zip(turn_depths[:-1], turn_depths[1:], residual[:-1], residual[1:], strict=True):
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                root = brentq(lambda z: integrals(z, layer)[0] - delta, a, b)
                candidates.append((integrals(root, layer)[1], root))
    if not candidates:
        raise ValueError("Independent spherical integration found no mantle P branch")
    return min(candidates)


def time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def check_rays(scene, raw):
    spec_path = raw / "ray-spec.json"
    expected = {row["event_id"]: row for row in json.loads(spec_path.read_text(encoding="utf-8-sig"))}
    result = {}
    for event in scene["events"]:
        ray = event["ray"]
        if ray is None:
            continue
        spec = expected[event["id"]]
        tree = ET.parse(raw / spec["quakeml"])
        pick = tree.find(f".//b:pick[@publicID='{spec['pick_public_id']}']", QML)
        observed = time(pick.findtext("b:time/b:value", namespaces=QML))
        origin = tree.find(f".//b:origin[@publicID='{spec['origin_public_id']}']", QML)
        arrival = next(a for a in origin.findall("b:arrival", QML)
                       if a.findtext("b:pickID", namespaces=QML) == spec["pick_public_id"])
        assert float(arrival.findtext("b:timeWeight", namespaces=QML)) == 0
        assert arrival.findtext("b:phase", namespaces=QML) == ray["phase"] == "P"
        with (raw / spec["station_metadata"]).open(encoding="utf-8") as stream:
            station = next(row for row in csv.reader(stream, delimiter="|")
                           if ".".join(row[:2]) == ray["station"])
        slat, slon = map(float, station[2:4])
        lat, lat_s = map(radians, [event["latitude"], slat])
        lon, lon_s = map(radians, [event["longitude"], slon])
        distance = acos(sin(lat) * sin(lat_s) + cos(lat) * cos(lat_s) * cos(lon - lon_s))
        independent, turning_depth = first_p(raw / "ak135-anu.html", event["reported_depth"], distance)
        event_origin = time(event["origin_utc"])
        predicted = time(ray["predicted_utc"])
        independent_predicted = event_origin + timedelta(seconds=independent)
        shown = ray["observed_minus_predicted_s"]
        independent_residual = (observed - independent_predicted).total_seconds()
        assert observed == time(ray["observed_utc"])
        # The two independent ak135 calculations agree within 2 ms on these rays.
        # Allow one hundredth of a second for integration and model interpolation.
        assert abs((predicted - independent_predicted).total_seconds()) <= 0.01
        assert abs(shown - (observed - predicted).total_seconds()) < 1e-6
        station_p = gpd.GeoSeries.from_xy([slon], [slat], crs=4326).to_crs(MAP_CRS).iloc[0]
        np.testing.assert_allclose(ray["line"][-1], [station_p.x, 0, -station_p.y], atol=1e-8, rtol=0)
        np.testing.assert_allclose(ray["line"][0], event["position"], atol=1e-8, rtol=0)
        result[event["id"]] = {
            "phase": ray["phase"], "station": ray["station"], "observed_utc": observed.isoformat(),
            "predicted_utc": predicted.isoformat(), "independent_predicted_utc": independent_predicted.isoformat(),
            "independent_turning_depth_km": turning_depth,
            "difference_between_predictions_s": (predicted - independent_predicted).total_seconds(),
            "displayed_observed_minus_predicted_s": shown,
            "independent_observed_minus_predicted_s": independent_residual,
        }
    return result


def check(data, scene_path, evidence, raw):
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    native = json.loads((evidence / "native-3d-receipt.json").read_text(encoding="utf-8"))
    assert native["scene_sha256"] == sha256(scene_path.read_bytes()).hexdigest()
    with (data / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    present = [r for r in rows if r["depth"].strip().lower() not in {"", "nan", "null", "na"}]
    geo = gpd.GeoDataFrame(
        present, geometry=gpd.points_from_xy([float(r["longitude"]) for r in present],
                                             [float(r["latitude"]) for r in present]),
        crs=4326,
    )
    assert scene["missing_depth_count"] == len(rows) - len(geo)
    by_id = {q["id"]: q for q in scene["events"]}
    metric = geo.to_crs(MAP_CRS)
    assert set(by_id) == set(geo.id)
    assert len(by_id) == len(scene["events"]) == native["event_count"]
    registered = np.array([[p.x, -float(d), -p.y] for p, d in zip(metric.geometry, geo.depth, strict=True)])
    positions = np.array([by_id[key]["position"] for key in geo.id])
    np.testing.assert_allclose(positions, registered, atol=5e-10, rtol=0)
    assert all(by_id[key]["reported_depth"] == float(depth) for key, depth in zip(geo.id, geo.depth, strict=True))

    frame_results = []
    for frame in native["frames"]:
        assert frame["png_sha256"] == sha256((evidence / frame["png"]).read_bytes()).hexdigest()
        swath = frame["swath"]
        x, z = swath["center_xz"]
        dx, dz = swath["direction_xz"]
        xhalf, yhalf = swath["length_km"] / 2 * np.array([dx, -dz])
        line = LineString([(x - xhalf, -z - yhalf), (x + xhalf, -z + yhalf)])
        if swath["enabled"]:
            within = metric.covered_by(line.buffer(swath["width_km"] / 2, cap_style="flat"))
            if "depth_km" in swath:
                within &= metric.depth.astype(float).between(*swath["depth_km"])
            actual = set(metric[within].id)
        else:
            actual = set(metric.id)
        assert actual == set(frame["swath_catalog_ids"]), frame["png"]
        frame_results.append({"png": frame["png"], "members": len(actual),
                              "visible_events": frame["visible_catalog_ids"],
                              "selected_pixels": frame["selected_pick_pixels"]})
    occlusion = None
    if native["land_occlusion_witness"]:
        witness = by_id[native["land_occlusion_witness"]]
        ground = Point(witness["longitude"], witness["latitude"])
        features = json.loads((data / "land.geojson").read_text(encoding="utf-8"))["features"]
        assert any(shape(feature["geometry"]).contains(ground) for feature in features)
        states = {frame["png"]: frame["land_witness_pick_pixels"]
                  for frame in native["frames"] if frame["png"].startswith("occlusion-")}
        assert states["occlusion-open.png"] > 0 and states["occlusion-land-intact.png"] == 0
        assert states["occlusion-from-below.png"] > 0 and states["occlusion-witness-clipped.png"] == 0
        assert states["occlusion-witness-restored.png"] == states["occlusion-from-below.png"]
        occlusion = {"event_id": witness["id"], "reported_depth_km": witness["reported_depth"],
                     "land_contains_epicentre": True, "gpu_pick_pixels": states}
    raw_slab = (hirose_interpolator(raw) if scene["sources"].get("slab_depth_reference") == "EGM96"
                else raw_slab_interpolator(raw / "Slab2Distribute_Mar2018.tar.gz"))
    comparisons = {}
    for frame in native["frames"]:
        event = frame["selected"]
        if not event or event["id"] in comparisons:
            continue
        model = float(raw_slab([event["latitude"], event["longitude"]]).item())
        if np.isfinite(model):
            np.testing.assert_allclose(event["slab_depth_km"], model, atol=0.0001, rtol=0)
            np.testing.assert_allclose(event["event_minus_slab_km"], event["depth_km"] - model, atol=0.0001, rtol=0)
            comparisons[event["id"]] = {"grid_depth_km": model, "event_minus_slab_km": event["depth_km"] - model}
        else:
            assert event["slab_depth_km"] is None
            comparisons[event["id"]] = {"grid_depth_km": None}
    band = geo[geo.geometry.y.ge(38) & geo.geometry.y.lt(39)]
    tohoku_id = scene["sources"].get("tohoku_event")
    atlas = {"count": len(band), "tohoku_depth_km": next((float(r.depth) for r in band.itertuples()
             if r.id == tohoku_id), None), "deepest_km": max(map(float, band.depth), default=None)}
    return {"registered_events": len(positions), "frames": frame_results, "slab": comparisons,
            "relief": check_relief(scene, scene_path.parent, raw),
            "occlusion": occlusion, "rays": check_rays(scene, raw), "atlas_reference": atlas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scene", "evidence", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--atlas-band", action="store_true")
    parser.add_argument("--atlas-catalog", type=Path, help="Independent Japan atlas export")
    args = parser.parse_args()
    result = check(args.data, args.scene, args.evidence, args.raw)
    if args.atlas_catalog:
        from atlas_reference import query_band
        result["scene_latitude_band"] = result.pop("atlas_reference")
        result["atlas_reference"] = query_band(args.atlas_catalog)
    serial = json.dumps(result, indent=2) + "\n"
    (args.evidence / "independent-checks.json").write_text(serial, encoding="utf-8")
    print(serial)
    if args.atlas_band:
        expected = {"count": 231, "tohoku_depth_km": 23.74, "deepest_km": 489.2}
        if any(result["atlas_reference"].get(k) != v for k,v in expected.items()):
            raise SystemExit(f"Atlas gate failed. Expected {expected}, found {result['atlas_reference']}.")


if __name__ == "__main__":
    main()
