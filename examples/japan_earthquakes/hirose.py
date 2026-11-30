"""Prepare the Hirose Pacific surface from Japan's absolute-altitude plate database exports."""
import argparse
import hashlib
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import numpy as np
import requests

from section import SlabGrid

PORTAL = "https://www.kozo.jishin.go.jp/mggstr_db/"
MODEL = "chika_data_request/PAC_Hirose_3D_plt.kml"
ORIGINAL = "plate_data/PAC/plate_combine.dat"


def transect_archive(folder, longitude, south, north):
    # The service returns a 250 m mesh. One cell on each side brackets the meridian.
    name = f"pac-{longitude:.1f}-{south:.2f}-{north:.2f}.zip"
    path = folder / name
    if not path.exists():
        params = f"&--haba_km=0.5&--line={south},{longitude},{north},{longitude}&--ref_ht=0&--scale=1"
        result = requests.get(PORTAL + "zstratum?param1=--search_db" + params)
        result.raise_for_status()
        listing = json.loads(re.sub(r",\s*([}\]])", r"\1", result.content.decode("utf-8")))["UData"]
        # Item indices are local to the search result and change by region.
        matches = [v["idx"] for k, v in listing.get("U3D_Plate", {}).items()
                   if "弘瀬" in k and "太平洋" in k]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("Ambiguous Hirose Pacific selection")
        payload = f"--sdata={matches[0]},,kml_data-0-99999,|" + params.replace("&", "") + params
        url = PORTAL + "zstratum?param1=--download"
        response = requests.post(url, data=payload, headers={"Content-Type": "application/x-www-form-urlencoded"})
        response.raise_for_status()
        location = urljoin(url, response.text.strip())
        if not location.startswith("https://www.kozo.jishin.go.jp/"):
            raise ValueError("Unexpected plate database download location")
        data = requests.get(location)
        data.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(data.content)) as archive:
            archive.getinfo(MODEL)
        path.write_bytes(data.content)
    return path


def triangles(path):
    polygons = []
    with zipfile.ZipFile(path) as archive, archive.open(MODEL) as stream:
        for _, element in ET.iterparse(stream):
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "Placemark":
                if element.findtext("{*}name") == "PAC_Hirose.plt3":
                    # Vertical source-information placard at the edge of the exported section.
                    element.clear()
                    continue
                if not (element.findtext("{*}name") or "").isdigit():
                    raise ValueError("Unrecognized feature in the Hirose Pacific export")
                polygon = element.find("{*}Polygon")
                if polygon is None or polygon.findtext("{*}altitudeMode") != "absolute":
                    raise ValueError("Hirose polygon lacks absolute KML altitude")
                ring = polygon.findtext("{*}outerBoundaryIs/{*}LinearRing/{*}coordinates")
                points = np.array([tuple(map(float, p.split(","))) for p in ring.split()])
                if points.shape != (4, 3) or not np.array_equal(points[0], points[3]) or not np.isfinite(points).all():
                    raise ValueError("Expected a closed, finite triangular face")
                polygons.append(points[:3])
                element.clear()
            elif tag == "Style":
                element.clear()
    return np.asarray(polygons, dtype=float).reshape(-1, 3, 3)


def sample_faces(faces, lon, lat):
    local = faces[((faces[:, :, 0].min(axis=1) <= lon) & (faces[:, :, 0].max(axis=1) >= lon)
                   & (faces[:, :, 1].min(axis=1) <= lat) & (faces[:, :, 1].max(axis=1) >= lat))]
    for a, b, c in local:
        matrix = np.column_stack((b[:2] - a[:2], c[:2] - a[:2]))
        if np.linalg.det(matrix) == 0:
            continue
        u, v = np.linalg.solve(matrix, np.array([lon, lat]) - a[:2])
        if u >= 0 and v >= 0 and u + v <= 1:
            return -(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])) / 1000
    return np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Hirose plate_data.tar.gz")
    parser.add_argument("footprint", type=Path, help="Prepared Japan Slab2 grid used only for its coverage mask")
    parser.add_argument("cache", type=Path, help="Retained zero-offset, unit-scale source exports")
    parser.add_argument("output", type=Path, help="New prepared Japan data directory (copy the original demo first)")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.source) as archive:
        original = np.loadtxt(archive.extractfile(ORIGINAL))
    mask = SlabGrid.read(args.footprint)
    x, y = np.unique(original[:, 0]), np.unique(original[:, 1])
    depth = np.full((len(y), len(x)), np.nan)
    sources = {}
    for ix, lon in enumerate(x):
        nodes = original[original[:, 0] == lon]
        # Hirose's published PAC contour script ends at 410 km. Exclude above-sea cells.
        lat = nodes[(nodes[:, 2] >= 0) & (nodes[:, 2] <= 410), 1]
        lat = lat[np.isfinite(mask.sample(lon, lat))]
        if not len(lat):
            continue
        # Pad by a native grid interval so endpoints lie inside the returned triangles.
        step = y[1] - y[0]
        path = transect_archive(args.cache, lon, round(lat.min() - step, 2), round(lat.max() + step, 2))
        if path is None:
            continue
        mesh = triangles(path)
        values = [sample_faces(mesh, lon, point) for point in lat]
        depth[np.searchsorted(y, lat), ix] = values
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{lon:g} E: {np.isfinite(values).sum()} covered nodes", flush=True)
    if not np.isfinite(depth).any():
        raise ValueError("No measured Pacific plate vertices")
    grid = args.output / "slab.npz"
    metadata_path = args.output / "sources.json"
    metadata = json.loads(metadata_path.read_bytes())
    if grid.resolve() == args.footprint.resolve():
        raise ValueError("Keep the original Slab2 footprint in a separate dataset")
    np.savez_compressed(grid, longitude=x, latitude=y, depth_km=depth)
    metadata.update(
        slab_source="Hirose Pacific plate / Japan plate geometry database",
        slab_grid=MODEL.rsplit("/", 1)[1],
        slab_depth_reference="EGM96",
        slab_grid_sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),
        slab_datum_source="https://docs.ogc.org/is/07-147r2/07-147r2.pdf",
        slab_database="https://www.kozo.jishin.go.jp/",
        slab_citations="Kita et al. (2010), Nakajima & Hasegawa (2006), Nakajima et al. (2009)",
        slab_compilation="https://www.mri-jma.go.jp/Dep/sei/fhirose/plate/en.PlateData.html",
        slab_sampling="Bilinear interpolation of absolute-altitude exports on the original 0.2-degree Hirose nodes. Limited to the previous Japan footprint and the published sub-sea contour depth range.",
        vertical_reference=("Event and Hirose slab depths are positive down from the WGS84 EGM96 geoid."
                            if metadata["catalog_depth_reference"] == "wgs84-geoid"
                            else "Hirose slab depths use EGM96. The catalog uses a separate sea-level convention."),
    )
    hashes = metadata.setdefault("source_sha256", {})
    hashes["slab2_footprint_npz"] = hashlib.sha256(args.footprint.read_bytes()).hexdigest()
    hashes["hirose_node_source"] = hashlib.sha256(args.source.read_bytes()).hexdigest()
    metadata["hirose_exports_sha256"] = sources
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
