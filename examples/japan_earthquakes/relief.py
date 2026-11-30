"""Register public Mapzen Terrarium elevations to the earthquake scene's kilometre grid."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from section import UNPROJECT


# Square pixels in the scene's local projection. The texture covers the displayed
# regional geography; elevations outside it are never extrapolated.
HALF_EXTENT_KM = 1536
PIXEL_KM = 1.5
ZOOM = 6
SOURCE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "terrarium"
    cache.mkdir(exist_ok=True)
    centers = np.arange(-HALF_EXTENT_KM + PIXEL_KM / 2, HALF_EXTENT_KM, PIXEL_KM)
    x, z = np.meshgrid(centers, centers)
    lon, lat = UNPROJECT.transform(x, -z)
    scale = 256 * 2**ZOOM
    col = (lon + 180) / 360 * scale - 0.5
    row = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * scale - 0.5
    x0, x1 = int(col.min()) // 256, int(np.ceil(col.max())) // 256
    y0, y1 = int(row.min()) // 256, int(np.ceil(row.max())) // 256
    mosaic = np.empty(((y1-y0+1)*256, (x1-x0+1)*256), dtype=np.float32)
    sources = {}
    for ty in range(y0, y1+1):
        for tx in range(x0, x1+1):
            url = f"{SOURCE}/{ZOOM}/{tx}/{ty}.png"
            path = cache / f"{ZOOM}-{tx}-{ty}.png"
            if not path.exists():
                with urlopen(url) as response:
                    data = response.read()
                path.write_bytes(data)
            sources[url] = hashlib.sha256(path.read_bytes()).hexdigest()
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
            h = rgb[..., 0]*256 + rgb[..., 1] + rgb[..., 2]/256 - 32768
            iy, ix = (ty-y0)*256, (tx-x0)*256
            mosaic[iy:iy+256, ix:ix+256] = h
    h = map_coordinates(mosaic, [row-y0*256, col-x0*256], order=1, mode="nearest")
    # Signed elevation in metres, encoded without a color-space transform.
    encoded = (np.rint(h).astype(np.int32) + 32768).astype(np.uint16)
    path = folder / "japan-relief.png"
    Image.fromarray(encoded).save(path)
    manifest = {"source": "Mapzen Terrain Tiles", "format": "Terrarium", "zoom": ZOOM,
                "extent_km": HALF_EXTENT_KM, "pixel_km": PIXEL_KM, "encoding": "uint16 metres + 32768",
                "attribution": "https://github.com/tilezen/joerd/blob/master/docs/attribution.md",
                "tiles": sources, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (folder / "japan-relief.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{path}: {h.shape}, {len(sources)} source tiles, {h.min():.0f} to {h.max():.0f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
