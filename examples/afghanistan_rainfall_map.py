"""Render a synthetic Afghanistan rainfall choropleth.

Run:
    python examples/afghanistan_rainfall_map.py

Province geometry comes from the public-domain geoBoundaries gbOpen Afghanistan
ADM1 dataset (2007 boundaries). Rainfall values are synthetic demonstration
values, not observations or a climate dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS, Transformer

from forge3d.rainfall import aggregate_rainfall, classify_rainfall


RAIN_FALL_MM = {
    "Badakhshan": 420,
    "Badghis": 220,
    "Baghlan": 320,
    "Balkh": 240,
    "Bamyan": 280,
    "Daykundi": 180,
    "Farah": 160,
    "Faryab": 250,
    "Ghanzi": 260,
    "Ghor": 300,
    "Helmand": 120,
    "Herat": 220,
    "Jowzjan": 260,
    "Kabul": 320,
    "Kandahar": 160,
    "Kapisa": 500,
    "Khost": 540,
    "Kunar": 850,
    "Kunduz": 300,
    "Laghman": 650,
    "Logar": 360,
    "Nangarhar": 420,
    "Nimruz": 90,
    "Nuristan": 900,
    "Paktia": 480,
    "Paktika": 360,
    "Panjshir": 550,
    "Parwan": 380,
    "Samangan": 250,
    "Sar-e Pol": 220,
    "Takhar": 420,
    "Uruzgan": 180,
    "Wardak": 340,
    "Zabul": 210,
}

TERRAIN_HEIGHT = {
    "Badakhshan": 0.95,
    "Badghis": 0.38,
    "Baghlan": 0.68,
    "Balkh": 0.42,
    "Bamyan": 0.82,
    "Daykundi": 0.72,
    "Farah": 0.28,
    "Faryab": 0.34,
    "Ghanzi": 0.74,
    "Ghor": 0.76,
    "Helmand": 0.22,
    "Herat": 0.32,
    "Jowzjan": 0.30,
    "Kabul": 0.78,
    "Kandahar": 0.40,
    "Kapisa": 0.82,
    "Khost": 0.66,
    "Kunar": 0.92,
    "Kunduz": 0.30,
    "Laghman": 0.88,
    "Logar": 0.75,
    "Nangarhar": 0.72,
    "Nimruz": 0.14,
    "Nuristan": 1.00,
    "Paktia": 0.82,
    "Paktika": 0.68,
    "Panjshir": 0.96,
    "Parwan": 0.84,
    "Samangan": 0.58,
    "Sar-e Pol": 0.56,
    "Takhar": 0.64,
    "Uruzgan": 0.64,
    "Wardak": 0.86,
    "Zabul": 0.58,
}

DISPLAY_NAMES = {
    "Ghanzi": "Ghazni",
    "Jowzjan": "Jowzjan",
    "Panjshir": "Panjshir",
}

PALETTE = (
    "#eff3ff",
    "#c6dbef",
    "#9ecae1",
    "#6baed6",
    "#2171b5",
)


def build_demo_features() -> list[dict]:
    """Load authentic ADM1 province boundaries and attach illustrative rainfall."""
    path = Path(__file__).with_name("afghanistan_adm1_demo.geojson")
    with path.open("r", encoding="utf8") as stream:
        collection = __import__("json").load(stream)
    features = []
    for feature in collection["features"]:
        name = feature["properties"]["shapeName"]
        rainfall = RAIN_FALL_MM.get(name)
        if rainfall is None:
            raise ValueError(f"missing synthetic rainfall value for province: {name}")
        features.append({
            "id": feature["properties"]["shapeID"],
            "geometry": feature["geometry"],
            "properties": {"name": name, "rainfall_mm": rainfall},
        })
    return features


def render_map(output: Path, width: int = 1200, height: int = 780) -> None:
    features = build_demo_features()
    totals = aggregate_rainfall(
        (
            {
                "province": feature["properties"]["name"],
                "rainfall_mm": feature["properties"]["rainfall_mm"],
            }
            for feature in features
        )
    )
    names = list(totals)
    classified = classify_rainfall(names, [totals[name] for name in names], k=5)

    to_utm = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(32642), always_xy=True)
    projected = [
        [to_utm.transform(lon, lat) for lon, lat in feature["geometry"]["coordinates"][0]]
        for feature in features
    ]
    points = np.asarray([point for ring in projected for point in ring])
    min_x, min_y = np.min(points, axis=0)
    max_x, max_y = np.max(points, axis=0)

    margin = 90
    legend_width = 220
    map_width = width - margin - legend_width - margin
    map_height = height - 130
    scale = min(map_width / (max_x - min_x), map_height / (max_y - min_y))
    offset_x = margin + (map_width - (max_x - min_x) * scale) / 2
    offset_y = 70 + (map_height - (max_y - min_y) * scale) / 2

    def canvas_xy(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        return offset_x + (x - min_x) * scale, offset_y + (max_y - y) * scale

    image = Image.new("RGBA", (width, height), (248, 250, 252, 255))
    draw = ImageDraw.Draw(image)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    title_font = ImageFont.truetype(str(font_path), 36) if font_path.exists() else None
    label_font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else None
    small_font = ImageFont.truetype(str(font_path), 15) if font_path.exists() else None
    header_font = ImageFont.truetype(str(font_path), 13) if font_path.exists() else None
    map_font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else None
    draw.text((margin, 18), "AFGHANISTAN",
              fill=(15, 23, 42, 255), font=title_font)
    draw.text((margin, 58), "Illustrative Annual Rainfall | 34 Provinces",
              fill=(71, 85, 105, 255), font=label_font)
    draw.text((margin, 82), "geoBoundaries ADM1, EPSG:32642",
              fill=(100, 116, 139, 255), font=header_font)

    name_to_class = dict(zip(names, classified["classes"].tolist()))
    extrusion = 12

    for feature, ring in zip(features, projected):
        class_id = name_to_class[feature["properties"]["name"]]
        top = [canvas_xy(point) for point in ring]
        base = [(x + 7, y + extrusion) for x, y in top]
        draw.polygon(base, fill=(75, 85, 99, 70), outline=None)

        terrain = TERRAIN_HEIGHT[feature["properties"]["name"]]
        base_color = tuple(int(color, 16) for color in (
            PALETTE[class_id - 1][1:3],
            PALETTE[class_id - 1][3:5],
            PALETTE[class_id - 1][5:7],
        ))
        relief = 0.88 + 0.22 * terrain
        top_color = tuple(min(255, int(channel * relief)) for channel in base_color) + (255,)
        side_color = tuple(max(0, int(channel * 0.72)) for channel in base_color) + (255,)

        for index in range(len(top)):
            p0 = top[index]
            p1 = top[(index + 1) % len(top)]
            q1 = (p1[0] + 7, p1[1] + extrusion)
            q0 = (p0[0] + 7, p0[1] + extrusion)
            draw.polygon([p0, p1, q1, q0], fill=side_color)
        draw.polygon(top, fill=top_color, outline=(55, 65, 81, 255))

    priority_labels = {
        "Herat", "Farah", "Helmand", "Kandahar", "Zabul",
        "Ghanzi", "Bamyan", "Kabul", "Nangarhar", "Badakhshan",
        "Balkh", "Kunduz", "Nuristan", "Paktia",
    }
    for feature in features:
        name = feature["properties"]["name"]
        if name not in priority_labels:
            continue
        ring = feature["geometry"]["coordinates"][0]
        lon_values = [point[0] for point in ring]
        lat_values = [point[1] for point in ring]
        center_lon = (min(lon_values) + max(lon_values)) / 2
        center_lat = (min(lat_values) + max(lat_values)) / 2
        cx, cy = canvas_xy(to_utm.transform(center_lon, center_lat))
        label = DISPLAY_NAMES.get(name, name)
        bbox = draw.textbbox((0, 0), label, font=map_font)
        draw.text((cx - (bbox[2] - bbox[0]) / 2, cy - (bbox[3] - bbox[1]) / 2),
                  label, fill=(20, 32, 48, 255), font=map_font,
                  stroke_width=2, stroke_fill=(248, 250, 252, 245))

    legend_x = width - legend_width + 10
    legend_y = 150
    draw.text((legend_x, 108), "Annual rainfall (mm)", fill=(15, 23, 42, 255), font=label_font)
    for index, color in enumerate(PALETTE):
        y = legend_y + index * 48
        draw.rectangle((legend_x, y, legend_x + 32, y + 32), fill=color,
                       outline=(55, 65, 81, 255))
        table = classified["class_table"][index]
        left, right = table["left"], table["right"]
        if left is None:
            label = f"{right:.0f} or less"
        elif right is None:
            label = f"{left:.0f}+"
        else:
            label = f"{left:.0f}-{right:.0f}"
        draw.text((legend_x + 44, y + 5), label, fill=(51, 65, 85, 255), font=small_font)

    draw.text((margin, height - 58),
              "Rainfall values are synthetic demonstration estimates, not observed climate data.",
              fill=(71, 85, 105, 255), font=small_font)
    draw.text((margin, height - 38),
              "Boundary source: Wikimedia / geoBoundaries gbOpen, Public Domain.",
              fill=(71, 85, 105, 255), font=small_font)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/afghanistan_rainfall.png"))
    args = parser.parse_args()
    render_map(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
