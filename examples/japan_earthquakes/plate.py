"""Render the same linked plate for the desktop viewer and file export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor, hypot, isfinite, log10
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import forge3d
from forge3d.vector import VectorScene

from section import PROJECT, UNPROJECT, Ray, Section, SlabGrid, XY

PAPER = "#f6f3ea"
INK = "#17313a"
MUTED = "#4b666b"
GRID = "#d7ded8"
WATER = "#e7efed"
LAND = "#d0dcd1"
COAST = "#9aafa7"
SECTION_BG = "#fcfaf3"
SLAB = "#59745e"
TRACE = "#a64928"
HIGHLIGHT = "#ad391a"
DEPTH_COLORS = ("#208e91", "#2d6f8c", "#495080", "#654275")
DEPTH_BREAKS = (70, 150, 300)
WIDTH = 1200
HEIGHT = 1600


@lru_cache
def plate_font(size, bold=False):
    size = max(1, size)
    candidates = ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else (
        "segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    bundled = Path(forge3d.__file__).with_name("data") / "fonts" / "NotoSansLatin-subset.ttf"
    return ImageFont.truetype(str(bundled), size)


def rgba(color: str, opacity=1.0):
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (opacity,)


def text_color(depth: float) -> str:
    return DEPTH_COLORS[sum(depth >= n for n in DEPTH_BREAKS)]


@dataclass(frozen=True)
class Viewport:
    x: int
    y: int
    width: int
    height: int
    left: float
    top: float
    scale: float

    @classmethod
    def fit(cls, box, bounds):
        x, y, width, height = box
        left, top, right, bottom = bounds
        scale = min(width / (right - left), height / (bottom - top))
        w, h = max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale))
        return cls(x + (width - w) // 2, y + (height - h) // 2, w, h, left, top, scale)

    @property
    def size(self):
        return self.width, self.height

    @property
    def box(self):
        return self.x, self.y, self.x + self.width, self.y + self.height

    def pixel(self, point: XY) -> XY:
        a, b = point
        return self.x + (a - self.left) * self.scale, self.y + (b - self.top) * self.scale

    def unpixel(self, point: XY) -> XY:
        a, b = point
        return self.left + (a - self.x) / self.scale, self.top + (b - self.y) / self.scale

    def ndc(self, pixel: XY) -> XY:
        x, y = pixel
        return 2 * (x - self.x) / self.width - 1, 1 - 2 * (y - self.y) / self.height

    def contains(self, point: XY) -> bool:
        x, y = point
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


def land_rings(path: Path):
    polygons = []
    for feature in json.loads(path.read_text(encoding="utf-8"))["features"]:
        geom = feature["geometry"]
        parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for polygon in parts:
            # Keep only polygons intersecting the northwest Pacific map.
            outer = polygon[0]
            if (max(p[0] for p in outer) < 115 or min(p[0] for p in outer) > 165
                    or max(p[1] for p in outer) < 15 or min(p[1] for p in outer) > 57):
                continue
            rings = []
            for ring in polygon:
                xs, ys = PROJECT.transform(*zip(*ring))
                rings.append(tuple((x, -y) for x, y in zip(xs, ys, strict=True)))
            polygons.append(tuple(rings))
    return polygons


@dataclass
class Plate:
    image: Image.Image
    plan: Viewport
    profile: Viewport
    map_points: dict[str, XY]
    section_points: dict[str, XY]
    point_radius: float

    def pick(self, point: XY, *, side: bool, selected: str | None = None, cycle=False) -> str | None:
        points = self.section_points if side else self.map_points
        candidates = sorted((hypot(x - point[0], y - point[1]), key)
                            for key, (x, y) in points.items()
                            if hypot(x - point[0], y - point[1]) <= self.point_radius)
        if not candidates:
            return None
        ids = [key for _, key in candidates]
        if cycle and selected in ids:
            return ids[(ids.index(selected) + 1) % len(ids)]
        if (candidates[0][0], selected) in candidates:
            return selected
        return ids[0]

    def lonlat(self, point: XY) -> XY:
        x, y = self.plan.unpixel(point)
        return UNPROJECT.transform(x, -y)


def ticks(low, high, pixels):
    minimum = (high - low) / max(1, pixels / 73)
    base = 10 ** floor(log10(minimum))
    step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= minimum)
    for i in range(ceil(low / step), floor(high / step) + 1):
        yield i * step


def utc_text(time):
    from datetime import timezone

    return time.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"


def render_plate(section: Section, land, slab: SlabGrid, *, width=WIDTH,
                 selected: str | None = None, rays: dict[str, Ray] | None = None,
                 source: str, overview=False, interactive=False) -> Plate:
    factor = width / WIDTH

    def px(value):
        return round(value * factor)

    def box(x, y, w, h):
        return px(x), px(y), px(w), px(h)

    if width <= 0:
        raise ValueError("Plate width must be positive")
    height = 905 if interactive else HEIGHT
    map_left, map_right = (38, 580) if interactive else (63, 1137)
    side_left = 623 if interactive else 63
    map_box = (38, 229, 542, 420) if interactive else (63, 229, 1074, 580)
    side_box = (661, 263, 470, 350) if interactive else (137, 912, 937, 389)
    side_title_y = 188 if interactive else 836
    footer_y = height - 227
    image = Image.new("RGBA", (width, px(height)), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=17, *, color=INK, anchor="la", bold=False, painter=None):
        font = plate_font(px(size), bold)
        (painter or draw).text((x, y), value, font=font, fill=color, anchor=anchor)

    def line(points, fill, width=1):
        draw.line(points, fill=fill, width=max(1, px(width)))

    def composite(points, lines, view, backdrop):
        if lines:
            strokes = VectorScene()
            for path, color, thickness, opacity in lines:
                strokes.add_polyline([(x - view.x, y - view.y) for x, y in path],
                                     rgba(color, opacity), max(1, px(thickness)))
            backdrop.alpha_composite(Image.fromarray(strokes.render_oit(*view.size, quality="analytic")))
        backdrop.alpha_composite(Image.fromarray(points.render_oit(*view.size)))
        image.alpha_composite(backdrop, (view.x, view.y))

    def gpu_points(scene, view, points):
        for item in section.events:
            event = item.event
            x, y = points[event.id]
            size = min(8.5, max(3.4, 3.6 + ((event.magnitude or 4.5) - 4.5) * 1.0))
            scene.add_point(*view.ndc((x, y)), rgba(text_color(event.depth), 0.89), size * factor)

    def ring(point, radius=8):
        x, y = point
        r = px(radius)
        draw.ellipse((x - r, y - r, x + r, y + r), outline=SECTION_BG, width=max(1, px(5)))
        draw.ellipse((x - r, y - r, x + r, y + r), outline=HIGHLIGHT, width=max(1, px(2)))

    transect = section.transect
    chosen = next((item for item in section.events if item.event.id == selected), None)
    modeled = float(slab.sample(*chosen.event.lonlat)) if chosen else float("nan")
    text(px(63), px(34), "JAPAN  /  EARTHQUAKE CATALOG", 17, color=MUTED, bold=True)
    text(px(60), px(59), "Earthquakes beneath Japan", 48, bold=True)
    text(px(63), px(132), f"{len(section.events):,} events in the section   ·   {source}", 21, color=MUTED)

    text(px(map_left), px(188), "Plan view", 26, bold=True)
    text(px(map_right), px(197), f"A → B   /   {transect.azimuth:.0f}° initial bearing",
         17, color=MUTED, anchor="ra")
    if overview:
        bounds = (-1430, -1170, 1050, 1640)
    else:
        # The default detail leaves enough room for the entire corridor.
        corners = tuple((x, -y) for x, y in section.outline)
        xs, ys = zip(*corners)
        bounds = (min(-760, min(xs) - 60), min(-720, min(ys) - 60),
                  max(895, max(xs) + 60), max(630, max(ys) + 60))
    plan = Viewport.fit(box(*map_box), bounds)
    backdrop = Image.new("RGBA", plan.size, WATER)
    basemap = ImageDraw.Draw(backdrop)

    def local(point):
        x, y = plan.pixel(point)
        return x - plan.x, y - plan.y

    for polygon in land:
        basemap.polygon([local(point) for point in polygon[0]], fill=LAND, outline=COAST, width=px(1))
        for hole in polygon[1:]:
            basemap.polygon([local(point) for point in hole], fill=WATER, outline=COAST, width=px(1))
    for longitude in range(110, 171, 5):
        p = [PROJECT.transform(longitude, lat) for lat in range(10, 66)]
        basemap.line([local((x, -y)) for x, y in p], fill="#bacbc7", width=px(1))
    for latitude in range(15, 66, 5):
        p = [PROJECT.transform(lon, latitude) for lon in range(105, 171)]
        basemap.line([local((x, -y)) for x, y in p], fill="#bacbc7", width=px(1))

    def mp(point):
        return plan.pixel((point[0], -point[1]))

    corridor = [mp(p) for p in section.outline]
    tint = Image.new("RGBA", plan.size)
    ImageDraw.Draw(tint).polygon([(x - plan.x, y - plan.y) for x, y in corridor],
                                fill=(182, 82, 44, 29))
    backdrop.alpha_composite(tint)
    map_scene = VectorScene()
    map_lines = [
        (corridor, TRACE, 1.4, 0.8),
        ([mp(section.start), mp(section.end)], TRACE, 2.5, 0.93),
    ]
    map_points = {p.event.id: mp(p.map_xy) for p in section.events}
    gpu_points(map_scene, plan, map_points)
    composite(map_scene, map_lines, plan, backdrop)
    draw.rectangle(plan.box, outline=COAST, width=px(1))
    for key, position in (("A", section.start), ("B", section.end)):
        x, y = mp(position)
        r = px(13)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=TRACE)
        text(x, y, key, 15, color=SECTION_BG, anchor="mm", bold=True)
    for name, ll in (("Hokkaido", (142.4, 44.2)), ("Honshu", (138.0, 36.6)),
                     ("Kyushu", (130.9, 32.1)), ("Pacific Ocean", (146.9, 34.2))):
        x, y = mp(PROJECT.transform(*ll))
        if plan.contains((x - px(48), y)) and plan.contains((x + px(48), y)):
            text(x, y, name, 15, color=MUTED, anchor="mm")
    x, y = plan.x + px(21), plan.y + plan.height - px(22)
    scale_km = max(ticks(0, px(125) / plan.scale, px(145)))
    line([(x, y), (x + scale_km * plan.scale, y)], INK, 2)
    text(x, y - px(4), f"{scale_km:g} km", 14, anchor="ld")

    text(px(side_left), px(side_title_y), "Depth section", 26, bold=True)
    limits = "–".join(str(v).removesuffix(".0") for v in (transect.min_depth, transect.max_depth)) + " km depth"
    text(px(1137), px(side_title_y + (40 if interactive else 7)),
         f"{transect.width:g} km full width   /   {limits}   /   1× vertical exaggeration",
         17, color=MUTED, anchor="ra")
    profile = Viewport.fit(box(*side_box),
                           (0, transect.min_depth, section.length, transect.max_depth))
    backdrop = Image.new("RGBA", profile.size, SECTION_BG)
    axis = ImageDraw.Draw(backdrop)
    for d in ticks(0, section.length, profile.width / factor):
        x, _ = profile.pixel((d, 0))
        axis.line((x - profile.x, 0, x - profile.x, profile.height), fill=GRID, width=px(1))
        text(x, profile.y + profile.height + px(12), f"{d:g}", 16, anchor="ma")
    for z in ticks(transect.min_depth, transect.max_depth, profile.height / factor):
        _, y = profile.pixel((0, z))
        axis.line((0, y - profile.y, profile.width, y - profile.y), fill=GRID, width=px(1))
        text(profile.x - px(11), y, f"{z:g}", 16, anchor="rm")
    side_scene = VectorScene()
    side_lines = []
    distances, depths = slab.trace(section)
    trail = []
    # Keep each finite run separate so the native line never bridges missing cells.
    for d, z in zip(distances, depths, strict=True):
        if isfinite(z):
            trail.append(profile.pixel((d, z)))
        else:
            if len(trail) > 1:
                side_lines.append((trail, SLAB, 2.6, 1))
            trail = []
    if len(trail) > 1:
        side_lines.append((trail, SLAB, 2.6, 1))
    section_points = {p.event.id: profile.pixel((p.distance, p.event.depth)) for p in section.events}
    slab_mark = None
    if chosen and transect.min_depth <= modeled <= transect.max_depth:
        slab_mark = profile.pixel((chosen.distance, modeled))
        side_lines.append(([section_points[selected], slab_mark], HIGHLIGHT, 1.5, 0.8))
    gpu_points(side_scene, profile, section_points)
    composite(side_scene, side_lines, profile, backdrop)
    draw.rectangle(profile.box, outline=COAST, width=px(1))
    text(profile.x - px(15), profile.y - px(5), "Depth (km)", 16, color=MUTED, anchor="rd")
    text(profile.x, profile.y - px(12), "A", 18, color=TRACE, bold=True, anchor="md")
    text(profile.x + profile.width, profile.y - px(12), "B", 18, color=TRACE, bold=True, anchor="md")
    text(profile.x + profile.width / 2, profile.y + profile.height + px(41), "Distance along A → B (km)",
         17, color=MUTED, anchor="ma")

    if chosen:
        ring(map_points[selected])
        ring(section_points[selected])
        event = chosen.event
        if slab_mark and abs(modeled - event.depth) * profile.scale > px(14):
            x, y = slab_mark
            r = px(4)
            draw.rectangle((x - r, y - r, x + r, y + r), fill=SECTION_BG,
                           outline=HIGHLIGHT, width=max(1, px(1.6)))
        slab_info = "Slab at epicenter — no grid coverage"
        if isfinite(modeled) and slab.shared_zero:
            slab_info = f"Hirose Pacific slab {modeled:.3f} km   ·   Event − slab {event.depth - modeled:+.3f} km"
        elif isfinite(modeled):
            slab_info = f"Slab at epicenter {modeled:.2f} km   ·   Nominal event − slab {event.depth - modeled:+.2f} km"
        text(px(63), px(footer_y + 48), f"{event.id}   /   {event.depth:g} km catalog depth", 21, bold=True)
        text(px(63), px(footer_y + 82), f"{event.latitude:.4f}°N  {event.longitude:.4f}°E   ·   {utc_text(event.time)}", 17)
        text(px(63), px(footer_y + 111), slab_info, 17, color=MUTED)

    line([(px(63), px(footer_y)), (px(1137), px(footer_y))], COAST)
    for i, (color, label) in enumerate(zip(DEPTH_COLORS, ("<70 km", "70–<150 km", "150–<300 km", "≥300 km"), strict=True)):
        x, y = px(74 + 146 * i), px(footer_y + 25)
        r = px(4)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        text(x + px(11), y, label, 16, anchor="lm")
    line([(px(708), px(footer_y + 25)), (px(733), px(footer_y + 25))], SLAB, 2.5)
    text(px(742), px(footer_y + 25), ("Hirose Pacific" if slab.hirose else "USGS Slab2") + " · centerline", 16, anchor="lm")
    text(px(63), px(height - 70), ("Depth increases down from the EGM96 geoid for both the USGS origin and the Hirose Pacific slab."
         if slab.shared_zero else "Depth increases down. The offset assumes a shared zero."), 14, color=MUTED)
    text(px(63), px(height - 46), "WGS84 azimuthal equidistant   /   Natural Earth land   /   Forge3D native vectors",
         14, color=MUTED)

    ray = (rays or {}).get(selected)
    if ray:
        image = _add_ray(image, ray, factor)
    return Plate(image, plan, profile, map_points, section_points, max(5, 11 * factor))


def _add_ray(image, ray: Ray, factor):
    """Append the station path in its own vertical plane, with its own scales."""
    def px(value):
        return round(value * factor)

    result = Image.new("RGBA", (image.width, image.height + px(390)), PAPER)
    result.alpha_composite(image)
    draw = ImageDraw.Draw(result)
    top = image.height
    font = plate_font(px(17))
    title = plate_font(px(23), True)
    draw.line((px(63), top, px(1137), top), fill=COAST, width=px(1))
    draw.text((px(63), top + px(16)), f"{ray.phase} wave to {ray.station}  /  {ray.model}",
              font=title, fill=INK)
    draw.text((px(63), top + px(54)), f"Predicted {utc_text(ray.predicted)}    ·    Observed {utc_text(ray.observed)}",
              font=font, fill=INK)
    draw.text((px(63), top + px(82)), f"Observed − predicted {ray.residual:+.3f} s",
              font=font, fill=TRACE)
    xmax, depth = max(x for x, _ in ray.path), max(y for _, y in ray.path)
    view = Viewport.fit((px(91), top + px(123), px(1018), px(206)), (0, 0, xmax, max(depth, 1)))
    draw.rectangle(view.box, fill=SECTION_BG, outline=COAST, width=px(1))
    scene = VectorScene()
    path = [(x - view.x, y - view.y) for x, y in map(view.pixel, ray.path)]
    scene.add_polyline(path, rgba(TRACE), max(1, px(2.8)))
    result.alpha_composite(Image.fromarray(scene.render_oit(*view.size, quality="analytic")),
                           (view.x, view.y))
    draw.text((view.x, view.y - px(4)), "Event", font=font, fill=INK, anchor="ld")
    draw.text((view.x + view.width, view.y - px(4)), ray.station, font=font, fill=INK, anchor="rd")
    draw.text((view.x, view.y + view.height + px(8)),
              f"Distance {xmax:,.0f} km   ·   Maximum depth {depth:,.0f} km   ·   1× vertical exaggeration",
              font=font, fill=MUTED)
    return result
