"""Independently query the catalog and check the linked desktop view."""

from __future__ import annotations

import argparse
import csv
import json
from tempfile import TemporaryDirectory
from math import isclose, isfinite
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString

from japan import DEFAULT, Desktop, Inputs, read_selection, selection_state
from section import MAP_CRS, Catalog, Transect, atlas_band, make_section


def query(path: Path, transect: Transect):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream)}
    numeric = [r for r in rows.values() if r["depth"].strip().lower() not in {"", "nan", "na", "null"}]
    events = gpd.GeoDataFrame(
        numeric,
        geometry=gpd.points_from_xy([float(r["longitude"]) for r in numeric],
                                    [float(r["latitude"]) for r in numeric]),
        crs="EPSG:4326",
    )
    endpoint = gpd.GeoSeries(gpd.points_from_xy([transect.start[0], transect.end[0]],
                                               [transect.start[1], transect.end[1]]),
                             crs="EPSG:4326").to_crs(MAP_CRS)
    centerline = LineString(endpoint.to_list())
    swath = centerline.buffer(transect.width / 2, cap_style="flat")
    metric = events.to_crs(MAP_CRS)
    depths = metric.depth.astype(float)
    inside = metric[metric.covered_by(swath) & depths.between(transect.min_depth, transect.max_depth)]
    return {r.id: (centerline.project(r.geometry), float(r.depth)) for r in inside.itertuples()}, events


def verify_query(inputs, transect):
    rendered = make_section(inputs.catalog, transect)
    independent, geographic = query(inputs.folder / "catalog.csv", transect)
    assert independent.keys() == {p.event.id for p in rendered.events}
    max_distance_error = 0
    for p in rendered.events:
        along, depth = independent[p.event.id]
        assert isclose(p.distance, along, rel_tol=1e-12, abs_tol=1e-10)
        assert p.event.depth == depth
        max_distance_error = max(max_distance_error, abs(p.distance - along))
    return rendered, geographic, max_distance_error


def verify_desktop(inputs, section):
    import tkinter as tk
    from types import SimpleNamespace

    root = tk.Tk()
    try:
        view = Desktop(root, inputs, section, None, False, 1000)
        root.update_idletasks()
        assert view.plate.map_points.keys() == view.plate.section_points.keys()
        # Use an outlying event that is spatially isolated in both views.
        ranked = []
        for item in section.events:
            event = item.event
            model = float(inputs.slab.sample(*event.lonlat))
            if not isfinite(model):
                continue
            a = view.plate.map_points[event.id]
            b = view.plate.section_points[event.id]
            if all(view.plate.pick(p, side=side) == event.id for p, side in ((a, False), (b, True))):
                ranked.append((abs(event.depth - model), event, model))
        _, event, model = max(ranked, key=lambda x: x[0])

        def click(point):
            x = round(point[0] - view.canvas.canvasx(0))
            y = round(point[1] - view.canvas.canvasy(0))
            view.press(SimpleNamespace(x=x, y=y))
            view.release(SimpleNamespace(x=x, y=y))

        base_height = view.plate.image.height
        click(view.plate.map_points[event.id])
        if event.id in inputs.rays:
            assert view.plate.image.height > base_height
        assert view.selected == event.id
        assert view.event_picker.get() == event.id
        offset_label = (f"Event − slab {event.depth - model:+.3f} km (EGM96)" if inputs.slab.shared_zero
                        else f"Nominal event − slab {event.depth - model:+.2f} km")
        assert offset_label in view.status.cget("text")
        view.select(None)
        view.canvas.yview_moveto(0.75)
        click(view.plate.section_points[event.id])
        assert view.selected == event.id

        # Draw the same corridor in reverse with an actual drag and change its controls.
        view.canvas.yview_moveto(0)
        a, b = (view.plate.plan.pixel((x, -y)) for x, y in (section.start, section.end))
        view.press(SimpleNamespace(x=round(b[0]), y=round(b[1])))
        view.motion(SimpleNamespace(x=round(a[0]), y=round(a[1])))
        view.release(SimpleNamespace(x=round(a[0]), y=round(a[1])))
        assert view.section.transect.azimuth != section.transect.azimuth
        for entry, value in zip(view.fields, (60, 0, 200), strict=True):
            entry.delete(0, "end")
            entry.insert(0, str(value))
        view.apply()
        assert (view.section.transect.width, view.section.transect.max_depth) == (60, 200)
        assert all(0 <= p.event.depth <= 200 and abs(p.offset) <= 30 for p in view.section.events)
        assert view.plate.map_points.keys() == view.plate.section_points.keys()
        assert isclose(view.plate.profile.pixel((1, 0))[0] - view.plate.profile.pixel((0, 0))[0],
                       view.plate.profile.pixel((0, 1))[1] - view.plate.profile.pixel((0, 0))[1],
                       rel_tol=1e-12)
        print(f"Desktop click both views: {event.id}, {event.depth:g} km vs slab {model:.2f} km, "
              f"event minus slab {event.depth - model:+.2f} km. Drag and filters passed.")
        reviewed_id = "usp000k0x0"
        if inputs.sources.get("catalog_label") == "USGS ComCat 2011-2025 M4.5+":
            reviewed = Transect((146.00670998983367, 38.510614345442356),
                                (134.9978167343528, 39.10904821034875), 108, 7, 470)
            view.section, _, _ = verify_query(inputs, reviewed)
            assert len(view.section.events) == 797
            view.width = 1150
            view.select(None)
            click(view.plate.map_points[reviewed_id])
            assert view.selected == reviewed_id
            click(view.plate.section_points[reviewed_id])
            assert view.selected == reviewed_id
            click(view.plate.section_points[reviewed_id])
            assert view.selected == "us70006ptd"
            click(view.plate.map_points[reviewed_id])
            assert view.selected == reviewed_id
            restored, selected = read_selection(inputs, selection_state(inputs, view.section, view.selected))
            assert restored.transect == reviewed and selected == reviewed_id
            print("Reviewed 797-event section: first cross-panel click retained usp000k0x0; "
                  "the repeated section click cycled to us70006ptd. Handoff round trip passed.")
    finally:
        root.destroy()


def verify_missing_depth(folder):
    with TemporaryDirectory(dir=folder.parent) as scratch:
        path = Path(scratch) / "depth-controls.csv"
        path.write_text(
            "id,longitude,latitude,time,depth\n"
            "missing,140,38,2020-01-01T00:00:00Z,\n"
            "zero,140,38,2020-01-01T00:00:00Z,0\n"
            "outside,140,39,2020-01-01T00:00:00Z,1\n",
            encoding="utf-8",
        )
        catalog = Catalog.read(path)
        assert catalog.missing_depth == 1
        assert [(e.id, e.depth) for e in atlas_band(catalog)] == [("zero", 0)]
        print("Missing-depth exclusion, zero depth and half-open latitude controls passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--atlas-band", action="store_true", help="Require the exact 231-event atlas regression")
    parser.add_argument("--desktop", action="store_true")
    parser.add_argument("--atlas-catalog", type=Path, help="Independent Japan atlas export")
    args = parser.parse_args()
    inputs = Inputs.read(args.data)
    verify_missing_depth(inputs.folder)
    section, geo, error = verify_query(inputs, DEFAULT)
    reverse = Transect(DEFAULT.end, DEFAULT.start, DEFAULT.width, DEFAULT.min_depth, DEFAULT.max_depth)
    reversed_section, _, reverse_error = verify_query(inputs, reverse)
    reverse_distances = {p.event.id: p.distance for p in reversed_section.events}
    assert all(isclose(p.distance + reverse_distances[p.event.id], section.length, rel_tol=1e-12)
               for p in section.events)
    narrowed, _, narrow_error = verify_query(inputs, Transect(DEFAULT.start, DEFAULT.end, 60, 20, 300))
    print(f"Independent GEOS corridor membership and source depths passed "
          f"({len(section.events)} default, {len(narrowed.events)} narrower). "
          f"Max distance error {max(error, reverse_error, narrow_error):.3g} km.")
    band = atlas_band(inputs.catalog)
    independent = geo[geo.geometry.y.ge(38) & geo.geometry.y.lt(39)]
    assert set(independent.id) == {e.id for e in band}
    atlas = {
        "count": len(band),
        "tohoku_depth_km": next((e.depth for e in band if
                                e.id == inputs.sources.get("tohoku_event")), None),
        "deepest_km": max((e.depth for e in band), default=None),
    }
    print(f"38 <= latitude < 39 degrees N with all depths: {json.dumps(atlas)}")
    if args.desktop:
        verify_desktop(inputs, section)
    if args.atlas_catalog:
        from atlas_reference import query_band
        print("Original Japan atlas:", query_band(args.atlas_catalog))
    elif args.atlas_band:
        assert atlas == {"count": 231, "tohoku_depth_km": 23.74, "deepest_km": 489.2}, atlas


if __name__ == "__main__":
    main()
