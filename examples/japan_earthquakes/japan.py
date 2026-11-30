"""Open the native Japan earthquake viewer or export its current plate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import forge3d

from plate import land_rings, render_plate
from section import Catalog, SlabGrid, Transect, UNPROJECT, make_section, read_rays

DEFAULT = Transect((146.2, 38.5), (134.0, 38.5), 120, 0, 520)
DEFAULT_DATA = Path(__file__).with_name("data")
if getattr(sys, "frozen", False):
    DEFAULT_DATA = Path(sys.executable).resolve().parent / "data"


@dataclass
class Inputs:
    folder: Path
    catalog: Catalog
    land: list
    slab: SlabGrid
    rays: dict
    sources: dict
    versions: dict

    @classmethod
    def read(cls, folder):
        sources = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
        if sources.get("catalog_depth_reference") not in {"wgs84-geoid", "mean-sea-level"}:
            raise ValueError("Document a geoid or mean-sea-level catalog depth reference in sources.json")
        catalog = Catalog.read(folder / "catalog.csv")
        filenames = ["sources.json", "catalog.csv", "land.geojson", "slab.npz"]
        rays = {}
        if sources.get("picks_source"):
            filenames.append("rays.json")
            rays = read_rays(folder / "rays.json", catalog)
        versions = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in filenames}
        return cls(folder, catalog, land_rings(folder / "land.geojson"),
                   SlabGrid.from_dataset(folder, sources), rays, sources, versions)

    @property
    def attribution(self):
        return f"{self.sources['catalog_label']}   ·   {self.catalog.missing_depth:,} missing depths excluded"

    def draw(self, section, *, width, selected, overview, interactive=False):
        return render_plate(section, self.land, self.slab, width=width, selected=selected,
                            rays=self.rays, source=self.attribution, overview=overview, interactive=interactive)


def export(path, inputs, section, selected, *, width, overview):
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Choose a filename ending in .png")
    adapter = forge3d.device_probe()
    if adapter["status"] != "ok" or adapter.get("software_fallback"):
        raise RuntimeError(f"Physical Forge3D GPU is unavailable: {adapter}")
    plate = inputs.draw(section, width=width, selected=selected, overview=overview)
    plate.image.convert("RGB").save(path, format="PNG", dpi=(300, 300))
    program = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(Path(__file__).resolve())]
    command = [
        *program, "render", str(path.resolve()),
        "--data", str(inputs.folder.resolve()), "--pixels", str(width),
        "--start", *map(str, section.transect.start), "--end", *map(str, section.transect.end),
        "--width", str(section.transect.width),
        "--depth", str(section.transect.min_depth), str(section.transect.max_depth),
    ]
    if selected:
        command.extend(("--event", selected))
    else:
        command.append("--no-event")
    if overview:
        command.append("--overview")
    event_ids = sorted(plate.section_points)
    selected_details = None
    if selected:
        event = next(item.event for item in section.events if item.event.id == selected)
        modeled = float(inputs.slab.sample(*event.lonlat))
        selected_details = {
            "id": event.id,
            "longitude": event.longitude,
            "latitude": event.latitude,
            "origin_time": event.time.isoformat(),
            "catalog_depth_km": event.depth,
            "slab_model": inputs.sources["slab_source"],
            "offset_reference": "EGM96" if inputs.slab.shared_zero else "Nominal shared zero",
            "slab_depth_km": modeled if isfinite(modeled) else None,
            "event_minus_slab_km": event.depth - modeled if isfinite(modeled) else None,
        }
        ray = inputs.rays.get(selected)
        if ray:
            selected_details["arrival"] = {
                "phase": ray.phase,
                "station": ray.station,
                "velocity_model": ray.model,
                "predicted": ray.predicted.isoformat(),
                "observed": ray.observed.isoformat(),
                "observed_minus_predicted_s": ray.residual,
            }
    receipt = {
        "command": command,
        "inputs": inputs.sources,
        "input_sha256": inputs.versions,
        "forge3d_version": forge3d.__version__,
        "adapter": adapter,
        "renderer": "Forge3D VectorScene OIT points and analytic strokes",
        "png_size": plate.image.size,
        "png_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dpi": 300,
        "transect": asdict(section.transect),
        "vertical_exaggeration": 1,
        "selected_event": selected_details,
        "event_count": len(event_ids),
        "event_ids_sha256": hashlib.sha256("\n".join(event_ids).encode()).hexdigest(),
        "missing_depth_count": inputs.catalog.missing_depth,
    }
    path.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    return receipt


def membership_hash(section):
    ids = sorted(row.event.id for row in section.events)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def selection_state(inputs, section, selected):
    t = section.transect
    return {"schema": "forge3d.japan-section/1", "catalog_sha256": inputs.versions["catalog.csv"],
            "a_xz_km": [section.start[0], -section.start[1]],
            "b_xz_km": [section.end[0], -section.end[1]],
            "endpoints_lonlat": [t.start, t.end], "width_km": t.width,
            "depth_km": [t.min_depth, t.max_depth], "event_id": selected,
            "members_sha256": membership_hash(section)}


def read_selection(inputs, state):
    if state["schema"] != "forge3d.japan-section/1" or state["catalog_sha256"] != inputs.versions["catalog.csv"]:
        raise ValueError("The selection requires a matching Japan catalog and handoff format")
    endpoints = state.get("endpoints_lonlat") or [
        UNPROJECT.transform(x, -z, errcheck=True) for x, z in (state["a_xz_km"], state["b_xz_km"])]
    section = make_section(inputs.catalog, Transect(*map(tuple, endpoints), state["width_km"], *state["depth_km"]))
    selected = state["event_id"]
    if membership_hash(section) != state["members_sha256"]:
        raise ValueError("The received section differs in catalog membership")
    if selected is not None and not any(row.event.id == selected for row in section.events):
        raise ValueError(f"Selected event {selected} lies outside the received section")
    return section, selected


class Desktop:
    def __init__(self, root, inputs, section, selected, overview, width):
        import tkinter as tk
        from tkinter import ttk
        from PIL import ImageTk

        self.root, self.inputs, self.section = root, inputs, section
        self.selected, self.width, self.overview = selected, width, tk.BooleanVar(value=overview)
        self.drag = None
        self.last_pick = None
        self.photo_type = ImageTk.PhotoImage
        root.title("Earthquakes beneath Japan · Forge3D")
        root.geometry(f"{width + 34}x{min(960, root.winfo_screenheight() - 100)}")
        controls = ttk.Frame(root, padding=(12, 10))
        controls.pack(fill="x")
        row = ttk.Frame(controls)
        row.pack(fill="x")
        self.fields = []
        for label, value in zip(("Width (km)", "Min depth (km)", "Max depth (km)"),
                                (section.transect.width, section.transect.min_depth, section.transect.max_depth),
                                strict=True):
            ttk.Label(row, text=label).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(row, width=8)
            entry.insert(0, str(value))
            entry.pack(side="left", padx=(0, 12))
            entry.bind("<Return>", lambda _: self.apply())
            self.fields.append(entry)
        ttk.Button(row, text="Apply", command=self.apply).pack(side="left", padx=(0, 8))
        ttk.Button(row, text="All depths", command=self.all_depths).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(row, text="Japan overview", variable=self.overview,
                        command=self.redraw).pack(side="left")
        ttk.Button(row, text="Export PNG…", command=self.save).pack(side="right")
        self.viewer = inputs.folder.parent.parent / "japan_earthquakes_3d.exe"
        if self.viewer.is_file():
            ttk.Button(row, text="Open in 3D", command=self.open_native).pack(side="right", padx=8)

        row = ttk.Frame(controls)
        row.pack(fill="x", pady=(7, 0))
        ttk.Label(row, text="Drag A → B on the map. Click a point in either view.").pack(side="left")
        self.event_picker = ttk.Combobox(row, state="readonly", width=30)
        self.event_picker.pack(side="right")
        self.event_picker.bind("<<ComboboxSelected>>", lambda _: self.select(self.event_picker.get()))
        ttk.Label(row, text="Catalog ID").pack(side="right", padx=8)
        self.status = ttk.Label(controls, wraplength=width - 5)
        self.status.pack(anchor="w", pady=(5, 0))

        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, highlightthickness=0, bg="#f6f3ea")
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-int(e.delta / 120), "units"))
        self.canvas.bind("<Button-4>", lambda _: self.canvas.yview_scroll(-3, "units"))
        self.canvas.bind("<Button-5>", lambda _: self.canvas.yview_scroll(3, "units"))
        self.redraw()

    def redraw(self):
        self.last_pick = None
        self.plate = self.inputs.draw(self.section, width=self.width, selected=self.selected,
                                      overview=self.overview.get(), interactive=True)
        self.preview = self.photo_type(self.plate.image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.preview, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, *self.plate.image.size))
        self.event_picker.configure(values=tuple(sorted(self.plate.map_points)))
        self.event_picker.set(self.selected or "")
        if self.selected:
            event = next(item.event for item in self.section.events if item.event.id == self.selected)
            model = float(self.inputs.slab.sample(*event.lonlat))
            if isfinite(model) and self.inputs.slab.shared_zero:
                slab = f"Hirose {model:.3f} km   ·   Event − slab {event.depth - model:+.3f} km (EGM96)"
            elif isfinite(model):
                slab = f"Slab {model:.2f} km   ·   Nominal event − slab {event.depth - model:+.2f} km (slab datum unverified)"
            else:
                slab = "Slab depth unavailable at this epicenter"
            phase = "   ·   Station ray below section" if event.id in self.inputs.rays else "   ·   No held-out pick for this event"
            self.status.configure(text=f"{event.id}   ·   Depth {event.depth:g} km   ·   {slab}{phase}")
        else:
            self.status.configure(text=f"{len(self.section.events):,} matching events   ·   "
                                       f"{self.inputs.catalog.missing_depth:,} missing depths excluded")

    def select(self, event_id):
        self.selected = event_id
        self.redraw()

    def open_native(self):
        folder = self.viewer.parent
        try:
            subprocess.Popen([str(self.viewer), str(folder / "native-scene.json"), "--selection-json",
                              json.dumps(selection_state(self.inputs, self.section, self.selected))], cwd=folder)
        except OSError as exc:
            self.status.configure(text=f"Could not open the native viewer: {exc}")

    def apply(self, start=None, end=None):
        old = self.section.transect
        try:
            updated = Transect(start or old.start, end or old.end, *(float(field.get()) for field in self.fields))
            self.section = make_section(self.inputs.catalog, updated)
        except ValueError as exc:
            self.status.configure(text=str(exc))
            return
        if not any(item.event.id == self.selected for item in self.section.events):
            self.selected = None
        self.redraw()

    def all_depths(self):
        events = self.inputs.catalog.events
        for field, value in zip(self.fields[1:],
                                (min(e.depth for e in events), max(e.depth for e in events)), strict=True):
            field.delete(0, "end")
            field.insert(0, str(value))
        self.apply()

    def position(self, event):
        return self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)

    def press(self, event):
        point = self.position(event)
        self.drag = point if self.plate.plan.contains(point) else None

    def motion(self, event):
        if self.drag is not None:
            self.canvas.delete("drag")
            self.canvas.create_line(*self.drag, *self.position(event), fill="#a64928",
                                    width=2, arrow="last", tags="drag")

    def release(self, event):
        from math import dist

        point = self.position(event)
        start, self.drag = self.drag, None
        self.canvas.delete("drag")
        if start and dist(start, point) > self.plate.point_radius:
            self.last_pick = None
            if self.plate.plan.contains(point):
                self.apply(self.plate.lonlat(start), self.plate.lonlat(point))
            return
        side = self.plate.profile.contains(point)
        if side or self.plate.plan.contains(point):
            click = (side, point)
            key = self.plate.pick(point, side=side, selected=self.selected, cycle=self.last_pick == click)
            if key:
                self.select(key)
                self.last_pick = click
                return
        self.last_pick = None

    def save(self):
        from tkinter import filedialog, messagebox

        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                          filetypes=[("PNG image", "*.png")],
                                          initialfile="japan-earthquakes.png")
        if path:
            try:
                export(path, self.inputs, self.section, self.selected, width=2400,
                       overview=self.overview.get())
            except (OSError, RuntimeError, ValueError) as exc:
                messagebox.showerror("PNG export failed", str(exc), parent=self.root)
            else:
                self.status.configure(text=f"Saved PNG and render receipt to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("view", "render"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--start", type=float, nargs=2, default=DEFAULT.start, metavar=("LON", "LAT"))
    parser.add_argument("--end", type=float, nargs=2, default=DEFAULT.end, metavar=("LON", "LAT"))
    parser.add_argument("--width", type=float, default=DEFAULT.width, help="Full transect width in km")
    parser.add_argument("--depth", type=float, nargs=2, default=(DEFAULT.min_depth, DEFAULT.max_depth),
                        metavar=("MIN", "MAX"))
    parser.add_argument("--pixels", type=int, help="Plate width in pixels")
    parser.add_argument("--event", help="Select this exact catalog ID on launch")
    parser.add_argument("--no-event", action="store_true", help="Leave the event selection empty")
    parser.add_argument("--selection-json", help="Section handoff from the native viewer")
    parser.add_argument("--overview", action="store_true", help="Show the wider Japan map")
    args = parser.parse_args()
    if (args.mode == "render") != (args.output is not None):
        parser.error("render requires a PNG output path")
    try:
        inputs = Inputs.read(args.data)
        if args.selection_json is not None:
            section, selected = read_selection(inputs, json.loads(args.selection_json))
        else:
            section = make_section(inputs.catalog, Transect(tuple(args.start), tuple(args.end), args.width, *args.depth))
            selected = None if args.no_event else args.event or inputs.sources.get("featured_event")
        if selected and not any(item.event.id == selected for item in section.events):
            if args.event:
                parser.error(f"Event {args.event!r} is outside the current selection")
            selected = None
        if args.mode == "render":
            print(json.dumps(export(args.output, inputs, section, selected,
                                    width=args.pixels or 2400, overview=args.overview), indent=2))
        else:
            import tkinter as tk

            root = tk.Tk()
            Desktop(root, inputs, section, selected, args.overview,
                    args.pixels or min(1050, root.winfo_screenwidth() - 60))
            root.mainloop()
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
