"""Interactive command loop utilities for terrain viewer examples.

This module provides reusable components for building interactive
terminal-based viewer control interfaces.
"""

from __future__ import annotations

from collections.abc import Callable
import shlex
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ._license import LicenseError
from .viewer import ViewerError, _wait_for_snapshot
from .viewer_ipc import send_ipc


# Common key mapping for terrain parameters
TERRAIN_KEY_MAP = {
    "phi": "phi",
    "theta": "theta",
    "radius": "radius",
    "fov": "fov",
    "sun_az": "sun_azimuth",
    "sun_azimuth": "sun_azimuth",
    "sun_el": "sun_elevation",
    "sun_elevation": "sun_elevation",
    "intensity": "sun_intensity",
    "sun_intensity": "sun_intensity",
    "ambient": "ambient",
    "zscale": "zscale",
    "z_scale": "zscale",
    "shadow": "shadow",
    "bg": "background",
    "background": "background",
    "water": "water_level",
    "water_level": "water_level",
    "water_color": "water_color",
}


def _tokens(args: str) -> shlex.shlex:
    """Preserve Windows paths and # in file names. Double quotes group words."""
    lexer = shlex.shlex(args, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = lexer.escape = ""
    lexer.quotes = '"'
    return lexer


def parse_set_command(args: str, key_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Parse terrain settings such as phi=45 and background=0.2,0.3,0.5."""
    keys = TERRAIN_KEY_MAP if key_map is None else key_map
    params: dict[str, Any] = {"cmd": "set_terrain"}
    for pair in _tokens(args):
        key, sep, value = pair.partition("=")
        if not sep:
            continue
        key = key.strip().lower()
        field = keys.get(key, key)
        if "," in value:
            params[field] = [float(channel) for channel in value.split(",")]
        else:
            try:
                params[field] = float(value)
            except ValueError:
                params[field] = value.strip()
    return params


def _snapshot_args(args: str) -> tuple[Path, list[str]]:
    path, *options = _tokens(args)
    return Path(path).resolve(), options


def _capture(sock: socket.socket, path: Path, size: tuple[int, int] | None) -> None:
    command: dict[str, Any] = {"cmd": "snapshot", "path": str(path)}
    if size is not None:
        if min(size) <= 0:
            raise ValueError("The snapshot needs a positive width and height.")
        command["width"], command["height"] = size
    previous = path.stat().st_mtime_ns if path.exists() else None
    response = send_ipc(sock, command)
    if not response.get("ok"):
        raise ViewerError(response.get("error", "Snapshot failed"))
    _wait_for_snapshot(path, timeout=10.0, previous_mtime_ns=previous)


def handle_map_plate_command(
    sock: socket.socket,
    args: str,
    dem_info: dict[str, Any] | None = None,
) -> bool:
    """Export a titled perspective view. Source DEM metadata cannot locate its pixels."""
    from ._map_scene_render import _text_outline_metrics
    from ._png import load_png_rgba
    from .map_plate import MapPlate, MapPlateConfig

    if not args.strip():
        print('Usage: map_plate <output.png> [title="..."] [width=1600] [height=1200]')
        return True

    try:
        output, options = _snapshot_args(args)
        settings = {"title": "3D Terrain Map", "width": "1600", "height": "1200"}
        for option in options:
            key, sep, value = option.partition("=")
            if not sep or key not in settings:
                raise ValueError(f"Unknown map_plate option {option!r}")
            settings[key] = value

        title = settings["title"].strip()
        width, height = int(settings["width"]), int(settings["height"])
        tw, th, _ = _text_outline_metrics(title, 28)
        if tw > width - 40:
            raise ValueError("Use a shorter title or a wider plate.")
        top = max(70, th + 48) if title else 20
        plate = MapPlate(MapPlateConfig(
            width=width, height=height, margin=(top, 20, 20, 20),
            background=(245, 245, 245, 255),
        ))
        if title:
            plate.add_title(title, font_size=28)
        region = plate.config._map_region
        if region.width <= 0 or region.height <= 0:
            raise ValueError("The plate is too small for the title and margins.")

        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            snapshot = Path(tmp) / "view.png"
            print(f"Capturing {region.width}x{region.height} snapshot...")
            _capture(sock, snapshot, (region.width, region.height))
            pixels = load_png_rgba(snapshot)
            if pixels.shape[:2] != (region.height, region.width):
                raise ValueError("The viewer returned a different snapshot size.")
            plate.set_map_region(pixels, bbox=None)
            ready = Path(tmp) / "plate.png"
            plate.export_png(ready)
            ready.replace(output)
        print(f"Saved: {output}")
        print("Omitted legend, scale and north arrow. The view lacks a colour key and ground coordinates.")
    except (ValueError, OSError, ViewerError) as exc:
        print(f"Map plate failed: {exc}")
    return True


def handle_snapshot_command(
    sock: socket.socket,
    args: str,
    post_snapshot_callback: Callable[[Path], None] | None = None,
) -> bool:
    """Save a snapshot, then call back once the viewer has written the file."""
    try:
        path, dimensions = _snapshot_args(args)
        if len(dimensions) == 1:
            dimensions = dimensions[0].lower().split("x")
        size = None
        if dimensions:
            width, height = dimensions
            size = int(width), int(height)
        _capture(sock, path, size)
    except ValueError:
        print("Usage: snap <path> [<width>x<height>]")
    except (OSError, ViewerError) as exc:
        print(f"Snapshot failed: {exc}")
    else:
        print(f"Saved: {path}")
        if post_snapshot_callback:
            post_snapshot_callback(path)
    return True


def _send(sock: socket.socket, command: dict[str, Any]) -> None:
    response = send_ipc(sock, command)
    if not response.get("ok"):
        print(f"Error: {response.get('error')}")


def handle_pbr_command(sock: socket.socket, args: str) -> bool:
    """Toggle physically based rendering or update its settings."""
    params: dict[str, Any] = {"cmd": "set_terrain_pbr"}
    toggles = {"on": True, "true": True, "1": True, "off": False, "false": False, "0": False}
    if args.lower() in toggles:
        params["enabled"] = toggles[args.lower()]
    else:
        aliases = {"ibl": "ibl_intensity", "normal": "normal_strength", "shadow_res": "shadow_map_res",
                   "shadows": "shadow_technique", "hdr": "hdr_path"}
        for pair in _tokens(args):
            key, sep, value = pair.partition("=")
            if not sep:
                continue
            key = aliases.get(key.lower(), key.lower())
            if key in {"exposure", "ibl_intensity", "normal_strength"}:
                params[key] = float(value)
            elif key in {"msaa", "shadow_map_res"}:
                params[key] = int(value)
            elif key == "shadow_technique":
                params[key] = value
            elif key == "hdr_path":
                params[key] = str(Path(value).resolve())
    _send(sock, params)
    return True


def print_terrain_help(title: str = "TERRAIN VIEWER") -> None:
    """Show terminal commands with examples that can be copied directly."""
    print(f"""
{title}
  snap view.png 1600x1200                 Save a screenshot
  map_plate page.png title="My view"      Add a title (Pro)
  set phi=45 theta=60 radius=2000 fov=55
  set sun_az=135 sun_el=45 intensity=1.5 ambient=0.3
  set zscale=2.0 shadow=0.5 background=0.2,0.3,0.5
  set water=1500 water_color=0.1,0.3,0.5
  pbr on    pbr off    pbr shadows=pcss exposure=1.5 ibl=2.0
  params    quit
""")


def run_interactive_loop(
    sock: socket.socket,
    process: subprocess.Popen[Any],
    title: str = "TERRAIN VIEWER",
    extra_commands: dict[str, Callable[[socket.socket, str], bool]] | None = None,
    post_snapshot_callback: Callable[[Path], None] | None = None,
    dem_info: dict[str, Any] | None = None,
) -> None:
    """Run the terrain viewer terminal until the window closes or the user quits."""
    print_terrain_help(title)
    while process.poll() is None:
        try:
            parts = input("> ").strip().split(maxsplit=1)
            if not parts:
                continue
            name = parts[0].lower()
            args = parts[1] if len(parts) == 2 else ""
            if name in {"quit", "exit", "q"}:
                send_ipc(sock, {"cmd": "close"})
                break
            if extra_commands and name in extra_commands:
                extra_commands[name](sock, args)
            elif name == "snap":
                handle_snapshot_command(sock, args, post_snapshot_callback)
            elif name == "map_plate":
                handle_map_plate_command(sock, args, dem_info)
            elif name == "params":
                send_ipc(sock, {"cmd": "get_terrain_params"})
            elif name == "pbr":
                handle_pbr_command(sock, args)
            elif name == "set":
                if args:
                    _send(sock, parse_set_command(args))
                else:
                    print("Usage: set key=value [key=value ...]")
            elif name in {"cam", "sun"}:
                fields: tuple[str, ...]
                if name == "cam":
                    command, fields = "set_terrain_camera", ("phi_deg", "theta_deg", "radius", "fov_deg")
                else:
                    command, fields = "set_terrain_sun", ("azimuth_deg", "elevation_deg", "intensity")
                values = [float(v) for v in args.split()]
                if len(values) != len(fields):
                    raise ValueError(f"Usage: {name} {' '.join(fields)}")
                send_ipc(sock, {"cmd": command, **dict(zip(fields, values, strict=True))})
            else:
                print("Unknown command. Try set, params, snap, map_plate, pbr or quit.")
        except (KeyboardInterrupt, EOFError):
            break
        except (ValueError, LicenseError) as exc:
            print(exc)
