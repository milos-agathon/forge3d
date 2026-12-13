"""C06 composition of actual C07/CHRONOS frames; no observation-time rules."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any
from collections.abc import Sequence

from .chronos import render_flythrough
from .map_scene import MapScene
from .publication import _distinct_ids, _identity, publication_output_support


@dataclass(frozen=True)
class _NativeFrame:
    path: Path
    scene_id: str
    binding: dict[str, Any]


@dataclass(frozen=True)
class _Flyover:
    destination: Path
    base_seed: int

    def execute(self, scenes: Sequence[MapScene], directory: Path, cache: str | Path | None) -> list[_NativeFrame]:
        """Bind each page to the native frame executed for that exact scene."""
        before = [_identity(scene.to_dict()) for scene in scenes]
        manifest = render_flythrough(scenes, base_seed=self.base_seed, samples=1,
                                     out_dir=directory, cache=cache)
        digest = hashlib.sha256((directory / "flythrough_manifest.json").read_bytes()).hexdigest()
        frames = []
        for scene, scene_id, record in zip(scenes, before, manifest.frames, strict=True):
            if _identity(scene.to_dict()) != scene_id:
                raise ValueError("Publication scene changed while its CHRONOS frame was rendered")
            binding = {"frame_index": record["frame_index"], "camera_hash": record["camera_hash"],
                       "scene_hash": record["scene_hash"], "native_pixel_hash": record["pixel_hash"],
                       "manifest_sha256": digest, "manifest": "native/flythrough_manifest.json"}
            frames.append(_NativeFrame(directory / record["image"], scene_id, binding))
        return frames


def _render_publication_flyover(recipe, frames, directory, *, layout, base_seed, cache):
    frames = tuple(frames)
    _distinct_ids([f.page_id for f in frames])
    if recipe.camera_mode != "flat-perspective":
        raise ValueError("Publication flyovers currently require flat-perspective mode")
    if any(f.bounds != frames[0].bounds for f in frames):
        raise ValueError("Publication flyover frames must share one registered terrain extent")
    output = Path(directory)
    # Keep frame manifests unambiguous and never leave old movie frames behind.
    if output.exists() and any(output.iterdir()):
        raise ValueError("Publication flyovers require a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    current = replace(recipe, config=layout.config, layout=None)
    # Stage the entire delivery; no complete publication manifest is installed
    # when a native frame or composition fails.
    with tempfile.TemporaryDirectory(prefix=".flyover-", dir=output.parent) as staging:
        stage = Path(staging)
        pages = current._render_layout_series(
            frames, stage / "frames", cache=cache, insets=tuple(layout.insets), selection=None,
            flyover=_Flyover(output / "frames", base_seed),
        )
        bookends = []
        (stage / "bookends").mkdir()
        for name, endpoint in (("title", pages[0]), ("end", pages[-1])):
            # Exact full-frame copies: matching furniture and native map pixels
            # are inherited from the first/last executed flythrough frame.
            shutil.copyfile(stage / "frames" / f"{endpoint['page_id']}.png", stage / "bookends" / f"{name}.png")
            receipt = {**endpoint, "page_id": name, "source_page_id": endpoint["page_id"],
                       "output": {**endpoint["output"], "path": str(output / "bookends" / f"{name}.png")}}
            (stage / "bookends" / f"{name}.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8")
            bookends.append(receipt)
        native = pages[0]["flyover"]
        result = {"source": pages[0]["source"], "chronos_manifest_sha256": native["manifest_sha256"],
                  "chronos_manifest": native["manifest"], "frames": pages, "bookends": bookends,
                  "output_support": publication_output_support()["publication_png"],
                  "sequence": "Explicit camera frames; no camera or observation interpolation in publication",
                  "encoding": "PNG sequence; movie encoding is outside this route"}
        (stage / "publication-flyover.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        # Destination was required to be empty. Keep the completion receipt last.
        for name in ("native", "frames", "bookends", "publication-flyover.json"):
            (stage / name).replace(output / name)
    return result
