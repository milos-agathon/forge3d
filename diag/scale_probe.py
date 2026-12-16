"""Pipeline reuse, forced watchdog kills, detection and recovery."""
import sys, time, tempfile
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "tests")
import numpy as np
from PIL import Image
import forge3d as f3d
from forge3d import map_scene as ms
from test_c01_review_gpu import _scene

out = Path(tempfile.mkdtemp())

def say(*parts):
    print(*parts, file=sys.stderr, flush=True)

def run(tag, size=128, aovs=("normal",)):
    grid, base = _scene()
    base = replace(base, camera=replace(base.camera, distance=110, elevation_deg=35),
        lighting=replace(base.lighting, sun_direction=(0, .6, .8),
            settings={"cli_params": {"camera_mode": "mesh:zup:north"},
                      "renderer_config": {"shadows": {"enabled": False}},
                      "height_ao": {"enabled": False}, "sun_visibility": {"enabled": False},
                      "fog": {"density": 0}, "pom": False}),
        output=replace(base.output, width=size, height=size, aovs=aovs))
    layer = f3d.TerrainMaterialLayer("ground", (150, 150, 150), roughness=1)
    recipe = f3d.TerrainMaterialRecipe((layer,), presentation="physical").bind(base, grid)
    scene = f3d.MapScene(recipe=replace(recipe, map_furniture=None))
    say(f"PROBE BEGIN {tag}")
    start = time.perf_counter()
    try:
        scene.render(out / f"{tag}.png")
    except Exception as error:
        say(f"PROBE RAISED {tag} after {time.perf_counter() - start:.2f}s: {type(error).__name__}: {error}")
        return
    pixels = np.asarray(Image.open(out / f"{tag}.png")).astype(float)
    say(f"PROBE END {tag} {time.perf_counter() - start:.2f}s mean={pixels[..., :3].mean():.3f}")

run("warm")
with ms._shared_terrain_render_context():
    for index in range(3):
        run(f"shared{index}")
from forge3d import _forge3d as native
for attempt in range(2):
    say(f"PROBE HANG {attempt}")
    native._diag_hang_gpu(2_000_000_000)
    time.sleep(14)
for index in range(3):
    run(f"after{index}")
say("degradations", [d for d in f3d.native_degradations() if d.get("kind") in ("device_lost", "device_recovered")]
    if hasattr(f3d, "native_degradations") else "n/a")
