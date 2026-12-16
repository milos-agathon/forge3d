"""Time the terrain render of the C01 normal-map test at several sizes."""
import sys, time, tempfile
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "tests")
import numpy as np
from PIL import Image
import forge3d as f3d
from test_c01_review_gpu import _scene

out = Path(tempfile.mkdtemp())
normal_png = out / "n.png"
Image.fromarray(np.full((2, 2, 3), 128, np.uint8)).save(normal_png)

def run(tag, width, height, dem=64, aovs=("normal",), normal_map=True, presentation="physical"):
    grid, base = _scene()
    base = replace(base, camera=replace(base.camera, distance=110, elevation_deg=35),
        lighting=replace(base.lighting, sun_direction=(0, .6, .8),
            settings={"cli_params": {"camera_mode": "mesh:zup:north"},
                      "renderer_config": {"shadows": {"enabled": False}},
                      "height_ao": {"enabled": False}, "sun_visibility": {"enabled": False},
                      "fog": {"density": 0}, "pom": False}),
        output=replace(base.output, width=width, height=height, aovs=aovs))
    texture = (f3d.MaterialTexture(str(normal_png), (16, 16), "linear", "normal",
                                   normal_convention="opengl") if normal_map else None)
    layer = (f3d.TerrainMaterialLayer("ground", (150, 150, 150), normal=texture, roughness=1)
             if texture else f3d.TerrainMaterialLayer("ground", (150, 150, 150), roughness=1))
    material = f3d.TerrainMaterialRecipe((layer,), presentation=presentation)
    grid = f3d.MaterialGrid("EPSG:32632", (500000, 4600000), (64 / dem, 64 / dem), "m", "m")
    recipe = material.bind(replace(base, terrain=replace(base.terrain,
                                                         data=np.zeros((dem, dem), np.float32))), grid)
    scene = f3d.MapScene(recipe=replace(recipe, map_furniture=None))
    print(f"PROBE BEGIN {tag}", file=sys.stderr, flush=True)
    start = time.perf_counter()
    scene.render(out / f"{tag}.png")
    print(f"PROBE END {tag} {time.perf_counter() - start:.2f}s", file=sys.stderr, flush=True)

run("warm", 128, 128)
for size in (32, 64, 128, 256):
    run(f"size{size}", size, size)
run("noaov128", 128, 128, aovs=())
run("nonormalmap128", 128, 128, normal_map=False)
for dem in (16, 256):
    run(f"dem{dem}", 128, 128, dem=dem)
run("again128", 128, 128)
