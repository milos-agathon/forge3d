"""Time one cold-AO, warm-pipeline terrain relight sequence per process.

Run with each rebuilt wheel on PYTHONPATH, using a fresh output directory.
Keep the reference from the first run and use --compare for subsequent runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from benchmark_terrain_upload import (
    f3d, native, heightmap, make_terrain_params_config, relight_fixture,
)


def outputs(frame, aov):
    return dict(beauty=frame.to_numpy(), albedo=aov.albedo(),
                normal=aov.normal(), depth=aov.depth())


def run(output, kind, compare):
    renderer, material, ibl, settings = relight_fixture(output)
    heights = heightmap(3000, kind)
    assert heights.flags.c_contiguous
    def params(weight, elevation):
        config = dict(settings, ao_weight=weight, light_elevation_deg=float(elevation))
        return f3d.TerrainRenderParams(make_terrain_params_config(**config))

    angles = np.linspace(5.0, 60.0, 25)
    sequence = [params(0.7, angle) for angle in angles]
    outputs(*renderer.render_with_aov(material, ibl, params(0.0, 38.0),
                                      heightmap(32, "smooth"), cache=None))
    warm = json.loads(native.render_execution_report())
    assert "terrain.coarse_ao" not in warm["allocations"]["by_label"]
    frames, timings, reports = [], [], []
    cpu_start = time.process_time()
    print(f"Warm-up complete on {warm['adapter']}. Timing {kind}.", flush=True)
    start = time.perf_counter()
    for config in sequence:
        before = time.perf_counter()
        frame, aov = renderer.render_with_aov(material, ibl, config, heights, cache=None)
        rendered = time.perf_counter()
        arrays = outputs(frame, aov)
        end = time.perf_counter()
        frames.append(arrays)
        timings.append((rendered - before, end - rendered))
        reports.append(native.render_execution_report())
        del frame, aov
    elapsed = end - start
    cpu_s = time.process_time() - cpu_start
    peak = native.global_memory_metrics()
    rows = []
    for i, (arrays, (render_s, read_s), raw) in enumerate(zip(frames, timings, reports)):
        report = json.loads(raw)
        desc = {}
        for name, array in arrays.items():
            file = f"{kind}-{i:02d}-{name}.npy"
            if compare is None:
                np.save(output / file, array)
            else:
                reference = np.load(compare / file, mmap_mode="r")
                if (reference.shape != array.shape or reference.dtype != array.dtype
                        or not np.array_equal(reference.view(np.uint8), array.view(np.uint8))):
                    raise AssertionError(f"Output differs from pinned baseline: {file}")
            desc[name] = dict(shape=array.shape, dtype=str(array.dtype),
                              sha256=hashlib.sha256(array.tobytes()).hexdigest())
        rows.append(dict(elevation=float(angles[i]), render_s=render_s, readback_s=read_s,
                         outputs=desc, passes=report["passes"], allocations=report["allocations"]))
    assert len({r["outputs"]["beauty"]["sha256"] for r in rows}) == len(angles)
    assert all(r["passes"] for r in rows)
    Image.fromarray(frames[-1]["beauty"]).save(output / f"{kind}-60deg.png")
    # Each miss creates and uploads a tracked R32Float texture before retiring
    # the previous one. The per-render simultaneous peak distinguishes a
    # replacement (two textures) from a hit (one live texture).
    ao_peaks = [r["allocations"]["by_label"]["terrain.coarse_ao"] for r in rows]
    assert ao_peaks[0] == heights.nbytes
    assert set(ao_peaks) <= {heights.nbytes, 2 * heights.nbytes}
    builds = 1 + ao_peaks[1:].count(2 * heights.nbytes)
    assert peak["budget_policy"] == "enforce" and peak["peak_host_visible_bytes"] <= peak["limit_bytes"]
    result = dict(kind=kind, sequence_s=elapsed, process_cpu_s=cpu_s, adapter=report["adapter"],
                  ao_builds=builds, ao_uploads=builds,
                  memory=peak, version=f3d.__version__, module=native.__file__,
                  module_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  height_sha256=hashlib.sha256(heights.tobytes()).hexdigest(),
                  settings={k: str(v) for k, v in settings.items()},
                  ao_weight=0.7, angles=angles.tolist(), frames=rows)
    (output / f"{kind}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{kind}: {elapsed:.3f} s, {len(rows)} distinct beauty images, {peak}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--kind", choices=("random", "smooth"), required=True)
    args = parser.parse_args()
    run(args.output, args.kind, args.compare)
