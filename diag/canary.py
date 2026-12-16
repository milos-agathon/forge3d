"""Find the test after which GPU compute starts returning wrong results.

Before the session and after every test, run the analytic vector-coverage
renderer on the three torture cases that failed with
``vector_coverage_bin_dispatch_mismatch``. Compare with the session-start
baseline and print a CANARY line whenever the state changes, with the
native degradation records and the device report at that moment.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

CASES = ("fold_180_round", "self_intersecting_star_nonzero", "thin_sliver_0_1px")
OUT = open("canary.jsonl", "a", encoding="utf-8")
STATE = {"baseline": None, "ok": True, "flips": 0}


def _cases():
    sheet = json.loads((Path("tests/data/vector_torture/cases.json")).read_text(encoding="utf-8"))
    return [c for c in sheet["cases"] if c["name"] in CASES]


def _probe():
    import forge3d as f3d
    out = {}
    for case in _cases():
        scene = json.dumps({"width": case["width"], "height": case["height"], "layers": case["layers"]},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
        try:
            result = f3d.vector_render_analytic_py(scene, include_coverage=True, include_records=False,
                                                   certificate=False)
            report = result["report"]
            cov = np.asarray(result["coverage"], dtype=np.float32)
            out[case["name"]] = {
                "match": report["written_memberships"] == report["measured_memberships"],
                "sum": round(float(cov.sum()), 3),
                "sha": hashlib.sha256(cov.tobytes()).hexdigest()[:16],
            }
        except Exception as exc:  # noqa: BLE001 - the probe records, never fails
            out[case["name"]] = {"error": str(exc)[:160]}
    return out


def _generic():
    import forge3d as f3d
    try:
        r = f3d._forge3d.determinism_probe()
        return {"compute": r["probe_sha256"][:16], "raster": r["raster_sha256"][:16]}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:160]}


def _context():
    import forge3d as f3d
    ctx = {"generic": _generic(), "generic_baseline": STATE.get("generic")}
    try:
        import forge3d.mem as mem
        m = mem.memory_metrics()
        ctx["mem"] = {k: m.get(k) for k in ("total_bytes", "buffer_count", "texture_count", "peak_total_bytes")}
    except Exception as exc:  # noqa: BLE001
        ctx["mem"] = repr(exc)
    try:
        ctx["degradations"] = f3d.native_degradations()
    except Exception as exc:  # noqa: BLE001
        ctx["degradations"] = repr(exc)
    try:
        ctx["device"] = f3d._forge3d.report_device()
    except Exception as exc:  # noqa: BLE001
        ctx["device"] = repr(exc)
    return ctx


def pytest_sessionstart(session):
    STATE["baseline"] = _probe()
    STATE["generic"] = _generic()
    print(f"\nCANARY baseline {json.dumps(STATE['baseline'])}\nCANARY context {json.dumps(_context(), default=str)[:3000]}",
          flush=True)


def pytest_runtest_logstart(nodeid, location):
    import sys
    print(f"\nDIAG START {nodeid}", file=sys.stderr, flush=True)


def pytest_runtest_logfinish(nodeid, location):
    now = _probe()
    ok = now == STATE["baseline"]
    OUT.write(json.dumps({"node": nodeid, "ok": ok, "probe": now}) + "\n")
    OUT.flush()
    if ok != STATE["ok"]:
        STATE["ok"] = ok
        STATE["flips"] += 1
        print(f"\nCANARY {'RECOVERED' if ok else 'BROKE'} after {nodeid}: {json.dumps(now)}\n"
              f"CANARY context {json.dumps(_context(), default=str)[:3000]}", flush=True)


def pytest_sessionfinish(session):
    print(f"\nCANARY SUMMARY flips={STATE['flips']} final_ok={STATE['ok']}", flush=True)
