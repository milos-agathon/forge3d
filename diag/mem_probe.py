"""Per-test GPU memory probe (forge3d.mem) with optional cycle collection.

DIAG_COLLECT=0: record tracked GPU bytes after each test, change nothing.
DIAG_COLLECT=1: after each test, collect cycles and record the GPU bytes and
the object types that only the cycles were keeping alive.
"""
import gc
import json
import os
from collections import Counter

COLLECT = os.environ.get("DIAG_COLLECT") == "1"
OUT = open(os.environ.get("DIAG_PROBE_OUT", "mem-probe.jsonl"), "a", encoding="utf-8")


def _metrics():
    try:
        import forge3d.mem as mem
        m = mem.memory_metrics()
        return {k: m.get(k, 0) for k in ("total_bytes", "buffer_count", "texture_count", "buffer_bytes", "texture_bytes")}
    except Exception as exc:  # noqa: BLE001 - a probe never fails a test
        return {"error": str(exc)}


def pytest_runtest_logfinish(nodeid, location):
    record = {"node": nodeid, "before": _metrics()}
    if COLLECT:
        gc.set_debug(gc.DEBUG_SAVEALL)
        found = gc.collect()
        kinds = Counter(f"{type(o).__module__}.{type(o).__qualname__}" for o in gc.garbage)
        gc.garbage.clear()
        gc.set_debug(0)
        gc.collect()
        record.update(found=found, kinds=dict(kinds.most_common(6)), after=_metrics())
        freed = record["before"].get("total_bytes", 0) - record["after"].get("total_bytes", 0)
        record["freed_bytes"] = freed
        if freed > 0:
            print(f"\nMEMPROBE freed {freed} bytes after {nodeid}: {record['kinds']}")
    OUT.write(json.dumps(record) + "\n")
    OUT.flush()
