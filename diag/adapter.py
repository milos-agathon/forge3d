import json, platform, subprocess, sys
import forge3d as f3d
print("python", sys.version)
for backend in ("metal", None):
    try:
        print("probe", backend, json.dumps(f3d.device_probe(backend) if backend else f3d.device_probe(), default=str))
    except Exception as exc:  # report, do not fail
        print("probe", backend, "error", exc)
print(subprocess.run(["system_profiler", "SPDisplaysDataType", "SPHardwareDataType"], capture_output=True, text=True).stdout)
