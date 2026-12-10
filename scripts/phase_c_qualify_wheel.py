"""Installed-artifact report for a forge3d wheel (run with `python -I` outside any checkout).

    python -I scripts/phase_c_qualify_wheel.py WHEEL OUT_JSON [SOURCE_ROOT]

Verifies every RECORD entry against the installed files, that `forge3d` and
`forge3d._forge3d` import from site-packages (never SOURCE_ROOT), and records
the wheel/native digests, tag, ABI and adapter.
"""
import base64
import hashlib
import json
import sys
import sysconfig
import zipfile
from importlib import metadata
from pathlib import Path

wheel_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
source_root = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


report = {"python": sys.version, "executable": sys.executable, "flags_isolated": bool(sys.flags.isolated),
          "sys_path": sys.path, "wheel": str(wheel_path), "wheel_sha256": sha256(wheel_path)}

with zipfile.ZipFile(wheel_path) as archive:
    names = archive.namelist()
    wheel_meta = next(n for n in names if n.endswith(".dist-info/WHEEL"))
    report["wheel_file"] = archive.read(wheel_meta).decode()
    natives = [n for n in names if n.startswith("forge3d/_forge3d") and n.endswith((".pyd", ".so"))]
    report["native_in_wheel"] = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in natives}

import forge3d  # noqa: E402
import forge3d._forge3d as native  # noqa: E402

site = Path(sysconfig.get_paths()["purelib"]).resolve()
report["forge3d_file"] = forge3d.__file__
report["native_file"] = native.__file__
report["native_sha256"] = sha256(native.__file__)
report["version"] = forge3d.__version__
report["native_version"] = getattr(native, "__version__", None)
report["native_contracts"] = list(getattr(native, "__contracts__", ()))
for key in ("forge3d_file", "native_file"):
    resolved = Path(report[key]).resolve()
    assert site in resolved.parents, f"{key} {resolved} is not under {site}"
    if source_root is not None:
        assert source_root not in resolved.parents, f"{key} {resolved} comes from the source checkout"
if source_root is not None:
    leaked = [p for p in sys.path if p and source_root in [Path(p).resolve(), *Path(p).resolve().parents]]
    assert not leaked, f"source checkout on sys.path: {leaked}"

dist = metadata.distribution("forge3d")
checked, problems = 0, []
for entry in dist.files or []:
    if entry.hash is None:
        continue  # RECORD itself
    data = Path(entry.locate()).read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, data).digest()).rstrip(b"=").decode()
    if digest != entry.hash.value or (entry.size is not None and entry.size != len(data)):
        problems.append(str(entry))
    checked += 1
report["record_entries_checked"] = checked
report["record_problems"] = problems
assert checked > 0 and not problems, problems
in_wheel = next(iter(report["native_in_wheel"].values()))
assert in_wheel == report["native_sha256"], "installed native differs from the wheel's"

loaded = sorted({m.__file__ for m in list(sys.modules.values())
                 if getattr(m, "__name__", "").startswith("forge3d") and getattr(m, "__file__", None)})
report["imported_forge3d_files"] = len(loaded)
assert all(site in Path(f).resolve().parents for f in loaded), "a forge3d module imported from outside site-packages"
try:
    report["adapters"] = forge3d.enumerate_adapters()
except Exception as error:  # noqa: BLE001
    report["adapters"] = f"error: {error}"
Path(out_path).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(json.dumps({k: report[k] for k in ("wheel_sha256", "native_sha256", "version", "native_contracts",
                                          "record_entries_checked", "imported_forge3d_files")}, indent=2))
