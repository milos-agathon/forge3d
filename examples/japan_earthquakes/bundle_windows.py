"""Pack the built viewer, frozen print companion and Japan datasets for Windows."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(data, viewer, companion, output):
    src = Path(__file__).resolve().parent
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        z.write(viewer, "japan_earthquakes_3d.exe")
        for name in ("native-scene.json", "japan-relief.png", "japan-relief.json"):
            z.write(data / name, name)
        z.write(src / "README.md", "README.md")
        z.write(src.parents[1] / "assets/fonts/NotoSans-OFL.txt", "NotoSans-OFL.txt")
        z.writestr("launch.cmd", '@echo off\r\ncd /d "%~dp0"\r\nset "WGPU_BACKEND=vulkan"\r\njapan_earthquakes_3d.exe native-scene.json\r\nif errorlevel 1 pause\r\n')
        if not (companion / "JapanPrint.exe").is_file():
            raise FileNotFoundError("Supply the frozen JapanPrint directory")
        for file in sorted(companion.rglob("*")):
            if file.is_file():
                z.write(file, Path("JapanPrint") / file.relative_to(companion))
        for name in ("catalog.csv", "land.geojson", "rays.json", "slab.npz", "sources.json"):
            z.write(data / "demo" / name, "JapanPrint/data/" + name)
        for name in ("jma-atlas.csv", "jma-atlas.json"):
            z.write(data / name, "Atlas/" + name)
        z.write(src / "atlas_reference.py", "Atlas/atlas_reference.py")
    with ZipFile(output) as z:
        if bad := z.testzip():
            raise ValueError(f"Invalid archive member: {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "viewer", "companion", "output"):
        p.add_argument(arg, type=Path)
    bundle(**vars(p.parse_args()))
