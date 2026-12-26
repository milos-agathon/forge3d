"""Install the extra dependencies used only by full wheel tests."""

import subprocess
import sys


def main() -> int:
    packages = [sys.executable, "-m", "pip", "install", "scipy", "shapely"]
    if sys.platform == "win32":
        packages.append("tzdata")

    # Pip writes to setup-python's environment and apt to system directories.
    # The context manager waits for pip even when apt raises an exception.
    with subprocess.Popen(packages) as pip:
        if sys.platform == "linux":
            subprocess.check_call(["sudo", "apt-get", "update"])
            subprocess.check_call([
                "sudo", "apt-get", "install", "-y",
                "fonts-dejavu-core", "libvulkan1", "mesa-vulkan-drivers",
            ])
        return pip.wait()


if __name__ == "__main__":
    raise SystemExit(main())
