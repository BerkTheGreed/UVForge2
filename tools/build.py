"""Build the installable extension into ./dist

    python tools/build.py

uv_forge-<ver>.zip installs in Blender 5.0+ with Get Extensions > Install from Disk, or by dropping it into the window.
"""

import os
import re
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "uv_forge")
DIST = os.path.join(ROOT, "dist")


def files():
    for base, dirs, names in os.walk(SRC):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in sorted(names):
            if name.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(base, name)
            yield full, os.path.relpath(full, SRC).replace(os.sep, "/")


def main():
    with open(os.path.join(SRC, "blender_manifest.toml"), encoding="utf-8") as manifest:
        version = re.search(r'^version\s*=\s*"([^"]+)"', manifest.read(), re.M).group(1)
    os.makedirs(DIST, exist_ok=True)
    path = os.path.join(DIST, f"uv_forge-{version}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for full, rel in files():
            z.write(full, rel)
        z.write(os.path.join(ROOT, "LICENSE"), "LICENSE")
    print(f"{os.path.basename(path):26s} {os.path.getsize(path) / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
