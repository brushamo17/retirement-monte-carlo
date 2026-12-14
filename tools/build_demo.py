"""Bundle the retirement_mc package for the browser demo.

GitHub Pages only serves the docs/ folder, so the demo can't import the
package from the repo root. This script zips it into docs/retirement_mc.zip,
which the page downloads and unpacks into Pyodide's Python.

Run it after changing anything in retirement_mc/:

    python tools/build_demo.py

tests/test_web.py fails if the zip is out of date, so CI catches a forgotten rebuild.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "retirement_mc"
OUTPUT = ROOT / "docs" / "retirement_mc.zip"


def package_files() -> dict[str, bytes]:
    """Every file the package needs at run time, keyed by its path inside the zip."""
    files = {}
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".csv", ".md"):
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return files


def build() -> bytes:
    """The zip as bytes. Fixed timestamps make it identical on every machine."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in package_files().items():
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data.replace(b"\r\n", b"\n"))   # same bytes on Windows and Linux
    return buf.getvalue()


if __name__ == "__main__":
    OUTPUT.write_bytes(build())
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size / 1024:.0f} KB)")
