"""Bundle the plot_digitizer package into web/py/plot_digitizer.zip.

The worker fetches that one file and hands it to `pyodide.unpackArchive`, so a
page load costs a single request for all of the Python source instead of one per
module. Run this after editing anything under plot_digitizer/ (tools/serve.py does
it for you on every start).
"""

import pathlib
import shutil
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "plot_digitizer"
OUT = ROOT / "web" / "py" / "plot_digitizer.zip"

# Nothing here is needed in the browser: the CLI is a terminal entry point and
# io_utils reaches for Pillow, which the web build deliberately avoids (the
# browser decodes the image itself and hands over raw pixels).
EXCLUDE = {"cli.py", "io_utils.py"}


def build():
    if not PKG.is_dir():
        sys.exit(f"Package not found: {PKG}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    _copy_license()

    files = sorted(p for p in PKG.glob("*.py") if p.name not in EXCLUDE)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"plot_digitizer/{p.name}")

    size = OUT.stat().st_size
    print(f"Wrote {OUT.relative_to(ROOT)} ({size / 1024:.1f} kB, {len(files)} modules)")
    return OUT


def _copy_license():
    """Mirror LICENSE.txt into web/ so the About box can link to it.

    The About box opens it in a new tab, which only works for a file the server
    actually serves, and the server's root is web/. Copying on every build keeps
    the served copy from drifting from the real one at the repo root.
    """
    src = ROOT / "LICENSE.txt"
    if not src.is_file():
        print("  (no LICENSE.txt at the repo root; About's link will 404)")
        return
    dst = ROOT / "web" / "LICENSE.txt"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
        print(f"Copied {src.name} -> {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
