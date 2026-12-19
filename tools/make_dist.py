"""Build the single folder (and .zip) to hand to someone else.

The result needs **nothing installed** on the receiving machine and **no
network**: the digitizer's Python runs inside the browser via Pyodide, which
travels in the folder, and the bundled PowerShell server (which ships with
Windows) serves it. On macOS or Linux the same folder is served with
``python tools/serve.py``.

    python tools/make_dist.py

Everything the recipient needs is under ``dist/PlotDigitizer/``; that whole
folder is what the .zip contains, so unzipping it anywhere is the install.
"""

import pathlib
import shutil
import stat
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
NAME = "PlotDigitizer"
VENDOR = ROOT / "web" / "vendor" / "pyodide"


def version():
    """The release the bundle is, read from the package it ships."""
    text = (ROOT / "plot_digitizer" / "__init__.py").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip("\"'")
    sys.exit("plot_digitizer/__init__.py carries no __version__.")

# Everything the recipient needs, and nothing else: no sources, no tests, no
# parity fixtures (which are large and only meaningful with MATLAB).
INCLUDE_FILES = ["PlotDigitizer.exe", "PlotDigitizer.cmd", "LICENSE.txt"]
INCLUDE_DIRS = ["web"]
# file_dialog.ps1 goes with serve.ps1: it is what lends the page a real save
# dialog in a browser that has none, and without it Save downloads instead.
TOOLS_FILES = ["serve.ps1", "serve.py", "file_dialog.ps1"]

# A hosted copy keeps the release archive in web/ so the page can offer it as a
# download. Copying that into the bundle would nest a release inside itself.
BUNDLE_EXCLUDE = shutil.ignore_patterns(f"{NAME}-*.zip")

READ_ME = """# Plot Digitizer

Plot Digitizer extracts numerical data from images of plotted curves. It runs
locally in a web browser and does not upload figures or data.

## Running the application

### Windows

Double-click `PlotDigitizer.exe`. The application will open in your default
browser.

If Windows or antivirus software blocks the executable, run
`PlotDigitizer.cmd` instead. This is a plain-text launcher that starts the same
local server and may be inspected with a text editor.

If Microsoft Defender SmartScreen displays **Windows protected your PC**,
select **More info**, verify that the file came from the official project
distribution, and then select **Run anyway**.

No installation of Python, MATLAB, or other software is required on Windows.

### macOS and Linux

Open a terminal in the application folder and run:

```bash
python3 tools/serve.py
```

Python 3 is required on macOS and Linux.

## First launch

The status badge in the upper-right corner may display **starting...** for a
few seconds while the bundled Python runtime is initialized. You may select an
image immediately; processing will begin when initialization is complete.

## Local and offline operation

The application runs locally in the browser. Figures and extracted data are not
uploaded. The Windows distribution includes the browser-based Python runtime
and does not require an internet connection.

The launcher starts a small local server. Closing the application browser tab
stops the server automatically.

## Moving the application

The application folder may be stored anywhere, including the Desktop, Documents
folder, a network share, or a USB drive. Keep the folder and its contents
together, because the application is distributed as a folder rather than as a
single executable file.

## Documentation

The complete user guide is available from the **Help** menu within the
application.

## License

See `LICENSE.txt` for the licenses covering the original code, derived code,
and bundled third-party components.
"""


def build_payload():
    sys.path.insert(0, str(ROOT / "tools"))
    from build_web import build
    return build()


def build_launcher():
    """Refresh PlotDigitizer.exe when its source is newer than it.

    The committed executable is what a recipient gets, so a build on a machine
    without a C# compiler falls back to it rather than failing: the .exe only
    carries the icon, and the .cmd next to it does the same job regardless.
    """
    sys.path.insert(0, str(ROOT / "tools"))
    from build_exe import build, is_stale, OUT
    if is_stale():
        build()
    if not OUT.is_file():
        print("  (no PlotDigitizer.exe; the bundle will ship the .cmd only)")


def require_runtime():
    """Refuse to build a bundle that would need a CDN on first use.

    The whole point of what gets handed over is that it runs on a machine with
    no network, so a missing vendored runtime is an error rather than a
    fallback: the omission would only surface on the recipient's machine.
    """
    if (VENDOR / "pyodide.mjs").is_file():
        return
    print("The Pyodide runtime is not vendored yet; fetching it (about 16 MB).")
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "vendor_pyodide.py")],
        cwd=str(ROOT), check=True,
    )


def clear_readonly(root):
    """Drop the read-only attribute from a whole tree.

    Windows marks the vendored runtime's folder read-only, and copytree
    faithfully reproduces that on the copy. Two things then go wrong: the next
    build cannot delete the previous one (rmdir on a read-only directory is
    denied), and the recipient cannot delete the folder they unzipped. Neither
    is worth inheriting from an attribute nothing here relies on.
    """
    for p in [root, *root.rglob("*")]:
        try:
            p.chmod(p.stat().st_mode | stat.S_IWRITE)
        except OSError:
            pass


def remove_tree(path):
    if not path.exists():
        return
    clear_readonly(path)
    shutil.rmtree(path)


def main():
    build_payload()
    build_launcher()
    require_runtime()

    out = DIST / NAME
    remove_tree(out)
    out.mkdir(parents=True)

    for d in INCLUDE_DIRS:
        shutil.copytree(ROOT / d, out / d, ignore=BUNDLE_EXCLUDE)
    for f in INCLUDE_FILES:
        src = ROOT / f
        if src.exists():
            shutil.copy2(src, out / f)
    (out / "tools").mkdir(exist_ok=True)
    for f in TOOLS_FILES:
        shutil.copy2(ROOT / "tools" / f, out / "tools" / f)

    (out / "README.md").write_text(READ_ME, encoding="utf-8")
    clear_readonly(out)

    payload = out / "web" / "py" / "plot_digitizer.zip"
    if not payload.exists():
        sys.exit("The Python payload is missing; tools/build_web.py did not run.")

    # The version is in the name: a bundle handed over or archived stays
    # identifiable once it is out of this folder.
    archive = DIST / f"{NAME}-{version()}.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, str(pathlib.Path(NAME) / p.relative_to(out)))

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nFolder : {out}")
    print(f"Archive: {archive}  ({archive.stat().st_size / 1e6:.1f} MB zipped, "
          f"{total / 1e6:.1f} MB unpacked)")
    print("\nSend the .zip. The recipient unzips it anywhere and double-clicks "
          "'PlotDigitizer.exe'\n(or 'PlotDigitizer.cmd' if that is blocked) on "
          "Windows, or runs 'python3 tools/serve.py'.")


if __name__ == "__main__":
    main()
