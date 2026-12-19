"""Run the browser smoke test: build, generate the fixtures, serve, drive a browser.

    python tests/browser/run.py                 # headless, Chromium
    python tests/browser/run.py --headed        # watch it happen
    python tests/browser/run.py --ps1           # over tools/serve.ps1 (Windows)
    python tests/browser/run.py --dist          # against the built dist/PlotDigitizer/
    python tests/browser/run.py --firefox       # or --webkit, or --all-browsers

Needs Node with Playwright installed (`npm i -D playwright && npx playwright
install chromium`; add `firefox webkit` for the other engines). Everything else
is the repo's own dev venv.

``--firefox`` / ``--webkit`` matter for one specific reason: neither has the
File System Access API, so Save As falls back to a prompt and a download and
Open falls back to a plain file input. That branch is most of the project menu,
and Chromium never takes it.

``--ps1`` swaps the Python server for the PowerShell one the double-click
launcher uses, and is worth running before shipping a build. The two are not
interchangeable from the app's point of view: Pyodide asks for its wasm and its
loader module at once and reads neither until both have arrived, so a server
that answers one request at a time deadlocks where a threaded one does not.
That is invisible to every other test here, because every other test is served
by tools/serve.py.

``--dist`` runs the same checks against what actually gets sent to someone,
after ``tools/make_dist.py`` has built it. That folder is assembled by a
different code path from the repo it came from (a file left out of
``make_dist.py``'s include lists is missing only there), and it deliberately
carries no ``plot_digitizer/`` sources, so it also proves the prebuilt payload is
enough on a machine with no Python to rebuild it. Combine with ``--ps1`` for
the exact configuration a Windows recipient double-clicks into.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))            # parity/, for the paper-figure fixture
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

USE_PS1 = "--ps1" in sys.argv
USE_DIST = "--dist" in sys.argv

# Which engine(s) to drive. Chromium alone by default, because it is the one
# always installed; the other two are a separate `npx playwright install`. They
# are worth running before a release all the same: Firefox and Safari have no
# File System Access API, so Save and Open take a different path there: a
# prompt and a download rather than a native save dialog.
_ENGINES = ["chromium", "firefox", "webkit"]
BROWSERS = [e for e in _ENGINES if f"--{e}" in sys.argv] or (
    _ENGINES if "--all-browsers" in sys.argv else ["chromium"])
PORT = int(os.environ.get("PD_PORT", "8123"))
# serve.ps1 registers the "localhost" prefix, which is the only hostname a
# standard user may claim without an admin-only URL reservation.
URL = f"http://{'localhost' if USE_PS1 else '127.0.0.1'}:{PORT}/"

# Which copy of the app is served: the working tree, or the bundle that gets
# handed over. Both carry their own tools/, and both servers locate web/ from
# their own file's position, so pointing at the other root is the whole change.
APP_ROOT = (ROOT / "dist" / "PlotDigitizer") if USE_DIST else ROOT


def wait_for_server(server, timeout=60):
    """Wait for *this* server, and refuse to settle for somebody else's.

    Both servers refuse to move off a port given on the command line, and exit
    saying so. Without the liveness check that exit is invisible here: something
    else is already answering on the port, the page loads, every check passes,
    and the run silently tested whatever that other process happens to be
    serving: a copy of the app from an earlier session, still running, out of
    date, and with none of the changes under test in it.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            sys.exit(f"The server exited immediately (code {server.returncode}). "
                     f"Something else is probably already on port {PORT}; "
                     "stop it, or set PD_PORT to another.")
        try:
            with urllib.request.urlopen(URL, timeout=2) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.3)
    return False


def server_command():
    """Start the server, told that this harness owns its lifetime.

    Both servers otherwise stop themselves shortly after the page they were
    opened for closes, which is what makes the double-click launcher window-less
    and self-cleaning. Here that would end the run after the first engine: the
    browser closes, the server takes its goodbye at face value, and the next
    engine finds nothing listening.
    """
    if not USE_PS1:
        return [sys.executable, str(APP_ROOT / "tools" / "serve.py"),
                str(PORT), "--managed"]
    if os.name != "nt":
        sys.exit("--ps1 needs Windows PowerShell.")
    return [
        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(APP_ROOT / "tools" / "serve.ps1"),
        "-Port", str(PORT), "-NoBrowser", "-Managed",
    ]


def _project(png_path, calibration):
    """A `.pdig.json` for the Open check, written the way the app writes one.

    Opening it must repaint the figure and restore the points, so the project
    carries a distinctive point count and dash-gap value that nothing else in
    the run would produce.
    """
    import base64

    with open(png_path, "rb") as fh:
        data_url = "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")
    return {
        # The second of the two accepted format strings, so opening one is
        # covered here as well.
        "format": "maganalyst-plot-digitizer",
        "version": 2,
        "image": data_url,
        "imageName": "synthetic_loop.png",
        "calibration": dict(calibration, log_x=False, log_y=False),
        "logX": False, "logY": False,
        "targetColor": [0, 0, 0], "colorPicked": True,
        "tolerance": 0.31, "toleranceUserEdited": True,
        "mode": "line", "curveMode": "closed",
        "method": "skeleton", "nPoints": 111, "dashGapFactor": 4.5,
        # Non-default, so a UI that ignored the saved value would show through.
        "splitMerged": False,
        "excludeRegions": [],
        "points": [[1000.0, 0.5], [2000.0, 1.0], [3000.0, 1.25]],
        "userEdited": True,
        "xlabel": "H [A/m]", "ylabel": "B [T]",
    }


def _write_legacy_pdig(path, png_path, calibration):
    """A MATLAB-era `.pdig`, written the way the MATLAB app wrote one.

    The browser reads this with `plot_digitizer/matfile.py` rather than scipy,
    which is what keeps a 14 MB wheel out of the bundle; a unit test covers the
    reader, but only this proves the format survives the trip through
    the worker and comes back as a repainted figure. scipy is used to *write* it
    here, which keeps the test honest: the file under test is made by something
    other than the code being tested.
    """
    import numpy as np
    from scipy.io import savemat
    from PIL import Image

    savemat(path, {
        "version": 1.0,
        "img": np.array(Image.open(png_path).convert("RGB")),
        "img_path": png_path,
        "calibration": {
            "px": np.asarray(calibration["px"], dtype=float),
            "data": np.asarray(calibration["data"], dtype=float),
            "log_x": False,
            "log_y": False,
        },
        "target_color": np.array([0.0, 0.0, 0.0]),
        "color_picked": True,
        "points": np.array([[1500.0, 0.75], [2500.0, 1.1]]),
        "user_edited": True,
        "xlabel": "H [A/m]",
        "ylabel": "B [T]",
        "mode": "Line (curve)",
        "n_points": 77.0,
        "tolerance": 0.29,
        "curve_mode": "Closed loop",
        "exclude_regions": np.zeros((0, 4)),
        # All non-default, so a UI that dropped them would show through.
        # read_pdig has to return every one, or the browser opens the project
        # with this session's defaults in their place.
        "first_point": "min_x",
        "dash_gap_factor": 4.5,
        "split_merged": False,
        "bridge_occluded": False,
    }, do_compression=True)


def _paper_figure(png_path):
    """Write a real published figure and the numbers MATLAB got from it.

    The figures themselves are other people's copyrighted work and are not in
    the repository. Where the parity fixtures are present they carry the decoded
    pixels, so one can be rebuilt here. What it buys is
    the only end-to-end check against a figure nobody drew for the test: real
    anti-aliasing, real compression artifacts, real ticks and labels, and an
    expected answer that came out of MATLAB rather than out of this code.

    Returns the settings and the oracle's own output, or None when no fixture
    holds a line-mode figure.
    """
    import numpy as np
    from PIL import Image

    from parity._fixtures import calibration_of, load_fixture, fixture_paths

    for path in fixture_paths():
        fx = load_fixture(path)
        if "Line" not in str(fx["mode"]):
            continue
        img = np.asarray(fx["img"])
        Image.fromarray(img.astype(np.uint8)).save(png_path)
        calibration = calibration_of(fx)
        return {
            "name": str(fx["name"]),
            "calibration": {"px": calibration["px"].tolist(),
                            "data": calibration["data"].tolist(),
                            "log_x": bool(calibration["log_x"]),
                            "log_y": bool(calibration["log_y"])},
            "targetColor": np.asarray(fx["target_color"], float).ravel().tolist(),
            "tolerance": float(fx["opts_tolerance"]),
            "curveMode": str(fx["curve_mode"]),
            "nPoints": int(fx["n_points"]),
            "expected": np.asarray(fx["xy_data"], float).tolist(),
        }
    return None


def main():
    from build_web import build
    from synthetic_figure import save_png, loop_truth, loglog_truth, marker_truth, BOX

    if USE_DIST:
        # Whatever make_dist.py put there is the thing under test, payload
        # included: rebuilding into it would be testing the sources again.
        if not (APP_ROOT / "web" / "index.html").is_file():
            sys.exit(f"No bundle at {APP_ROOT}. Build one with:\n"
                     "  python tools/make_dist.py")
    else:
        build()

    tmp = tempfile.mkdtemp(prefix="pdig-smoke-")
    image = os.path.join(tmp, "synthetic_loop.png")
    calibration, _ = save_png(image)
    markers_png = os.path.join(tmp, "synthetic_markers.png")
    markers_calib, _ = save_png(markers_png, "markers")
    loglog_png = os.path.join(tmp, "synthetic_loglog.png")
    loglog_calib, _ = save_png(loglog_png, "loglog")
    paper_png = os.path.join(tmp, "paper_figure.png")
    paper = _paper_figure(paper_png)

    meta = {
        "calibration": calibration,
        "box": list(BOX),
        # Dense on purpose: the accuracy check measures each extracted point's
        # distance to the NEAREST truth vertex, so a coarse truth polyline adds
        # up to half its own vertex spacing as fake error. At 4000 vertices that
        # floor is ~0.03% of the axis range, well under what is being measured.
        "truth": loop_truth(4000).tolist(),
        # axis ranges used to normalize the accuracy check
        "scale": [24000.0, 2.8],
        "markers": {"calibration": markers_calib, "truth": marker_truth().tolist()},
        # Log axes are compared in decades: a fixed fraction of the axis range
        # would be meaningless where the range spans three of them.
        "loglog": {"calibration": loglog_calib, "truth": loglog_truth(4000).tolist()},
        "paper": paper,
    }
    meta_path = os.path.join(tmp, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    project_path = os.path.join(tmp, "roundtrip.pdig.json")
    with open(project_path, "w", encoding="utf-8") as fh:
        json.dump(_project(image, calibration), fh)

    legacy_path = os.path.join(tmp, "legacy.pdig")
    _write_legacy_pdig(legacy_path, image, calibration)

    env = dict(os.environ, PD_NO_OPEN="1")
    server = subprocess.Popen(
        server_command(), cwd=str(APP_ROOT), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        if not wait_for_server(server):
            sys.exit(f"Server did not come up on {URL}")

        failures = 0
        for engine in BROWSERS:
            if len(BROWSERS) > 1:
                print(f"\n=== {engine} " + "=" * (60 - len(engine)), flush=True)
            node_env = dict(
                os.environ,
                PD_URL=URL, PD_IMAGE=image, PD_META=meta_path, PD_PROJECT=project_path,
                PD_LEGACY=legacy_path, PD_MARKERS=markers_png, PD_LOGLOG=loglog_png,
                PD_PAPER=paper_png if paper else "",
                PD_BROWSER=engine,
                PD_HEADED="1" if "--headed" in sys.argv else "0",
            )
            proc = subprocess.run(
                ["node", str(ROOT / "tests" / "browser" / "smoke.mjs")],
                cwd=str(ROOT), env=node_env,
            )
            failures += proc.returncode != 0
        sys.exit(1 if failures else 0)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
