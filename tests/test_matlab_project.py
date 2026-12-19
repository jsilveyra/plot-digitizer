"""A project saved by the MATLAB edition has to open everywhere else.

Both apps write the same ``.pdig.json``, so a project moves between them, and
the command line reads the same file again. Three readers, in three languages,
share nothing but the format itself: ``digitizer_write_project.m`` writes it,
``web/js/project.js`` and ``plot_digitizer/io_utils.py`` read it. A key renamed
on one side is silent everywhere until something like this compares them.

``tests/projects/matlab_written.pdig.json`` is the fixture, written by the
MATLAB app for exactly this. Its counterpart runs on the other side: the
MATLAB self-test carries a project the web edition wrote and reads it field by
field. ``tests/test_project_roundtrip.py`` covers the JS writer.

The fixture is deliberately awkward: a four-point calibration, a log axis, and
a single point, which is the row a JSON encoder flattens into a bare pair.
"""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIXTURE = os.path.join(HERE, "projects", "matlab_written.pdig.json")
PROJECT_JS = os.path.join(ROOT, "web", "js", "project.js")

_DRIVER = """
import {{ parseProject }} from {project_url};
import {{ readFileSync }} from "node:fs";
const p = parseProject(readFileSync({path}, "utf8"));
process.stdout.write(JSON.stringify(p));
"""


@pytest.fixture(scope="module")
def raw():
    with open(FIXTURE, encoding="utf-8") as fh:
        return json.load(fh)


def test_it_is_the_format_both_editions_write(raw):
    assert raw["format"] in ("plot-digitizer", "maganalyst-plot-digitizer")
    assert raw["version"] == 3
    # The figure travels inside the file, which is what lets a project outlive
    # the image it was digitized from.
    assert raw["image"].startswith("data:image/")
    assert (raw["width"], raw["height"]) == (4, 3)


def test_the_javascript_reader_accepts_it():
    """The web app's own reader, driven through Node over the real file."""
    if shutil.which("node") is None:
        pytest.skip("Node.js not installed (JS reader check)")

    src = _DRIVER.format(
        project_url=json.dumps("file:///" + PROJECT_JS.replace("\\", "/")),
        path=json.dumps(FIXTURE),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(["node", path], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AssertionError(f"node failed: {proc.stderr}")
    p = json.loads(proc.stdout)

    assert p["calibPoints"] == 4
    assert p["calibration"]["px"] == [[1, 3], [4, 3], [1, 3], [1, 1]]
    # The half a four-point calibration does not read crosses as null.
    assert p["calibration"]["data"] == [[0, None], [20, None], [None, 0.5], [None, 50]]
    assert p["logY"] is True and p["logX"] is False
    assert p["points"] == [[1.5, 2.25]], "one point has to stay a list of one pair"
    assert p["excludeRegions"] == [[1, 2, 1, 2]]
    assert (p["mode"], p["curveMode"], p["method"]) == ("markers", "multivalued", "centroid")
    assert (p["sigFigs"], p["exportFormat"], p["colSep"], p["decSep"]) == \
        ("full", "xlsx", ";", ",")
    assert p["xlabel"] == "H, applied [A/m]"


def test_the_command_line_reader_accepts_it():
    """`plot_digitizer --project` has to reach the same settings."""
    pytest.importorskip("PIL", reason="Pillow decodes the inlined project image")
    from plot_digitizer.io_utils import load_project

    p = load_project(FIXTURE)

    assert p["img"].shape == (3, 4, 3)
    assert tuple(p["img"][1, 2]) == (200, 30, 10)
    np.testing.assert_allclose(p["calibration"]["px"], [[1, 3], [4, 3], [1, 3], [1, 1]])
    assert p["calibration"]["log_y"] is True
    assert p["mode"] == "Discrete markers"
    assert p["curve_mode"] == "Multivalued"
    assert p["method"] == "centroid"
    assert p["n_points"] == 250
    assert p["tolerance"] == pytest.approx(0.37)
    assert p["dash_gap_factor"] == pytest.approx(6.5)
    assert p["split_merged"] is False
    assert p["first_point"] == "x0"
    np.testing.assert_allclose(np.ravel(p["template_px"]), [1, 2, 1, 2])
    np.testing.assert_allclose(p["exclude_px"], [[1, 2, 1, 2]])
    assert (p["xlabel"], p["ylabel"]) == ("H, applied [A/m]", "B [T]")


def test_its_calibration_builds_the_maps_it_should():
    """Read back through the same core the extraction uses."""
    from plot_digitizer.calibration import calibration_maps
    from plot_digitizer.io_utils import load_project

    pytest.importorskip("PIL", reason="Pillow decodes the inlined project image")
    calib = load_project(FIXTURE)["calibration"]
    map_x, map_y, _, _ = calibration_maps(calib)

    # The X pair fixes the columns, the Y pair the rows, and Y is log-scaled.
    assert map_x(1.0) == pytest.approx(0.0)
    assert map_x(4.0) == pytest.approx(20.0)
    assert map_y(3.0) == pytest.approx(0.5)
    assert map_y(1.0) == pytest.approx(50.0)
    # Halfway up in pixels is the geometric mean, which is what makes it log.
    assert map_y(2.0) == pytest.approx(5.0)
