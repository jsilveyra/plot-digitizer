"""A saved project must come back exactly as it went in.

``web/js/project.js`` writes the whole session to ``.pdig.json``, and the list
of fields it saves is maintained by hand. A setting that is not on that list is
silently lost on save, which the user only discovers later, when re-extracting
an old project gives different points. This drives the real JS file through Node
and asserts that every field the state carries survives a round trip.

The last test closes the loop the other way: the CLI reads the same file, so
``plot_digitizer.io_utils`` has to agree with the JS writer about every key name.
The two are written in different languages and nothing but this check couples
them.

Skipped when Node is not installed: it is a development-time check, not a
runtime dependency of either the library or the web app.
"""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
JS_DIR = os.path.join(os.path.dirname(HERE), "web", "js")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js not installed (JS round-trip check)"
)

# Every extraction setting a project has to remember. Losing any of these
# changes what a re-extraction produces.
EXTRACTION_SETTINGS = [
    "calibration", "calibPoints", "logX", "logY",
    "targetColor", "colorPicked", "tolerance", "toleranceUserEdited",
    "mode", "curveMode", "method", "nPoints", "dashGapFactor", "splitMerged",
    "excludeRegions", "markerTemplate", "firstPoint",
]

# How the points are written out. These change no measurement, but a project
# that forgot them would export differently every time it was reopened.
EXPORT_SETTINGS = ["sigFigs", "exportFormat", "colSep", "decSep"]

_DRIVER = """
import {{ defaultState }} from {state_url};
import {{ serializeProject, parseProject, toCSV }} from {project_url};

const s = defaultState();
Object.assign(s, {overrides});
const parsed = parseProject(serializeProject(s));
process.stdout.write(JSON.stringify({{
  parsed,
  csv: toCSV([[1.5, -2.25], [3, 4]], "H, total [A/m]", 'B ["T"]'),
  // A coordinate Python could not compute arrives as JSON null, which must
  // export as an empty field rather than throwing.
  csvNull: toCSV([[1.5, null], [null, 4]], "X", "Y"),
}}));
"""


def _run_node(overrides):
    def url(name):
        return json.dumps("file:///" + os.path.join(JS_DIR, name).replace("\\", "/"))

    src = _DRIVER.format(state_url=url("state.js"), project_url=url("project.js"),
                         overrides=json.dumps(overrides))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "driver.mjs")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(["node", path], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AssertionError(f"node failed: {proc.stderr}")
    return json.loads(proc.stdout)


def _session():
    """A session with every setting moved off its default value."""
    return {
        "imageDataURL": "data:image/png;base64,iVBORw0KGgo=",
        "imageName": "figure.png",
        "width": 640,
        "height": 480,
        "calibration": {"px": [[100, 400], [500, 80]], "data": [[0, -1.5], [2e4, 1.5]],
                        "log_x": False, "log_y": False},
        "calibPoints": 2,
        "logX": False,
        "logY": True,
        "targetColor": [0.9, 0.2, 0.1],
        "colorPicked": True,
        "tolerance": 0.37,
        "toleranceUserEdited": True,
        "mode": "markers",
        "curveMode": "multivalued",
        "method": "centroid",
        "nPoints": 250,
        "dashGapFactor": 6.5,
        # Non-default on purpose: a value equal to the default would round-trip
        # even through a serializer that dropped the key entirely.
        "splitMerged": False,
        "excludeRegions": [[10, 60, 20, 80]],
        "markerTemplate": [120, 141, 200, 221],
        "firstPoint": "x0",
        "points": [[1.0, 2.0], [3.5, -4.25]],
        "userEdited": True,
        "xlabel": "H [A/m]",
        "ylabel": "B [T]",
        "sigFigs": "full",
        "exportFormat": "xlsx",
        "colSep": ";",
        "decSep": ",",
    }


def test_every_extraction_setting_survives_a_save():
    session = _session()
    parsed = _run_node(session)["parsed"]
    for key in EXTRACTION_SETTINGS + EXPORT_SETTINGS:
        assert key in parsed, f"{key} is not saved into the project file"
        assert parsed[key] == session[key], f"{key} changed across the round trip"


def test_a_four_point_calibration_survives_a_save():
    """The unused half of `data` is null, which JSON keeps and must give back."""
    session = _session()
    session["calibPoints"] = 4
    session["calibration"] = {
        "px": [[100, 400], [500, 80], [100, 400], [500, 80]],
        "data": [[0, None], [2e4, None], [None, -1.5], [None, 1.5]],
        "log_x": False, "log_y": False,
    }
    parsed = _run_node(session)["parsed"]
    assert parsed["calibPoints"] == 4
    assert parsed["calibration"] == session["calibration"]


def test_points_labels_and_image_survive_a_save():
    session = _session()
    parsed = _run_node(session)["parsed"]
    assert parsed["points"] == session["points"]
    assert parsed["userEdited"] is True
    assert parsed["xlabel"] == session["xlabel"]
    assert parsed["ylabel"] == session["ylabel"]
    assert parsed["image"] == session["imageDataURL"]
    assert parsed["imageName"] == session["imageName"]
    assert (parsed["width"], parsed["height"]) == (session["width"], session["height"])


def test_csv_header_quotes_labels_containing_commas():
    """An axis label is free text, so it can hold the delimiter itself."""
    csv = _run_node(_session())["csv"]
    lines = csv.strip().split("\r\n")
    assert lines[0] == '"H, total [A/m]","B [""T""]"'
    assert lines[1] == "1.5,-2.25"
    assert len(lines) == 3


def test_csv_export_survives_a_missing_coordinate():
    """``web_api._jsonable`` turns a non-finite coordinate into JSON ``null``.

    JSON has no NaN, so that conversion is right, but it puts a value through
    the UI that is not a number. JavaScript's global ``isFinite`` coerces before
    testing and calls ``null`` finite, so a formatter that leaned on it walks
    straight into ``null.toPrecision`` and throws, losing the entire export,
    and the points table with it, over one blank cell.
    """
    csv = _run_node(_session())["csvNull"]
    assert csv.strip().split("\r\n") == ["X,Y", "1.5,", ",4"]


def test_the_cli_writes_the_same_header_the_app_does():
    """Both exporters have to quote a label that holds the delimiter."""
    from plot_digitizer.io_utils import write_csv

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out.csv")
        write_csv(path, np.array([[1.5, -2.25]]), "H, total [A/m]", 'B ["T"]')
        with open(path, encoding="utf-8") as fh:
            first = fh.readline().rstrip("\r\n")
    assert first == '"H, total [A/m]","B [""T""]"'


def _project_on_disk(tmpdir, **overrides):
    """A saved project written through the real JS serializer, on disk."""
    from plot_digitizer.web_api import _png_base64

    session = _session()
    # A real 4x3 PNG, so the reader has something it can genuinely decode.
    pixels = np.zeros((3, 4, 3), dtype=np.uint8)
    pixels[1, 2] = (200, 30, 10)
    session["imageDataURL"] = "data:image/png;base64," + _png_base64(pixels)
    session["width"], session["height"] = 4, 3
    session.update(overrides)

    path = os.path.join(tmpdir, "figure.pdig.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_run_node(session)["parsed"], fh)
    return path


@pytest.mark.parametrize(
    "user_edited, picked, expected",
    [
        # Typed in by hand: used verbatim, whether or not a color was picked.
        (True, False, 0.37),
        (True, True, 0.37),
        # Auto-suggested and no color picked: line mode hands the tracer its
        # own tolerance ladder, which is what bridges a curve into one stroke.
        (False, False, None),
        # Color picked, tolerance auto: the app still sends the value, so the
        # ladder must not quietly replace it here either.
        (False, True, 0.37),
    ],
)
def test_the_cli_honors_a_tolerance_the_user_typed(user_edited, picked, expected):
    """`--project` has to reach the tracer with the settings the app would send.

    In line mode an absent tolerance means something specific (search the
    ladder), so losing the saved flag is not a rounding difference: the same
    project would extract one way in the app and another way on the command line.
    """
    pytest.importorskip("PIL", reason="Pillow decodes the inlined project image")
    from plot_digitizer.cli import _resolve_project

    class Args:
        project = None

    with tempfile.TemporaryDirectory() as tmp:
        args = Args()
        args.project = _project_on_disk(
            tmp, mode="line", toleranceUserEdited=user_edited, colorPicked=picked,
        )
        tolerance = _resolve_project(args)[5]

    assert tolerance == (None if expected is None else pytest.approx(expected))


def test_the_cli_reads_a_project_the_app_wrote():
    """The `--project` flow must accept the format the app actually saves.

    The reader and the writer share no code and are in different languages, so
    a renamed key breaks the CLI silently: it would fall back to a default and
    extract with settings the project never asked for.
    """
    pytest.importorskip("PIL", reason="Pillow decodes the inlined project image")
    from plot_digitizer.io_utils import load_project
    from plot_digitizer.web_api import _png_base64

    session = _session()
    # A real 4x3 PNG, so the reader has something it can genuinely decode.
    pixels = np.zeros((3, 4, 3), dtype=np.uint8)
    pixels[1, 2] = (200, 30, 10)
    session["imageDataURL"] = "data:image/png;base64," + _png_base64(pixels)
    session["width"], session["height"] = 4, 3

    text = _run_node(session)["parsed"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "figure.pdig.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(text, fh)
        proj = load_project(path)

    assert proj["img"].shape == (3, 4, 3)
    assert tuple(proj["img"][1, 2]) == (200, 30, 10)
    assert proj["mode"] == "Discrete markers"
    assert proj["curve_mode"] == "Multivalued"
    assert proj["method"] == "centroid"
    assert proj["n_points"] == 250
    assert proj["tolerance"] == pytest.approx(0.37)
    assert proj["dash_gap_factor"] == pytest.approx(6.5)
    assert proj["split_merged"] is False
    assert proj["color_picked"] is True
    np.testing.assert_allclose(proj["target_color"], session["targetColor"])
    np.testing.assert_allclose(proj["exclude_px"], session["excludeRegions"])
    np.testing.assert_allclose(np.ravel(proj["template_px"]), session["markerTemplate"])
    assert proj["first_point"] == session["firstPoint"]
    np.testing.assert_allclose(proj["calibration"]["px"], session["calibration"]["px"])
    np.testing.assert_allclose(proj["calibration"]["data"], session["calibration"]["data"])
    assert (proj["xlabel"], proj["ylabel"]) == (session["xlabel"], session["ylabel"])
