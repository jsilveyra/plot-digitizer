"""The JSON bridge the browser talks through.

``plot_digitizer.web_api.dispatch`` is the only entry point the web app calls, and
everything it returns is shown to whoever is using it: the result lands on the
canvas, the error text lands in the status bar verbatim. The parity tests reach
the cores directly and step over this layer entirely, so what is checked here is
the layer itself: that every action survives a real round trip, and that a
failure comes back as a sentence rather than as a line of traceback.
"""

import json

import numpy as np
import pytest

from plot_digitizer import web_api
from plot_digitizer.web_api import _HANDLERS, SESSION, dispatch
from synthetic_figure import BOX, synthetic_loop


def call(action, payload=None, buf=None):
    """Dispatch and return the decoded reply, asserting it is really JSON."""
    return json.loads(dispatch(action, json.dumps(payload or {}), buf))


def ok(action, payload=None, buf=None):
    reply = call(action, payload, buf)
    assert reply["ok"], reply.get("error")
    return reply["result"]


def fails(action, payload=None, buf=None):
    reply = call(action, payload, buf)
    assert not reply["ok"], reply.get("result")
    return reply["error"]


@pytest.fixture
def loaded():
    """A session holding the synthetic figure, as the browser would leave it."""
    img, calibration, truth = synthetic_loop()
    rgba = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    ok("set_image", {"width": img.shape[1], "height": img.shape[0]}, rgba.tobytes())
    yield calibration, truth
    SESSION.img = None


def test_every_action_is_callable_and_reports_a_missing_image():
    """No handler may fail in a way the UI cannot show.

    Called with an empty session, each one either answers or refuses; what must
    not happen is an exception escaping dispatch, which would leave the worker's
    promise unsettled and the UI stuck on its progress message for good.
    """
    SESSION.img = None
    for action in _HANDLERS:
        reply = call(action)
        assert "ok" in reply
        if not reply["ok"]:
            assert reply["error"]


def test_an_unknown_action_is_refused_by_name():
    assert fails("no_such_action") == "Unknown action: no_such_action"


def test_a_deliberate_failure_reads_as_a_sentence(loaded):
    """The message goes straight into the status bar, so it has to be prose.

    Two kinds of noise must not reach it: the Python exception's class name,
    which dispatch would otherwise prepend, and the MATLAB-style
    ``digitizer:emptyMask`` identifiers the cores carry from the functions they
    were ported from.
    Neither means anything to the person reading it.
    """
    calibration, _ = loaded
    message = fails("extract", {
        "calibration": calibration,
        "opts": {"mode": "line", "target_color": [1.0, 0.0, 1.0], "tolerance": 0.02,
                 "curve_mode": "closed", "number_points": 50},
    })
    assert "digitizer:" not in message
    assert "Error:" not in message and "error:" not in message
    assert message[0].isupper() and message.endswith(".")
    assert "No pixels matched" in message


def test_an_unexpected_failure_keeps_its_type():
    """The opposite case: a defect here is a bug report, and the type helps."""
    message = fails("snap_to_gridline", {"x": 5})     # 'y' is missing
    assert message.startswith("TypeError:")


def test_a_full_extraction_round_trip(loaded):
    """Image in as raw RGBA, points out as data units, with nothing in between."""
    calibration, truth = loaded

    frame = ok("detect_frame")["frame"]
    assert frame == pytest.approx(list(BOX), abs=2)

    # A click near the axes box is pulled onto it, which is what makes clicking
    # a gridline intersection accurate enough without being pixel-perfect.
    left, _, top, _ = BOX
    snapped = ok("snap_to_gridline", {"x": left + 5, "y": top + 60})
    assert snapped["snapped"] is True
    assert abs(snapped["px"][0] - left) < 2

    # A click on blank paper has nothing to snap to and is returned untouched,
    # rather than dragged toward whatever distant ink happened to be in range.
    empty = ok("snap_to_gridline", {"x": left + 60, "y": top + 30})
    assert empty["snapped"] is False
    assert empty["px"] == [left + 60, top + 30]

    colors = ok("suggest_colors", {"calibration": calibration, "mode": "line"})["colors"]
    assert colors and colors[0]["hex"] == "#000000"

    result = ok("extract", {
        "calibration": calibration,
        "opts": {"mode": "line", "target_color": colors[0]["rgb"],
                 "curve_mode": "closed", "number_points": 120},
    })
    xy = np.asarray(result["xy"], dtype=float)
    assert xy.shape == (120, 2)
    assert result["info"]["closed"] is True

    # Every extracted point sits on the known curve, within 1% of the axis range.
    scale = np.array([24000.0, 2.8])
    worst = max(np.min(np.hypot(*((truth - p) / scale).T)) for p in xy)
    assert worst < 0.01, f"worst point is {100 * worst:.2f}% off the true curve"


def test_a_color_is_reported_the_way_the_swatch_shows_it(loaded):
    """`color_at` feeds the swatch, so its hex and its rgb must agree."""
    picked = ok("color_at", {"x": BOX[0] + 2, "y": BOX[2] + 20})
    assert picked["hex"] == "#ffffff"
    assert picked["rgb"] == [1.0, 1.0, 1.0]


def test_a_transparent_png_is_composited_over_white():
    """A figure saved with a transparent background must not read as black.

    The browser hands over straight RGBA, and an unset background arrives as
    transparent black. Left alone, the color detector would latch onto it as
    the darkest thing in the plot.
    """
    rgba = np.zeros((4, 5, 4), np.uint8)      # fully transparent
    rgba[1, 1] = (10, 20, 30, 255)            # one opaque pixel
    ok("set_image", {"width": 5, "height": 4}, rgba.tobytes())
    assert np.array_equal(SESSION.img[0, 0], [255, 255, 255])
    assert np.array_equal(SESSION.img[1, 1], [10, 20, 30])
    SESSION.img = None


def test_a_non_finite_coordinate_crosses_as_null():
    """JSON has no NaN, and a bare one would fail JSON.parse in the worker.

    That would lose the whole extraction behind a parse error rather than one
    blank cell in the table.
    """
    payload = json.dumps(web_api._jsonable({
        "xy": np.array([[1.0, np.nan], [np.inf, 4.0]]),
        "scalar": np.float64("nan"),
    }))
    assert json.loads(payload) == {"xy": [[1.0, None], [None, 4.0]], "scalar": None}


def test_a_mat_file_that_is_not_a_project_says_so():
    """Any .mat can be renamed .pdig, and Open cannot tell before reading it."""
    scipy_io = pytest.importorskip("scipy.io", reason="writes the MAT-file to read back")
    import io

    buf = io.BytesIO()
    scipy_io.savemat(buf, {"something_else": np.arange(4.0)})
    message = fails("read_pdig", {}, buf.getvalue())
    assert "not a Plot Digitizer project" in message
