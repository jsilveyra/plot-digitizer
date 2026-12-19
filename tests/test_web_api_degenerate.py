"""The JSON bridge against images and payloads nobody designed it for.

Whatever ``dispatch`` returns is what the person using the app reads: the result
lands on the canvas, the error text lands in the status bar verbatim. So the
requirement for a figure the app cannot do anything with is not that it succeed,
it is that it say so in a sentence. What must not come back is numpy
explaining itself: "zero-size array to reduction operation minimum which has
no identity" for an image with a zero dimension, "cannot reshape array of size 2
into shape (1,1,3)" for a color with two channels, "Number of samples, -4, must
be non-negative" for a request of -5 points, and an IndexError about a tuple for
a project file holding an empty figure. All four are ValueErrors or worse, and
``_MESSAGE_ONLY`` in web_api.py passes a ValueError's text straight through on
the grounds that it was written for the reader, which those were not.

As with an empty ROI, nothing is wrong with the arithmetic, the input simply never had the dimensions the arithmetic
assumes, and the check belongs at the boundary where untrusted input arrives.
"""

import json
import time

import numpy as np
import pytest

from plot_digitizer.web_api import SESSION, dispatch
from synthetic_figure import (BOX, HEIGHT, WIDTH, XLIM, YLIM, _blank_page,
                              _calibration, _draw_polyline, _to_px, loop_truth)

# Fragments that mean numpy (or the interpreter) is doing the talking. None of
# them can appear in a sentence written for whoever is using the app.
_MACHINE_TALK = (
    "array", "axis", "dtype", "ndarray", "reshape", "broadcast", "operands",
    "reduction", "identity", "tuple", "NoneType", "could not convert",
    "invalid literal", "non-negative", "out of bounds", "Traceback", "None",
)


def call(action, payload=None, buf=None):
    """Dispatch and return the decoded reply, asserting it is really JSON."""
    return json.loads(dispatch(action, json.dumps(payload or {}), buf))


def assert_reads_as_a_sentence(reply, context):
    """A reply either worked, or refused in words a person can act on."""
    assert "ok" in reply, f"{context}: reply carries no verdict"
    if reply["ok"]:
        return
    message = reply["error"]
    assert message, f"{context}: refused with an empty message"
    assert message[0].isupper() and message.endswith("."), (
        f"{context}: {message!r} does not read as a sentence"
    )
    for fragment in _MACHINE_TALK:
        assert fragment not in message, (
            f"{context}: {message!r} is {fragment!r} leaking out of the machinery"
        )


# --------------------------------------------------------------------------
# the figures
# --------------------------------------------------------------------------

def _plain(width, height, level=255):
    return np.full((height, width, 3), level, np.uint8)


def _edge_touching_figure():
    """A loop drawn to run into all four sides of the axes box.

    Its tips land exactly on the frame rows and its ends exactly on the frame
    columns, so the curve and the box are one connected object, the case where
    the tracer cannot tell the data from the furniture by connectivity alone.
    Returns the page and the curve it was drawn from.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = loop_truth()
    # loop_truth saturates at 1.2, and the box is 1.4 tall.
    stretched = np.column_stack([truth[:, 0], truth[:, 1] * (YLIM[1] / 1.2)])
    _draw_polyline(img, stretched, width=3, closed=True)
    return img, stretched


def _figures():
    return {
        # A single pixel: every width, height and count downstream is 1 or 0.
        "one-pixel": _plain(1, 1),
        "one-pixel-black": _plain(1, 1, 0),
        # One column and one row. Anything that measures a plot across two
        # dimensions has a zero-length one to work with here.
        "one-column": _plain(1, 200),
        "one-column-inked": _plain(1, 200, 0),
        "one-row-inked": _plain(200, 1, 40),
        # Blank paper, and its opposite: every pixel matches the target color.
        "all-white": _plain(400, 300),
        "all-black": _plain(400, 300, 0),
        # Three megapixels of nothing, which is a 300 dpi journal figure's worth
        # of array for every pass to walk.
        "very-large": _plain(2000, 1500),
        "edge-touching": _edge_touching_figure()[0],
    }


def _load(img):
    rgba = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return call("set_image",
                {"width": img.shape[1], "height": img.shape[0]}, rgba.tobytes())


def _calibration_inside(img):
    """Two reference points a quarter of the way in from each corner."""
    h, w = img.shape[:2]
    x1, x2 = max(1, w // 4), max(2, 3 * w // 4)
    y1, y2 = max(1, h // 4), max(2, 3 * h // 4)
    return {"px": [[x1, y1], [x2, y2]], "data": [[0.0, 0.0], [1.0, 1.0]],
            "log_x": False, "log_y": False}


def _every_action(calibration):
    """One call of everything the UI can ask for, in the order it asks."""
    marker_opts = {"mode": "markers", "target_color": [0.0, 0.0, 0.0]}
    line_opts = {"mode": "line", "target_color": [0.0, 0.0, 0.0],
                 "curve_mode": "closed", "number_points": 50}
    return [
        ("detect_frame", {}),
        ("snap_to_gridline", {"x": 1, "y": 1}),
        ("color_at", {"x": 1, "y": 1}),
        ("detect_curve_type", {"calibration": calibration}),
        ("suggest_colors", {"calibration": calibration, "mode": "line"}),
        ("suggest_colors", {"calibration": calibration, "mode": "markers"}),
        ("template_color", {"box_px": [4.0, 28.0, 4.0, 28.0]}),
        ("extract", {"calibration": calibration, "opts": dict(line_opts)}),
        ("extract", {"calibration": calibration,
                     "opts": dict(line_opts, tolerance=0.25)}),
    ] + [
        ("extract", {"calibration": calibration, "opts": dict(marker_opts, method=m)})
        for m in ("auto", "template", "centroid")
    ]


@pytest.fixture(autouse=True)
def empty_session():
    yield
    SESSION.img = None


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", sorted(_figures()))
def test_every_action_answers_a_degenerate_image_in_words(name):
    """Load one hopeless figure and ask it everything the UI can ask."""
    img = _figures()[name]
    assert_reads_as_a_sentence(_load(img), f"{name}: set_image")
    calibration = _calibration_inside(img)
    for action, payload in _every_action(calibration):
        method = payload.get("opts", {}).get("method", payload.get("mode", ""))
        assert_reads_as_a_sentence(call(action, payload),
                                   f"{name}: {action} {method}".strip())


def test_an_image_with_no_pixels_is_refused_before_anything_measures_it():
    """A zero dimension must not reach the alpha scan, which has nothing to scan.

    The browser cannot decode such a file, so this arrives only from a caller
    that has already gone wrong, but the reply still has to be a sentence,
    and the buffer-length check below it would otherwise quote an expected
    length of zero, or of a negative number of bytes.
    """
    for width, height in [(0, 0), (0, 10), (10, 0), (-4, 3)]:
        reply = call("set_image", {"width": width, "height": height}, b"")
        assert not reply["ok"]
        assert_reads_as_a_sentence(reply, f"{width}x{height}")
        assert "nothing to digitize" in reply["error"]


@pytest.mark.parametrize("what,opts", [
    ("two-channel color", {"target_color": [0.0, 0.0]}),
    ("four-channel color", {"target_color": [0.0, 0.0, 0.0, 1.0]}),
    ("color by name", {"target_color": "black"}),
    ("no color at all", {"target_color": []}),
    ("tolerance in words", {"target_color": [0.0] * 3, "tolerance": "high"}),
    ("negative points", {"target_color": [0.0] * 3, "number_points": -5}),
    ("no points", {"target_color": [0.0] * 3, "number_points": 0}),
    ("half an exclusion", {"target_color": [0.0] * 3, "exclude_px": [[1, 2, 3]]}),
    ("infinite exclusion",
     {"target_color": [0.0] * 3, "exclude_px": [[np.inf, np.inf, 1, 2]]}),
])
def test_a_malformed_option_is_refused_in_words(what, opts):
    """Values the UI cannot produce, but a stale session or a script can.

    Each of these would otherwise come back as numpy's account of the
    conversion it could not do, a true statement about an array nobody
    mentioned.
    """
    img = _plain(60, 40)
    _load(img)
    reply = call("extract", {"calibration": _calibration_inside(img),
                             "opts": dict({"mode": "line"}, **opts)})
    assert not reply["ok"], f"{what} was accepted"
    assert_reads_as_a_sentence(reply, what)


@pytest.mark.parametrize("what,px,data", [
    ("one reference point", [[1, 2]], [[0, 0], [1, 1]]),
    ("reference point by name", [["a", "b"], [3, 4]], [[0, 0], [1, 1]]),
    ("three reference points", [[1, 2], [3, 4], [5, 6]], [[0, 0], [1, 1]]),
])
def test_a_malformed_calibration_is_refused_in_words(what, px, data):
    _load(_plain(60, 40))
    reply = call("suggest_colors", {"calibration": {"px": px, "data": data}})
    assert not reply["ok"], f"{what} was accepted"
    assert_reads_as_a_sentence(reply, what)


def test_a_project_holding_no_usable_figure_is_refused_in_words():
    """A ``.pdig`` whose image is empty, or one pixel, or a single row.

    The MAT-file reader drops trailing singleton dimensions the way MATLAB
    does, so all three arrive as something that is not an image at all (a
    1-D array, or a bare scalar), and the width and height read off them threw
    an IndexError about a tuple.
    """
    scipy_io = pytest.importorskip("scipy.io", reason="writes the MAT-file to read back")
    import io

    calibration = {"px": np.array([[1.0, 2.0], [3.0, 4.0]]),
                   "data": np.array([[0.0, 0.0], [1.0, 1.0]])}
    for what, figure in [("empty", np.zeros((0, 0), np.uint8)),
                         ("one pixel", np.zeros((1, 1), np.uint8)),
                         ("one row", np.zeros((1, 5), np.uint8))]:
        buf = io.BytesIO()
        scipy_io.savemat(buf, {"img": figure, "calibration": calibration})
        reply = call("read_pdig", {}, buf.getvalue())
        assert not reply["ok"], f"a {what} figure was accepted"
        assert_reads_as_a_sentence(reply, what)
        assert "not a usable image" in reply["error"]


def test_a_curve_touching_every_frame_edge_still_extracts():
    """The figure where the data and the axes box are one connected object.

    Nothing here is malformed: it is a legitimate plot, of the kind where the
    curve saturates against its own axis limits, so this one has to work
    rather than merely refuse politely.
    """
    img, truth = _edge_touching_figure()
    _load(img)
    calibration = _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]])
    # The tolerance ladder cannot find a rung that leaves one stroke spanning
    # the plot, because at every rung the curve and the box are the same stroke.
    # It says so and keeps its best attempt, which is the behavior being
    # checked: the fused figure degrades the search, it does not defeat it.
    with pytest.warns(UserWarning, match="single plot-spanning stroke"):
        reply = call("extract", {"calibration": calibration, "opts": {
            "mode": "line", "target_color": [0.0, 0.0, 0.0], "curve_mode": "closed",
            "number_points": 80}})
    assert reply["ok"], reply.get("error")
    xy = np.asarray(reply["result"]["xy"], dtype=float)
    assert xy.shape == (80, 2)
    assert np.isfinite(xy).all()

    # Nothing may be reported outside the axes: the frame is part of the same
    # black object as the curve here, and a tracer that wandered onto it would
    # come back with points beyond the axis limits.
    assert xy[:, 0].min() >= XLIM[0] and xy[:, 0].max() <= XLIM[1]
    assert xy[:, 1].min() >= YLIM[0] and xy[:, 1].max() <= YLIM[1]

    # And it must still be the curve that came back, not the box around it.
    scale = np.array([XLIM[1] - XLIM[0], YLIM[1] - YLIM[0]])
    worst = max(np.min(np.hypot(*((truth - p) / scale).T)) for p in xy)
    assert worst < 0.01, f"worst point is {100 * worst:.2f}% off the true curve"


def test_a_page_of_one_color_is_refused_instead_of_traced():
    """The figure that costs eight minutes and answers with nonsense if traced.

    Every stage downstream sizes its searches off the stroke width, and a page
    of one color measures as a stroke 142 px wide on a 400x300 image. Tip
    extension then searches a 570 px reach over a 61-direction cone, scanning
    426 px across the "stroke" at every pixel of every ray: eight minutes, for
    fifty points describing nothing. Marker mode on the same image refuses in a
    fifth of a second, which is the answer this one has to give as well.

    The refusal has to name the two things the reader can change, because both
    are settings on the panel in front of them.
    """
    for what, page, target in [("black page, black picked", _plain(400, 300, 0), [0.0] * 3),
                               ("white page, white picked", _plain(400, 300), [1.0] * 3)]:
        _load(page)
        started = time.perf_counter()
        reply = call("extract", {"calibration": _calibration_inside(page), "opts": {
            "mode": "line", "target_color": target, "curve_mode": "closed",
            "number_points": 50}})
        elapsed = time.perf_counter() - started

        assert not reply["ok"], f"{what}: a page of one color was traced"
        assert_reads_as_a_sentence(reply, what)
        assert "plot area" in reply["error"] and "tolerance" in reply["error"], reply["error"]
        # A bound with three orders of magnitude of room, so it can only fail if
        # the refusal has stopped happening and the eight minutes are back.
        assert elapsed < 20.0, f"{what}: refused, but took {elapsed:.1f} s to do it"


def test_a_real_figure_is_not_mistaken_for_a_page():
    """The other side of that guard: a legitimate curve must still trace.

    A printed stroke covers a small part of its page: the widest mask over
    every figure in this repository is 3.1% of the plot area, at the loosest
    rung of the ladder, so the bar is set far above anything real. Checked
    here with the tolerance wound up to where the mask is as fat as it gets.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    _draw_polyline(img, loop_truth(), to_px=_to_px, width=3, closed=True)
    _load(img)
    calibration = _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]])
    for tolerance in (0.15, 0.45, 0.9):
        reply = call("extract", {"calibration": calibration, "opts": {
            "mode": "line", "target_color": [0.0, 0.0, 0.0], "curve_mode": "closed",
            "number_points": 60, "tolerance": tolerance}})
        assert reply["ok"], f"tolerance {tolerance}: {reply.get('error')}"
        assert np.asarray(reply["result"]["xy"], dtype=float).shape == (60, 2)


def test_a_very_large_image_survives_the_round_trip():
    """Three megapixels in and out, with the geometry still intact at the end."""
    img = _plain(2000, 1500)
    img[700:760, 400:1600] = 0                    # one wide black bar to find
    result = _load(img)["result"]
    assert result == {"width": 2000, "height": 1500}
    assert SESSION.img.shape == (1500, 2000, 3)
    assert call("color_at", {"x": 500, "y": 730})["result"]["hex"] == "#000000"
    assert call("color_at", {"x": 5, "y": 5})["result"]["hex"] == "#ffffff"


def test_the_synthetic_page_still_measures_the_same():
    """The figure generator gained a matrix of styles; its default must not move.

    Every accuracy check in the browser suite is against this page's own
    geometry, so a stray pixel in the frame or a tick would quietly move the
    ground truth those tests compare against.
    """
    page = _blank_page(_to_px, XLIM, YLIM)
    _load(page)
    frame = call("detect_frame")["result"]["frame"]
    assert frame == pytest.approx(list(BOX), abs=2)
    assert page.shape == (HEIGHT, WIDTH, 3)
    assert int((page != 255).any(axis=2).sum()) == 5548
