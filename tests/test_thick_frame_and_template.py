"""Two ways a real paper figure defeats the tracer, pinned against synthetic ones.
Neither is exotic, and both turn up in ordinary published plots:

* **A 4 px axes frame.** A flat 3 px inset into the detected box clears a 2 px
  spine and leaves the last column of a 4 px one inside the region the tracer
  searches. That column is a plot-spanning run of exactly the color a black
  curve is traced by, and ``trace_curve`` keeps the largest connected
  component, so it returns the frame instead of the curve, at a
  plausible-looking size, ordered, and completely wrong. ``plot_roi`` has to
  measure the spine rather than assume its width.

* **Markers strung on a connecting line of their own color.** The template
  method crops its own example from the plot's most typical marker-sized
  component; here line and symbols fuse into one component spanning the whole
  curve, so there is nothing marker-sized to crop and the search never starts.
  ``opts['template_px']`` is the way out: a rectangle around one symbol.

A third check covers the numerics underneath the second. NCC scores are
bounded by 1 by construction, and over blank paper a denominator clamped at
``eps`` turns pure rounding noise into scores as high as 12. Peaks like those
sort *above* every real marker, so non-maximum suppression spends its first
detections on empty page.
"""

import numpy as np
import pytest

from plot_digitizer.detect_markers import detect_markers
from plot_digitizer.plot_roi import plot_roi
from plot_digitizer.template_match import template_match
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import BOX, _to_px, synthetic_connected_markers, synthetic_loop

_SCALE = np.array([24000.0, 2.8])   # axis spans, for normalizing positional error


@pytest.mark.parametrize("frame_px", [2, 3, 4, 5])
def test_roi_clears_a_frame_of_any_thickness(frame_px):
    """No frame pixel may survive inside the ROI, however thick the spine."""
    img, calibration, _ = synthetic_loop(frame_px=frame_px)
    roi = plot_roi(img, calibration, 0.08)
    left, right, top, bottom = BOX
    assert roi[0] >= left - 1 + frame_px, "left spine reaches into the ROI"
    assert roi[1] <= right - frame_px, "right spine reaches into the ROI"
    assert roi[2] >= top - 1 + frame_px, "top spine reaches into the ROI"
    assert roi[3] <= bottom - frame_px, "bottom spine reaches into the ROI"


def test_a_frameless_figure_is_not_cropped_to_its_own_marker_cloud():
    """detect_axes_frame reports a box for a frameless scatter; refuse it.

    It fits the rows and columns holding the most dark pixels, which with no
    frame drawn is the marker cloud itself. Trusting that box crops the ROI to
    the cloud and drops the outermost markers, the ones defining the range.
    """
    from synthetic_figure import synthetic_marker_matrix

    img, calibration, truth = synthetic_marker_matrix(frame="none", ticks="none")
    roi = plot_roi(img, calibration, 0.08)
    px = np.column_stack(_to_px(truth[:, 0], truth[:, 1]))
    assert roi[0] <= px[:, 0].min() and roi[1] >= px[:, 0].max()
    assert roi[2] <= px[:, 1].min() and roi[3] >= px[:, 1].max()


def test_thick_frame_does_not_become_the_traced_curve():
    """Trace the loop, not the box around it."""
    img, calibration, truth = synthetic_loop(frame_px=4)
    xy, info = trace_curve(img, calibration, {
        "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
        "curve_mode": "closed", "number_points": 200,
    })
    assert info["closed"], "the loop should close"
    # Every returned point must lie on the curve. Tracing the frame instead
    # gives a rectangle whose corners sit far outside it.
    d = np.hypot(*((xy[:, None, :] - truth[None, :, :]) / _SCALE).transpose(2, 0, 1))
    assert d.min(axis=1).max() < 0.02, "points stray from the curve"


def test_ncc_never_scores_above_one_on_blank_paper():
    """A window of uniform page has no correlation defined; it must score 0."""
    field = np.full((320, 420), 0.184)          # blank page, in color-likeness
    field[40:61, 40:61] = np.eye(21)            # one distinctive patch to match
    template = field[40:61, 40:61].copy()
    _, scores = template_match(field, template, [1, 420, 1, 320], 11, 0.10)
    assert scores.size >= 1
    assert scores.max() <= 1.0 + 1e-9, f"impossible NCC score {scores.max()}"
    # The perfect self-match must be the top peak, which is exactly what
    # blank-page noise displaces.
    assert scores[0] == pytest.approx(1.0, abs=1e-9)


def test_connected_markers_need_a_user_template():
    """Without an example there is nothing to crop; with one, all are found."""
    img, calibration, truth, example, legend = synthetic_connected_markers()
    marker_px = example[1] - example[0]      # the symbol's own size, ~20 px

    # Auto-seeded, this is the failure the feature exists for. Line and
    # symbols are one component, too big to be a marker and too elongated to
    # be compact, so the only thing left to crop an example from is the legend
    # key, and matching that finds the key and nothing else, which to the user
    # reads as markers the tool does not recognize.
    auto, _ = detect_markers(img, calibration, {
        "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
        "method": "template", "curve_mode": "monovalued"})
    assert auto.shape[0] <= 1, "auto-seeding should not manage this figure"

    xy, info = _found(img, calibration, example, exclude_px=[_pad(legend)])
    assert info["template_size"] == pytest.approx(marker_px + 1, abs=1)
    assert info["template_user"] is True
    assert xy.shape[0] == truth.shape[0], (
        f"found {xy.shape[0]} markers in a figure with {truth.shape[0]}")
    err = np.abs((xy - truth) / _SCALE).max()
    assert err < 0.01, f"marker centers off by {err:.1%} of the axis range"


@pytest.mark.parametrize("dx,dy", [(0, 0), (-2, -2), (2, 2), (-1, 2)])
def test_user_template_tolerates_an_imprecise_rectangle(dx, dy):
    """Nobody drags a pixel-perfect box, so a few pixels off must not matter."""
    img, calibration, truth, example, legend = synthetic_connected_markers()
    rect = [example[0] + dx, example[1] + dx, example[2] + dy, example[3] + dy]
    xy, _ = _found(img, calibration, rect, exclude_px=[_pad(legend)])
    assert xy.shape[0] == truth.shape[0]


def test_user_template_rectangle_need_not_be_square():
    """A rectangle drawn short on one axis is squared off around its center."""
    img, calibration, truth, example, legend = synthetic_connected_markers()
    lopsided = [example[0], example[1], example[2] + 4, example[3] - 6]
    xy, _ = _found(img, calibration, lopsided, exclude_px=[_pad(legend)])
    assert xy.shape[0] == truth.shape[0]


def test_user_template_rejects_a_malformed_rectangle():
    img, calibration, _, _, _ = synthetic_connected_markers()
    with pytest.raises(ValueError, match="four numbers"):
        detect_markers(img, calibration, {
            "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "method": "template", "curve_mode": "monovalued",
            "template_px": [10, 20, 30],
        })


def _blank_patch(img, size=24):
    """A rectangle inside the plot box with no ink in it at all."""
    left, right, top, bottom = BOX
    ink = (np.asarray(img) != 255).any(axis=2)
    for y in range(top + size, bottom - size, 8):
        for x in range(left + size, right - size, 8):
            if not ink[y - size // 2:y + size // 2, x - size // 2:x + size // 2].any():
                return [x - size // 2, x + size // 2, y - size // 2, y + size // 2]
    raise AssertionError("the synthetic figure has no blank patch to point at")


def _pad(rect, margin=6):
    return [rect[0] - margin, rect[1] + margin, rect[2] - margin, rect[3] + margin]


def _found(img, calibration, rect, **over):
    """Detect with a user-drawn example, in the settings the figure needs."""
    opts = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "method": "template", "curve_mode": "monovalued", "template_px": rect}
    opts.update(over)
    xy, info = detect_markers(img, calibration, opts)
    return xy, info


def test_a_legend_key_works_as_the_example():
    """Pointing at the legend must find the data, not the legend.

    The natural thing to point at, and it must not return exactly one marker,
    the key itself. A gate measuring the largest marker-SIZED body in each
    window finds one only in the legend's: the key is its own small component
    while the whole data series is a single huge one.
    """
    img, calibration, truth, example, legend = synthetic_connected_markers()
    # No exclusion here: the key is the example, so its pixels have to stay.
    # It is then legitimately detected too, which is why the count is 13 + 1.
    from_legend, info = _found(img, calibration, legend)
    assert from_legend.shape[0] == truth.shape[0] + 1, (
        f"the legend key found {from_legend.shape[0]} markers, not {truth.shape[0]} + itself")

    # Every data marker must be among them, at its true position.
    got = np.asarray(info["centers_px"], dtype=float)
    tx, ty = _to_px(truth[:, 0], truth[:, 1])
    for want in np.column_stack([tx, ty]):
        assert np.hypot(*(got - want).T).min() < 2.0, f"no marker found near {want}"


@pytest.mark.parametrize("dx,dy", [(0, 0), (4, 0), (-4, 3), (5, -5)])
def test_an_off_center_example_does_not_bias_the_result(dx, dy):
    """A sloppy rectangle must not shift every marker the same way.

    Nobody drags a pixel-perfect box, and the error this makes is the bad kind:
    a systematic offset on every exported point rather than noise that averages
    out. The example is slid onto the marker's own center of ink first.
    """
    img, calibration, truth, example, legend = synthetic_connected_markers()
    tx, ty = _to_px(truth[:, 0], truth[:, 1])
    want = np.column_stack([tx, ty])

    rect = [example[0] + dx, example[1] + dx, example[2] + dy, example[3] + dy]
    _, info = _found(img, calibration, rect, exclude_px=[_pad(legend)])
    got = np.asarray(info["centers_px"], dtype=float)
    assert got.shape == want.shape
    bias = (got - want).mean(axis=0)
    assert np.hypot(*bias) < 0.5, f"example off by ({dx}, {dy}) px biased centers by {bias}"


def test_overlapping_markers_survive_a_masked_template():
    """Half-covered markers must still be found.

    Carrying the example's background into the match means comparing whatever
    sits around a marker HERE against the blank page that sat around it in the
    example, so a neighbor overlapping into that ring counts against the score.
    Masking the background away leaves only the ink the two genuinely share.
    """
    img, calibration, truth, example, legend = synthetic_connected_markers(overlap=True)
    xy, _ = _found(img, calibration, example, exclude_px=[_pad(legend)])
    assert xy.shape[0] >= 0.8 * truth.shape[0], (
        f"found {xy.shape[0]} of {truth.shape[0]} overlapping markers")


def test_an_example_holding_no_marker_color_is_refused():
    """A rectangle dragged over blank page cannot be a template."""
    img, calibration, _, _, _ = synthetic_connected_markers()
    blank = _blank_patch(img)
    with pytest.raises(ValueError, match="no pixels of the marker color"):
        _found(img, calibration, blank)
