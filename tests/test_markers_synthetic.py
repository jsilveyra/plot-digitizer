"""Marker detection against a figure whose marker positions are known exactly.

The MATLAB fixture pins marker mode against the oracle, but it is one figure,
and what it happens not to contain it cannot test. This uses the synthetic
scatter instead, where every center is known to the pixel, so the questions here
are ones the fixture cannot answer: does each method find the right *number* of
markers, are they in the right *places*, and does anything that is not a marker
get picked up?

The last one is why this file exists. A published figure normally sits inside a
solid axes box with inward tick marks, and the template method (the app's
default) must not report a marker at every one of those ticks: they come back
mixed in with the real points, sitting exactly on the axis, which is where real
points legitimately sit too.
"""

import numpy as np
import pytest

from plot_digitizer.detect_markers import detect_markers
from synthetic_figure import (BOX, marker_truth, synthetic_crowded_markers,
                              synthetic_markers, _to_px)

# Axis ranges of the synthetic figure, for normalizing positional error.
_SCALE = np.array([24000.0, 2.8])

_METHODS = ["template", "centroid", "auto"]


def _detect(method, **over):
    img, calibration, truth = synthetic_markers()
    opts = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "method": method, "curve_mode": "monovalued"}
    opts.update(over)
    xy, info = detect_markers(img, calibration, opts)
    return xy, info, truth


@pytest.mark.parametrize("method", _METHODS)
def test_every_method_finds_every_marker_and_nothing_else(method):
    xy, info, truth = _detect(method)
    assert xy.shape[0] == truth.shape[0], (
        f"{method} found {xy.shape[0]} markers in a figure with {truth.shape[0]}"
    )


@pytest.mark.parametrize("method", _METHODS)
def test_every_method_puts_them_in_the_right_place(method):
    """Ordering is monovalued here, so row i must be marker i, left to right."""
    xy, _, truth = _detect(method)
    worst = np.max(np.abs(xy - truth) / _SCALE)
    assert worst < 0.005, f"{method} worst center is {100 * worst:.2f}% of the axis range out"


@pytest.mark.parametrize("method", _METHODS)
def test_no_marker_is_reported_on_the_axes_frame(method):
    """No marker is reported on the axes frame or its ticks.

    A solid frame with inward ticks is one connected object of a few thousand
    pixels, and every window along it holds ink. The template method's fill
    gate therefore measures ink only in components small enough to *be*
    markers, which the frame is not; a gate that asked only whether a window
    held ink would put a false marker on every tick.
    """
    xy, _, _ = _detect(method)
    px = np.column_stack(_to_px(xy[:, 0], xy[:, 1]))
    left, right, top, bottom = BOX
    on_frame = (
        (np.abs(px[:, 0] - left) < 6) | (np.abs(px[:, 0] - right) < 6)
        | (np.abs(px[:, 1] - top) < 6) | (np.abs(px[:, 1] - bottom) < 6)
    )
    assert not on_frame.any(), (
        f"{method} reported {int(on_frame.sum())} marker(s) sitting on the axes frame"
    )


def test_an_exclusion_rectangle_removes_markers_from_every_method():
    """Exclusions are applied to final centers, not only to the color mask.

    The template method searches the raw color-likeness field rather than the
    mask, so a peak can land inside an excluded region even though none of its
    pixels ever counted as marker-colored.
    """
    truth = marker_truth()
    # A box over the right-hand third of the data, in pixel coordinates.
    x0, y0 = _to_px(2000.0, -1.4)
    x1, y1 = _to_px(12000.0, 1.4)
    rect = [float(x0), float(x1), float(min(y0, y1)), float(max(y0, y1))]
    expected = int((truth[:, 0] < 2000.0).sum())

    for method in _METHODS:
        xy, _, _ = _detect(method, exclude_px=[rect])
        assert xy.shape[0] == expected, f"{method} kept markers inside the exclusion"
        assert xy[:, 0].max() < 2000.0


@pytest.mark.parametrize("method", _METHODS)
def test_a_crowd_of_markers_does_not_hide_the_ones_beside_it(method):
    """A crowd must not raise the bar the markers beside it are judged against.

    Draw a run of rings packed tightly enough to fuse into one body. The gate
    against false peaks asks how much marker-shaped ink sits under each one,
    measured against the seed's; the seed here stands a couple of pixels from
    the run, so the window used to measure it catches the run too and sets the
    bar at ten markers' worth of ink. Every ring standing on its own then falls
    short of it, and a hysteresis loop is exactly this figure: 63 markers come
    back as 31, all of them inside the crowd.
    """
    img, calibration, apart, _ = synthetic_crowded_markers()
    xy, _ = detect_markers(img, calibration, {
        "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
        "method": method, "curve_mode": "monovalued"})

    found = np.column_stack(_to_px(xy[:, 0], xy[:, 1]))
    want = np.column_stack(_to_px(apart[:, 0], apart[:, 1]))
    miss = np.hypot(want[:, None, 0] - found[None, :, 0],
                    want[:, None, 1] - found[None, :, 1]).min(axis=1)
    assert (miss <= 4.0).all(), (
        f"{method} missed {int((miss > 4.0).sum())} of the {len(apart)} markers "
        "standing clear of the crowd"
    )
