"""How precisely the NCC (template) detector reports a NON-circular marker center.

The line tracer is validated to a fraction of a pixel; this is the same question
for the other extraction mode. Squares rather than circles on purpose: a round
marker lets the detector's Hough re-centering do the work, and the point here is
the path taken when it cannot.

Unlike a continuous curve, each returned point is an isolated estimate of one
known 2-D location (there is no "slid along the curve" direction to quotient
out), so BOTH components of the residual are meaningful and both are asserted.

The figure is drawn with anti-aliased squares at exact sub-pixel centers (see
synthetic_figure._draw_square_aa); with hard-edged glyphs the ground truth is
itself quantized to about half a pixel and this test would measure the
rasterizer instead of the detector.
"""

import numpy as np
import pytest

from plot_digitizer.calibration import calibration_maps
from plot_digitizer.detect_markers import detect_markers
from tests.synthetic_figure import (synthetic_connected_polygons,
                                    synthetic_subpixel_polygons,
                                    synthetic_subpixel_squares)


def _residuals_px(img, calib, truth, target=(1.0, 0.0, 0.0)):
    xy, info = detect_markers(img, calib, {
        "target_color": list(target), "tolerance": 0.25,
        "curve_mode": "monovalued", "method": "template", "first_point": "auto",
    })
    xy = np.atleast_2d(np.asarray(xy, dtype=float))
    _, _, inv_x, inv_y = calibration_maps(calib)
    got = np.column_stack([inv_x(xy[:, 0]), inv_y(xy[:, 1])])
    want = np.column_stack([inv_x(truth[:, 0]), inv_y(truth[:, 1])])

    # one-to-one nearest match, so a miss shows up as a miss rather than as a
    # pair of small residuals
    order = []
    free = list(range(len(got)))
    for w in want:
        if not free:
            order.append(None)
            continue
        k = min(free, key=lambda i: np.hypot(*(got[i] - w)))
        free.remove(k)
        order.append(k)
    assert all(o is not None for o in order), "not every marker was detected"
    matched = got[order]
    return matched - want, info


def test_square_markers_are_located_to_a_fraction_of_a_pixel():
    img, calib, truth = synthetic_subpixel_squares()
    d, info = _residuals_px(img, calib, truth)
    assert info["method"] == "template"
    dx, dy = d[:, 0], d[:, 1]

    # No standing offset, which is what matters most here. The circle snap
    # must not fire on square markers (a Hough fit sits happily inside a filled
    # square): it skips re-centering entirely and leaves the seed template's
    # own half-pixel mis-centering in every point, a bias of about 0.4 px.
    assert abs(dx.mean()) < 0.10, f"x bias {dx.mean():+.3f} px"
    assert abs(dy.mean()) < 0.10, f"y bias {dy.mean():+.3f} px"

    # And sub-pixel scatter. A binary centroid alone lands near 0.17 px; the
    # coverage weighting is what takes it well below that.
    assert np.sqrt((dx ** 2).mean()) < 0.12, f"x rms {np.sqrt((dx**2).mean()):.3f} px"
    assert np.sqrt((dy ** 2).mean()) < 0.12, f"y rms {np.sqrt((dy**2).mean()):.3f} px"
    assert np.abs(d).max() < 0.30


def test_refine_window_admits_the_whole_marker():
    """The window must be able to hold a marker, not sit inside one.

    At 0.8 x the template half-width it is narrower than the marker it is
    cropped from, so every pixel in it is foreground and the centroid returns
    the window's own center: the integer correlation peak, unrefined. Detected
    positions landing on exact integers is the signature of that.
    """
    img, calib, truth = synthetic_subpixel_squares()
    xy, _ = detect_markers(img, calib, {
        "target_color": [1.0, 0.0, 0.0], "tolerance": 0.25,
        "curve_mode": "monovalued", "method": "template", "first_point": "auto",
    })
    _, _, inv_x, inv_y = calibration_maps(calib)
    px = np.column_stack([inv_x(np.asarray(xy)[:, 0]), inv_y(np.asarray(xy)[:, 1])])
    assert not np.allclose(px, np.round(px), atol=1e-6), \
        "every center is a whole pixel: re-centering is not running"


# --- shape sweep -------------------------------------------------------------
# Published series are drawn with whatever symbol the author liked, filled or
# open: a single published figure can use hollow hexagons, diamonds, left
# triangles and pentagons. Each shape reaches the centroid by a different route,
# and an error can show on one shape and not another: a circle snap fires on
# pentagons, hexagons and discs but not squares, and a body-under-the-peak lookup
# fails only for OPEN symbols, whose center is page rather than ink.

_SHAPES = ["triangle", "diamond", "square", "pentagon", "hexagon", "circle"]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("stroke, fill", [(None, "filled"), (5.0, "hollow")])
def test_regular_polygons_are_located_to_a_fraction_of_a_pixel(shape, stroke, fill):
    img, calib, truth = synthetic_subpixel_polygons(shape, stroke=stroke)
    d, info = _residuals_px(img, calib, truth, target=[1.0, 0.0, 0.0])
    assert info["method"] == "template"
    rms = float(np.sqrt((d ** 2).sum(axis=1).mean()))
    bias = np.abs(d.mean(axis=0))
    # Filled symbols give the detector a solid body to average and land an order
    # of magnitude finer than open ones, which offer only a thin rim.
    limit = 0.10 if stroke is None else 0.30
    assert rms < limit, f"{shape} {fill}: rms {rms:.3f} px"
    assert bias.max() < 0.10, f"{shape} {fill}: bias {bias} px"


@pytest.mark.parametrize("shape", ["pentagon", "hexagon", "circle"])
def test_round_shapes_are_not_snapped_to_a_fitted_circle(shape):
    """A Hough center is an accumulator cell, so it lands on a whole pixel.

    The template method must not snap onto one whenever a circle fits near the
    peak: that fires on every shape round enough for a circle to sit inside
    (discs, hexagons, pentagons) and costs accuracy on all of them (0.43 px on
    discs against 0.011 px centroided, 3.6 px on hollow pentagons, where a fit
    to the outline is dragged toward the flat edge). Whole-pixel results are
    the signature of that snap returning.
    """
    img, calib, truth = synthetic_subpixel_polygons(shape, stroke=None)
    xy, _ = detect_markers(img, calib, {
        "target_color": [1.0, 0.0, 0.0], "tolerance": 0.25,
        "curve_mode": "monovalued", "method": "template", "first_point": "auto",
    })
    _, _, inv_x, inv_y = calibration_maps(calib)
    px = np.column_stack([inv_x(np.asarray(xy)[:, 0]), inv_y(np.asarray(xy)[:, 1])])
    assert not np.allclose(px, np.round(px), atol=1e-6)


def test_open_symbols_use_the_body_around_the_peak():
    """An open symbol's center is page, not ink.

    Reading the body label under the peak pixel returns background for every
    hollow marker, and the narrow-window fallback then slices the rim
    asymmetrically: 2.5 px on hollow diamonds, against 0.10 px once the body
    is looked up in the window around the peak instead.
    """
    img, calib, truth = synthetic_subpixel_polygons("diamond", stroke=5.0)
    d, _ = _residuals_px(img, calib, truth, target=[1.0, 0.0, 0.0])
    assert float(np.sqrt((d ** 2).sum(axis=1).mean())) < 0.30


# --- the exported positions must not depend on WHICH marker was pointed at ---

def test_result_does_not_depend_on_which_marker_the_example_is_drawn_around():
    """The exported points must not sit off the markers by a constant.

    A series joined by a connecting line of its own color fuses into a single
    component, so re-centering has no body to average. A window around the
    correlation peak inherits the seed template's own centering, and the same
    connecting line drags that: pointing at one marker would put a constant
    offset into EVERY exported point, and pointing at a different marker in the
    same figure a different one (on a hollow-pentagon reproduction of a
    published figure, -5.2 px for one choice against +0.1 px for another).

    A constant offset is the worst kind of error here: it survives averaging and
    looks like real data. A fused marker is placed by the correlation surface
    read between pixels, and the constant is measured off the population of
    detections rather than off the example, which makes it a property of the
    figure. Asserted here twice over: that the answer does not depend on which
    marker was pointed at, and that it is the right answer.
    """
    img, calib, truth, _ = synthetic_connected_polygons()
    _, _, inv_x, inv_y = calibration_maps(calib)
    want = np.column_stack([inv_x(truth[:, 0]), inv_y(truth[:, 1])])

    runs = []
    for i in (2, 5, 8, 11):
        cx, cy = float(want[i, 0]), float(want[i, 1])
        xy, _ = detect_markers(img, calib, {
            "target_color": [1.0, 0.0, 0.0], "tolerance": 0.25,
            "curve_mode": "monovalued", "method": "template", "first_point": "auto",
            "template_px": [cx - 14, cx + 14, cy - 14, cy + 14],
        })
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        got = np.column_stack([inv_x(xy[:, 0]), inv_y(xy[:, 1])])
        # line the detections up with the truth, so a differing count does not
        # silently shift the comparison
        pick = np.full_like(want, np.nan)
        for k, t in enumerate(want):
            d = np.hypot(got[:, 0] - t[0], got[:, 1] - t[1])
            j = int(np.argmin(d))
            if d[j] < 8:
                pick[k] = got[j]
        runs.append(pick)

    ref = runs[0]
    ok = np.isfinite(ref[:, 0])
    assert ok.sum() >= 10, "too few markers matched to compare the runs"
    for k, other in enumerate(runs[1:], start=1):
        both = ok & np.isfinite(other[:, 0])
        drift = np.abs(other[both] - ref[both])
        # Points move by up to about 0.45 px between example choices, where the
        # connecting line leaves a marker at a sharply different angle from the
        # one the example saw. The bound is set above that and well below the
        # 1-5 px an example's own centering leaks through as, so it fails
        # loudly if that starts happening.
        assert drift.max() < 0.5, (
            f"example {k} moved points by up to {drift.max():.2f} px; "
            "the exported positions still depend on which marker was pointed at"
        )

    # Agreeing with each other is not enough on its own, since two equally wrong
    # runs would also do that. Every marker here was drawn at a known sub-pixel
    # center, so the answer itself can be checked.
    for k, run in enumerate(runs):
        got = np.isfinite(run[:, 0])
        err = np.abs(run[got] - want[got])
        assert err.max() < 0.5, (
            f"example {k} put a marker {err.max():.2f} px from where it was drawn"
        )
