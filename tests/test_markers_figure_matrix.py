"""Marker detection across every shape of figure, not just one specimen.

What a marker detector gets wrong is set by a figure property, not by the
markers alone: inward ticks on a framed plot offer a false marker at every
tick, and a hollow ring answers every "is this really a marker" rule based on
how solid a component is the wrong way. Neither is visible to a suite whose
only scatter is filled discs inside a full box, so this crosses the four
properties a real figure varies independently:

    marker shape   filled disc / hollow ring / square / triangle
    frame          full box / left-and-bottom spines / none
    ticks          inward / outward / none
    gridlines      on / off

and runs both detection methods over each of the 72 combinations. Two
things are asserted: every marker is found and nothing else is, and nothing is
ever reported on the frame, the ticks or the gridlines.
"""

import itertools
from functools import lru_cache

import numpy as np
import pytest

from plot_digitizer.detect_markers import detect_markers
from synthetic_figure import (FRAME_STYLES, MARKER_SHAPES, TICK_STYLES,
                              furniture_mask, synthetic_marker_matrix, _to_px)

_METHODS = ("template", "centroid", "auto")
_CASES = list(itertools.product(
    tuple(MARKER_SHAPES), FRAME_STYLES, TICK_STYLES, (False, True)))

# How far a reported center may sit from the marker it belongs to. Markers are
# 44 px apart here, so this is nowhere near loose enough to let one marker stand
# in for its neighbor.
_CENTER_TOL_PX = 5.0
# Beyond this, a reported point is not a misplaced center of any marker but a
# point on something else. Wider than the largest marker drawn (a triangle 16 px
# across), so a detector that finds a marker's corner rather than its middle is
# still credited with the marker.
_MARKER_REACH_PX = 12.0


def _case_id(case):
    shape, frame, ticks, grid = case
    return f"{shape}-frame_{frame}-ticks_{ticks}-grid_{'on' if grid else 'off'}"


@lru_cache(maxsize=None)
def _detect(case, method):
    """Run one cell of the matrix. Cached so each test may ask for it freely."""
    shape, frame, ticks, grid = case
    img, calibration, truth = synthetic_marker_matrix(shape, frame, ticks, grid)
    xy, _ = detect_markers(img, calibration, {
        "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
        "method": method, "curve_mode": "monovalued",
    })
    return (np.column_stack(_to_px(xy[:, 0], xy[:, 1])),
            np.column_stack(_to_px(truth[:, 0], truth[:, 1])))


def _distances(found_px, truth_px):
    """Every reported center against every true one, in pixels."""
    if found_px.size == 0:
        return np.zeros((0, truth_px.shape[0]))
    return np.hypot(found_px[:, None, 0] - truth_px[None, :, 0],
                    found_px[:, None, 1] - truth_px[None, :, 1])


_COUNTED = [(case, method) for case in _CASES for method in _METHODS]


@pytest.mark.parametrize(
    "case,method", _COUNTED,
    ids=[f"{_case_id(c)}-{m}" for c, m in _COUNTED])
def test_every_marker_is_found_and_nothing_extra(case, method):
    found, truth = _detect(case, method)
    assert found.shape[0] == truth.shape[0], (
        f"{method} reported {found.shape[0]} markers in a figure with "
        f"{truth.shape[0]}"
    )
    d = _distances(found, truth)
    assert d.min(axis=1).max() <= _CENTER_TOL_PX, (
        f"{method} reported a point {d.min(axis=1).max():.1f} px from any marker"
    )
    assert d.min(axis=0).max() <= _CENTER_TOL_PX, (
        f"{method} left a marker {d.min(axis=0).max():.1f} px from any report"
    )


@pytest.mark.parametrize(
    "case,method",
    [(c, m) for c in _CASES for m in _METHODS],
    ids=[f"{_case_id(c)}-{m}" for c in _CASES for m in _METHODS])
def test_nothing_is_reported_on_the_figures_furniture(case, method):
    """No point may land on the frame, a tick or a gridline.

    This is the failure that hurts, because it is the one nobody notices: the
    false points arrive mixed in with the real ones and sit exactly on an axis,
    which is where real data legitimately sits too. Two figure properties used
    to produce them on their own: outward ticks, whose fragments the mask's
    padding reaches out and collects, and the pair of inward ticks meeting at
    the corner of an unframed plot, which together are marker-sized and compact.
    """
    shape, frame, ticks, grid = case
    found, truth = _detect(case, method)
    furniture = furniture_mask(frame, ticks, grid)
    d = _distances(found, truth)
    height, width = furniture.shape

    on_furniture = []
    for i in range(found.shape[0]):
        if d.shape[1] and d[i].min() <= _MARKER_REACH_PX:
            continue                      # a marker, however off-center
        col = int(round(found[i, 0]))
        row = int(round(found[i, 1]))
        patch = furniture[max(0, row - 3):min(height, row + 2),
                          max(0, col - 3):min(width, col + 2)]
        if patch.any():
            on_furniture.append((round(found[i, 0], 1), round(found[i, 1], 1)))

    assert not on_furniture, (
        f"{method} reported {len(on_furniture)} point(s) on the frame, ticks or "
        f"gridlines of a {_case_id(case)} figure: {on_furniture[:8]}"
    )
