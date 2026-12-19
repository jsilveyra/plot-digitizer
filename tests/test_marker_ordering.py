"""Does marker mode return the points in the order the curve runs?

Marker detection answers *where* the points are; ordering answers *which comes
next*, and only the second one is what an export is. Nothing else in the suite
asks it of an open, multivalued curve: the parity fixtures are closed loops, and
the synthetic scatter is monovalued, so both are ordered by rules that cannot
get this wrong (a branch split, a sort by x).

What makes this hard is the seed. The corner of a bounding box is not a point
of the curve, so on anything that doubles back, a tour walked in one direction
from such a seed starts in the MIDDLE: it runs to one end, finds nothing unused
nearby, jumps clear across the figure and traces the rest backward, leaving the
last point stranded at the back. Every point is then in the right place and the
CSV is unusable, consecutive rows not being consecutive on the curve. A real
impedance sweep is the shape that does it.

So what is checked here is the sequence, not the positions. `_covers_the_curve`
would pass on the broken order too.
"""

import numpy as np
import pytest

from plot_digitizer.detect_markers import _order_loop, detect_markers
from synthetic_figure import (XLIM, YLIM, marker_truth, sweep_truth,
                              synthetic_markers, synthetic_sweep_markers)

# Axis ranges of the synthetic figure, for normalizing distances.
_SCALE = np.array([XLIM[1] - XLIM[0], YLIM[1] - YLIM[0]])


def _steps(xy):
    """Distance between consecutive rows, as a fraction of the axis ranges."""
    return np.hypot(*(np.diff(np.asarray(xy, dtype=float), axis=0) / _SCALE).T)


def _extract(curve_mode="multivalued", **over):
    img, calibration, truth = synthetic_sweep_markers()
    opts = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "method": "template", "curve_mode": curve_mode}
    opts.update(over)
    xy, _ = detect_markers(img, calibration, opts)
    return xy, truth


def _same_sequence(xy, truth):
    """True if ``xy`` runs along ``truth``, in either direction."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != truth.shape:
        return False
    for candidate in (truth, truth[::-1]):
        if np.max(np.abs(xy - candidate) / _SCALE) < 0.005:
            return True
    return False


def test_an_open_multivalued_curve_comes_out_in_path_order():
    """Marker i of the export is marker i along the curve."""
    xy, truth = _extract()
    assert xy.shape[0] == truth.shape[0], "detection found the wrong number"
    assert _same_sequence(xy, truth), (
        "the export does not run along the curve; steps (% of full scale):\n"
        + np.array2string(100 * _steps(xy), precision=1)
    )


def test_no_step_crosses_the_figure():
    """The symptom, stated without reference to the truth.

    Markers drawn at an even spacing come out at an even spacing. One step much
    longer than the rest is the tour jumping, whatever it jumped over.
    """
    xy, _ = _extract()
    steps = _steps(xy)
    assert steps.max() < 2.0 * np.median(steps), (
        f"longest step is {100 * steps.max():.1f}% of full scale against a "
        f"median of {100 * np.median(steps):.1f}%"
    )


def test_the_curve_may_start_at_either_end_but_only_at_an_end():
    """`first_point` chooses between the two ends; it never cuts mid-curve."""
    truth = sweep_truth()
    ends = {tuple(np.round(truth[0], 6)), tuple(np.round(truth[-1], 6))}
    for mode in ("auto", "min_x", "max_x", "min_y", "max_y"):
        xy, _ = _extract(first_point=mode)
        assert tuple(np.round(xy[0], 6)) in ends or _nearest_is_an_end(xy[0], truth), mode


def _nearest_is_an_end(point, truth):
    """Detection moves a center by a fraction of a marker, so match by distance."""
    d = np.hypot(*((truth - point) / _SCALE).T)
    return int(np.argmin(d)) in (0, truth.shape[0] - 1)


@pytest.mark.parametrize("mode,want_extreme", [
    ("min_x", 0), ("max_x", 0), ("min_y", 1), ("max_y", 1),
])
def test_first_point_picks_the_better_of_the_two_ends(mode, want_extreme):
    xy, truth = _extract(first_point=mode)
    ends = np.vstack([xy[0], xy[-1]])
    values = ends[:, want_extreme]
    better = int(np.argmin(values) if mode.startswith("min") else np.argmax(values))
    assert better == 0, f"{mode} started at the wrong end: {ends.tolist()}"


def test_a_monovalued_scatter_is_still_sorted_left_to_right():
    """The mode that does not use the tour at all, unchanged."""
    img, calibration, _ = synthetic_markers()
    xy, _ = detect_markers(img, calibration, {
        "target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
        "method": "template", "curve_mode": "monovalued"})
    truth = marker_truth()
    assert np.all(np.diff(xy[:, 0]) > 0)
    assert np.max(np.abs(xy - truth) / _SCALE) < 0.005


def test_a_closed_tour_is_a_cycle_starting_at_the_upper_tip():
    """`_order_loop`'s other half: few enough markers to skip the branch split.

    A cycle may be cut anywhere, so it is rotated to the conventional start
    rather than reversed, and it must still run counter-clockwise.
    """
    square = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    for roll in range(4):
        xy, order = _order_loop(np.roll(square, roll, axis=0), "ne", closed=True)
        np.testing.assert_allclose(xy[0], [1.0, 1.0])
        assert sorted(order.tolist()) == [0, 1, 2, 3]
        x, y = xy[:, 0], xy[:, 1]
        assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0, "clockwise"


def test_an_axis_that_never_comes_near_zero_still_counts():
    """The tour scales each axis by its span, not by its largest magnitude.

    A quantity offset far from zero (an impedance in ohms, a temperature in
    kelvin) has a span far smaller than its magnitude. Dividing by the
    magnitude squeezes that axis to nothing and leaves the tour ordering the
    points by the other axis alone, which on a curve that doubles back in the
    other axis is exactly wrong.
    """
    curve = sweep_truth()
    offset = curve + np.array([0.0, 1.0e6])   # y now 1e6 +- 1, x unchanged
    _, order = _order_loop(offset, "sw", closed=False)
    _, plain = _order_loop(curve, "sw", closed=False)
    np.testing.assert_array_equal(order, plain)
