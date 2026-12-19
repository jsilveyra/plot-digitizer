"""Where an extracted sequence starts.

Extraction fixes the path and the direction it runs; where that order is cut is
a convention, and which convention is wanted depends on the field. The two
things that must hold whatever is asked for: the points themselves never change,
and a closed loop keeps its traversal direction (it is rotated, not re-walked).
"""

import numpy as np
import pytest

from plot_digitizer.detect_markers import detect_markers
from plot_digitizer.first_point import (
    FIRST_POINT_MODES, first_point_order, normalize_first_point,
)
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import synthetic_loop, synthetic_markers

# A diamond, so every criterion picks a different, unambiguous corner.
_DIAMOND = np.array([[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]])


@pytest.mark.parametrize("mode,want", [
    ("max_x", [2.0, 0.0]),
    ("min_x", [-2.0, 0.0]),
    ("max_y", [0.0, 2.0]),
    ("min_y", [0.0, -2.0]),
])
def test_a_closed_loop_starts_where_asked(mode, want):
    order = first_point_order(_DIAMOND, mode, closed=True)
    np.testing.assert_allclose(_DIAMOND[order][0], want)


def test_rotating_a_loop_keeps_its_direction():
    """A rotation, never a re-walk: the cycle after it must be the same cycle."""
    for mode in FIRST_POINT_MODES:
        order = first_point_order(_DIAMOND, mode, closed=True)
        got = _DIAMOND[order]
        # Signed area is direction-sensitive and rotation-invariant.
        def area(p):
            x, y = p[:, 0], p[:, 1]
            return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        assert area(got) == pytest.approx(area(_DIAMOND)), mode
        assert sorted(order.tolist()) == list(range(len(_DIAMOND))), mode


def test_an_open_curve_is_reversed_not_rotated():
    """Only its two ends are candidates; cutting anywhere else would tear it."""
    curve = np.array([[-3.0, 1.0], [0.0, 0.0], [4.0, 2.0]])
    np.testing.assert_allclose(curve[first_point_order(curve, "min_x", False)], curve)
    np.testing.assert_allclose(curve[first_point_order(curve, "max_x", False)], curve[::-1])
    # Not the middle point, however well it scores on the criterion.
    got = curve[first_point_order(curve, "y0", False)]
    assert tuple(got[0]) in {tuple(curve[0]), tuple(curve[-1])}


def test_auto_changes_nothing():
    for closed in (True, False):
        order = first_point_order(_DIAMOND, "auto", closed=closed)
        np.testing.assert_array_equal(order, np.arange(len(_DIAMOND)))


def test_an_unknown_mode_is_refused_in_words():
    with pytest.raises(ValueError, match="First point must be one of"):
        normalize_first_point("leftmost-ish")


@pytest.mark.parametrize("spelling", ["Max X", "max-x", "MAX_X"])
def test_menu_spellings_are_accepted(spelling):
    assert normalize_first_point(spelling) == "max_x"


def test_line_mode_honors_it_without_moving_a_point():
    """Same points, same loop, different row to start from."""
    img, calibration, _ = synthetic_loop()
    opts = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "curve_mode": "closed", "number_points": 120}

    auto, _ = trace_curve(img, calibration, opts)
    min_x, _ = trace_curve(img, calibration, dict(opts, first_point="min_x"))

    assert auto[0, 0] == pytest.approx(auto[:, 0].max())
    assert min_x[0, 0] == pytest.approx(min_x[:, 0].min())
    # The same set of points, merely cut somewhere else.
    assert sorted(map(tuple, np.round(auto, 9))) == sorted(map(tuple, np.round(min_x, 9)))


def test_marker_mode_honors_it():
    img, calibration, truth = synthetic_markers()
    opts = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
            "method": "centroid", "curve_mode": "monovalued"}

    auto, _ = detect_markers(img, calibration, opts)
    max_x, _ = detect_markers(img, calibration, dict(opts, first_point="max_x"))

    assert auto[0, 0] == pytest.approx(auto[:, 0].min())      # ascending x, as before
    assert max_x[0, 0] == pytest.approx(max_x[:, 0].max())
    np.testing.assert_allclose(max_x, auto[::-1])


def _lissajous_2_3(n=400, shift=0):
    t = 2 * np.pi * (np.arange(n) + shift) / n
    return np.column_stack([np.sin(2 * t + np.pi / 6 + np.pi / 6), np.sin(3 * t)])


def test_max_x_then_max_y_starts_at_the_apex_of_the_highest_lobe():
    # Lissajous 2:3 reaches x = 1 at y = 0.71 and y = -0.71. Wherever the
    # sampling falls and whichever way the trace ran, the start is the upper
    # apex and the loop leaves it upward, counterclockwise around that lobe.
    for shift in (0.0, 0.3, 0.5, 0.9):
        for flip in (False, True):
            xy = _lissajous_2_3(shift=shift)
            xy[:, 0] += 1e-4 * np.sin(17 * np.arange(len(xy)))      # sampling noise
            if flip:
                xy = xy[::-1].copy()
            order = first_point_order(xy, "max_x_max_y", closed=True)
            start = xy[order[0]]
            assert start[1] == pytest.approx(np.sqrt(0.5), abs=0.03)
            assert start[0] == pytest.approx(1.0, abs=1e-3)
            assert xy[order[1], 1] > start[1]
            assert sorted(order) == list(range(len(xy)))
            # Still the same cycle: each step goes to a neighbor in the trace.
            assert set(np.abs(np.diff(order)) % (len(xy) - 1)) <= {0, 1}


def test_max_x_then_max_y_on_an_open_curve_takes_the_higher_tied_end():
    curve = np.array([[1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_array_equal(first_point_order(curve, "max_x_max_y", False), [2, 1, 0])
    curve = np.array([[0.5, 1.0], [0.0, 0.0], [1.0, -1.0]])
    np.testing.assert_array_equal(first_point_order(curve, "max_x_max_y", False), [2, 1, 0])


def test_max_x_then_max_y_reads_its_menu_spelling():
    assert normalize_first_point("Max X, then max Y") == "max_x_max_y"
