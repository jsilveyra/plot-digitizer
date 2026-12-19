"""The stages that keep a skeleton's graph the shape of the curve.

Each of them removes something thinning or anti-aliasing leaves behind that is
not a feature of the curve: staircase corners, pinholes, bridges between
neighboring strokes, the bends where two strokes join one centerline. Each is
tested on its own, on an input whose right answer is known exactly, and then on
a figure it decides.
"""

import numpy as np
import pytest

from plot_digitizer.connected_components import connected_components
from plot_digitizer.junction_pairing import through_pairing
from plot_digitizer.morphology import fill_pinholes
from plot_digitizer.skeletonize import drop_corners, restore_corners, skeletonize
from plot_digitizer.split_branches import junction_bends
from plot_digitizer.trace_curve import trace_curve
from _ordering import path_error, traversal_ratio
from synthetic_figure import (RED_CROSSINGS, synthetic_loop, synthetic_occluded_loop,
                              synthetic_slim_loop)

_CLOSED = {"target_color": [0, 0, 0], "curve_mode": "closed", "number_points": 300}


def _degree(skel):
    p = np.pad(skel, 1).astype(int)
    total = sum(np.roll(p, (dr, dc), (0, 1))
                for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
    return np.where(p > 0, total, 0)[1:-1, 1:-1]


# ---------------------------------------------------------------- corners
def test_a_staircase_has_no_junctions_without_its_corners():
    stairs = np.zeros((30, 30), dtype=bool)
    for k in range(25):
        stairs[k + 2, k + 2] = stairs[k + 2, k + 3] = True
    strict = drop_corners(stairs)
    assert (_degree(stairs) > 2).any()
    assert _degree(strict).max() <= 2
    assert connected_components(strict)[1].size == 1


@pytest.mark.parametrize("seed", range(5))
def test_dropping_corners_keeps_every_piece_and_every_hole(seed):
    rng = np.random.default_rng(seed)
    mask = np.pad(rng.random((60, 60)) < 0.55, 2)
    skel = skeletonize(mask)
    strict = drop_corners(skel)
    assert not (strict & ~skel).any()
    assert connected_components(strict)[1].size == connected_components(skel)[1].size
    assert connected_components(~strict, 4)[1].size == connected_components(~skel, 4)[1].size


def test_the_middle_of_a_plus_sign_stays():
    plus = np.zeros((7, 7), dtype=bool)
    plus[3, 1:6] = plus[1:6, 3] = True
    assert drop_corners(plus)[3, 3]


def test_corners_come_back_the_same_whichever_way_the_path_runs():
    img, _, _ = synthetic_loop()
    skel = skeletonize(np.asarray(img).sum(axis=2) < 200)
    strict = drop_corners(skel)
    rows, cols = np.nonzero(strict)
    path = np.column_stack([cols + 1, rows + 1]).astype(float)
    path = path[np.lexsort((path[:, 1], path[:, 0]))]
    forward = restore_corners(path, skel, False)
    back = restore_corners(path[::-1], skel, False)
    assert np.array_equal(forward, back[::-1])


# --------------------------------------------------------------- pinholes
def test_pinholes_match_a_flood_fill():
    rng = np.random.default_rng(3)
    for area in (1.0, 4.0, 12.0):
        mask = rng.random((40, 50)) < 0.7
        labels, sizes = connected_components(~mask, 4)
        edge = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        want = mask.copy()
        for k, n in enumerate(sizes, start=1):
            if k not in edge and n <= area:
                want |= labels == k
        assert np.array_equal(fill_pinholes(mask, area), want)


def test_background_does_not_leak_past_two_pixels_touching_at_a_corner():
    ring = np.ones((6, 6), dtype=bool)
    ring[2:4, 2:4] = False
    ring[1, 1] = True
    ring[0, 1] = ring[1, 0] = True
    assert fill_pinholes(np.pad(ring, 4), 4.0).sum() == 36


# ------------------------------------------------- crossing or touching
def _arms(f, g, x0=10.0, x1=80.0):
    x = np.arange(x0, x1, 1.0)
    return (np.column_stack([-x, f(-x)]), np.column_stack([-x, g(-x)]),
            np.column_stack([x, f(x)]), np.column_stack([x, g(x)]))


def test_two_parabolas_that_cross_are_paired_through():
    """Every branch turns the same way here, so directions settle nothing."""
    f = lambda x: 0.004 * (x - 12.0) ** 2          # noqa: E731
    g = lambda x: 0.004 * (x + 12.0) ** 2          # noqa: E731
    a, b, c, d = _arms(f, g)
    assert through_pairing([a, b], [c, d], (-8, 0.5), (8, 0.5), 16.0, 4.0) == 0
    assert through_pairing([a, b], [d, c], (-8, 0.5), (8, 0.5), 16.0, 4.0) == 1


def test_a_shallow_crossing_takes_the_better_fit_however_slight():
    f = lambda x: 0.002 * (x - 3.0) ** 2           # noqa: E731
    g = lambda x: 0.002 * (x + 3.0) ** 2           # noqa: E731
    a, b, c, d = _arms(f, g)
    assert through_pairing([a, b], [c, d], (-8, 0.5), (8, 0.5), 16.0, 4.0) == 0
    assert through_pairing([a, b], [d, c], (-8, 0.5), (8, 0.5), 16.0, 4.0) == 1


def test_two_parabolas_that_touch_are_not_crossed():
    f = lambda x: 1.0 + 0.004 * x ** 2             # noqa: E731
    g = lambda x: -1.0 - 0.004 * x ** 2            # noqa: E731
    a, b, c, d = _arms(f, g)
    assert through_pairing([a, b], [c, d], (-8, 0.0), (8, 0.0), 16.0, 4.0) == 0


# ----------------------------------------------------------------- bends
def test_only_the_points_beside_a_doubled_stretch_are_a_bend():
    path = np.column_stack([np.arange(30.0), np.zeros(30)])
    doubled = np.zeros(30, dtype=bool)
    doubled[10:20] = True
    bend = junction_bends(path, doubled, False, 3.0)
    assert np.flatnonzero(bend).tolist() == [7, 8, 9, 20, 21, 22]


# --------------------------------------------------------------- figures
@pytest.mark.parametrize("hc", [0.3, 0.12, 0.08, 0.05])
def test_a_slim_loop_comes_back_whole_and_in_order(hc):
    img, calibration, truth = synthetic_slim_loop(hc)
    xy, info = trace_curve(img, calibration, dict(_CLOSED))
    assert info["closed"]
    assert 0.97 < traversal_ratio(xy, truth) < 1.03
    error = path_error(xy, truth, scale=(24000.0, 2.8))
    assert error < 1.5, f"hc={hc} out of order: path error {error:.2f}%"


@pytest.mark.parametrize("xs", RED_CROSSINGS)
def test_a_loop_crossed_at_its_merged_tips_is_rejoined(xs):
    """A cut through both branches of a tip leaves a piece with three ends."""
    img, calibration, truth = synthetic_occluded_loop(at=xs)
    xy, info = trace_curve(img, calibration, dict(_CLOSED))
    assert info["closed"]
    assert 0.97 < traversal_ratio(xy, truth) < 1.03


def test_no_hop_of_the_trace_is_longer_than_the_ink_is_wide():
    img, calibration, _ = synthetic_loop()
    _, info = trace_curve(img, calibration, dict(_CLOSED))
    path = info["path_px"]
    hop = np.hypot(*np.diff(path, axis=0).T).max()
    assert hop <= 3.0 * (info["stroke_width_px"] + 2)
