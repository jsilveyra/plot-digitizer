"""Dashed-stroke bridging.

The bundled MATLAB oracle dumps hold no dashed figure, so correctness is
measured directly instead, against a
synthetic dashed loop whose true coordinates are known, plus unit checks on the
pieces whose contracts the tracer depends on.

The headline test is the one that matters in practice: a **dashed** hysteresis
loop must be recovered about as accurately as the same loop drawn solid. Without
bridging the tracer sees one component per dash and cannot produce a single
ordered curve at all.
"""

import numpy as np
import pytest

from plot_digitizer.dash_bridge import (
    bridge_dashes, _draw_segment, _bridge_obstructed, _geodesic_farthest_pair,
    _component_pixels, _skeleton_leaves, _max_bridge, _bridge_leaves_pass, _unfork,
)
from plot_digitizer.connected_components import connected_components
from plot_digitizer.trace_curve import trace_curve
from _ordering import path_error, traversal_ratio
from synthetic_figure import (lissajous_truth, loop_truth, synthetic_lissajous, synthetic_loop,
                              synthetic_small_dashed)

_SCALE = np.array([24000.0, 2.8])  # axis ranges of the synthetic figure


def _accuracy(xy, truth):
    """Max/mean nearest-truth distance, as a fraction of the axis ranges."""
    d = np.hypot(
        (xy[:, None, 0] - truth[None, :, 0]) / _SCALE[0],
        (xy[:, None, 1] - truth[None, :, 1]) / _SCALE[1],
    ).min(axis=1)
    return d.max(), d.mean()


def _path_length(xy):
    """Length of a polyline in axis-range units, so the two axes compare."""
    return float(np.hypot(*np.diff(np.asarray(xy) / _SCALE, axis=0).T).sum())


# --------------------------------------------------------------- end to end

def test_dashed_loop_traces_as_well_as_solid():
    truth = loop_truth(4000)

    img_s, calib, _ = synthetic_loop(dashed=False)
    xy_s, info_s = trace_curve(img_s, calib, {
        "target_color": [0, 0, 0], "curve_mode": "closed", "number_points": 200})

    img_d, _, _ = synthetic_loop(dashed=True)
    xy_d, info_d = trace_curve(img_d, calib, {
        "target_color": [0, 0, 0], "curve_mode": "closed", "number_points": 200})

    assert info_d["dash_bridges"] > 0, "the dashed loop should have needed bridging"
    assert xy_d.shape == (200, 2)

    max_s, mean_s = _accuracy(xy_s, truth)
    max_d, mean_d = _accuracy(xy_d, truth)

    # Geometry is what matters: the dashed trace must follow the true loop as
    # closely as the solid one, not merely produce 200 points somewhere.
    assert max_d < 0.01, f"dashed max err {100 * max_d:.2f}% (solid {100 * max_s:.2f}%)"
    assert mean_d < 0.004, f"dashed mean err {100 * mean_d:.3f}% (solid {100 * mean_s:.3f}%)"


def test_a_dashed_loop_comes_back_whole():
    """A dashed loop must come back as a whole loop, not most of one.

    The path length is what makes this worth asserting rather than a curiosity.
    An unclosed trace of a loop does not return a slightly worse loop, it can
    return barely half of one, and ``_accuracy`` above cannot see that: it
    measures each returned point's distance to the nearest true point, which
    stays excellent when the points it did find are all on the curve. Length,
    and ``info["closed"]``, are the only signals that separate the two, which
    is why the app reports the latter rather than announcing "extracted N
    points" for a half-traced loop.

    This figure closes at the default ``dash_gap_factor``. The tracer repairs
    the walk's parity with the shortest path between two odd-degree nodes when
    no single segment will do (see ``trace_skeleton_path``), so the walk is
    Eulerian and reaches the whole loop without the knob, spending more
    duplications to get there (6 against 2). The knob still widens what gets
    bridged; this figure does not hang on it.
    """
    img, calib, _ = synthetic_loop(dashed=True)
    opts = {"target_color": [0, 0, 0], "curve_mode": "closed", "number_points": 200}

    xy_default, info_default = trace_curve(img, calib, {**opts, "dash_gap_factor": 3.0})
    xy_wide, info_wide = trace_curve(img, calib, {**opts, "dash_gap_factor": 6.0})

    assert info_default["closed"]
    assert info_wide["closed"]
    # Raising the factor may only ever bridge more, never less.
    assert info_wide["dash_bridges"] >= info_default["dash_bridges"]

    perimeter = _path_length(np.vstack([loop_truth(4000), loop_truth(4000)[:1]]))
    for name, xy in (("default", xy_default), ("wide", xy_wide)):
        assert _path_length(xy) > 0.95 * perimeter, f"{name} returned a partial loop"
        assert _accuracy(xy, loop_truth(4000))[0] < 0.01


def test_dashes_smaller_than_the_speck_floor_are_kept():
    """Many pieces of one size are dashes, not specks, however small.

    On this page every dash is smaller than the size floor that clears specks
    from the mask, so the floor would remove the whole curve.
    """
    truth = lissajous_truth(1, 2)
    img, calib = synthetic_small_dashed(truth)
    _, sizes = connected_components(np.all(img < 128, axis=2))
    assert np.median(sizes) < 20
    xy, info = trace_curve(img, calib, {
        "target_color": [0, 0, 0], "curve_mode": "closed", "number_points": 150})
    assert info["dash_bridges"] > 0
    assert path_error(xy, truth) < 1.5, f"path error {path_error(xy, truth):.2f}% FS"


def test_solid_loop_needs_no_component_bridging():
    """A solid stroke is one component, so stage 1 must find nothing to do."""
    img, calib, _ = synthetic_loop(dashed=False)
    _, info = trace_curve(img, calib, {
        "target_color": [0, 0, 0], "curve_mode": "monovalued", "number_points": 50})
    # monovalued => expect_closed is False => stage 2 never runs either
    assert info["dash_bridges"] == 0


# ------------------------------------------------------------- unit checks

def test_bridge_dashes_is_noop_on_single_component():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:12] = True
    out, n = bridge_dashes(mask, roi_diag=50, gap_factor=3.0, expect_closed=False)
    assert n == 0
    assert np.array_equal(out, mask)


def test_bridge_joins_two_collinear_dashes():
    mask = np.zeros((40, 60), dtype=bool)
    mask[20, 5:20] = True
    mask[20, 26:41] = True   # 6-px gap, same axis
    assert connected_components(mask)[1].size == 2

    out, n = bridge_dashes(mask, roi_diag=70, gap_factor=3.0, expect_closed=False)
    assert n == 1
    assert connected_components(out)[1].size == 1


def test_bridge_refuses_perpendicular_neighbor_when_strict():
    """A nearby stroke at right angles is not a continuation of the dash."""
    mask = np.zeros((60, 60), dtype=bool)
    mask[30, 5:25] = True          # horizontal dash
    mask[32:52, 31] = True         # vertical stroke starting just past its end
    out, n = bridge_dashes(mask, roi_diag=80, gap_factor=3.0, expect_closed=False)
    assert n == 0
    assert np.array_equal(out, mask)


def test_bridge_respects_max_gap():
    """Far-apart fragments must not be joined at the default gap factor."""
    mask = np.zeros((40, 200), dtype=bool)
    mask[20, 5:20] = True
    mask[20, 150:165] = True
    out, n = bridge_dashes(mask, roi_diag=200, gap_factor=3.0, expect_closed=False)
    assert n == 0
    assert np.array_equal(out, mask)


def test_gap_factor_widens_the_reach():
    """The user-facing knob must actually change what gets bridged."""
    mask = np.zeros((40, 90), dtype=bool)
    mask[20, 5:20] = True
    mask[20, 45:60] = True   # 25-px gap: too far by default
    _, n_default = bridge_dashes(mask.copy(), 100, gap_factor=3.0, expect_closed=False)
    _, n_wide = bridge_dashes(mask.copy(), 100, gap_factor=10.0, expect_closed=False)
    assert n_default == 0
    assert n_wide == 1


def test_max_bridge_scales_and_is_floored():
    assert _max_bridge(1.0, 3.0, 500.0) == 6.0          # floor
    assert _max_bridge(10.0, 3.0, 500.0) == 30.0        # 3 * median gap
    # the cap scales with gap_factor, so raising the knob is not defeated by it
    assert _max_bridge(1000.0, 3.0, 500.0) == pytest.approx(30.0)
    assert _max_bridge(1000.0, 6.0, 500.0) == pytest.approx(60.0)


def test_obstruction_blocks_a_bridge_across_another_stroke():
    mask = np.zeros((60, 60), dtype=bool)
    mask[30, 5:20] = True
    mask[30, 30:45] = True
    mask[20:41, 25] = True   # a third stroke sitting squarely in the gap
    out, n = bridge_dashes(mask, roi_diag=80, gap_factor=3.0, expect_closed=False)
    assert n == 0

    labels, _ = connected_components(mask)
    assert _bridge_obstructed(labels, (30, 19), (30, 30), 1, 3, 2.0)


def test_draw_segment_connects_and_clips():
    mask = np.zeros((20, 20), dtype=bool)
    _draw_segment(mask, (2, 2), (17, 17))
    assert mask[2, 2] and mask[17, 17]
    assert connected_components(mask)[1].size == 1
    # out-of-range endpoints are clipped, not an IndexError
    _draw_segment(mask, (-5, -5), (25, 25))


def test_geodesic_farthest_pair_follows_the_shape():
    """On a bent stroke the ends are the geodesic extremes, not a chord."""
    comp = np.zeros((40, 40), dtype=bool)
    comp[10, 5:30] = True    # horizontal arm
    comp[10:35, 29] = True   # vertical arm (an L)
    rows, cols = np.nonzero(comp)
    pa, pb = _geodesic_farthest_pair(rows, cols)
    ends = {pa, pb}
    assert (10, 5) in ends
    assert (34, 29) in ends


def test_geodesic_farthest_pair_ignores_where_the_component_sits():
    """The walk is over the component's own pixels, not over the image.

    It works on the component's bounding box for speed, so the same shape has to
    give the same answer wherever it is placed and however much blank space is
    around it, and the points still come back in image coordinates.
    """
    shape = np.array([[10, 5], [10, 6], [10, 7], [11, 7], [12, 7]])
    for origin in [(0, 0), (200, 300)]:
        rows = shape[:, 0] + origin[0] - 10
        cols = shape[:, 1] + origin[1] - 5
        pa, pb = _geodesic_farthest_pair(rows, cols)
        assert {pa, pb} == {(origin[0], origin[1]), (origin[0] + 2, origin[1] + 2)}


def test_component_pixels_matches_asking_one_component_at_a_time():
    """The grouped lookup has to be the plain per-component one, exactly.

    Bridging gathers every component in one pass and slices, rather than
    asking ``np.nonzero(labels == k)`` per dash and re-scanning the whole
    figure each time, which is most of the cost of tracing a dashed curve.
    That is only a speed difference if the pixels, their order, and therefore
    the endpoints the
    walk picks are identical, and the endpoints decide which bridges get
    drawn, so a difference here would move the traced curve, not just the clock.
    """
    rng = np.random.default_rng(20260814)
    for _ in range(12):
        mask = np.zeros((60, 90), dtype=bool)
        for _ in range(rng.integers(3, 9)):          # scatter a few blobs
            r, c = rng.integers(2, 55), rng.integers(2, 85)
            mask[r:r + rng.integers(1, 5), c:c + rng.integers(1, 5)] = True
        labels, sizes = connected_components(mask)
        if sizes.size == 0:
            continue

        rows, cols, starts = _component_pixels(labels, sizes)
        for k in range(1, sizes.size + 1):
            lo, hi = int(starts[k - 1]), int(starts[k])
            want_r, want_c = np.nonzero(labels == k)
            assert np.array_equal(np.sort(rows[lo:hi]), np.sort(want_r))
            assert hi - lo == sizes[k - 1]
            grouped = _geodesic_farthest_pair(rows[lo:hi], cols[lo:hi])
            direct = _geodesic_farthest_pair(want_r, want_c)
            assert grouped == direct


def test_skeleton_leaves_finds_open_ends_and_ignores_a_closed_ring():
    from plot_digitizer.skeletonize import skeletonize

    line = np.zeros((40, 40), dtype=bool)
    line[20, 5:35] = True
    labels, _ = connected_components(line)
    pts, _ = _skeleton_leaves(skeletonize(line), labels)
    assert pts.shape[0] == 2  # exactly the two ends

    ring = np.zeros((60, 60), dtype=bool)
    rr, cc = np.ogrid[:60, :60]
    d = np.hypot(rr - 30, cc - 30)
    ring[(d >= 18) & (d <= 20)] = True
    labels_r, _ = connected_components(ring)
    pts_r, _ = _skeleton_leaves(skeletonize(ring), labels_r)
    assert pts_r.shape[0] == 0  # a closed loop has no loose ends


def test_dashes_that_run_together_where_the_curve_crosses_come_back_whole():
    """Where the curve crosses itself, dashes touch and form pieces with four ends."""
    img, calibration, truth = synthetic_lissajous(3, 4, np.pi / 4, width=3, dashed=True)
    xy, info = trace_curve(img, calibration, {"target_color": [0, 0, 0],
                                              "curve_mode": "closed", "number_points": 600})
    assert info["closed"]
    assert 0.97 < traversal_ratio(xy, truth) < 1.03
    assert path_error(xy, truth, scale=(24000.0, 2.8)) < 1.5


def test_unfork_drops_the_fork_of_a_square_cap():
    skel = np.zeros((20, 40), dtype=bool)
    skel[10, 5:31] = True
    for r, c in ((9, 31), (8, 32), (11, 31), (12, 32)):
        skel[r, c] = True
    out = _unfork(skel, 4.0)
    labels, _ = connected_components(out)
    pts, _ = _skeleton_leaves(out, labels)
    assert sorted(map(tuple, pts.astype(int))) == [(10, 5), (10, 30)]


def test_unfork_keeps_two_short_arms_off_a_running_stroke():
    """Two short tips off the middle of a stroke leave more than one stroke behind."""
    skel = np.zeros((20, 40), dtype=bool)
    skel[10, 5:35] = True
    for r, c in ((9, 21), (8, 22), (11, 21), (12, 22)):
        skel[r, c] = True
    assert np.array_equal(_unfork(skel, 4.0), skel)


def test_a_covered_gap_is_left_to_occlusion_bridging():
    """Other ink across a gap makes it an occlusion, which the relaxed pass does not join."""
    mask = np.zeros((40, 80), dtype=bool)
    mask[19:22, 5:30] = True
    mask[19:22, 45:70] = True
    cover = np.zeros_like(mask)
    cover[5:35, 30:45] = True
    _, n_free = _bridge_leaves_pass(mask.copy(), 100.0, 3.0)
    _, n_covered = _bridge_leaves_pass(mask.copy(), 100.0, 3.0, other_ink=cover)
    assert n_free >= 1
    assert n_covered == 0
