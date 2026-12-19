"""A closed loop drawn together with the curve the sample first followed.

The mode exists because that curve cannot be traced as part of the loop. It does
not cross the loop, it merges into it: on the Jiles-Atherton figure this was
built against, the initial curve and the ascending branch run within one stroke
of each other over 34% of the abscissa and part at 2.8 degrees, so no local
rule can be asked which branch continues where. Declaring the mode settles the
topology in advance, and all the code has to find is which loose end is the
initial curve. See :mod:`plot_digitizer.initial_branch`.

What the sequence has to do, and what is asserted here:

* start at the initial curve's free end, near the origin;
* end at the tip, because the field ran out there rather than back where it
  began, which means the stretch the initial curve shares with the ascending
  branch is walked TWICE;
* put the initial curve first, before either loop branch;
* stay on the printed ink throughout.

Not asserted: which loop branch comes first after the tip. That follows from
which branch the initial curve merged into, which is a property of the figure
rather than of the extractor, and this synthetic curve merges into the other one
from the physical case. It is checked by hand against the real Jiles-Atherton
raster, where the order comes out initial, descending, ascending as it should.
"""

import numpy as np

from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import (initial_curve_truth, loop_truth,
                              synthetic_loop_with_initial)

_OPTS = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25, "number_points": 300}


def _extract(mode):
    img, calibration, truth = synthetic_loop_with_initial()
    xy, info = trace_curve(img, calibration, dict(_OPTS, curve_mode=mode))
    return xy, info, truth


def _point_to_curve(xy, truth):
    """Worst and rms distance to the printed curve, in % of full scale."""
    xr, yr = np.ptp(truth[:, 0]), np.ptp(truth[:, 1])
    t = np.column_stack([truth[:, 0] / xr, truth[:, 1] / yr])
    d = np.array([np.min(np.hypot(*(t - p).T))
                  for p in np.column_stack([xy[:, 0] / xr, xy[:, 1] / yr])])
    return float(np.sqrt((d ** 2).mean()) * 100), float(d.max() * 100)


def _branch_of(xy):
    """Which of initial / descending / ascending each point sits on."""
    loop = loop_truth()
    segs = [initial_curve_truth(), loop[:len(loop) // 2], loop[len(loop) // 2:]]
    allpts = np.vstack(segs)
    xr, yr = np.ptp(allpts[:, 0]), np.ptp(allpts[:, 1])
    out = []
    for p in np.column_stack([xy[:, 0] / xr, xy[:, 1] / yr]):
        out.append(int(np.argmin([
            np.min(np.hypot(s[:, 0] / xr - p[0], s[:, 1] / yr - p[1])) for s in segs])))
    return np.array(out)


def test_the_initial_curve_is_found():
    xy, info, _truth = _extract("closed_initial")
    assert info["initial_branch_px"] > 50, (
        "no initial curve was separated from the loop")


def test_it_starts_at_the_free_end_and_ends_at_the_tip():
    """The measurement's own order: out of the origin, round, and back to the tip."""
    xy, _info, truth = _extract("closed_initial")
    xr, yr = np.ptp(truth[:, 0]), np.ptp(truth[:, 1])
    start_off = np.hypot((xy[0, 0] - truth[0, 0]) / xr, (xy[0, 1] - truth[0, 1]) / yr)
    assert start_off < 0.02, (
        f"starts {start_off * 100:.1f}% of full scale from the initial curve's free end")
    assert xy[-1, 0] > 0.98 * xy[:, 0].max(), (
        "the sequence has to end at the tip, where the field ran out, not back "
        "at the origin")


def test_the_initial_curve_comes_first():
    xy, _info, _truth = _extract("closed_initial")
    where = _branch_of(xy)
    assert where[0] == 0, "the sequence must open on the initial curve"
    # It is walked once, at the start: after the run of loop points begins, the
    # only way back onto the initial curve is the stretch it shares with a
    # branch, which is a handful of points and ambiguous by construction.
    first_loop = int(np.flatnonzero(where != 0)[0])
    assert first_loop >= 20, "the initial curve is too short to have been traced"
    assert np.count_nonzero(where[first_loop:] == 0) < 0.25 * len(xy), (
        "the trace keeps returning to the initial curve, so it is being walked "
        "as part of the loop instead of before it")


def test_the_points_are_on_the_curve():
    xy, _info, truth = _extract("closed_initial")
    rms, worst = _point_to_curve(xy, truth)
    assert rms < 1.0, f"point-to-curve rms {rms:.2f}% of full scale"
    assert worst < 2.0, f"worst point {worst:.2f}% of full scale"


def _opening_run_on_initial(xy):
    """How many points the sequence spends on the initial curve before leaving it."""
    where = _branch_of(xy)
    if where[0] != 0:
        return 0
    leave = np.flatnonzero(where != 0)
    return int(leave[0]) if leave.size else len(where)


def test_plain_closed_mode_cannot_do_it():
    """Plain closed mode cannot put the initial curve where it belongs.

    Not that closed mode misses the ink: it walks the initial curve too,
    because it is ink and the tracer covers what is there. What it cannot do is
    put it in the right PLACE: the sequence has to open on that curve and close
    at the tip, and a mode that treats the figure as one loop does neither.
    """
    xy_closed, _c, _t = _extract("closed")
    xy_new, _n, _t2 = _extract("closed_initial")

    assert _opening_run_on_initial(xy_new) >= 20, (
        "the new mode must open with a run along the initial curve")
    assert _opening_run_on_initial(xy_closed) < 20, (
        "closed mode is not supposed to be able to open on the initial curve; "
        "if it now can, this test has stopped exercising the difference")
    assert xy_closed[-1, 0] < 0.98 * xy_closed[:, 0].max(), (
        "closed mode is not supposed to end at the tip either")


def test_a_loop_without_one_falls_back():
    """No interior loose end: trace it as the loop it is, and say so."""
    from synthetic_figure import synthetic_loop
    img, calibration, _truth = synthetic_loop()
    xy, info = trace_curve(img, calibration, dict(_OPTS, curve_mode="closed_initial"))
    assert info["initial_branch_px"] == 0
    assert len(xy) == _OPTS["number_points"]
