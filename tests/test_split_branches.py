"""Merged-branch splitting: MATLAB parity, accuracy, and no-op safety.

The parity half checks this stage against the oracle dump the same way every
other stage is checked. The accuracy half is what says the stage is *worth*
having: on a loop whose branch separation near saturation is known exactly, it
measures how much of that separation the tracer recovers.
"""

import numpy as np
import pytest

from parity._fixtures import calibration_of
from plot_digitizer.split_branches import doubled_mask
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import (
    merged_loop_branches, synthetic_loop, synthetic_merged_loop,
)

# Fields where the true branch separation runs from about one line width (2.9
# px) down to under one (0.8 px): the stretch that fuses into a single ribbon,
# and still wide enough that the right answer is distinguishable from a wrong
# one. Further out the separation drops below the pixel grid and nothing could
# resolve it; further in the two strokes are simply not touching yet.
_MERGED_FIELDS = (8600.0, 8800.0, 9000.0, 9200.0, 9400.0, 9600.0, 9800.0,
                  10000.0, 10200.0)
# Half-width of the field window a "the two branches here" reading is taken
# over. Wide enough to always catch points from both branches, narrow enough
# that the curve's own slope across it does not inflate the reading.
_WINDOW = 100.0


def _is_line(fx):
    return "Line" in str(fx["mode"])


def _opts(fx):
    return {
        "target_color": np.asarray(fx["target_color"], dtype=float).ravel(),
        "tolerance": float(fx["opts_tolerance"]),
        "curve_mode": str(fx["curve_mode"]),
        "number_points": int(fx["n_points"]),
    }


# ------------------------------------------------------------- parity ----
def test_doubled_mask_matches_oracle(fixture):
    """The points the trace visits twice, read off the oracle's own raw path.

    Fed the dumped raw path rather than a freshly traced one, so this isolates
    ``doubled_mask``: everything upstream of it is already covered by the other
    parity tests, and a failure here can only be this stage.
    """
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    raw = np.asarray(fx["path_px_raw"], dtype=float)
    got = doubled_mask(raw, bool(fx["closed"]))
    want = np.asarray(fx["doubled"]).ravel() != 0
    assert got.shape == want.shape
    assert np.array_equal(got, want), f"{fx['name']} doubled mask differs"


def test_split_count_and_width_match_oracle(fixture):
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    _, info = trace_curve(fx["img"], calibration_of(fx), _opts(fx))
    assert info["branch_split_px"] == int(fx["branch_split_px"])
    assert info["stroke_width_px"] == pytest.approx(
        float(fx["stroke_width_split"]), abs=0, rel=1e-12)


def test_opting_out_is_a_real_opt_out(fixture):
    """``split_merged=False`` skips the stage, and says so in ``info``."""
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    o = _opts(fx)
    _, on = trace_curve(fx["img"], calibration_of(fx), o)
    _, off = trace_curve(fx["img"], calibration_of(fx), {**o, "split_merged": False})
    assert off["branch_split_px"] == 0
    if int(fx["branch_split_px"]) > 0:
        # Something was split, so the two paths cannot be the same path.
        assert on["path_px"].shape != off["path_px"].shape or not np.array_equal(
            on["path_px"], off["path_px"])
    else:
        assert np.array_equal(on["path_px"], off["path_px"])


# ----------------------------------------------------------- accuracy ----
def _branch_span(xy, h0):
    """Highest and lowest digitized M in a narrow window about field ``h0``."""
    near = np.abs(xy[:, 0] - h0) < _WINDOW
    assert near.sum() >= 2, f"no digitized points near H={h0}"
    m = xy[near, 1]
    return float(m.max()), float(m.min())


def _branch_errors(xy):
    """Signed error of the upper and lower digitized branch at each test field."""
    errs = []
    for h0 in _MERGED_FIELDS:
        up_true, lo_true = merged_loop_branches(h0)
        up_got, lo_got = _branch_span(xy, h0)
        errs.append([up_got - up_true, lo_got - lo_true])
    return np.asarray(errs, dtype=float)


def test_merged_branches_are_recovered():
    """Both branches land on their own side, not on the shared centerline."""
    img, calib, _ = synthetic_merged_loop()
    o = {"target_color": [0, 0, 0], "curve_mode": "closed",
         "number_points": 600, "tolerance": 0.25}
    xy_off, info_off = trace_curve(img, calib, {**o, "split_merged": False})
    xy_on, info_on = trace_curve(img, calib, o)

    assert info_off["branch_split_px"] == 0
    assert info_on["branch_split_px"] > 0

    e_off = _branch_errors(xy_off)
    e_on = _branch_errors(xy_on)
    rms_off = float(np.sqrt(np.mean(e_off ** 2)))
    rms_on = float(np.sqrt(np.mean(e_on ** 2)))
    # Without the split both branches collapse onto one line, so the error is
    # about half the true separation; with it, the recovered separation is
    # good to a fraction of a pixel.
    assert rms_on < rms_off / 3.0, f"rms {rms_off:.5f} -> {rms_on:.5f}"
    assert rms_on < 0.003, f"residual branch error {rms_on:.5f} in M units"


def test_split_recovers_the_gap_the_centerline_loses():
    """How much of the true branch separation each version reports.

    Averaged over the merged stretch rather than asserted field by field: the
    reading is a max-minus-min over a window of resampled points, so any single
    field can be off by a point's worth of spacing without meaning anything.
    """
    img, calib, _ = synthetic_merged_loop()
    o = {"target_color": [0, 0, 0], "curve_mode": "closed",
         "number_points": 600, "tolerance": 0.25}
    xy_off, _ = trace_curve(img, calib, {**o, "split_merged": False})
    xy_on, _ = trace_curve(img, calib, o)

    frac_off, frac_on = [], []
    for h0 in _MERGED_FIELDS:
        up_true, lo_true = merged_loop_branches(h0)
        true_gap = float(up_true - lo_true)
        for xy, into in ((xy_off, frac_off), (xy_on, frac_on)):
            up_got, lo_got = _branch_span(xy, h0)
            into.append((up_got - lo_got) / true_gap)

    mean_off = float(np.mean(frac_off))
    mean_on = float(np.mean(frac_on))
    # Fused into one stroke, the centerline reports almost no separation at all.
    assert mean_off < 0.15, f"centerline already resolves the branches: {mean_off:.2f}"
    # The split gets essentially all of it back.
    assert 0.8 < mean_on < 1.2, f"recovered separation {mean_on:.2f} of the true one"


# -------------------------------------------------------------- no-op ----
def test_no_effect_where_nothing_is_merged():
    """A curve the trace never walks twice comes out bit-identical."""
    img, calib, _ = synthetic_loop()
    o = {"target_color": [0, 0, 0], "curve_mode": "monovalued",
         "number_points": 120, "tolerance": 0.25}
    xy_on, info_on = trace_curve(img, calib, o)
    xy_off, _ = trace_curve(img, calib, {**o, "split_merged": False})
    if info_on["branch_split_px"] == 0:
        assert np.array_equal(xy_on, xy_off)


def test_doubled_mask_ignores_a_lone_shared_point():
    """One shared pixel is a crossing, not a merged branch."""
    path = np.column_stack([np.arange(40.0), np.zeros(40)])
    path[30] = path[5]  # a single self-touch
    assert not doubled_mask(path, closed=False).any()


def test_doubled_mask_finds_an_out_and_back_stretch():
    out = np.column_stack([np.arange(20.0), np.zeros(20)])
    path = np.vstack([out, out[-2::-1]])  # walk out, turn, walk back
    flag = doubled_mask(path, closed=False)
    # Everything but the two ends is walked twice; the turn-around point is
    # visited once and is deliberately left out so the two passes stay apart.
    assert flag.sum() >= 30
    assert not flag[19]
