"""Tip extension: MATLAB parity, accuracy, and no-op safety.

The parity half checks the stage against the oracle dump the same way every
other stage is checked. The accuracy half is what says the stage is *worth*
having: on a loop whose tips are known exactly, it measures how close the
exported curve gets to them, with the stage on and off.
"""

import numpy as np
import pytest

from parity._fixtures import calibration_of
from plot_digitizer.tip_reach import turnaround_indices
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import (
    CUSP_HMAX, cusp_loop_tip, synthetic_cusped_loop, synthetic_loop,
)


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
def test_turnarounds_match_oracle(fixture):
    """The tips found, and the outward direction of each.

    Fed the dumped raw path rather than a freshly traced one, so this isolates
    the detector: everything upstream is covered by the other parity tests, and
    a failure here can only be this stage.
    """
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    raw = np.asarray(fx["path_px_raw"], dtype=float)
    idx, dirs = turnaround_indices(raw, bool(fx["closed"]),
                                   1.5 * float(fx["stroke_width"]))
    want_idx = np.atleast_1d(np.asarray(fx["tip_idx"]).ravel()).astype(np.int64)
    want_dirs = np.asarray(fx["tip_dirs"], dtype=float).reshape(-1, 2)
    # MATLAB indexes from 1.
    assert np.array_equal(idx + 1, want_idx), f"{fx['name']} tip indices differ"
    assert np.allclose(dirs, want_dirs, atol=0, rtol=1e-12), \
        f"{fx['name']} tip directions differ"


def test_extended_path_matches_oracle(fixture):
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    _, info = trace_curve(fx["img"], calibration_of(fx), _opts(fx))
    assert info["tips_extended"] == int(fx["tips_extended"])
    assert info["tip_extend_px"] == pytest.approx(
        float(fx["tip_extend_px"]), abs=0, rel=1e-12)


# ----------------------------------------------------------- accuracy ----
def test_export_reaches_the_tip():
    """The exported curve gets to the tip, and did not before.

    Both tips of a drawn loop are end caps: thinning stops half a stroke short
    of one, and equal arc-length spacing then almost never puts a sample on
    what is left. Measured on the tip's own axis, in pixels, so the number
    means the same thing whatever the figure's scale.
    """
    rgb, calib, _ = synthetic_cusped_loop(width=5)
    tip = cusp_loop_tip()
    base = {"curve_mode": "closed", "number_points": 200, "target_color": (0, 0, 0)}
    px_per_unit = 740.0 / 24000.0     # the synthetic page's own x scale

    off, _ = trace_curve(rgb, calib, {**base, "extend_tips": False})
    on, info = trace_curve(rgb, calib, base)

    short_off = (tip[0] - off[:, 0].max()) * px_per_unit
    short_on = (tip[0] - on[:, 0].max()) * px_per_unit
    assert short_off > 1.0, (
        f"nothing to fix: the plain trace already reaches the tip "
        f"({short_off:.2f} px short)")
    assert abs(short_on) < 0.75, f"tip still {short_on:.2f} px out"
    assert info["tips_extended"] >= 1


def test_a_sample_lands_on_the_tip():
    """Not just near the tip: exactly on it.

    Equal spacing leaves the tip between two samples, which cuts the corner
    off. The nearest sample is pulled onto the tip instead, so the point the
    user reads off as "the tip" is the tip.
    """
    rgb, calib, _ = synthetic_cusped_loop(width=5)
    xy, _ = trace_curve(rgb, calib, {"curve_mode": "closed", "number_points": 200,
                                     "target_color": (0, 0, 0)})
    # Sample spacing along x near the tip, as the scale to judge "on it".
    k = int(np.argmax(xy[:, 0]))
    neighbors = [xy[(k - 1) % len(xy), 0], xy[(k + 1) % len(xy), 0]]
    spacing = max(abs(xy[k, 0] - n) for n in neighbors)
    assert xy[k, 0] > CUSP_HMAX - 0.15 * spacing, (
        "the extreme sample sits well inside the tip, so spacing still cuts "
        "the corner")


def test_no_ink_beyond_means_no_move():
    """A stage that only acts where the ink says so.

    `synthetic_loop` saturates so hard that its branches close to a fraction of
    a pixel long before the tip, so the tip is a plain stroke end with nothing
    unvisited beyond it. Whatever the stage does there must be small: a tip
    cannot be shifted by more than the cap it was reading.
    """
    rgb, calib, _ = synthetic_loop()
    base = {"curve_mode": "closed", "number_points": 200, "target_color": (0, 0, 0)}
    off, _ = trace_curve(rgb, calib, {**base, "extend_tips": False})
    on, info = trace_curve(rgb, calib, base)
    assert off.shape == on.shape
    px_per_unit = 740.0 / 24000.0
    moved = np.max(np.abs(on[:, 0] - off[:, 0])) * px_per_unit
    assert moved < 4.0, f"points moved {moved:.2f} px with no ink to justify it"


def test_opting_out_is_a_real_opt_out(fixture):
    """``extend_tips=False`` skips the stage, and says so in ``info``."""
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    o = _opts(fx)
    _, off = trace_curve(fx["img"], calibration_of(fx), {**o, "extend_tips": False})
    assert off["tips_extended"] == 0
    assert off["tip_extend_px"] == 0.0

