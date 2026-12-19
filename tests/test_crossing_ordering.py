"""Does the trace WALK the curve, or only cover it?

``test_split_crossing.py`` asks whether the figure came back whole. This file
asks whether it came back in order, which is a different question and the one
the tool exists to answer: a hysteresis loop's coercivity, remanence and
enclosed area are all read branch by branch, and none of them survives a
sequence that swaps the branches over.

The distinction is not academic. Resolve a crossing as a turn instead of
straight through and the walk still reaches every part of the curve, so
coverage stays at 1.0; it is still an Eulerian trail over the same edges, so the
traced length stays at 1.0 as well. Both of the measures already in the suite
score such a trace perfect. Swept over crossing angle, 16 of 45 Lissajous
figures come out in the wrong order, and no other measure here can see it.

What does see it is matching the export against the truth **by index** rather
than to the nearest point: resample the truth to as many points as the export
has, line the two up over every rotation and both directions, and measure how
far apart corresponding points end up. See ``_ordering.sequence_error``. A
correct trace scores a few tenths of a percent, an exchange tens of percent.

The ratio b:a sets how many times the curve crosses itself (2ab - a - b), and
the phase sets at what angles, which is what governs whether thinning splits a
crossing into two three-way nodes. Both are swept. The stroke width is left at
3 px here because the failures do not depend on it and a wider stroke costs
seconds per case; ``PDIG_SWEEP=1`` runs the full grid including widths.
"""

import os

import numpy as np
import pytest

from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import (lissajous_open_truth, synthetic_alpha, synthetic_lissajous,
                              synthetic_squashed_eight)
from _ordering import path_error, sequence_error, traversal_ratio

_FULL_SCALE = (24000.0, 2.8)
_OPTS = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
         "curve_mode": "closed", "number_points": 300}

# An exchange costs tens of percent, a good trace a fraction of one, so
# anything in between is a comfortable place to draw the line. The worst case
# that passes here measures 2.3%, the best that fails 15%.
MAX_SEQ_ERR = 5.0

# Crossings that thinning splits at a shallow angle, which a split-crossing
# stage comparing the stub against a fixed multiple of the stroke width traces
# in the wrong order. The stage measures the fused region instead.
REPAIRED = [
    (2, 3, "pi/4", np.pi / 4),
    (3, 2, "pi/6", np.pi / 6),
    (3, 5, "pi/4", np.pi / 4),
    (4, 5, "0", 0.0),
]

# Figures that a fixed bound already traces in the right order. A stage that
# contracts more aggressively can break them: reaching past the length bound on
# length alone contracts across a loop tip and returns half of the figure-eight.
UNAFFECTED = [
    (1, 2, "0", 0.0),
    (1, 2, "pi/6", np.pi / 6),
    (2, 3, "0", 0.0),
    (3, 2, "0", 0.0),
]

# At these phases the figure retraces itself, so what is drawn is an open curve
# that crosses itself and not a loop. See ``lissajous_open_truth``.
RETRACED = [
    (2, 3, "pi/6", np.pi / 6),
    (3, 2, "pi/4", np.pi / 4),
    (3, 5, "0", 0.0),
]


def _trace(a, b, phi, width=3):
    img, calibration, truth = synthetic_lissajous(a=a, b=b, phi=phi, width=width)
    xy, info = trace_curve(img, calibration, dict(_OPTS))
    return xy, truth, info


def _check(a, b, phi):
    xy, truth, info = _trace(a, b, phi)
    assert info["closed"], "a Lissajous figure is a closed curve"
    rms, worst = sequence_error(xy, truth)
    ratio = traversal_ratio(xy, truth)
    assert rms < MAX_SEQ_ERR, (
        f"{b}:{a} traced out of order: {rms:.2f}% rms against the truth "
        f"sequence (worst point {worst:.2f}%), traced length {ratio:.3f} of it"
    )
    # A pairing that turns instead of crossing closes the walk into a sub-cycle,
    # and what comes back is a fraction of the curve rather than the curve. The
    # sequence error catches that too, but not in a way that says what happened.
    assert 0.95 < ratio < 1.05, f"{b}:{a} traced length is {ratio:.3f} of the curve"


@pytest.mark.parametrize("a,b,name,phi", REPAIRED,
                         ids=[f"{b}-{a}-phi{n}" for a, b, n, _ in REPAIRED])
def test_split_crossings_are_traced_in_order(a, b, name, phi):
    """Shallow crossings split by thinning are traced in order, not backward."""
    _check(a, b, phi)


@pytest.mark.parametrize("a,b,name,phi", UNAFFECTED,
                         ids=[f"{b}-{a}-phi{n}" for a, b, n, _ in UNAFFECTED])
def test_figures_that_already_worked_still_do(a, b, name, phi):
    """The safety net: contracting more must not cost a figure that was fine."""
    _check(a, b, phi)


@pytest.mark.parametrize("a,b,name,phi", RETRACED,
                         ids=[f"{b}-{a}-phi{n}" for a, b, n, _ in RETRACED])
def test_a_figure_that_retraces_itself_is_an_open_curve(a, b, name, phi):
    img, calibration, _ = synthetic_lissajous(a=a, b=b, phi=phi)
    xy, info = trace_curve(img, calibration, {**_OPTS, "curve_mode": "multivalued"})
    truth = lissajous_open_truth(a, b, phi)
    assert not info["closed"]
    rms, worst = sequence_error(xy, truth, closed=False)
    assert rms < 1.0, f"{b}:{a} out of order: {rms:.2f}% rms, worst {worst:.2f}%"
    assert 0.98 < traversal_ratio(xy, truth, closed=False) < 1.02


@pytest.mark.parametrize("k", [0.82, 0.6, 0.4, 0.25, 0.15])
def test_a_figure_eight_is_walked_in_order_at_every_angle(k):
    """One crossing, whose two nodes are each the two ends of a whole lobe."""
    img, calibration, truth = synthetic_squashed_eight(k)
    xy, info = trace_curve(img, calibration, dict(_OPTS))
    assert info["closed"]
    error = path_error(xy, truth, scale=_FULL_SCALE)
    assert error < 1.0, f"k={k} out of order: path error {error:.2f}%"


def test_an_open_curve_walks_its_loop_the_right_way_round():
    img, calibration, truth = synthetic_alpha()
    xy, info = trace_curve(img, calibration, {**_OPTS, "curve_mode": "multivalued"})
    assert not info["closed"]
    error = path_error(xy, truth, closed=False, scale=_FULL_SCALE)
    assert error < 1.0, f"out of order: path error {error:.2f}%"


@pytest.mark.skipif(not os.environ.get("PDIG_SWEEP"),
                    reason="full crossing sweep; set PDIG_SWEEP=1 (about 4 minutes)")
def test_full_sweep():
    """Every ratio, phase and stroke width, reported as a table rather than a pass.

    The grid the fast tests are drawn from. It is not run by default because it
    costs seconds per figure, but it is what any change to the crossing stages
    should be measured on.
    """
    bad = []
    for a, b in ((1, 2), (2, 3), (3, 2), (3, 5), (4, 5)):
        for name, phi in (("0", 0.0), ("pi/6", np.pi / 6), ("pi/4", np.pi / 4)):
            for width in (3, 7, 11):
                xy, truth, _info = _trace(a, b, phi, width)
                rms, _worst = sequence_error(xy, truth)
                if rms >= MAX_SEQ_ERR:
                    bad.append(f"{b}:{a} phi={name} w={width}: {rms:.1f}%")
    # Three of the ratio and phase pairs are retraced figures, which no closed
    # walk can match, at three widths each.
    assert len(bad) <= 9, "figures out of order:\n" + "\n".join(bad)
