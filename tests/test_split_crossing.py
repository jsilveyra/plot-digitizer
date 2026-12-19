"""Crossings that thinning splits into two three-way junctions.

Thinning reduces a crossing to one four-way junction only when the two strokes
meet close to square. At a shallower angle their ink fuses before the
centerlines do, and the medial axis of that fused diamond is a short bar: the
crossing arrives at the tracer as TWO three-way junctions joined by a stub of a
few pixels.

The straight-through pairing cannot see through that stub. Four branches have to
cross via a segment with two ends, so each is paired with the stub rather than
with the branch opposite it, and which branch takes which copy of it is settled
by enumeration order, separately at each of the two junctions. Where both choose
the same side the branches are joined the short way round and each pair closes
into a cycle of its own; the tracer keeps the longest single cycle and the rest
is gone.

A figure-eight is the sharpest case there is, and the reason this file draws
one. Its single crossing IS its topology, so the two cycles are its two lobes
and the trace comes back as half the figure: on the 192 px raster here, the
lower lobe loses to the upper by 1.1 px in 346. A curve with ten
crossings hides the identical error, because the piece split off is small enough
that discarding it barely shows.
"""

import numpy as np

from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import synthetic_lissajous

_OPTS = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
         "curve_mode": "closed", "number_points": 300}

# Whether a crossing splits depends on the stroke width relative to the FIGURE,
# not on either alone: the strokes fuse over a fixed multiple of their own width
# while the curve they belong to is however large it is drawn. On this page the
# figure-eight spans some 600 px, so a stroke of 11 puts the ratio at about
# 1:55, the ratio of a 166 px loop drawn with a 3.7 px stroke. Below about 9
# the crossing resolves on its own, which is the whole content of the advice
# to enlarge the source figure.
_FUSED = 11


def _covered(xy, truth):
    """Fraction of the true curve with an exported point near it.

    Not RMS: a trace that walks half the figure and stops is exactly on the
    curve everywhere it went, so its residual is small and says nothing. What
    has to be measured is whether the points are spread over the whole of it.
    """
    xr = truth[:, 0].max() - truth[:, 0].min()
    yr = truth[:, 1].max() - truth[:, 1].min()
    d = np.hypot((truth[:, None, 0] - xy[None, :, 0]) / xr,
                 (truth[:, None, 1] - xy[None, :, 1]) / yr)
    return float(np.mean(d.min(axis=1) < 0.05))


def _trace(img, calibration, merge):
    """Trace with the contraction on, or with it disabled."""
    opts = dict(_OPTS)
    if merge:
        return trace_curve(img, calibration, opts)
    import sys
    tc = sys.modules["plot_digitizer.trace_curve"]
    real = tc.trace_skeleton_path
    # Both halves of the stage, not just the length rule: a stub past that
    # bound is caught by the geometric test instead (see
    # junction_pairing), and leaving that on would repair the very figure this
    # switch exists to break.
    tc.trace_skeleton_path = lambda skel, o=None: real(
        skel, dict(o or {}, node_merge_px=0, stroke_px=0.0))
    try:
        return trace_curve(img, calibration, opts)
    finally:
        tc.trace_skeleton_path = real


def test_figure_eight_is_traced_whole():
    """One crossing must not cost half the curve."""
    img, calibration, truth = synthetic_lissajous(a=1, b=2, width=_FUSED)
    xy, info = _trace(img, calibration, merge=True)

    assert info["closed"], "a Lissajous figure is a closed curve"
    assert _covered(xy, truth) > 0.97, (
        f"only {_covered(xy, truth):.2f} of the figure-eight was traced")
    # Both lobes, stated the blunt way: the trace has to reach both extremes in
    # y, and half the figure is exactly what going only one way round loses.
    assert xy[:, 1].min() < 0.8 * truth[:, 1].min()
    assert xy[:, 1].max() > 0.8 * truth[:, 1].max()


def test_the_crossing_is_contracted():
    """The split crossing is put back as one node, and the figure is whole."""
    img, calibration, truth = synthetic_lissajous(a=1, b=2, width=_FUSED)
    on, info = _trace(img, calibration, merge=True)

    assert info["graph"]["n_crossings_merged"] >= 1, (
        "the crossing should have been split by thinning and contracted back")
    assert _covered(on, truth) > 0.97


def test_more_crossings_still_trace():
    """Ratios with more crossings than the figure-eight, which must not regress."""
    for a, b in ((2, 3), (3, 5)):
        img, calibration, truth = synthetic_lissajous(a=a, b=b)
        xy, _ = _trace(img, calibration, merge=True)
        assert _covered(xy, truth) > 0.97, (
            f"{b}:{a} traced {_covered(xy, truth):.2f} of the curve")


def test_a_curve_with_no_crossings_is_untouched():
    """The safety guarantee: nothing to contract, nothing changes."""
    img, calibration, truth = synthetic_lissajous(a=1, b=1, phi=np.pi / 4)
    off, _ = _trace(img, calibration, merge=False)
    on, info = _trace(img, calibration, merge=True)

    assert info["graph"]["n_crossings_merged"] == 0
    assert np.allclose(off, on), "an ellipse has no crossing to repair"
    assert _covered(on, truth) > 0.97
