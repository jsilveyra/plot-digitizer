"""Rejoining a curve that another curve is drawn on top of.

In a multi-curve figure whatever is plotted last covers what came before, so
the curve underneath is simply not in the image where they cross. Its color
mask arrives in pieces and the tracer, which keeps the largest, stops at the
first crossing. On a real paper figure that returns the upper right quarter of
a hysteresis loop, with every point of it correctly on the curve.

Two properties matter, and they pull against each other:

* where a crossing really has covered the stroke, the pieces must be rejoined;
* where nothing crosses the curve, nothing may change. That one is the safety
  guarantee for turning this on by default, and it is checked here against a
  clean loop and in tests/test_trace_curve_parity.py against the MATLAB oracle.
"""

import numpy as np
import pytest

from plot_digitizer.connected_components import connected_components
from plot_digitizer.dash_bridge import _skeleton_leaves
from plot_digitizer.occlusion_bridge import (_covered_fraction, _curved_bridge, _trim_tips,
                                             bridge_occlusions, other_ink_mask)
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import synthetic_loop, synthetic_occluded_loop

_OPTS = {"target_color": [0.0, 0.0, 0.0], "tolerance": 0.25,
         "curve_mode": "closed", "number_points": 200}


def _x_cover(xy, truth):
    return (xy[:, 0].max() - xy[:, 0].min()) / (truth[:, 0].max() - truth[:, 0].min())


def test_a_covered_crossing_is_rejoined():
    """Wide crossings must not truncate the trace."""
    img, calibration, truth = synthetic_occluded_loop(width=27)
    off, _ = trace_curve(img, calibration, dict(_OPTS, bridge_occluded=False))
    on, info = trace_curve(img, calibration, dict(_OPTS, bridge_occluded=True))

    # Dash bridging alone stops at the first covered crossing, about 0.63 of
    # the range here; with the crossings rejoined the loop comes back whole.
    assert _x_cover(off, truth) < 0.7, "the figure should defeat dash bridging alone"
    assert _x_cover(on, truth) > _x_cover(off, truth) + 0.15, (
        f"bridging recovered {_x_cover(on, truth):.2f} of the range, "
        f"barely more than {_x_cover(off, truth):.2f} without it")


def test_a_clean_curve_is_untouched():
    """Nothing crosses this one, so the pass must find nothing to do.

    This is what lets it default to on. Bit-identical, not merely close.
    """
    img, calibration, _ = synthetic_loop()
    off, _ = trace_curve(img, calibration, dict(_OPTS, bridge_occluded=False))
    on, _ = trace_curve(img, calibration, dict(_OPTS, bridge_occluded=True))
    np.testing.assert_array_equal(off, on)


def test_a_dash_gap_is_not_treated_as_an_occlusion():
    """Blank page between two dashes is not evidence of anything.

    The distinction this whole pass rests on: an occluded gap is full of some
    other curve's ink, a dash gap is empty. Reaching across the second one is a
    guess, and guessing is the Dash gap setting's job, not this one's.
    """
    img, calibration, _ = synthetic_loop(dashed=True)
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[(np.asarray(img) < 128).all(axis=2)] = True
    bridged, n = bridge_occlusions(mask, img, roi_diag=900.0)
    assert n == 0, f"bridged {n} dash gaps as if they were occlusions"
    np.testing.assert_array_equal(mask, bridged)


def test_other_ink_is_neither_page_nor_the_target():
    img, _, _ = synthetic_occluded_loop(width=21)
    target = (np.asarray(img) < 128).all(axis=2)      # the black loop
    other = other_ink_mask(img, target)
    assert not (other & target).any(), "the target's own pixels are not other ink"
    # The red crossings are, and there are plenty of them.
    red = (np.asarray(img)[:, :, 0] > 150) & (np.asarray(img)[:, :, 1] < 100)
    assert other[red].mean() > 0.9
    # Blank page is not.
    page = (np.asarray(img) > 250).all(axis=2)
    assert other[page].mean() == pytest.approx(0.0, abs=1e-6)


def test_a_curve_hidden_where_it_bends_is_rejoined_along_an_arc():
    """The straight chord runs off the covering ink; the arc through it does not."""
    mask = np.zeros((80, 80), dtype=bool)
    mask[49:52, 2:11] = True
    mask[49:52, 60:69] = True
    p1, p2 = np.array([50.0, 10.0]), np.array([50.0, 60.0])
    u1 = np.array([-0.5, 1.0]) / np.hypot(0.5, 1.0)
    u2 = np.array([-0.5, -1.0]) / np.hypot(0.5, 1.0)
    t = np.linspace(0, 1, 400)[:, None]
    d = 50.0
    arc = ((2 * t ** 3 - 3 * t ** 2 + 1) * p1 + (t ** 3 - 2 * t ** 2 + t) * d * u1
           + (-2 * t ** 3 + 3 * t ** 2) * p2 + (t ** 3 - t ** 2) * d * (-u2))
    cover = np.zeros_like(mask)
    for r, c in np.round(arc).astype(int):
        cover[r - 2:r + 3, c - 2:c + 3] = True
    cover &= ~mask
    assert _covered_fraction(cover, mask, p1, p2) < 0.6
    out = mask.copy()
    assert _curved_bridge(out, cover, mask, p1, p2, u1, u2, 0.6)
    assert connected_components(out)[1].size == 1
    assert not _curved_bridge(mask.copy(), np.zeros_like(cover), mask, p1, p2, u1, u2, 0.6)


def test_trim_tips_drops_a_short_side_tip_and_keeps_the_stroke():
    skel = np.zeros((30, 60), dtype=bool)
    skel[15, 5:55] = True
    skel[14, 30] = skel[13, 31] = True
    out = _trim_tips(skel, 4.0)
    labels, _ = connected_components(out)
    pts, _ = _skeleton_leaves(out, labels)
    assert sorted(map(tuple, pts.astype(int))) == [(15, 5), (15, 54)]
