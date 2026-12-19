"""An open curve that nearly closes: the hardest ordering case, and the one
where getting it wrong invents data.

A polarization-vs-field figure prints its loop as an OPEN stroke, from the
remanent state at H = 0 out to +Hmax, round to -Hmax and back to H = 0, with the
two ends stopping short of each other. That is what "multivalued" mode means:
open, but doubling back in x, so neither the monovalued rule (sort by x) nor the
closed-loop rule (rotate to the conventional tip) applies.

Two things can go wrong on exactly this shape, and both are silent: the export
looks like a hundred perfectly ordinary rows either way:

* Rotating the traversal to start at the curve's south-west corner, as if it
  were a cycle, moves the cut into its middle and leaves the severed tail
  joined to the old head by a straight line across empty page.
  Arc-length resampling then spreads points evenly along that line, so a run of
  the export is fabricated: points at coordinates no ink supports.
* Where the two branches fuse before meeting at the tip, a traversal that splits
  the curve in two and keeps the longer half drops the rest, including the
  loop's maximum, which is generally the most-read number on the figure.

The assertions below are about the ink: every point on it, and the extremes of
the drawing actually reached.
"""

import numpy as np
import pytest

from plot_digitizer.color_mask import color_mask
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import synthetic_open_loop

OPTS = {
    "target_color": [0.0, 0.0, 0.0],
    "curve_mode": "multivalued",
    "number_points": 100,
    "tolerance": 0.25,
}


@pytest.fixture(scope="module")
def traced():
    image, calibration, truth = synthetic_open_loop()
    xy, info = trace_curve(image, calibration, dict(OPTS, first_point="x0"))
    return image, calibration, truth, np.asarray(xy, dtype=float), info


def _distance_to_ink(image, calibration, xy):
    """Each extracted point's distance, in pixels, to the nearest inked pixel."""
    mask = color_mask(image, OPTS["target_color"], OPTS["tolerance"])
    rows, cols = np.nonzero(mask)
    ink = np.column_stack([cols + 1.0, rows + 1.0])   # 1-based [x, y]
    px = np.asarray(calibration["px"], dtype=float)
    data = np.asarray(calibration["data"], dtype=float)
    # The calibration is a per-axis affine map; invert it to reach image pixels.
    sx = (px[1, 0] - px[0, 0]) / (data[1, 0] - data[0, 0])
    sy = (px[1, 1] - px[0, 1]) / (data[1, 1] - data[0, 1])
    qx = px[0, 0] + (xy[:, 0] - data[0, 0]) * sx
    qy = px[0, 1] + (xy[:, 1] - data[0, 1]) * sy
    d2 = ((qx[:, None] - ink[None, :, 0]) ** 2
          + (qy[:, None] - ink[None, :, 1]) ** 2)
    return np.sqrt(d2.min(axis=1))


def test_every_extracted_point_sits_on_the_drawn_curve(traced):
    """No point may be anywhere the figure has no ink.

    Half a stroke width plus a pixel of leeway: the trace runs down the
    skeleton, so the honest error is the raster's own, not the distance to the
    nearest edge of a straight line drawn across the page.
    """
    image, calibration, _, xy, _ = traced
    d = _distance_to_ink(image, calibration, xy)
    assert d.max() <= 3.0, f"{int((d > 3.0).sum())} of {len(d)} points are off the curve"


def test_the_trace_reaches_both_tips(traced):
    """The extremes are the numbers a reader takes off a loop.

    Losing one is losing the result, not losing precision: without rejoining
    the cusp-split pieces this figure stops at 0.62 of its own maximum field,
    with nothing in the output to say so.
    """
    _, _, truth, xy, _ = traced
    assert xy[:, 0].max() >= 0.97 * truth[:, 0].max()
    assert xy[:, 0].min() <= 0.97 * truth[:, 0].min()
    assert xy[:, 1].max() >= 0.97 * truth[:, 1].max()
    assert xy[:, 1].min() <= 0.97 * truth[:, 1].min()


def test_the_sequence_is_cut_at_an_end_not_in_the_middle(traced):
    """Both ends of an open curve are ends of the DRAWING.

    Here both of them sit at H = 0, which is also where the requested first
    point is, so this passes only if the sequence begins at a real end rather
    than at whichever interior sample happened to be nearest.
    """
    _, _, truth, xy, _ = traced
    ends = truth[[0, -1], :]
    for q in (xy[0], xy[-1]):
        assert np.abs(ends[:, 0] - q[0]).min() < 0.02 * np.ptp(truth[:, 0])


def test_the_first_point_setting_picks_the_end_nearest_x_zero(traced):
    _, _, _, xy, _ = traced
    assert abs(xy[0, 0]) <= abs(xy[-1, 0])


def test_no_two_consecutive_points_collapse_onto_each_other():
    """Arc-length resampling promises evenly spaced points.

    A traversal that doubles back over a stretch it has already walked spends
    two samples where it should spend one, and they come out as a visible pair
    on the plot. A little of that is unavoidable at a fused tip, which really is
    walked twice; a lot of it means the traversal took a detour it should not
    have.
    """
    image, calibration, truth = synthetic_open_loop()
    xy, _ = trace_curve(image, calibration, dict(OPTS, first_point="auto"))
    xy = np.asarray(xy, dtype=float)
    scale = np.array([np.ptp(truth[:, 0]), np.ptp(truth[:, 1])])
    step = np.hypot(*((np.diff(xy, axis=0) / scale).T))
    assert (step < 0.1 * np.median(step)).sum() <= 2
