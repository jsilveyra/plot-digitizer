"""The plot region of a figure whose axes are lines rather than a closed frame.

L-shaped axes and axes crossing at the origin are both common, and both leave
``detect_axes_frame`` with a box of no height or width. The region then comes
from the two axis lines, so it covers the plot wherever the reference points
were placed. Only a figure with no axis lines at all falls back to the box
spanned by the reference points.
"""

import numpy as np
import pytest

from plot_digitizer.plot_roi import plot_roi
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import BOX, XLIM, YLIM, synthetic_axes_loop

_SCALE = np.array([XLIM[1] - XLIM[0], YLIM[1] - YLIM[0]])


# synthetic_figure draws ticks on all four sides of the plot unless told
# otherwise, so L-shaped axes with outward ticks also carry ticks on the two
# sides that have no axis line, and those continue each axis past its far end.
# "axes" puts ticks on the left and bottom only, where nothing continues them.
_AXES = [("box", "in", "all"), ("box", "out", "all"), ("spines", "in", "all"),
         ("spines", "out", "all"), ("spines", "out", "axes"), ("origin", "none", "all")]


@pytest.mark.parametrize("frame,ticks,sides", _AXES)
def test_region_covers_the_plot_wherever_the_reference_points_are(frame, ticks, sides):
    img, calibration, _ = synthetic_axes_loop(frame, ticks=ticks, tick_sides=sides)
    roi = plot_roi(img, calibration, 0.08)
    left, right, top, bottom = BOX
    # Within a few pixels of the plot box on every side, axis lines excluded.
    # Outward ticks at a corner continue the other axis past it, which must
    # not carry the region, and the axis with it, beyond the corner.
    assert left < roi[0] <= left + 5 and right - 5 <= roi[1] < right
    assert top < roi[2] <= top + 5 and bottom - 5 <= roi[3] < bottom


def test_without_axis_lines_the_reference_points_bound_the_region():
    img, calibration, _ = synthetic_axes_loop("none")
    roi = plot_roi(img, calibration, 0.08)
    px = np.asarray(calibration["px"])
    span_x = px[:, 0].max() - px[:, 0].min()
    assert roi[0] == pytest.approx(px[:, 0].min() - 0.08 * span_x)
    assert roi[1] == pytest.approx(px[:, 0].max() + 0.08 * span_x)


@pytest.mark.parametrize("frame,ticks", [("spines", "in"), ("spines", "out"),
                                         ("origin", "none")])
def test_loop_on_axis_lines_is_traced_whole_from_inner_reference_points(frame, ticks):
    img, calibration, truth = synthetic_axes_loop(frame, ticks=ticks)
    xy, _ = trace_curve(img, calibration, {
        "target_color": (0, 0, 0), "curve_mode": "closed", "number_points": 300,
    })
    d = np.hypot(*((truth[:, None, :] - xy[None, :, :]) / _SCALE).transpose(2, 0, 1))
    covered = (d.min(axis=1) < 0.01).mean()
    assert covered > 0.97, f"only {covered:.1%} of the loop recovered"
