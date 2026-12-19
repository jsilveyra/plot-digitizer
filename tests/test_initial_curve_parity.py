"""A loop drawn with its initial curve must trace the same way in both editions.

``closed_initial`` is the most involved of the curve modes: the initial curve is
found, its ink painted out, the loop traced as though it had never been there,
and the two put back together, which means the figure goes through the tracer
twice and through a join that has to pick the right one of two near-parallel
branches. Every one of those steps is a place the two ports could drift.

The figure is read from a file rather than drawn twice. Both editions can draw
it, but only identical pixels make the comparison mean anything, so
``parity/fixtures/support/loop_initial.png`` is the input to both and
``loop_initial.json`` carries the axes and the settings. The MATLAB side's
answer comes from ``parity/matlab/initial_curve_dump.m``.

The traced path is held to be **bit-identical**, as the other line-tracing
parity checks are; the resampled output is held to 1e-9, resampling never having
been bit-exact between the two.
"""

import json
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = os.path.join(os.path.dirname(HERE), "parity", "fixtures", "support")
FIGURE = os.path.join(SUPPORT, "loop_initial.png")
SPEC = os.path.join(SUPPORT, "loop_initial.json")
DUMP = os.path.join(SUPPORT, "loop_initial.mat")


@pytest.fixture(scope="module")
def traced():
    """What each edition makes of the same figure."""
    for path in (FIGURE, SPEC, DUMP):
        if not os.path.isfile(path):
            pytest.skip(f"no {os.path.basename(path)}; "
                        "regenerate with parity/matlab/initial_curve_dump.m")
    pytest.importorskip("PIL", reason="Pillow reads the figure")
    import scipy.io as sio
    from PIL import Image

    from plot_digitizer.trace_curve import trace_curve

    with open(SPEC, encoding="utf-8") as fh:
        spec = json.load(fh)
    img = np.asarray(Image.open(FIGURE).convert("RGB"))
    xy, info = trace_curve(img, spec["calibration"], spec["opts"])
    return xy, info, sio.loadmat(DUMP, squeeze_me=True), spec


def test_the_traced_path_is_bit_identical(traced):
    _, info, matlab, _ = traced
    ours = np.asarray(info["path_px"], dtype=float)
    theirs = np.atleast_2d(np.asarray(matlab["path_px"], dtype=float))
    assert ours.shape == theirs.shape, f"{ours.shape} against {theirs.shape}"
    assert np.array_equal(ours, theirs), "the traced path differs"


def test_the_same_ink_is_read_as_the_initial_curve(traced):
    _, info, matlab, _ = traced
    assert int(info["initial_branch_px"]) == int(matlab["initial_branch_px"])
    # An open sequence: it ends where the measurement ended, not where it began.
    assert bool(info["closed"]) is False and not bool(matlab["closed"])


def test_the_tolerance_and_stroke_agree(traced):
    _, info, matlab, _ = traced
    assert float(info["tolerance_used"]) == float(matlab["tolerance_used"])
    assert float(info["stroke_width_px"]) == float(matlab["stroke_width_px"])


def test_the_resampled_points_agree(traced):
    xy, _, matlab, _ = traced
    ours = np.asarray(xy, dtype=float)
    theirs = np.atleast_2d(np.asarray(matlab["xy"], dtype=float))
    assert ours.shape == theirs.shape
    worst = np.max(np.abs(ours - theirs))
    assert worst < 1e-9, f"worst difference {worst:.3g}"


def test_it_starts_on_the_initial_curve_and_ends_at_the_tip(traced):
    """The measurement's own order, which is the whole point of the mode.

    Out of the free end near the origin, into the loop, round it, and back to
    the tip it first climbed to. A plain closed-loop trace has nowhere to put
    the initial curve at all.
    """
    xy, info, _, spec = traced
    xy = np.asarray(xy, dtype=float)
    x_span = xy[:, 0].max() - xy[:, 0].min()

    assert abs(xy[0, 0]) < 0.02 * x_span, "the sequence does not start near the origin"
    assert xy[-1, 0] > 0.45 * x_span, "the sequence does not end at the tip"
    assert len(xy) == spec["opts"]["number_points"]
    # The stretch the initial curve shares with the ascending branch is walked
    # twice, so the path is longer than the branch and the loop laid end to end
    # would be if neither were revisited.
    assert len(info["path_px"]) > 2 * int(info["initial_branch_px"])


def test_the_checked_in_figure_is_the_one_the_generator_draws():
    """The fixture and tests/synthetic_figure.py must not drift apart."""
    pytest.importorskip("PIL", reason="Pillow reads the figure")
    from PIL import Image

    from synthetic_figure import synthetic_loop_with_initial

    drawn, calibration, _ = synthetic_loop_with_initial()
    stored = np.asarray(Image.open(FIGURE).convert("RGB"))
    assert np.array_equal(np.asarray(drawn), stored), \
        "loop_initial.png is not what synthetic_loop_with_initial draws any more"

    with open(SPEC, encoding="utf-8") as fh:
        spec = json.load(fh)
    np.testing.assert_array_equal(spec["calibration"]["px"], calibration["px"])
    np.testing.assert_array_equal(spec["calibration"]["data"], calibration["data"])
