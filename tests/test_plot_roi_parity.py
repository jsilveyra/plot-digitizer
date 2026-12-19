"""Both editions must find the same plot region, whatever the axes look like.

The region comes from a closed frame, from two axis lines, or from the
reference points, in that order. The figures in
``parity/fixtures/support/roi_axes_<frame>_<ticks>.png`` exercise each of those
paths, with inward and outward ticks where the axes carry them (outward on all
four sides, and on the two axis sides only), from inner and from wide
reference points (``roi_axes.json``). The MATLAB side's answer comes from
``parity/matlab/roi_axes_dump.m``, and the regions are held to be
bit-identical.
"""

import json
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = os.path.join(os.path.dirname(HERE), "parity", "fixtures", "support")
SPEC = os.path.join(SUPPORT, "roi_axes.json")
DUMP = os.path.join(SUPPORT, "roi_axes.mat")


def _spec():
    with open(SPEC, encoding="utf-8") as fh:
        return json.load(fh)


def _figure(frame, ticks):
    from PIL import Image
    path = os.path.join(SUPPORT, f"roi_axes_{frame}_{ticks}.png")
    return np.asarray(Image.open(path).convert("RGB"))


@pytest.fixture(scope="module")
def regions():
    """Python and MATLAB regions, keyed ``frame/calibration``."""
    if not os.path.isfile(DUMP):
        pytest.skip("no roi_axes.mat; regenerate with parity/matlab/roi_axes_dump.m")
    pytest.importorskip("PIL", reason="Pillow reads the figures")
    import scipy.io as sio

    from plot_digitizer.plot_roi import plot_roi

    spec = _spec()
    ours = {}
    for frame, ticks in spec["figures"]:
        img = _figure(frame, ticks)
        for name, c in spec["calibrations"].items():
            calibration = {"px": c["px"], "data": c["data"], "log_x": False, "log_y": False}
            ours[f"{frame}_{ticks}/{name}"] = plot_roi(img, calibration, 0.08)
    m = sio.loadmat(DUMP, squeeze_me=True)
    theirs = {str(k): np.asarray(v, dtype=float)
              for k, v in zip(np.atleast_1d(m["labels"]), np.atleast_2d(m["roi"]))}
    return ours, theirs


def test_the_same_figures_were_measured(regions):
    ours, theirs = regions
    assert sorted(ours) == sorted(theirs)


def test_regions_are_bit_identical(regions):
    ours, theirs = regions
    differ = {k: (ours[k], theirs[k]) for k in ours
              if not np.array_equal(ours[k], theirs.get(k))}
    assert not differ, f"regions differ: {differ}"


def test_the_checked_in_figures_are_the_ones_the_generator_draws():
    """The fixture and tests/synthetic_figure.py must not drift apart."""
    pytest.importorskip("PIL", reason="Pillow reads the figures")
    from synthetic_figure import synthetic_axes_loop

    spec = _spec()
    for frame, ticks in spec["figures"]:
        # "out-axes": outward ticks on the two sides with an axis line only.
        style, _, sides = ticks.partition("-")
        drawn, _, _ = synthetic_axes_loop(frame, ticks=style, tick_sides=sides or "all")
        assert np.array_equal(np.asarray(drawn), _figure(frame, ticks)), \
            f"roi_axes_{frame}_{ticks}.png is not what synthetic_axes_loop draws any more"
    for name, c in spec["calibrations"].items():
        _, calibration, _ = synthetic_axes_loop("box", c["data"])
        np.testing.assert_array_equal(c["px"], calibration["px"])
