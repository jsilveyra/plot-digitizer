"""A calibration may be four reference points instead of two.

Two points, each of known X and Y, is the ordinary figure. Four is for one that
prints no such point: two fix X (their pixel column and X value are read, their
Y ignored) and two fix Y. The maps that come out have to be the same maps, so
these compare the two shapes on identical geometry and then run a real
extraction through each.
"""

import numpy as np
import pytest

from plot_digitizer.calibration import calibration_maps
from plot_digitizer.web_api import _calib
from synthetic_figure import synthetic_loop


def _four_from_two(calib, jitter=(0.0, 0.0)):
    """The same axes, said in four points instead of two.

    Each new point keeps the coordinate its own axis is read from and takes any
    value at all on the other: an X reference clicked on the bottom axis and a
    Y reference on the left one is what a person actually does, and the result
    must not depend on where along the axis they landed.
    """
    px = np.asarray(calib["px"], dtype=float)
    data = np.asarray(calib["data"], dtype=float)
    return {
        "px": [
            [px[0, 0], px[0, 1] + jitter[0]],
            [px[1, 0], px[1, 1] + jitter[1]],
            [px[0, 0] + jitter[0], px[0, 1]],
            [px[1, 0] + jitter[1], px[1, 1]],
        ],
        "data": [
            [data[0, 0], np.nan],
            [data[1, 0], np.nan],
            [np.nan, data[0, 1]],
            [np.nan, data[1, 1]],
        ],
        "log_x": calib.get("log_x", False),
        "log_y": calib.get("log_y", False),
    }


def test_four_points_give_the_same_maps_as_two():
    two = {"px": [[110.0, 620.0], [850.0, 60.0]],
           "data": [[-12000.0, -1.4], [12000.0, 1.4]]}
    four = _four_from_two(two)

    m2 = calibration_maps(two)
    m4 = calibration_maps(four)
    probe = np.linspace(1.0, 900.0, 25)
    for got, want in zip(m4[:2], m2[:2]):
        np.testing.assert_array_equal(got(probe), want(probe))
    for got, want in zip(m4[2:], m2[2:]):
        values = np.linspace(-5.0, 5.0, 25)
        np.testing.assert_array_equal(got(values), want(values))


def test_the_unused_coordinate_of_each_point_is_ignored():
    """An X reference is read from its column alone, wherever its row is."""
    two = {"px": [[110.0, 620.0], [850.0, 60.0]],
           "data": [[0.0, 0.0], [100.0, 10.0]]}
    plain = calibration_maps(_four_from_two(two))
    moved = calibration_maps(_four_from_two(two, jitter=(37.0, -211.0)))
    probe = np.linspace(1.0, 900.0, 17)
    np.testing.assert_array_equal(moved[0](probe), plain[0](probe))
    np.testing.assert_array_equal(moved[1](probe), plain[1](probe))


def test_four_points_on_log_axes_match_two():
    two = {"px": [[110.0, 620.0], [850.0, 60.0]],
           "data": [[1.0, 1.0], [1000.0, 10000.0]],
           "log_x": True, "log_y": True}
    m2 = calibration_maps(two)
    m4 = calibration_maps(_four_from_two(two))
    probe = np.linspace(1.0, 900.0, 25)
    np.testing.assert_array_equal(m4[0](probe), m2[0](probe))
    np.testing.assert_array_equal(m4[1](probe), m2[1](probe))


@pytest.mark.parametrize(
    "px, data, fragment",
    [
        # The X pair shares a column, so nothing fixes the horizontal scale.
        ([[110, 620], [110, 60], [110, 620], [850, 60]],
         [[0, np.nan], [100, np.nan], [np.nan, 0], [np.nan, 10]],
         "horizontal pixel position"),
        # The Y pair shares a row.
        ([[110, 620], [850, 60], [110, 300], [850, 300]],
         [[0, np.nan], [100, np.nan], [np.nan, 0], [np.nan, 10]],
         "vertical pixel position"),
        # Two X references of the same value.
        ([[110, 620], [850, 60], [110, 620], [850, 60]],
         [[7, np.nan], [7, np.nan], [np.nan, 0], [np.nan, 10]],
         "different X values"),
        ([[110, 620], [850, 60], [110, 620], [850, 60]],
         [[0, np.nan], [100, np.nan], [np.nan, 3], [np.nan, 3]],
         "different Y values"),
    ],
)
def test_a_degenerate_four_point_calibration_is_refused_in_words(px, data, fragment):
    with pytest.raises(ValueError, match=fragment):
        calibration_maps({"px": px, "data": data})


def test_a_log_axis_still_needs_positive_reference_values():
    px = [[110, 620], [850, 60], [110, 620], [850, 60]]
    data = [[0.0, np.nan], [100.0, np.nan], [np.nan, 1.0], [np.nan, 10.0]]
    with pytest.raises(ValueError, match="Log-scale X"):
        calibration_maps({"px": px, "data": data, "log_x": True})


@pytest.mark.parametrize("count", [1, 3, 5])
def test_only_two_or_four_reference_points_are_accepted(count):
    px = [[100.0 + 10 * i, 200.0 + 7 * i] for i in range(count)]
    data = [[float(i), float(i)] for i in range(count)]
    with pytest.raises(ValueError, match="two reference points or four"):
        calibration_maps({"px": px, "data": data})


# ---- what crosses from the browser ---------------------------------------

def test_the_web_api_accepts_nulls_where_a_value_is_not_read():
    """JSON has no NaN, so the unused half of `data` arrives as null."""
    spec = {
        "px": [[110, 620], [850, 60], [110, 620], [850, 60]],
        "data": [[0, None], [100, None], [None, 0], [None, 10]],
    }
    calib = _calib(spec)
    assert calib["px"].shape == (4, 2)
    assert np.isnan(calib["data"][0, 1])
    map_x, map_y, _, _ = calibration_maps(calib)
    assert map_x(110.0) == pytest.approx(0.0)
    assert map_y(60.0) == pytest.approx(10.0)


def test_a_missing_value_that_is_read_is_refused_in_words():
    spec = {
        "px": [[110, 620], [850, 60], [110, 620], [850, 60]],
        "data": [[0, None], [None, None], [None, 0], [None, 10]],
    }
    with pytest.raises(ValueError, match="data value"):
        _calib(spec)


# ---- and the whole way through -------------------------------------------

def test_a_figure_extracts_the_same_either_way():
    """The shape of the calibration must not reach the points at all.

    The same four pixel positions as the two, not merely the same axes: the ROI
    and the arc-length metric are taken from the box the reference points span,
    which is a property of where they were clicked and not of how many of them
    there are.
    """
    from plot_digitizer.trace_curve import trace_curve

    img, two, _ = synthetic_loop()
    four = _four_from_two(two)
    opts = {"n_points": 60, "curve_mode": "closed", "tolerance": 0.25}

    xy2, _ = trace_curve(img, two, opts)
    xy4, _ = trace_curve(img, four, opts)
    np.testing.assert_allclose(xy4, xy2, rtol=0, atol=1e-9)
