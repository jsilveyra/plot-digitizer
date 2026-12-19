"""Self-contained unit tests for the resampler and calibration maps."""

import numpy as np

from plot_digitizer.resample import interparc_linear
from plot_digitizer.calibration import calibration_maps


def test_interparc_linear_matches_np_interp():
    """interparc-linear is piecewise-linear interp against cumulative chord length."""
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.random(30)) + 0.1
    y = np.sin(x)
    t = np.linspace(0, 1, 17)
    pt = interparc_linear(t, x, y)
    # reference: cumulative chord length + np.interp per coordinate
    xy = np.column_stack([x, y])
    seg = np.sqrt(np.sum(np.diff(xy, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    cum /= cum[-1]
    ref = np.column_stack([np.interp(t, cum, x), np.interp(t, cum, y)])
    assert np.allclose(pt, ref, atol=1e-12)


def test_interparc_scalar_count():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    pt = interparc_linear(5, x, y)
    assert pt.shape == (5, 2)
    assert np.allclose(pt[:, 0], np.linspace(0, 2, 5))


def test_interparc_endpoints():
    x = np.array([0.0, 3.0, 10.0])
    y = np.array([1.0, 2.0, 5.0])
    pt = interparc_linear(np.array([0.0, 1.0]), x, y)
    assert np.allclose(pt[0], [0.0, 1.0])
    assert np.allclose(pt[1], [10.0, 5.0])


def test_calibration_maps_known_points():
    calib = {"px": np.array([[100.0, 500.0], [900.0, 100.0]]),
             "data": np.array([[-20000.0, -60.0], [0.0, 60.0]])}
    map_x, map_y, inv_x, inv_y = calibration_maps(calib)
    assert np.isclose(map_x(100.0), -20000.0)
    assert np.isclose(map_x(900.0), 0.0)
    assert np.isclose(map_y(500.0), -60.0)
    assert np.isclose(map_y(100.0), 60.0)
    # inverse round-trips
    assert np.isclose(inv_x(map_x(345.0)), 345.0)
    assert np.isclose(inv_y(map_y(222.0)), 222.0)


def test_calibration_log_axis():
    calib = {"px": np.array([[10.0, 200.0], [210.0, 20.0]]),
             "data": np.array([[1.0, 1.0], [100.0, 1000.0]]), "log_x": True, "log_y": True}
    map_x, map_y, inv_x, inv_y = calibration_maps(calib)
    assert np.isclose(map_x(10.0), 1.0)
    assert np.isclose(map_x(210.0), 100.0)
    # midpoint in pixels -> geometric mean in data (log-linear)
    assert np.isclose(map_x(110.0), 10.0)
    assert np.isclose(inv_y(map_y(123.0)), 123.0)


def test_calibration_rejects_degenerate():
    import pytest
    calib = {"px": np.array([[100.0, 100.0], [100.0, 200.0]]),
             "data": np.array([[0.0, 0.0], [1.0, 1.0]])}
    with pytest.raises(ValueError):
        calibration_maps(calib)
