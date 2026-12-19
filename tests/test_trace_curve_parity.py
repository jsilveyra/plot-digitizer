"""End-to-end line-tracing parity: oriented pixel path + resampled data output."""

import numpy as np
import pytest

from parity._fixtures import calibration_of
from plot_digitizer.trace_curve import trace_curve


def _is_line(fx):
    return "Line" in str(fx["mode"])


def _opts(fx):
    return {
        "target_color": np.asarray(fx["target_color"], dtype=float).ravel(),
        "tolerance": float(fx["opts_tolerance"]),
        "curve_mode": str(fx["curve_mode"]),
        "number_points": int(fx["n_points"]),
    }


def test_oriented_path_bit_exact(fixture):
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    _, info = trace_curve(fx["img"], calibration_of(fx), _opts(fx))
    po_ml = np.asarray(fx["path_px_oriented"], dtype=float)
    assert info["path_px"].shape == po_ml.shape
    assert np.array_equal(info["path_px"], po_ml), f"{fx['name']} oriented path differs"


def test_tolerance_used_matches(fixture):
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    _, info = trace_curve(fx["img"], calibration_of(fx), _opts(fx))
    assert info["tolerance_used"] == float(fx["tolerance_used"])
    assert bool(info["closed"]) == bool(fx["closed"])


def test_xy_data_matches(fixture):
    """Final data-unit output matches to machine precision (calibration roundoff)."""
    fx = fixture
    if not _is_line(fx):
        pytest.skip("line fixture only")
    xy, info = trace_curve(fx["img"], calibration_of(fx), _opts(fx))
    xy_ml = np.asarray(fx["xy_data"], dtype=float)
    assert xy.shape == xy_ml.shape
    # tolerance scaled to the data range (H ~ 1e4 A/m, M ~ 1 T)
    scale = np.maximum(np.max(np.abs(xy_ml), axis=0), 1.0)
    rel = np.max(np.abs(xy - xy_ml) / scale)
    assert rel < 1e-9, f"{fx['name']} xy_data rel err {rel:.2e}"
