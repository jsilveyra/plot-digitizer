"""Crown-jewel parity: the skeleton tracer must reproduce MATLAB's raw path.

The tracer's branch decisions are single-pixel and single-ULP sensitive (spur
pruning, tail splice, X-crossing pairing, longest-closed-cycle). Feeding the
oracle's bit-identical skeleton, the *raw ordered polyline* must match exactly:
not merely the final resampled geometry.

The ``_norm2`` guard below pins a subtle divergence: numpy's ``hypot``
normalizes ``[1,-1]`` and ``[3,-3]`` one ULP apart, flipping an exact
``|dot|==1`` pairing tie on a published loop (a spurious 1-px self-loop
excursion). MATLAB's scaled ``norm`` makes them bit-identical.
"""

import numpy as np
import pytest

from parity._fixtures import as_bool
from plot_digitizer.trace_skeleton_path import trace_skeleton_path, _norm2


def _is_line(fx):
    return "Line" in str(fx["mode"])


def test_raw_path_bit_exact(fixture):
    fx = fixture
    if not _is_line(fx):
        pytest.skip("tracer dump only for line fixtures")
    skel = as_bool(fx["skel"])
    opts = {
        "spur_min_px": int(fx["trace_spur_min_px"]),
        "attach_tol_px": int(fx["trace_attach_tol_px"]),
        "expect_closed": bool(fx["trace_expect_closed"]),
        "allow_revisits": bool(fx["trace_allow_revisits"]),
        # Every option the pipeline passes, not just the ones this test knew
        # about when it was written. Omitting one runs the tracer in a
        # configuration the oracle was never dumped in, so the stage passes here
        # while the pipeline that calls it diverges. That is how a
        # split-crossing contraction implemented on one side only stayed hidden
        # across two figures.
        "node_merge_px": float(fx["trace_node_merge_px"]),
    }
    path_py, closed_py, info = trace_skeleton_path(skel, opts)
    path_ml = np.asarray(fx["path_px_raw"], dtype=float)
    assert closed_py == bool(fx["closed"]), f"{fx['name']} closed flag differs"
    assert path_py.shape == path_ml.shape, (
        f"{fx['name']} raw path length {path_py.shape} vs {path_ml.shape}"
    )
    assert np.array_equal(path_py, path_ml), f"{fx['name']} raw traced path differs"


def test_norm2_matches_matlab_scaling():
    """The scaled-norm tie-break (see module docstring)."""
    # [1,-1] and [3,-3] are the same direction; MATLAB's norm makes their unit
    # vectors bit-identical, so an exact |dot|==1 tie breaks to the first pair.
    d1 = np.array([1.0, -1.0]) / _norm2(np.array([1.0, -1.0]))
    d3 = np.array([3.0, -3.0]) / _norm2(np.array([3.0, -3.0]))
    assert np.array_equal(d1, d3), "scaled norm must normalize [1,-1] and [3,-3] identically"
    # MATLAB norm([3,-3]) == 4.2426406871192856585 (scaled dnrm2), not hypot's value
    assert _norm2(np.array([3.0, -3.0])) == 4.2426406871192856585


def test_norm2_zero_vector():
    assert _norm2(np.array([0.0, 0.0])) == 0.0


def test_everything_pruned_returns_empty_path():
    """Three 2-px arms meeting at one pixel: every arm is a spur, all are pruned,
    and the tracer returns an empty path (refused upstream as too few points)."""
    skel = np.zeros((7, 9), dtype=bool)
    for r, c in [(2, 4), (3, 4), (4, 2), (4, 3), (4, 5), (4, 6)]:
        skel[r, c] = True
    opts = {"spur_min_px": 8, "attach_tol_px": 6, "expect_closed": True,
            "allow_revisits": True, "node_merge_px": 4.44, "stroke_px": 4.22}
    path, closed, _ = trace_skeleton_path(skel, opts)
    assert path.shape == (0, 2)
    assert not closed
