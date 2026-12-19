"""Marker-mode parity: Hough circle detection + ordering vs the MATLAB oracle.

Tolerance note: these assert **1-pixel** agreement on circle centers, not
bit-equality, and that limit is a property of MATLAB rather than of the port.
``digitizer_detect_circles`` smooths its vote accumulator with
``conv2(acc, ones(3)/9, 'same')`` and then picks peaks with a column-major
``argmax``, so a 1-ULP difference between two tied cells moves a center by a
whole pixel. MATLAB's ``conv2`` has no fixed accumulation order to reproduce
(``tests/test_conv2_parity.py`` measures two MATLAB datasets that require
*opposite* orders), so the port computes the mathematically exact value
instead. On the bundled fixture that shifts 4 of 65 centers by one pixel
(~0.1 % of the axis range, well inside the printed marker's own size).

Everything else here is still exact: the raw vote accumulator is bit-identical,
as are the detected count, the radius, the support values and the ordering.
"""

import numpy as np
import pytest

from parity._fixtures import as_bool, calibration_of
from plot_digitizer.calibration import calibration_maps
from plot_digitizer.detect_circles import detect_circles
from plot_digitizer.detect_markers import detect_markers

# One pixel of slack, for the tied-accumulator reason described above.
_PIXEL_TOL = 1.001


def _is_marker(fx):
    return "Line" not in str(fx["mode"])


def _match_sets(a, b):
    """Greedy 1-to-1 nearest matching; returns (worst distance, is_bijection).

    Sorting both and pairing by index does NOT work here: a center that moves by
    one pixel can cross another in lexicographic order, which pairs the wrong
    rows and reports a huge distance for what is a 1-px difference.
    """
    assert a.shape == b.shape
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    taken = set()
    worst = 0.0
    for i in np.argsort(d.min(axis=1)):          # most confident matches first
        order = np.argsort(d[i])
        for j in order:
            if j not in taken:
                taken.add(int(j))
                worst = max(worst, float(d[i, j]))
                break
    return worst, len(taken) == a.shape[0]


def test_detect_circles_matches_oracle(fixture):
    """Centers, count, radius and support all match; centers to within a pixel.

    Compared as a sorted set: the pre-tour ordering out of detect_circles is an
    implementation detail (support-ranked greedy merge), and detect_markers
    re-orders via a nearest-neighbor tour anyway.
    """
    fx = fixture
    if not _is_marker(fx):
        pytest.skip("marker fixture only")

    mask = as_bool(fx["marker_mask"])
    roi = np.asarray(fx["roi_px"], dtype=float).ravel()
    c_py, s_py, r_py = detect_circles(mask, roi, None)

    c_ml = np.atleast_2d(np.asarray(fx["circles_centers_px"], dtype=float))
    s_ml = np.asarray(fx["circles_support"], dtype=float).ravel()

    assert r_py == float(fx["circles_radius"])
    assert c_py.shape == c_ml.shape, "different number of circles detected"

    worst, bijection = _match_sets(c_py, c_ml)
    assert bijection, "circle centers do not match one-to-one"
    assert worst <= _PIXEL_TOL, f"{fx['name']} circle centers differ by {worst:.2f} px"

    # Support is a property of the set, so compare sorted. It is the fraction of
    # 48 sampled contour points covered by the mask, so it moves in steps of
    # 1/48 ≈ 0.021; a center displaced by one pixel typically gains or loses a
    # couple of samples. Three samples of slack keeps this meaningful while
    # tolerating that.
    assert np.allclose(np.sort(s_py), np.sort(s_ml), atol=3.0 / 48.0)


def test_detect_markers_matches_oracle(fixture):
    """Final ordered output, in data units, to within one pixel."""
    fx = fixture
    if not _is_marker(fx):
        pytest.skip("marker fixture only")

    opts = {
        "target_color": np.asarray(fx["target_color"], dtype=float).ravel(),
        "tolerance": float(fx["tolerance"]),
        "curve_mode": str(fx["curve_mode"]),
    }
    xy, info = detect_markers(fx["img"], calibration_of(fx), opts)
    xy_ml = np.asarray(fx["marker_xy"], dtype=float)

    assert info["method"] == str(fx["marker_method"])
    assert xy.shape == xy_ml.shape

    # Convert the 1-pixel allowance into data units via the calibration, so the
    # bound stays meaningful whatever the axis ranges are.
    calib = calibration_of(fx)
    map_x, map_y, _, _ = calibration_maps(calib)
    px_x = abs(map_x(1.0) - map_x(0.0))
    px_y = abs(map_y(1.0) - map_y(0.0))

    # Element-wise, not as a set: this only passes if the ORDER matches too.
    dx = np.abs(xy[:, 0] - xy_ml[:, 0]) / px_x
    dy = np.abs(xy[:, 1] - xy_ml[:, 1]) / px_y
    worst = float(np.max(np.hypot(dx, dy)))
    assert worst <= _PIXEL_TOL, f"{fx['name']} marker_xy differs by {worst:.2f} px"


def test_closed_loop_ordering_does_not_short_circuit(fixture):
    """The branch-split ordering must not cut across the loop.

    A plain nearest-neighbor tour shortcuts through the dense cluster near
    H = 0 and stitches the two branches together out of order; that failure is
    invisible point-by-point but shows up immediately as a much longer closed
    path: on this fixture such a tour is 49 % longer than MATLAB's.
    """
    fx = fixture
    if not _is_marker(fx):
        pytest.skip("marker fixture only")
    if str(fx["curve_mode"]) != "closed":
        pytest.skip("closed-loop ordering only")

    opts = {
        "target_color": np.asarray(fx["target_color"], dtype=float).ravel(),
        "tolerance": float(fx["tolerance"]),
        "curve_mode": str(fx["curve_mode"]),
    }
    xy, _ = detect_markers(fx["img"], calibration_of(fx), opts)
    xy_ml = np.asarray(fx["marker_xy"], dtype=float)

    calib = calibration_of(fx)
    map_x, map_y, _, _ = calibration_maps(calib)
    sx = abs(map_x(1.0) - map_x(0.0))
    sy = abs(map_y(1.0) - map_y(0.0))

    def closed_length(a):
        p = np.column_stack([a[:, 0] / sx, a[:, 1] / sy])
        q = np.vstack([p, p[:1]])
        return float(np.sum(np.hypot(*(q[1:] - q[:-1]).T)))

    ours = closed_length(xy)
    theirs = closed_length(xy_ml)
    assert ours <= 1.02 * theirs, (
        f"{fx['name']} tour is {ours / theirs:.2f}x MATLAB's: the ordering is "
        "short-circuiting across the loop"
    )


def test_vote_accumulator_is_bit_exact(fixture):
    """The Hough votes themselves carry no float ambiguity, so they must match.

    This is the guard that keeps the relaxed tolerance above honest: only the
    smoothing step is allowed to differ, and only by roundoff.
    """
    import os
    import scipy.io as sio
    from parity._fixtures import FIXDIR
    from plot_digitizer._matlab import mround
    from plot_digitizer.detect_circles import _erode

    fx = fixture
    if not _is_marker(fx):
        pytest.skip("marker fixture only")
    probe = os.path.join(FIXDIR, "support", "dc_probe.mat")
    if not os.path.exists(probe):
        pytest.skip("dc_probe.mat not generated (run `matlab -batch dc_probe`)")

    d = sio.loadmat(probe)
    mask = as_bool(fx["marker_mask"])
    h, w = mask.shape
    r0 = float(np.ravel(d["R0"])[0])

    er = _erode(mask)
    outline = mask & ~er if np.count_nonzero(er) > 0.35 * np.count_nonzero(mask) else mask
    assert np.array_equal(outline, as_bool(d["outline"]))

    ey, ex = np.nonzero(outline)
    ey, ex = ey + 1, ex + 1
    acc = np.zeros((h, w))
    for radius in range(int(mround(r0)) - 2, int(mround(r0)) + 3):
        if radius < 2:
            continue
        th = np.linspace(0, 2 * np.pi, max(24, int(mround(2 * np.pi * radius))))
        offs = np.unique(
            np.column_stack([mround(radius * np.cos(th)),
                             mround(radius * np.sin(th))]).astype(np.int64), axis=0)
        for k in range(offs.shape[0]):
            cx = ex + offs[k, 0]
            cy = ey + offs[k, 1]
            ok = (cx >= 1) & (cx <= w) & (cy >= 1) & (cy <= h)
            hit = np.zeros((h, w), dtype=bool)
            hit[cy[ok] - 1, cx[ok] - 1] = True
            acc += hit

    assert np.array_equal(acc, np.asarray(d["acc_pre"], dtype=float))
