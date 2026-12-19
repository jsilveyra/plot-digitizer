"""Do the two editions read the same Type, and the same color, off a figure?

``curve_type_probe`` runs ``digitizer_detect_curve_type`` and
``digitizer_dominant_color`` on the project fixtures and dumps what they saw.
The verdict is one word and could agree by luck, so the geometry behind it is
compared too, component by component and bit for bit: the extent, box fill,
elongation and centroid of every blob of every candidate color's mask.

Nothing in either is a coordinate transform or a resampling, so bit-identical
is the standard here, not a tolerance.
"""

import os

import numpy as np
import pytest

from plot_digitizer import color_mask, plot_roi
from plot_digitizer.connected_components import connected_components
from plot_digitizer.curve_type import (_CANDIDATES, _EXTENT_FRAC, _shape_stats,
                                     detect_curve_type)
from plot_digitizer.dominant_color import dominant_color
from plot_digitizer.find_curve_colors import find_curve_colors
from parity._fixtures import FIXDIR, fixture_paths, load_fixture

PROBE = os.path.join(FIXDIR, "support", "curve_type_probe.mat")

pytestmark = pytest.mark.skipif(
    not os.path.exists(PROBE),
    reason="curve_type_probe.mat not generated (run `matlab -batch curve_type_probe`)",
)


def _probe():
    import scipy.io as sio
    return sio.loadmat(PROBE, squeeze_me=True, struct_as_record=False)


def _stems():
    return [os.path.basename(p)[:-4] for p in fixture_paths()]


def _fixture(stem):
    return load_fixture(os.path.join(FIXDIR, stem + ".mat"))


@pytest.mark.parametrize("stem", _stems())
def test_same_type(stem):
    fx = _fixture(stem)
    probe = _probe()
    mode, n = detect_curve_type(fx["img"], fx["roi_px"])
    assert mode == str(probe["mode_" + stem])
    assert n == int(np.ravel(probe["n_" + stem])[0])


@pytest.mark.parametrize("stem", _stems())
def test_same_component_geometry(stem):
    """Every blob of every candidate color, to the last bit."""
    fx = _fixture(stem)
    img, roi = fx["img"], fx["roi_px"]
    roi_f = np.ravel(np.asarray(roi, dtype=float))
    colors, _, tols = find_curve_colors(img, roi, _CANDIDATES, "markers")

    rows = []
    for k in range(np.asarray(colors).shape[0]):
        mask = color_mask(img, colors[k, :], float(np.ravel(tols)[k]), roi)
        labels, sizes = connected_components(mask)
        sizes = np.asarray(sizes, dtype=np.float64).ravel()
        if sizes.size == 0:
            continue
        g = _shape_stats(labels, sizes)
        rows.append(np.column_stack([
            np.full(sizes.size, k + 1.0),   # MATLAB counts candidates from one
            g["extent"], g["fill"], g["elongation"], g["cx"], g["cy"],
        ]))
    ours = np.vstack(rows) if rows else np.zeros((0, 6))
    theirs = np.atleast_2d(np.asarray(_probe()["stats_" + stem], dtype=float))
    if theirs.size == 0:
        theirs = np.zeros((0, 6))

    assert ours.shape == theirs.shape
    assert np.array_equal(ours, theirs), (
        f"largest difference {np.abs(ours - theirs).max():.3e}"
    )


@pytest.mark.parametrize("stem", _stems())
def test_same_marker_example_color(stem):
    """The color a rectangle around a marker reads, and its tolerance."""
    fx = _fixture(stem)
    probe = _probe()
    boxes = np.atleast_2d(np.asarray(probe["dc_boxes_" + stem], dtype=float))
    want_c = np.atleast_2d(np.asarray(probe["dc_colors_" + stem], dtype=float))
    want_t = np.ravel(np.asarray(probe["dc_tols_" + stem], dtype=float))

    for i in range(boxes.shape[0]):
        color, tol = dominant_color(fx["img"], boxes[i, :])
        if np.asarray(color).shape[0] == 0:
            assert np.all(want_c[i, :] == -1.0)   # the probe's stand-in for empty
            continue
        assert np.array_equal(np.asarray(color).ravel(), want_c[i, :])
        assert float(np.ravel(tol)[0]) == want_t[i]

