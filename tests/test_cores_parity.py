"""Bit-exact parity of the drop-in cores vs the MATLAB oracle."""

import numpy as np
import pytest

from parity._fixtures import as_bool, calibration_of
from plot_digitizer.color_mask import color_mask
from plot_digitizer.connected_components import connected_components
from plot_digitizer.skeletonize import skeletonize
from plot_digitizer.plot_roi import plot_roi
from plot_digitizer.find_curve_colors import find_curve_colors


def _is_line(fx):
    return "Line" in str(fx["mode"])


def skeletonize_skimage(mask):
    """scikit-image's Zhang-Suen skeleton, for the cross-check below only.

    Lives here rather than in the package: scikit-image is a test-time
    dependency and is not available in the browser build.
    """
    from skimage.morphology import skeletonize as _sk
    return _sk(np.asarray(mask) != 0)


def test_plot_roi_exact(fixture):
    fx = fixture
    calib = calibration_of(fx)
    roi_py = plot_roi(fx["img"], calib, 0.08)
    roi_ml = np.asarray(fx["roi_fc"], dtype=float).ravel()
    assert np.allclose(roi_py, roi_ml), f"{fx['name']} ROI mismatch: {roi_py} vs {roi_ml}"


def test_color_mask_ladder_exact(fixture):
    """color_mask must be bit-exact for every tolerance on the ladder."""
    fx = fixture
    target = np.asarray(fx["target_color"], dtype=float).ravel()
    roi = np.asarray(fx["roi_fc"], dtype=float).ravel()
    tols = np.atleast_1d(np.asarray(fx["cm_tols"], dtype=float).ravel())
    masks = fx["cm_masks"]
    masks = masks if isinstance(masks, np.ndarray) and masks.dtype == object else [masks]
    for i, tol in enumerate(tols):
        m_ml = as_bool(masks[i])
        m_py = color_mask(fx["img"], target, float(tol), roi)
        assert np.array_equal(m_py, m_ml), f"{fx['name']} color_mask tol={tol} mismatch"


def test_connected_components_label_order(fixture):
    """Label numbering (min column-major index) must match MATLAB conncomp."""
    fx = fixture
    if not _is_line(fx):
        pytest.skip("cc dump only for line fixtures")
    mask = as_bool(fx["mask"])
    lab_py, sizes_py = connected_components(mask)
    lab_ml = np.asarray(fx["mask_labels"], dtype=np.int64)
    assert np.array_equal(lab_py, lab_ml), f"{fx['name']} connected_components labels differ"
    sizes_ml = np.asarray(fx["mask_label_sizes"], dtype=np.int64).ravel()
    assert np.array_equal(sizes_py, sizes_ml)


def test_skeletonize_exact(fixture):
    """Zhang-Suen thinning must be bit-identical to the MATLAB oracle."""
    fx = fixture
    if not _is_line(fx):
        pytest.skip("skeleton dump only for line fixtures")
    chosen = as_bool(fx["chosen"])
    skel_py = skeletonize(chosen)
    skel_ml = as_bool(fx["skel"])
    assert np.array_equal(skel_py, skel_ml), f"{fx['name']} skeleton differs"


def test_skimage_is_not_bit_exact(fixture):
    """scikit-image's skeleton is NOT bit-identical to MATLAB's, which is why the
    exact Zhang-Suen algorithm is ported instead of calling skimage.

    On these fixtures skimage differs by ~120-410 pixels (Jaccard 0.82-0.94).
    The tracer is single-pixel sensitive, so that difference would diverge the
    traced path silently. Guarding it here documents the rationale for the port.
    """
    fx = fixture
    if not _is_line(fx):
        pytest.skip("skeleton dump only for line fixtures")
    chosen = as_bool(fx["chosen"])
    mine = skeletonize(chosen)
    theirs = skeletonize_skimage(chosen)
    inter = np.count_nonzero(mine & theirs)
    union = np.count_nonzero(mine | theirs)
    jaccard = inter / union
    assert not np.array_equal(mine, theirs), "skimage unexpectedly bit-exact; revisit the port"
    assert jaccard > 0.8, f"{fx['name']} skimage wildly different (jaccard {jaccard:.3f})"


@pytest.mark.parametrize("roi, why", [
    ([60, 5, 50, 3], "reversed, so it clamps to nothing"),
    ([200, 300, 200, 300], "entirely outside the image"),
])
def test_find_curve_colors_survives_an_empty_roi(roi, why):
    """An ROI that selects no pixels has an answer: no candidate colors.

    The ROI comes from the two calibration points, and those can sit outside the
    image: a project opened against a different figure, or --px typed by hand.
    Without the guard this falls through to an argmax over an empty array and
    surfaces as "attempt to get argmax of an empty sequence", which says nothing
    about calibration to whoever reads it.
    """
    img = np.full((40, 50, 3), 255, np.uint8)
    img[10:30, 20] = 0
    colors, counts, tols = find_curve_colors(img, roi, 6, "line")
    assert colors.shape == (0, 3), why
    assert counts.size == 0 and tols.size == 0


def test_find_curve_colors_exact(fixture):
    fx = fixture
    roi = np.asarray(fx["roi_fc"], dtype=float).ravel()
    mode = "line" if _is_line(fx) else "markers"
    c_py, cnt_py, tol_py = find_curve_colors(fx["img"], roi, 6, mode)
    c_ml = np.atleast_2d(np.asarray(fx["fc_colors"], dtype=float))
    cnt_ml = np.asarray(fx["fc_counts"], dtype=float).ravel()
    tol_ml = np.asarray(fx["fc_suggested_tol"], dtype=float).ravel()
    assert c_py.shape == c_ml.shape
    assert np.allclose(c_py, c_ml, atol=1e-9), f"{fx['name']} colors differ"
    assert np.allclose(cnt_py, cnt_ml)
    assert np.allclose(tol_py, tol_ml, atol=1e-9)
