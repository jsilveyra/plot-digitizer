"""Chroma guard + exclude-region semantics of ``color_mask``.

These pin the two parts of ``digitizer_color_mask.m`` that the bundled MATLAB
oracle fixtures cannot exercise:

* the **achromatic-rejection guard**: no bundled fixture carries it, so the
  fixture-driven tests actively disagree with it;
* **``exclude_px``**: the "Exclude region..." rectangles, which the
  dumper never passes.

Both are therefore asserted directly against the semantics written in
``digitizer_color_mask.m``, using synthetic images rather than dumps. The worked
gray/blue example in the guard's comment block is reproduced verbatim as a
numeric case.
"""

import numpy as np

from plot_digitizer.color_mask import color_mask


def _img(pixels):
    """1xN RGB uint8 image from a list of [0,1] RGB triplets."""
    a = np.asarray(pixels, dtype=float).reshape(1, -1, 3)
    return np.round(a * 255).astype(np.uint8)


def test_guard_drops_neutral_pixel_near_chromatic_target():
    """The exact case documented in digitizer_color_mask.m.

    Gray 0.64 sits 0.32 (normalized) from the saturated target
    [0.34, 0.34, 1.00], inside a tolerance of 0.35, but is near-neutral, so the
    guard must drop it. The curve-colored pixel must survive.
    """
    target = [0.34, 0.34, 1.00]
    gray = [0.64, 0.64, 0.64]
    curve = [0.34, 0.34, 1.00]
    img = _img([gray, curve])

    # target chroma 0.66 > 0.15, so the guard engages
    assert max(target) - min(target) > 0.15
    # ...and without the guard the gray pixel really would pass the distance test
    d = np.linalg.norm(np.subtract(gray, target)) / np.sqrt(3.0)
    assert d <= 0.35, f"precondition: gray is within tolerance ({d:.3f})"

    mask = color_mask(img, target, 0.35)
    assert not mask[0, 0], "near-neutral pixel must be rejected for a chromatic target"
    assert mask[0, 1], "curve-colored pixel must be kept"


def test_guard_keeps_antialiased_curve_colored_edges():
    """Anti-aliased curve edges keep some hue, so they must survive the guard."""
    target = [0.0, 0.0, 1.0]
    blend = [0.25, 0.25, 1.0]  # curve blended a quarter into a white background
    # precondition: it is inside the distance tolerance to begin with, so a
    # failure here means the guard rejected it rather than the distance test
    assert np.linalg.norm(np.subtract(blend, target)) / np.sqrt(3.0) <= 0.35
    mask = color_mask(_img([blend]), target, 0.35)
    assert mask[0, 0]


def test_guard_does_not_engage_for_achromatic_target():
    """A gray/black/white pick must be unaffected: chroma <= 0.15 disables it."""
    target = [0.1, 0.1, 0.1]
    gray = [0.2, 0.2, 0.2]
    assert max(target) - min(target) <= 0.15
    mask = color_mask(_img([gray]), target, 0.35)
    assert mask[0, 0], "achromatic target must not trigger neutral rejection"


def test_guard_threshold_is_strict_inequality():
    """chroma == 0.15 exactly must NOT engage the guard (MATLAB uses `> 0.15`).

    The endpoints must be exactly representable: ``0.65 - 0.5`` is
    ``0.15000000000000002`` in binary64 and *would* trip the guard, so the
    target is built as ``0.15 - 0.0`` instead.
    """
    target = [0.0, 0.0, 0.15]
    assert max(target) - min(target) == 0.15  # exact, not approx
    neutral = [0.05, 0.05, 0.05]
    assert np.linalg.norm(np.subtract(neutral, target)) / np.sqrt(3.0) <= 0.35
    mask = color_mask(_img([neutral]), target, 0.35)
    assert mask[0, 0]


def test_exclude_px_clears_after_roi():
    """exclude_px blanks its rectangles, and is applied after roi_px."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)  # all black == target
    full = color_mask(img, [0, 0, 0], 0.1)
    assert full.all()

    # roi keeps cols 3..7, rows 2..6 (1-based inclusive, as in MATLAB)
    roi = [3, 7, 2, 6]
    m_roi = color_mask(img, [0, 0, 0], 0.1, roi)
    assert m_roi[1:6, 2:7].all()
    assert m_roi.sum() == 5 * 5

    # excluding a band inside the ROI removes exactly that band
    m_ex = color_mask(img, [0, 0, 0], 0.1, roi, [[3, 4, 2, 6]])
    assert m_ex.sum() == 5 * 3
    assert not m_ex[1:6, 2:4].any()
    assert m_ex[1:6, 4:7].all()


def test_exclude_px_accepts_multiple_rows_and_empty():
    img = np.zeros((6, 6, 3), dtype=np.uint8)
    base = color_mask(img, [0, 0, 0], 0.1)
    assert base.sum() == 36

    assert color_mask(img, [0, 0, 0], 0.1, None, np.zeros((0, 4))).sum() == 36

    m = color_mask(img, [0, 0, 0], 0.1, None, [[1, 2, 1, 6], [5, 6, 1, 6]])
    assert m.sum() == 36 - 2 * 6 - 2 * 6


# --- shaded-curve admission -------------------------------------------------
# A rule or gridline drawn over the curve dims the ink rather than replacing it,
# so those pixels are the curve and the mask has to keep them, but only where
# they continue a stroke the plain test already found, since color alone cannot
# tell a dimmed curve from unrelated dark ink of the same hue. Asserted here
# rather than against the oracle dumps, for the same reason as the chroma guard:
# no bundled fixture exercises it.

def _stroke_with_a_gap(target, dimmed, n=9, gap=(4, 5)):
    """A one-row stroke of `target` with `dimmed` standing in for two pixels."""
    row = [list(target)] * n
    for k in gap:
        row[k] = list(dimmed)
    return _img(row)


def test_dimmed_stretch_of_a_stroke_is_kept():
    """The real case: this figure's red curve under its solid H = 0 rule.

    [255 1 1] reads [76 0 0] where the rule crosses it, the same hue at 0.30
    of the brightness. Plain distance puts that 0.41 away, far outside the 0.15
    tolerance the figure is traced at, so the mask would break at every crossing.
    """
    target = [1.0, 1.0 / 255, 1.0 / 255]
    img = _stroke_with_a_gap(target, [76 / 255, 0.0, 0.0])
    assert color_mask(img, target, 0.15).all()


def test_dimmed_pixels_off_the_curve_are_dropped():
    """Speckle on the shading ray must not join the mask.

    A figure saved through a lossy codec, or one carrying dark navy text, leaves
    single pixels all over the page sitting exactly on a saturated target's
    shading ray. On one validation figure that is 1554 of them, 98% nowhere near
    the curve; only the ones continuing the stroke are the curve.
    """
    target = [1.0, 0.0, 0.0]
    dim = [0.3, 0.0, 0.0]
    img = _img([target, dim, [1.0, 1.0, 1.0], dim, [1.0, 1.0, 1.0], dim])
    m = color_mask(img, target, 0.15).ravel()
    assert list(m) == [True, True, False, False, False, False]


def test_shading_admits_only_along_the_target_hue():
    """Dimming is admitted; a different hue at the same brightness is not.

    All three candidates sit next to a plainly-matched pixel, so connectivity
    is not what decides here: the hue is.
    """
    target = [1.0, 0.0, 0.0]
    img = _img([target, [0.3, 0.0, 0.0],     # the target, dimmed   -> keep
                target, [0.0, 0.3, 0.0],     # another hue, as dark -> drop
                target, [0.3, 0.0, 0.3]])    # dark magenta         -> drop
    m = color_mask(img, target, 0.15).ravel()
    assert list(m) == [True, True, True, False, True, False]


def test_shading_does_not_admit_black_or_gray():
    """Ink dark enough to have lost its hue stays out, even touching the curve.

    Black lies on every shading ray (s = 0) and mid-gray is close to the red
    one, so both would ride in on the perpendicular miss alone; the brightness
    floor and the achromatic guard are what stop them.
    """
    target = [1.0, 0.0, 0.0]
    img = _img([target, [0.0, 0.0, 0.0], target, [0.02, 0.02, 0.02],
                target, [0.5, 0.5, 0.5]])
    m = color_mask(img, target, 0.15).ravel()
    assert list(m) == [True, False, True, False, True, False]


def test_shading_is_off_for_an_achromatic_target():
    """A gray target's shading ray is the neutral axis itself.

    Were it enabled, every black rule and letter in the figure would join the
    mask of a gray curve. The gate is the same target-chroma test the guard
    uses, so a black/gray curve pick behaves exactly as before.
    """
    target = [0.7, 0.7, 0.7]
    img = _img([target, [0.1, 0.1, 0.1]])   # far from the target in plain distance
    m = color_mask(img, target, 0.15).ravel()
    assert list(m) == [True, False]
