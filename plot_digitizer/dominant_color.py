"""The color of the ink inside a rectangle. Port of ``digitizer_dominant_color.m``.

Used for the marker example: the rectangle is dragged around one marker, so the
color to extract with is the marker's, not whatever the rest of the figure is
drawn in. The page shows through around the marker, so the background is read
from the rectangle's own border and the ink is what stands furthest from it.
"""

import numpy as np

from ._matlab import to_unit

__all__ = ["dominant_color"]

_SQRT3 = np.sqrt(3.0)
# A rectangle whose contents are all within this of its border holds no ink:
# either it is entirely background, or it is entirely inside a filled shape.
# Same distance find_curve_colors calls background-like.
_MIN_CONTRAST = 0.08
# The ink is the half of the contrast range furthest from the background, which
# excludes anti-aliased edge pixels, blends of the two.
_CORE_FRAC = 0.5


def dominant_color(rgb, box_px):
    """Return ``(color, tolerance)`` for the ink in ``box_px``.

    ``box_px`` is ``[xmin, xmax, ymin, ymax]`` in 1-based pixels. ``color`` is
    ``1x3`` RGB in [0, 1], or ``0x3`` when the rectangle holds no ink. The
    tolerance is half the distance from the ink to the background, clamped to
    the range :func:`find_curve_colors` uses.
    """
    img = to_unit(rgb)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    H, W = img.shape[0], img.shape[1]

    box = np.ravel(np.asarray(box_px, dtype=float))
    c0 = max(1, int(np.ceil(box[0])))
    c1 = min(W, int(np.floor(box[1])))
    r0 = max(1, int(np.ceil(box[2])))
    r1 = min(H, int(np.floor(box[3])))
    if c1 < c0 or r1 < r0:
        return np.zeros((0, 3)), np.zeros((0,))
    crop = img[r0 - 1:r1, c0 - 1:c1, :]
    h, w = crop.shape[0], crop.shape[1]

    ring = np.zeros((h, w), dtype=bool)
    ring[0, :] = True
    ring[h - 1, :] = True
    ring[:, 0] = True
    ring[:, w - 1] = True
    bg = np.median(crop[ring, :], axis=0)

    d = np.sqrt(np.sum((crop - bg.reshape(1, 1, 3)) ** 2, axis=2)) / _SQRT3
    dmax = float(d.max())
    if dmax < _MIN_CONTRAST:
        return np.zeros((0, 3)), np.zeros((0,))

    core = d >= max(_CORE_FRAC * dmax, _MIN_CONTRAST)
    color = np.median(crop[core, :], axis=0)
    contrast = float(np.sqrt(np.sum((color - bg) ** 2)) / _SQRT3)
    tol = min(max(0.5 * contrast, 0.15), 0.45)
    return color.reshape(1, 3), np.array([tol])
