"""Binary mask of pixels close to a target color. Port of ``digitizer_color_mask.m``."""

import numpy as np

from ._matlab import to_unit
from .connected_components import connected_components

# A target this chromatic engages the achromatic-rejection guard below; pixels
# at or below ``_PIX_CHROMA_MIN`` chroma are then dropped. Both thresholds are
# verbatim from ``digitizer_color_mask.m``.
_TARGET_CHROMA_MIN = 0.15
_PIX_CHROMA_MIN = 0.05
# Shaded-curve admission: how much of the target's brightness a pixel must keep
# to be read as "the curve, with something dark drawn over it" rather than as
# ink of its own. Below this the hue of an 8-bit pixel is too coarsely
# quantized to tell one dark color from another.
_SHADE_MIN = 0.15


def _rect_slices(rect, h, w):
    """MATLAB ``cols = max(1,ceil(x1)):min(w,floor(x2))`` as 0-based slices.

    Returns ``None`` when the rectangle is empty after clamping.
    """
    r = np.ravel(np.asarray(rect, dtype=float))
    c0 = max(1, int(np.ceil(r[0])))
    c1 = min(w, int(np.floor(r[1])))
    r0 = max(1, int(np.ceil(r[2])))
    r1 = min(h, int(np.floor(r[3])))
    if c1 < c0 or r1 < r0:
        return None
    return slice(r0 - 1, r1), slice(c0 - 1, c1)


def roi_pixel_count(roi_px, shape):
    """How many pixels the ROI rectangle actually covers in an image of ``shape``.

    Clipped the same way :func:`_rect_slices` clips, so it is the denominator a
    mask built through that rectangle was measured over, and never smaller than
    one.
    """
    h, w = int(shape[0]), int(shape[1])
    sl = _rect_slices(roi_px, h, w)
    if sl is None:
        return 1
    rows, cols = sl
    return max(1, (rows.stop - rows.start) * (cols.stop - cols.start))


class ColorField:
    """The tolerance-independent half of :func:`color_mask`, computed once.

    Everything except the ``distance <= tolerance`` comparison depends only on
    the image, the target color and the rectangles: the per-pixel distance, the
    achromatic-rejection guard, and the ROI/exclusion geometry. The tracer sweeps
    a ladder of tolerances over one image, so computing those once and reusing
    them turns the whole sweep into one pass plus a threshold per rung.
    """

    def __init__(self, rgb, target_color, roi_px=None, exclude_px=None):
        img = to_unit(rgb)
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)

        target_flat = np.asarray(target_color, dtype=float).ravel()
        target = target_flat.reshape(1, 1, 3)
        self.distance = np.sqrt(np.sum((img - target) ** 2, axis=2)) / np.sqrt(3.0)

        h, w = self.distance.shape
        allowed = None
        chromatic_target = float(target_flat.max() - target_flat.min()) > _TARGET_CHROMA_MIN
        if chromatic_target:
            allowed = (img.max(axis=2) - img.min(axis=2)) > _PIX_CHROMA_MIN

        # Distance to the *shading ray*: the colors {s * target, 0 <= s <= 1},
        # which is what the curve looks like where a darker mark is drawn over
        # it. An axis rule or a gridline crossing the curve does not replace the
        # ink, it dims it. Red [255 1 1] under this figure's H = 0 rule reads
        # [76 0 0], the same hue at 0.30 of the brightness. Plain distance to the
        # target puts that 0.41 away and the mask breaks in two, so the tracer
        # has to bridge a gap whose contents it could simply have read.
        # `s` is the projection onto the ray, `distance_shaded` the perpendicular
        # miss; keeping them separate is what distinguishes "the curve, dimmed"
        # from "some other dark ink". Only for a chromatic target: a gray
        # target's shading ray is the whole neutral axis, which every black
        # letter and rule in the figure lies on.
        self.distance_shaded = None
        if chromatic_target:
            denom = float(np.sum(target_flat ** 2))
            if denom > 0:
                s = np.clip(np.sum(img * target, axis=2) / denom, 0.0, 1.0)
                self.distance_shaded = np.where(
                    s >= _SHADE_MIN,
                    np.sqrt(np.sum((img - s[:, :, None] * target) ** 2, axis=2)) / np.sqrt(3.0),
                    np.inf,
                )

        if roi_px is not None and len(np.ravel(roi_px)) >= 4:
            keep = np.zeros((h, w), dtype=bool)
            sl = _rect_slices(roi_px, h, w)
            if sl is not None:
                keep[sl] = True
            allowed = keep if allowed is None else (allowed & keep)

        if exclude_px is not None:
            rects = np.atleast_2d(np.asarray(exclude_px, dtype=float))
            if rects.size:
                if allowed is None:
                    allowed = np.ones((h, w), dtype=bool)
                for row in rects:
                    sl = _rect_slices(row, h, w)
                    if sl is not None:
                        allowed[sl] = False

        self.allowed = allowed

    def at(self, tolerance):
        """The mask :func:`color_mask` would return for this tolerance."""
        mask = self.distance <= tolerance
        if self.allowed is not None:
            mask &= self.allowed

        # Shaded pixels join the mask only where they continue ink the plain
        # test already found. Color cannot tell them apart on its own: a figure
        # saved through a lossy codec, or one drawn with dark navy text, leaves
        # single pixels all over the page that sit exactly on a saturated
        # target's shading ray. On one of the validation figures that is 1554
        # of them, 98% nowhere near the curve. What separates the two is where
        # they lie, not what color they are. A rule crossing the curve leaves
        # dimmed pixels *continuous with* the stroke on both sides of it, so
        # keeping only the components of the union that contain at least one
        # plainly-matched pixel recovers the crossing and discards the speckle.
        if self.distance_shaded is None:
            return mask
        shaded = self.distance_shaded <= tolerance
        if self.allowed is not None:
            shaded &= self.allowed
        shaded &= ~mask
        if not shaded.any():
            return mask
        labels, _ = connected_components(mask | shaded)
        seeded = np.zeros(int(labels.max()) + 1, dtype=bool)
        seeded[labels[mask]] = True
        seeded[0] = False
        return mask | (shaded & seeded[labels])


def color_mask(rgb, target_color, tolerance, roi_px=None, exclude_px=None):
    """Return an ``HxW`` boolean mask of pixels within ``tolerance`` of the target.

    A pixel is kept when ``||pixel - target|| / sqrt(3) <= tolerance`` (both in
    ``[0, 1]`` RGB).

    ``roi_px = [xmin, xmax, ymin, ymax]`` (pixel coords, x=col, y=row) restricts
    to a region; ``None`` uses the whole image. ``exclude_px`` is an ``Nx4``
    array of the same rectangles, applied **after** ``roi_px``: pixels inside any
    row are dropped. Those are the user's "never extract from here" regions
    (panel labels, legends, inline text).

    Shaded-curve admission: a pixel is also kept when it is the target color
    *dimmed*: within ``tolerance`` of the ray ``{s * target}`` and retaining at
    least ``_SHADE_MIN`` of the target's brightness. Where an axis rule or a
    gridline is drawn over the curve the ink is not replaced, only darkened, and
    without this the mask breaks at every such crossing and the occlusion bridge
    has to reconstruct by geometry a stretch of curve that is still legible in
    the image. Only chromatic targets qualify (see the guard below), so a black
    or gray curve is unaffected.

    Achromatic-rejection guard: when the target color is clearly chromatic
    (its own chroma, ``max - min`` channel, exceeds 0.15), near-neutral pixels
    (chroma <= 0.05) are dropped. Plain RGB distance can coincidentally place a
    mid-gray pixel (an anti-aliased frame line, gridline, tick or text edge)
    within tolerance of a saturated target at just the right luminance; the
    guard removes those while keeping anti-aliased *curve*-colored edge pixels,
    which retain some of the curve's hue.

    For several tolerances over the same image, build a :class:`ColorField` once
    and call its ``at`` method instead.
    """
    return ColorField(rgb, target_color, roi_px, exclude_px).at(tolerance)
