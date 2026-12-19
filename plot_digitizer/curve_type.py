"""Whether a figure is drawn as a continuous line or as discrete markers.
Port of ``digitizer_detect_curve_type.m``.

The candidate colors are the ones :func:`find_curve_colors` already ranks. What
is added here is a look at the *shape* of the ink each of them selects. A marker
series is several separate blobs, each compact (as wide as it is tall, whichever
way it points), all of about one size, standing clear of one another and
together holding a good part of that color's ink. One long stroke fails that,
and so does a dashed one: a dash is a piece of a line, longer than the line is
thick, which the second moments below measure at any angle.

Markers strung on a connecting line of their own color fuse into a single
component and read as a line. That is the useful answer rather than a wrong one:
the line runs through the markers, so tracing it digitizes the same curve,
whereas marker mode on a continuous stroke returns nothing usable.

Two things that are not curve ink are kept out by construction. Text is compact
and comes in similar sizes, but the letters of a word stand closer together than
their own width; and tick marks reaching in from the frame all touch the edge of
the region. Both tests are cheaper than recognizing what those things are.
"""

import numpy as np

from .color_mask import color_mask
from .connected_components import connected_components
from .find_curve_colors import find_curve_colors

__all__ = ["detect_curve_type", "marker_like_count"]

# Candidate colors examined. More than one, because a figure of several series
# has several colors worth the test, and on a figure with no markers at all the
# marker ranking has only furniture to put first.
_CANDIDATES = 4
# Ink below this is an anti-aliasing fragment, not a blob. Same floor the
# marker ranking in find_curve_colors uses.
_MIN_SIZE = 20
# Smallest a marker can be, in pixels across. Below this the ink is a stroke:
# the dots of a dotted line are as wide as the line that drew them, around 9 px
# at print resolution, where the smallest printed symbol runs to 12.
_MIN_EXTENT = 10
# A marker series has at least this many blobs.
_MIN_MARKERS = 4
# Share of a color's ink that has to sit in marker-shaped blobs. Low, because
# a series whose markers overlap through part of the curve has much of its ink
# in the fused stretches.
_INK_FRAC = 0.25
# Share of those blobs that has to be within a factor of two of the median size.
_UNIFORM_FRAC = 0.7
# What "marker-shaped" means: no longer than this next to its width, covering
# this much of its bounding box, and small next to the plot region.
_ELONGATION_MAX = 1.6
_FILL_MIN = 0.2
_EXTENT_FRAC = 0.25
# Markers stand apart by at least half their own size again; the letters of a
# word do not.
_SPACING_MIN = 1.5
# Variance of a one-pixel-wide strip, the narrowest a component can be. Keeps
# the elongation of a single-pixel line finite.
_VAR_FLOOR = 1.0 / 12.0


def _shape_stats(labels, sizes):
    """Per-component geometry: bounding box, box fill, elongation, centroid.

    Elongation is the ratio of the two principal standard deviations of the
    pixel positions, so it reads a diagonal dash as elongated where the width
    and height of an upright bounding box cannot.
    """
    n = sizes.size
    nz = np.nonzero(labels)
    rows = nz[0].astype(np.float64) + 1.0
    cols = nz[1].astype(np.float64) + 1.0
    lab = labels[nz] - 1

    r0 = np.full(n, np.inf)
    r1 = np.full(n, -np.inf)
    c0 = np.full(n, np.inf)
    c1 = np.full(n, -np.inf)
    np.minimum.at(r0, lab, rows)
    np.maximum.at(r1, lab, rows)
    np.minimum.at(c0, lab, cols)
    np.maximum.at(c1, lab, cols)
    w = c1 - c0 + 1.0
    h = r1 - r0 + 1.0

    mr = np.bincount(lab, weights=rows, minlength=n) / sizes
    mc = np.bincount(lab, weights=cols, minlength=n) / sizes
    srr = np.bincount(lab, weights=rows * rows, minlength=n) / sizes - mr * mr
    scc = np.bincount(lab, weights=cols * cols, minlength=n) / sizes - mc * mc
    src = np.bincount(lab, weights=rows * cols, minlength=n) / sizes - mr * mc
    half = 0.5 * (srr + scc)
    radius = np.sqrt(np.maximum(0.25 * (srr - scc) ** 2 + src * src, 0.0))
    lam1 = np.maximum(half + radius, _VAR_FLOOR)
    lam2 = np.maximum(half - radius, _VAR_FLOOR)

    return {
        "extent": np.maximum(w, h),
        "fill": sizes / (w * h),
        "elongation": np.sqrt(lam1 / lam2),
        "cx": mc,
        "cy": mr,
        "box": (c0, c1, r0, r1),
    }


def _median_spacing(cx, cy):
    """Median distance from a blob center to the nearest other one."""
    d2 = (cx.reshape(-1, 1) - cx.reshape(1, -1)) ** 2 + (cy.reshape(-1, 1) - cy.reshape(1, -1)) ** 2
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(d2.min(axis=1))))


def marker_like_count(mask, extent_cap, bounds):
    """How many marker-shaped blobs ``mask`` holds, or 0 if it is not a series.

    ``extent_cap`` is the largest a blob may be, in pixels across, and
    ``bounds`` the ``[c0, c1, r0, r1]`` edges of the region the mask was built
    in. A blob reaching an edge does not count: it is either a marker the
    region cut in half or ink from outside reaching in, which is what a tick
    mark pointing into the plot is.
    """
    labels, sizes = connected_components(mask)
    sizes = np.asarray(sizes, dtype=np.float64).ravel()
    if sizes.size == 0:
        return 0

    big = sizes >= _MIN_SIZE
    ink = float(sizes[big].sum())
    if ink <= 0:
        return 0

    g = _shape_stats(labels, sizes)
    c0, c1, r0, r1 = g["box"]
    inside = (c0 > bounds[0]) & (c1 < bounds[1]) & (r0 > bounds[2]) & (r1 < bounds[3])
    compact = (big & inside & (g["extent"] >= _MIN_EXTENT) & (g["extent"] <= extent_cap)
               & (g["fill"] >= _FILL_MIN) & (g["elongation"] <= _ELONGATION_MAX))

    n_compact = int(compact.sum())
    if n_compact < _MIN_MARKERS:
        return 0
    if float(sizes[compact].sum()) < _INK_FRAC * ink:
        return 0

    med = float(np.median(sizes[compact]))
    typical = np.count_nonzero((sizes[compact] >= 0.5 * med) & (sizes[compact] <= 2.0 * med))
    if typical < _UNIFORM_FRAC * n_compact:
        return 0
    spacing = _median_spacing(g["cx"][compact], g["cy"][compact])
    if spacing < _SPACING_MIN * float(np.median(g["extent"][compact])):
        return 0
    return n_compact


def detect_curve_type(rgb, roi_px):
    """Return ``(mode, n_markers)``: ``'markers'`` or ``'line'``, and the blob
    count that decided it (0 in line mode)."""
    colors, _, tols = find_curve_colors(rgb, roi_px, _CANDIDATES, "markers")
    roi = np.ravel(np.asarray(roi_px, dtype=float))
    H, W = np.asarray(rgb).shape[0], np.asarray(rgb).shape[1]
    # The rectangle color_mask actually keeps, clipped the same way it clips.
    bounds = (max(1, int(np.ceil(roi[0]))), min(W, int(np.floor(roi[1]))),
              max(1, int(np.ceil(roi[2]))), min(H, int(np.floor(roi[3]))))
    extent_cap = _EXTENT_FRAC * min(roi[1] - roi[0], roi[3] - roi[2])

    best = 0
    for k in range(np.asarray(colors).shape[0]):
        mask = color_mask(rgb, colors[k, :], float(np.ravel(tols)[k]), roi_px)
        best = max(best, marker_like_count(mask, extent_cap, bounds))
    return ("markers" if best >= _MIN_MARKERS else "line"), best
