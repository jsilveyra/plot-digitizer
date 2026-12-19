"""Rejoin a solid stroke that another curve is drawn on top of.

A published figure with several curves in one axes draws them in some order, and
the ones drawn later cover the ones drawn earlier. Where they cross, the curve
underneath simply is not in the image any more. Its color mask comes back in
pieces, the tracer keeps the largest of them, and the extraction stops at the
first crossing, returning a fragment whose every point is correctly on the
curve.

This is not the same problem as a dashed line, though it looks identical once
the mask is binary. The distinction is what is *in* the gap:

* a dash gap is blank page, and how far to reach across one is a guess, which
  is why it is a user setting (Dash gap);
* an occlusion gap is full of ink belonging to some other curve, and that ink
  is evidence. Nothing has to be guessed: the reason the stroke stops here is
  visible in the image.

So this pass reaches much further than dash bridging would, but only where it
can see something covering the gap, and only between two stroke ends that point
at each other. Bridging a dashed curve remains the Dash gap setting's job.

Coordinates here are 0-based ``[row, col]``, matching :mod:`dash_bridge`, whose
endpoint geometry this reuses rather than reimplementing.
"""

import numpy as np

from ._matlab import luminance, to_unit
from .connected_components import connected_components
from ._matlab import mround
from .dash_bridge import (_component_pixels, _geodesic_farthest_pair, _leaf_direction,
                          _skeleton_leaves, _tip_to_junction)
from .skeletonize import drop_corners, skeletonize

__all__ = ["bridge_occlusions", "other_ink_mask"]

# Above this luminance a pixel is blank page rather than anything drawn.
_PAGE_LUMA = 0.85
# How densely a gap must be covered by other ink to count as an occlusion, for
# the shortest and the longest bridge on offer. The requirement rises with the
# span because that is what keeps a generous reach honest: a short hop needs
# only to look covered, while a bridge reaching a tenth of the figure has to be
# covered along essentially all of it. Neither is 1, because the covering curve
# is anti-aliased at its edges.
_COVERED_FRAC = 0.6
_COVERED_FRAC_FAR = 0.9
# How far a bridge may reach, as a fraction of the ROI diagonal. Where three
# curves converge and cross the one being traced, the stretch hidden underneath
# them runs to several tens of pixels, so a cap sized for a single crossing is
# not enough: on a validation figure it left the loop in exactly two halves,
# with a 54 px occlusion between them.
_MAX_SPAN_FRAC = 0.12
# How closely both ends must point at each other, again as a function of span.
# A short hop may bend, because a stroke can genuinely turn while it is hidden
# behind something narrow. A long one may not: over that distance only a stroke
# running dead straight into the occlusion and out the other side is credible,
# and without this a generous reach starts joining a curve to its neighbors
# through whatever ink happens to lie between them.
_MIN_COS = 0.5
_MIN_COS_FAR = 0.9
_MAX_PASSES = 8
# How closely both ends must point along the chord before a curved bridge is
# tried, as a cosine.
_ARC_COS = 0.8


def other_ink_mask(rgb, target_mask):
    """Pixels that are drawn on, but are not the color being traced.

    Deliberately color-blind about *what* covers the curve: another data curve,
    an axis line, a label. Anything that is not page and is not the target is
    something the stroke could be hiding behind.
    """
    dark = luminance(to_unit(rgb)) < _PAGE_LUMA
    return dark & ~np.asarray(target_mask, dtype=bool)


def _segment_points(p1, p2):
    """Integer pixels along the straight segment, endpoints included.

    One sample per step along the dominant axis, which is what draws a thin
    8-connected line with no doubled pixels. Note this is NOT the sampling
    ``dash_bridge`` uses. That one steps by Euclidean length, which puts
    about 1.4 times as many samples on a diagonal and rasterizes it two pixels
    wide in places. The two stages really do differ here, and the occlusion
    bridge follows ``digitizer_bridge_occlusions.m``.

    MATLAB's round (half away from zero), not numpy's (half to even): a
    coordinate landing exactly on .5 would otherwise go a pixel the other way.
    """
    n = int(max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1]))) + 1
    t = np.linspace(0.0, 1.0, max(n, 2))
    rr = mround(p1[0] + (p2[0] - p1[0]) * t).astype(np.int64)
    cc = mround(p1[1] + (p2[1] - p1[1]) * t).astype(np.int64)
    return rr, cc


def _draw_segment(mask, p1, p2):
    """Rasterize a 1-px straight line between two ``[row, col]`` points."""
    rr, cc = _segment_points(p1, p2)
    h, w = mask.shape
    ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    mask[rr[ok], cc[ok]] = True
    return mask


def _covered_fraction(other_ink, mask, p1, p2):
    """How much of the gap between two ends is covered by other ink.

    Pixels already belonging to the traced stroke are not counted either way:
    the segment starts and ends inside the two components it is joining, and
    those pixels say nothing about what is in between.
    """
    h, w = other_ink.shape
    rr, cc = _segment_points(p1, p2)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr, cc = rr[inside], cc[inside]
    if rr.size == 0:
        return 0.0
    gap = ~mask[rr, cc]
    if not gap.any():
        return 1.0     # nothing in between is missing; joining costs nothing
    return float(other_ink[rr[gap], cc[gap]].mean())


def _arc_points(p1, p2, u1, u2):
    """Pixels of the cubic that leaves ``p1`` along ``u1`` and reaches ``p2`` along ``-u2``.

    A cubic Hermite curve with tangents as long as the chord, sampled three
    times per pixel of chord and stripped of repeated pixels.
    """
    d = float(np.hypot(*(p2 - p1)))
    t = np.linspace(0, 1, int(3 * d) + 2)[:, None]
    c = ((2 * t ** 3 - 3 * t ** 2 + 1) * p1 + (t ** 3 - 2 * t ** 2 + t) * d * u1
         + (-2 * t ** 3 + 3 * t ** 2) * p2 + (t ** 3 - t ** 2) * d * (-u2))
    c = mround(c).astype(np.int64)
    return c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]


def _curved_bridge(out, other_ink, mask, p1, p2, u1, u2, need):
    """Draw a curved bridge between two ends if other ink covers it. Returns True if drawn.

    A curve hidden where it bends leaves a gap whose straight chord runs off
    the covering ink. The arc follows both ends' directions instead, and is
    tried only when they roughly agree with the chord.
    """
    w = (p2 - p1) / np.hypot(*(p2 - p1))
    if u1 @ w < _ARC_COS or u2 @ -w < _ARC_COS:
        return False
    c = _arc_points(p1, p2, u1, u2)
    h, wd = mask.shape
    if c.min() < 0 or c[:, 0].max() >= h or c[:, 1].max() >= wd:
        return False
    gap = ~mask[c[:, 0], c[:, 1]]
    if not gap.any() or other_ink[c[gap, 0], c[gap, 1]].mean() < need:
        return False
    out[c[:, 0], c[:, 1]] = True
    return True


def _trim_tips(skel, width):
    """Drop every tip shorter than ``width`` that ends at a junction.

    A slanted cut through a stroke thins into a fork, whose prongs point
    sideways off the stroke. Each such tip is erased and what remains is
    thinned again.
    """
    skel = skel.copy()
    pts, _ = _skeleton_leaves(skel, np.ones(skel.shape, dtype=np.int64))
    gone = []
    for p in pts:
        tip = _tip_to_junction(skel, p, width)
        if tip is not None:
            gone += tip[1]
    for r, c in gone:
        skel[r, c] = False
    return skeletonize(skel)


def _local_direction(rows, cols, end, radius):
    """Which way the stroke is heading as it leaves ``end``.

    From the end back to the center of mass of the pixels near it, then
    reversed, so it points out of the component.

    Deliberately local. The whole component's chord is the obvious thing to use
    and is wrong on anything curved: a quarter of a hysteresis loop has a chord
    running diagonally across it while both of its tips head somewhere else
    entirely, and the two disagreed enough to reject genuine rejoins whose gap
    was visibly full of the covering curve.
    """
    d = np.hypot(rows - end[0], cols - end[1])
    near = d <= radius
    if np.count_nonzero(near) < 2:
        near = d <= 2 * radius
        if np.count_nonzero(near) < 2:
            return np.zeros(2)
    v = np.array([end[0] - rows[near].mean(), end[1] - cols[near].mean()], dtype=float)
    nv = float(np.hypot(v[0], v[1]))
    return v / nv if nv > 0 else np.zeros(2)


def _pass(mask, other_ink, max_span, tangent_radius):
    """One greedy pass. Returns ``(mask, n_bridges)``."""
    labels, sizes = connected_components(mask)
    n = sizes.size
    if n < 2:
        return mask, 0

    rows_all, cols_all, starts = _component_pixels(labels, sizes)
    pts, comp_id, out_dir = [], [], []
    for k in range(1, n + 1):
        lo, hi = int(starts[k - 1]), int(starts[k])
        rows, cols = rows_all[lo:hi], cols_all[lo:hi]
        pa, pb = _geodesic_farthest_pair(rows, cols)
        if pa is None:
            continue
        for end in (np.array(pa, dtype=float), np.array(pb, dtype=float)):
            pts.append(end)
            comp_id.append(k)
            out_dir.append(_local_direction(rows, cols, end, tangent_radius))
    if len(pts) < 2:
        return mask, 0
    pts = np.array(pts)
    comp_id = np.array(comp_id)
    out_dir = np.array(out_dir)

    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    dist[comp_id[:, None] == comp_id[None, :]] = np.inf

    out = np.array(mask, dtype=bool, copy=True)
    n_bridges = 0
    joined = set()
    # Shortest candidate first, so the obvious rejoin wins over a long shot.
    for i, j in sorted(zip(*np.triu_indices(len(pts), 1)), key=lambda ij: dist[ij]):
        d = dist[i, j]
        if not np.isfinite(d) or d > max_span:
            break
        a, b = int(comp_id[i]), int(comp_id[j])
        key = (min(a, b), max(a, b))
        if key in joined:
            continue
        v = pts[j] - pts[i]
        nv = float(np.hypot(v[0], v[1]))
        if nv <= 0:
            continue
        v = v / nv
        # Each end must be heading toward the other, not sideways past it, and
        # the further the reach the more exactly it must do so.
        reach = min(1.0, d / max_span)
        min_cos = _MIN_COS + (_MIN_COS_FAR - _MIN_COS) * reach
        if float(out_dir[i] @ v) < min_cos or float(out_dir[j] @ -v) < min_cos:
            continue
        need = _COVERED_FRAC + (_COVERED_FRAC_FAR - _COVERED_FRAC) * reach
        if _covered_fraction(other_ink, mask, pts[i], pts[j]) >= need:
            out = _draw_segment(out, pts[i], pts[j])
        elif not _curved_bridge(out, other_ink, mask, pts[i], pts[j],
                                out_dir[i], out_dir[j], need):
            continue
        joined.add(key)
        n_bridges += 1
    return out, n_bridges


def _leaf_pass(mask, other_ink, max_span, tangent_radius):
    """Join skeleton leaves across covered gaps. Returns ``(mask, n_bridges)``.

    The first stage sees two ends per component and joins two components at
    most once. That leaves a covered gap open in two places: at a merged tip cut
    through both of its branches, a piece with three ends, and at the last gap
    of a closed curve, whose two ends are by then on one component. Leaves have
    neither limit, and the evidence asked for is the same: both ends pointing at
    each other, and other ink along the gap between them. Short side tips are
    trimmed first, so that every leaf points the way its stroke runs.
    """
    labels, _ = connected_components(mask)
    skel = drop_corners(skeletonize(mask))
    skel = drop_corners(_trim_tips(skel, np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)))
    pts, _ = _skeleton_leaves(skel, labels)
    ends = []
    for p in pts:
        d, length = _leaf_direction(skel, p, tangent_radius)
        if length >= 0.5 * tangent_radius:
            ends.append((p, d))
    m = len(ends)
    if m < 2:
        return mask, 0
    xy = np.array([p for p, _ in ends])
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    iu, ju = np.triu_indices(m, k=1)
    order = np.argsort(dist[iu, ju], kind="stable")
    out = np.array(mask, dtype=bool, copy=True)
    used = np.zeros(m, dtype=bool)
    n_bridges = 0
    for t in order:
        i, j = int(iu[t]), int(ju[t])
        d = float(dist[i, j])
        if d > max_span:
            break
        if used[i] or used[j] or d <= 0:
            continue
        v = (xy[j] - xy[i]) / d
        reach = min(1.0, d / max_span)
        min_cos = _MIN_COS + (_MIN_COS_FAR - _MIN_COS) * reach
        if float(ends[i][1] @ v) < min_cos or float(ends[j][1] @ -v) < min_cos:
            continue
        need = _COVERED_FRAC + (_COVERED_FRAC_FAR - _COVERED_FRAC) * reach
        if _covered_fraction(other_ink, mask, xy[i], xy[j]) >= need:
            out = _draw_segment(out, xy[i], xy[j])
        elif not _curved_bridge(out, other_ink, mask, xy[i], xy[j],
                                ends[i][1], ends[j][1], need):
            continue
        used[i] = used[j] = True
        n_bridges += 1
    return out, n_bridges


def bridge_occlusions(mask, rgb, roi_diag, max_span_frac=_MAX_SPAN_FRAC):
    """Join stroke ends across gaps that other ink covers.

    ``mask`` is the target-color mask; ``rgb`` the original image, which is
    what says whether a gap is covered or blank. Returns ``(mask, n_bridges)``.
    A curve nothing crosses is one component and falls straight through.
    """
    out = np.array(mask, dtype=bool, copy=True)
    other_ink = other_ink_mask(rgb, out)
    max_span = max(6.0, max_span_frac * float(roi_diag))
    # Far enough along the stroke to average out the jaggedness of a rasterized
    # line, short enough to still be the direction at the tip rather than of
    # the whole piece.
    tangent_radius = max(4.0, 0.01 * float(roi_diag))
    total = 0
    for _ in range(_MAX_PASSES):
        out, nb = _pass(out, other_ink, max_span, tangent_radius)
        total += nb
        if nb == 0:
            break
    out, nb = _leaf_pass(out, other_ink, max_span, tangent_radius)
    return out, total + nb
