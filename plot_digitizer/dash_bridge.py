"""Reconnect a dashed stroke before skeletonizing. Port of the
``local_bridge_dashes*`` family in ``digitizer_trace_curve.m``.

The joining rule is the gap closing of line-drawing vectorization: two
endpoints are joined when they are mutually nearest and roughly collinear.

  [1] Noris, Hornung, Sumner, Simmons & Gross, "Topology-driven vectorization
      of clean line drawings", *ACM TOG* 32(1):4, 2013.

The tracer's isotropic dilation only closes hairline (~1 px) anti-aliasing gaps;
it cannot span a real dash gap of several pixels. A dashed stroke therefore
survives the size floor as **one connected component per dash**, and the tracer
downstream sees dozens of fragments instead of one curve. This module joins them
with thin straight segments first. It is a no-op for a solid stroke, which is a
single component.

Two stages:

**Stage 1** (:func:`_bridge_dashes_pass`, per component) runs repeatedly in
*strict* mode, where each bridge must be roughly collinear with both components'
own long axis: the right rule for rejoining two dashes of the same straight-ish
stretch. When that stalls, an *aligned* mode looks for the nearest end among
those that line up, which is what reaches a continuation lying farther off than
another branch of the curve. For a dashed **closed loop** that is not enough on its own: the two
branches meet at each tip through a genuine sharp turn, so strict collinearity
also refuses to close the tip. Once strict mode stalls and a closed loop is
expected, *relaxed* passes follow with the collinearity test dropped.

**Stage 2** (:func:`_bridge_leaves_pass`, per skeleton leaf, closed loops only)
exists because stage 1 pairs components by nearest *different-component*
distance: once two components merge it can never revisit a loose end that is
still dangling, because that end is now transitively "connected" to everything
else via a long detour around the shape. On a dashed closed loop this is exactly
what stage 1 leaves behind: each branch bridged into one component, both tips
still open. Stage 2 reasons from the current skeleton's *leaves* instead and
allows pairing two leaves on the **same** component, which is what closing a
dangling tail requires. It is deliberately not the primary mechanism: against a
raw, unbridged dash count it under-bridges badly, because a per-dash blob
skeletonizes into a short forked pair of leaves at its rounded cap and greedy
matching pairs those with each other before the real neighboring dash gets a
chance.

Coordinate convention here is **0-based ``[row, col]``**, unlike the 1-based
``[x, y]`` used at the package's public boundary. Every test in this module is
translation-invariant (distances, dot products, medians), so the origin choice
cannot change a decision; it only keeps array indexing direct.
"""

import numpy as np

from ._matlab import mround, mround_int
from .connected_components import connected_components
from .skeletonize import drop_corners, skeletonize

__all__ = ["bridge_dashes"]

_EPS = np.finfo(float).eps
# Components only ever decrease, so stage 1 converges fast; this is a hard stop.
_MAX_PASSES = 12
_MAX_LEAF_PASSES = 4
# How closely two leaves must point at each other, as a cosine.
_ALIGNED = 0.8
# A mask is dashed when it is at least this many pieces and no piece holds this
# share of the ink. A solid curve cut by a few crossings is not.
_DASHED_PIECES = 10
_DASHED_SHARE = 0.3
# An end is never farther from its own stroke than the dashes are apart, so an
# end carried on into the stroke reaches at most this many median gaps.
_EXTEND_GAPS = 1.5
# The widest a V may open (degrees) and still count as two dashes meeting tip
# to tip rather than a bend in one dash.
_APEX_DEG = 100.0
# A bridge free to go in any direction is refused when at least this share of
# its gap is covered by other ink, and the gap is longer than this many stroke
# widths: that gap is an occlusion, not a dash gap. A shorter one is a hop over
# the covering stroke itself, the join occlusion bridging would make, and is
# made here where the ends may have no direction occlusion bridging can read.
_HIDDEN_FRAC = 0.2
_HIDDEN_WIDTHS = 2.0


def _neighbor_table(rows, cols, shape):
    """For each component pixel, the indices of its 8 neighbors (-1 if none).

    Built once per component so BFS can walk an ``n x 8`` index table instead of
    touching the full image. Whole-image frontier dilation would cost
    O(diameter * H * W), which is ruinous for a long thin curve whose diameter
    is thousands of hops, while this is O(n) overall, matching MATLAB's queue.
    """
    h, w = shape
    n = rows.size
    idx = np.full((h, w), -1, dtype=np.int64)
    idx[rows, cols] = np.arange(n, dtype=np.int64)

    nbr = np.full((n, 8), -1, dtype=np.int64)
    k = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r2 = rows + dr
            c2 = cols + dc
            ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
            col = np.full(n, -1, dtype=np.int64)
            col[ok] = idx[r2[ok], c2[ok]]
            nbr[:, k] = col
            k += 1
    return nbr


def _bfs_dist(nbr, n, start):
    """8-connected BFS hop distance from pixel ``start``; -1 where unreachable.

    A long thin curve has a diameter of thousands of hops, so this runs
    thousands of times per component; the frontier is therefore deduplicated by
    a scratch stamp array rather than by sorting, and unvisited pixels are
    filtered out first so the dedupe sees the smallest possible array.
    """
    dist = np.full(n, -1, dtype=np.int64)
    seen_at = np.full(n, -1, dtype=np.int64)
    dist[start] = 0
    frontier = np.array([start], dtype=np.int64)
    d = 0
    while frontier.size:
        d += 1
        cand = nbr[frontier].ravel()
        cand = cand[cand >= 0]
        cand = cand[dist[cand] < 0]
        if cand.size == 0:
            break
        # Keep one entry per pixel: the last writer into seen_at wins, so the
        # position that reads its own index back is that pixel's sole survivor.
        pos = np.arange(cand.size)
        seen_at[cand] = pos
        frontier = cand[seen_at[cand] == pos]
        dist[frontier] = d
    return dist


def _component_pixels(labels, sizes):
    """Every component's pixels, grouped by label, from one pass over ``labels``.

    Component ``k`` occupies ``[starts[k-1]:starts[k]]`` of the returned arrays.
    Gathering them together matters: this runs once per bridging pass, and a
    dashed figure has one component per dash, so asking for each component
    separately (``np.nonzero(labels == k)``) would re-scan the whole image
    dozens of times per pass to find a few dozen pixels each time.
    """
    rows, cols = np.nonzero(labels)
    order = np.argsort(labels[rows, cols], kind="stable")
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return rows[order], cols[order], starts


def _geodesic_farthest_pair(rows, cols):
    """The two "loose ends" of one component, by a double geodesic walk.

    BFS from an arbitrary pixel to find the farthest pixel ``pa``, then BFS from
    ``pa`` to find the farthest ``pb``: the standard graph-diameter trick. Uses
    graph distance, not Euclidean: once components merge into bent shapes a
    Euclidean farthest-pair would cut across the bend.

    ``rows``/``cols`` are the component's own pixels in image coordinates, and
    the two points come back in those coordinates. Ties are broken by
    **column-major** pixel order, matching MATLAB's ``max``.
    """
    n = rows.size
    if n == 0:
        return None, None
    if n == 1:
        p = (int(rows[0]), int(cols[0]))
        return p, p

    # column-major ordering of this component's pixels, so every argmax below
    # resolves ties the way MATLAB's does
    order = np.lexsort((rows, cols))
    rows = rows[order]
    cols = cols[order]

    # The adjacency table is indexed through an image-shaped scratch array, so
    # it is built on the component's own bounding box rather than on the whole
    # figure. A neighbor outside that box cannot belong to this component, by
    # definition of a bounding box, so the graph is identical either way.
    r0 = int(rows.min())
    c0 = int(cols.min())
    box = (int(rows.max()) - r0 + 1, int(cols.max()) - c0 + 1)
    nbr = _neighbor_table(rows - r0, cols - c0, box)

    d1 = _bfs_dist(nbr, n, 0)  # start at the first pixel in column-major order
    ia = int(np.argmax(d1))
    d2 = _bfs_dist(nbr, n, ia)
    ib = int(np.argmax(d2))
    return (int(rows[ia]), int(cols[ia])), (int(rows[ib]), int(cols[ib]))


def _draw_segment(mask, p1, p2):
    """Rasterize a 1-px straight line between two ``[row, col]`` points (OR'd in).

    The caller's later dilation passes thicken it to match the stroke, exactly
    as for any other mask pixel.
    """
    # MATLAB's round (half away from zero), NOT numpy's round (half to even):
    # a bridge whose interpolated coordinates land exactly on .5 would otherwise
    # be rasterized one pixel off, which is enough to change the traced path.
    n_steps = max(2, mround_int(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) + 1)
    rr = mround(np.linspace(p1[0], p2[0], n_steps)).astype(int)
    cc = mround(np.linspace(p1[1], p2[1], n_steps)).astype(int)
    h, w = mask.shape
    rr = np.clip(rr, 0, h - 1)
    cc = np.clip(cc, 0, w - 1)
    mask[rr, cc] = True
    return mask


def _bridge_obstructed(labels, p1, p2, comp_i, comp_j, tol_px):
    """True if a component other than ``comp_i``/``comp_j`` lies on the segment.

    This is what stops a bridge cutting across the loop's *other* branch where
    it converges nearby: near a hysteresis tip, ascending and descending dashes
    can be mutual nearest neighbors and near-collinear despite belonging to
    different branches. A real dash-gap bridge never has another dash sitting on
    top of it. Restricted to the segment's own bounding box for speed.
    """
    h, w = labels.shape
    r0 = max(0, int(np.floor(min(p1[0], p2[0]) - tol_px)))
    r1 = min(h - 1, int(np.ceil(max(p1[0], p2[0]) + tol_px)))
    c0 = max(0, int(np.floor(min(p1[1], p2[1]) - tol_px)))
    c1 = min(w - 1, int(np.ceil(max(p1[1], p2[1]) + tol_px)))
    if r0 > r1 or c0 > c1:
        return False

    sub = labels[r0:r1 + 1, c0:c1 + 1]
    rr, cc = np.nonzero((sub > 0) & (sub != comp_i) & (sub != comp_j))
    if rr.size == 0:
        return False
    rr = rr + r0
    cc = cc + c0

    v = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=float)
    length = np.hypot(v[0], v[1])
    if length < _EPS:
        return False
    u = v / length
    dr = rr - p1[0]
    dc = cc - p1[1]
    proj = dr * u[0] + dc * u[1]
    perp = np.abs(dr * u[1] - dc * u[0])
    return bool(np.any((proj >= 0) & (proj <= length) & (perp <= tol_px)))


def _max_bridge(med_gap, gap_factor, roi_diag):
    """Max gap a bridge may span.

    ``gap_factor`` times the typical (median nearest-neighbor) dash gap, so it
    scales with the actual dash pattern rather than a fixed pixel count, floored
    and capped so a handful of dashes (noisy median) or a very large figure
    cannot produce a degenerate threshold. The cap scales with ``gap_factor``
    too (relative to its default of 3), so raising the knob for a wide-gapped
    pattern is not defeated by a cap sized for the default.
    """
    return min(max(gap_factor * med_gap, 6.0),
               max(0.06 * roi_diag, 20.0) * (gap_factor / 3.0))


def _typical_reach(mask, roi_diag, gap_factor):
    """How far a bridge may go, read off the dashes before any is joined."""
    labels, sizes = connected_components(mask)
    if sizes.size < 2:
        return 0.0
    rows_all, cols_all, starts = _component_pixels(labels, sizes)
    ends, comp = [], []
    for k in range(1, sizes.size + 1):
        lo, hi = int(starts[k - 1]), int(starts[k])
        pa, pb = _geodesic_farthest_pair(rows_all[lo:hi], cols_all[lo:hi])
        if pa is not None:
            ends += [pa, pb]
            comp += [k, k]
    if not ends:
        return 0.0
    ends, comp = np.array(ends, dtype=float), np.array(comp)
    diff = ends[:, None, :] - ends[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    dist[comp[:, None] == comp[None, :]] = np.inf
    nn = dist.min(axis=1)
    nn = nn[np.isfinite(nn)]
    return _max_bridge(float(np.median(nn)), gap_factor, roi_diag) if nn.size else 0.0


def _hidden(other_ink, mask, p1, p2, width):
    """True if the gap between two ends is long and enough of it is covered by other ink."""
    if other_ink is None or np.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= _HIDDEN_WIDTHS * width:
        return False
    from .occlusion_bridge import _covered_fraction
    return _covered_fraction(other_ink, mask, p1, p2) >= _HIDDEN_FRAC


def _bridge_dashes_pass(mask, labels, sizes, roi_diag, gap_factor, require_collinear,
                        aligned_only=False, merged=None, other_ink=None):
    """One greedy bridging pass over the current components.

    In the collinear modes an end on a ``merged`` piece is left alone: two
    geodesic ends cannot say where such a piece's strokes leave it. The relaxed
    mode refuses a gap that ``other_ink`` covers.

    The two geodesic walks per component are the largest single cost of tracing
    a dashed curve. They are not cached between passes: a strict-mode pass
    bridges every pair that qualifies, so nearly every component has changed by
    the next one, and what repetition there is falls mostly across
    tolerance-ladder rungs, where the masks differ and reuse would be unsound.
    """
    n = sizes.size
    if n < 2:
        return mask, 0

    ends = np.zeros((n, 2, 2))
    dirs = np.zeros((n, 2))
    seglen = np.zeros(n)
    rows_all, cols_all, starts = _component_pixels(labels, sizes)
    for k in range(1, n + 1):
        lo, hi = int(starts[k - 1]), int(starts[k])
        pa, pb = _geodesic_farthest_pair(rows_all[lo:hi], cols_all[lo:hi])
        if pa is None:
            continue
        ends[k - 1, :, 0] = pa
        ends[k - 1, :, 1] = pb
        v = np.array(pb, dtype=float) - np.array(pa, dtype=float)
        nv = float(np.hypot(v[0], v[1]))
        seglen[k - 1] = nv
        if nv > 0:
            dirs[k - 1, :] = v / nv

    # Typical dash half-width, from median (pixel area)/(long-axis length).
    stroke_width_est = np.median(sizes / np.maximum(seglen, 1.0))
    obstruct_tol_px = max(1.5, min(6.0, 0.75 * stroke_width_est))

    # 2n candidate endpoints, each tagged with its component and the OUTWARD
    # direction a bridge leaving it should continue in.
    m = 2 * n
    pts = np.zeros((m, 2))
    comp_id = np.zeros(m, dtype=np.int64)
    out_dir = np.zeros((m, 2))
    for k in range(n):
        pts[2 * k] = ends[k, :, 0]
        pts[2 * k + 1] = ends[k, :, 1]
        comp_id[2 * k] = k + 1
        comp_id[2 * k + 1] = k + 1
        out_dir[2 * k] = -dirs[k, :]
        out_dir[2 * k + 1] = dirs[k, :]

    # Pairwise distances between endpoints of DIFFERENT components only.
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    same = comp_id[:, None] == comp_id[None, :]
    dist[same] = np.inf

    nn_idx = np.argmin(dist, axis=1)
    nn_dist = dist[np.arange(m), nn_idx]
    finite_nn = nn_dist[np.isfinite(nn_dist)]
    if finite_nn.size == 0:
        return mask, 0
    max_bridge = _max_bridge(float(np.median(finite_nn)), gap_factor, roi_diag)

    if aligned_only:
        # Among the ends each dash points at, and is pointed at by, the one
        # best in line: distance divided by the square of both alignments, so
        # a slightly farther end straight ahead beats a nearer one off to the
        # side (the next dash of a neighboring branch). The reach above is
        # still the typical gap between ANY two ends, and is checked on the
        # true distance.
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = -diff / np.where(np.isfinite(dist), dist, np.inf)[:, :, None]
        ahead = np.einsum("ijk,ik->ij", unit, out_dir)
        dist[~((ahead >= 0.5) & (ahead.T >= 0.5))] = np.inf
        with np.errstate(invalid="ignore", divide="ignore"):
            cost = dist / (ahead * ahead.T) ** 2
        cost[~np.isfinite(dist)] = np.inf
        nn_idx = np.argmin(cost, axis=1)

    used = np.zeros(m, dtype=bool)
    if require_collinear and merged is not None:
        used |= merged[pts[:, 0].astype(int), pts[:, 1].astype(int)]
    n_bridges = 0
    for i in range(m):
        j = int(nn_idx[i])
        if not np.isfinite(dist[i, j]) or dist[i, j] > max_bridge:
            continue
        if int(nn_idx[j]) != i:
            continue  # require mutual nearest neighbor
        if used[i] or used[j]:
            continue
        bridge_v = pts[j] - pts[i]
        bn = float(np.hypot(bridge_v[0], bridge_v[1]))
        if bn < _EPS:
            continue
        bridge_u = bridge_v / bn
        if require_collinear:
            cos_i = float(np.dot(bridge_u, out_dir[i]))
            cos_j = float(np.dot(-bridge_u, out_dir[j]))
            if cos_i < 0.5 or cos_j < 0.5:
                continue  # not a plausible continuation of either dash's axis
        elif _hidden(other_ink, mask, pts[i], pts[j], stroke_width_est):
            continue
        if _bridge_obstructed(labels, pts[i], pts[j], comp_id[i], comp_id[j], obstruct_tol_px):
            continue
        mask = _draw_segment(mask, pts[i], pts[j])
        used[i] = True
        used[j] = True
        n_bridges += 1
    return mask, n_bridges


def _skeleton_leaves(skel, labels):
    """Leaf pixels of a 1-px skeleton: degree <= 1 in its 8-connected graph.

    An isolated stray pixel (degree 0) counts as its own leaf so it can still
    bridge. ``comp_id`` is each leaf's original *mask* component, used only to
    exclude "this leaf's own stroke" from the obstruction check.
    """
    rows, cols = np.nonzero(skel)
    if rows.size == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=np.int64)

    # MATLAB's find() enumerates column-major, and this order decides which of
    # two equal-length candidate bridges the greedy matching claims first:
    # ties are common (a symmetric loop tip produces several identical spans),
    # so row-major order here silently picks a different bridge.
    cm = np.lexsort((rows, cols))
    rows = rows[cm]
    cols = cols[cm]

    deg = np.zeros(rows.size, dtype=np.int64)
    h, w = skel.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r2 = rows + dr
            c2 = cols + dc
            ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
            hit = np.zeros(rows.size, dtype=bool)
            hit[ok] = skel[r2[ok], c2[ok]]
            deg += hit
    leaf = np.flatnonzero(deg <= 1)
    pts = np.column_stack([rows[leaf], cols[leaf]]).astype(float)
    comp_id = labels[rows[leaf], cols[leaf]]
    return pts, comp_id


def _bridge_leaves_pass(mask, roi_diag, gap_factor, other_ink=None):
    """Stage-2 relaxed pass over skeleton leaves.

    Pairs leaves by **global greedy shortest-first** matching, deliberately not
    stage 1's mutual-nearest rule: with three or more leaves clustered near one
    tip (the two true branch ends plus an ordinary dash that happens to land
    nearby), mutual-NN can deadlock, because the stray prefers branch A and so
    branch B's end never finds a mutual partner and is left dangling even though
    it is clearly the correct closest still-available match once the stray is
    spoken for. Sorting all candidate pairs by distance and claiming the
    shortest first has no such deadlock. No collinearity requirement: a real tip
    closes through a sharp turn, not a straight continuation. For the same
    reason a gap that ``other_ink`` covers is refused.
    """
    labels, _ = connected_components(mask)
    skel = skeletonize(mask)
    pts, comp_id = _skeleton_leaves(skel, labels)
    m = pts.shape[0]
    if m < 2:
        return mask, 0

    stroke_width_est = np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)
    obstruct_tol_px = max(1.5, min(6.0, 0.75 * stroke_width_est))

    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dist, np.inf)

    # Typical gap ~ median NEAREST-neighbor distance per leaf, not the median
    # of all pairwise distances (which far-apart pairs would dominate, giving a
    # wildly oversized threshold).
    nn_dist = dist.min(axis=1)
    finite_nn = nn_dist[np.isfinite(nn_dist)]
    if finite_nn.size == 0:
        return mask, 0
    max_bridge = _max_bridge(float(np.median(finite_nn)), gap_factor, roi_diag)

    iu, ju = np.triu_indices(m, k=1)
    pd = dist[iu, ju]
    order = np.argsort(pd, kind="stable")

    used = np.zeros(m, dtype=bool)
    n_bridges = 0
    for t in order:
        if pd[t] > max_bridge:
            break  # sorted ascending, so nothing further can qualify
        i, j = int(iu[t]), int(ju[t])
        if used[i] or used[j]:
            continue
        if _hidden(other_ink, mask, pts[i], pts[j], stroke_width_est):
            continue
        if _bridge_obstructed(labels, pts[i], pts[j], comp_id[i], comp_id[j], obstruct_tol_px):
            continue
        mask = _draw_segment(mask, pts[i], pts[j])
        used[i] = True
        used[j] = True
        n_bridges += 1
    return mask, n_bridges


def _leaf_direction(skel, leaf, steps):
    """Which way the stroke leaves a skeleton leaf, and how far it was followed.

    Walked back along the skeleton rather than read off the pixels around the
    leaf: at a merged tip the other branch is within reach and would be averaged
    in. The walk stops at a junction. Returns ``(direction, length)``.
    """
    h, w = skel.shape
    prev = None
    cur = (int(leaf[0]), int(leaf[1]))
    length = 0.0
    while length < steps:
        nxt = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = cur[0] + dr, cur[1] + dc
                if (dr or dc) and 0 <= r < h and 0 <= c < w and skel[r, c] \
                        and (r, c) != prev:
                    nxt.append((r, c))
        if len(nxt) != 1:
            break
        length += float(np.hypot(nxt[0][0] - cur[0], nxt[0][1] - cur[1]))
        prev, cur = cur, nxt[0]
    v = np.array([leaf[0] - cur[0], leaf[1] - cur[1]], dtype=float)
    nv = float(np.hypot(v[0], v[1]))
    return (v / nv if nv > 0 else np.zeros(2)), length


def _bridge_aligned_leaves_pass(mask, max_bridge):
    """Join skeleton leaves that point at each other, across at most ``max_bridge``.

    A dash lying where the curve crosses itself is a piece with four ends, and
    the first stage sees two ends per piece. It also never joins a piece to
    itself, which is what the last gap of a closed curve asks for. Leaves have
    neither limit. Pairs are claimed shortest first, and both ends have to be
    heading at each other, so the two branch ends of a loop's tip, which head the
    same way, are left for the relaxed stage.
    """
    labels, _ = connected_components(mask)
    skel = drop_corners(skeletonize(mask))
    pts, comp_id = _skeleton_leaves(skel, labels)
    steps = max(4.0, 0.5 * max_bridge)
    dirs = [_leaf_direction(skel, p, steps)[0] for p in pts]
    m = pts.shape[0]
    if m < 2:
        return mask, 0
    stroke_width_est = np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)
    tol = max(1.5, min(6.0, 0.75 * stroke_width_est))
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    iu, ju = np.triu_indices(m, k=1)
    used = np.zeros(m, dtype=bool)
    n_bridges = 0
    out = mask
    for t in np.argsort(dist[iu, ju], kind="stable"):
        i, j = int(iu[t]), int(ju[t])
        d = float(dist[i, j])
        if d > max_bridge:
            break
        if used[i] or used[j] or d <= 0:
            continue
        v = (pts[j] - pts[i]) / d
        if float(dirs[i] @ v) < _ALIGNED or float(dirs[j] @ -v) < _ALIGNED:
            continue
        if _bridge_obstructed(labels, pts[i], pts[j], comp_id[i], comp_id[j], tol):
            continue
        out = _draw_segment(out, pts[i], pts[j])
        used[i] = used[j] = True
        n_bridges += 1
    return out, n_bridges


def _tip_to_junction(skel, leaf, length):
    """The tip a skeleton leaf starts, if it meets a junction within ``length``.

    Returns ``(junction, run)``, ``run`` being the tip's pixels without the
    junction, or ``None`` when the skeleton ends or runs on past ``length``.
    """
    h, w = skel.shape
    prev = None
    cur = (int(leaf[0]), int(leaf[1]))
    run = [cur]
    walked = 0.0
    while walked < length:
        nxt = [(r, c)
               for r in range(max(cur[0] - 1, 0), min(cur[0] + 2, h))
               for c in range(max(cur[1] - 1, 0), min(cur[1] + 2, w))
               if skel[r, c] and (r, c) != cur and (r, c) != prev]
        if len(nxt) != 1:
            return (cur, run[:-1]) if len(nxt) > 1 else None
        walked += np.hypot(nxt[0][0] - cur[0], nxt[0][1] - cur[1])
        prev, cur = cur, nxt[0]
        run.append(cur)
    return None


def _unfork(skel, width):
    """Drop pairs of tips, no longer than the stroke is wide, that end one stroke.

    The square cap of a thick dash thins into a short fork, and each prong is a
    leaf pointing off at an angle. A fork is dropped only when what remains
    around its junction is the end of a single stroke, so that a crossing or a
    real branch keeps its arms.
    """
    pts, _ = _skeleton_leaves(skel, np.ones(skel.shape, dtype=np.int64))
    tips = [t for t in (_tip_to_junction(skel, p, width) for p in pts) if t is not None]
    h, w = skel.shape
    out = skel.copy()
    for i, (node, _) in enumerate(tips):
        near = [k for k, t in enumerate(tips)
                if max(abs(t[0][0] - node[0]), abs(t[0][1] - node[1])) <= 2]
        if len(near) != 2 or near[0] != i:
            continue
        trial = out.copy()
        for k in near:
            for x in tips[k][1]:
                trial[x] = False
        r, c = node
        ring = trial[max(r - 4, 0):min(r + 5, h), max(c - 4, 0):min(c + 5, w)].copy()
        ring[1:-1, 1:-1] = False
        if connected_components(ring)[1].size == 1:
            out = trial
    return out


def _thin_skeleton(mask):
    """Skeleton without staircase corners or the forks of square dash caps."""
    skel = drop_corners(skeletonize(mask))
    width = np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)
    return drop_corners(_unfork(skel, width))


def _v_apexes(skel, labels, pts, comp_id, width):
    """The point of every V: a two-ended piece that is two dashes touching tip to tip.

    Returns the apex pixels, the direction out of each (away from both arms)
    and the piece each lies on. A V is where two dashes of a curve meet at its
    tip, so the apex is a third end of that piece.
    """
    rows, cols = np.nonzero(skel)
    on = labels[rows, cols]
    count = np.bincount(comp_id, minlength=labels.max() + 1)
    apex, dirs, owner = [], [], []
    for k in np.flatnonzero(count == 2):
        q = np.column_stack([rows, cols])[on == k].astype(float)
        e = pts[comp_id == k]
        chord = e[1] - e[0]
        n = np.hypot(*chord)
        if n < 1:
            continue
        h = np.abs((q[:, 0] - e[0][0]) * chord[1] - (q[:, 1] - e[0][1]) * chord[0]) / n
        x = q[int(np.argmax(h))]
        u, v = e[0] - x, e[1] - x
        nu, nv = np.hypot(*u), np.hypot(*v)
        if min(nu, nv) < width or (u @ v) / (nu * nv) < np.cos(np.radians(_APEX_DEG)):
            continue
        b = -(u / nu + v / nv)
        b /= np.hypot(*b)
        apex.append(x)
        dirs.append(b)
        owner.append(k)
    return apex, dirs, owner


def _cast(mask, labels, p, d, own, reach, width, merged):
    """Follow a ray out of an end until it meets ink, and say where.

    The ray must leave its own piece within two stroke widths and may then
    cross at most ``reach`` of blank page. It sweeps a band half a stroke wide,
    so it does not slip past a stroke it only grazes. The hit counts when it is
    on another piece, or anywhere on a merged one. Returns ``(row, col)`` or
    ``None``.
    """
    h, w = mask.shape
    perp = np.array([-d[1], d[0]])
    offsets = [o * perp for o in np.arange(0, 0.5 * width + 0.5, 0.5)
               for o in ((o, -o) if o else (0.0,))]
    left = None
    for t in np.arange(0.5, reach + 2 * width, 0.5):
        r, c = int(mround(p[0] + t * d[0])), int(mround(p[1] + t * d[1]))
        if not (0 <= r < h and 0 <= c < w):
            return None
        if left is None:
            if not mask[r, c]:
                left = t
            elif t > 2 * width:
                return None
            continue
        if t - left > reach:
            return None
        for k, o in enumerate(offsets):
            r = int(mround(p[0] + t * d[0] + o[0]))
            c = int(mround(p[1] + t * d[1] + o[1]))
            if 0 <= r < h and 0 <= c < w and mask[r, c] and (k == 0 or labels[r, c] != own):
                return (r, c) if merged[r, c] or labels[r, c] != own else None
    return None


def _join_merged_pieces(mask, labels, skel, merged, reach):
    """Join the ends of a dashed curve where some dashes have run together.

    Where the curve crosses itself, or turns at a tip, dashes touch and form
    pieces with more than two ends, which the geodesic pair of the passes below
    cannot describe. Here every skeleton leaf is an end, and so is the apex of
    a V. Ends pointing at each other are paired shortest first, and an end left
    over casts a ray along its direction into the stroke it is heading for.

    Returns the mask and how far an end may later be carried on into its
    stroke: :data:`_EXTEND_GAPS` times the median gap of the pairs joined here.
    """
    pts, comp = _skeleton_leaves(skel, labels)
    steps = max(4.0, 0.5 * reach)
    width = np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)
    tol = max(1.5, min(6.0, 0.75 * width))
    dirs = [_leaf_direction(skel, q, steps)[0] for q in pts]
    on_merged = merged[pts[:, 0].astype(int), pts[:, 1].astype(int)]
    apex, apex_dirs, owner = _v_apexes(skel, labels, pts, comp, width)
    na = len(apex)
    if na:
        pts = np.vstack([pts, apex])
        dirs = dirs + apex_dirs
        comp = np.r_[comp, owner]
        on_merged = np.r_[on_merged, np.zeros(na, dtype=bool)]
    is_apex = np.arange(len(pts)) >= len(pts) - na

    out = mask.copy()
    used = np.zeros(len(pts), dtype=bool)
    pairs = []
    for i in range(len(pts)):
        for j in np.flatnonzero(np.hypot(*(pts - pts[i]).T) <= reach):
            if j > i:
                pairs.append((float(np.hypot(*(pts[j] - pts[i]))), i, int(j)))
    gaps = []
    for d, i, j in sorted(pairs):
        if used[i] or used[j] or d <= 0 or comp[i] == comp[j]:
            continue
        v = (pts[j] - pts[i]) / d
        if dirs[i] @ v < _ALIGNED or dirs[j] @ -v < _ALIGNED \
                or _bridge_obstructed(labels, pts[i], pts[j], comp[i], comp[j], tol):
            continue
        gaps.append(d)
        out = _draw_segment(out, pts[i], pts[j])
        # The apex of a V is where both of its dashes end, so it may pair twice.
        used[i] = not is_apex[i]
        used[j] = not is_apex[j]

    limit = _EXTEND_GAPS * float(np.median(gaps)) if gaps else np.inf
    reach = min(reach, limit)
    for i, q in enumerate(pts):
        if used[i] or on_merged[i] or is_apex[i]:
            continue
        hit = _cast(mask, labels, q, dirs[i], comp[i], reach, width, merged)
        if hit is not None:
            out = _draw_segment(out, q, np.array(hit, dtype=float))
    return out, limit


def _extend_leaves(mask, reach):
    """Carry every skeleton leaf straight on into the stroke it is heading for.

    A dash end that stops short of the curve it belongs to, by no more than
    ``reach`` of blank page, is drawn on into it so the two skeletons meet.
    """
    labels, _ = connected_components(mask)
    skel = drop_corners(skeletonize(mask))
    pts, _ = _skeleton_leaves(skel, labels)
    steps = max(4.0, 0.5 * reach)
    width = np.count_nonzero(mask) / max(np.count_nonzero(skel), 1)
    out = mask.copy()
    n = 0
    h, w = mask.shape
    for p in pts:
        d, length = _leaf_direction(skel, p, steps)
        if length <= 0:
            continue
        left = None
        for t in np.arange(0.5, reach + 2 * width, 0.5):
            r, c = int(mround(p[0] + t * d[0])), int(mround(p[1] + t * d[1]))
            if not (0 <= r < h and 0 <= c < w):
                break
            if left is None:
                if not mask[r, c]:
                    left = t
                elif t > 2 * width:
                    break
            elif mask[r, c]:
                out = _draw_segment(out, p, np.array([r, c], dtype=float))
                n += 1
                break
            elif t - left > reach:
                break
    return out, n


def bridge_dashes(mask, roi_diag, gap_factor=3.0, expect_closed=False, other_ink=None):
    """Join a dashed stroke's fragments. Returns ``(mask, n_bridges)``.

    A solid stroke is a single component and falls straight through with
    ``n_bridges == 0``. ``other_ink`` marks what is drawn on the page in other
    colors; a gap it covers is an occlusion and the relaxed passes leave it to
    occlusion bridging.
    """
    mask_out = np.array(mask, dtype=bool, copy=True)
    n_bridges = 0
    labels, sizes = connected_components(mask_out)
    dashed = sizes.size >= _DASHED_PIECES and sizes.max() < _DASHED_SHARE * sizes.sum()
    merged = np.zeros_like(mask_out)
    limit = np.inf
    if dashed:
        skel = _thin_skeleton(mask_out)
        _, comp = _skeleton_leaves(skel, labels)
        ends = np.bincount(comp, minlength=sizes.size + 1)
        merged = np.isin(labels, np.flatnonzero(ends > 2))
        if merged.any():
            mask_out, limit = _join_merged_pieces(
                mask_out, labels, skel, merged,
                _typical_reach(mask_out, roi_diag, gap_factor))
            n_bridges = sizes.size - connected_components(mask_out)[1].size

    require_collinear = True
    aligned_only = False
    reach = _typical_reach(mask_out, roi_diag, gap_factor)
    tried_leaves = False

    for _ in range(_MAX_PASSES):
        labels, sizes = connected_components(mask_out)
        if sizes.size < 2:
            break
        mask_out, nb = _bridge_dashes_pass(
            mask_out, labels, sizes, roi_diag, gap_factor, require_collinear, aligned_only,
            merged, other_ink
        )
        n_bridges += nb
        if nb > 0:
            continue  # keep retrying strict mode while it is still progressing
        if require_collinear and not aligned_only:
            # Strict stalled. Where another branch runs closer than the dash gap
            # is wide, the nearest end is on that branch and the continuation is
            # never anyone's nearest: look only among the ends that line up.
            aligned_only = True
            continue
        if not tried_leaves and reach > 0:
            tried_leaves = True
            mask_out, nb = _bridge_aligned_leaves_pass(mask_out, reach)
            if dashed:
                mask_out, nb_extended = _extend_leaves(mask_out, min(reach, limit))
                nb += nb_extended
            n_bridges += nb
            if nb > 0:
                continue
        aligned_only = False
        if not require_collinear or not expect_closed:
            break  # relaxed mode also stalled, or this curve is never force-closed
        require_collinear = False  # strict stalled: try relaxed tip-closing passes

    if expect_closed:
        for _ in range(_MAX_LEAF_PASSES):
            prev_nnz = np.count_nonzero(mask_out)
            mask_out, nb = _bridge_leaves_pass(mask_out, roi_diag, gap_factor, other_ink)
            # Counted before the stop test: a bridge between two leaves already
            # one pixel apart draws only pixels the mask holds, so the pass can
            # legitimately join something without changing the pixel count.
            n_bridges += nb
            if np.count_nonzero(mask_out) == prev_nnz:
                break  # nothing changed, so another pass would rediscover the same leaves

    return mask_out, n_bridges
