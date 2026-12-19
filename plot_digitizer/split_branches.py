"""Recover two branches from one merged stroke. Port of ``local_split_merged_branches``.

Where two branches of the same curve run closer together than the line is
thick, and a hysteresis loop approaching saturation is the standard case, their
strokes fuse into one ribbon of ink. Skeletonization then finds a single
centerline there, and :func:`~plot_digitizer.trace_skeleton_path.trace_skeleton_path`
walks that centerline **twice** (out to the tip and back, or as a duplicated
trunk), so both branches come out lying exactly on top of each other, halfway
between where they really are.

The ink still carries the answer: the fused ribbon is *thicker* than a single
stroke, and how much thicker says how far apart the two branches are. This
module measures the local cross-section of the mask along the path normal and
slides each of the two traversals out to sit half a stroke width inside the
outer edge on its own side, which side being fixed by the direction of travel,
since a closed curve traverses the two sides of a pinch in opposite directions.

Where the stroke is a normal single line the measured thickness equals the
nominal one, the offset is zero, and the path is left alone. Only points the
trace visits twice are moved at all.
"""

import numpy as np

from ._matlab import mround

# Sampling step along the normal, in pixels. Fine enough that the located edge
# is good to ~1/8 px, which is well inside the noise of an anti-aliased stroke.
_RAY_STEP = 0.25
# How far out along the normal to look, as a multiple of the nominal stroke
# width. Anything thicker than this is not two merged strokes but a filled
# region, and is left alone.
_RAY_SPAN = 6.0
# Doubled stretches shorter than this are self-crossings (an X, where the two
# passes share a pixel or two), not merged branches.
_MIN_RUN = 4
# How many single-visit points may sit between two doubled stretches and still
# be counted as part of the same branch (the splice point of a merged tip).
_MAX_GAP = 2


def doubled_mask(path, closed, min_run=_MIN_RUN, max_gap=_MAX_GAP):
    """Mark path points the trace visits more than once.

    Must be called on the RAW traced path, before smoothing: the repeated
    stretches are literally the same skeleton pixels re-listed, so they compare
    exactly, and a moving average would blur that away.
    """
    n = path.shape[0]
    seen = {}
    for i in range(n):
        seen.setdefault((float(path[i, 0]), float(path[i, 1])), []).append(i)
    flag = np.zeros(n, dtype=bool)
    partner = np.full(n, -1, dtype=np.int64)
    for idx in seen.values():
        if len(idx) > 1:
            flag[idx] = True
            if len(idx) == 2:
                partner[idx[0]] = idx[1]
                partner[idx[1]] = idx[0]
    if not flag.any():
        return flag

    # Where a traversal turns around, the two points flanking the turn are each
    # other's repeat. That single point is the only thing separating the two
    # passes, and they must stay separate stretches, since differencing a direction
    # of travel across a turn gives no direction at all.
    j = np.arange(1, n - 1)
    cusp = np.zeros(n, dtype=bool)
    cusp[j] = ~flag[j] & flag[j - 1] & flag[j + 1] & (partner[j - 1] == j + 1)

    # A tail is spliced onto the cycle at a point of its own plus the cycle
    # point nearest it, and those two land just outside the repeated stretch.
    # Close such gaps so the whole traversal is treated as one branch, and the
    # last point or two do not get left behind on the shared centerline.
    _close_gaps(flag, cusp, closed, max_gap)

    # Drop the stray single-point repeats: a self-crossing X shares a pixel or
    # two between otherwise unrelated passes. A merged tip is a long stretch.
    for run in index_runs(flag, closed):
        if run.size < min_run:
            flag[run] = False
    return flag


def _close_gaps(flag, blocked, closed, max_gap):
    """Fill runs of up to ``max_gap`` False between two True, in place.

    ``blocked`` marks indices that must never be filled.
    """
    n = flag.size
    for gap in index_runs(~flag, closed):
        if gap.size > max_gap or gap.size == n:
            continue
        if blocked[gap].any():
            continue
        before = (gap[0] - 1) % n
        after = (gap[-1] + 1) % n
        if not closed and (gap[0] == 0 or gap[-1] == n - 1):
            continue
        if flag[before] and flag[after]:
            flag[gap] = True


def index_runs(flag, closed):
    """Maximal runs of True in ``flag``, each an ordered index array."""
    n = flag.size
    if not flag.any():
        return []
    idx = np.flatnonzero(flag)
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[0], brk + 1])
    ends = np.concatenate([brk, [idx.size - 1]])
    runs = [idx[s:e + 1] for s, e in zip(starts, ends)]
    if closed and len(runs) > 1 and flag[0] and flag[n - 1]:
        runs[0] = np.concatenate([runs[-1], runs[0]])
        runs.pop()
    return runs


def _segments(flag, closed):
    """Split the index range where ``flag`` changes value.

    Tangents are differenced inside a segment and never across a boundary: the
    boundary between a doubled stretch and a single one is exactly the tip a
    traversal turns around at, and differencing through it would average the
    outbound direction with the returning one and give no direction at all.
    """
    n = flag.size
    change = np.flatnonzero(flag[1:] != flag[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change - 1, [n - 1]])
    segs = [np.arange(s, e + 1) for s, e in zip(starts, ends)]
    if closed and len(segs) > 1 and flag[0] == flag[n - 1]:
        segs[0] = np.concatenate([segs[-1], segs[0]])
        segs.pop()
    return segs


def _tangents(path, flag, closed, half_window):
    """Unit direction of travel at every point, differenced within a segment."""
    n = path.shape[0]
    T = np.zeros((n, 2))
    ok = np.zeros(n, dtype=bool)
    for seg in _segments(flag, closed):
        P = path[seg]
        m = P.shape[0]
        if m < 2:
            continue
        j = np.arange(m)
        lo = np.maximum(0, j - half_window)
        hi = np.minimum(m - 1, j + half_window)
        v = P[hi] - P[lo]
        nv = np.hypot(v[:, 0], v[:, 1])
        good = nv > 1e-9
        T[seg[good]] = v[good] / nv[good, None]
        ok[seg[good]] = True
    return T, ok


def _outward_normals(path, T):
    """Normals pointing away from the region the closed path encloses.

    The two traversals of a merged stretch run in opposite directions, so one
    consistent handedness automatically sends them to opposite sides, and it
    is the outward side, because the pinched-shut interior of the loop is what
    the shared centerline sits on.

    Signed area and handedness flip together between a y-up and a y-down frame,
    so deriving the sign from the path's own shoelace area makes this
    independent of the image's row direction.
    """
    x = path[:, 0]
    y = path[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    sgn = 1.0 if area2 >= 0.0 else -1.0
    return np.column_stack([sgn * T[:, 1], -sgn * T[:, 0]])


def _first_true(a, axis=1):
    """Index of the first True per row, and whether the row had one."""
    has = a.any(axis=axis)
    return a.argmax(axis=axis), has


def _cross_sections(path, normals, chosen, core, span_px):
    """Measure the mask across the path, along each point's normal.

    Returns ``(u_edge, thickness, u_out_limit, valid)`` in pixel units of signed
    distance along the normal (positive = outward):

    ``u_edge``      outer edge of the outermost ink inside the local blob;
    ``thickness``   width of the ink run the path point itself sits in;
    ``u_out_limit`` outer edge of the blob (dilated mask), a hard travel limit;
    ``valid``       the point sat on ink and could be measured at all.

    ``chosen`` is the dilated component the skeleton came from. It defines
    which ink belongs to this curve, and bounds the search. ``core`` is the
    undilated ink inside it, which is what the edges are read off, since
    dilation inflates every stroke and can close the very gap being measured.
    """
    # A whole number of steps each way, so the grid is the same one MATLAB's
    # (-k:k)*step builds. An endpoint-based colon range would differ by a
    # sample whenever the span is not a multiple of the step.
    k = int(np.ceil(span_px / _RAY_STEP))
    u = np.arange(-k, k + 1) * _RAY_STEP
    i0 = k
    n = path.shape[0]
    S = u.size
    H, W = chosen.shape

    ix = mround(path[:, 0:1] + normals[:, 0:1] * u[None, :]).astype(np.int64) - 1
    iy = mround(path[:, 1:2] + normals[:, 1:2] * u[None, :]).astype(np.int64) - 1
    inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ixc = np.clip(ix, 0, W - 1)
    iyc = np.clip(iy, 0, H - 1)
    Cch = chosen[iyc, ixc] & inb
    Cco = core[iyc, ixc] & inb

    # Blob: the run of `chosen` containing the path point.
    fr, hasr = _first_true(~Cch[:, i0:])
    hi = np.where(hasr, i0 + fr - 1, S - 1)
    fl, hasl = _first_true(~Cch[:, :i0 + 1][:, ::-1])
    lo = np.where(hasl, i0 - fl + 1, 0)
    valid = Cch[:, i0].copy()

    col = np.arange(S)[None, :]
    inside = (col >= lo[:, None]) & (col <= hi[:, None])
    Cw = Cco & inside

    # Outermost ink edge within the blob. With no undilated ink in reach (a
    # bridged dash gap, say) fall back to the blob's own edge.
    any_core = Cw.any(axis=1)
    last = S - 1 - Cw[:, ::-1].argmax(axis=1)
    edge_idx = np.where(any_core, last, hi)

    # Thickness of the ink run the point itself is in; NaN when it is not on
    # undilated ink, so it cannot pull the nominal-width estimate down.
    on_core = Cco[:, i0] & any_core
    tr, thasr = _first_true(~Cw[:, i0:])
    thi = np.where(thasr, i0 + tr - 1, S - 1)
    tl, thasl = _first_true(~Cw[:, :i0 + 1][:, ::-1])
    tlo = np.where(thasl, i0 - tl + 1, 0)
    thickness = np.where(on_core, (thi - tlo) * _RAY_STEP, np.nan)

    return u[edge_idx], thickness, u[hi], valid


def _movmean(a, win):
    """Centered moving average, shrinking window at the ends (MATLAB movmean)."""
    n = a.size
    h = (win - 1) // 2
    out = np.empty(n, dtype=float)
    for i in range(n):
        out[i] = a[max(0, i - h):min(n, i + h + 1)].mean()
    return out


def split_merged_branches(path, chosen, core, closed, doubled, width_hint):
    """Move doubled path points off the shared centerline onto their own branch.

    ``path`` is the traced (already smoothed) pixel polyline, ``doubled`` the
    mask from :func:`doubled_mask` computed on the raw path, ``width_hint`` a
    first guess at the stroke width. Returns ``(path, n_moved, stroke_width)``;
    the path is a copy and is returned unchanged when nothing qualifies.
    """
    path = np.asarray(path, dtype=float)
    if not doubled.any():
        return path.copy(), 0, float(width_hint)

    half_window = max(2, int(round(width_hint)))
    T, ok = _tangents(path, doubled, closed, half_window)
    normals = _outward_normals(path, T)
    span = max(6.0, _RAY_SPAN * width_hint)
    u_edge, thickness, u_limit, valid = _cross_sections(path, normals, chosen, core, span)
    valid &= ok

    # Nominal single-stroke width, measured the same way the edges are so the
    # two are directly comparable: the median over the points that are NOT on a
    # merged stretch. 2*area/perimeter is only the fallback.
    single = valid & ~doubled & np.isfinite(thickness)
    stroke = float(np.median(thickness[single])) if single.sum() >= 8 else float(width_hint)
    stroke = max(1.0, stroke)

    # Half a stroke in from the outer edge is where that branch's centerline
    # runs. On an unmerged stroke this is the centerline the path already has,
    # so the offset is ~0 and only genuinely fused ink moves.
    #
    # Clamped at zero, never negative: this stage may push a traversal OUT onto
    # its own side of the fused ink, never pull it in across the shared
    # centerline. A negative offset means the ink here measures THINNER than
    # the nominal single stroke, which says the two branches are not resolvable
    # at this point, not that they are crossed over, and since the two
    # traversals carry opposite normals, letting the offset go negative moves
    # each of them onto the OTHER one's side. That swap is what draws a long
    # thin lens of fabricated separation through a merged tip: the branches
    # cross at both ends of the merged stretch and enclose an area that no ink
    # supports. The nominal width is a median over the whole curve, so it
    # over-reads wherever a square-stamped or anti-aliased stroke is fatter on
    # the diagonals than on the axes, and a straight merged tip then measures
    # thinner than nominal, which is the common case rather than a rare one.
    offset = u_edge - stroke / 2.0
    offset = np.clip(offset, 0.0, np.maximum(u_limit, 0.0))

    out = path.copy()
    n_moved = 0
    for run in index_runs(doubled, closed):
        good = valid[run]
        if good.sum() < _MIN_RUN:
            continue
        off = offset[run].copy()
        off[~good] = 0.0
        # The edge is read off a pixel grid, so consecutive offsets jitter by a
        # sample or two; smooth along the run (not across it) before applying.
        off = _movmean(off, 5)
        off[~good] = 0.0
        # Every point with a non-zero offset moves, however small. A threshold
        # here would switch the split on part-way along a run, and the step
        # from "not moved" to "moved by half a stroke" at that one point makes
        # the two traversals jump across each other, a crossing in the
        # exported curve at the very place the branches are meant to be
        # separating smoothly. Below the clamp the offset is exactly zero, so
        # an unmerged stroke still moves nothing at all.
        move = off > 0.0
        if not move.any():
            continue
        sel = run[move]
        out[sel] = path[sel] + off[move, None] * normals[sel]
        n_moved += int(move.sum())
    return out, n_moved, stroke


def junction_bends(path, doubled, closed, reach):
    """Mark the points where a branch bends onto the merged centerline.

    Thinning takes two strokes that run together onto one centerline, and each
    of them gets there by a short bend across its own ink. Once the merged
    stretch has been split, that bend is a detour to the middle and back: its
    points lie on neither branch. They are the single-visit points within
    ``reach`` of a doubled stretch, along the path.
    """
    n = path.shape[0]
    bend = np.zeros(n, dtype=bool)
    if n < 3 or not doubled.any() or doubled.all():
        return bend
    q = np.roll(path, -1, axis=0)
    step = np.sqrt(np.sum((q - path) ** 2, axis=1))
    for direction in (1, -1):
        for i in np.flatnonzero(doubled).tolist():
            j, run = i, 0.0
            while True:
                k = j + direction
                if closed:
                    k %= n
                elif k < 0 or k >= n:
                    break
                if doubled[k]:
                    break
                run += float(step[j if direction == 1 else k])
                if run > reach:
                    break
                bend[k] = True
                j = k
    return bend
