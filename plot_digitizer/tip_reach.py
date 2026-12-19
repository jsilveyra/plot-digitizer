"""Push a traced curve out to the real end of its ink. Port of ``local_extend_tips``.

Thinning retracts an endpoint. Where a stroke ends, at the apex a hysteresis
loop turns around or at either end of an open curve, the skeleton stops roughly
half a stroke width short of the ink, because the last skeleton pixel is the
center of the largest disc that still fits inside the stroke and that disc
cannot reach past the end cap. Worse at a *merged* tip, where the two branches
fuse into a wedge: the short stem the skeleton grows into that wedge is often
shorter than the spur-pruning length, so it is dropped outright and the trace
simply cuts the corner. Either way the traced curve falls short of ink that is
sitting right there in the mask, by more the thicker the line is drawn, and no
color or tolerance setting recovers it: the pixels are in the mask, the
centerline just does not go there.

The ink says where the curve really ends. Marching outward from the tip along
the outward bisector of the turn gives the far edge of the stroke; half a stroke
back from that edge is the vertex the renderer drew the cap around, whether it
capped the end square, round or projecting (all three extend the ink by half a
width past the vertex).

The ink is also what keeps this safe. A turn is only a *candidate*; the shift it
gets is whatever the ink supports and no more, so a sharp bend with no ink
beyond it is left exactly where it was.

The shift is tapered back to zero over a few stroke widths on each side instead
of being applied to the tip alone, so the branches running into the tip stretch
out to it. Moving one point on its own would graft a spike onto a path whose
neighbors still stop short.
"""

import math

import numpy as np

from ._matlab import mround

# Step along a march, in pixels. Same resolution the branch-splitting rays use.
_STEP = 0.25
# Cosine of the sharpest turn a curve makes without it being a tip. Anything
# turning by more than a right angle within a stroke width or two is an end, a
# corner or an apex, never the smooth bend of a data curve. Permissive on
# purpose: a candidate that has no ink beyond it does not move.
_TURN_COS = 0.0
# The cone of directions a tip is searched over, as rise over run against the
# direction it starts from: 30 steps of 1/8 each way reaches atan(30/8) = 75
# degrees, in steps of about 7 degrees near the middle.
#
# Rational rather than angular on purpose. Rotating by cos and sin would be the
# obvious way to sweep a cone, but cos and sin are not required to be correctly
# rounded and MATLAB's do not always return the same last bit as numpy's, which
# put a 7e-15 px difference into a tip and cost the port its bit-exactness.
# Scaling by a small integer and dividing by a square root are both exact IEEE
# operations, so this sweeps the same cone identically everywhere.
_CONE_RUN = 8.0
_CONE_STEPS = 30
# A march also stops where the ink suddenly gets much thicker than the narrowest
# it has been so far along that march: that is a frame, an axis or another curve
# the stroke runs into. Measured against the running minimum rather than against
# the thickness at the tip, because a merged tip starts out INSIDE a wedge that
# is several strokes thick and narrows as the march goes out. Comparing to the
# starting thickness would let a frame in, and comparing to a single stroke
# would stop the march before it left the wedge.
_FATTEN = 1.8


def turnaround_indices(path, closed, window):
    """Tips of the traced path, with the outward direction of each.

    A tip is read off the geometry, not off repeated pixels. The trace reaches a
    merged tip by three different routes depending on what the skeleton looks
    like there: an out-and-back excursion down a spliced tail, a trunk segment
    duplicated between two junctions, or (when the stem into the merged wedge is
    shorter than the spur-pruning length) no excursion at all, just a corner.
    Comparing the direction of travel ``window`` points before and after each
    point finds all three, because every one of them turns sharply.

    Returns ``(indices, directions)``: one index per turn, the point furthest
    out along the turn's own bisector (the tip itself, not one of its
    neighbors), and the unit outward bisector there, which is the way the curve
    would have kept going had the skeleton reached that far.
    """
    n = path.shape[0]
    w = max(3, int(round(window)))
    empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 2)))
    if n < 4 * w:
        return empty
    j = np.arange(n)
    if closed:
        a, b = (j - w) % n, (j + w) % n
    else:
        a, b = np.clip(j - w, 0, n - 1), np.clip(j + w, 0, n - 1)
    v1 = path[j] - path[a]
    v2 = path[b] - path[j]
    n1 = np.hypot(v1[:, 0], v1[:, 1])
    n2 = np.hypot(v2[:, 0], v2[:, 1])
    ok = (n1 > 1e-9) & (n2 > 1e-9)
    if not closed:
        ok &= (j >= w) & (j <= n - 1 - w)
    if not ok.any():
        return empty
    u1 = np.zeros((n, 2))
    u2 = np.zeros((n, 2))
    u1[ok] = v1[ok] / n1[ok, None]
    u2[ok] = v2[ok] / n2[ok, None]
    cos = np.ones(n)
    cos[ok] = np.sum(u1[ok] * u2[ok], axis=1)
    # Outward bisector of the turn: the way in, less the way out. At a full
    # reversal that is the way in; at a right-angled corner it points diagonally
    # out of the corner, which is where the ink of the cap actually sits.
    bis = u1 - u2
    cand = ok & (cos < _TURN_COS) & (np.hypot(bis[:, 0], bis[:, 1]) > 1e-9)
    if not cand.any():
        return empty

    idx = []
    dirs = []
    for run in _runs(cand, closed):
        d = bis[run].mean(axis=0)
        nd = float(np.hypot(d[0], d[1]))
        if nd < 1e-9:
            continue
        d = d / nd
        # Furthest out along the mean bisector. Picking the sharpest angle
        # instead would land on a neighbor wherever several points of a turn
        # share the same perfect reversal.
        idx.append(int(run[int(np.argmax(path[run] @ d))]))
        dirs.append(d)
    if not idx:
        return empty
    order = np.argsort(idx)
    return np.asarray(idx, dtype=np.int64)[order], np.asarray(dirs)[order]


def _runs(flag, closed):
    """Maximal runs of True, each an ordered index array; a closed run wraps."""
    n = flag.size
    idx = np.flatnonzero(flag)
    if idx.size == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[0], brk + 1])
    ends = np.concatenate([brk, [idx.size - 1]])
    runs = [idx[a:b + 1] for a, b in zip(starts, ends)]
    if closed and len(runs) > 1 and flag[0] and flag[n - 1]:
        runs[0] = np.concatenate([runs[-1], runs[0]])
        runs.pop()
    return runs


def _on_ink(p, mask):
    ix = int(mround(p[0])) - 1
    iy = int(mround(p[1])) - 1
    h, w = mask.shape
    return 0 <= ix < w and 0 <= iy < h and bool(mask[iy, ix])


def _on_ink_along(p, step_vec, k_max, mask):
    """``_on_ink`` at ``p + k * step_vec`` for ``k = 1 .. k_max``, as a bool array.

    The marches below sample a ray one fixed step at a time and stop at the
    first sample that is off the ink. Asked per sample in Python, a figure whose
    stroke measures wide enough would put tens of millions of scalar ``mround``
    calls through here, each one wrapping a float in a numpy array to round it.
    Asking it for the whole ray at once costs the same arithmetic in one pass.

    The values are the same values, not merely close ones. ``_STEP`` is a power
    of two, so both ``k * _STEP`` and a running ``t += _STEP`` are exact and
    equal; the offset is built in the same order
    (``(k * _STEP) * step_vec`` added to ``p``) and rounded by the same rule.
    Tip extension is checked against the MATLAB oracle bit for bit, so that
    equality is the point rather than a nicety.
    """
    if k_max < 1:
        return np.zeros(0, dtype=bool)
    ts = np.arange(1, k_max + 1, dtype=float) * _STEP
    pts = p + ts[:, None] * step_vec
    ix = (np.sign(pts[:, 0]) * np.floor(np.abs(pts[:, 0]) + 0.5)).astype(np.int64) - 1
    iy = (np.sign(pts[:, 1]) * np.floor(np.abs(pts[:, 1]) + 0.5)).astype(np.int64) - 1
    h, w = mask.shape
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    out = np.zeros(k_max, dtype=bool)
    where = np.flatnonzero(inside)
    if where.size:
        out[where] = mask[iy[where], ix[where]]
    return out


def _first_false(flags):
    """1-based index of the first ``False``, or ``flags.size + 1`` if there is none."""
    off = np.flatnonzero(~flags)
    return int(off[0]) + 1 if off.size else int(flags.size) + 1


def _steps_below(distance):
    """How many steps of ``_STEP`` a ``while t < distance`` loop takes.

    Iteration ``k`` runs when ``(k - 1) * _STEP < distance``. Both sides are
    exact (``_STEP`` is a power of two), so the count is exactly
    ``ceil(distance / _STEP)``.
    """
    return max(0, int(np.ceil(float(distance) / _STEP)))


def _ink_run(p, d, mask, span):
    """Length of the ink run through ``p`` measured across ``d``.

    Zero when ``p`` is not on ink at all.
    """
    if not _on_ink(p, mask):
        return 0.0
    nrm = np.array([-d[1], d[0]])
    k_max = _steps_below(span)
    total = 0.0
    for side in (1.0, -1.0):
        on = _on_ink_along(p, side * nrm, k_max, mask)
        total += (_first_false(on) - 1) * _STEP
    return total


def _reach(p0, d, mask, stroke, narrow0, limit):
    """How far the ink runs from ``p0`` along ``d``, up to ``limit`` pixels."""
    span = 3.0 * stroke
    k_max = _steps_below(limit)
    on = _on_ink_along(p0, d, k_max, mask)
    # The march can go no further than the first sample off the ink; that is
    # the whole of the per-sample test, and the rest of the loop only visits
    # one sample in four.
    k_stop = _first_false(on)

    # The width check fires at t >= check, with check starting at 1.0 and
    # rising by 1.0 each time one passes, so at t = 1, 2, 3, ..., which with
    # a quarter-pixel step is every fourth sample.
    narrowest = narrow0
    every = int(round(1.0 / _STEP))
    for k in range(every, min(k_stop, k_max + 1), every):
        t = k * _STEP
        width = _ink_run(p0 + t * d, d, mask, span)
        if width > _FATTEN * narrowest:
            # Stopped by this sample, so the reach is the one before it.
            return t - _STEP
        narrowest = min(narrowest, max(width, stroke))
    return (min(k_stop, k_max + 1) - 1) * _STEP


def _tip_offset(p0, d0, mask, stroke, limit):
    """How far the traced tip ``p0`` is from where the ink says the tip really is.

    Returns ``(distance, direction)`` rather than one vector: the distance is
    then exactly ``reach - stroke/2``, a difference of two numbers both of them
    already exact, instead of the length of a scaled unit vector, which is the
    same number only to within a rounding, and not to the same rounding in
    every language. The MATLAB port has to agree bit for bit.

    The direction is searched over a cone about ``d0`` rather than taken from it,
    because ``d0`` is only the bisector of the turn and the ink that carries the
    tip need not lie along it. At a *merged* tip the two branches fuse into a
    wedge whose axis runs off at an angle to the bisector and whose apex is
    several pixels away; the ray that reaches furthest is the one down that
    axis, and searching for it finds the apex where a fixed direction would
    walk out through the side of the wedge.

    The cone is wide enough for that (75 degrees each way) and still nowhere
    near the curve's own branches: the shallowest turn treated as a tip is a
    right angle, whose branches leave at 135 degrees from the bisector. So a
    ray can reach along the tip's ink and never back down the curve it came in
    on. Zero-length when the ink supports no extension.
    """
    span = 3.0 * stroke
    narrow0 = max(_ink_run(p0, d0, mask, span), stroke)
    nrm = np.array([-d0[1], d0[0]])
    best_reach = 0.0
    best_dir = d0
    # Straight out first, then alternating either side, so the starting
    # direction wins any tie and the answer does not depend on which way the
    # cone is swept.
    for k in _cone_order():
        if k == 0:
            d = d0
        else:
            v = _CONE_RUN * d0 + k * nrm
            d = v / np.sqrt(v[0] * v[0] + v[1] * v[1])
        r = _reach(p0, d, mask, stroke, narrow0, limit)
        if r > best_reach:
            best_reach = r
            best_dir = d
    return best_reach - stroke / 2.0, best_dir


def _cone_order():
    """Cone offsets in steps, centered first: 0, -1, +1, -2, +2, ..."""
    out = [0]
    for k in range(1, _CONE_STEPS + 1):
        out += [-k, k]
    return out


def _end_direction(path, j, step, span):
    """Unit outward direction at the end of an open path."""
    n = path.shape[0]
    k = max(2, int(round(span)))
    i = min(max(j - step * k, 0), n - 1)
    v = path[j] - path[i]
    nv = float(np.hypot(v[0], v[1]))
    return None if nv < 1e-9 else v / nv


def _taper(path, ref, j, direction, shift, span, closed, sides):
    """Slide ``path`` outward by ``shift`` at index ``j``, easing off over ``span``.

    Walks the polyline inward from the tip along ``sides`` (both ways from a
    turnaround, the one available way from the end of an open path, since there
    is no path on the far side of it) accumulating arc length, and moves each
    point it passes by a fraction of the full shift. Arc length is measured on
    ``ref``, the geometry as it stood before any tip was moved, so a second tip
    cannot be reached through a stretch the first one has already pulled.
    """
    n = path.shape[0]
    path[j] = path[j] + shift * direction
    for sgn in sides:
        s = 0.0
        i = j
        while True:
            nxt = i + sgn
            if not closed and (nxt < 0 or nxt >= n):
                break
            nxt %= n
            if nxt == j:
                break
            # math.hypot is correctly rounded, as MATLAB's hypot is; numpy's
            # can differ by one ulp, which the taper carries into the path.
            dv = ref[nxt] - ref[i]
            s += math.hypot(float(dv[0]), float(dv[1]))
            if s >= span:
                break
            path[nxt] = path[nxt] + shift * (1.0 - s / span) * direction
            i = nxt


def extend_tips(path, tips, tip_dirs, core, stroke, closed, max_reach,
                open_ends=True):
    """Stretch every tip of ``path`` out to the end of the ink it was traced from.

    ``tips``/``tip_dirs`` come from :func:`turnaround_indices`; with
    ``open_ends`` the two ends of a non-closed path are treated as tips too.
    ``core`` is the undilated ink of the chosen component: the ink as drawn,
    not the dilated blob the skeleton came from, which would over-read every
    edge by the dilation. ``max_reach`` caps how far a tip may travel, in
    pixels: a tip can only be as far out as the tracer can have lost, which is
    a pruned stem plus an end cap. Returns ``(path, n_extended,
    total_shift_px)``; the path is a copy.
    """
    out = np.asarray(path, dtype=float).copy()
    ref = out.copy()
    n = out.shape[0]
    stroke = max(1.0, float(stroke))
    span = max(2.0 * stroke, 5.0)
    look = max(2.0, 1.5 * stroke)
    # (index, outward direction, which ways to walk when tapering). A tip has
    # path on both sides of it; the end of an open path has path on one side.
    jobs = [(int(j), np.asarray(d, dtype=float), (-1, 1))
            for j, d in zip(np.asarray(tips, dtype=np.int64), np.asarray(tip_dirs))]
    if open_ends and not closed and n > 4:
        for j, step, sides in ((0, -1, (1,)), (n - 1, 1, (-1,))):
            d = _end_direction(ref, j, step, look)
            if d is not None:
                jobs.insert(0, (j, d, sides))
    n_extended = 0
    total = 0.0
    for j, d0, sides in jobs:
        if j < 0 or j >= n:
            continue
        p0 = ref[j]
        if not _on_ink(p0, core):
            continue    # a bridged gap, not ink: nothing to measure against
        # Half a stroke back from the far edge of the ink is the vertex the
        # renderer drew the cap around, square, round or projecting, all
        # three put the ink half a width past it.
        shift, d = _tip_offset(p0, d0, core, stroke, max_reach)
        if shift < _STEP or float(d @ d0) <= 0.0:
            continue
        _taper(out, ref, j, d, shift, span, closed, sides)
        n_extended += 1
        total += shift
    return out, n_extended, total
