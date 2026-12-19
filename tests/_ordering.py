"""Does the exported sequence *traverse* the curve, or merely *cover* it?

``test_split_crossing.py`` measures coverage: what fraction of the true curve has
an exported point near it. That is the right question for "half the figure went
missing", and it is blind to the failure this module exists for.

When the pairing at a crossing takes the turn instead of going straight through,
the walk still reaches every part of the curve. It reaches them in the wrong
ORDER, exchanging the two branches across the crossing, and coverage stays at
1.0. On the 190x199 3:2 Lissajous raster in the paper,
``test_more_crossings_still_trace`` asserts better than 0.97 coverage for the
(2,3) ratio while two of the five crossings come out backward.

Traced LENGTH is blind to it too, and for the same reason: an exchange is still
an Eulerian trail over the same edges, so it measures the same. What separates
the two is only the order, so the metric has to compare sequences.

``sequence_error``
    Resample the truth to as many points as the export has, then find the
    rotation and direction that best line the two up and report how far apart
    corresponding points are. A correct trace scores the tool's own accuracy
    (hundredths of a percent of full scale); an exchange sends part of the
    sequence to a different part of the curve and the error jumps by orders of
    magnitude. This is the manuscript's point-to-curve distance made
    order-sensitive by matching *by index* rather than to the nearest point.
``traversal_ratio``
    Traced length over the truth's length. Kept because it is what the
    manuscript quotes (0.99 for this tool against 2.82 for a digitizer emitting
    points by increasing abscissa, which throws a chord across the loop at every
    step), and because it still catches a trace that stops early.

Both normalize each axis by its own full-scale range, as every other distance in
the tool is reported.

LIMITATION: both assume the truth is traversed ONCE, so that index matching is
meaningful. A loop drawn with its initial curve walks the merged run out and
back, and needs an alignment that allows revisits rather than a fixed
correspondence. Not handled here.
"""

import numpy as np


def _scaled(xy, ref):
    """``xy`` with each axis divided by the full-scale range of ``ref``."""
    rng = np.ptp(np.asarray(ref, dtype=float), axis=0)
    rng = np.where(rng > 0, rng, 1.0)
    return np.asarray(xy, dtype=float) / rng


def _steps(pts, closed):
    p = np.vstack([pts, pts[:1]]) if closed else np.asarray(pts, dtype=float)
    return np.hypot(*np.diff(p, axis=0).T)


def _resample(pts, n, closed):
    """``n`` points spaced equally along arc length, as the exporter spaces its own."""
    p = np.vstack([pts, pts[:1]]) if closed else np.asarray(pts, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = (np.linspace(0.0, s[-1], n, endpoint=False) if closed
         else np.linspace(0.0, s[-1], n))
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def traversal_ratio(xy, truth, closed=True):
    """Traced polyline length over the truth's own length. 1.0 when they agree."""
    return float(_steps(_scaled(xy, truth), closed).sum()
                 / _steps(_scaled(truth, truth), closed).sum())


def sequence_error(xy, truth, closed=True):
    """``(rms, worst)`` distance between corresponding points, in % of full scale.

    The export may start anywhere on a closed curve and run either way round, so
    every rotation and both directions are tried and the best alignment wins.
    That leaves only the ordering itself to be wrong.
    """
    a = _scaled(xy, truth)
    b = _resample(_scaled(truth, truth), a.shape[0], closed)
    best = None
    for direction in (1, -1):
        c = b[::direction]
        for r in (range(c.shape[0]) if closed else (0,)):
            d = np.hypot(*(a - np.roll(c, r, axis=0)).T)
            cand = (float(np.sqrt(np.mean(d ** 2))) * 100.0, float(d.max()) * 100.0)
            if best is None or cand[0] < best[0]:
                best = cand
    return best


def frechet(p, q):
    """Discrete Frechet distance between two polylines, by anti-diagonals.

    The length of the shortest leash joining two points that walk the two
    polylines from end to end without stepping back.

    Eiter & Mannila, Computing discrete Frechet distance, TU Vienna, 1994.
    """
    n, m = len(p), len(q)
    d = np.sqrt(((p[:, None] - q[None]) ** 2).sum(2))
    before, last = np.full(n, np.inf), np.full(n, np.inf)
    last[0] = d[0, 0]
    for k in range(1, n + m - 1):
        i = np.arange(max(0, k - m + 1), min(n - 1, k) + 1)
        j = k - i
        stay = np.where(j > 0, last[i], np.inf)
        up = np.where(i > 0, last[np.maximum(i - 1, 0)], np.inf)
        both = np.where((i > 0) & (j > 0), before[np.maximum(i - 1, 0)], np.inf)
        cur = np.full(n, np.inf)
        cur[i] = np.maximum(np.minimum(np.minimum(stay, up), both), d[i, j])
        before, last = last, cur
    return float(last[n - 1])


def path_error(xy, truth, closed=True, scale=None, n=500, m=900):
    """Frechet distance between the export and the truth, in % of full scale.

    Order-sensitive like :func:`sequence_error`, and indifferent to how the
    points are spaced along the path: a trace in the right order scores its own
    residual however its spacing drifts, and an exchange of branches or a missing
    piece scores the size of what was exchanged or missed. Both directions are
    tried, and for a closed curve every start of the truth near the first point.
    ``scale`` is the full scale of each axis, the truth's range by default.
    """
    scale = np.ptp(truth, axis=0) if scale is None else np.asarray(scale, dtype=float)
    a = _resample(np.asarray(xy, dtype=float) / scale, n, closed)
    t = _resample(np.asarray(truth, dtype=float) / scale, m, closed)
    if not closed:
        return 100.0 * min(frechet(a, t), frechet(a, t[::-1]))
    a = np.vstack([a, a[:1]])
    d = np.sqrt(((t - a[0]) ** 2).sum(1))
    near = np.flatnonzero(d < max(0.02, 1.5 * d.min()))
    best = np.inf
    for group in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):
        r = np.roll(t, -int(group[np.argmin(d[group])]), axis=0)
        r = np.vstack([r, r[:1]])
        best = min(best, frechet(a, r), frechet(a, r[::-1]))
    return 100.0 * best
