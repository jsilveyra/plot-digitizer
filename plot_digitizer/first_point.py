"""Where an extracted sequence should begin.

Extraction fixes the *path*: which points there are and in what order they run
along the curve. Where that order is cut, which point comes out first, is a
convention, and the useful convention depends on the field. A hysteresis loop is
conventionally quoted from the positive tip; an impedance sweep from the lowest
frequency; a magnetization curve from the origin. None of that changes the data,
only the row order of the export, but the row order is what a downstream fitting
script indexes into.

The rule is one sentence: among the positions the sequence could legitimately
start at, pick the one that best satisfies the criterion, and begin there.

Which positions those are depends on the curve.

* A **closed loop** can start anywhere. Beginning elsewhere is a rotation, and a
  rotation keeps the traversal direction, so the loop still runs the way it was
  traced.
* An **open curve** has two ends and cannot be cut anywhere else without tearing
  it. Beginning at the other end is a reversal.

``"auto"`` leaves the order exactly as extraction produced it, which is each
curve mode's own convention: the upper tip for a closed loop, ascending x for a
monovalued curve, the end nearest the lower-left corner for an open multivalued
one. It is also what a project that carries no such setting means.

``"max_x_max_y"`` is for curves that reach their largest x more than once, as a
Lissajous figure does: there the point of largest x is decided by sampling, not
by the figure. Points within ``_TIE`` of the x range of the largest x count as
tied. On a closed loop each run of tied points is one lobe, the start is the
apex (largest x) of the highest lobe, and the loop runs counterclockwise around
that lobe, leaving the apex upward: the lobes of such a figure turn opposite
ways, so the sign of its net area cannot fix a direction. On an open curve the
start is the higher end when both ends are tied, otherwise the end of larger x.
"""

import numpy as np

__all__ = ["FIRST_POINT_MODES", "first_point_order", "normalize_first_point"]

# The public vocabulary, in the order a menu should offer it.
FIRST_POINT_MODES = ("auto", "max_x", "max_x_max_y", "min_x", "max_y", "min_y", "x0", "y0")

# Share of the x range within which two abscissas count as the same largest x.
_TIE = 0.01

# Each criterion as "the quantity to minimize", so one argmin answers all of
# them. Maximizing x is minimizing -x; landing nearest zero is minimizing |x|.
_SCORE = {
    "max_x": lambda xy: -xy[:, 0],
    "min_x": lambda xy: xy[:, 0],
    "max_y": lambda xy: -xy[:, 1],
    "min_y": lambda xy: xy[:, 1],
    "x0": lambda xy: np.abs(xy[:, 0]),
    "y0": lambda xy: np.abs(xy[:, 1]),
}


def normalize_first_point(mode):
    """Accept the spelling variants that reach here, or refuse in words."""
    key = str(mode or "auto").strip().lower().replace(" ", "_").replace("-", "_")
    key = {"x=0": "x0", "y=0": "y0", "none": "auto", "": "auto",
           "max_x,_then_max_y": "max_x_max_y"}.get(key, key)
    if key not in FIRST_POINT_MODES:
        raise ValueError(
            "First point must be one of: " + ", ".join(FIRST_POINT_MODES) + "."
        )
    return key


def first_point_order(xy, mode="auto", closed=False):
    """Index order that starts ``xy`` where ``mode`` asks, as an ``int`` array.

    ``xy`` is Nx2 in data units and already in path order. ``closed`` says the
    sequence is a cycle, so it may be rotated; otherwise only reversal is on
    offer. Only ``"max_x_max_y"`` also reverses a cycle; see the module
    docstring. Returns indices into ``xy``, so a caller can reorder the diagnostics
    it carries alongside the points with the same permutation.
    """
    key = normalize_first_point(mode)
    n = int(np.shape(xy)[0])
    order = np.arange(n, dtype=int)
    if key == "auto" or n < 2:
        return order

    xy = np.asarray(xy, dtype=float)
    if key == "max_x_max_y":
        return _max_x_then_max_y(xy, closed, order)
    score = _SCORE[key](xy)
    # A coordinate the tracer could not compute must never win the comparison,
    # and NaN loses every one of them silently.
    score = np.where(np.isfinite(score), score, np.inf)
    if not np.isfinite(score).any():
        return order

    if closed:
        return np.roll(order, -int(np.argmin(score)))
    # Open: only the two ends are candidates, so this is a reversal or nothing.
    return order[::-1].copy() if score[-1] < score[0] else order


def _max_x_then_max_y(xy, closed, order):
    """The start of ``"max_x_max_y"``; see the module docstring."""
    x = np.where(np.isfinite(xy[:, 0]), xy[:, 0], -np.inf)
    y = np.where(np.isfinite(xy[:, 1]), xy[:, 1], -np.inf)
    if not np.isfinite(x).any():
        return order
    top = x.max()
    near = x >= top - _TIE * (top - x[np.isfinite(x)].min())
    n = len(order)
    if not closed:
        if near[0] and near[-1]:
            return order[::-1].copy() if y[-1] > y[0] else order
        return order[::-1].copy() if x[-1] > x[0] else order
    if near.all():
        return np.roll(order, -int(np.argmax(y)))
    # Walk the loop from a point outside every lobe, so that no lobe is split
    # across the end of the sequence.
    walk = np.roll(order, -int(np.flatnonzero(~near)[0]))
    edges = np.diff(np.concatenate([[0], near[walk].astype(int), [0]]))
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    apexes = [walk[a + int(np.argmax(x[walk[a:b]]))] for a, b in runs]
    j = int(np.argmax(y[apexes]))
    start = np.roll(order, -int(apexes[j]))
    # Counterclockwise around the starting lobe: away from the apex upward. The
    # points just outside the lobe on either side say which way that is.
    a, b = runs[j]
    if y[walk[b % n]] < y[walk[a - 1]]:
        start = np.concatenate([start[:1], start[:0:-1]])
    return start
