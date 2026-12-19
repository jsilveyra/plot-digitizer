"""Pixel region containing the plotted data. Port of ``digitizer_plot_roi.m``.

Three candidates, in order, each taken only if it contains the calibration box:

1. the interior of a closed axes frame (shrunk past the frame's own ink);
2. for a figure with axis lines but no closed frame (L-shaped axes, or axes
   crossing at the origin), the box spanned by the two axis lines;
3. the calibration bounding box expanded by ``margin_frac``.

The first two are found from the image alone, so the reference points may lie
anywhere inside the plot. Only a figure with no axis lines at all depends on
where they were placed. Returns ``[xmin, xmax, ymin, ymax]`` in pixel
coordinates.
"""

import numpy as np

from ._matlab import luminance
from .axes_frame import detect_axes_frame

# Smallest shrink applied to a detected frame, and the extra pixels added past
# the measured spine to clear its anti-aliased edge.
_MIN_INSET = 3
_HALO_PX = 1
# The spine search stops here, as a fraction of the box's own size, so a
# mis-detected "frame" cannot eat the plot it is supposed to bound.
_MAX_INSET_FRAC = 0.04
# Same starting threshold detect_axes_frame uses, and the fraction of a side's
# span a line must darken to count as part of the spine.
_DARK = 0.6
_SPINE_FRAC = 0.5
# Axis lines: the darkness thresholds tried in turn (black, then gray lines),
# and the shortest unbroken run, as a fraction of the image's height or width,
# that counts as an axis rather than a stroke of the curve or a line of text.
_AXIS_DARK = (0.6, 0.85)
_AXIS_MIN_FRAC = 0.3


def _run_length(dark, first, step, lo, hi, vertical, cap):
    """Consecutive lines from ``first`` (inclusive) that are mostly dark.

    All coordinates 1-based. ``vertical`` selects columns (the left/right
    spines) over rows (top/bottom). ``lo``/``hi`` bound the span each line is
    measured over, so a spine is judged along the frame itself rather than
    against the whole image.
    """
    n = 0
    idx = int(first)
    h, w = dark.shape
    while n < cap and 1 <= idx <= (w if vertical else h):
        line = dark[lo - 1:hi, idx - 1] if vertical else dark[idx - 1, lo - 1:hi]
        if line.size == 0 or line.mean() <= _SPINE_FRAC:
            break
        n += 1
        idx += step
    return n


def _frame_insets(rgb, frame):
    """Per-side shrink that clears the box's own ink, and the measured spine
    thickness it came from.

    The spine is measured rather than assumed: a spine left inside the region
    is a plot-spanning run of the color a black curve is traced by, and the
    tracer, which keeps the largest connected component, would return it
    instead of the curve. ``_HALO_PX`` clears the anti-aliased edge just past
    it; a side with no spine gets ``_MIN_INSET``.

    The raw run lengths come back too, because they answer a second question
    for free: whether this box is a frame at all. See ``plot_roi``.
    """
    left, right, top, bottom = (int(round(float(v))) for v in np.ravel(frame))
    dark = luminance(rgb) < _DARK
    cap = max(_MIN_INSET, int(round(_MAX_INSET_FRAC * min(right - left, bottom - top))))
    sides = [
        _run_length(dark, left, +1, top, bottom, True, cap),
        _run_length(dark, right, -1, top, bottom, True, cap),
        _run_length(dark, top, +1, left, right, False, cap),
        _run_length(dark, bottom, -1, left, right, False, cap),
    ]
    return [max(_MIN_INSET, n + _HALO_PX) for n in sides], sides


def _longest_runs(dark):
    """Longest unbroken run of dark pixels down each column of ``dark``.

    Returns ``(length, first)``, ``first`` being the 0-based row the run starts
    on. The first of equally long runs wins.
    """
    w = dark.shape[1]
    run = np.zeros(w, dtype=np.int64)
    best = np.zeros(w, dtype=np.int64)
    last = np.zeros(w, dtype=np.int64)
    for r in range(dark.shape[0]):
        run = np.where(dark[r], run + 1, 0)
        better = run > best
        best = np.where(better, run, best)
        last = np.where(better, r, last)
    return best, last - best + 1


def _axis_lines_box(rgb):
    """``[left, right, top, bottom]`` spanned by two axis lines, or ``None``.

    The vertical axis is the column holding the longest unbroken dark run, and
    the horizontal axis the row holding the longest one. Each must run for at
    least ``_AXIS_MIN_FRAC`` of the image, and the two must meet, as axes do
    whether they join at a corner or cross at the origin. The box is their
    extent, not their position: the horizontal axis spans the plot's width and
    the vertical one its height, wherever they are drawn. Where one axis lies
    at an end of the other, that end is the axis itself: an outward tick at
    the corner continues the other line past it, and would otherwise put the
    axis inside the region. How far it does so is the outward tick length, and
    the far end of the same line is pulled in by as much when ticks with no
    axis line under them start on its end row (or column) too: those are the
    ticks of a side drawn without a line, and the one in line with the axis
    has continued it past the plot.
    """
    gray = luminance(rgb)
    h, w = gray.shape
    for thr in _AXIS_DARK:
        dark = gray < thr
        col_len, col_first = _longest_runs(dark)
        row_len, row_first = _longest_runs(dark.T)
        c = int(np.argmax(col_len))
        r = int(np.argmax(row_len))
        if col_len[c] <= _AXIS_MIN_FRAC * h or row_len[r] <= _AXIS_MIN_FRAC * w:
            continue
        x, y = c + 1, r + 1
        top = int(col_first[c]) + 1
        bottom = top + int(col_len[c]) - 1
        left = int(row_first[r]) + 1
        right = left + int(row_len[r]) - 1
        tol = max(20.0, 0.06 * max(right - left, bottom - top))
        if left - tol <= x <= right + tol and top - tol <= y <= bottom + tol:
            ox = oy = 0
            if abs(x - left) <= tol:
                ox = max(0, x - left)
                left = x
            elif abs(x - right) <= tol:
                ox = -max(0, right - x)
                right = x
            if abs(y - bottom) <= tol:
                oy = -max(0, bottom - y)
                bottom = y
            elif abs(y - top) <= tol:
                oy = max(0, y - top)
                top = y
            # ox > 0: the near end is on the left, so the far end is the right
            # one and moves left; ox < 0 the other way round. Likewise oy.
            dt = dark.T
            if ox > 0 and _floating_ticks(dt, right, -1, ox, top, bottom):
                right -= ox
            elif ox < 0 and _floating_ticks(dt, left, 1, -ox, top, bottom):
                left -= ox
            if oy < 0 and _floating_ticks(dark, top, 1, -oy, left, right):
                top -= oy
            elif oy > 0 and _floating_ticks(dark, bottom, -1, oy, left, right):
                bottom -= oy
            return np.array([left, right, top, bottom], dtype=float)
    return None


def _floating_ticks(dark, end, step, length, lo, hi):
    """Do two or more ticks of ``length`` start on row ``end`` of ``dark``?

    Looks along that row (1-based) between columns ``lo`` and ``hi`` for dark
    runs that begin there, with blank page on the row before, and run
    ``length`` +- 1 pixels in the direction ``step``. Adjacent columns are one
    tick; at least two separate ones must be found.
    """
    h = dark.shape[0]
    cols = np.arange(lo - 1, hi)
    k = np.zeros(cols.size, dtype=np.int64)
    alive = np.ones(cols.size, dtype=bool)
    for i in range(length + 2):
        r = end - 1 + step * i
        if r < 0 or r >= h:
            break
        alive &= dark[r, cols]
        k += alive
    before = end - 1 - step
    clear = ~dark[before, cols] if 0 <= before < h else np.ones(cols.size, dtype=bool)
    hit = cols[(np.abs(k - length) <= 1) & clear]
    return bool(hit.size) and bool(np.any(np.diff(hit) > 1))


def _interior_if_containing(rgb, box, bx, by):
    """The inside of ``box``, clear of its lines, if it holds the calibration box.

    The calibration may lie on or near the tick marks, which on an outward-tick
    plot sit just outside the box, so the tolerance scales with the box's size:
    it covers a tick at any resolution, while a calibration well outside the
    box, a sign the box is wrong, is refused.
    """
    H, W = rgb.shape[0], rgb.shape[1]
    dl, dr, dt, db = _frame_insets(rgb, box)[0]
    inner = np.array([box[0] + dl, box[1] - dr, box[2] + dt, box[3] - db])
    span = max(box[1] - box[0], box[3] - box[2])
    tol = max(20.0, 0.06 * span)
    if (inner[0] <= bx[0] + tol and inner[1] >= bx[1] - tol
            and inner[2] <= by[0] + tol and inner[3] >= by[1] - tol):
        return np.array([
            max(1, inner[0]), min(W, inner[1]),
            max(1, inner[2]), min(H, inner[3]),
        ], dtype=float)
    return None


def plot_roi(rgb, calibration, margin_frac=None):
    if margin_frac is None or margin_frac == 0 or (hasattr(margin_frac, "__len__") and len(margin_frac) == 0):
        margin_frac = 0.08
    rgb = np.asarray(rgb)
    H, W = rgb.shape[0], rgb.shape[1]
    pxs = np.asarray(calibration["px"], dtype=float)
    bx = np.array([pxs[:, 0].min(), pxs[:, 0].max()])
    by = np.array([pxs[:, 1].min(), pxs[:, 1].max()])

    frame, found = detect_axes_frame(rgb)
    if found:
        # Is this box a frame at all? detect_axes_frame reports the rows and
        # columns holding the most dark pixels, and on a frameless scatter that
        # is the marker cloud's own bounding box, with nothing drawn along its
        # sides. A real frame has at least one side that is a solid line.
        # Accepting the cloud's box would crop the region to the cloud and drop
        # its outermost markers.
        if max(_frame_insets(rgb, frame)[1]) > 0:
            roi = _interior_if_containing(rgb, frame, bx, by)
            if roi is not None:
                return roi

    box = _axis_lines_box(rgb)
    if box is not None:
        roi = _interior_if_containing(rgb, box, bx, by)
        if roi is not None:
            return roi

    mx = margin_frac * (bx[1] - bx[0])
    my = margin_frac * (by[1] - by[0])
    return np.array([
        max(1, bx[0] - mx), min(W, bx[1] + mx),
        max(1, by[0] - my), min(H, by[1] + my),
    ], dtype=float)
