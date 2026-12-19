"""Line-mode orchestration. Port of ``digitizer_trace_curve.m``.

Color pick -> connectivity-driven mask tolerance ladder -> skeletonize ->
trace the centerline through the graph -> orient -> resample at equal arc length
in the NORMALIZED plot (see ``_axis_scales``). Every stage mirrors the MATLAB
reference so the extracted curve matches the oracle.
"""

import warnings

import numpy as np

from .calibration import calibration_maps
from .color_mask import ColorField, roi_pixel_count
from .connected_components import connected_components
from .dash_bridge import bridge_dashes
from .first_point import first_point_order
from .occlusion_bridge import bridge_occlusions, other_ink_mask
from .morphology import dilate3, fill_pinholes
from .plot_roi import plot_roi
from .resample import interparc_linear
from .skeletonize import drop_corners, restore_corners, skeletonize
from .split_branches import doubled_mask, junction_bends, split_merged_branches
from .tip_reach import extend_tips, turnaround_indices
from .trace_skeleton_path import trace_skeleton_path

# How much more of the original ink a dilation pass must gather into the chosen
# component, as a fraction, to be worth the fattening it costs.
_DILATE_GAIN = 0.01

# The share of the plot area a color mask may cover and still be a curve.
#
# A printed stroke covers its own width times its own length, which is a small
# part of any page: measured over every fixture and synthetic figure in this
# repository (four published figures and ten drawn ones, at all six rungs of
# the ladder) the widest mask is 3.1% of the ROI and the narrowest 0.36%. A
# mask past half the plot area is not a stroke that got fat, it is the page: a
# figure printed on a dark ground with the ground picked as the curve color, a
# tolerance wound up until everything matches, or an image that is one flat
# color. There is nothing there to trace, and the stages downstream have no
# way to notice: a flat page measures as a stroke hundreds of pixels wide, and
# every search below is sized from it. Half the plot area is sixteen times the
# widest real figure here and half of what the degenerate ones give, so the two
# cannot be confused.
_FLOOD_FRAC = 0.5

# The largest background speck inside the ink that is filled before thinning, as
# a fraction of the square of the ink's width.
_PINHOLE_FRAC = 1.0

_DEFAULTS = {
    "target_color": (0.0, 0.0, 0.0),
    "tolerance": None,
    "number_points": 100,
    # Matches the app's own default; every caller in the app passes it
    # explicitly, so this only covers a library user who omits it.
    "curve_mode": "monovalued",
    "roi_margin_frac": 0.02,
    "smoothing_window": 3,
    # Nx4 [xmin xmax ymin ymax] user "never extract from here" rectangles.
    "exclude_px": None,
    # Multiplier on the auto-estimated typical dash gap, deciding how far
    # bridge_dashes may reach. Raise it for a dashed curve whose gaps are wider
    # or less regular than the estimate (dashes stay disconnected); lower it if
    # a bridge jumps to an unrelated nearby stroke.
    "dash_gap_factor": 3.0,
    # Where the exported sequence begins. "auto" keeps whatever the curve
    # mode's own convention gives. See plot_digitizer.first_point.
    "first_point": "auto",
    # Rejoin a stroke across places where another curve is drawn over it. On by
    # default: it only acts where it can see ink covering the gap, so on a
    # figure with nothing crossing the curve it finds nothing to do and the
    # result is bit-identical (checked against every line parity fixture).
    "bridge_occluded": True,
    # Where two branches of the curve run so close together that their strokes
    # touch (a hysteresis loop near saturation), push each traversal out onto
    # its own side of the merged ink instead of leaving both on the shared
    # centerline. See split_merged_branches().
    "split_merged": True,
    # Stretch the trace out to the real end of the ink at every tip, the apex
    # a loop turns around at or either end of an open curve, which thinning
    # otherwise leaves about half a stroke width short. Also guarantees an
    # exported point lands exactly on each tip. See plot_digitizer.tip_reach.
    "extend_tips": True,
}


def _apply_defaults(opts):
    o = dict(_DEFAULTS)
    if opts:
        for k, v in opts.items():
            if v is not None and not (
                hasattr(v, "__len__") and not isinstance(v, (str, bytes)) and len(v) == 0
            ):
                o[k] = v
    return o


def _stroke_width(mask):
    """Stroke width ~ 2*area/perimeter for a ribbon-like component."""
    h, ww = mask.shape
    inner = mask.copy()
    inner[1:h, :] = inner[1:h, :] & mask[0:h - 1, :]
    inner[0:h - 1, :] = inner[0:h - 1, :] & mask[1:h, :]
    inner[:, 1:ww] = inner[:, 1:ww] & mask[:, 0:ww - 1]
    inner[:, 0:ww - 1] = inner[:, 0:ww - 1] & mask[:, 1:ww]
    inner[0, :] = False
    inner[h - 1, :] = False
    inner[:, 0] = False
    inner[:, ww - 1] = False
    perimeter = np.count_nonzero(mask & ~inner)
    return max(2.0, 2.0 * np.count_nonzero(mask) / max(perimeter, 1))


def _movmean(a, win):
    """Centered moving average with shrinking window at the ends (MATLAB movmean default)."""
    n = a.shape[0]
    h = (win - 1) // 2
    out = np.empty_like(a, dtype=float)
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out[i] = a[lo:hi].mean(axis=0)
    return out


def _smooth(path, win, closed):
    if win <= 1 or path.shape[0] < 2 * win:
        return path
    win = 2 * (win // 2) + 1  # force odd
    half = (win - 1) // 2
    if closed:
        ext = np.vstack([path[path.shape[0] - half:], path, path[:half]])
        sm = _movmean(ext, win)
        return sm[half:sm.shape[0] - half]
    return _movmean(path, win)


def _dedupe_keep(path):
    """Mask of the points to keep: drop each repeat of the point before it."""
    if path.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    d = np.abs(np.diff(path, axis=0)) > 1e-12
    return np.concatenate([[True], np.any(d, axis=1)])


def _axis_scales(calibration):
    """Per-axis pixel-to-normalized factors: one unit spans the calibration box.

    "Evenly spaced along the curve" only means something once you say what the
    spacing is measured in, and what a reader of the plot means by it is the
    normalized plot: each axis divided by its own span, so the axes box is a
    unit square. The alternatives both carry a unit into the answer. In data
    units, a hysteresis loop plotted in A/m against A/m per meter is all y, and
    the samples bunch at the tips. In pixels, the spacing depends on how wide
    the figure happened to be printed, so the same curve re-exported from a
    differently proportioned scan comes back with every point moved.

    The span is taken across the calibration points, since that is where the
    user said the plot's extent was. Pixels run linearly in the axis
    variable on a linear axis and in its logarithm on a log one, so dividing by
    the pixel span normalizes whichever of the two that axis carries.
    """
    px = np.asarray(calibration["px"], dtype=float).reshape(-1, 2)
    dx = float(px[:, 0].max() - px[:, 0].min())
    dy = float(px[:, 1].max() - px[:, 1].min())
    return (1.0 / dx if dx > 0 else 1.0), (1.0 / dy if dy > 0 else 1.0)


def _resample(path, n_points, closed, anchors, scales=(1.0, 1.0)):
    """Equal-arc-length resampling that still lands a sample on each anchor.

    Uniform spacing alone almost never puts a sample on a tip: the odds of a
    sample falling on any one point of the path are one in ``n_points``, and at
    a tip the path turns through 180 degrees, so the two samples that straddle
    it cut the corner off entirely and the exported curve stops visibly short
    of ink it traced correctly. Each anchor therefore claims the nearest sample
    and pulls it exactly onto itself, which moves that sample by at most half a
    step and leaves every other one where uniform spacing put it.

    ``scales`` is what "equal" is measured in: the path comes in as pixels and
    is scaled by it before the arc length is taken, then scaled back. See
    :func:`_axis_scales`.
    """
    sx, sy = float(scales[0]), float(scales[1])
    path = np.column_stack([path[:, 0] * sx, path[:, 1] * sy])
    if closed:
        poly = np.vstack([path, path[0:1, :]])
        t = np.linspace(0.0, 1.0, n_points + 1)
    else:
        poly = path
        t = np.linspace(0.0, 1.0, n_points)
    anchors = np.asarray(anchors, dtype=np.int64)
    if anchors.size:
        seg = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
        total = float(seg.sum())
        if total > 0:
            cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
            taken = set()
            for a in anchors:
                if a <= 0 or a >= poly.shape[0] - 1:
                    continue   # an end of the sequence: already sampled exactly
                ta = float(cum[a])
                for k in np.argsort(np.abs(t - ta)):
                    k = int(k)
                    if k in taken or k == 0 or k == t.size - 1:
                        continue   # the two ends are pinned: t must span [0, 1]
                    # Only if the sample stays between its neighbors: a snap
                    # that reorders them would fold the exported sequence.
                    if t[k - 1] < ta < t[k + 1]:
                        t[k] = ta
                        taken.add(k)
                    break
    xy = interparc_linear(t, poly[:, 0], poly[:, 1])
    xy = np.column_stack([xy[:, 0] / sx, xy[:, 1] / sy])
    return xy[:n_points, :] if closed else xy


def _orient_ccw_tip_first(path):
    """CCW traversal (upper branch first) starting at the upper (+x,+y) tip."""
    n = path.shape[0]
    idx = np.arange(n)
    x = path[:, 0].copy()
    y = path[:, 1].copy()
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area2 < 0:
        idx = idx[::-1].copy()
        x = x[idx]
        y = y[idx]
    eps = np.finfo(float).eps
    xn = x / max(float(np.max(np.abs(x))), eps)
    yn = y / max(float(np.max(np.abs(y))), eps)
    score = xn ** 2 + yn ** 2
    in_quadrant = (xn > 0) & (yn > 0)
    if not np.any(in_quadrant):
        in_quadrant = yn > 0
    if not np.any(in_quadrant):
        in_quadrant = np.ones(n, dtype=bool)
    score = score.copy()
    score[~in_quadrant] = -np.inf
    tip = int(np.argmax(score))
    return np.roll(idx, -tip)


def _orient_ccw_sw_first(path, cyclic=True):
    """CCW traversal starting at the lower-left (SW) corner of the curve's own bbox.

    ``cyclic`` says the traced path is a closed cycle, which is what makes
    "start at the SW corner" a rotation. An OPEN path cannot be cut anywhere but
    at its two ends: rotating it moves the cut into the middle of the curve and
    leaves a straight jump from where the tail was severed back to the old head.
    Nothing downstream can tell that jump from curve: arc-length resampling
    lays points evenly along it, so a stretch of the export is a straight line
    of fabricated points that no ink supports, as much as a quarter of the
    export on a hysteresis loop.

    So an open path only gets a direction: the end nearer the SW corner leads.
    """
    n = path.shape[0]
    idx = np.arange(n)
    x = path[:, 0].copy()
    y = path[:, 1].copy()
    if cyclic:
        area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if area2 < 0:
            idx = idx[::-1].copy()
            x = x[idx]
            y = y[idx]
    eps = np.finfo(float).eps
    xr = np.max(x) - np.min(x)
    if xr < eps:
        xr = 1.0
    yr = np.max(y) - np.min(y)
    if yr < eps:
        yr = 1.0
    xn = (x - np.min(x)) / xr
    yn = (y - np.min(y)) / yr
    score = (1 - xn) ** 2 + (1 - yn) ** 2
    if not cyclic:
        return idx if score[0] >= score[-1] else idx[::-1].copy()
    tip = int(np.argmax(score))
    return np.roll(idx, -tip)


def _trace_loop_with_initial_curve(rgb, calibration, o):
    """A closed loop drawn together with the curve the sample first followed.

    The measurement starts on the initial curve at the origin, runs out to the
    tip, round the loop, and back to the tip, so the stretch where the initial
    curve has merged into the ascending branch is walked TWICE, and the sequence
    ends where it ran out of field rather than where it began.

    Everything about the loop itself is left to the ordinary closed-loop path.
    The initial curve is found, its ink painted out, the loop traced as though
    it had never been there, and the two put back together afterwards. See
    :mod:`plot_digitizer.initial_branch` for why the mode has to be declared
    rather than detected.
    """
    from .initial_branch import erase_branch_ink, find_initial_branch

    probe = dict(o)
    probe["curve_mode"] = "closed"

    # Trace it as a plain loop first. That settles the tolerance and the region
    # by the ordinary scored ladder rather than a second guess at them, and if
    # there turns out to be no initial curve to separate it is already the
    # answer.
    xy0, info0 = trace_curve(rgb, calibration, probe)

    field = ColorField(np.asarray(rgb), np.asarray(o["target_color"], dtype=float),
                       info0["roi_px"], o["exclude_px"])
    mask = field.at(float(info0["tolerance_used"]))
    labels, sizes = connected_components(mask)
    if sizes.size:
        mask = labels == (int(np.argmax(sizes)) + 1)
    stroke_width = float(info0["stroke_width_px"])
    found = find_initial_branch(skeletonize(mask), stroke_width)
    if found is None:
        # No single interior loose end: whatever the user selected, this is not a
        # loop with an initial curve. Return the loop, and say the branch was
        # not found rather than inventing one.
        info0["initial_branch_px"] = 0
        return xy0, info0

    branch_rc, junction_rc = found
    cleaned = erase_branch_ink(rgb, branch_rc, junction_rc, stroke_width)
    _xy, loop_info = trace_curve(cleaned, calibration, probe)
    loop_px = np.asarray(loop_info["path_px"], dtype=float)

    # The branch, from its free end to where it meets the loop, in the same
    # 1-based pixel frame the tracer works in.
    branch_px = np.array([[c + 1.0, r + 1.0] for r, c in branch_rc], dtype=float)

    path_px = _join_branch_to_loop(branch_px, loop_px,
                               bool(loop_info["closed"]), stroke_width)

    map_x, map_y, _inv_x, _inv_y = calibration_maps(calibration)
    scales = _axis_scales(calibration)
    xy_px = _resample(path_px, int(o["number_points"]), False, np.array([], dtype=int), scales)
    xy_data = np.column_stack([map_x(xy_px[:, 0]), map_y(xy_px[:, 1])])

    # Start where the user asked, as every other mode does. This is an open
    # sequence, so the only move on offer is a reversal, and "auto" leaves the
    # measurement's own order alone: out of the free end, round, back to the
    # tip. Without this the setting worked or not depending on what the tracer
    # found: a figure with no initial curve to separate returns above,
    # through the ordinary closed-loop path, which does honor it.
    xy_data = xy_data[first_point_order(xy_data, o["first_point"], closed=False), :]

    info = dict(loop_info)
    info["path_px"] = path_px
    info["closed"] = False
    info["initial_branch_px"] = int(len(branch_px))
    return xy_data, info


def _join_branch_to_loop(branch_px, loop_px, loop_closed, stroke_px):
    """Initial curve, then the loop from where they meet, ending back at the tip.

    Where the initial curve runs into the loop, the two loop branches and the
    curve itself are all within a stroke of one another, so the loop point
    NEAREST the join is not necessarily on the branch the curve merged into:
    it may be on the other one, a stroke away across the fused ink. Rolling the
    loop to start there sets off round the loop the wrong way, and the sequence
    then ends at the far tip having taken the branches in the wrong order.

    The two candidates are near-parallel, so their directions cannot separate
    them; but they run in OPPOSITE senses along the abscissa, one toward the
    tip and one away from it, so the sign of the dot product with the direction
    the initial curve was already heading does, and does so with nothing to
    tune. That is the same trick the rest of this mode rests on: where the
    geometry is degenerate, ask a question whose answer is global.
    """
    join = branch_px[-1]
    look = branch_px[-1] - branch_px[max(0, len(branch_px) - 10)]
    n = len(loop_px)
    d = np.hypot(loop_px[:, 0] - join[0], loop_px[:, 1] - join[1])
    near = np.flatnonzero(d <= max(3.0, 2.0 * float(stroke_px)))
    if near.size == 0:
        near = np.array([int(np.argmin(d))])

    best, best_score = int(near[0]), -np.inf
    for i in near:
        i = int(i)
        step = loop_px[(i + 1) % n] - loop_px[i] if loop_closed or i + 1 < n             else loop_px[i] - loop_px[i - 1]
        nrm = float(np.hypot(*step)) * float(np.hypot(*look))
        # Agreement in sense first, nearness only to break ties between points
        # on the same branch.
        score = (float(step @ look) / nrm if nrm > 0 else 0.0) - 1e-3 * d[i]
        if score > best_score:
            best, best_score = i, score

    rolled = (np.roll(loop_px, -best, axis=0) if loop_closed
              else np.vstack([loop_px[best:], loop_px[:best]]))

    # Then set off toward the near tip, the one the initial curve was
    # climbing toward, which fixes the direction round the loop and with it
    # the order of the branches. Whether that is the loop's own stored sense
    # depends on the figure, so it is asked rather than assumed: the wrong
    # sense goes the long way round and walks the whole loop twice.
    def _tip_index(seq):
        return int(np.argmax(seq[:, 0]) if look[0] >= 0 else np.argmin(seq[:, 0]))

    flipped = (np.vstack([rolled[0:1], rolled[:0:-1]]) if loop_closed
               else rolled[::-1])
    if _tip_index(flipped) < _tip_index(rolled):
        rolled = flipped

    # Walking past the join to that tip a second time is what leaves the
    # sequence ending where the measurement ended, and that second pass is the
    # stretch the initial curve and the ascending branch share.
    return np.vstack([branch_px, rolled, rolled[:_tip_index(rolled) + 1]])

def trace_curve(rgb, calibration, opts=None):
    """Extract an ordered, equally-spaced curve from a plot image.

    "Equally spaced" is measured in the normalized plot, each axis divided by
    its own span; see :func:`_axis_scales`.

    Returns ``(xy_data, info)`` where ``xy_data`` is ``Nx2`` ``[x, y]`` in data
    units and ``info`` carries diagnostics (``path_px``, ``closed``,
    ``stroke_width_px``, ``mask_pixels``, ``roi_px``, ``graph``,
    ``tolerance_used``, ``branch_split_px``). See ``digitizer_trace_curve.m``
    for the full contract.
    """
    o = _apply_defaults(opts)
    if o["curve_mode"] == "closed_initial":
        return _trace_loop_with_initial_curve(rgb, calibration, o)
    map_x, map_y, _, _ = calibration_maps(calibration)

    roi_px = plot_roi(rgb, calibration, max(0.08, o["roi_margin_frac"]))

    tol_opt = opts.get("tolerance") if opts else None
    if (
        tol_opt is None
        or (hasattr(tol_opt, "__len__") and len(np.ravel(tol_opt)) == 0)
        or np.any(np.isnan(np.ravel(np.asarray(tol_opt, dtype=float))))
    ):
        ladder = [0.15, 0.20, 0.25, 0.32, 0.40, 0.45]
    else:
        ladder = list(np.ravel(np.asarray(tol_opt, dtype=float)))

    roi_diag = np.hypot(roi_px[1] - roi_px[0], roi_px[3] - roi_px[2])
    roi_area = roi_pixel_count(roi_px, np.shape(rgb))
    flooded = np.inf   # smallest coverage seen among the rungs that flooded
    best = {"score": -np.inf, "chosen": None, "mask": None, "pass": 1,
            "tol": ladder[0], "bridges": 0}
    acc = []
    target = np.asarray(o["target_color"], dtype=float)

    # One pass over the pixels for the whole ladder; each rung is a threshold.
    field = ColorField(rgb, target, roi_px, o["exclude_px"])

    for tol in ladder:
        mask = field.at(tol)
        n_mask = np.count_nonzero(mask)
        if n_mask < 30:
            continue
        if n_mask > _FLOOD_FRAC * roi_area:
            # Not a stroke: the page. Skipped before anything measures it, so a
            # ladder can still settle on a lower rung that does find a curve,
            # and so nothing downstream sizes a search off a stroke width taken
            # from a solid block. See _FLOOD_FRAC.
            flooded = min(flooded, n_mask / roi_area)
            continue
        # Size floor drops grid dots / text specks; dilation below heals
        # hairline anti-aliasing gaps and reconnects fragments of a thin curve.
        labels, sizes = connected_components(mask)
        floor_sz = max(20, 0.02 * sizes.max())
        # A dashed stroke on a small image is many pieces of one size, each
        # smaller than the floor, and the floor would remove the curve. Thirty
        # or more pieces with none dominant and sizes within a factor of two of
        # each other are dashes, and the floor drops to half their median. The
        # fragments of an anti-aliased hairline (median of a few pixels, sizes
        # spread wide) and the arcs left by covering lines (fewer than thirty)
        # keep the floor as it is.
        q25, med, q75 = np.percentile(sizes, [25, 50, 75])
        if (sizes.size >= 30 and sizes.max() < 0.3 * sizes.sum()
                and med >= 6 and q25 >= 0.5 * med and q75 <= 2 * q25):
            floor_sz = min(floor_sz, 0.5 * med)
        good = np.flatnonzero(sizes >= floor_sz) + 1
        mask2 = np.isin(labels, good)
        if not mask2.any():
            # Nothing cleared the size floor: this rung is only specks. Skip it
            # rather than divide by an empty component count below.
            continue
        # A DASHED stroke survives the floor as many small components (one per
        # dash), not the near-solid stroke the loop below was built for: its
        # 1px dilation closes anti-aliasing hairlines, not real dash gaps of
        # several px. Bridge same-direction dash ends with a thin straight
        # segment first, so dilation/skeleton/trace see one continuous stroke.
        # A no-op for an already-solid curve, which is just one component.
        # Ink of other colors tells the dash passes which gaps are occlusions,
        # and those are left to the occlusion pass below.
        other_ink = other_ink_mask(rgb, mask2) if o["bridge_occluded"] else None
        mask2, n_bridges = bridge_dashes(
            mask2, roi_diag, o["dash_gap_factor"], o["curve_mode"] == "closed", other_ink
        )
        # Where another curve is drawn OVER this one, the stroke is missing from
        # the image entirely and comes back as separate pieces. That looks
        # exactly like a dash gap once the mask is binary, but it is not one:
        # the gap is full of the covering curve's ink, and that ink is evidence
        # rather than something to guess at, so it gets its own pass and the
        # Dash gap setting is left to mean what it says.
        #
        # Deliberately AFTER dash bridging, not before. Dash bridging sizes
        # every one of its own bridges from the median gap between component
        # ends, so merging even a handful of components first moves that median
        # and changes what it does everywhere else: on a figure that traces
        # correctly, going first makes 292 dash bridges instead of 97 and breaks
        # it. Going second, dash bridging sees the color mask itself.
        if o["bridge_occluded"]:
            mask2, n_occluded = bridge_occlusions(mask2, rgb, roi_diag)
            n_bridges += n_occluded
        # Dilate to heal anti-aliasing hairlines, but only as far as it buys
        # anything. Keeping going until one component holds 85% of the mask is
        # unreachable on any figure whose curve color is also
        # the color of the frame, the tick labels or a legend: the fraction
        # can even FALL as everything grows together, so such a loop runs to its
        # ceiling every time and fattens the stroke for nothing. That can double
        # the ink and close the gap between a loop's two branches fifty pixels
        # before they really meet, which leaves a sliver
        # of background stranded inside the merged ink; the skeleton wraps the
        # sliver in a little loop, the tracer walks it, and the extracted curve
        # gets an excursion through white paper.
        #
        # So all the passes are computed and the least dilated one that has
        # gathered essentially as much of the ORIGINAL ink into its component as
        # any is the one kept. Gathering more ink is what dilation is FOR:
        # rejoining a stroke it has to cross a gap to find, and a pass that
        # gathers no more of it is a pass that only made the stroke fatter.
        # Measured against the undilated mask, so a pass cannot look productive
        # merely by inflating what it already had.
        base = mask2
        tries = []
        for pass_i in range(1, 4):
            mask2 = dilate3(mask2)
            labels2, sizes2 = connected_components(mask2)
            imax2 = int(np.argmax(sizes2)) + 1
            frac = sizes2[imax2 - 1] / np.count_nonzero(mask2)
            ch = labels2 == imax2
            tries.append((pass_i, frac, ch, mask2, np.count_nonzero(ch & base)))
            if frac >= 0.85:
                break
        best_ink = max(t[4] for t in tries)
        pass_i, frac, chosen_try, mask2, _ = next(
            t for t in tries if t[4] >= (1.0 - _DILATE_GAIN) * best_ink)
        rows2, cols2 = np.nonzero(chosen_try)
        diag_frac = np.hypot(cols2.max() - cols2.min(),
                             rows2.max() - rows2.min()) / max(roi_diag, 1)
        score = frac * min(1.0, 1.5 * diag_frac)
        if score > best["score"]:
            best = {"score": score, "chosen": chosen_try, "mask": mask, "pass": pass_i,
                    "tol": tol, "bridges": n_bridges}
        if frac >= 0.85 and diag_frac >= 0.5:
            acc.append({"tol": tol, "chosen": chosen_try, "mask": mask, "pass": pass_i,
                        "diag": diag_frac, "bridges": n_bridges})

    if acc:
        base_px = np.count_nonzero(acc[0]["chosen"])
        diags = np.array([a["diag"] for a in acc], dtype=float)
        elig = np.array([np.count_nonzero(a["chosen"]) <= 1.8 * base_px for a in acc])
        diags = diags.copy()
        diags[~elig] = -np.inf
        k = int(np.flatnonzero(diags >= diags.max() - 0.015)[0])
        # A stroke that a higher tolerance finds whole needed no bridges: the
        # gaps bridged at this one were only faint stretches of it.
        if acc[k]["bridges"] > 0:
            whole = [j for j in range(k + 1, len(acc)) if acc[j]["bridges"] == 0
                     and elig[j] and diags[j] >= diags[k] - 0.015]
            if whole:
                k = whole[0]
        chosen = acc[k]["chosen"]
        mask = acc[k]["mask"]
        pass_i = acc[k]["pass"]
        tolerance_used = acc[k]["tol"]
        dash_bridges = acc[k]["bridges"]
    elif best["chosen"] is not None:
        chosen = best["chosen"]
        mask = best["mask"]
        pass_i = best["pass"]
        tolerance_used = best["tol"]
        dash_bridges = best["bridges"]
        if len(ladder) > 1:
            warnings.warn(
                f"No tolerance gave a single plot-spanning stroke; using the best "
                f"attempt (tol {tolerance_used:.2f}).",
                stacklevel=2,
            )
    elif np.isfinite(flooded):
        raise ValueError(
            f"The curve color and tolerance match {round(100 * flooded)}% of "
            "the plot area, which is a page rather than a curve. Pick the "
            "curve's own color, or lower the tolerance."
        )
    else:
        raise ValueError(
            "No pixels matched the target color inside the calibrated region. "
            "Re-pick the curve color."
        )

    core = chosen & mask
    stroke_width = _stroke_width(core)
    # The width of what is skeletonized: the stroke, and a pixel on each side
    # for every dilation pass.
    ink_width = stroke_width + 2 * pass_i
    chosen = fill_pinholes(chosen, _PINHOLE_FRAC * ink_width ** 2)

    # The graph is built on the skeleton without its staircase corners, which
    # read as junctions, and the corners are put back into the path it returns.
    skel_full = skeletonize(chosen)
    skel = drop_corners(skel_full)
    trace_opts = {
        "spur_min_px": max(8, round(2 * stroke_width) + 2 * pass_i),
        "attach_tol_px": max(6, round(1.5 * stroke_width) + 2 * pass_i),
        "expect_closed": o["curve_mode"] == "closed",
        # A multivalued curve is a loop cut open: it walks a merged stretch
        # twice exactly as a closed one does, so it gets the same treatment.
        # Only a monovalued curve is forbidden the out-and-back excursions.
        "allow_revisits": o["curve_mode"] in ("closed", "multivalued"),
        # Where the curve crosses itself at a shallow angle, thinning splits
        # the crossing into two 3-valent nodes a stub apart instead of the one
        # 4-valent node it is, and the straight-through pairing cannot see
        # through the stub. The two nodes sit inside the fused ink, so the stub
        # is bounded by how far the strokes run together: one stroke width at a
        # square crossing, growing as 1/sin as the angle closes. Two widths
        # covers crossings down to about 30 degrees, past which a crossing is
        # barely distinguishable from two branches running side by side.
        "node_merge_px": 2 * stroke_width,
        # node_merge_px above bounds which stubs are considered at all; with
        # the stroke width in hand the stage then measures the fused region
        # itself to decide each one. See junction_pairing.
        "stroke_px": ink_width,
    }
    path_px, closed, graph_info = trace_skeleton_path(skel, trace_opts)
    path_px = restore_corners(path_px, skel_full, closed)
    if path_px.shape[0] < 4:
        raise ValueError(
            f"The curve trace produced too few points ({path_px.shape[0]}). "
            "Check the color pick and the tolerance."
        )

    # Which points the trace visits twice, and where it turns around, both
    # read off the RAW path, where the repeated stretches are still exact
    # duplicates of the same skeleton pixels (smoothing blurs them away).
    doubled = (doubled_mask(path_px, closed) if o["split_merged"]
               else np.zeros(path_px.shape[0], dtype=bool))
    is_tip = np.zeros(path_px.shape[0], dtype=bool)
    tip_idx, tip_dirs = (turnaround_indices(path_px, closed, 1.5 * stroke_width)
                         if o["extend_tips"] else
                         (np.zeros(0, dtype=np.int64), np.zeros((0, 2))))
    is_tip[tip_idx] = True

    path_px = _smooth(path_px, o["smoothing_window"], closed)

    # Two branches fused into one stroke leave both traversals on the shared
    # centerline; the fused ink is thicker than one line, and that says how far
    # to push each of them back out onto its own side.
    branch_split_px = 0
    if doubled.any():
        path_px, branch_split_px, stroke_width = split_merged_branches(
            path_px, chosen, core, closed, doubled, stroke_width
        )
        if branch_split_px > 0:
            bend = junction_bends(path_px, doubled, closed, ink_width)
            bend &= ~is_tip
            if not closed:
                bend[[0, -1]] = False
            path_px = path_px[~bend]
            tip_idx = (np.cumsum(~bend) - 1)[tip_idx]
            is_tip = is_tip[~bend]

    # Thinning stops short of every end cap, so the trace does too. Stretch it
    # back out to where the ink really ends.
    tip_extend_px = 0.0
    n_tips = 0
    if o["extend_tips"]:
        if not closed:
            is_tip[0] = True
            is_tip[-1] = True
        # How far out a tip may be is set by how much the tracer can have
        # lost: a stem into a merged wedge shorter than the spur-pruning
        # length is dropped whole, and half a stroke goes to the end cap on
        # top of that.
        path_px, n_tips, tip_extend_px = extend_tips(
            path_px, tip_idx, tip_dirs, core, stroke_width, closed,
            trace_opts["spur_min_px"] + 2 * stroke_width
        )

    keep = _dedupe_keep(path_px)
    path_px = path_px[keep]
    is_tip = is_tip[keep]

    is_closed_mode = o["curve_mode"] == "closed" and closed
    if is_closed_mode:
        path_data = np.column_stack([map_x(path_px[:, 0]), map_y(path_px[:, 1])])
        idx = _orient_ccw_tip_first(path_data)
        path_px = path_px[idx, :]
        is_tip = is_tip[idx]
        # Cut the cycle exactly on the tip the orientation just aimed at, so
        # the arc-length grid starts there and the tip is sample 0 exactly.
        # Only a rotation of a cycle, so it changes nothing but the phase.
        anchor = np.flatnonzero(is_tip)
        if anchor.size:
            n = path_px.shape[0]
            first = anchor[int(np.argmin(np.minimum(anchor, n - anchor)))]
            path_px = np.roll(path_px, -first, axis=0)
            is_tip = np.roll(is_tip, -first)
    elif o["curve_mode"] == "multivalued":
        path_data = np.column_stack([map_x(path_px[:, 0]), map_y(path_px[:, 1])])
        # `closed` is the TRACE's own answer, not the mode's: a multivalued curve
        # may come back either way, and only a genuine cycle may be rotated.
        idx = _orient_ccw_sw_first(path_data, cyclic=closed)
        path_px = path_px[idx, :]
        is_tip = is_tip[idx]
    else:
        if map_x(path_px[-1, 0]) < map_x(path_px[0, 0]):
            path_px = path_px[::-1].copy()
            is_tip = is_tip[::-1].copy()

    N = int(o["number_points"])
    xy_px = _resample(path_px, N, is_closed_mode, np.flatnonzero(is_tip),
                      _axis_scales(calibration))
    xy_data = np.column_stack([map_x(xy_px[:, 0]), map_y(xy_px[:, 1])])

    # Rotate (a closed loop) or reverse (an open curve) so the sequence starts
    # where the user asked. Last, on the resampled points, so the arc-length
    # spacing that resampling just established is preserved exactly.
    start = first_point_order(xy_data, o["first_point"], closed=is_closed_mode)
    xy_data = xy_data[start, :]
    xy_px = xy_px[start, :]

    info = {
        "path_px": path_px,
        "closed": closed,
        "stroke_width_px": stroke_width,
        "mask_pixels": int(np.count_nonzero(mask)),
        "roi_px": roi_px,
        "graph": graph_info,
        "tolerance_used": tolerance_used,
        "dash_bridges": dash_bridges,
        "branch_split_px": branch_split_px,
        "tips_extended": n_tips,
        "tip_extend_px": tip_extend_px,
    }
    return xy_data, info
