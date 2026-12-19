"""Discrete marker extraction. Port of ``digitizer_detect_markers.m``.

Two detection methods, chosen by ``opts['method']``:

``template``
    Crops a seed template from the plot's own most typical compact component,
    or uses ``opts['template_px']``, a rectangle the user dragged around one
    marker, where the plot offers no clean example to crop. It then runs Lewis
    NCC (:mod:`~plot_digitizer.template_match`) over the smooth color-likeness
    field, rejects false peaks by how much marker-shaped ink lies under them,
    re-centers each detection on the marker's own ink, and de-dupes.
    Re-centering takes the color-coverage-weighted centroid of the body under
    the peak, which reads the anti-aliased rim and places a marker to a few
    hundredths of a pixel. This is the app's default: the only method that keeps
    touching markers separate, and, measured against markers drawn at known
    sub-pixel centers, the most accurate on every shape tried.

    A series strung on a connecting line of its own color fuses into one
    component spanning the plot, and those markers have no body to take a
    centroid over. They are placed from the correlation surface instead, read
    between pixels (:func:`_subpixel_peak`), with the template's own centering
    measured off the figure and subtracted (:func:`_population_anchor`).
``centroid``
    Connected-component centroids with compactness and tick-size filters.

Markers carry no connectivity, so their order comes from geometry, as in curve
reconstruction from unorganized points: the path is grown from both ends by
nearest neighbor. The crust constructions themselves are not used.

  [1] Lewis, "Fast template matching", *Vision Interface* 120-123, 1995.
  [2] Duda & Hart, "Use of the Hough transformation to detect lines and
      curves in pictures", *CACM* 15(1):11-15, 1972, for the union step below.
  [3] Dey & Kumar, "A simple provable algorithm for curve reconstruction",
      *SODA* 893-894, 1999.

``auto`` means ``template``, and so does a saved project asking for the
retired ``circle`` method. A Hough center is an accumulator cell and lands on a
whole pixel, which made circle the least accurate option on every round fixture,
perfect filled discs included: 0.43 px against 0.011 px for template. Circle
detection is still used, as a detector only, by the union step inside the
template method.
"""

import numpy as np

from .calibration import calibration_maps
from ._matlab import mround, mround_int, to_unit
from .color_mask import color_mask
from .connected_components import connected_components
from .detect_circles import detect_circles
from .first_point import first_point_order
from .morphology import dilate3
from .plot_roi import plot_roi
from .template_match import template_match

_DEFAULTS = {
    "target_color": (0.0, 0.0, 0.0),
    "tolerance": 0.25,
    # Matches the app's own default; every caller in the app passes it
    # explicitly, so this only covers a library user who omits it.
    "curve_mode": "monovalued",
    "roi_margin_frac": 0.02,
    "method": "auto",
    "min_marker_px": 6,
    "max_marker_px": 4000,
    "edge_exclusion_px": 12,   # drops inward tick marks hugging the frame
    "template_min_sep_frac": 0.6,
    # Nx4 [xmin xmax ymin ymax] user "never extract from here" rectangles.
    "exclude_px": None,
    # [xmin xmax ymin ymax] around ONE marker the user pointed at, used as the
    # 'template' method's patch instead of the auto-derived seed. See
    # _template_seed_and_match.
    "template_px": None,
    # Where the exported sequence begins. See plot_digitizer.first_point.
    "first_point": "auto",
}

# Chroma above which a whole component counts as "colored" (see
# _reject_chromatic_components) and the target counts as chromatic.
_CHROMA_MAX = 0.15
# Padding added around the ROI for the MASK only (see detect_markers).
_MASK_PAD = 8
# How far a connected component may reach, as a fraction of the plot's shorter
# side, and still be treated as a marker rather than as part of the plot's
# furniture. See _body_like.
_MAX_BODY_REACH = 0.25
# Mean-shift centering of a user-drawn marker example: how many moves it may
# take, and the move below which it counts as settled. See _center_on_marker.
_CENTERING_STEPS = 12
_CENTERING_TOL_PX = 0.25
# Background kept around a user-drawn example once it is shrink-wrapped onto the
# marker's own ink, matching the "+2px context" the auto-cropped seed keeps.
# See _shrink_to_marker.
_TEMPLATE_CONTEXT_PX = 2
# Union step (see _template_seed_and_match): the population counts as round at
# this median contour support, and a single circle is only added above the
# higher bar. Spurious circles fitted between two touching markers sit just
# above the detector's own accept gate; a genuinely occluded ring keeps most of
# its outline and scores well clear of it.
_UNION_ROUND_MIN = 0.5
_UNION_SUPPORT_MIN = 0.5
# Population anchor (see _population_anchor): how many detections it takes
# before averaging them is averaging a population rather than one marker, and
# the move below which the mean shift counts as settled.
_ANCHOR_MIN_POINTS = 4
_ANCHOR_TOL_PX = 0.001


def _apply_defaults(opts):
    o = dict(_DEFAULTS)
    if opts:
        for k, v in opts.items():
            if v is not None and not (
                hasattr(v, "__len__") and not isinstance(v, (str, bytes)) and len(v) == 0
            ):
                o[k] = v
    return o


def _tour_metric(xy):
    """Coordinates for the nearest-neighbor tour, both axes on a common scale.

    Each axis is divided by its own SPAN, not by its largest magnitude. A
    quantity that never comes near zero (an impedance in ohms, a temperature in
    kelvin, a frequency in hertz) has a span far smaller than its magnitude, and
    dividing by the magnitude squeezes that axis to nothing, leaving the tour to
    order the points by the other axis alone.
    """
    lo = np.min(xy, axis=0)
    span = np.max(xy, axis=0) - lo
    span = np.where(span > np.finfo(float).eps, span, 1.0)
    return (xy - lo) / span


def _nearest_neighbor_path(p, seed):
    """Grow a path outwards from ``seed``, nearest point first, at BOTH ends.

    Each step attaches the unused point nearest to either end of the path so
    far, to that end. Returns the indices in path order.

    Growing one way only is correct just when the walk happens to begin at an
    end of the curve. Begun anywhere else it runs to one end, finds nothing
    unused nearby, and teleports across the figure to the nearest point it has
    not seen; the stretch it skipped is then picked up in whatever order those
    jumps allow, and whatever is left over is stranded at the back. A seed
    chosen by a corner of the bounding box lands mid-curve routinely, the corner
    of a box not being a point of the curve. Growing from both ends removes the
    reason to jump: the rest of the curve stays reachable from the other end.
    """
    n = p.shape[0]
    # Either end may grow the whole way, so the buffer holds 2n-1 slots with
    # the seed in the middle. `lo` and `hi` bracket the live path.
    buf = np.zeros(2 * n, dtype=int)
    lo = hi = n
    buf[lo] = seed
    used = np.zeros(n, dtype=bool)
    used[seed] = True
    for _ in range(n - 1):
        d_lo = np.sum((p - p[buf[lo], :]) ** 2, axis=1)
        d_hi = np.sum((p - p[buf[hi], :]) ** 2, axis=1)
        d_lo[used] = np.inf
        d_hi[used] = np.inf
        i_lo = int(np.argmin(d_lo))
        i_hi = int(np.argmin(d_hi))
        if d_lo[i_lo] <= d_hi[i_hi]:
            lo -= 1
            buf[lo] = i_lo
            used[i_lo] = True
        else:
            hi += 1
            buf[hi] = i_hi
            used[i_hi] = True
    return buf[lo:hi + 1].copy()


def _order_loop(xy, start_mode, closed=True):
    """Nearest-neighbor path or tour, keyed to the 'ne' tip or the 'sw' corner.

    ``start_mode`` scores every point for how well it serves as the
    conventional starting position: the upper (+x, +y) tip of a loop roughly
    centered on the origin (``'ne'``), or the lower-left corner of the points'
    own bounding box (``'sw'``, for a curve confined to one sign, where an
    origin-relative quadrant test would never find a "southwest" point).

    ``closed`` says the result is a cycle. A cycle may be cut anywhere, so it
    is rotated to begin at that conventional point and may be re-oriented
    counter-clockwise. An open curve can only begin at one of its two ends, so
    it begins at whichever end that score prefers.
    """
    p = _tour_metric(xy)
    eps = np.finfo(float).eps
    if start_mode == "sw":
        # Distance from the NE corner of the bounding box; max = the SW corner.
        score = np.sum((1 - p) ** 2, axis=1)
    else:
        xs = xy[:, 0] / max(np.max(np.abs(xy[:, 0])), eps)
        ys = xy[:, 1] / max(np.max(np.abs(xy[:, 1])), eps)
        score = xs ** 2 + ys ** 2
        in_q = (xs > 0) & (ys > 0)
        if np.any(in_q):
            score = score.copy()
            score[~in_q] = -np.inf
    seed = int(np.argmax(score))
    order = _nearest_neighbor_path(p, seed)

    if closed:
        order = np.roll(order, -int(np.flatnonzero(order == seed)[0]))
        xy = xy[order, :]
        # Counter-clockwise correction, and only for a cycle.
        #
        # Keeping index 0 and reversing the rest is legitimate on a cycle:
        # point 0's neighbors are point 1 and the last point, so promoting the
        # last point to second place keeps every step a real step along the
        # tour. A path has no edge joining its two ends, so there the same move
        # throws a jump clear across the figure and strands the point that
        # really came next at the back.
        x = xy[:, 0]
        y = xy[:, 1]
        area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if area2 < 0:
            xy = np.vstack([xy[0:1, :], xy[1:][::-1]])
            order = np.concatenate([order[0:1], order[1:][::-1]])
        return xy, order

    # An open curve cannot be re-oriented without breaking it. Its only freedom
    # is which of its two ends leads, so take the one the convention prefers.
    # Which end the user wants is what first_point chooses, between the same
    # two.
    if score[order[-1]] > score[order[0]]:
        order = order[::-1].copy()
    return xy[order, :], order


def _movmedian(v, window):
    """MATLAB ``movmedian(v, window)``: centered moving median, shrinking at the ends.

    Known weakness, left in place deliberately. The
    window mixes both branches of the loop, and a median of that bimodal sample
    can ride the denser branch and can equal one of its own samples, which
    misfiles points. Replacing it with a midrange fixes one published marker
    figure but lengthens the tour of another past the parity bound, so the
    swap cannot be made on the Python side alone.
    """
    n = v.size
    half = window // 2
    out = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(v[lo:hi])
    return out


def _order_loop_by_branch(xy):
    """Order a closed hysteresis-style loop by its physical structure.

    X is monotonic along each branch: decreasing from +Xtip to -Xtip along the
    upper/descending branch, then increasing back along the lower/ascending one.
    A generic nearest-neighbor tour has no notion of this and can short-circuit
    straight across a dense, overlapping cluster of markers (the tightly packed
    column near H = 0 on a real loop), stitching the branches together out of
    order. Splitting by branch membership first sidesteps that entirely:
    membership depends only on a point's own (X, Y), so a dense region is no
    harder than a sparse one.

    1. Estimate a centerline Y0(X) as a running median of Y over nearby points
       **in rank order**, not in absolute X. Rank order self-adapts to density
       (dense clusters get a narrow effective X-window, sparse regions a wide
       one), so the centerline tracks whatever curvature is actually there.
       The median has a known failure mode on unevenly sampled branches; see
       :func:`_movmedian`.
    2. Classify: upper branch if ``Y >= Y0(X)``, else lower.
    3. Upper by X descending, lower by X ascending, concatenated, which is
       already a valid counter-clockwise traversal.
    4. Rotate to start at the +X tip, then verify orientation as a safety net.

    Falls back to the nearest-neighbor tour if X is near-constant.
    """
    n = xy.shape[0]
    xc = xy[:, 0]
    yc = xy[:, 1]
    if np.max(xc) - np.min(xc) < np.finfo(float).eps:
        return _order_loop(xy, "ne")

    rank_of = np.argsort(xc, kind="stable")
    ys = yc[rank_of]
    half_w = max(3, min(15, int(mround(0.12 * n))))
    center_sorted = _movmedian(ys, 2 * half_w + 1)
    y_center = np.zeros(n, dtype=float)
    y_center[rank_of] = center_sorted
    is_upper = yc >= y_center

    idx_upper = np.flatnonzero(is_upper)
    idx_lower = np.flatnonzero(~is_upper)
    su = np.argsort(-xc[idx_upper], kind="stable")
    sl = np.argsort(xc[idx_lower], kind="stable")
    order = np.concatenate([idx_upper[su], idx_lower[sl]])

    # Rotate to start at the +X tip, scored exactly as _order_loop's 'ne' mode
    # so both paths agree on the conventional starting point.
    eps = np.finfo(float).eps
    xs = xc / max(float(np.max(np.abs(xc))), eps)
    ysn = yc / max(float(np.max(np.abs(yc))), eps)
    score = xs ** 2 + ysn ** 2
    in_q = (xs > 0) & (ysn > 0)
    if np.any(in_q):
        score = score.copy()
        score[~in_q] = -np.inf
    start_idx = int(np.argmax(score))
    pos = int(np.flatnonzero(order == start_idx)[0])
    order = np.roll(order, -pos)
    xy = xy[order, :]

    # Safety net: counter-clockwise by construction, but verify.
    x = xy[:, 0]
    y = xy[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area2 < 0:
        xy = np.vstack([xy[0:1, :], xy[1:][::-1]])
        order = np.concatenate([order[0:1], order[1:][::-1]])
    return xy, order


def _order(map_x, map_y, centers_px, curve_mode, first_point="auto"):
    xy = np.column_stack([map_x(centers_px[:, 0]), map_y(centers_px[:, 1])])
    if curve_mode == "monovalued" or xy.shape[0] <= 3:
        order_out = np.argsort(xy[:, 0], kind="stable")
        xy = xy[order_out, :]
    elif curve_mode in ("closed", "closed_initial") and xy.shape[0] >= 6:
        # closed_initial is ordered as a plain loop. Telling the initial
        # curve's markers from the loop's needs a global test, the two running
        # near-parallel where they meet, and every global test tried is defeated
        # by the same thing: approaching saturation the branches come closer to
        # each other than the markers are to their own neighbors. Better the
        # safe answer than a partly-right one.
        xy, order_out = _order_loop_by_branch(xy)
    else:
        start_mode = "sw" if curve_mode == "multivalued" else "ne"
        # closed_initial counts as a cycle here, as it does in the branch above
        # and in the first_point call below: with its markers not yet separable
        # it is ordered as a plain loop. A branch that disagreed would build an
        # open path and then rotate it, which is the one move that tears one.
        closed = curve_mode in ("closed", "closed_initial")
        xy, order_out = _order_loop(xy, start_mode, closed=closed)

    # Then start where the user asked. Folded into order_out rather than applied
    # separately, so every diagnostic the caller indexes with it stays aligned.
    start = first_point_order(xy, first_point,
                              closed=(curve_mode in ("closed", "closed_initial")))
    return xy[start, :], order_out[start]


def _in_exclude(centers_px, exclude_px):
    """True for each ``[x, y]`` center inside ANY exclude rectangle.

    Applied to every method's final centers, not just to ``mask``: the template
    method's NCC search field is built from the raw image (ROI-restricted only),
    not from ``mask``, so a peak could otherwise still land inside an excluded
    region even though its pixels never counted as marker-colored.
    """
    centers_px = np.atleast_2d(np.asarray(centers_px, dtype=float))
    bad = np.zeros(centers_px.shape[0], dtype=bool)
    if exclude_px is None or centers_px.size == 0:
        return bad
    rects = np.atleast_2d(np.asarray(exclude_px, dtype=float))
    for r in rects:
        bad |= (
            (centers_px[:, 0] >= r[0]) & (centers_px[:, 0] <= r[1])
            & (centers_px[:, 1] >= r[2]) & (centers_px[:, 1] <= r[3])
        )
    return bad


def _chroma(rgb):
    img = to_unit(rgb)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    return img.max(axis=2) - img.min(axis=2)


def _reject_chromatic_components(rgb, mask):
    """Drop mask components whose **mean** chroma is clearly non-neutral.

    Deliberately per-component rather than per-pixel: on a small or heavily
    JPEG-compressed image, real marker pixels carry enough chroma noise of their
    own (color fringing at dark edges) to trip almost any absolute per-pixel
    threshold, taking genuine markers down with the colored curve. Averaging
    over a whole component cancels that noise, while a genuinely colored
    curve's fragments stay uniformly chromatic and are still rejected.
    """
    chroma = _chroma(rgb)
    labels, sizes = connected_components(mask)
    if sizes.size == 0:
        return mask
    sel = mask.astype(bool)
    lab = labels[sel]
    total = np.bincount(lab, weights=chroma[sel], minlength=sizes.size + 1)[1:sizes.size + 1]
    mean_chroma = total / np.maximum(sizes, 1)
    bad = np.flatnonzero(mean_chroma > _CHROMA_MAX) + 1  # 1-based labels
    if bad.size:
        mask = mask & ~np.isin(labels, bad)
    return mask


def _body_like(sizes, st, roi_px, o):
    """Per component: could this be a marker, rather than part of the furniture?

    Marker-sized, standing at least partly inside the plot, and not reaching
    across it. The reach test is what tells a marker from an axis spine, a
    gridline or a box frame, and it is the only one of the obvious candidates
    that holds up:

    * **Pixel count** does not. A frame is normally far too big to be a marker,
      but chop it with an exclusion rectangle or a crossing curve and the piece
      that is left lands squarely in the marker range.
    * **Thickness** does not. It separates a hairline from a filled dot, but
      plenty of real markers are hollow rings drawn a pixel wide.
    * **How full the bounding box is** does not. A ring fills about a fifth of
      its own box, which is no more than a bare frame corner fills of its.

    Reach survives all of that: a marker occupies a small patch of the figure
    whatever it is made of, and a frame runs across the whole plot however it
    has been cut up.

    Standing inside the plot is a second, independent question, and it exists
    because the mask is built over a **padded** ROI (see ``detect_markers``).
    The padding is there so a marker straddling the boundary keeps all of its
    pixels; a component with no pixel inside the true ROI at all is straddling
    nothing, and is furniture the padding merely reached out and collected: an
    outward-pointing tick, or the two inward ticks that meet at a corner of an
    unframed plot. Both arrive marker-sized and compact, so both would otherwise
    be reported as markers. Counting *pixels* rather than testing the bounding
    box matters for the corner pair especially, whose box overlaps the plot
    while its ink is entirely outside.
    """
    roi = np.ravel(np.asarray(roi_px, dtype=float))
    reach = _MAX_BODY_REACH * min(roi[1] - roi[0], roi[3] - roi[2])
    extent = np.maximum(st["bb_w"][1:sizes.size + 1], st["bb_h"][1:sizes.size + 1])
    return (
        (sizes >= o["min_marker_px"]) & (sizes <= o["max_marker_px"])
        & (extent <= max(reach, 3.0))
        & (st["n_in_roi"][1:sizes.size + 1] > 0)
    )


def _component_stats(labels, sizes, roi_px):
    """Per-label centroid sums, bounding boxes and in-ROI pixel counts.

    All in **1-based** pixel coords, and all from one pass over the labeled
    pixels.
    """
    rows, cols = np.nonzero(labels > 0)
    rows1 = rows + 1
    cols1 = cols + 1
    lab = labels[rows, cols]
    k = sizes.size
    roi = np.ravel(np.asarray(roi_px, dtype=float))
    in_roi = (
        (cols1 >= roi[0]) & (cols1 <= roi[1]) & (rows1 >= roi[2]) & (rows1 <= roi[3])
    )
    n_in_roi = np.bincount(lab[in_roi], minlength=k + 1)
    sum_c = np.bincount(lab, weights=cols1, minlength=k + 1)
    sum_r = np.bincount(lab, weights=rows1, minlength=k + 1)
    maxc = np.full(k + 1, -np.inf)
    minc = np.full(k + 1, np.inf)
    maxr = np.full(k + 1, -np.inf)
    minr = np.full(k + 1, np.inf)
    np.maximum.at(maxc, lab, cols1)
    np.minimum.at(minc, lab, cols1)
    np.maximum.at(maxr, lab, rows1)
    np.minimum.at(minr, lab, rows1)
    return {
        "sum_c": sum_c, "sum_r": sum_r,
        "bb_xmin": minc, "bb_xmax": maxc,
        "bb_ymin": minr, "bb_ymax": maxr,
        "bb_w": maxc - minc + 1, "bb_h": maxr - minr + 1,
        "n_in_roi": n_in_roi,
    }


def _color_similarity(rgb, target_color):
    """Smooth color-likeness field in [0, 1]; 1 = exactly the target color.

    Same RGB-distance definition as ``color_mask``, kept in sync deliberately so
    'template' and the other methods agree on what "close to the target" means.
    """
    img = to_unit(rgb)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    target = np.asarray(target_color, dtype=float).reshape(1, 1, 3)
    return 1.0 - np.sqrt(np.sum((img - target) ** 2, axis=2)) / np.sqrt(3.0)


def _body_under_peak(body_labels, pri, pci, rh, h, w):
    """Which marker body a correlation peak belongs to. 0 if none is in reach.

    An open symbol, one of the hollow hexagons, diamonds, triangles and
    pentagons a published series is routinely drawn with, has nothing but page
    at its center, which is exactly where the correlation peak lands. Reading
    the label under the peak pixel returns background for every one of them, and
    the caller falls back to a window narrow enough to slice the ring
    asymmetrically: on hollow diamonds that is a 2.5 px error, two orders worse
    than the same shape filled. So when the peak sits on nothing, take the body
    that dominates the window around it, which for a symbol standing on its own
    is the one symbol in view.
    """
    if 1 <= pri <= h and 1 <= pci <= w:
        here = int(body_labels[pri - 1, pci - 1])
        if here > 0:
            return here
    r0, r1 = max(1, pri - rh), min(h, pri + rh)
    c0, c1 = max(1, pci - rh), min(w, pci + rh)
    if r1 < r0 or c1 < c0:
        return 0
    win = body_labels[r0 - 1:r1, c0 - 1:c1]
    vals = win[win > 0]
    if vals.size == 0:
        return 0
    labs, counts = np.unique(vals, return_counts=True)
    return int(labs[int(np.argmax(counts))])


def _subpixel_weight(img_unit, sub, sl, target):
    """Per-pixel weight for a marker centroid: the marker color's area fraction.

    A binary mask says only whether a pixel is in or out, so the centroid of a
    marker moves in whole-pixel steps of its boundary and lands about 0.17 px
    from the truth. The edge pixels are not binary though: an anti-aliased rim
    pixel holds a blend of the marker color and whatever is behind it, and the
    blend fraction is exactly the area the marker covers there. Recovering it,

        alpha = ||pixel - background|| / ||target - background||

    with the background read off the window's own border (so a marker lying on
    a gridline or a rule is measured against what is actually behind it), turns
    the rim into the sub-pixel information it already is. On the square-marker
    validation figure that is the difference between 0.17 px and 0.017 px.

    Falls back to the binary mask where the background is indistinguishable
    from the marker color, which would make alpha meaningless.
    """
    patch = img_unit[sl]
    border = np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]])
    bg = np.median(border, axis=0)
    denom = float(np.linalg.norm(np.asarray(target).ravel() - bg))
    if not np.isfinite(denom) or denom < 1e-6:
        return sub.astype(np.float64)
    alpha = np.clip(np.linalg.norm(patch - bg.reshape(1, 1, 3), axis=2) / denom, 0.0, 1.0)
    # Only near the body: alpha alone would also pick up any other ink in view.
    near = sub.copy()
    for _ in range(2):
        near = dilate3(near)
    weight = alpha * near
    return weight if weight.sum() > 0 else sub.astype(np.float64)


def _parabolic_vertex(a, b, c):
    """Offset of the vertex of the parabola through (-1, a), (0, b), (1, c)."""
    den = a - 2.0 * b + c
    if abs(den) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -1.0, 1.0))


def _subpixel_peak(gamma, hh, hw, pri, pci):
    """Where the correlation surface really peaks, near the whole-pixel peak.

    NCC is evaluated on the pixel grid, so a peak is a pixel and every reported
    position carries up to half a pixel of quantization. That is 0.29 px RMS,
    spread uniformly, and on a real figure of 43 hollow pentagons strung on a
    connecting line it is the whole scatter of the method: the peaks agree with
    the markers to 0.056 px once it is taken out, and to 0.295 px with it left
    in.

    The surface around a correlation peak is smooth and locally quadratic, so
    fitting a parabola through the peak and its two neighbors along each axis
    recovers the position between them. Separable on purpose: the cross term of
    a full 2-D quadratic buys nothing here (the peak is not systematically
    elongated diagonally) and needs a 3x3 solve at every point.

    Returns the offsets ``(dx, dy)`` to add to the peak, both in (-1, 1). Zero
    where the neighborhood runs off the edge of the surface or holds a ``-inf``
    from the ROI mask: there is nothing there to fit.
    """
    i = int(pri) - hh - 1        # 0-based index into gamma
    j = int(pci) - hw - 1
    if not (1 <= i < gamma.shape[0] - 1 and 1 <= j < gamma.shape[1] - 1):
        return 0.0, 0.0
    win = gamma[i - 1:i + 2, j - 1:j + 2]
    if not np.all(np.isfinite(win)):
        return 0.0, 0.0
    return (_parabolic_vertex(win[1, 0], win[1, 1], win[1, 2]),
            _parabolic_vertex(win[0, 1], win[1, 1], win[2, 1]))


def _sample_bilinear(field, x, y):
    """``field`` at fractional 0-based positions, clamped to the last full cell."""
    h, w = field.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    return ((1 - fx) * (1 - fy) * field[y0, x0]
            + fx * (1 - fy) * field[y0, x0 + 1]
            + (1 - fx) * fy * field[y0 + 1, x0]
            + fx * fy * field[y0 + 1, x0 + 1])


def _population_anchor(mask, centers_rc, radius):
    """Where the markers sit relative to their correlation peaks. ``(dx, dy)``.

    A correlation peak says where the template BOX goes, and the box is cropped
    on the pixel grid around an example that is only as well centered as the
    window which found it. That error is the same in every peak, so it lands in
    the export as a constant offset, which is the kind that survives averaging
    and reads as real data. Pointing at one marker of a joined-up series and
    then at another put 1.3 px between two exports of the identical figure.

    Averaging the ink over every detection, aligned on the peaks, gives a clean
    picture of the marker with the connecting line smeared over however many
    directions it leaves at. Mean-shifting a disc on that average walks to the
    marker's own center, and its offset from the patch center is the constant.

    The mean shift settles in the right place because the marker lies wholly
    inside the disc, so it contributes its own center whatever the disc does,
    while the line and any neighbor are cut symmetrically about wherever the
    disc currently is, so they contribute the disc's center. The fixed point of
    "go to the centroid" is then the marker's center, and how much else is in
    view sets only how fast it gets there. The whole marker has to be inside the
    disc for that, hence a radius of the template's own half-extent.
    """
    if centers_rc.shape[0] < _ANCHOR_MIN_POINTS:
        return 0.0, 0.0
    v, u = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(float)
    field = mask.astype(np.float64)
    avg = np.zeros_like(u)
    for k in range(centers_rc.shape[0]):
        avg += _sample_bilinear(field, u + (centers_rc[k, 1] - 1.0),
                                v + (centers_rc[k, 0] - 1.0))
    x = y = 0.0
    for _ in range(_CENTERING_STEPS):
        weight = np.where(np.hypot(u - x, v - y) <= radius, avg, 0.0)
        tot = weight.sum()
        if tot <= 0:
            return 0.0, 0.0
        nx = float((u * weight).sum() / tot)
        ny = float((v * weight).sum() / tot)
        moved = np.hypot(nx - x, ny - y)
        x, y = nx, ny
        if moved < _ANCHOR_TOL_PX:
            break
    # A correction bigger than the marker is not a centering error, it is the
    # mean shift having walked off; the peaks are the better answer then.
    if np.hypot(x, y) > radius:
        return 0.0, 0.0
    return x, y


def _odd_box(cx, cy, half, h, w):
    """1-based inclusive ``(ry0, ry1, rx0, rx1)`` of odd extent, clipped to HxW.

    ``template_match`` requires odd dimensions so the patch has a center pixel.
    """
    ry0 = max(1, cy - half)
    ry1 = min(h, cy + half)
    rx0 = max(1, cx - half)
    rx1 = min(w, cx + half)
    if (ry1 - ry0 + 1) % 2 == 0:
        ry1 -= 1
    if (rx1 - rx0 + 1) % 2 == 0:
        rx1 -= 1
    return ry0, ry1, rx0, rx1


def _center_on_marker(mask, cx, cy, half, max_drift=None):
    """Slide a template-sized window onto the marker's own center of ink.

    Mean shift: move the window to the centroid of the marker-colored pixels
    inside it, and repeat until it settles. Nobody drags a pixel-perfect
    rectangle, and an example that is off center puts every reported marker off
    center the same way, which is a systematic bias in the exported data rather
    than noise that averages out.

    Shape-agnostic on purpose. Rotational symmetry would be the obvious thing
    to look for and is the wrong one: a pentagon has no half-turn symmetry, nor
    does a triangle, and both are ordinary marker shapes. Center of ink is also
    what "the position of a marker" already means everywhere else here, so the
    example is centered by the same rule the centroid method reports by.

    The drift is capped so the window cannot walk off to a neighbor, and a
    window with no ink in it keeps the center it was given.
    """
    if max_drift is None:
        max_drift = half
    h, w = mask.shape
    x0, y0 = float(cx), float(cy)
    x, y = x0, y0
    for _ in range(_CENTERING_STEPS):
        c0 = max(1, mround_int(x) - half)
        c1 = min(w, mround_int(x) + half)
        r0 = max(1, mround_int(y) - half)
        r1 = min(h, mround_int(y) + half)
        sub = mask[r0 - 1:r1, c0 - 1:c1]
        if not sub.any():
            return x0, y0
        rr, cc = np.nonzero(sub)
        nx = c0 + cc.mean()
        ny = r0 + rr.mean()
        if np.hypot(nx - x, ny - y) < _CENTERING_TOL_PX:
            x, y = nx, ny
            break
        x, y = nx, ny
    if np.hypot(x - x0, y - y0) > max_drift:
        return x0, y0
    return x, y


def _user_template_box(rect, h, w):
    """Turn a user-drawn ``[xmin, xmax, ymin, ymax]`` into an odd, centered box.

    Squared off around the rectangle's own center and half-extent, because a
    correlation template has one radius, not four: a hastily dragged rectangle
    is rarely square, and cropping it verbatim would bias every match toward
    whichever axis was drawn short.
    """
    r = np.ravel(np.asarray(rect, dtype=float))
    if r.size != 4 or not np.isfinite(r).all():
        raise ValueError(
            "The marker example region needs four numbers: left, right, top and bottom."
        )
    cx = mround_int((r[0] + r[1]) / 2)
    cy = mround_int((r[2] + r[3]) / 2)
    half = int(np.ceil(max(r[1] - r[0], r[3] - r[2]) / 2))
    return _odd_box(cx, cy, max(half, 2), h, w)


def _shrink_to_marker(mask, ry0, ry1, rx0, rx1):
    """Shrink a user-drawn box onto the ink of the one marker inside it.

    Returns ``(cx, cy, half)``: the marker's center and half-extent in image
    pixels, with :data:`_TEMPLATE_CONTEXT_PX` of background kept around it (the
    same context the auto-cropped seed keeps) and never larger than the box that
    was drawn.

    The rectangle a user drags is a pointing gesture, not a measurement. It
    says which marker; how much blank page came with it is arbitrary, and two
    people pointing at the same marker must get the same answer. Everything the
    template method derives from the box afterwards is a length on the marker
    (the non-maximum-suppression radius, the re-centering window, the gate
    window, which placements sit near enough to the image edge to be searchable
    at all), so it is measured here from the marker's own ink instead.

    Without this the whole detection tracks the rectangle. On a Nyquist plot
    whose markers sit 35-40 px apart, drawing a correct example three times too
    generously grows the suppression radius from 17 px to 51 px, and nine
    well-separated markers are then suppressed by their neighbors: 27
    detections down to 18, from adding nothing but white space.

    Only ink connected to the ink nearest the box center counts, so a
    neighboring marker a generous rectangle happens to include cannot inflate
    the answer. Where the markers are joined by a connecting line of their own
    color that component escapes the box, its bounding box is the box, and the
    drawn size stands, which is the best answer available.
    """
    sub = mask[ry0 - 1:ry1, rx0 - 1:rx1]
    drawn_half = max(ry1 - ry0 + 1, rx1 - rx0 + 1) // 2
    cx = (rx0 + rx1) / 2.0
    cy = (ry0 + ry1) / 2.0
    if not sub.any():
        return cx, cy, drawn_half   # no ink to wrap; the caller reports it

    # The marker pointed at is the one whose ink lies nearest the box center.
    rr, cc = np.nonzero(sub)
    d2 = (rr + ry0 - cy) ** 2 + (cc + rx0 - cx) ** 2
    seed = int(np.argmin(d2))
    labels, _ = connected_components(sub)
    lab = labels[rr[seed], cc[seed]]
    own = labels == lab
    orr, occ = np.nonzero(own)
    half = int(np.ceil(max(orr.max() - orr.min() + 1,
                           occ.max() - occ.min() + 1) / 2)) + _TEMPLATE_CONTEXT_PX
    return (rx0 + (occ.min() + occ.max()) / 2.0,
            ry0 + (orr.min() + orr.max()) / 2.0,
            max(2, min(half, drawn_half)))


def _template_seed_and_match(rgb, mask, roi_px, o, seed_mask=None):
    """Match a marker template over the whole plot. Auto-seeded, or user-drawn.

    Returns ``(centers_px, scores, tsize)``. Both the template and the search
    field are the smooth color-likeness field, **not** the binary mask: NCC's
    own mean/scale normalization makes a smooth field give sharper, more stable
    peaks than thresholding first, and, unlike connected-component centroids,
    touching markers each still get their own peak.

    ``opts['template_px']``, a rectangle the user dragged around one marker,
    replaces the auto-derived seed. The auto seed is a marker-sized connected
    component, and there are figures that have none to offer: markers drawn
    joined by a line of their own color (a hollow-symbol series, say) fuse into
    a single component spanning the whole curve, which is neither marker-sized
    nor marker-shaped, so the search never starts. Pointing at one marker
    sidesteps the whole question of finding an example automatically.
    """
    if seed_mask is None:
        seed_mask = mask
    labels, sizes = connected_components(mask)
    st = _component_stats(labels, sizes, roi_px)
    body_flags = _body_like(sizes, st, roi_px, o)
    sim = _color_similarity(rgb, o["target_color"])
    h, w = sim.shape

    user_rect = o.get("template_px")
    user_seeded = user_rect is not None and np.size(user_rect)
    seed_body = 0     # the auto seed's own pixel count; see the gate below
    if user_seeded:
        ry0, ry1, rx0, rx1 = _user_template_box(user_rect, h, w)
        # Wrap the drawn box onto the marker's ink first, so the mean-shift
        # centering below sees one marker rather than however many a generous
        # rectangle caught. Its window is the centroid of every marker-colored
        # pixel in view, and two markers in view put that centroid between them.
        #
        # Read off `seed_mask`, the color mask without the user's exclusion
        # rectangles. An exclusion says "report no points from here", not "look
        # away from here", and pointing at a legend's key while excluding the
        # legend is the natural way to use both together. For a hollow-symbol
        # series that key is the cleanest example on offer, being the one
        # instance not fused into the connecting line.
        cx, cy, half = _shrink_to_marker(seed_mask, ry0, ry1, rx0, rx1)
        cx, cy = _center_on_marker(seed_mask, cx, cy, half)
        ry0, ry1, rx0, rx1 = _odd_box(mround_int(cx), mround_int(cy), half, h, w)
    else:
        keep = np.flatnonzero(
            (sizes >= o["min_marker_px"]) & (sizes <= o["max_marker_px"])) + 1
        if keep.size == 0:
            return np.zeros((0, 2)), np.zeros((0,)), 0

        thick = np.minimum(st["bb_w"][keep], st["bb_h"][keep])
        elong = np.maximum(st["bb_w"][keep], st["bb_h"][keep]) / np.maximum(thick, 1)
        compact = (thick >= 3) & (elong <= 3)  # a well-formed blob, not a line/tick fragment
        cand = keep[compact]
        if cand.size == 0:
            cand = keep  # nothing looked clean, so fall back rather than fail

        typical = np.median(sizes[cand - 1].astype(float))
        pick = int(np.argmin(np.abs(sizes[cand - 1].astype(float) - typical)))
        seed = cand[pick]

        half = int(np.ceil(max(st["bb_w"][seed], st["bb_h"][seed]) / 2)) + 2  # +2px context
        seed_x = mround_int((st["bb_xmin"][seed] + st["bb_xmax"][seed]) / 2)
        seed_y = mround_int((st["bb_ymin"][seed] + st["bb_ymax"][seed]) / 2)
        ry0, ry1, rx0, rx1 = _odd_box(seed_x, seed_y, half, h, w)
        if body_flags[seed - 1]:
            seed_body = int(sizes[seed - 1])

    template = sim[ry0 - 1:ry1, rx0 - 1:rx1]
    tsize = max(template.shape) if template.size else 0
    if min(template.shape) < 3:
        return np.zeros((0, 2)), np.zeros((0,)), tsize

    img_unit = to_unit(rgb)
    if img_unit.ndim == 2:
        img_unit = np.repeat(img_unit[:, :, None], 3, axis=2)
    target_rgb = np.asarray(o["target_color"], dtype=float).ravel()

    # The gate below asks whether anything marker-shaped is there, not merely
    # how much ink a window holds. Along a solid axes frame there is always
    # some, and an ink count puts a false marker on every inward tick, mixed in
    # with the real ones and sitting exactly on the axis, where real points
    # legitimately sit too.
    marker_mask = np.isin(labels, np.flatnonzero(body_flags) + 1)
    if not marker_mask.any():
        marker_mask = mask   # nothing looked like a body; gate with what there is

    # A fixed accept threshold, deliberately not coupled to the color
    # tolerance: overlap legitimately depresses a true marker's correlation to
    # 0.4-0.5, so a threshold derived from a tight tolerance would reject nearly
    # every marker on the overlapping-marker figures this method exists for.
    # What rejects a false peak is the gate below, not the score, so the bar
    # sits low.
    #
    # One threshold, whether the example was cropped here or drawn by the user.
    # A user-drawn example is matched with its background masked out, so its
    # score measures shape agreement rather than how much blank page the two
    # have in common, and it separates markers from everything else anywhere
    # between 0.30 and 0.55. The first thing a higher bar loses is the marker at
    # each end of a series, which has the connecting line on one side only and
    # so shows less of the example's ink. Rejecting a bare stretch of that line
    # is the coverage gate's job (see `measure` below).
    threshold = 0.30
    min_sep = max(2, mround_int(o["template_min_sep_frac"] * tsize))
    # Which template pixels are the marker, dilated by one so the anti-aliased
    # rim goes with them: it carries as much of the outline's shape as the solid
    # core does. Only for a user-drawn example. An auto-cropped seed is a
    # marker-sized component by construction, with little background in the box
    # to begin with.
    tmask = None
    if user_seeded:
        tmask = dilate3(seed_mask)[ry0 - 1:ry1, rx0 - 1:rx1]
        if not tmask.any():
            raise ValueError(
                "The marker example holds no pixels of the marker color. Draw "
                "it around a marker, or re-pick the color and the tolerance."
            )
    centers_rc, scores, gamma, gamma_hh, gamma_hw = template_match(
        sim, template, roi_px, min_sep, threshold, template_mask=tmask,
        return_map=True)

    # Shape-consistency gate. NCC scores a false match highly on other small
    # dark objects that correlate with a plain round blob: text glyphs, tick
    # marks, frame corners. So a peak is kept only when there is enough
    # marker-colored ink under it, measured against the seed's own.
    #
    # Two masks can answer that, and which one is right depends on the figure.
    # The largest marker-sized body is the sharper test where it applies, since
    # small junk defeats a plain ink count by accumulating: a stub of frame plus
    # the ticks beside and below it reach a marker's worth between them without
    # anything there being marker-shaped. But it assumes the markers survive as
    # marker-sized components, and on a series joined by a connecting line of
    # its own color they do not. The whole series is one component, far too big
    # to be a marker, so no window on the curve has a marker body and the gate
    # would reject every real point.
    #
    # So the body test is used where the population supports it and the plain
    # ink count where it does not, with the seed measured the same way either
    # time, which keeps the comparison self-normalizing.
    body_labels, body_sizes = connected_components(marker_mask)
    ink = mask.astype(np.float64)
    seed_ink = seed_mask.astype(np.float64)

    def window(r_center, c_center):
        r0 = max(1, int(r_center) - half)
        r1 = min(h, int(r_center) + half)
        c0 = max(1, int(c_center) - half)
        c1 = min(w, int(c_center) + half)
        return slice(r0 - 1, r1), slice(c0 - 1, c1)

    def biggest_body(r_center, c_center):
        """Pixel count of the largest marker body in a template-sized window."""
        rr, cc = window(r_center, c_center)
        present = np.unique(body_labels[rr, cc])
        present = present[present > 0]
        return int(body_sizes[present - 1].max()) if present.size else 0

    def coverage(r_center, c_center):
        """Fraction of a template-sized window that is marker-colored."""
        rr, cc = window(r_center, c_center)
        return float(ink[rr, cc].mean())

    def seed_coverage(r_center, c_center):
        """The same, but off the mask the example itself was read from.

        The example may sit inside an exclusion rectangle, as it does when the
        legend's key is pointed at and the legend excluded. `coverage` would
        then measure this gate's reference bar over a blanked window and return
        zero, which switches the gate off and lets non-markers through.
        """
        rr, cc = window(r_center, c_center)
        return float(seed_ink[rr, cc].mean())

    seed_r = (ry0 + ry1) // 2
    seed_c = (rx0 + rx1) // 2
    # Which test applies follows from where the template came from.
    #
    # An auto-cropped seed comes with a low accept threshold, so the score has
    # let a lot through and the body test carries the rejection. It can afford
    # to: the seed was chosen because it is a marker-sized component, so the
    # population it is measured against is its own.
    #
    # A user-drawn example is the other way round. It clears a much higher score
    # (see the threshold above), which is the shape test, and all the gate still
    # owes is whether the marker's color is actually there, which is coverage.
    # It cannot use the body test honestly either: the example may be a marker
    # that test rejects (a series joined by a line of its own color is one
    # component, far too big) or one it accepts while rejecting all the data
    # (that same figure's legend key, which is its own small component).
    user_gate = bool(user_seeded)
    measure = coverage if user_gate else biggest_body
    # Measured on the seed's own body where that is known, rather than on
    # whatever the largest body near it happens to be. The two agree on a figure
    # whose markers stand apart and not at all on one whose markers do not: crop
    # the seed from a lone marker beside a crowd and its window reaches into the
    # crowd, so the bar comes out at the crowd's pixel count and every ordinary
    # marker falls short of it. A hysteresis loop drawn with symbols is exactly
    # that arrangement, sparse where it saturates and one fused run of rings
    # through the middle.
    #
    # The window measure stands in where the seed is not a body itself, which it
    # need not be, the mask being built over a padded ROI: a raw pixel count and
    # a marker_mask body count are not comparable then.
    seed_measure = seed_coverage if user_gate else biggest_body
    seed_amount = float(seed_body) if seed_body else seed_measure(seed_r, seed_c)

    if centers_rc.shape[0] and seed_amount > 0:
        keep_peak = np.array([
            measure(centers_rc[k, 0], centers_rc[k, 1]) >= 0.4 * seed_amount
            for k in range(centers_rc.shape[0])
        ], dtype=bool)
        centers_rc = centers_rc[keep_peak, :]
        scores = scores[keep_peak]

    # Re-centering. NCC is best at detection, but the raw correlation-peak pixel
    # is only as precise as the search grid, a whole pixel, and carries the seed
    # template's own centering error into every point. So every peak is
    # re-centered on the marker's ink.
    #
    # By weighted centroid, not by fitting a circle to the outline. A fitted
    # center is an accumulator cell and lands on a whole pixel, while the
    # centroid reads the anti-aliased rim: measured against markers drawn at
    # known sub-pixel centers that is 0.011 px against 0.43 px on filled discs,
    # and 3.6 px on pentagons, where a circle fit sits between the inradius and
    # the circumradius and is pulled toward the flat edge.
    if centers_rc.shape[0]:
        circ_c = np.zeros((0, 2))
        circ_sup = np.zeros((0,))
        try:
            # The raw color mask, not the body-filtered one. The union step
            # exists for rings piled up so deep that they fuse into one
            # over-reaching component, which is exactly the component the body
            # filter throws out, so filtering first would hide the markers it is
            # there to recover.
            circ_c, circ_sup, _ = detect_circles(mask, roi_px, None)
        except Exception:
            pass
        refine_half = max(2, mround_int(1.3 * half))
        # The window has to hold a whole marker with background around it. Any
        # narrower and it sits entirely inside the ink, the template bounding
        # one marker: every pixel is foreground, the centroid is the window's
        # own center, and re-centering returns the integer correlation peak
        # unchanged, silently, the arithmetic being perfectly well defined.
        #
        # A window that generous can reach a neighboring marker, so the
        # centroid is taken over the connected body under the peak rather than
        # over everything in view. That is also why markers with no body of
        # their own get a branch of their own.
        merged_limit = 2.0 * seed_amount if seed_amount > 0 else np.inf
        fused = np.zeros(centers_rc.shape[0], dtype=bool)
        # An isolated marker measures the template's centering for free: the
        # difference between where its peak went and where its ink actually is.
        # See below.
        settled = []

        for k in range(centers_rc.shape[0]):
            pri, pci = int(centers_rc[k, 0]), int(centers_rc[k, 1])
            lab_k = _body_under_peak(body_labels, pri, pci, refine_half, h, w)
            isolated = lab_k > 0 and float(body_sizes[lab_k - 1]) <= merged_limit
            rh = refine_half
            wr0, wr1 = max(1, pri - rh), min(h, pri + rh)
            wc0, wc1 = max(1, pci - rh), min(w, pci + rh)
            sl = (slice(wr0 - 1, wr1), slice(wc0 - 1, wc1))
            if not isolated:
                # Fused with something else. A series strung on a connecting
                # line of its own color is one component spanning the plot, so
                # there is no body to average, and no window holds the marker
                # without holding a stretch of line too. The template still
                # knows where the marker is, so read its correlation peak
                # between pixels and correct the constant afterwards.
                #
                # A window centroid scatters five times worse here (0.25 px
                # against 0.056 px over one figure's 43 pentagons), because a
                # window big enough to hold the marker also holds the line, and
                # what the line contributes depends on where the window sits.
                dx, dy = _subpixel_peak(gamma, gamma_hh, gamma_hw, pri, pci)
                centers_rc[k, 0] = pri + dy
                centers_rc[k, 1] = pci + dx
                fused[k] = True
                continue
            sub = body_labels[sl] == lab_k
            if not sub.any():
                continue
            weight = _subpixel_weight(img_unit, sub, sl, target_rgb)
            rr, cc = np.mgrid[wr0:wr1 + 1, wc0:wc1 + 1]
            tot = weight.sum()
            centers_rc[k, 0] = float((rr * weight).sum() / tot)
            centers_rc[k, 1] = float((cc * weight).sum() / tot)
            # Measured against the sub-pixel peak rather than the pixel it
            # landed on. Quantization is 0.29 px RMS, and carrying it into a
            # sample of four or five markers would swamp the constant those
            # samples are there to estimate.
            sdx, sdy = _subpixel_peak(gamma, gamma_hh, gamma_hw, pri, pci)
            settled.append((centers_rc[k, 1] - pci - sdx,
                            centers_rc[k, 0] - pri - sdy))

        # What is left in those peaks is the template's own centering, the same
        # in all of them. Only the fused ones need it taken out; the rest were
        # placed by their own ink and never saw the template.
        #
        # A marker standing on its own measures that constant directly, as its
        # centroid minus its own peak, with the median over them for robustness.
        # Using those keeps a mixed figure's two branches on the same footing,
        # so the export has no step between the markers that had a body and the
        # markers that did not.
        if fused.any():
            if len(settled) >= _ANCHOR_MIN_POINTS:
                s = np.asarray(settled, dtype=float)
                adx, ady = float(np.median(s[:, 0])), float(np.median(s[:, 1]))
            else:
                adx, ady = _population_anchor(mask, centers_rc[fused, :], half)
            centers_rc[fused, 0] += ady
            centers_rc[fused, 1] += adx

        # Re-centering can pull two nearby peaks onto the same spot.
        # Deduplicate, keeping the higher-scoring peak.
        keep_pk = np.ones(centers_rc.shape[0], dtype=bool)
        for k in range(1, centers_rc.shape[0]):  # scores are sorted descending
            d2 = np.sum((centers_rc[:k, :] - centers_rc[k, :]) ** 2, axis=1)
            if np.any(keep_pk[:k] & (d2 < min_sep ** 2)):
                keep_pk[k] = False
        centers_rc = centers_rc[keep_pk, :]
        scores = scores[keep_pk]

        # Union step: for a demonstrably round population, also add circle
        # centers NCC missed entirely. This is the one job a Hough vote does
        # better than correlation, and the reason detect_circles is still here.
        # Where rings overlap heavily a mostly-hidden one scores below any
        # usable NCC threshold while the arc still on show votes for its center.
        # On a loop of hollow rings piled up through the coercive region, NCC
        # alone finds 55 of 65.
        #
        # A vote says a marker is there; it never says where. Anything NCC found
        # keeps its own weighted centroid, some forty times finer than an
        # accumulator cell. Only the markers NCC never saw come in this way, at
        # whole-pixel precision, which beats not being reported at all.
        #
        # Roundness is read off the circle detector's own contour support, which
        # separates cleanly: 0.98 on those rings against well below 0.5 on
        # square or triangular markers.
        if circ_c.shape[0] and float(np.median(circ_sup)) >= _UNION_ROUND_MIN:
            for j in range(circ_c.shape[0]):
                if circ_sup[j] < _UNION_SUPPORT_MIN:
                    continue
                cand_rc = np.array([circ_c[j, 1], circ_c[j, 0]])
                if centers_rc.shape[0] and np.any(
                    np.sum((centers_rc - cand_rc) ** 2, axis=1) < min_sep ** 2
                ):
                    continue
                if measure(mround(cand_rc[0]), mround(cand_rc[1])) >= 0.4 * seed_amount:
                    centers_rc = np.vstack([centers_rc, cand_rc])
                    scores = np.append(scores, np.nan)  # circle-added, no NCC score

    if centers_rc.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0,)), tsize
    centers_px = np.column_stack([centers_rc[:, 1], centers_rc[:, 0]])  # [row col] -> [x y]
    return centers_px, scores, tsize


def detect_markers(rgb, calibration, opts=None):
    """Return ``(xy_data, info)``: Nx2 marker centers in data units, plus diagnostics."""
    o = _apply_defaults(opts)
    map_x, map_y, _, _ = calibration_maps(calibration)
    method = str(o["method"]).lower()

    roi_px = plot_roi(rgb, calibration, max(0.08, o["roi_margin_frac"]))

    # Crop the mask to a slightly padded region rather than to roi_px itself. A
    # real marker sitting on an axis, an initial point at y = 0 say, can
    # straddle the ROI boundary, and a hard crop zeroes part of its pixels,
    # shrinking its component below min_marker_px and dropping the point
    # silently. The padding only affects which pixels the mask and components
    # see; every near-edge check below still measures against the true
    # roi_px.
    img_h, img_w = np.asarray(rgb).shape[:2]
    roi_mask_px = [
        max(1, roi_px[0] - _MASK_PAD), min(img_w, roi_px[1] + _MASK_PAD),
        max(1, roi_px[2] - _MASK_PAD), min(img_h, roi_px[3] + _MASK_PAD),
    ]
    target = np.asarray(o["target_color"], dtype=float).ravel()
    mask = color_mask(rgb, target, o["tolerance"], roi_mask_px, o["exclude_px"])

    if float(target.max() - target.min()) <= _CHROMA_MAX:
        # Target is achromatic. A second, differently-colored curve crossing
        # the markers (e.g. a red fit line) can have pixels dark enough to pass
        # a loose tolerance on overall RGB distance even though they are visibly
        # colorful. Only engages for an achromatic target.
        mask = _reject_chromatic_components(rgb, mask)

    if not np.any(mask):
        raise ValueError(
            "No pixels matched the marker color. Adjust the tolerance or "
            "re-pick the color."
        )

    # --- template (Lewis NCC) -------------------------------------------
    # "auto" means template, and so does a saved project asking for "circle",
    # a method for round markers that overlap: keeping those apart is what the
    # template method does, and centroid is the one that merges them.
    if method in ("template", "auto", "circle"):
        # The same mask without the user's exclusions, for reading the marker
        # example only. An exclusion means "report no points from here", and an
        # example drawn inside one still has to be readable: pointing at a
        # legend's key while excluding the legend is the usual way to digitize a
        # joined-up series. Detections are still filtered by the exclusions,
        # through `mask` and `_in_exclude` below.
        seed_mask = mask
        if o["exclude_px"] is not None and np.size(o["exclude_px"]):
            seed_mask = color_mask(rgb, target, o["tolerance"], roi_mask_px, None)
            if float(target.max() - target.min()) <= _CHROMA_MAX:
                seed_mask = _reject_chromatic_components(rgb, seed_mask)
        centers_px, scores, tsize = _template_seed_and_match(
            rgb, mask, roi_px, o, seed_mask)
        keep = ~_in_exclude(centers_px, o["exclude_px"])
        centers_px = centers_px[keep, :]
        scores = scores[keep]
        if centers_px.shape[0] == 0:
            raise ValueError(
                "Template matching found no confident matches. Re-pick the "
                "color, adjust the tolerance, or drag a marker example "
                "rectangle around one marker so the match has a pattern to "
                "look for."
                if o.get("template_px") is None else
                "Template matching found no confident matches. Check that the "
                "marker example rectangle holds one whole marker, and that the "
                "color and tolerance select that marker's pixels."
            )
        xy_data, order_out = _order(map_x, map_y, centers_px, o["curve_mode"], o["first_point"])
        info = {
            "method": "template",
            "roi_px": roi_px,
            "centers_px": centers_px[order_out, :],
            "scores": scores[order_out],
            "template_size": tsize,
            "template_user": o.get("template_px") is not None,
        }
        return xy_data, info

    # --- connected-component centroids -----------------------------------
    labels, sizes = connected_components(mask)
    st = _component_stats(labels, sizes, roi_px)
    # Same reach test as the template path. Without it the axes frame is kept
    # whenever it falls inside the size range, which it does as soon as an
    # exclusion rectangle or a crossing curve has cut a piece off it, and the
    # whole frame is reported as one marker at its own centroid.
    keep = np.flatnonzero(_body_like(sizes, st, roi_px, o)) + 1
    if keep.size == 0:
        raise ValueError(
            "No marker-sized components found. Adjust the tolerance."
        )

    sz_keep = sizes[keep - 1]
    centroids = np.column_stack([st["sum_c"][keep] / sz_keep, st["sum_r"][keep] / sz_keep])

    # Drop thin elongated blobs (axis-line fragments between crossing markers).
    thick = np.minimum(st["bb_w"][keep], st["bb_h"][keep])
    elong = np.maximum(st["bb_w"][keep], st["bb_h"][keep]) / np.maximum(thick, 1)
    compact = (thick >= 6) | (elong <= 4)
    centroids = centroids[compact, :]
    keep = keep[compact]

    # Drop blobs hugging the plot border that also look like tick marks. A
    # fixed pixel margin cannot tell an inward tick from genuine near-axis data:
    # curves routinely start or end at an axis limit, so real markers can
    # legitimately sit against the frame. Ticks are reliably smaller than the
    # bulk of real markers even after the filters above, being bare line
    # fragments rather than filled bodies, so a near-edge blob is only dropped
    # when it is also markedly smaller than the population's median.
    e = o["edge_exclusion_px"]
    near_edge = (
        (centroids[:, 0] <= roi_px[0] + e) | (centroids[:, 0] >= roi_px[1] - e)
        | (centroids[:, 1] <= roi_px[2] + e) | (centroids[:, 1] >= roi_px[3] - e)
    )
    typical_size = np.median(sizes[keep - 1])
    looks_like_tick = sizes[keep - 1] < 0.6 * typical_size
    drop = near_edge & looks_like_tick
    centroids = centroids[~drop, :]
    keep = keep[~drop]

    keep_x = ~_in_exclude(centroids, o["exclude_px"])
    centroids = centroids[keep_x, :]
    keep = keep[keep_x]
    if keep.size == 0:
        raise ValueError(
            "No marker-sized components found away from the plot border."
        )

    xy_data, order_out = _order(map_x, map_y, centroids, o["curve_mode"], o["first_point"])
    info = {
        "method": "centroid",
        "roi_px": roi_px,
        "centroids_px": centroids[order_out, :],
        "component_sizes": sizes[keep[order_out] - 1],
    }
    return xy_data, info
