"""Which branches continue through a crossing, and which junctions are one crossing.

The branch that best preserves the incoming direction is the continuation,
which is the good-continuation principle of contour linking.

  [1] Parent & Zucker, "Trace inference, curvature consistency, and curve
      detection", *IEEE TPAMI* 11(8):823-839, 1989.

Thinning reduces a crossing to a single four-way node only when the two strokes
meet close to square. At a shallower angle their ink fuses over a stretch of
about ``stroke_width / sin(angle)`` before the centerlines meet, and the medial
axis of that fused diamond is a short bar rather than a point: the crossing
arrives as TWO three-way nodes joined by a stub.

Deciding that by a fixed multiple of the stroke width is a length answer to a
geometric question, and it fails from both sides. A shallow crossing splits by
more than the bound and is left as two nodes, each with its stub duplicated to
repair parity; the straight-through pairing then sees two identical stub
directions, breaks the tie on segment index, and returns two branches
exchanged. Raising the bound is no better: two genuinely distinct crossings can
sit a few pixels apart, and contracting between them builds one node out of two
real crossings.

So the length bound stays, but only to say whether there is a crossing here to
decide at all rather than to decide it. A stub is the medial axis of the fused
diamond and runs about w/sin(angle), reaching eight stroke widths only once the
crossing is down to about 7 degrees; past that the segment is curve, not a stub.
Between two stroke widths and eight, the range where the shallow crossings
live, the geometry has to make the case, in
the manner of the ambiguous region of Noris et al. [1]: the four branches are
read on a circle enclosing the whole fused region, half the stub either side
plus a stroke width for the ink, so that none of them is measured where the two
strokes have run together and the centerline is neither one's.

They are then paired by continuity, scored by cocircularity [2]: two
ends continue through each other when their tangents and the chord joining them
are collinear, so the cost is how far the connection departs from a circular
arc. Measured on that raster the best pairing costs 0-30 degrees at all seven
crossings and the runner-up 80-161, so the decision is not close. The gap
between them is reported as ``margin`` and is the honest confidence measure: it
collapses where strokes run tangentially instead of crossing, which is the case
this stage must NOT try to answer. A loop drawn with its initial curve is that
case, and it is settled by the declared curve mode rather than here.

Deliberately not done: a frame field [3] resolves such junctions more robustly
still and is the right answer for noisy or hand-drawn input, but it is a
variational solve over every stroke pixel. Printed plot strokes are clean and of
constant width, which is what makes a local treatment sufficient here.

[1] Noris et al., Topology-driven vectorization of clean line drawings,
    ACM TOG 32(1):4, 2013, section 4.3.2.
[2] Parent and Zucker, Trace inference, curvature consistency, and curve
    detection, IEEE TPAMI 11(8):823-839, 1989.
[3] Bessmeltsev and Solomon, Vectorization of line drawings via polyvector
    fields, ACM TOG 38(1):9, 2019.
"""

import math

import numpy as np

__all__ = ["is_split_crossing", "through_pairing", "REJECT_DEG", "MAX_RADIUS_W"]

# How far a connection may depart from a circular arc and still be read as one
# stroke passing through. Noris et al. cross-validated the equivalent bound on
# 2000 hand-labeled candidates and put it at 50 degrees. The crossings measured
# here cost 30 or less and their runners-up 80 or more, so the exact value is
# not critical; what it buys is keeping a cusp from being read as a crossing.
REJECT_DEG = 50.0

# The disc may not grow past this many stroke widths. Two strokes crossing at an
# angle t separate by one stroke width after roughly w / (2 sin(t/2)), so eight
# covers crossings down to about 7 degrees. Below that the strokes are running
# tangentially rather than crossing and no pairing of them is meaningful, so
# reaching the cap is a diagnosis and not a failure.
MAX_RADIUS_W = 8.0


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-12:
        return None
    return np.asarray(v, dtype=float) / n


def _oriented(pts, at_end):
    """The segment's points ordered so index 0 is the end at the junction."""
    p = np.asarray(pts, dtype=float)
    return p[::-1] if at_end == 2 else p


def segment_exit(pts, at_end, center, radius, span):
    """Where a segment leaves the disc, and which way it is heading there.

    Returns ``(point, direction)`` with the direction pointing outward, or
    ``None`` when the segment never gets out. Never getting out is the useful
    answer, not a failure: it means the disc has swallowed whatever lies on the
    far side, so that node belongs to this crossing too.
    """
    q = _oriented(pts, at_end)
    out = np.flatnonzero(np.hypot(*(q - np.asarray(center, dtype=float)).T) >= radius)
    if out.size == 0:
        return None
    k = int(out[0])
    j = k
    traveled = 0.0
    while j + 1 < q.shape[0] and traveled < span:
        traveled += float(np.hypot(*(q[j + 1] - q[j])))
        j += 1
    direction = _unit(q[j] - q[k])
    if direction is None:
        # The arm outside the disc is a single pixel; fall back to the radius,
        # which is the only direction information left and is right to first
        # order for a stroke leaving a disc it is roughly normal to.
        direction = _unit(q[k] - np.asarray(center, dtype=float))
        if direction is None:
            return None
    return q[k], direction


def cocircular_cost(p_i, t_i, p_j, t_j):
    """Departure from a circular arc joining two outward-pointing ends, in degrees.

    Both tangents point away from the crossing, so the connection runs inward at
    ``p_i`` and outward at ``p_j``. It is a circular arc exactly when the chord
    makes the same angle with each, and a straight line when that angle is zero;
    the cost is the total turning either way. Using the chord and not only the
    two directions is what stops two strokes running side by side from scoring
    as well as two that genuinely cross.
    """
    chord = _unit(np.asarray(p_j, dtype=float) - np.asarray(p_i, dtype=float))
    if chord is None:
        return math.degrees(math.acos(float(np.clip(-(t_i @ t_j), -1.0, 1.0))))
    a = math.degrees(math.acos(float(np.clip(-(t_i @ chord), -1.0, 1.0))))
    b = math.degrees(math.acos(float(np.clip(chord @ t_j, -1.0, 1.0))))
    return a + b


def _pairings_even(idx):
    if not idx:
        yield []
        return
    a = idx[0]
    for k in range(1, len(idx)):
        rest = idx[1:k] + idx[k + 1:]
        for tail in _pairings_even(rest):
            yield [(a, idx[k])] + tail


def _pairings(m):
    """Every way of pairing ``m`` ends, leaving one over when ``m`` is odd."""
    idx = list(range(m))
    if m % 2 == 0:
        for pairs in _pairings_even(idx):
            yield pairs, None
    else:
        for spare in idx:
            for pairs in _pairings_even([i for i in idx if i != spare]):
                yield pairs, spare


def best_pairing(ends):
    """Cheapest way to pair a crossing's ends: ``(pairs, spare, cost, margin)``.

    ``ends`` is a list of ``(point, outward_direction)``. ``margin`` is how much
    more the runner-up costs, and it is the number to look at before trusting
    the answer: a crossing separates its two candidate pairings by tens of
    degrees, a tangential merge by almost nothing.
    """
    if len(ends) < 2:
        return None, None, math.inf, 0.0
    scored = []
    for pairs, spare in _pairings(len(ends)):
        cost = sum(cocircular_cost(ends[a][0], ends[a][1],
                                   ends[b][0], ends[b][1]) for a, b in pairs)
        scored.append((cost, pairs, spare))
    scored.sort(key=lambda z: z[0])
    cost, pairs, spare = scored[0]
    margin = (scored[1][0] - cost) if len(scored) > 1 else math.inf
    return pairs, spare, cost, margin


def is_split_crossing(arms_1, arms_2, stub_len, stroke_px, min_margin=20.0):
    """Are two three-way junctions one crossing that thinning split in two?

    ``arms_1`` and ``arms_2`` are the branches at each junction OTHER than the
    stub joining them, as ``(pts, at_end, node_xy)``. Returns
    ``(verdict, cost, margin)``.

    The question is asked of the four outer branches and not of the stub: do
    they continue through each other? Their tangents are read on a circle that
    encloses the whole fused region (the stub plus a stroke width either
    side), so none of them is measured inside the ink where the two strokes have
    run together and the centerline is not either stroke's.

    Two conditions have to hold. The cheapest pairing must join each branch on
    one junction to a branch on the other, because a pairing that joins the two
    branches of the SAME junction is two strokes turning back, which is what a
    cusp or a loop tip looks like and must not be contracted. And it must win by
    ``min_margin``, since a crossing settles its pairing by tens of degrees
    while strokes merely running together settle nothing.

    That second test is what a length bound cannot do. Contracting on length
    alone joins whatever happens to be close, and on a 192 px figure-eight
    raster it reached across a loop tip and cost the trace half the figure.
    """
    if len(arms_1) != 2 or len(arms_2) != 2:
        return False, math.inf, 0.0
    # A stub is short by construction: it is the medial axis of the diamond
    # where two strokes fuse, so it runs about w/sin(angle) and reaches 8w only
    # once the crossing is down to about 7 degrees, which is the same bound the
    # ambiguous disc is capped at and for the same reason. Beyond that the
    # segment is not a stub but curve, and judging it on the four branches
    # around it is meaningless: on a 192 px figure-eight raster the two
    # junctions either side of the crossing are joined the long way round by a
    # 339 px segment, the whole loop, and every branch off it is then
    # "short", which scored a perfect 0.0 and contracted the figure into one
    # lobe. The length is not what decides a crossing, but it is what says
    # whether there is a crossing here to decide.
    if float(stub_len) > MAX_RADIUS_W * stroke_px:
        return False, math.inf, 0.0
    node_1 = np.asarray(arms_1[0][2], dtype=float)
    node_2 = np.asarray(arms_2[0][2], dtype=float)
    center = 0.5 * (node_1 + node_2)
    # Big enough to clear the fused diamond: half the stub either side of the
    # center, plus a stroke width for the ink itself.
    radius = 0.5 * float(stub_len) + 2.0 * stroke_px
    ends = []
    for pts, at_end, _ in list(arms_1) + list(arms_2):
        x = segment_exit(pts, at_end, center, radius, 2.0 * stroke_px)
        if x is None:
            # The branch ends before it gets out of the disc, which happens
            # where crossings crowd and one branch is itself a short hop to the
            # next junction. Its whole length is then the best direction there
            # is, and refusing to judge on it leaves the crossing split. A
            # bound loose enough for the shallow crossings would otherwise skip
            # the square ones of a 3:2 Lissajous raster.
            q = _oriented(pts, at_end)
            direction = _unit(q[-1] - q[0])
            if direction is None:
                return False, math.inf, 0.0
            x = (q[-1], direction)
        ends.append(x)
    pairs, _spare, cost, margin = best_pairing(ends)
    if pairs is None:
        return False, math.inf, 0.0
    # ends 0,1 belong to junction 1 and ends 2,3 to junction 2, so a genuine
    # crossing pairs one of each and never {0,1} with {2,3}.
    crossed = all((a < 2) != (b < 2) for a, b in pairs)
    ok = crossed and cost <= 2.0 * REJECT_DEG and margin >= min_margin
    return ok, cost, margin


# How far past the junction a branch is read before it is fitted, in stroke
# widths: where the strokes have just separated the centerline is still on its
# way from the shared one to its own.
_FIT_SKIP_W = 1.5
# How much branch to fit: this many stroke widths plus each of these multiples of
# the stub. A short stretch is straight enough for a cubic but the two strokes
# have barely parted along it, and a long one is the reverse, so the fit is made
# at each and the most decisive one is taken.
_FIT_SPAN_W = 6.0
_FIT_SPANS = (0.0, 0.5, 1.0, 2.0)
# Half the window the branches are averaged over first. A skeleton is a
# staircase a third of a pixel off the line it follows, which is as much as the
# two pairings differ by.
_FIT_SMOOTH = 4
# How much better the fit of one pairing must be, as a ratio of residuals. At 1
# the better fit always wins: the pairing the caller falls back on otherwise is
# arbitrary, and so never the better guess.
_FIT_RATIO = 1.0


def _moving_average(p, half):
    """Centered moving average of a polyline, shrinking at its ends."""
    n = p.shape[0]
    c = np.vstack([np.zeros((1, p.shape[1])), np.cumsum(p, axis=0)])
    i = np.arange(n)
    h = np.minimum(np.minimum(i, n - 1 - i), half)
    return (c[i + h + 1] - c[i - h]) / (2 * h + 1)[:, None]


def _fit_points(pts, center, axis, skip, span):
    """The stretch of a branch to fit, in the frame of the stub.

    ``pts`` runs away from the junction. Returns the ``(u, v)`` coordinates
    along and across ``axis``, stopping where the branch stops advancing along
    it: past there it is not a function of ``u`` and no longer says how it runs
    through the junction.
    """
    p = _moving_average(np.asarray(pts, dtype=float), _FIT_SMOOTH)
    if p.shape[0] < 2:
        return None
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    rel = p - np.asarray(center, dtype=float)
    u = rel @ axis
    v = rel @ np.array([-axis[1], axis[0]])
    take = (s >= skip) & (s <= skip + span)
    if np.count_nonzero(take) < 4:
        return None
    u, v = u[take], v[take]
    sign = 1.0 if u[-1] >= u[0] else -1.0
    adv = np.maximum.accumulate(sign * u)
    back = np.flatnonzero(sign * u < adv - 1.0)
    if back.size:
        u, v = u[:back[0]], v[:back[0]]
    return (u, v) if u.size >= 4 else None


def _cubic_residual(a, b, scale):
    """Summed squared residual of one cubic through two branches, and the count."""
    u = np.concatenate([a[0], b[0]]) / scale
    v = np.concatenate([a[1], b[1]])
    m = np.column_stack([np.ones_like(u), u, u * u, u * u * u])
    coef = np.linalg.lstsq(m, v, rcond=None)[0]
    r = v - m @ coef
    return float(r @ r), u.size


def through_pairing(arms_1, arms_2, node_1, node_2, stub_len, stroke_px):
    """Which branch continues which, across a stub both strokes share.

    ``arms_1`` and ``arms_2`` hold the two branches at each end of the stub,
    each a polyline running away from its junction. Returns 0 when ``arms_1[0]``
    continues as ``arms_2[0]``, 1 when it continues as ``arms_2[1]``, and
    ``None`` when the branches do not settle it.

    Where strokes cross at a shallow angle, the directions of the four branches
    cannot tell a crossing from two strokes that touch and part: near an
    extremum every branch turns the same way, and the total turning is the same
    whichever way they are paired. What differs is where the turning happens.
    The branches of one stroke lie on one smooth arc, and two branches of
    different strokes have a kink between them, so each pairing is fitted with
    a cubic per stroke and the one that fits is the answer.
    """
    p1 = np.asarray(node_1, dtype=float)
    p2 = np.asarray(node_2, dtype=float)
    axis = _unit(p2 - p1)
    if axis is None or len(arms_1) != 2 or len(arms_2) != 2:
        return None
    center = 0.5 * (p1 + p2)
    skip = _FIT_SKIP_W * stroke_px
    best, way = _FIT_RATIO, None
    for mult in _FIT_SPANS:
        span = mult * float(stub_len) + _FIT_SPAN_W * stroke_px
        fitted = [_fit_points(p, center, axis, skip, span)
                  for p in list(arms_1) + list(arms_2)]
        if any(q is None for q in fitted):
            continue
        scale = 0.5 * float(stub_len) + skip + span
        cost = []
        for pairs in (((0, 2), (1, 3)), ((0, 3), (1, 2))):
            total, count = 0.0, 0
            for i, j in pairs:
                r, n = _cubic_residual(fitted[i], fitted[j], scale)
                total += r
                count += n
            # A floor of a twentieth of a pixel: below it both fit as well as a
            # skeleton can be fitted, and the ratio between them is noise.
            cost.append(math.hypot(math.sqrt(total / count), 0.05))
        ratio = max(cost) / min(cost)
        if ratio >= best:
            best, way = ratio, (0 if cost[0] < cost[1] else 1)
    return way
