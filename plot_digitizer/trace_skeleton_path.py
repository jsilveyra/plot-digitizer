"""Ordered polyline through a curve skeleton.

Turns a 1-px skeleton into ONE ordered ``[x, y]`` polyline, handling the
structures real plot curves produce:

  - plain closed loop / open curve (no junctions)  -> direct walk
  - short spurs from noise                          -> pruned
  - tails (two branches merged near a tip)          -> spliced back as
    out-and-back excursions
  - X-crossings / pinches                           -> resolved by pairing
    segment ends by direction (straight-through), then longest closed cycle

The ordering is an Eulerian traversal of the segment graph. A skeleton graph
rarely has the degree parity one requires, so the shortest segments joining
odd-degree nodes are duplicated first: the route inspection repair.

  [1] Kato & Yasuhara, "Recovery of drawing order from single-stroke
      handwriting images", *IEEE TPAMI* 22(9):938-949, 2000.
  [2] Edmonds & Johnson, "Matching, Euler tours and the Chinese postman",
      *Math. Programming* 5(1):88-124, 1973.

Fidelity notes (these are what make the port match the oracle, not just resemble
it):

* Skeleton pixels are enumerated in **column-major** order and node ids assigned
  in that order, exactly like MATLAB's ``find(skel)``.
* Node-cluster labels come from :func:`connected_components`, whose numbering is
  matched to MATLAB (ascending min column-major index).
* Every loop iterates in the same order as MATLAB and every ``min``/``max`` tie
  resolves to the first index, so the *raw* traced ordering matches, not only
  the final geometry.

Internal index conventions:
  - per-pixel arrays (``pos``, ``nbr``, ``deg``, ``nodeOf``) are 0-based, length
    ``n``; ``nbr`` uses ``-1`` for "no neighbor".
  - the segment graph (``SEGS``, ``active``, ``partner``, node labels) is
    **1-based with a dummy slot 0**, mirroring MATLAB so the ``0 = none``
    sentinel logic (open ends, missing partners) ports verbatim.
"""

import copy

import numpy as np

from .connected_components import connected_components
from .junction_pairing import MAX_RADIUS_W, is_split_crossing, through_pairing

_OFFS = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]])

# Rejoining a split-off piece at a cusp walks the bit past the join twice. That
# stub is the fused tip, a fraction of the arm it hangs off; anything comparable
# in size to the arm is not a tip and is left alone. See _absorb_leftovers.
_MAX_REJOIN_DOUBLING = 0.35


# ---------------------------------------------------------------- helpers ----
def _seglen(pts):
    pts = np.asarray(pts, dtype=float)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1))))


def _other_node(seg, e):
    return seg["n2"] if e == 1 else seg["n1"]


def _incidence(SEGS, active, num_nodes):
    incid = [[] for _ in range(num_nodes + 1)]  # 1-based nodes; [0] unused
    for s in range(1, len(SEGS)):
        if active[s]:
            incid[SEGS[s]["n1"]].append((s, 1))
            incid[SEGS[s]["n2"]].append((s, 2))
    return incid


def _walk_simple(nbr, pos, start):
    """Walk a skeleton whose pixels all have degree <= 2, starting at pixel ``start``."""
    path = [pos[start]]
    prev = -1
    cur = start
    while True:
        row = nbr[cur]
        nb = row[row >= 0]
        nxt = nb[nb != prev]
        if nxt.size == 0:
            break
        nxt = int(nxt[0])
        prev = cur
        cur = nxt
        path.append(pos[cur])
        if cur == start:
            break
    path = np.array(path, dtype=float)
    if len(path) > 1 and np.array_equal(path[-1], path[0]):
        path = path[:-1]
    return path


def _dissolve_deg2(SEGS, active, num_nodes):
    """Merge the two segments of every pass-through node (2 incident ends) into one."""
    changed = False
    merging = True
    while merging:
        merging = False
        incid = _incidence(SEGS, active, num_nodes)
        for k in range(1, num_nodes + 1):
            E = incid[k]
            if len(E) == 2 and E[0][0] != E[1][0]:
                sA, eA = E[0]
                sB, eB = E[1]
                pA = SEGS[sA]["pts"]
                if eA == 1:
                    pA = pA[::-1]
                nA = SEGS[sA]["n2"] if eA == 1 else SEGS[sA]["n1"]
                pB = SEGS[sB]["pts"]
                if eB == 2:
                    pB = pB[::-1]
                nB = SEGS[sB]["n1"] if eB == 2 else SEGS[sB]["n2"]
                SEGS[sA]["pts"] = np.vstack([pA, pB])
                SEGS[sA]["n1"] = nA
                SEGS[sA]["n2"] = nB
                active[sB] = False
                changed = True
                merging = True
                break  # incidence stale; rebuild
    return changed


def _is_ring(seg, ring_max):
    """Is this segment a pinhole ring: both ends on one node, and short?

    A pinhole in the mask where two strokes cross, a couple of background
    pixels the anti-aliasing left inside the fused ink, thins into a tiny ring,
    one segment whose two ends are both the same node. It is not a branch.
    Deleting it would be reaching too far; it belongs to another stage's
    business, and removing it here costs an open loop the tip of its cusp.

    The length is what tells a ring from a LOBE. The loop of a curve that
    crosses itself once also starts and ends at one node, and it is the curve:
    both of its ends are branches of the crossing.
    """
    return seg["n1"] == seg["n2"] and _seglen(seg["pts"]) <= ring_max


def _branch_degree(SEGS, incid, k, ring_max):
    """Ends at node ``k``, not counting pinhole rings (see :func:`_is_ring`)."""
    return sum(1 for t, _ in incid[k] if not _is_ring(SEGS[t], ring_max))


def _arm_points(SEGS, incid, t, e, ring_max, need):
    """The branch leaving a node by end ``e`` of segment ``t``, node end first.

    Continued through pass-through nodes, the ones with exactly two branch ends,
    until it is ``need`` long. A pinhole ring keeps such a node from being
    dissolved, and the branch then starts with a hop of a pixel or two whose
    direction says nothing about the stroke.
    """
    pts = np.asarray(SEGS[t]["pts"], dtype=float)
    if e == 2:
        pts = pts[::-1]
    seen = {t}
    while _seglen(pts) < need:
        k = _other_node(SEGS[t], e)
        ends = [(u, f) for u, f in incid[k] if not _is_ring(SEGS[u], ring_max)]
        onward = [(u, f) for u, f in ends if u not in seen]
        if len(ends) != 2 or len(onward) != 1:
            break
        t, e = onward[0]
        seen.add(t)
        nxt = np.asarray(SEGS[t]["pts"], dtype=float)
        pts = np.vstack([pts, nxt if e == 1 else nxt[::-1]])
    return pts


def _touches_leaf(SEGS, incid, k, skip):
    """Does any segment at node ``k``, other than ``skip``, dead-end?"""
    for t, e in incid[k]:
        if t == skip:
            continue
        m = _other_node(SEGS[t], e)
        if m < 1 or len(incid[m]) <= 1:
            return True
    return False


def _is_one_crossing(SEGS, incid, centroid, stroke_px, ring_max, s, n1, n2):
    """Do the four branches around a junction-to-junction stub cross, or turn back?

    Hands the branches on either side of the stub to
    :func:`junction_pairing.is_split_crossing`, which reads their tangents
    outside the fused ink and asks whether they continue through each other.
    """
    stub = _seglen(SEGS[s]["pts"])
    need = stub + 6.0 * stroke_px
    arms = []
    for k in (n1, n2):
        arms.append([(_arm_points(SEGS, incid, t, e, ring_max, need), 1, centroid[k])
                     for t, e in incid[k] if t != s and not _is_ring(SEGS[t], ring_max)])
    ok, _cost, _margin = is_split_crossing(arms[0], arms[1], stub, stroke_px)
    return ok


# Two branches leaving a junction in opposite directions, as a cosine.
_OPPOSITE = -0.5
# How long a bridge may be, in stroke widths. It spans the gap two neighboring
# strokes left between them, so it runs from one centerline to the other.
_MAX_BRIDGE_W = 2.0


def _is_bridge(SEGS, incid, stroke_px, ring_max, s, n1, n2):
    """Is this stub a bridge between two strokes running side by side?

    Where two strokes come within a pixel or so of touching, a speck of ink joins
    them and the skeleton reads as an H: at each junction the stroke runs on
    through, and the bar between them belongs to neither. A split crossing reads
    as a stub with both branches of a junction on the same side of it, which is
    what tells the two apart. Contracted as a crossing, a bridge would exchange
    the two strokes.
    """
    if _seglen(SEGS[s]["pts"]) > _MAX_BRIDGE_W * stroke_px:
        return False
    reach = 3.0 * stroke_px
    for k in (n1, n2):
        dirs = []
        for t, e in incid[k]:
            if t == s or _is_ring(SEGS[t], ring_max):
                continue
            p = _arm_points(SEGS, incid, t, e, ring_max, reach)
            step = np.concatenate([[0.0], np.cumsum(
                np.sqrt(np.sum(np.diff(p, axis=0) ** 2, axis=1)))])
            far = np.flatnonzero(step >= reach)
            v = p[int(far[0]) if far.size else -1] - p[0]
            nv = _norm2(v)
            if nv == 0.0:
                return False
            dirs.append(v / nv)
        if len(dirs) != 2 or float(dirs[0] @ dirs[1]) > _OPPOSITE:
            return False
    return True


def _merge_split_crossings(SEGS, active, num_nodes, max_px,
                           centroid=None, stroke_px=0.0):
    """Contract junction-to-junction stubs shorter than ``max_px``. Count merged.

    A stub that is a bridge between two strokes side by side is cut instead; see
    :func:`_is_bridge`.

    Thinning only reduces an X to a single 4-valent node when the two strokes
    cross near square. At a shallower angle their ink fuses over a stretch of
    about ``stroke_width / sin(crossing angle)`` before the centerlines actually
    meet, and the medial axis of that diamond is not a point but a short bar:
    the crossing thins into TWO 3-valent nodes joined by a stub a few pixels
    long, one carrying the branches on each side.

    Step 5 cannot see through that stub. Four branches have to cross via a
    segment with two ends, so instead of pairing each branch with the branch
    opposite it, it pairs each with the stub, and the parity repair in step 4
    hands it a second, bit-identical copy of the stub to pair the other two
    with. Every branch-to-stub direction then scores alike, at a symmetric
    crossing exactly alike to the last bit, so which branch gets which copy
    falls to segment index order rather than to direction, decided separately at
    each of the two nodes. When both nodes happen to take the copy on the same
    side, the branches are joined the short way round: each pair closes into a
    cycle of its own, and step 6, which keeps the longest single cycle, returns
    one of them and drops the other.

    On a curve with many crossings that costs a sliver, because the piece split
    off is small and a second misread crossing merges it back. On a figure-eight
    it costs half the curve: the one crossing is the entire topology and the two
    cycles are its two lobes. On a 192-px Lissajous raster the lobes measure
    346.2 and 345.1 px, so the trace keeps the upper one and misses the whole
    lower half of the figure by a margin of 1.1 px.

    Contracting the stub puts back the 4-valent node the crossing really is, and
    the pairing then has the branch directions it needs: straight-through wins
    by -0.99 against +0.42 for the turn. Only junction-to-junction stubs are
    contracted: a short leaf is a spur, which is step 1's business, and a long
    segment is curve. The two nodes lie about a stroke width apart, so dropping
    the stub shortens the path by less than that, across a crossing the curve
    runs straight through anyway.
    """
    geometric = centroid is not None and stroke_px > 0.0
    if max_px <= 0 and not geometric:
        return 0
    n_merged = 0
    # Without a stroke width there is no scale to tell a ring from a lobe by, so
    # every segment that returns to its own node counts as a ring.
    ring_max = MAX_RADIUS_W * stroke_px if geometric else np.inf

    merging = True
    while merging:
        merging = False
        incid = _incidence(SEGS, active, num_nodes)
        for s in range(1, len(SEGS)):
            if not active[s]:
                continue
            n1, n2 = SEGS[s]["n1"], SEGS[s]["n2"]
            if n1 == n2 or n1 < 1 or n2 < 1:
                continue
            # Exactly three each: two branches and the stub, at either end.
            # That is the one configuration a split crossing produces and a
            # resolved one cannot, which is what makes it safe to act on. The
            # length bound alone is not enough: on a crowded figure two
            # crossings genuinely sit a few pixels apart, and contracting
            # between them builds one node out of two real crossings. Measured
            # over the Lissajous family, dropping this condition and going on
            # length alone cost more curves than it recovered.
            if (_branch_degree(SEGS, incid, n1, ring_max) != 3
                    or _branch_degree(SEGS, incid, n2, ring_max) != 3):
                continue
            if geometric and _is_bridge(SEGS, incid, stroke_px, ring_max, s, n1, n2):
                active[s] = False
                n_merged += 1
                merging = True
                break  # incidence stale; rebuild
            # ... and neither of them is where the curve ENDS. An open curve
            # keeps its own two ends in the graph as leaves, deliberately, so a
            # three-way node near one of them is branch, branch and end rather
            # than branch, branch and stub. It looks identical by degree and is
            # not a crossing at all; contracting there fused an open loop's two
            # ends, drawn as they are within a stroke of each other, and the
            # trace stopped at 5038 of 8000 in x.
            if _touches_leaf(SEGS, incid, n1, s) or _touches_leaf(SEGS, incid, n2, s):
                continue
            if _seglen(SEGS[s]["pts"]) > max_px:
                # Past the length bound the stub may still be one crossing that
                # thinning split: the fused region runs about w/sin(angle), so a
                # shallow crossing splits further than two stroke widths and the
                # bound cannot reach it. On a 3:2 Lissajous raster the two
                # crossings near 35 degrees split by 10 and 12 px against a
                # bound of 7.7, and left alone they come back with their
                # branches exchanged.
                #
                # Reaching further on length alone is not the answer either:
                # that contracts across a loop tip. So out here the geometry has
                # to say so: the four branches around the stub must pair up as
                # two strokes crossing, and by a clear margin. Within the bound
                # nothing is asked, which keeps every contraction the length
                # rule already made.
                if not (geometric and _is_one_crossing(
                        SEGS, incid, centroid, stroke_px, ring_max, s, n1, n2)):
                    continue
            keep, drop = (n1, n2) if n1 < n2 else (n2, n1)
            for t in range(1, len(SEGS)):
                if SEGS[t]["n1"] == drop:
                    SEGS[t]["n1"] = keep
                if SEGS[t]["n2"] == drop:
                    SEGS[t]["n2"] = keep
            active[s] = False
            n_merged += 1
            merging = True
            break  # incidence stale; rebuild
    return n_merged


def _graph_size(SEGS, active, num_nodes):
    n_segs = sum(1 for s in range(1, len(SEGS)) if active[s])
    incid = _incidence(SEGS, active, num_nodes)
    n_nodes = sum(1 for k in range(1, num_nodes + 1) if len(incid[k]) > 0)
    return n_segs, n_nodes


def _norm2(v):
    """MATLAB ``norm`` for a 2-vector: the scaled (dnrm2) 2-norm.

    MATLAB computes ``norm([a b]) = m * sqrt((a/m)^2 + (b/m)^2)`` with
    ``m = max(|a|, |b|)`` (LAPACK's overflow-safe scaling), NOT the naive
    ``sqrt(a^2 + b^2)`` nor numpy's ``hypot``. This matters at the direction-
    pairing step: it makes geometrically-identical integer directions (e.g.
    ``[1,-1]`` and ``[3,-3]``) normalize to the *bit-identical* unit vector, so
    exact ``|dot| == 1`` ties break the same way MATLAB breaks them (first pair
    in scan order). Using ``hypot`` here diverges on a published loop used as a
    parity fixture; see ``tests/test_trace_skeleton_path_parity.py``.
    """
    a = abs(float(v[0]))
    b = abs(float(v[1]))
    m = a if a > b else b
    if m == 0.0:
        return 0.0
    va = v[0] / m
    vb = v[1] / m
    return m * np.sqrt(va * va + vb * vb)


def _end_dir(seg, e):
    """Unit direction pointing from the given end of a segment INTO the segment."""
    p = np.asarray(seg["pts"], dtype=float)
    k = min(6, p.shape[0])
    if e == 1:
        v = p[k - 1] - p[0]
    else:
        v = p[-k] - p[-1]
    nv = _norm2(v)
    if nv < np.finfo(float).eps:
        return np.array([1.0, 0.0])
    return v / nv


def _pair_doubled_stubs(SEGS, active, num_nodes, partner, twin, centroid, stroke_px):
    """Settle which branch takes which copy of a doubled stub. Count settled.

    Two strokes that run together for a while leave one segment, duplicated so
    that each can walk it. The copies are identical, so no direction at either
    junction says which branch belongs with which, and the choice made at one
    end has to agree with the one made at the other. The four branches decide
    it together: see :func:`junction_pairing.through_pairing`.
    """
    ring_max = MAX_RADIUS_W * stroke_px
    incid = _incidence(SEGS, active, num_nodes)
    n_settled = 0
    for dup, orig in twin:
        n1, n2 = SEGS[orig]["n1"], SEGS[orig]["n2"]
        if n1 == n2:
            continue
        ends = []
        for k in (n1, n2):
            ends.append([(t, e) for t, e in incid[k]
                         if t not in (dup, orig) and not _is_ring(SEGS[t], ring_max)])
        if len(ends[0]) != 2 or len(ends[1]) != 2:
            continue
        stub = _seglen(SEGS[orig]["pts"])
        need = 3.0 * stub + 16.0 * stroke_px
        arms = [[_arm_points(SEGS, incid, t, e, ring_max, need) for t, e in side]
                for side in ends]
        way = through_pairing(arms[0], arms[1], centroid[n1], centroid[n2],
                              stub, stroke_px)
        if way is None:
            continue
        for i, copy_seg in enumerate((orig, dup)):
            for side, j in ((0, i), (1, i if way == 0 else 1 - i)):
                t, e = ends[side][j]
                _join_ends(partner, t, e, copy_seg, side + 1)
        n_settled += 1
    return n_settled


def _join_ends(partner, sa, ea, sb, eb):
    """Pair two segment ends, releasing whatever each was paired with."""
    for s, e in ((sa, ea), (sb, eb)):
        ps, pe = int(partner[s, e, 0]), int(partner[s, e, 1])
        if ps > 0:
            partner[ps, pe] = 0
    partner[sa, ea] = (sb, eb)
    partner[sb, eb] = (sa, ea)


def _follow(SEGS, partner, traversed, s0, entry0):
    """Follow paired segment ends, entering segment ``s0`` at end ``entry0``."""
    pts_list = []
    is_closed = False
    cur = s0
    entry = entry0
    while True:
        traversed[cur] = True
        p = SEGS[cur]["pts"]
        if entry == 2:
            p = p[::-1]
        pts_list.append(np.asarray(p, dtype=float))
        exit_end = 3 - entry
        nx_seg = int(partner[cur, exit_end, 0])
        nx_end = int(partner[cur, exit_end, 1])
        if nx_seg == 0:
            break  # open end
        if nx_seg == s0 and nx_end == entry0:
            is_closed = True
            break
        if traversed[nx_seg]:
            break  # safety stop
        cur = nx_seg
        entry = nx_end
    pts = np.vstack(pts_list) if pts_list else np.zeros((0, 2))
    return pts, is_closed


def _tree_dfs(SEGS, incid, start):
    """DFS over an acyclic segment graph: longest cumulative polyline length."""
    best_len = 0.0
    best_seq = []
    best_end = start
    stack = [(start, 0.0, [])]
    while stack:
        node, clen, seq = stack.pop()
        if clen >= best_len:
            best_len = clen
            best_seq = seq
            best_end = node
        E = incid[node]
        for t in range(len(E)):
            s = E[t][0]
            if s in seq:
                continue
            nxt = _other_node(SEGS[s], E[t][1])
            stack.append((nxt, clen + _seglen(SEGS[s]["pts"]), seq + [s]))
    return best_len, best_seq, best_end


def _tree_longest_path(SEGS, active, num_nodes):
    """Longest path (by polyline length) through an acyclic segment graph.

    Empty when pruning has left no segment, which the caller refuses as too few points.
    """
    if not any(active[s] for s in range(1, len(SEGS))):
        return np.zeros((0, 2))
    incid = _incidence(SEGS, active, num_nodes)
    cnt = [len(incid[k]) for k in range(num_nodes + 1)]
    start_node = next((k for k in range(1, num_nodes + 1) if cnt[k] == 1), None)
    if start_node is None:
        start_node = next((k for k in range(1, num_nodes + 1) if cnt[k] > 0), None)
    _, _, far_node = _tree_dfs(SEGS, incid, start_node)
    _, seg_seq, _ = _tree_dfs(SEGS, incid, far_node)

    path_parts = []
    cur_node = far_node
    for s in seg_seq:
        p = SEGS[s]["pts"]
        if SEGS[s]["n1"] == cur_node:
            cur_node = SEGS[s]["n2"]
        else:
            p = p[::-1]
            cur_node = SEGS[s]["n1"]
        path_parts.append(np.asarray(p, dtype=float))
    if path_parts:
        path = np.vstack(path_parts)
    elif seg_seq:
        path = np.asarray(SEGS[seg_seq[0]]["pts"], dtype=float)
    else:
        s = next(s for s in range(1, len(SEGS)) if active[s])
        path = np.asarray(SEGS[s]["pts"], dtype=float)
    return path


def _absorb_leftovers(path, curves, chosen, attach_tol_px, min_len_px):
    """Rejoin open super-curves the end pairing split off. ``(path, n_joined)``.

    Step 5 pairs the segment ends meeting at a node by which two run most nearly
    straight through it, and at a cusp (the tip of a hysteresis loop, where the
    two branches fuse into one stroke before they meet) that rule has nothing
    good to choose. Both branches arrive pointing the same way, so neither pairs
    with the other; each pairs with the short fused stem between them instead,
    and one curve comes back as two. Step 6 then keeps the longest and the rest
    is silently gone.

    Those pieces are not competing readings of the curve, they are parts of it,
    and they meet at that cusp. On a P-E loop with such a cusp the dropped
    piece is a third of the curve, including its maximum: the extraction stops a
    quarter of a decade short of a tip plainly visible in the image, with no
    hint that anything is missing.

    A leftover is only taken as a CONTINUATION: it has to reach the path at one
    of the path's own two ends, which is the only place a walk can be extended
    without doubling back over ink it has already covered. It is then cut where
    it meets, and the longer arm carries on from there while the shorter is
    walked out and back, the shorter arm being the bit past the cusp, the tip
    itself, which genuinely is traversed twice.

    Everything else is left where it is, deliberately. Two branches of one loop
    run within a stroke width of each other near saturation, so a piece that
    merely passes close to the middle of the path is the *other branch*, not a
    continuation of this one; splicing it there walks a third of the loop out and
    back, and the arc-length resampling that follows then spends its points in
    pairs, twice over each doubled stretch. Better an honest gap. The same
    reasoning caps how much doubling a real continuation may cost.
    """
    spare = sorted(
        (c for i, c in enumerate(curves)
         if i != chosen and not c["closed"] and c["len"] >= min_len_px),
        key=lambda c: -c["len"],
    )
    n_joined = 0
    for c in spare:
        C = np.asarray(c["pts"], dtype=float)
        d2 = ((path[:, None, 0] - C[None, :, 0]) ** 2
              + (path[:, None, 1] - C[None, :, 1]) ** 2)
        flat = int(np.argmin(d2))
        i, k = flat // C.shape[0], flat % C.shape[0]
        if np.sqrt(d2[i, k]) > attach_tol_px:
            continue
        # "At an end" by distance, not by index: the nearest sample can sit a
        # couple of points in from the tip without the join being any less of a
        # continuation.
        at_end = _norm2(path[i] - path[-1]) <= attach_tol_px
        at_start = _norm2(path[i] - path[0]) <= attach_tol_px
        if at_end == at_start:      # neither end, or a path too short to tell
            continue
        arm_a = C[k::-1]          # from the join out to C's first end
        arm_b = C[k:]             # from the join out to C's other end
        if _seglen(arm_a) < _seglen(arm_b):
            arm_a, arm_b = arm_b, arm_a   # arm_b is now the shorter
        if _seglen(arm_b) > _MAX_REJOIN_DOUBLING * _seglen(arm_a):
            continue
        out_back = [arm_b[1:], arm_b[:-1][::-1]] if arm_b.shape[0] > 1 else []
        if at_end:
            path = np.vstack([path] + out_back + [arm_a[1:]])
        else:
            path = np.vstack([arm_a[::-1]] + out_back + [path])
        n_joined += 1
    return path, n_joined


# ------------------------------------------------------------------ main ----
# How long a leaf may be, in spur-pruning lengths, and still be treated as a
# merged-tip stem rather than one of an open curve's two ends. The stem grows
# into the wedge where two branches fuse, so it is bounded by that scale; an end
# is however long its branch is. On a published figure the two measure 22 px
# and 97/402 px against a spur length of 10, so anything from 3 to 6 separates
# them; 4 sits in the middle of that.
_MAX_SPLICE = 4.0


def _cheapest_odd_path(SEGS, active, num_nodes, odd_nodes):
    """Segments along the shortest route between two odd-degree nodes.

    Dense Dijkstra from each odd node, stopping at the first other odd node it
    reaches; the cheapest of those routes wins. O(V^2) on a graph of a hundred
    nodes, and written that way on purpose: the node scan picks the lowest
    index among equal distances, so the answer does not depend on a heap's
    ordering and the MATLAB port can reproduce it exactly.
    """
    inf = float("inf")
    adj = [[] for _ in range(num_nodes + 1)]
    for s in range(1, len(SEGS)):
        if not active[s]:
            continue
        n1, n2 = SEGS[s]["n1"], SEGS[s]["n2"]
        if n1 == n2 or n1 < 1 or n2 < 1:
            continue
        w = _seglen(SEGS[s]["pts"])
        adj[n1].append((n2, s, w))
        adj[n2].append((n1, s, w))

    best_cost, best_path = inf, []
    for src in sorted(odd_nodes):
        dist = [inf] * (num_nodes + 1)
        via = [(0, 0)] * (num_nodes + 1)     # (previous node, segment used)
        done = [False] * (num_nodes + 1)
        dist[src] = 0.0
        while True:
            u, du = 0, inf
            for k in range(1, num_nodes + 1):
                if not done[k] and dist[k] < du:
                    u, du = k, dist[k]
            if u == 0 or du >= best_cost:
                break
            done[u] = True
            if u != src and u in odd_nodes:
                path, node = [], u
                while node != src:
                    node, seg = via[node]
                    path.append(seg)
                if du < best_cost:
                    best_cost, best_path = du, sorted(path)
                break
            for v, seg, w in adj[u]:
                if not done[v] and du + w < dist[v]:
                    dist[v] = du + w
                    via[v] = (u, seg)
    return best_path


def trace_skeleton_path(skel, opts=None):
    """Return ``(path_px, closed, info)`` for a 1-px skeleton.

    ``path_px`` is an ``Mx2`` ordered ``[x, y]`` pixel polyline (1-based coords,
    matching MATLAB); ``closed`` is True for a closed cycle; ``info`` is a
    diagnostics dict.
    """
    d = {"spur_min_px": 8, "attach_tol_px": 6, "expect_closed": True,
         "allow_revisits": None, "node_merge_px": 0, "stroke_px": 0.0}
    if opts:
        for key in ("spur_min_px", "attach_tol_px", "expect_closed",
                    "allow_revisits", "node_merge_px", "stroke_px"):
            if key in opts and opts[key] is not None and not (
                hasattr(opts[key], "__len__") and len(opts[key]) == 0
            ):
                d[key] = opts[key]
    spur_min_px = d["spur_min_px"]
    attach_tol_px = d["attach_tol_px"]
    # How long a junction-to-junction stub may be and still be read as one
    # crossing that thinning split in two. Defaults to 0, meaning leave the
    # skeleton graph exactly as thinning drew it, so a caller that does not
    # know about the stage gets the behavior it had before; the tracer sets it
    # from the stroke width. See _merge_split_crossings.
    node_merge_px = float(d["node_merge_px"])
    # The stroke width, which lets the split-crossing stage measure the fused
    # region instead of comparing the stub against a fixed multiple of it. Left
    # at 0 the older length rule is used unchanged, which is what keeps the
    # MATLAB oracle dumps reproducible.
    stroke_px = float(d["stroke_px"])
    expect_closed = bool(d["expect_closed"])
    # Whether the curve may legitimately walk the same stretch twice. A closed
    # loop does, at a merged tip; so does an open but MULTIVALUED curve, which
    # is the same geometry with the loop cut open. A monovalued curve never
    # does, and the out-and-back excursions below would fabricate a detour in
    # it. Defaults to expect_closed so a caller that does not know about this
    # keeps the closed-loop behavior.
    allow_revisits = (expect_closed if d["allow_revisits"] is None
                      else bool(d["allow_revisits"]))

    skel = np.asarray(skel) != 0
    H, W = skel.shape

    # ---- pixel adjacency (column-major enumeration, like find(skel)) ----
    flat_f = np.flatnonzero(skel.ravel(order="F"))
    n = flat_f.size
    if n < 2:
        raise ValueError("The skeleton has fewer than 2 pixels.")
    rr = (flat_f % H).astype(np.int64)   # 0-based row
    cc = (flat_f // H).astype(np.int64)  # 0-based col
    pos = np.column_stack([cc + 1, rr + 1]).astype(float)  # [x, y], 1-based

    idimg = -np.ones((H, W), dtype=np.int64)
    idimg[rr, cc] = np.arange(n)
    nbr = -np.ones((n, 8), dtype=np.int64)
    for k in range(8):
        dr, dc = _OFFS[k]
        r2 = rr + dr
        c2 = cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        nbr[ok, k] = idimg[r2[ok], c2[ok]]
    deg = np.sum(nbr >= 0, axis=1)

    info = {
        "n_skel_px": int(n), "n_nodes": 0, "n_segments": 0,
        "n_tails_attached": 0, "n_spurs_pruned": 0, "n_duplicated": 0,
        "n_pieces_rejoined": 0, "n_crossings_merged": 0, "n_stubs_settled": 0,
    }

    # ---- trivial topologies ----
    if np.all(deg == 2):
        return _walk_simple(nbr, pos, 0), True, info
    if np.sum(deg == 1) == 2 and np.all((deg == 1) | (deg == 2)):
        e = int(np.flatnonzero(deg == 1)[0])
        return _walk_simple(nbr, pos, e), False, info

    # ---- node clusters (pixels with degree != 2, 8-connected groups) ----
    node_mask = np.zeros((H, W), dtype=bool)
    is_node = deg != 2
    node_mask[rr[is_node], cc[is_node]] = True
    node_label_img, _ = connected_components(node_mask)
    node_of = np.zeros(n, dtype=np.int64)
    node_of[is_node] = node_label_img[rr[is_node], cc[is_node]]
    num_nodes = int(node_of.max())
    centroid = np.zeros((num_nodes + 1, 2))
    for k in range(1, num_nodes + 1):
        centroid[k] = pos[node_of == k].mean(axis=0)
    info["n_nodes"] = num_nodes

    # ---- extract segments (chains of degree-2 pixels between nodes) ----
    SEGS = [None]  # 1-based
    used_chain = np.zeros(n, dtype=bool)
    node_idx_list = np.flatnonzero(node_of > 0)  # ascending == column-major
    for i in node_idx_list:
        i = int(i)
        row = nbr[i]
        nb = row[row >= 0]
        for j in nb:
            j = int(j)
            if node_of[j] == 0 and not used_chain[j]:
                pts_i = [i, j]
                used_chain[j] = True
                prev = i
                cur = j
                while node_of[cur] == 0:
                    row2 = nbr[cur]
                    nb2 = row2[row2 >= 0]
                    nxt = nb2[nb2 != prev]
                    if nxt.size == 0:
                        break
                    nxt = int(nxt[0])
                    prev = cur
                    cur = nxt
                    pts_i.append(cur)
                    if node_of[cur] == 0:
                        used_chain[cur] = True
                SEGS.append({
                    "n1": int(node_of[i]), "n2": int(node_of[cur]),
                    "pts": pos[pts_i].copy(),
                })

    # zero-interior segments: adjacent pixels in different clusters
    zpairs = []
    for i in node_idx_list:
        i = int(i)
        row = nbr[i]
        nb = row[row >= 0]
        for j in nb:
            j = int(j)
            if node_of[j] > 0 and node_of[j] != node_of[i]:
                a, b = sorted((int(node_of[i]), int(node_of[j])))
                zpairs.append((a, b))
    if zpairs:
        zu = np.unique(np.array(zpairs, dtype=np.int64), axis=0)
    else:
        zu = np.zeros((0, 2), dtype=np.int64)
    for z in zu:
        SEGS.append({
            "n1": int(z[0]), "n2": int(z[1]),
            "pts": np.vstack([centroid[int(z[0])], centroid[int(z[1])]]),
        })

    active = [False] + [True] * (len(SEGS) - 1)
    info["n_segments"] = len(SEGS) - 1

    # ---- graph surgery -----------------------------------------------------
    # 1) prune short spurs and contract split crossings, dissolving
    #    pass-through nodes as they appear
    n_pruned = 0
    n_merged = 0
    changed = True
    while changed:
        changed = False
        incid = _incidence(SEGS, active, num_nodes)
        for k in range(1, num_nodes + 1):
            E = incid[k]
            if len(E) == 1 and active[E[0][0]]:
                s = E[0][0]
                if _seglen(SEGS[s]["pts"]) < spur_min_px:
                    m = _other_node(SEGS[s], E[0][1])
                    if len(incid[m]) > 1:
                        active[s] = False
                        n_pruned += 1
                        changed = True
        d2 = _dissolve_deg2(SEGS, active, num_nodes)
        # After dissolving, never before: until the pass-through nodes are gone
        # a leaf's far end is a degree-2 chain node rather than a degree-1 one,
        # and the guard below that keeps the contraction away from the curve's
        # own ends cannot see them.
        n_m = _merge_split_crossings(SEGS, active, num_nodes, node_merge_px,
                                     centroid, stroke_px)
        n_merged += n_m
        changed = changed or d2 or n_m > 0
    info["n_spurs_pruned"] = n_pruned
    info["n_crossings_merged"] = n_merged

    # 2) tree (open curve) or cycle?
    n_active_segs, n_active_nodes = _graph_size(SEGS, active, num_nodes)
    has_cycle = n_active_segs >= n_active_nodes and n_active_segs > 0
    if not has_cycle and (expect_closed or not allow_revisits or n_active_segs < 2):
        return _tree_longest_path(SEGS, active, num_nodes), False, info

    # 3) strip long leaf tails (merged-tip stretches), recording them
    SEGS_bak = copy.deepcopy(SEGS)
    active_bak = list(active)
    tails = []
    changed = allow_revisits
    while changed:
        changed = False
        incid = _incidence(SEGS, active, num_nodes)
        for k in range(1, num_nodes + 1):
            E = incid[k]
            if len(E) == 1 and active[E[0][0]]:
                s = E[0][0]
                e = E[0][1]
                m = _other_node(SEGS[s], e)
                if len(incid[m]) <= 1:
                    continue
                p = SEGS[s]["pts"]
                if e == 1:
                    p = p[::-1]
                p = np.asarray(p, dtype=float)
                if not expect_closed and _seglen(p) > _MAX_SPLICE * d["spur_min_px"]:
                    # A leaf this long is not a merged-tip stem, it is one of
                    # the curve's own ends: an open stroke has two of them,
                    # and a closed loop has none, which is why this only
                    # applies here. Splicing an end back as an out-and-back
                    # excursion walks a whole branch twice, and the export then
                    # spends half its points on the duplicate: they come out in
                    # visible pairs a couple of pixels apart. Left in the graph
                    # instead, the end is where the walk stops, which is what
                    # it is.
                    continue
                tails.append({"anchor": p[0].copy(), "pts": p.copy()})
                active[s] = False
                changed = True
        d2 = _dissolve_deg2(SEGS, active, num_nodes)
        changed = changed or d2
    cycle_len = sum(_seglen(SEGS[s]["pts"]) for s in range(1, len(SEGS)) if active[s])
    tail_len = sum(_seglen(t["pts"]) for t in tails)
    open_mode = cycle_len < 0.5 * (cycle_len + tail_len)
    if open_mode:
        SEGS = SEGS_bak
        active = active_bak
        tails = []

    # 4) duplicate "trunk" segments traversed twice (both endpoints odd)
    n_dup = 0
    twin = []     # (duplicate, original)
    guard = 0 if allow_revisits else 24
    while guard < 24:
        guard += 1
        incid = _incidence(SEGS, active, num_nodes)
        cnt = [len(incid[k]) for k in range(num_nodes + 1)]
        odd_nodes = set(k for k in range(1, num_nodes + 1) if cnt[k] % 2 == 1 and cnt[k] > 0)
        # A closed walk needs every degree even; an OPEN one needs exactly two
        # odd nodes, which are where it starts and ends. Pairing those last two
        # off would duplicate a route between the curve's own ends and walk a
        # whole branch twice for nothing.
        if len(odd_nodes) <= (0 if expect_closed else 2):
            break
        cand = []
        cand_len = []
        for s in range(1, len(SEGS)):
            if not active[s]:
                continue
            n1 = SEGS[s]["n1"]
            n2 = SEGS[s]["n2"]
            # Both endpoints odd. In CLOSED mode they must also be real
            # junctions: every leaf there is a merged-tip stem that step 3
            # already took out and step 7 splices back, so a leaf segment
            # still in the graph is the curve itself and must not be walked
            # twice. In OPEN mode the long leaves are deliberately left in
            # (they are the curve's own ends), and their tips are odd. If
            # parity may not use them the walk cannot reach every branch and
            # a whole one comes back missing, as much as a fifth of a curve.
            junction_ok = (cnt[n1] >= 3 and cnt[n2] >= 3) if expect_closed else True
            if n1 != n2 and n1 in odd_nodes and n2 in odd_nodes and junction_ok:
                cand.append(s)
                cand_len.append(_seglen(SEGS[s]["pts"]))
        if cand:
            im = int(np.argmin(cand_len))  # first min
            dup_segs = [cand[im]]
        else:
            # No single segment joins two odd nodes, but a PATH between two of
            # them still does, and duplicating that path fixes the parity just
            # as well. Without it odd nodes survive, the walk is not Eulerian
            # and it stops early, covering only part of the curve. This is the
            # standard Chinese-postman repair, restricted to the cheapest pair
            # so it doubles as little as it can.
            dup_segs = _cheapest_odd_path(SEGS, active, num_nodes, odd_nodes)
            if not dup_segs:
                break
        for s_i in dup_segs:
            SEGS.append(copy.deepcopy(SEGS[s_i]))
            active.append(True)
            twin.append((len(SEGS) - 1, s_i))
            n_dup += 1
    info["n_duplicated"] = n_dup

    # 5) pair segment ends at each node by direction (straight through)
    num_segs = len(SEGS) - 1
    partner = np.zeros((num_segs + 1, 3, 2), dtype=np.int64)  # [seg][end in {1,2}] -> [seg, end]
    incid = _incidence(SEGS, active, num_nodes)
    for k in range(1, num_nodes + 1):
        E = incid[k]
        m = len(E)
        if m < 2:
            continue
        dirs = np.zeros((m, 2))
        for t in range(m):
            dirs[t] = _end_dir(SEGS[E[t][0]], E[t][1])
        unp = [True] * m
        while sum(unp) >= 2:
            bi = -1
            bj = -1
            best = np.inf
            iu = [a for a in range(m) if unp[a]]
            for ai in range(len(iu)):
                for bj2 in range(ai + 1, len(iu)):
                    a = iu[ai]
                    b = iu[bj2]
                    dt = float(dirs[a] @ dirs[b])
                    if dt < best:
                        best = dt
                        bi = a
                        bj = b
            sa, ea = E[bi]
            sb, eb = E[bj]
            partner[sa, ea, 0] = sb
            partner[sa, ea, 1] = eb
            partner[sb, eb, 0] = sa
            partner[sb, eb, 1] = ea
            unp[bi] = False
            unp[bj] = False
    info["n_stubs_settled"] = (
        _pair_doubled_stubs(SEGS, active, num_nodes, partner, twin, centroid, stroke_px)
        if stroke_px > 0.0 else 0)

    # 6) traverse super-curves through the pairing
    traversed = [False] * (num_segs + 1)
    curves = []
    for s0 in range(1, len(SEGS)):
        if not active[s0] or traversed[s0]:
            continue
        pts, is_closed = _follow(SEGS, partner, traversed, s0, 1)
        if not is_closed:
            back_seg = int(partner[s0, 1, 0])
            back_end = int(partner[s0, 1, 1])
            if back_seg > 0 and not traversed[back_seg]:
                pts_b, _ = _follow(SEGS, partner, traversed, back_seg, back_end)
                pts = np.vstack([pts_b[::-1], pts])
        curves.append({"pts": pts, "closed": is_closed, "len": _seglen(pts)})

    lens = np.array([c["len"] for c in curves])
    longest_any = lens.max()
    is_c = np.array([c["closed"] for c in curves])
    if expect_closed and not open_mode and np.any(is_c & (lens >= 0.6 * longest_any)):
        pool = np.flatnonzero(is_c & (lens >= 0.6 * longest_any))
    else:
        pool = np.arange(len(curves))
    ib = int(np.argmax(lens[pool]))  # first max
    path_px = curves[pool[ib]]["pts"]
    closed = bool(curves[pool[ib]]["closed"])

    # 6b) fold back in whatever the pairing split off at a cusp
    if not closed:
        path_px, info["n_pieces_rejoined"] = _absorb_leftovers(
            path_px, curves, int(pool[ib]), attach_tol_px, spur_min_px)

    # 7) splice recorded tails back in as out-and-back excursions
    attached = [False] * len(tails)
    for _pass in range(2):
        for t in range(len(tails)):
            if attached[t]:
                continue
            d2v = np.sum((path_px - tails[t]["anchor"]) ** 2, axis=1)
            iv = int(np.argmin(d2v))
            dmin = d2v[iv]
            if np.sqrt(dmin) <= attach_tol_px:
                tp = tails[t]["pts"]
                path_px = np.vstack([
                    path_px[:iv + 1], tp[1:], tp[:-1][::-1], path_px[iv:],
                ])
                attached[t] = True
    info["n_tails_attached"] = int(sum(attached))

    return path_px, closed, info
