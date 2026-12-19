"""Separating a loop's initial curve from the loop it was measured into.

A hysteresis loop is often published together with the curve the sample first
followed out of its demagnetized state: the initial magnetization curve, and the
same shape under other names elsewhere: the virgin branch of a ferroelectric
P-E loop, the first scan of a voltammogram started from the open-circuit
potential, the monotonic loading curve on a cyclic stress-strain plot.

That curve is not part of the loop and cannot be traced as though it were. Its
free end is where the measurement began, so the sequence has to start there, run
into the loop, and then go round; a closed-loop trace has nowhere to put it, and
without this mode the branch has to be masked off with a rectangle and
digitized separately.

Why the mode has to be declared rather than detected
----------------------------------------------------
Where the initial curve meets the loop it does not cross it, it merges with it:
above the knee the sample is on the same saturation curve either way, so the two
run together for a long stretch. On a Jiles-Atherton figure they are within one
stroke width from H = +63 A/m all the way to the +200 A/m
tip, **34% of the abscissa**, and where they part they part at **2.8
degrees**.

No local rule can work on that. Asked which branch continues into the merged
run, the pairing in ``junction_pairing`` gives a clean enough answer (2 degrees
against 33) and the answer is a perfectly good Eulerian trail; it is simply not
the one wanted, because the physical traversal walks the merged stretch TWICE,
once on the way up the initial curve and once at the end of the ascending
branch. Which edges to walk twice is not something a pairing can express, and
the tangents are in any case unstable: that 33 degrees falls to about 4 if the
directions are read one stroke width out instead of two.

Declaring the mode settles it. The topology is then known in advance, and all
this module has to do is say which loose end is the initial curve.

What the raster actually looks like
-----------------------------------
Not a cycle with a branch hanging off it. Near either tip the ascending and
descending branches are also merged, which is what saturation means, so
thinning ends each of them in a blunt leaf rather than closing the loop. The JA
figure's skeleton has THREE loose ends: one at each tip, and one at the origin.

That is a help rather than a nuisance, because the closed-loop tracer already
knows what to do with merged tips: it lifts them out, traces what is left and
splices them back as out-and-back excursions. So the only thing needed here is
to tell the initial curve's end apart from the two tips, lift it off, and let
the existing tracer have the rest unchanged.

A tip sits at an extreme of the abscissa, by construction: it is where the field
turned round. The initial curve's free end sits in the interior, near the
origin. That is a global property of the figure and needs no tangents, which is
exactly why it is reliable where the local geometry is not.
"""

import numpy as np

__all__ = ["find_initial_branch", "erase_branch_ink"]

_OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# How close to the extreme of the abscissa a loose end has to be before it is
# read as a tip rather than as the initial curve. Generous on purpose: a tip is
# AT the extreme give or take the width of its own ink, while the initial curve
# begins near the origin, so anything between about one stroke width and half
# the plot separates them and there is nothing to tune.
TIP_REACH_W = 6.0


def _neighbors(skel, r, c):
    h, w = skel.shape
    out = []
    for dr, dc in _OFFS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < h and 0 <= cc < w and skel[rr, cc]:
            out.append((rr, cc))
    return out


# The eight neighbors in ring order, which is what the crossing number needs.
_RING = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))


def _crossing_number(skel, r, c):
    """How many separate arms leave this pixel.

    Counting neighbors instead gets this wrong, and wrong in a way that matters
    here: a skeleton running diagonally goes down in staircase steps, and the
    pixel at a step has three 8-neighbors while plainly being in the middle of
    one arm, which ends the walk at the first step of the stair. The crossing
    number counts transitions round the ring instead, so a staircase scores two
    and only a real branch scores three.
    """
    h, w = skel.shape
    ring = []
    for dr, dc in _RING:
        rr, cc = r + dr, c + dc
        ring.append(1 if (0 <= rr < h and 0 <= cc < w and skel[rr, cc]) else 0)
    return sum(abs(ring[i] - ring[(i + 1) % 8]) for i in range(8)) // 2


def _walk_from(skel, start):
    """Follow a chain from a degree-1 pixel until it meets a junction.

    Returns ``(pixels, junction)``, the pixels running from the loose end up to
    but not including the junction. ``junction`` is ``None`` if the chain runs
    out without meeting one, which means the skeleton is a plain path and there
    is no loop to separate.
    """
    path = [start]
    seen = {start}
    prev = None
    cur = start
    while True:
        nb = [p for p in _neighbors(skel, *cur)
              if p != prev and p not in seen]
        if not nb:
            return path, None
        # Step to the neighbor that continues the chain. Where a staircase
        # offers two, they are the same arm, so either does and the crossing
        # number below decides when the arm has really ended.
        prev, cur = cur, nb[0]
        seen.add(cur)
        if _crossing_number(skel, *cur) >= 3:
            return path, cur          # the junction itself is not part of the branch
        path.append(cur)


def find_initial_branch(skel, stroke_px):
    """Which loose end is the initial curve, and the pixels along it.

    Returns ``(branch_rc, junction_rc)`` with ``branch_rc`` running from the free
    end to the pixel before the junction, or ``None`` when the skeleton does not
    look like a loop with one branch attached. Callers should fall back to plain
    closed-loop behavior in that case rather than guessing.
    """
    skel = np.asarray(skel) != 0
    rows, cols = np.nonzero(skel)
    if rows.size == 0:
        return None
    ends = [(int(r), int(c)) for r, c in zip(rows, cols)
             if _crossing_number(skel, int(r), int(c)) == 1]
    if not ends:
        return None

    # A tip is at an extreme of the abscissa; the initial curve's end is not.
    x_lo, x_hi = int(cols.min()), int(cols.max())
    reach = max(2.0, TIP_REACH_W * float(stroke_px))
    interior = [e for e in ends
                if (e[1] - x_lo) > reach and (x_hi - e[1]) > reach]
    if len(interior) != 1:
        # Either every loose end is a tip (a plain loop, nothing to do) or there
        # is more than one candidate, which is a figure this mode does not
        # describe. Say so rather than picking one.
        return None

    branch, junction = _walk_from(skel, interior[0])
    if junction is None:
        return None
    return branch, junction


def erase_branch_ink(rgb, branch_rc, junction_rc, stroke_px):
    """A copy of the image with the initial curve painted out, loop untouched.

    Removing the branch from the *skeleton* leaves the loop in fragments, since
    the two share pixels where they run together and stripping a one-pixel chain
    out of that tangle strands whatever was beside it: sixteen loose ends where
    there should be two, on the test figure. Painting out the
    ink instead and letting the tracer skeletonize what remains sidesteps that
    entirely, and means the loop goes through the ordinary closed-loop path with
    nothing about it changed.

    The ink within a stroke and a half of the junction is left alone. That is
    where the branch has already merged into the loop and the two are the same
    ink, so erasing it would eat a hole in the loop; leaving it costs a stroke's
    worth of the branch, which the tracer walks anyway on its way past.
    """
    from .morphology import dilate3

    rgb = np.asarray(rgb)
    hit = np.zeros(rgb.shape[:2], dtype=bool)
    for r, c in branch_rc:
        hit[r, c] = True
    for _ in range(int(round(float(stroke_px) / 2.0)) + 1):
        hit = dilate3(hit)

    jr, jc = junction_rc
    rows = np.arange(rgb.shape[0])[:, None]
    cols = np.arange(rgb.shape[1])[None, :]
    keep = (rows - jr) ** 2 + (cols - jc) ** 2 <= (1.5 * float(stroke_px)) ** 2
    hit &= ~keep

    out = rgb.copy()
    out[hit] = 255
    return out
