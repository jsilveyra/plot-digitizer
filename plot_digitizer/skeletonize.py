"""Zhang-Suen thinning. Exact port of ``digitizer_skeletonize.m``.

This is **not** vanilla Zhang-Suen: it is the Lü-Wang variant, with the
neighbor-count condition tightened from the original ``2 <= B(P1) <= 6`` to
``3 <= B(P1) <= 6``. The original lower bound erodes real diagonal structure
that should survive (documented in Zhang & Suen's own Figures 6/7). The
endpoint-protecting connectivity condition ``A(P1) == 1`` and the two
per-subiteration corner conditions are unchanged from the original.

  [1] Zhang & Suen, *CACM* 27(3):236-239, 1984.
  [2] Lü & Wang, *CACM* 29(3):239-242, 1986, the source of the tightened bound.

The thinning is reimplemented rather than delegated to
``skimage.morphology.skeletonize`` so the 1-px centerline is bit-identical to
the reference. The skeleton feeds the path tracer, whose branch decisions are
single-pixel sensitive, so any thinning difference could diverge the extracted
curve silently.

Performance note: the conditions are evaluated **only at pixels that are still
foreground**, gathered through an index list, rather than across the whole
image. Each sub-iteration otherwise costs ~30 whole-image array operations, so
a figure whose stroke covers 1% of its pixels would do about 100x more work than
it needs, and the tracer calls this once per tolerance-ladder rung. The
arithmetic is the same either way, so the result is identical.
"""

import numpy as np

# 8-neighbor offsets in MATLAB's order: N, NE, E, SE, S, SW, W, NW.
# (row, col) deltas; NE is (-1, +1) because row indices increase downward.
_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def skeletonize(mask):
    """Return the 1-px centerline (boolean) of ``mask`` via Zhang-Suen thinning."""
    m = np.asarray(mask) != 0
    if not m.any():
        return m.copy()

    h, w = m.shape
    # Pad by one so neighbor lookups need no bounds checks; the padding ring
    # stays False, which is exactly MATLAB's zero-padded border behavior.
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = m

    rows, cols = np.nonzero(padded)

    changed = True
    while changed:
        changed = False
        for sub in (1, 2):
            if rows.size == 0:
                break
            nb = [padded[rows + dr, cols + dc] for dr, dc in _OFFSETS]

            # B(P1): number of nonzero neighbors.
            b = np.zeros(rows.size, dtype=np.int64)
            for plane in nb:
                b += plane
            # A(P1): number of 0->1 transitions around the circular sequence
            # P0,P1,...,P7,P0.
            a = np.zeros(rows.size, dtype=np.int64)
            for i in range(8):
                a += (~nb[i]) & nb[(i + 1) % 8]

            base = (b >= 3) & (b <= 6) & (a == 1)
            if sub == 1:
                dele = base & ~(nb[0] & nb[2] & nb[4]) & ~(nb[2] & nb[4] & nb[6])
            else:
                dele = base & ~(nb[0] & nb[2] & nb[6]) & ~(nb[0] & nb[4] & nb[6])

            if dele.any():
                padded[rows[dele], cols[dele]] = False
                # Drop deleted pixels from the working list rather than
                # re-scanning the image. The survivors are still exactly the
                # foreground, and their neighbors are re-read from `padded`
                # next sub-iteration, so deletions are seen immediately.
                keep = ~dele
                rows = rows[keep]
                cols = cols[keep]
                changed = True

    return padded[1:-1, 1:-1]


def drop_corners(skel):
    """Remove the corner pixels thinning leaves on a staircase.

    Thinning stops at a centerline that is one pixel wide but not always one
    pixel long per step: where the stroke runs diagonally, a step can keep the
    pixel at its inside corner. That pixel touches three others, so it reads as
    a junction, and a run of them reads as one junction as long as the run. The
    tracer walks from one end of a junction to the other in a straight line,
    which over a run of corners is a chord cut across the curve, and two
    crossings joined by such a run become one.

    A pixel goes when it has a neighbor on each of two perpendicular sides, the
    neighbors it has are still joined to each other without it, and one of its
    four sides is open, since taking the middle of a plus sign would leave a
    hole. Pixels are visited once, in column-major order, each decision seeing
    the ones before it, so the result does not depend on anything but the
    skeleton.
    """
    m = np.asarray(skel) != 0
    h, w = m.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = m
    cols, rows = np.nonzero(padded.T)          # column-major
    for r, c in zip(rows.tolist(), cols.tolist()):
        nb = [bool(padded[r + dr, c + dc]) for dr, dc in _OFFSETS]
        if not ((nb[0] or nb[4]) and (nb[2] or nb[6])):
            continue
        if nb[0] and nb[2] and nb[4] and nb[6]:
            continue
        if _neighbor_groups(nb) == 1:
            padded[r, c] = False
    return padded[1:-1, 1:-1]


def restore_corners(path, skel, closed):
    """Put back into a traced path the corner pixels it steps across.

    :func:`drop_corners` settles which pixels are junctions, and the corners it
    removes are still centerline: where thinning leaves both diagonals of a
    staircase, the stroke's center is between them, and keeping one of the two
    moves the trace a third of a pixel to its side. Each diagonal step of
    ``path`` that had a corner in ``skel`` passes through it again. Where both
    corners were there, the one in the earlier column is taken, whichever way
    the step runs, so that two passes over the same pixels stay identical.
    """
    p = np.asarray(path, dtype=float)
    n = p.shape[0]
    if n < 2:
        return p
    q = np.roll(p, -1, axis=0)
    d = q - p
    step = (np.abs(d) == 1.0).all(axis=1) & (p == np.floor(p)).all(axis=1)
    if not closed:
        step[-1] = False
    h, w = skel.shape
    out = []
    for i in range(n):
        out.append(p[i])
        if not step[i]:
            continue
        # The two corners of the step, earlier column first.
        lo, hi = (p[i], q[i]) if d[i, 0] > 0 else (q[i], p[i])
        for x, y in ((lo[0], hi[1]), (hi[0], lo[1])):
            r, c = int(y) - 1, int(x) - 1
            if 0 <= r < h and 0 <= c < w and skel[r, c]:
                out.append(np.array([x, y]))
                break
    return np.array(out, dtype=float)


def _neighbor_groups(nb):
    """How many 8-connected groups a pixel's neighbors form among themselves.

    ``nb`` is in the order of :data:`_OFFSETS`. Consecutive neighbors around the
    ring touch, and so do two side neighbors either side of an empty corner.
    """
    n_groups = 0
    for i in range(8):
        if not nb[i] or nb[i - 1]:
            continue
        # A group starts here unless a side neighbor reaches back past the
        # empty corner before it.
        if i % 2 == 0 and nb[i - 2]:
            continue
        n_groups += 1
    if n_groups == 0 and any(nb):
        n_groups = 1
    return n_groups
