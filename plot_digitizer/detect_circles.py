"""Circular-marker centers by Hough vote + contour support.

Port of ``digitizer_detect_circles.m``. Every pixel on a marker's outline votes
for a center one radius away, so the whole visible arc agrees on the true center
even under overlap/occlusion; candidates are verified by the fraction of the
fitted circle actually covered by the mask ("contour support").

Two MATLAB-isms are reproduced deliberately:
  - ``acc(idx) = acc(idx) + 1`` with repeated ``idx`` increments each cell **once**
    per offset (assign-once), not once per voting edge pixel.
  - ``round`` is round-half-away-from-zero and ``max(A(:))`` scans column-major
    (first maximum wins), matching the peak order.
"""

import numpy as np

from .connected_components import connected_components
from ._matlab import mround


def _box_blur3(acc):
    """3x3 box blur with zero padding, matching ``conv2(acc, ones(3)/9, 'same')``.

    Replaces ``scipy.signal.convolve2d`` so the browser (Pyodide) build needs
    numpy only. The nine neighbors are **summed first and divided once**: the
    accumulator holds exact small integers (it counts votes), so the sum is
    exact and this is the correctly rounded ``sum/9``.

    Why not reproduce MATLAB's rounding instead? Because MATLAB has no single
    rounding to reproduce. ``conv2`` accumulates nine separately rounded
    ``x * (1/9)`` products, and the *order* it adds them in is not fixed:
    measured against dumps from MATLAB R2025b, reverse-column-major reproduces
    every synthetic probe bit-for-bit (including one at full image size) while
    plain column-major reproduces the real Hough accumulator bit-for-bit. The
    two datasets demand opposite orders, which means the order is chosen by
    threading/SIMD blocking rather than by the algorithm. Any fixed order would
    therefore match some inputs and not others, and could shift with MATLAB
    version, CPU or thread count.

    The consequence is small but real: the peak picker takes a column-major
    ``argmax``, so a 1-ULP difference between neighboring cells can relocate a
    marker center by one pixel. On the published marker figure used as a
    parity fixture that affects 4 of 65 markers, about 0.1 % of the axis range, well inside the ~1 px uncertainty
    of the printed marker itself. ``tests/test_markers_parity.py`` therefore
    asserts a 1-pixel agreement for circle centers rather than bit-equality,
    and says so.
    """
    h, w = acc.shape
    p = np.zeros((h + 2, w + 2), dtype=float)
    p[1:-1, 1:-1] = acc
    s = np.zeros((h, w), dtype=float)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            s += p[dr:dr + h, dc:dc + w]
    return s / 9.0


def _erode(m):
    h, w = m.shape
    out = m.copy()
    out[1:h, :] = out[1:h, :] & m[0:h - 1, :]
    out[0:h - 1, :] = out[0:h - 1, :] & m[1:h, :]
    out[:, 1:w] = out[:, 1:w] & m[:, 0:w - 1]
    out[:, 0:w - 1] = out[:, 0:w - 1] & m[:, 1:w]
    return out


def _dilate(m):
    h, w = m.shape
    out = m.copy()
    out[1:h, :] = out[1:h, :] | m[0:h - 1, :]
    out[0:h - 1, :] = out[0:h - 1, :] | m[1:h, :]
    out[:, 1:w] = out[:, 1:w] | out[:, 0:w - 1]
    out[:, 0:w - 1] = out[:, 0:w - 1] | out[:, 1:w]
    return out


def _estimate_radius(mask):
    labels, sizes = connected_components(mask)
    ids0 = np.flatnonzero((sizes >= 20) & (sizes <= 4000))  # 0-based -> label = ids0+1
    if ids0.size == 0:
        return np.nan
    rows, cols = np.nonzero(labels > 0)
    lab = labels[rows, cols]
    K = sizes.size
    maxc = np.full(K + 1, -np.inf)
    minc = np.full(K + 1, np.inf)
    maxr = np.full(K + 1, -np.inf)
    minr = np.full(K + 1, np.inf)
    np.maximum.at(maxc, lab, cols)
    np.minimum.at(minc, lab, cols)
    np.maximum.at(maxr, lab, rows)
    np.minimum.at(minr, lab, rows)
    bw = (maxc - minc + 1)[1:]  # per label 1..K, 0-based array
    bh = (maxr - minr + 1)[1:]
    bw_i = bw[ids0]
    bh_i = bh[ids0]
    thick = np.minimum(bw_i, bh_i)
    elong = np.maximum(bw_i, bh_i) / np.maximum(thick, 1)
    good = ids0[elong <= 2.2]
    if good.size == 0:
        good = ids0
    return float(np.median(0.25 * (bw[good] + bh[good])))


def detect_circles(mask, roi_px, radius=None, opts=None):
    """Return ``(centers_px, support, radius)``.

    ``centers_px`` is ``Kx2`` ``[x, y]`` marker centers (1-based px), ``support``
    the contour-support fraction of each, ``radius`` the radius used.
    """
    d = {"vote_frac": 0.38, "min_support": 0.40, "sep_frac": 1.5, "edge_excl_px": 14}
    if opts:
        for k, v in opts.items():
            if v is not None:
                d[k] = v

    mask = np.asarray(mask) != 0
    H, W = mask.shape
    if radius is None or (hasattr(radius, "__len__") and len(np.ravel(radius)) == 0):
        radius = _estimate_radius(mask)
    if not np.isfinite(radius) or radius < 2:
        return np.zeros((0, 2)), np.zeros((0,)), radius
    R0 = radius

    # --- outline pixels to vote from ---
    er = _erode(mask)
    if np.count_nonzero(er) > 0.35 * np.count_nonzero(mask):
        outline = mask & ~er
    else:
        outline = mask
    ey, ex = np.nonzero(outline)  # 0-based row, col
    ey = ey + 1  # 1-based, matching MATLAB find
    ex = ex + 1
    if ex.size < 8:
        return np.zeros((0, 2)), np.zeros((0,)), radius

    # --- Hough accumulator over a small radius band ---
    # Flat and column-major, so a vote is MATLAB's linear index. For one offset
    # the targets are a translation of the outline pixels, which are distinct,
    # so ``+= 1`` through the index counts each target once, exactly as
    # ``acc(idx) = acc(idx) + 1`` does.
    acc = np.zeros(H * W)
    for R in range(int(mround(R0)) - 2, int(mround(R0)) + 3):
        if R < 2:
            continue
        th = np.linspace(0, 2 * np.pi, max(24, int(mround(2 * np.pi * R))))
        offs = np.column_stack([mround(R * np.cos(th)), mround(R * np.sin(th))]).astype(np.int64)
        offs = np.unique(offs, axis=0)
        for k in range(offs.shape[0]):
            cx = ex + offs[k, 0]
            cy = ey + offs[k, 1]
            ok = (cx >= 1) & (cx <= W) & (cy >= 1) & (cy <= H)
            acc[(cy[ok] - 1) + (cx[ok] - 1) * H] += 1
    acc = _box_blur3(acc.reshape((H, W), order="F"))

    # --- candidate peaks by non-max suppression ---
    thresh = d["vote_frac"] * (2 * np.pi * R0)
    min_sep = d["sep_frac"] * R0
    # Only cells at or above the threshold can become peaks, so the search runs
    # over those alone. They are listed in column-major order, which keeps the
    # first maximum the one ``max(A(:))`` returns.
    flat = acc.ravel(order="F")
    live = np.flatnonzero(flat >= thresh)
    val = flat[live]
    lr = live % H + 1  # 1-based rows
    lc = live // H + 1  # 1-based cols
    cand = []
    while val.size:
        i = int(np.argmax(val))
        if val[i] <= 0:
            break
        py = int(lr[i])
        px = int(lc[i])
        cand.append([px, py])
        r0 = max(1, int(mround(py - min_sep)))
        r1 = min(H, int(mround(py + min_sep)))
        c0 = max(1, int(mround(px - min_sep)))
        c1 = min(W, int(mround(px + min_sep)))
        val[(lr >= r0) & (lr <= r1) & (lc >= c0) & (lc <= c1)] = 0
    if not cand:
        return np.zeros((0, 2)), np.zeros((0,)), radius
    cand = np.array(cand, dtype=float)

    # --- drop candidates hugging the plot border ---
    roi = np.ravel(roi_px).astype(float)
    e = d["edge_excl_px"]
    inb = (
        (cand[:, 0] > roi[0] + e) & (cand[:, 0] < roi[1] - e)
        & (cand[:, 1] > roi[2] + e) & (cand[:, 1] < roi[3] - e)
    )
    cand = cand[inb, :]
    if cand.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0,)), radius

    # --- contour support: fraction of the circle at R0 covered by mask ---
    maskd = _dilate(mask)
    nth = 48
    ang = np.linspace(0, 2 * np.pi, nth + 1)[:-1]
    sup = np.zeros(cand.shape[0])
    for i in range(cand.shape[0]):
        cxr = mround(cand[i, 0] + R0 * np.cos(ang)).astype(np.int64)
        cyr = mround(cand[i, 1] + R0 * np.sin(ang)).astype(np.int64)
        ok = (cxr >= 1) & (cxr <= W) & (cyr >= 1) & (cyr <= H)
        hit = np.zeros(nth, dtype=bool)
        hit[ok] = maskd[cyr[ok] - 1, cxr[ok] - 1]
        sup[i] = hit.mean()
    keep = sup >= d["min_support"]
    cand = cand[keep, :]
    sup = sup[keep]

    # --- support-ranked greedy merge (removes duplicate peaks on one ring) ---
    order = np.argsort(-sup, kind="stable")
    centers = []
    support = []
    for j in order:
        if not centers or np.all(np.sum((np.array(centers) - cand[j, :]) ** 2, axis=1) > min_sep ** 2):
            centers.append(cand[j, :])
            support.append(sup[j])
    return np.array(centers, dtype=float), np.array(support, dtype=float), radius
