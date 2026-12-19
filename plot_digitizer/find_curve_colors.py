"""Candidate curve colors present in a plot image. Port of ``digitizer_find_curve_colors.m``.

Quantizes ROI pixels into a 12^3 histogram, removes the background (most frequent
bin) and near-background, greedily clusters the rest, then ranks by a
contrast-gated structural criterion (one long stroke for ``mode='line'``; many
marker-sized blobs for ``mode='markers'``). Sort tie-breaking and the
column-major pixel reshape are kept identical to MATLAB.
"""

import numpy as np

from .connected_components import connected_components

_SQRT3 = np.sqrt(3.0)


def _argsort_desc_stable(x):
    """Indices that sort ``x`` descending, ties in original ascending order (MATLAB sort)."""
    return np.argsort(-np.asarray(x, dtype=float), kind="stable")


def _tol_for(colors, bg, k):
    all_ref = np.vstack([colors, bg.reshape(1, 3)])
    d = np.sqrt(np.sum((all_ref - colors[k, :]) ** 2, axis=1)) / _SQRT3
    d[k] = np.inf
    return min(max(0.5 * d.min(), 0.15), 0.45)


def find_curve_colors(rgb, roi_px=None, max_colors=6, mode="line"):
    """Return ``(colors, counts, suggested_tol)``: Kx3 RGB in [0,1], plus counts
    and tolerances per color."""
    if max_colors is None:
        max_colors = 6
    if mode is None:
        mode = "line"

    img = np.asarray(rgb).astype(np.float64)
    if img.max() > 1.5:
        img = img / 255.0
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    H, W = img.shape[0], img.shape[1]
    if roi_px is not None and len(np.ravel(roi_px)) >= 4:
        roi = np.ravel(roi_px).astype(float)
        r0 = max(1, int(np.ceil(roi[2])))
        r1 = min(H, int(np.floor(roi[3])))
        c0 = max(1, int(np.ceil(roi[0])))
        c1 = min(W, int(np.floor(roi[1])))
        img = img[r0 - 1:r1, c0 - 1:c1, :]

    H2, W2 = img.shape[0], img.shape[1]
    px = img.reshape(-1, 3, order="F")  # column-major, matches MATLAB reshape(img, [], 3)
    npx = px.shape[0]

    # --- quantize and histogram ---
    q = 12
    Q = q ** 3
    code = np.minimum(np.floor(px * q).astype(np.int64), q - 1)
    lin0 = code[:, 0] * q * q + code[:, 1] * q + code[:, 2]  # 0-based bin
    cnt = np.bincount(lin0, minlength=Q).astype(np.float64)
    sums = np.column_stack([
        np.bincount(lin0, weights=px[:, 0], minlength=Q),
        np.bincount(lin0, weights=px[:, 1], minlength=Q),
        np.bincount(lin0, weights=px[:, 2], minlength=Q),
    ])
    occ = np.flatnonzero(cnt > 0)
    if occ.size == 0:
        # No pixels at all, which means the ROI came back empty. The ROI is
        # derived from the two calibration points, and those can land outside
        # the image: a project opened against a different figure, or --px typed
        # by hand. Answer as for a blank page rather than reaching the argmax
        # below with nothing to take one of.
        return np.zeros((0, 3)), np.zeros((0,)), np.zeros((0,))
    bin_color = sums[occ, :] / cnt[occ][:, None]
    bin_cnt = cnt[occ]

    # --- background = most frequent bin ---
    ibg = int(np.argmax(bin_cnt))
    bg = bin_color[ibg, :]

    # --- drop background-like and negligible bins ---
    dbg = np.sqrt(np.sum((bin_color - bg) ** 2, axis=1)) / _SQRT3
    keep = (dbg > 0.08) & (bin_cnt >= max(30, 1e-4 * npx))
    bin_color = bin_color[keep, :]
    bin_cnt = bin_cnt[keep]
    dbg = dbg[keep]
    if bin_cnt.size == 0:
        return np.zeros((0, 3)), np.zeros((0,)), np.zeros((0,))

    # --- greedy clustering of bins ---
    score = bin_cnt * (0.15 + dbg)
    order = _argsort_desc_stable(score)
    c_color = np.zeros((0, 3))
    c_cnt = np.zeros((0,))
    for t in order:
        placed = False
        for k in range(c_color.shape[0]):
            if np.sqrt(np.sum((bin_color[t, :] - c_color[k, :]) ** 2)) / _SQRT3 < 0.16:
                w = bin_cnt[t] / (c_cnt[k] + bin_cnt[t])
                c_color[k, :] = (1 - w) * c_color[k, :] + w * bin_color[t, :]
                c_cnt[k] = c_cnt[k] + bin_cnt[t]
                placed = True
                break
        if not placed:
            c_color = np.vstack([c_color, bin_color[t, :]])
            c_cnt = np.concatenate([c_cnt, [bin_cnt[t]]])

    # --- preliminary rank by count x contrast ---
    cd = np.sqrt(np.sum((c_color - bg) ** 2, axis=1)) / _SQRT3
    c_score = c_cnt * (0.15 + cd)
    order = _argsort_desc_stable(c_score)
    order = order[:min(max(max_colors, 6), order.size)]
    c_color = c_color[order, :]
    c_cnt = c_cnt[order]
    cd = cd[order]

    # --- contrast gate ---
    strong = cd >= 0.35
    if not np.any(strong):
        strong = np.ones_like(cd, dtype=bool)

    chroma = c_color.max(axis=1) - c_color.min(axis=1)
    s_score = np.full(c_cnt.shape, -np.inf)
    for k in range(c_color.shape[0]):
        if not strong[k]:
            s_score[k] = -1e12 + c_cnt[k]
            continue
        tolk = _tol_for(c_color, bg, k)
        mk = np.sqrt(np.sum((px - c_color[k, :]) ** 2, axis=1)) / _SQRT3 <= tolk
        if not np.any(mk):
            s_score[k] = 0
            continue
        mask_img = mk.reshape(H2, W2, order="F")  # column-major placement
        _, sizes = connected_components(mask_img)
        if str(mode).lower() == "markers":
            sel = sizes[(sizes >= 20) & (sizes <= 4000)]
            s_score[k] = sel.sum() * (0.2 + cd[k])
        else:
            s_score[k] = sizes.max() * (0.2 + cd[k]) * (1 + 2 * chroma[k])

    order2 = _argsort_desc_stable(s_score)
    order2 = order2[:min(max_colors, order2.size)]
    colors = c_color[order2, :]
    counts = c_cnt[order2]

    suggested_tol = np.array([_tol_for(colors, bg, k) for k in range(colors.shape[0])])
    return colors, counts, suggested_tol
