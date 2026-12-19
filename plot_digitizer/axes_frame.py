"""Locate a solid rectangular axes box. Port of ``digitizer_detect_axes_frame.m``.

Returns ``frame_px = [left, right, top, bottom]`` in **1-based** pixel
coordinates (columns for left/right, rows for top/bottom), matching MATLAB, or
``None`` if no plausible box is found.
"""

import numpy as np

from ._matlab import luminance, mround, unique_stable


def detect_axes_frame(rgb, opts=None):
    d = {"dark_threshold": 0.6, "frame_frac": 0.7, "min_box_frac": 0.3}
    if opts:
        for k, v in opts.items():
            if v is not None:
                d[k] = v

    gray = luminance(rgb)
    H, W = gray.shape

    thresholds = unique_stable([d["dark_threshold"], 0.85])
    h5 = int(mround(0.05 * H))
    w5 = int(mround(0.05 * W))
    for thr in thresholds:
        dark = gray < thr

        # Strip solid dark bars touching the image border (scan artifacts).
        r = 1
        while r <= h5 and dark[r - 1, :].mean() > 0.5:
            dark[r - 1, :] = False
            r += 1
        r = H
        while r >= H - h5 and dark[r - 1, :].mean() > 0.5:
            dark[r - 1, :] = False
            r -= 1
        c = 1
        while c <= w5 and dark[:, c - 1].mean() > 0.5:
            dark[:, c - 1] = False
            c += 1
        c = W
        while c >= W - w5 and dark[:, c - 1].mean() > 0.5:
            dark[:, c - 1] = False
            c -= 1

        colc = dark.sum(axis=0)
        rowc = dark.sum(axis=1)
        if colc.max() == 0 or rowc.max() == 0:
            continue
        fc = np.flatnonzero(colc > d["frame_frac"] * colc.max())
        fr = np.flatnonzero(rowc > d["frame_frac"] * rowc.max())
        if fc.size == 0 or fr.size == 0:
            continue
        left = int(fc[0]) + 1
        right = int(fc[-1]) + 1
        top = int(fr[0]) + 1
        bottom = int(fr[-1]) + 1
        if (right - left) > d["min_box_frac"] * W and (bottom - top) > d["min_box_frac"] * H:
            return np.array([left, right, top, bottom], dtype=float), True

    return None, False
