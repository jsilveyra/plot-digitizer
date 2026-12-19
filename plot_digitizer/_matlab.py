"""Small helpers that reproduce MATLAB semantics exactly (rounding, image scaling)."""

import numpy as np


def mround(x):
    """MATLAB ``round``: round half away from zero (numpy's ``rint`` rounds half to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def mround_int(x):
    return int(mround(x))


def to_unit(rgb):
    """Scale an image to double in [0, 1] the way MATLAB's digitizer code does."""
    rgb = np.asarray(rgb)
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float64) / 255.0
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float64) / 65535.0
    return np.clip(rgb.astype(np.float64), 0.0, 1.0)


def luminance(rgb):
    """Rec.601 luminance in [0, 1] (``0.299 R + 0.587 G + 0.114 B``)."""
    img = to_unit(rgb)
    if img.ndim == 2:
        return img
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def unique_stable(seq):
    """MATLAB ``unique(x, 'stable')``: unique values in first-appearance order."""
    seen = []
    for v in seq:
        if v not in seen:
            seen.append(v)
    return seen
