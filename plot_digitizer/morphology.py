"""3x3 binary dilation, in plain numpy.

The equivalent of ``imdilate`` with a 3x3 structuring element, without the
Image Processing Toolbox or scipy: four shifted whole-array operations rather
than a neighborhood loop.

The row pass reads the input and the column pass reads its own partial result,
which is what makes it separable: after both, every pixel has seen all eight of
its neighbors. This is the arrangement ``digitizer_trace_curve.m`` and the
marker detector use, and the parity fixtures pin it, so the order of the four
statements is not free to change.
"""

import numpy as np

from .connected_components import connected_components

__all__ = ["dilate3", "fill_pinholes"]


def dilate3(mask):
    """Grow ``mask`` by one pixel in all eight directions."""
    m = np.asarray(mask) != 0
    h, w = m.shape
    out = m.copy()
    out[1:h, :] = out[1:h, :] | m[0:h - 1, :]
    out[0:h - 1, :] = out[0:h - 1, :] | m[1:h, :]
    out[:, 1:w] = out[:, 1:w] | out[:, 0:w - 1]
    out[:, 0:w - 1] = out[:, 0:w - 1] | out[:, 1:w]
    return out


def fill_pinholes(mask, max_area):
    """Fill the background specks of at most ``max_area`` pixels inside a mask.

    Where two strokes come together, anti-aliasing leaves specks of background
    trapped in the ink between them. Each one thins into a ring around itself,
    several of them into a ladder, and a path through the ink has no reason to
    take one side of a speck rather than the other.
    """
    m = np.asarray(mask, dtype=bool)
    # A speck that small has no pixel farther from the ink than the root of its
    # area, so only the background that close is labeled; labeling the whole
    # page costs more than everything else the tracer does.
    grown = m
    for _ in range(int(np.ceil(np.sqrt(max(max_area, 0.0))))):
        grown = dilate3(grown)
    near = grown & ~m
    if not near.any():
        return m.copy()
    labels, sizes = connected_components(near, 4)
    # What touches the page beyond is not enclosed.
    page = ~grown
    beside = np.zeros_like(page)
    beside[1:, :] |= page[:-1, :]
    beside[:-1, :] |= page[1:, :]
    beside[:, 1:] |= page[:, :-1]
    beside[:, :-1] |= page[:, 1:]
    open_ids = np.unique(labels[beside & near])
    ok = sizes <= max_area
    ok[open_ids[open_ids > 0] - 1] = False
    h, w = m.shape
    edge = np.unique(np.concatenate([labels[0, :], labels[h - 1, :],
                                     labels[:, 0], labels[:, w - 1]]))
    ok[edge[edge > 0] - 1] = False
    if not ok.any():
        return m.copy()
    return m | np.isin(labels, np.flatnonzero(ok) + 1)
