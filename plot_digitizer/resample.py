"""Equal-arc-length resampling. Linear-branch port of bundled ``interparc``.

``digitizer_trace_curve`` always calls ``interparc(..., 'linear')``, so only the
linear branch is reproduced: piecewise-linear interpolation of the polyline
against its cumulative chord length. This matches interparc's *linear* spacing
exactly; a spline would change the geometry and must not be substituted.
"""

import numpy as np


def interparc_linear(t, px, py):
    """Interpolate ``(px, py)`` at fractional arc-length positions ``t`` in [0, 1].

    ``t`` may be a scalar integer >= 2 (that many equally spaced points) or an
    array of fractions in [0, 1]. Returns an ``(len(t), 2)`` array ``[x, y]``.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
    if t.size == 1 and t[0] > 1 and float(t[0]).is_integer():
        t = np.linspace(0.0, 1.0, int(t[0]))
    elif np.any(t < 0) or np.any(t > 1):
        raise ValueError("All elements of t must be 0 <= t <= 1")

    px = np.asarray(px, dtype=float).ravel()
    py = np.asarray(py, dtype=float).ravel()
    n = px.size
    if n < 2 or py.size != n:
        raise ValueError("px and py must be vectors of the same length >= 2")
    if not np.isfinite(px).all() or not np.isfinite(py).all():
        raise ValueError("px and py must contain only finite values.")
    pxy = np.column_stack([px, py])

    # Every position along the curve is a fraction of its total length, so a
    # polyline of zero length has none to divide by.
    chordlen = np.sqrt(np.sum(np.diff(pxy, axis=0) ** 2, axis=1))
    total_length = chordlen.sum()
    if not np.isfinite(total_length) or total_length <= 0:
        raise ValueError("The polyline must contain at least two distinct points.")
    chordlen = chordlen / total_length
    cumarc = np.concatenate([[0.0], np.cumsum(chordlen)])  # length n

    # MATLAB: [~, tbins] = histc(t, cumarc); 1-based bin s.t. cumarc(k) <= t < cumarc(k+1)
    tbins = np.digitize(t, cumarc, right=False)  # 0..n; equals histc bin for interior t
    tbins[(tbins <= 0) | (t <= 0)] = 1
    tbins[(tbins >= n) | (t >= 1)] = n - 1

    # A repeated point makes a segment with no length, and the clamps above put
    # t = 0 and t = 1 inside one when it is the polyline's first or last. It has
    # no interior to interpolate, so the position in it is its own start; the
    # division would read 0/0 and take that end point out as NaN. Every
    # segment of real length divides by its own length.
    segment = chordlen[tbins - 1]
    degenerate = segment <= 0
    s = (t - cumarc[tbins - 1]) / np.where(degenerate, 1.0, segment)
    s[degenerate] = 0.0
    pt = pxy[tbins - 1, :] + (pxy[tbins, :] - pxy[tbins - 1, :]) * s[:, None]
    return pt
