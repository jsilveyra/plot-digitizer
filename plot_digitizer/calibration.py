"""Pixel<->data affine maps from reference points.

Port of ``digitizer_calibration_maps.m``. Pixel position is linear per axis;
when ``log_x`` / ``log_y`` is set that axis is linear in ``log10(data)`` instead.

Two shapes of calibration are accepted. **Two** reference points, each of known
X and Y, is the usual one. **Four** points covers a figure that prints no point
whose two coordinates are both known: the first two fix X (their pixel column
and their X value are read, their Y ignored) and the last two fix Y.
"""

import numpy as np

_EPS = np.finfo(float).eps


def calibration_maps(calibration):
    """Return ``(map_x, map_y, inv_x, inv_y)`` closures.

    Parameters
    ----------
    calibration : mapping
        ``px``   -> ``[[px1_x, px1_y], ...]`` (x=column, y=row), 2 or 4 rows
        ``data`` -> ``[[x1, y1], ...]``, the same number of rows
        ``log_x`` / ``log_y`` -> optional bool (default False).

    ``map_x`` / ``map_y`` map pixel -> data (per axis); ``inv_x`` / ``inv_y``
    map data -> pixel. Axis-aligned axes assumed. With two points they must
    differ in both pixel x and pixel y; with four, the X pair must differ in
    pixel x and the Y pair in pixel y, and the unused coordinate of each may be
    anything, ``NaN`` included.
    """
    px = np.asarray(calibration["px"], dtype=float)
    dat = np.asarray(calibration["data"], dtype=float)
    log_x = bool(calibration.get("log_x", False)) if hasattr(calibration, "get") else bool(
        getattr(calibration, "log_x", False)
    )
    log_y = bool(calibration.get("log_y", False)) if hasattr(calibration, "get") else bool(
        getattr(calibration, "log_y", False)
    )

    if px.ndim != 2 or px.shape[1] != 2 or px.shape != dat.shape or px.shape[0] not in (2, 4):
        raise ValueError("A calibration needs either two reference points or four.")

    if px.shape[0] == 4:
        ax, bx = _axis_fit(
            px[0:2, 0], dat[0:2, 0], log_x, "X",
            "The two X reference points must differ in horizontal pixel position.",
            "The two X reference points must have different X values.",
        )
        ay, by = _axis_fit(
            px[2:4, 1], dat[2:4, 1], log_y, "Y",
            "The two Y reference points must differ in vertical pixel position.",
            "The two Y reference points must have different Y values.",
        )
    else:
        if abs(px[1, 0] - px[0, 0]) < _EPS or abs(px[1, 1] - px[0, 1]) < _EPS:
            raise ValueError(
                "The two calibration points must differ in both horizontal and "
                "vertical pixel position."
            )

        dx = _log_values(dat[:, 0], log_x, "X")
        dy = _log_values(dat[:, 1], log_y, "Y")
        if abs(dx[1] - dx[0]) < _EPS or abs(dy[1] - dy[0]) < _EPS:
            raise ValueError(
                "The two calibration points must have different X values and different Y values."
            )

        ax = (dx[1] - dx[0]) / (px[1, 0] - px[0, 0])
        bx = dx[0] - ax * px[0, 0]
        ay = (dy[1] - dy[0]) / (px[1, 1] - px[0, 1])
        by = dy[0] - ay * px[0, 1]

    if log_x:
        map_x = lambda p: 10.0 ** (ax * np.asarray(p, dtype=float) + bx)
        inv_x = lambda v: _inverse_log(v, ax, bx, "X")
    else:
        map_x = lambda p: ax * np.asarray(p, dtype=float) + bx
        inv_x = lambda v: (np.asarray(v, dtype=float) - bx) / ax
    if log_y:
        map_y = lambda p: 10.0 ** (ay * np.asarray(p, dtype=float) + by)
        inv_y = lambda v: _inverse_log(v, ay, by, "Y")
    else:
        map_y = lambda p: ay * np.asarray(p, dtype=float) + by
        inv_y = lambda v: (np.asarray(v, dtype=float) - by) / ay

    return map_x, map_y, inv_x, inv_y


def _inverse_log(values, slope, intercept, axis):
    """Pixel position of data values on a log axis, which log10 cannot place
    unless they are positive."""
    values = np.asarray(values, dtype=float)
    if np.any(values <= 0):
        raise ValueError(f"Log-scale {axis} coordinates must be positive.")
    return (np.log10(values) - intercept) / slope


def _log_values(values, use_log, axis):
    """The two reference values of one axis, in the space the map is linear in."""
    v = np.asarray(values, dtype=float).copy()
    if use_log:
        if np.any(v <= 0):
            raise ValueError(
                f"Log-scale {axis} requires both {axis} reference values to be positive."
            )
        v = np.log10(v)
    return v


def _axis_fit(pixels, values, use_log, axis, pixel_complaint, value_complaint):
    """Slope and intercept of one axis from its own pair of reference points.

    Each shape of calibration has its own wording: a two-point one fails as a
    pair, since neither point alone fixes an axis, while a four-point one fails
    on the axis whose pair is degenerate.
    """
    if abs(pixels[1] - pixels[0]) < _EPS:
        raise ValueError(pixel_complaint)
    v = _log_values(values, use_log, axis)
    if abs(v[1] - v[0]) < _EPS:
        raise ValueError(value_complaint)
    a = (v[1] - v[0]) / (pixels[1] - pixels[0])
    return a, v[0] - a * pixels[0]
