"""Rasterize plot images with exactly known data coordinates.

Used by the browser smoke test so accuracy is *measured* against ground truth
rather than eyeballed, and so no copyrighted paper figure has to be committed to
the repo. Mirrors the intent of the MATLAB package's
``private/digitizer_synthetic_figure.m``.

Three figures, one per thing the app has to get right:

``synthetic_loop``
    A hysteresis loop, the case this tool exists for: closed, self-intersecting,
    two values at the same x. Optionally dashed, which the tracer must rejoin.
``synthetic_markers``
    A scatter of round markers, for the other extraction mode.
``synthetic_loglog``
    A curve on logarithmic axes, where pixel position is linear in
    ``log10(data)`` rather than in the data itself.

All three are drawn into a white page with a black axes box and tick marks, at a
calibration the caller gets back exactly.

``synthetic_marker_matrix`` draws the same scatter over every combination of the
four figure properties a real plot varies independently (marker shape, frame
style, tick direction and gridlines), because what a marker detector gets
wrong is set by those properties rather than by the markers alone.
"""

import numpy as np

WIDTH, HEIGHT = 900, 700
# Plot box in 1-based pixel coords [left, right, top, bottom].
BOX = (110, 850, 60, 620)
# Data range the box spans, for the linear figures.
XLIM = (-12000.0, 12000.0)
YLIM = (-1.4, 1.4)
# ... and for the log-log one. Both axes are decades, as a real log plot's are.
LOG_XLIM = (1.0, 1000.0)
LOG_YLIM = (1.0, 10000.0)


def _frac(v, lim, is_log):
    """Where ``v`` sits across an axis, as a fraction of its span."""
    v = np.asarray(v, dtype=float)
    if is_log:
        lo, hi = np.log10(lim[0]), np.log10(lim[1])
        return (np.log10(v) - lo) / (hi - lo)
    return (v - lim[0]) / (lim[1] - lim[0])


def _projector(xlim=XLIM, ylim=YLIM, log_x=False, log_y=False):
    """A data -> 1-based pixel [x=col, y=row] mapping for one figure's axes."""
    left, right, top, bottom = BOX

    def to_px(x, y):
        return (left + _frac(x, xlim, log_x) * (right - left),
                bottom - _frac(y, ylim, log_y) * (bottom - top))

    return to_px


# The linear projector, which is what the loop and marker figures use.
_to_px = _projector()


def loop_truth(n=720):
    """Ground-truth loop in data units, counter-clockwise from the upper tip.

    An offset-tanh pair: the upper (descending) branch is shifted to +Hc and the
    lower (ascending) branch to -Hc, which is the standard toy hysteresis shape.
    """
    hc, ms, a = 3000.0, 1.2, 2600.0
    h_desc = np.linspace(12000.0, -12000.0, n // 2, endpoint=False)
    h_asc = np.linspace(-12000.0, 12000.0, n // 2, endpoint=False)
    upper = np.column_stack([h_desc, ms * np.tanh((h_desc + hc) / a)])
    lower = np.column_stack([h_asc, ms * np.tanh((h_asc - hc) / a)])
    return np.vstack([upper, lower])


def marker_truth(n=15):
    """Marker centers in data units, left to right: a saturating curve."""
    x = np.linspace(-10000.0, 10000.0, n)
    return np.column_stack([x, 1.15 * np.tanh(x / 3500.0)])


def loglog_truth(n=400):
    """Ground truth for the log-log figure: ``y = x + 10``, curved on log axes.

    Deliberately not a power law, which would plot as a straight line and would
    therefore look the same whether the axes were read as logarithmic or not.
    """
    x = np.logspace(0.0, 3.0, n)
    return np.column_stack([x, x + 10.0])


def _draw_polyline(img, xy, to_px=None, color=(0, 0, 0), width=2, closed=True,
                   dash_on=None, dash_off=None):
    """Rasterize a polyline by dense sampling, so no drawing library is needed.

    With ``dash_on``/``dash_off`` (in pixels) the stroke is broken into dashes,
    measured along cumulative arc length so the pattern stays uniform around
    curves. That is what exercises the tracer's dash-bridging stage.
    """
    to_px = to_px or _to_px
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    px, py = to_px(pts[:, 0], pts[:, 1])
    dashed = dash_on is not None and dash_off is not None
    period = (dash_on + dash_off) if dashed else 0.0
    traveled = 0.0
    for i in range(len(px) - 1):
        seg = np.hypot(px[i + 1] - px[i], py[i + 1] - py[i])
        n = int(max(2, seg * 3))
        ts = np.linspace(0.0, 1.0, n)
        xs = px[i] + (px[i + 1] - px[i]) * ts
        ys = py[i] + (py[i + 1] - py[i]) * ts
        if dashed:
            s = traveled + ts * seg
            keep = (s % period) < dash_on
            xs, ys = xs[keep], ys[keep]
        traveled += seg
        if xs.size:
            _stamp(img, xs, ys, color, width)


def _stamp(img, xs, ys, color, width):
    h, w = img.shape[:2]
    r = width // 2
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            cc = np.clip(np.round(xs).astype(int) - 1 + dx, 0, w - 1)
            rr = np.clip(np.round(ys).astype(int) - 1 + dy, 0, h - 1)
            img[rr, cc] = color


def _draw_disc(img, cx, cy, radius, color=(0, 0, 0)):
    """A filled circle centered on a 1-based pixel position."""
    h, w = img.shape[:2]
    r = int(np.ceil(radius)) + 1
    c0, c1 = max(0, int(cx) - 1 - r), min(w, int(cx) + r)
    r0, r1 = max(0, int(cy) - 1 - r), min(h, int(cy) + r)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    inside = (cols + 1 - cx) ** 2 + (rows + 1 - cy) ** 2 <= radius ** 2
    img[r0:r1, c0:c1][inside] = color


def _draw_ring(img, cx, cy, radius=6.0, stroke=2.0, color=(0, 0, 0)):
    """A hollow circle: the outline only, ``stroke`` pixels thick."""
    h, w = img.shape[:2]
    r = int(np.ceil(radius)) + 1
    c0, c1 = max(0, int(cx) - 1 - r), min(w, int(cx) + r)
    r0, r1 = max(0, int(cy) - 1 - r), min(h, int(cy) + r)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    d2 = (cols + 1 - cx) ** 2 + (rows + 1 - cy) ** 2
    ring = (d2 <= radius ** 2) & (d2 >= (radius - stroke) ** 2)
    img[r0:r1, c0:c1][ring] = color


def _draw_square(img, cx, cy, half=5.0, color=(0, 0, 0)):
    """A filled square of side ``2 * half + 1``, centered on a 1-based position."""
    h, w = img.shape[:2]
    r = int(np.ceil(half)) + 1
    c0, c1 = max(0, int(cx) - 1 - r), min(w, int(cx) + r)
    r0, r1 = max(0, int(cy) - 1 - r), min(h, int(cy) + r)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    inside = (np.abs(cols + 1 - cx) <= half) & (np.abs(rows + 1 - cy) <= half)
    img[r0:r1, c0:c1][inside] = color


def _draw_square_aa(img, cx, cy, half=24.0, color=(255, 0, 0), ss=16):
    """A filled square drawn with area-coverage anti-aliasing.

    :func:`_draw_square` snaps to whole pixels, which is fine for testing that a
    marker is FOUND but useless for testing where its center is reported: a
    hard-edged glyph cannot encode a position to better than about half a pixel,
    so a detector measured against it is being scored on the rasterizer's
    rounding. (Both MATLAB's own marker glyphs and this module's other shapes
    have that property; it is what made the first square-marker accuracy run
    unreadable.) Supersampling each pixel ``ss x ss`` puts the real coverage
    fraction into the anti-aliased rim, which is where the sub-pixel position
    actually lives.
    """
    h, w = img.shape[:2]
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    c0, c1 = max(1, int(np.floor(x0)) - 1), min(w, int(np.ceil(x1)) + 1)
    r0, r1 = max(1, int(np.floor(y0)) - 1), min(h, int(np.ceil(y1)) + 1)
    if c1 < c0 or r1 < r0:
        return
    off = (np.arange(ss) + 0.5) / ss - 0.5
    xs = (np.arange(c0, c1 + 1)[:, None] + off[None, :]).ravel()
    ys = (np.arange(r0, r1 + 1)[:, None] + off[None, :]).ravel()
    ax = ((xs >= x0) & (xs < x1)).reshape(-1, ss).mean(axis=1)
    ay = ((ys >= y0) & (ys < y1)).reshape(-1, ss).mean(axis=1)
    a = np.outer(ay, ax)[:, :, None]
    sl = (slice(r0 - 1, r1), slice(c0 - 1, c1))
    img[sl] = np.clip(np.round(img[sl] * (1 - a) + np.asarray(color, float) * a),
                      0, 255).astype(img.dtype)


def _poly_coverage(shape, cx, cy, radius, sides, rotation, ss=16):
    """Area-coverage of a regular polygon over the pixels it touches.

    Returns ``(r0, r1, c0, c1, alpha)`` in 1-based inclusive pixel coordinates,
    or ``None`` when the polygon falls outside the image. A regular polygon is
    the intersection of ``sides`` half-planes, one per edge, each an inradius
    from the center, so coverage is that test evaluated on an ``ss x ss`` grid
    inside every pixel.
    """
    h, w = shape
    r = radius + 2.0
    c0, c1 = max(1, int(np.floor(cx - r))), min(w, int(np.ceil(cx + r)))
    r0, r1 = max(1, int(np.floor(cy - r))), min(h, int(np.ceil(cy + r)))
    if c1 < c0 or r1 < r0:
        return None
    off = (np.arange(ss) + 0.5) / ss - 0.5
    xs = (np.arange(c0, c1 + 1)[:, None] + off[None, :]).ravel() - cx
    ys = (np.arange(r0, r1 + 1)[:, None] + off[None, :]).ravel() - cy
    dx = xs[None, :]
    dy = ys[:, None]
    inradius = radius * np.cos(np.pi / sides)
    inside = np.ones((ys.size, xs.size), dtype=bool)
    for k in range(sides):
        a = rotation + 2 * np.pi * k / sides
        inside &= (dx * np.cos(a) - dy * np.sin(a)) <= inradius
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    alpha = inside.reshape(nr, ss, nc, ss).mean(axis=(1, 3))
    return r0, r1, c0, c1, alpha


def _draw_polygon_aa(img, cx, cy, radius=24.0, sides=6, rotation=np.pi / 2,
                     color=(255, 0, 0), stroke=None, ss=16):
    """A regular polygon, anti-aliased, centered on an exact sub-pixel position.

    ``stroke=None`` fills it; a number draws only an outline that many pixels
    thick, which is how a published series of open symbols is drawn (hollow
    hexagons, diamonds, triangles and pentagons can share one figure).

    Regular on purpose: for any regular polygon the centroid and the
    circumcenter are the same point, so one ground truth serves a detector that
    averages pixels and one that fits a circle, and the two can be compared.
    """
    got = _poly_coverage(img.shape[:2], cx, cy, radius, sides, rotation, ss)
    if got is None:
        return
    r0, r1, c0, c1, a = got
    if stroke is not None:
        inner = _poly_coverage(img.shape[:2], cx, cy, max(0.5, radius - stroke),
                               sides, rotation, ss)
        if inner is not None:
            ir0, ir1, ic0, ic1, ia = inner
            pad = np.zeros_like(a)
            pad[ir0 - r0:ir1 - r0 + 1, ic0 - c0:ic1 - c0 + 1] = ia
            a = np.clip(a - pad, 0.0, 1.0)
    sl = (slice(r0 - 1, r1), slice(c0 - 1, c1))
    a3 = a[:, :, None]
    img[sl] = np.clip(np.round(img[sl] * (1 - a3) + np.asarray(color, float) * a3),
                      0, 255).astype(img.dtype)


# Sides and the rotation that puts a vertex or a flat edge where the eye expects
# it, for the shapes a published figure actually uses.
def _draw_segment_aa(img, p0, p1, width=3.0, color=(255, 0, 0), ss=16):
    """An anti-aliased line segment, for a connecting line between markers."""
    (x0, y0), (x1, y1) = p0, p1
    h, w = img.shape[:2]
    pad = width + 2
    c0, c1 = max(1, int(min(x0, x1) - pad)), min(w, int(np.ceil(max(x0, x1) + pad)))
    r0, r1 = max(1, int(min(y0, y1) - pad)), min(h, int(np.ceil(max(y0, y1) + pad)))
    if c1 < c0 or r1 < r0:
        return
    off = (np.arange(ss) + 0.5) / ss - 0.5
    xs = (np.arange(c0, c1 + 1)[:, None] + off[None, :]).ravel() - x0
    ys = (np.arange(r0, r1 + 1)[:, None] + off[None, :]).ravel() - y0
    vx, vy = x1 - x0, y1 - y0
    L2 = max(vx * vx + vy * vy, 1e-12)
    t = np.clip((xs[None, :] * vx + ys[:, None] * vy) / L2, 0, 1)
    d = np.hypot(xs[None, :] - t * vx, ys[:, None] - t * vy)
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    a = (d <= width / 2).reshape(nr, ss, nc, ss).mean(axis=(1, 3))[:, :, None]
    sl = (slice(r0 - 1, r1), slice(c0 - 1, c1))
    img[sl] = np.clip(np.round(img[sl] * (1 - a) + np.asarray(color, float) * a),
                      0, 255).astype(img.dtype)


def synthetic_connected_polygons(shape="pentagon", n=13, radius=13.0, stroke=3.0,
                                 line_w=3.0, color=(255, 0, 0)):
    """Open polygon markers strung on a connecting line of their OWN color.

    An anti-aliased counterpart to :func:`synthetic_connected_markers`, whose
    hard-edged rings quantize every centroid to a whole pixel and so cannot
    measure a sub-pixel detector at all. This is a common arrangement in
    published figures: hollow symbols, a line through every one of them, the whole series
    a single connected component, drawn at exact sub-pixel centers.

    Returns ``(rgb, calibration, truth, example_px)``.
    """
    sides, rot = POLY_SHAPES[shape]
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = marker_truth(n)
    P = np.array([_to_px(x, y) for x, y in truth], dtype=float)
    for i in range(len(P) - 1):
        _draw_segment_aa(img, P[i], P[i + 1], width=line_w, color=color)
    for (cx, cy) in P:
        _draw_polygon_aa(img, float(cx), float(cy), radius=radius, sides=sides,
                         rotation=rot, color=color, stroke=stroke)
    ex = [P[n // 2, 0] - radius - 1, P[n // 2, 0] + radius + 1,
          P[n // 2, 1] - radius - 1, P[n // 2, 1] + radius + 1]
    return img, _calibration(_to_px, [[-10000.0, -1.2], [10000.0, 1.2]]), truth, ex


POLY_SHAPES = {
    "triangle": (3, np.pi / 2),
    "diamond": (4, np.pi / 2),
    "square": (4, np.pi / 4),
    "pentagon": (5, np.pi / 2),
    "hexagon": (6, np.pi / 2),
    "circle": (64, 0.0),
}


def synthetic_subpixel_polygons(shape="hexagon", n=8, radius=24.0, stroke=None,
                                grid=True, color=(255, 0, 0)):
    """Regular-polygon markers at exact sub-pixel centers.

    ``(rgb, calibration, truth)``. ``stroke`` draws open symbols instead of
    filled ones.
    """
    sides, rot = POLY_SHAPES[shape]
    img = _blank_page(_to_px, XLIM, YLIM, grid=grid)
    truth = marker_truth(n)
    for x, y in truth:
        cx, cy = _to_px(x, y)
        _draw_polygon_aa(img, float(cx), float(cy), radius=radius, sides=sides,
                         rotation=rot, color=color, stroke=stroke)
    return img, _calibration(_to_px, [[-10000.0, -1.2], [10000.0, 1.2]]), truth


def synthetic_subpixel_squares(n=8, half=24.0, grid=True):
    """Large square markers at exact sub-pixel centers. ``(rgb, calibration, truth)``.

    Few and large, as a sparse published series is drawn, and anti-aliased, so
    the raster genuinely carries the marker centers to a small fraction of a
    pixel and a sub-pixel detector can be measured rather than merely detected.
    """
    img = _blank_page(_to_px, XLIM, YLIM, grid=grid)
    truth = marker_truth(n)
    for x, y in truth:
        cx, cy = _to_px(x, y)
        _draw_square_aa(img, float(cx), float(cy), half=half)
    return img, _calibration(_to_px, [[-10000.0, -1.2], [10000.0, 1.2]]), truth


def _draw_triangle(img, cx, cy, radius=9.0, color=(0, 0, 0)):
    """A filled equilateral triangle pointing up, centered on its own centroid.

    Equilateral on purpose: centroid and circumcenter coincide, so the center a
    detector reports is the same point whether it averaged the marker's pixels
    or fitted a circle to its outline, and one ground truth serves both.
    """
    h, w = img.shape[:2]
    r = int(np.ceil(radius)) + 1
    c0, c1 = max(0, int(cx) - 1 - r), min(w, int(cx) + r)
    r0, r1 = max(0, int(cy) - 1 - r), min(h, int(cy) + r)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    dx = cols + 1 - cx
    dy = rows + 1 - cy
    # Three half-planes at 120 degrees, each an inradius (half the circumradius)
    # from the center; the apex points toward -y, i.e. up the page.
    inradius = radius / 2.0
    inside = np.ones(dx.shape, dtype=bool)
    for angle in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3):
        inside &= (dx * np.cos(angle) - dy * np.sin(angle)) <= inradius
    img[r0:r1, c0:c1][inside] = color


# Every shape a scatter plot might use, drawn to roughly one marker's worth of
# ink each so no method can pass by tuning itself to one size.
MARKER_SHAPES = {
    "disc": lambda img, cx, cy: _draw_disc(img, cx, cy, 6.0),
    "ring": lambda img, cx, cy: _draw_ring(img, cx, cy, 6.0, 2.0),
    "square": lambda img, cx, cy: _draw_square(img, cx, cy, 5.0),
    "triangle": lambda img, cx, cy: _draw_triangle(img, cx, cy, 9.0),
}

FRAME_STYLES = ("box", "spines", "none")
TICK_STYLES = ("in", "out", "none")

TICK_LENGTH = 9
# Gridlines sit in the awkward middle of the gray range on purpose: dark enough
# to be ink to the frame detector, whose first pass thresholds at 0.6 luminance,
# yet far enough from black to stay out of a marker mask at the default
# tolerance. A grid drawn in the markers' own color would be a different test
# entirely: a marker crossed by one is a single component, and no reasoning
# about shape can separate what the figure itself merged.
GRID_GRAY = (128, 128, 128)


def _tick_pixels(to_px, xlim, ylim, log_x=False, log_y=False):
    """Pixel columns and rows the seven ticks per axis fall on."""
    xticks = (np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 7) if log_x
              else np.linspace(xlim[0], xlim[1], 7))
    yticks = (np.logspace(np.log10(ylim[0]), np.log10(ylim[1]), 7) if log_y
              else np.linspace(ylim[0], ylim[1], 7))
    cols = [int(round(to_px(xv, ylim[0])[0])) for xv in xticks]
    rows = [int(round(to_px(xlim[0], yv)[1])) for yv in yticks]
    return cols, rows


def _draw_grid(img, cols, rows):
    left, right, top, bottom = BOX
    for cx in cols:
        img[top - 1:bottom, cx - 1:cx] = GRID_GRAY
    for cy in rows:
        img[cy - 1:cy, left - 1:right] = GRID_GRAY


def _draw_frame(img, style, thickness=2):
    """The axes box, `thickness` pixels of it.

    Two pixels is the ordinary web-resolution frame. Four is what the same
    figure becomes at print resolution, and it is the case ``plot_roi`` has
    to measure rather than assume: a flat 3 px inset is one short of clearing
    a 4 px spine, and leaves a plot-spanning black line inside the region the
    tracer searches.
    """
    left, right, top, bottom = BOX
    t = int(thickness)
    if style == "none":
        return
    if style == "origin":
        # Two axes crossing at the center of the box, spanning it, with no
        # frame: the style of a hysteresis loop drawn about its origin.
        cx, cy = (left + right) // 2, (top + bottom) // 2
        img[top - 1:bottom, cx - 1:cx - 1 + t] = 0
        img[cy - 1:cy - 1 + t, left - 1:right] = 0
        return
    img[top - 1:bottom, left - 1:left - 1 + t] = 0
    img[bottom - t:bottom, left - 1:right] = 0
    if style == "spines":
        return
    img[top - 1:bottom, right - t:right] = 0
    img[top - 1:top - 1 + t, left - 1:right] = 0


def _draw_ticks(img, style, cols, rows, all_sides=True):
    """Tick marks on the edges of the plot box, pointing in or out.

    Drawn on all four edges whatever the frame style is: which edges a figure
    keeps and which way its ticks point are independent choices, and a detector
    must not care about either. With ``all_sides=False`` only the left and
    bottom edges carry ticks, as on most plots with L-shaped axes.
    """
    if style == "none":
        return
    left, right, top, bottom = BOX
    n = TICK_LENGTH
    for cx in cols:
        if style == "in":
            img[bottom - n - 1:bottom - 1, cx - 1:cx + 1] = 0
            if all_sides:
                img[top:top + n, cx - 1:cx + 1] = 0
        else:
            img[bottom:bottom + n, cx - 1:cx + 1] = 0
            if all_sides:
                img[top - n - 1:top - 1, cx - 1:cx + 1] = 0
    for cy in rows:
        if style == "in":
            img[cy - 1:cy + 1, left:left + n] = 0
            if all_sides:
                img[cy - 1:cy + 1, right - n - 1:right - 1] = 0
        else:
            img[cy - 1:cy + 1, left - n - 1:left - 1] = 0
            if all_sides:
                img[cy - 1:cy + 1, right:right + n] = 0


def _blank_page(to_px, xlim, ylim, log_x=False, log_y=False,
                frame="box", ticks="in", grid=False, frame_px=2, tick_sides="all"):
    """A white page carrying everything on a figure except the data itself.

    The furniture matters: the frame detector, the ROI logic and the marker
    mode's near-edge filter all have to cope with it, and a page without it
    would let a regression in any of the three pass unnoticed. Painted in
    drawing order (grid, then frame, then ticks), so the ink on top is the
    ink a plotting tool would leave on top.
    """
    img = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    cols, rows = _tick_pixels(to_px, xlim, ylim, log_x, log_y)
    if grid:
        _draw_grid(img, cols, rows)
    _draw_frame(img, frame, frame_px)
    _draw_ticks(img, ticks, cols, rows, all_sides=tick_sides == "all")
    return img


def _calibration(to_px, ref_data, log_x=False, log_y=False):
    """Two deliberately **non-corner** reference points, as a user would click."""
    ref_data = np.asarray(ref_data, dtype=float)
    rx, ry = to_px(ref_data[:, 0], ref_data[:, 1])
    return {
        "px": np.column_stack([rx, ry]).tolist(),
        "data": ref_data.tolist(),
        "log_x": log_x,
        "log_y": log_y,
    }


def synthetic_loop(dashed=False, frame_px=2):
    """A closed hysteresis loop. Returns ``(rgb, calibration, truth_xy)``.

    With ``dashed=True`` the loop is drawn as a dashed stroke, which the tracer
    must rejoin (``dash_bridge``) before it can be skeletonized into one curve.
    ``frame_px`` thickens the axes box, which is a property of the FIGURE rather
    than of the curve: a thick spine is the same black as the curve, so an ROI
    that fails to clear it hands the tracer a plot-spanning stroke to prefer.
    """
    img = _blank_page(_to_px, XLIM, YLIM, frame_px=frame_px)
    truth = loop_truth()
    if dashed:
        _draw_polyline(img, truth, width=3, closed=True, dash_on=9, dash_off=6)
    else:
        _draw_polyline(img, truth, width=3, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def synthetic_axes_loop(frame="spines", ref=((-4000.0, -0.4), (4000.0, 0.4)),
                        ticks="in", tick_sides="all"):
    """The hysteresis loop on axes drawn as ``frame``. Returns ``(rgb, calibration, truth_xy)``.

    ``frame`` is any style of :func:`_draw_frame`: ``"box"``, ``"spines"``
    (L-shaped axes), ``"origin"`` (axes crossing at the center) or ``"none"``,
    and ``ticks`` any style of :func:`_draw_ticks` (none without a frame), on
    all four sides or, with ``tick_sides="axes"``, on the left and bottom only.
    The loop reaches the left and right edges of the plot, so a region that
    stops short of the plot cuts it. The default reference points sit on inner
    ticks, a third of the way out along each axis.
    """
    if frame in ("none", "origin"):
        ticks = "none"
    img = _blank_page(_to_px, XLIM, YLIM, frame=frame, ticks=ticks, tick_sides=tick_sides)
    truth = loop_truth()
    _draw_polyline(img, truth, width=3, closed=True)
    return img, _calibration(_to_px, [list(p) for p in ref]), truth


def initial_curve_truth(n=360):
    """The curve a demagnetized sample first follows, origin to the +x tip.

    Rises out of the origin and saturates onto the same envelope the loop's
    branches reach, which is the whole difficulty: it does not CROSS the loop,
    it merges into it, so over the last part of its length it and the ascending
    branch are the same ink. Built from the same tanh as ``loop_truth`` with the
    coercive offset taken out, which is what makes them converge.
    """
    hc, ms, a = 3000.0, 1.2, 2600.0
    h = np.linspace(0.0, 12000.0, n)
    # Rises out of the origin and saturates onto the same envelope the branches
    # reach. Deliberately a plain tanh and not a faithful virgin curve: hugging
    # the ascending branch the way a real one does makes the merged stretch so
    # long that the figure stops testing the join and starts testing how well
    # two coincident strokes can be told apart, which is a different question.
    # The physics is checked against a real Jiles-Atherton figure instead.
    return np.column_stack([h, ms * np.tanh(h / a)])


def virgin_curve_truth(n=360):
    """A physically-shaped initial curve: midway at low field, merging at saturation.

    Starts at the origin between the two branches and relaxes onto the ASCENDING
    one, which is the branch a real virgin curve joins: both approach
    saturation from below, while the descending branch is already there.

    Kept separate from :func:`initial_curve_truth`, which the line figure uses.
    Drawn as a stroke this shape runs so close to the ascending branch for so
    long that the two fuse into one ribbon, and the figure stops testing the
    join and starts testing whether coincident strokes can be told apart.
    Markers do not fuse, so the marker figure can afford the faithful shape and
    uses it.
    """
    hc, ms, a = 3000.0, 1.2, 2600.0
    h = np.linspace(0.0, 12000.0, n)
    ascending = ms * np.tanh((h - hc) / a)
    descending = ms * np.tanh((h + hc) / a)
    w = np.tanh(h / a) ** 2                    # 0 at the origin, 1 at saturation
    return np.column_stack([h, (1.0 - w) * 0.5 * (ascending + descending)
                            + w * ascending])


def loop_with_initial_truth():
    """The measurement order: initial curve, then the loop, ending at the tip.

    The initial curve runs out to the tip, the field then sweeps down and back,
    and the run ends where it started saturating. The stretch the initial curve
    shares with the ascending branch is therefore traversed TWICE, and appears
    twice here, which is what an extraction of this figure has to reproduce.
    """
    initial = initial_curve_truth()
    loop = loop_truth()
    return np.vstack([initial, loop, initial[-1:]])


def synthetic_loop_with_initial(width=3):
    """A hysteresis loop drawn together with its initial curve.

    Returns ``(rgb, calibration, truth_xy)`` with the truth in measurement
    order, so the ordering metrics apply to it directly.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    _draw_polyline(img, loop_truth(), width=width, closed=True)
    _draw_polyline(img, initial_curve_truth(), width=width, closed=False)
    return (img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]),
            loop_with_initial_truth())


def synthetic_markers_loop_with_initial(n_loop=40, n_initial=12, radius=6.0):
    """The same figure drawn with discrete symbols instead of a stroke.

    Markers do not fuse the way ink does, so the initial curve stays a separate
    column of symbols right up to where it meets the loop. What has to be got
    right is therefore not the raster but the ORDER: which symbols belong to the
    curve the sample first followed, and that they come first.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    loop = loop_truth()
    initial = virgin_curve_truth()
    lo = loop[np.round(np.linspace(0, len(loop) - 1, n_loop)).astype(int)]
    ini = initial[np.round(np.linspace(0, len(initial) - 1, n_initial + 2)).astype(int)][1:-1]
    for x, y in np.vstack([lo, ini]):
        cx, cy = _to_px(x, y)
        _draw_disc(img, cx, cy, radius)
    truth = np.vstack([ini, lo])
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth, len(ini)


def open_loop_truth(n=720):
    """A loop drawn as an OPEN stroke whose two ends both sit at H = 0.

    The shape a polarization-vs-field figure prints: the trace leaves the virgin
    state at the origin, runs out to +Hmax, round to -Hmax, and comes back up to
    H = 0, where it stops well short of where it began, because the branch it
    returns on is not the one it left on. Topologically an open curve that nearly
    closes, which is what the multivalued mode is for, and the case where cutting
    the sequence anywhere but at an end tears it.

    At +Hmax the outgoing and returning strokes saturate onto each other and
    fuse into a single ribbon: that is the CUSP, where pairing segment ends by
    direction has nothing to choose between, and where a traversal can split in
    two and keep only the longer half. At -Hmax the field stops short
    of saturation, so that turn stays a blunt turn and the drawing keeps the one
    cusp the test is about.
    """
    hc, ms, a, hmax = 3000.0, 1.2, 2600.0, 8000.0
    lower = lambda h: ms * np.tanh((h - hc) / a)     # noqa: E731  ascending branch
    upper = lambda h: ms * np.tanh((h + hc) / a)     # noqa: E731  descending branch
    out = np.linspace(0.0, hmax, n // 4)
    down = np.linspace(hmax, -hmax, n // 2)
    back = np.linspace(-hmax, 0.0, n // 4)
    # The virgin stroke leaves the origin and climbs INSIDE the loop, closing on
    # the descending branch only once both have saturated.
    virgin = ms * np.tanh(out / (0.9 * a))
    return np.vstack([
        np.column_stack([out, virgin]),
        np.column_stack([down, upper(down)]),
        np.column_stack([back, lower(back)]),
    ])


def synthetic_open_loop(width=3):
    """The open loop above, drawn. Returns ``(rgb, calibration, truth_xy)``."""
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = open_loop_truth()
    _draw_polyline(img, truth, width=width, closed=False)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


# A loop whose branches close on each other slowly enough that their strokes
# fuse over a measurable stretch. `loop_truth`'s own shape saturates so hard
# that its branches are a fraction of a pixel apart by the time they merge, so
# any answer at all is "right" there; these constants keep the true separation
# in the 0.7-3 px range over the last fifth of the field, where a wrong answer
# is visible and a right one is checkable.
MERGED_MS, MERGED_HC, MERGED_A = 1.2, 2500.0, 2400.0


def merged_loop_branches(h):
    """True ``(upper, lower)`` M of the merged-tip loop at field ``h``."""
    h = np.asarray(h, dtype=float)
    return (MERGED_MS * np.tanh((h + MERGED_HC) / MERGED_A),
            MERGED_MS * np.tanh((h - MERGED_HC) / MERGED_A))


def merged_loop_truth(n=720):
    """Ground truth for :func:`synthetic_merged_loop`, CCW from the upper tip."""
    h_desc = np.linspace(12000.0, -12000.0, n // 2, endpoint=False)
    h_asc = np.linspace(-12000.0, 12000.0, n // 2, endpoint=False)
    upper, _ = merged_loop_branches(h_desc)
    _, lower = merged_loop_branches(h_asc)
    return np.vstack([np.column_stack([h_desc, upper]),
                      np.column_stack([h_asc, lower])])


def synthetic_merged_loop(width=3):
    """A loop whose two branches fuse into one stroke near saturation.

    The case ``split_merged_branches`` exists for: past about |H| = 8500 the
    branches are closer together than the line is thick, so they rasterize as a
    single ribbon that is visibly thicker than the rest of the curve.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = merged_loop_truth()
    _draw_polyline(img, truth, width=width, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


# A loop whose two branches MEET at each tip, the way a measured loop does, and
# whose tips sit well inside the plot box. `merged_loop_truth` closes its two
# branches onto a vertical segment at +-Hmax that also happens to land on the
# frame, so neither the shape of a real tip nor the ink around one is testable
# there. Here the branch offset is faded out toward the tips instead, which
# gives a genuine cusp: the two branches arrive at one point, from opposite
# directions, and the ink around it is the merged wedge a tracer has to get
# right.
CUSP_MS, CUSP_HC, CUSP_A, CUSP_HMAX = 1.2, 2500.0, 2400.0, 9000.0


def cusp_loop_branch(h, sign):
    """One branch of the cusped loop: offset by +-Hc, closing at +-Hmax."""
    h = np.asarray(h, dtype=float)
    g = np.clip(1.0 - (h / CUSP_HMAX) ** 2, 0.0, 1.0)
    return CUSP_MS * np.tanh((h + sign * CUSP_HC * g) / CUSP_A)


def cusp_loop_truth(n=2000):
    """Ground truth for :func:`synthetic_cusped_loop`, CCW from the upper tip."""
    hd = np.linspace(CUSP_HMAX, -CUSP_HMAX, n // 2, endpoint=False)
    ha = np.linspace(-CUSP_HMAX, CUSP_HMAX, n // 2, endpoint=False)
    return np.vstack([np.column_stack([hd, cusp_loop_branch(hd, +1)]),
                      np.column_stack([ha, cusp_loop_branch(ha, -1)])])


def cusp_loop_tip():
    """The upper tip of that loop, in data units."""
    return np.array([CUSP_HMAX, float(cusp_loop_branch(CUSP_HMAX, +1))])


def synthetic_cusped_loop(width=3):
    """The cusped loop above, drawn. Returns ``(rgb, calibration, truth_xy)``.

    The case tip extension exists for: the last stretch into each tip is one
    fused ribbon, and the tip itself is an end cap that thinning cannot reach.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = cusp_loop_truth()
    _draw_polyline(img, truth, width=width, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def synthetic_markers(n=15, radius=6.0):
    """A scatter of round markers. Returns ``(rgb, calibration, truth_xy)``.

    Well separated on purpose: this exists to check that marker mode works
    through the UI at all, not to re-test the overlap handling the parity
    fixtures already cover.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = marker_truth(n)
    for x, y in truth:
        cx, cy = _to_px(x, y)
        _draw_disc(img, float(cx), float(cy), radius)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def sweep_truth(n=24):
    """Marker centers along an OPEN curve that doubles back, in path order.

    A 300-degree arc: the shape an impedance sweep prints, and the one the
    multivalued mode exists for. Two properties make it the case that catches an
    ordering bug and a plain scatter does not. It is multivalued in x AND in y,
    so no sort orders it; and neither of its two ends is the point nearest a
    corner of its own bounding box, so a walk seeded at a corner starts in the
    MIDDLE of the curve, which is where a one-directional walk has to jump.
    """
    t = np.linspace(np.pi / 3, -4 * np.pi / 3, n)
    return np.column_stack([-2000.0 + 6500.0 * np.cos(t), 0.15 + 0.95 * np.sin(t)])


def synthetic_sweep_markers(n=24, radius=6.0):
    """The sweep above, drawn as markers. Returns ``(rgb, calibration, truth)``."""
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = sweep_truth(n)
    for x, y in truth:
        cx, cy = _to_px(x, y)
        _draw_disc(img, float(cx), float(cy), radius)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def synthetic_marker_matrix(shape="disc", frame="box", ticks="in", grid=False,
                            n=15):
    """One cell of the figure-shape matrix. Returns ``(rgb, calibration, truth)``.

    The same scatter every time; what varies is the figure around it. The
    reference points are wide apart rather than near the middle of the plot,
    which is how a figure without frame or axis lines has to be calibrated: with
    nothing to detect, the ROI falls back to the reference points' own bounding
    box, and points picked near the center would put most of the data outside it.
    """
    img = _blank_page(_to_px, XLIM, YLIM, frame=frame, ticks=ticks, grid=grid)
    truth = marker_truth(n)
    draw = MARKER_SHAPES[shape]
    for x, y in truth:
        cx, cy = _to_px(x, y)
        draw(img, float(cx), float(cy))
    return img, _calibration(_to_px, [[-10000.0, -1.2], [10000.0, 1.2]]), truth


# Where to draw the covering strokes so that they cut both branches of a tip.
RED_CROSSINGS = [(-7000.0, 7000.0), (-8000.0, -2000.0, 2000.0, 8000.0)]


def synthetic_occluded_loop(n_crossings=5, width=3, at=None):
    """A hysteresis loop with other curves drawn over it.

    The ordinary situation in a multi-curve figure: whatever was plotted last
    covers what came before, so the curve underneath is simply absent from the
    image wherever they cross. Its color mask comes back in pieces and the
    tracer, which keeps the largest, stops at the first crossing.

    The crossings are drawn in a color of their own, so the gaps they leave
    are full of ink rather than blank page. That is the whole distinction
    between this and a dashed line.

    Returns ``(rgb, calibration, truth_xy)``.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = loop_truth()
    _draw_polyline(img, truth, width=3, closed=True)

    # Steep, near-vertical strokes crossing the loop's flanks, which is where a
    # second data curve in the same axes would cut it.
    left, right, top, bottom = BOX
    if at is None:
        at = [XLIM[0] + (k + 1) * (XLIM[1] - XLIM[0]) / (n_crossings + 1)
              for k in range(n_crossings)]
    for x in at:
        over = np.column_stack([[x - 1500.0, x + 1500.0], [YLIM[0] * 0.95, YLIM[1] * 0.95]])
        _draw_polyline(img, over, width=width, closed=False, color=(200, 30, 30))
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def synthetic_connected_markers(n=13, radius=9.0, stroke=2, overlap=False):
    """Markers strung on a connecting line **of their own color**.

    The case no auto-cropped template can start from: line and symbols fuse into
    one connected component that spans the whole curve, so it is neither
    marker-sized nor marker-shaped and there is no typical instance to crop.
    ``detect_markers`` needs ``opts['template_px']`` (a rectangle a user drew
    around one symbol) to have anything to look for.

    The figure also carries a **legend key**: the same marker on a short stub of
    line, off in a corner and disconnected from the data. It is what a user
    naturally reaches for when asked to point at "one marker", and it is a
    genuinely different object to the detector, being its own small component
    where the data is one huge one.

    With ``overlap`` a second row of markers is drawn half a diameter off the
    first, so every marker is partly covered by a neighbor. That is what a
    masked template is for: with the example's background carried along, the
    neighbor lands in it and counts against the match.

    Returns ``(rgb, calibration, truth_xy, example_px, legend_px)``, the last
    two being rectangles in ``[xmin, xmax, ymin, ymax]``.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = marker_truth(n)
    if overlap:
        shift = np.array([(truth[1, 0] - truth[0, 0]) * 0.35, 0.0])
        truth = np.vstack([truth, truth[:-1] + shift])
        truth = truth[np.argsort(truth[:, 0], kind="stable")]
    _draw_polyline(img, marker_truth(n), width=stroke, closed=False)
    for x, y in truth:
        cx, cy = _to_px(x, y)
        _draw_disc(img, float(cx), float(cy), radius)

    def box_at(x, y):
        cx, cy = _to_px(x, y)
        half = radius + 3
        return [float(cx - half), float(cx + half), float(cy - half), float(cy + half)]

    # The legend key, near the top-left inside the frame, well clear of the data.
    lx, ly = -9000.0, 1.25
    kx, ky = _to_px(lx, ly)
    _stamp(img, np.linspace(kx - 22, kx + 22, 90), np.full(90, ky), (0, 0, 0), stroke)
    _draw_disc(img, float(kx), float(ky), radius)

    return (img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth,
            box_at(*truth[len(truth) // 2]), box_at(lx, ly))


def synthetic_crowded_markers(radius=9.0, stroke=2.0):
    """Hollow rings, most standing apart, ten of them fused into one body.

    The shape of a hysteresis loop drawn with symbols: sparse where the sample
    saturates, and through the middle a run of rings so tightly spaced that the
    color mask returns them as a single connected object many markers long.

    The first of the separated rings is left only a couple of pixels clear of
    that run, because the template method crops its seed from a marker-sized
    component and this one is the seed. A template-sized window around it
    therefore holds the run as well, the arrangement that defeats a false-peak
    gate comparing the largest marker body near each peak against the largest
    near the seed: near the seed that is the run rather than the ring.

    Returns ``(rgb, calibration, apart_xy, crowd_xy)``. Only the separated
    centers are worth asserting on: the run's rings overlap far too heavily for
    any detector to place them individually, which is the point of drawing it.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    # Ten rings half a diameter apart, so each overlaps the next. The run starts
    # two pixels below the seed ring: near enough that a template-sized window
    # around the seed reaches into it, clear enough that the two stay separate
    # components.
    crowd = np.column_stack([np.full(10, -9000.0), 0.855 - 0.05 * np.arange(10)])
    # Four x positions, six thousand apart, so every ring lands on the pixel
    # grid the same way and they all come out the same size. The seed is picked
    # as the marker-sized component nearest the median size, and a tie there
    # goes to the first one the labeler reached, so with the sizes equal the
    # seed is the topmost of the leftmost column, the ring beside the run.
    apart = np.array([
        [-9000.0, 0.95],                                  # the seed, beside the run
        [-9000.0, -0.90], [-3000.0, 0.70], [-3000.0, 0.10], [-3000.0, -0.50],
        [3000.0, 0.95], [3000.0, -0.75], [9000.0, 0.35], [9000.0, -0.95],
    ])
    for x, y in np.vstack([apart, crowd]):
        cx, cy = _to_px(x, y)
        _draw_ring(img, float(cx), float(cy), radius, stroke)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), apart, crowd


def furniture_mask(frame="box", ticks="in", grid=False):
    """Where the ink that is *not* a marker sits, for one matrix cell.

    Simply the page before any marker is drawn on it, which is exactly the set
    of pixels a detector must never report a point at.
    """
    page = _blank_page(_to_px, XLIM, YLIM, frame=frame, ticks=ticks, grid=grid)
    return (page != 255).any(axis=2)


def synthetic_loglog():
    """A curve on log-log axes. Returns ``(rgb, calibration, truth_xy)``.

    Pixel position is linear in ``log10(data)`` here, so a calibration read as
    linear puts every extracted point somewhere plausible and wrong, which is
    exactly the failure this figure exists to catch.
    """
    to_px = _projector(LOG_XLIM, LOG_YLIM, log_x=True, log_y=True)
    img = _blank_page(to_px, LOG_XLIM, LOG_YLIM, log_x=True, log_y=True)
    truth = loglog_truth()
    _draw_polyline(img, truth, to_px=to_px, width=3, closed=False)
    calibration = _calibration(to_px, [[10.0, 100.0], [100.0, 1000.0]],
                               log_x=True, log_y=True)
    return img, calibration, truth


_FIGURES = {
    "loop": synthetic_loop,
    "markers": synthetic_markers,
    "loglog": synthetic_loglog,
}


def save_png(path, which="loop"):
    """Write one figure and return its ``(calibration, truth)``."""
    from PIL import Image

    img, calibration, truth = _FIGURES[which]()
    Image.fromarray(img).save(path)
    return calibration, truth


if __name__ == "__main__":
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "loop"
    out = sys.argv[2] if len(sys.argv) > 2 else f"synthetic_{which}.png"
    calib, _ = save_png(out, which)
    print(f"Wrote {out}")
    print("calibration:", calib)


def lissajous_truth(a=1, b=2, phi=0.0, n=4000):
    """A Lissajous figure in data units: the cleanest closed self-crossing curve.

    ``x = sin(a t + phi)``, ``y = sin(b t)``, scaled onto the figure's axes. The
    ratio ``b:a`` sets how many times the curve crosses itself, which is exactly
    the property the traversal has to survive, and it can be turned up one
    crossing at a time without changing anything else about the figure.

    ``a=1, b=2`` is the figure-eight: ONE crossing, and the whole topology hangs
    on it. Resolve it as a turn rather than straight through and the curve
    closes into two lobes instead of one loop, so the trace comes back as
    exactly half the figure, which is what makes it the sharpest test here.
    A curve with many crossings hides the same error, because misreading one of
    ten splits off a sliver the longest-cycle rule still discards correctly.
    """
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xmid, xamp = np.mean(XLIM), 0.82 * (XLIM[1] - XLIM[0]) / 2.0
    ymid, yamp = np.mean(YLIM), 0.82 * (YLIM[1] - YLIM[0]) / 2.0
    return np.column_stack([xmid + xamp * np.sin(a * t + phi),
                            ymid + yamp * np.sin(b * t)])


def synthetic_lissajous(a=1, b=2, phi=0.0, width=3, dashed=False):
    """A Lissajous figure on a normal page. Returns ``(rgb, calibration, truth_xy)``.

    With ``dashed=True`` it is drawn in 9 px dashes 6 px apart, so that dashes
    run together where the curve crosses itself.
    """
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = lissajous_truth(a, b, phi)
    if dashed:
        _draw_polyline(img, truth, width=width, closed=True, dash_on=9, dash_off=6)
    else:
        _draw_polyline(img, truth, width=width, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def synthetic_small_dashed(truth, width=5, dash_on=20, dash_off=15, scale=4):
    """A dashed curve on a page ``scale`` times smaller. Returns ``(rgb, calibration)``.

    Drawn at full size and averaged down ``scale`` x ``scale``, so every dash
    is a small anti-aliased piece of a few pixels, smaller than the tracer's
    usual size floor for specks.
    """
    img = _blank_page(_to_px, XLIM, YLIM, frame_px=2 * scale)
    _draw_polyline(img, truth, width=width, closed=True, dash_on=dash_on, dash_off=dash_off)
    h, w = HEIGHT // scale, WIDTH // scale
    img = img[:h * scale, :w * scale].reshape(h, scale, w, scale, 3).mean(axis=(1, 3))
    calibration = _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]])
    calibration["px"] = ((np.asarray(calibration["px"]) - 0.5) / scale + 0.5).tolist()
    return np.round(img).astype(np.uint8), calibration


def lissajous_open_truth(a, b, phi, n=4000):
    """The open curve a Lissajous figure is drawn as when it retraces itself.

    At the phases where ``phi = pi (b - a) / (2 b)`` modulo ``pi / b``, the point
    runs to an end, stops, and comes back over the same stroke. The drawing is an
    open curve that crosses itself, with two ends, and one half of the period
    walks it once. The closed parametrization is not something a figure shows.
    """
    full = lissajous_truth(a, b, phi, n)
    span = np.ptp(full, axis=0)
    wrapped = np.vstack([full[-1:], full, full[:1]]) / span
    speed = np.hypot(*np.gradient(wrapped, axis=0)[1:-1].T)
    return np.roll(full, -int(np.argmin(speed)), axis=0)[:n // 2 + 1]


def squashed_eight_truth(k, n=4000):
    """A figure-eight whose height, and so whose crossing angle, ``k`` sets."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([0.82 * XLIM[1] * np.sin(t), k * YLIM[1] * np.sin(2 * t)])


def synthetic_squashed_eight(k, width=3):
    """The figure-eight above, drawn. Returns ``(rgb, calibration, truth_xy)``."""
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = squashed_eight_truth(k)
    _draw_polyline(img, truth, width=width, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def alpha_truth(n=3000):
    """An open curve with one loop in it: two ends and one crossing."""
    t = np.linspace(-1.35, 1.35, n)
    return np.column_stack([0.75 * XLIM[1] * (t ** 2 - 0.9),
                            0.7 * YLIM[1] * (t ** 3 - t)])


def synthetic_alpha(width=3):
    """The open self-crossing curve above, drawn."""
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = alpha_truth()
    _draw_polyline(img, truth, width=width, closed=False)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth


def slim_loop_truth(hc, n=3000):
    """A loop whose branches meet at each tip, ``hc`` setting how far they open."""
    h = np.linspace(1.0, -1.0, n // 2, endpoint=False)
    f = 1.0 - h ** 2
    upper = np.column_stack([h, np.tanh((h + hc * f) / 0.6)])
    lower = np.column_stack([-h, np.tanh((-h - hc * f) / 0.6)])
    return np.vstack([upper, lower]) * [0.82 * XLIM[1], 0.85 * YLIM[1]]


def synthetic_slim_loop(hc, width=4):
    """The slim loop above, drawn. Returns ``(rgb, calibration, truth_xy)``."""
    img = _blank_page(_to_px, XLIM, YLIM)
    truth = slim_loop_truth(hc)
    _draw_polyline(img, truth, width=width, closed=True)
    return img, _calibration(_to_px, [[-6000.0, -0.7], [6000.0, 0.7]]), truth
