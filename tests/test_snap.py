"""Does clicking near a gridline put the reference point on it?

Calibration is the measurement everything else is quoted against. A reference
point a few pixels out tilts every extracted value by the same few pixels, and
nothing downstream can see that it happened.

So the snap has one job, and it is not "move the point somewhere plausible".
Three things are asked of it here, in the order they matter. It must never
leave the point further from what was aimed at than the click already was.
Clicks around one gridline must all land on the same spot, or the marker
visibly wanders. And on paper with nothing straight in range it must do
nothing at all.

A centroid of the dark pixels in the window fails all three. A line spanning the
window has its centroid in the middle of the window, which is where the click
already was, so such a snap only goes halfway; darkness measured against a fixed
gray scores nothing for a pale gridline while the black data curve pulls the
point onto itself. Clicking near a corner of the axes box, it moves the point
away from the corner more often than toward it: 232 times in 400.
"""

import numpy as np
import pytest

from plot_digitizer.web_api import SESSION, snap_to_gridline
from synthetic_figure import (BOX, GRID_GRAY, XLIM, YLIM, _blank_page,
                              _draw_polyline, _tick_pixels, _to_px, loop_truth)

# A pale grid is the case a centroid snap cannot see at all.
SHADES = [(128, 128, 128), (205, 205, 205)]


def _page(shade=GRID_GRAY, curve=True):
    import synthetic_figure as sf

    was, sf.GRID_GRAY = sf.GRID_GRAY, shade
    try:
        img = _blank_page(_to_px, XLIM, YLIM, grid=True)
    finally:
        sf.GRID_GRAY = was
    if curve:
        _draw_polyline(img, loop_truth(), to_px=_to_px, width=3, closed=True)
    return img


@pytest.fixture
def figure(request):
    shade, curve = getattr(request, "param", (GRID_GRAY, True))
    SESSION.img = _page(shade, curve)
    yield SESSION.img
    SESSION.img = None


def _snap(x, y):
    return np.array(snap_to_gridline(x, y)["px"], dtype=float)


def _crossings():
    cols, rows = _tick_pixels(_to_px, XLIM, YLIM)
    return [(c, r) for c in cols[1:-1] for r in rows[1:-1]]


def _ticks():
    cols, rows = _tick_pixels(_to_px, XLIM, YLIM)
    left, _, _, bottom = BOX
    return [(c, bottom) for c in cols[1:-1]] + [(left, r) for r in rows[1:-1]]


def _corners():
    left, right, top, bottom = BOX
    return [(left, bottom), (right, top), (left, top), (right, bottom)]


def _aimed_clicks(targets, seed, n=12, reach=6.0):
    """Clicks scattered around each target, as ``(target, click)`` pairs."""
    rng = np.random.default_rng(seed)
    for t in targets:
        for dx, dy in rng.uniform(-reach, reach, (n, 2)):
            yield np.array(t, dtype=float), np.array([t[0] + dx, t[1] + dy])


@pytest.mark.parametrize("shade", SHADES, ids=["mid gray", "pale"])
@pytest.mark.parametrize("curve", [True, False], ids=["with a curve", "bare grid"])
@pytest.mark.parametrize("what,targets",
                         [("crossings", _crossings), ("ticks", _ticks),
                          ("corners", _corners)])
def test_the_snap_never_leaves_the_point_further_out(shade, curve, what, targets):
    """A snap must never leave a click further from its target than it started.

    The half-pixel of slack is the drawn line's own center: a line two pixels
    wide has its center half a pixel off the integer the figure was drawn from,
    which is where the snap correctly lands.
    """
    SESSION.img = _page(shade, curve)
    try:
        worst = -np.inf
        for target, click in _aimed_clicks(targets(), seed=12):
            before = float(np.hypot(*(click - target)))
            after = float(np.hypot(*(_snap(*click) - target)))
            worst = max(worst, after - before)
        assert worst < 0.6, f"a click ended up {worst:.2f} px further out than it started"
    finally:
        SESSION.img = None


@pytest.mark.parametrize("figure", [(s, False) for s in SHADES], indirect=True,
                         ids=["mid gray", "pale"])
def test_a_click_near_a_crossing_lands_on_it(figure):
    """With nothing else in range, to the pixel the gridlines were drawn on."""
    worst = max(float(np.hypot(*(_snap(*click) - target)))
                for target, click in _aimed_clicks(_crossings(), seed=5))
    assert worst < 0.6, f"worst landing is {worst:.2f} px from the crossing"


@pytest.mark.parametrize("figure", [(s, False) for s in SHADES], indirect=True,
                         ids=["mid gray", "pale"])
def test_clicks_around_one_crossing_all_land_together(figure):
    """The marker must not wander between two clicks aimed at the same place."""
    rng = np.random.default_rng(4)
    for target in _crossings():
        landed = np.array([_snap(target[0] + dx, target[1] + dy)
                           for dx, dy in rng.uniform(-6, 6, (24, 2))])
        spread = float(np.hypot(*(landed - landed.mean(axis=0)).T).max())
        assert spread < 0.5, f"clicks around {target} landed {spread:.2f} px apart"


def test_a_tick_and_a_corner_are_found_to_within_a_pixel(figure):
    """The two places a reference value is actually known and clicked."""
    for what, targets in (("tick", _ticks()), ("corner", _corners())):
        worst = max(float(np.hypot(*(_snap(*click) - target)))
                    for target, click in _aimed_clicks(targets, seed=6))
        assert worst < 1.0, f"worst {what} landing is {worst:.2f} px out"


def test_a_click_on_blank_paper_is_left_exactly_where_it_was():
    """Nothing straight in range means nothing to snap to, so nothing moves."""
    SESSION.img = _blank_page(_to_px, XLIM, YLIM, frame="none", ticks="none")
    try:
        for x, y in [(300.0, 200.0), (455.5, 310.25), (700.0, 500.0)]:
            out = snap_to_gridline(x, y)
            assert out["snapped"] is False
            assert out["px"] == [x, y]
    finally:
        SESSION.img = None


def test_one_gridline_moves_one_coordinate(figure):
    """A horizontal line fixes the y and must not drag the x along itself.

    Reading the two axes separately is the whole of it. A centroid cannot tell
    "the line is over there" from "the line runs that way", so a gridline the
    click is already on still moves the point sideways.
    """
    cols, rows = _tick_pixels(_to_px, XLIM, YLIM)
    x = 0.5 * (cols[2] + cols[3])   # midway between two vertical gridlines
    got = _snap(x, rows[3] + 4.0)
    assert got[0] == pytest.approx(x, abs=0.01), "the x moved with nothing to move it to"
    assert got[1] == pytest.approx(rows[3], abs=1.0), "the y did not reach the gridline"


def test_two_lines_the_same_way_are_left_alone():
    """A gridline and a data curve running together: no local rule can choose.

    Guessing wrong moves the point further than the click ever was, so the
    answer is to decline. The person can zoom in, or nudge the marker.
    """
    page = np.full((80, 80, 3), 255, np.uint8)
    page[10:70, 34:36] = 60         # one line
    page[10:70, 44:46] = 0          # another, eight pixels away
    SESSION.img = page
    try:
        assert snap_to_gridline(40.0, 40.0)["snapped"] is False
        assert snap_to_gridline(40.0, 40.0)["px"] == [40.0, 40.0]
        # One of them on its own is not ambiguous at all.
        page[10:70, 34:36] = 255
        SESSION.img = page
        out = snap_to_gridline(40.0, 40.0)
        assert out["snapped"] is True
        assert out["px"][0] == pytest.approx(45.5, abs=0.6)
    finally:
        SESSION.img = None
