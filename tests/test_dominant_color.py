"""Does the marker example say which color to extract in?

Pointing at one marker is how a figure of several series is told apart, and on
a figure whose series differ only by color the example and the target color
have to agree: a red example searched for in blue ink finds nothing, and the
extraction comes back empty with nothing on screen to explain why.

So the rectangle drawn around a marker is read for its own ink. The page shows
through around the marker, which is what makes it readable: the background is
the border of the rectangle, and the ink is what stands furthest from it.
"""

import numpy as np
import pytest

import synthetic_figure as sf
from plot_digitizer.dominant_color import dominant_color

RED = (200, 30, 30)
BLUE = (30, 60, 200)


def _two_series(radius=7.0, offset=60):
    """Two marker series of different colors, one above the other."""
    img = sf._blank_page(sf._to_px, sf.XLIM, sf.YLIM)
    centers = {}
    for color, dy in ((RED, 0), (BLUE, -offset)):
        centers[color] = []
        for x, y in sf.marker_truth(9):
            cx, cy = sf._to_px(x, y)
            sf._draw_disc(img, float(cx), float(cy) + dy, radius, color)
            centers[color].append((float(cx), float(cy) + dy))
    return img, centers


def _box(cx, cy, half=11):
    return [cx - half, cx + half, cy - half, cy + half]


@pytest.mark.parametrize("color", [RED, BLUE])
def test_reads_the_marker_pointed_at(color):
    img, centers = _two_series()
    for cx, cy in centers[color][:3]:
        got, tol = dominant_color(img, _box(cx, cy))
        assert got.shape == (1, 3)
        assert np.allclose(got[0], np.asarray(color) / 255.0, atol=1e-12)
        assert 0.15 <= float(tol[0]) <= 0.45


def test_a_loose_rectangle_still_reads_the_marker():
    """Roughly centered and roughly sized is enough; the page around it is not ink."""
    img, centers = _two_series()
    cx, cy = centers[RED][4]
    got, _ = dominant_color(img, _box(cx + 3, cy - 2, half=20))
    assert np.allclose(got[0], np.asarray(RED) / 255.0, atol=1e-12)


def test_a_rectangle_of_one_color_is_refused():
    """Inside the marker there is no background to measure the ink against."""
    img, centers = _two_series()
    cx, cy = centers[BLUE][0]
    got, tol = dominant_color(img, _box(cx, cy, half=2))
    assert got.shape == (0, 3) and tol.size == 0

    blank, _ = _two_series()
    got, _ = dominant_color(blank, [20.0, 60.0, 20.0, 60.0])   # empty page corner
    assert got.shape == (0, 3)


def test_the_tolerance_covers_the_marker_and_not_the_other_series():
    """Half the distance to the page, which is well clear of the other color."""
    img, centers = _two_series()
    red, tol = dominant_color(img, _box(*centers[RED][0]))
    blue, _ = dominant_color(img, _box(*centers[BLUE][0]))
    apart = np.sqrt(np.sum((red[0] - blue[0]) ** 2)) / np.sqrt(3.0)
    assert float(tol[0]) < apart


def test_reads_a_marker_example_on_a_connecting_line():
    """The example a user reaches for first is the legend key."""
    img, _, _, example, legend = sf.synthetic_connected_markers()
    for box in (example, legend):
        got, tol = dominant_color(img, box)
        assert np.allclose(got[0], 0.0, atol=1e-12)   # the figure is drawn black
        assert float(tol[0]) == 0.45
