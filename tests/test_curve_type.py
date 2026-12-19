"""Is Line or Markers read correctly off a figure?

The Type dropdown is set from the figure once calibration gives a plot region
to read it in, so the answer has to be right on the ordinary cases and safe on
the rest. Line is the safe answer: marker mode on a continuous stroke returns
nothing usable, whereas a marker series joined by a line of its own color
traces perfectly well as a line, which is why that case is expected here to
come back as ``line`` rather than counted as a miss.

The cases that cost the most work are the ones where something that is not the
curve looks like a marker series: the dashes of a dashed curve (rejected by
their elongation, measured at any angle), a word printed inside the plot
(rejected by how close its letters stand), and tick marks reaching in from the
frame (rejected because they touch the edge of the region).
"""

import numpy as np
import pytest

import synthetic_figure as sf
from plot_digitizer import plot_roi
from plot_digitizer.curve_type import (_shape_stats, detect_curve_type,
                                     marker_like_count)
from plot_digitizer.connected_components import connected_components

LINE_FIGURES = {
    "loop": sf.synthetic_loop,
    "dashed loop": lambda: sf.synthetic_loop(dashed=True),
    "open loop": sf.synthetic_open_loop,
    "merged loop": sf.synthetic_merged_loop,
    "occluded loop": sf.synthetic_occluded_loop,
    "loglog": sf.synthetic_loglog,
    "lissajous": sf.synthetic_lissajous,
    "loop with initial curve": sf.synthetic_loop_with_initial,
    # Markers strung on a connecting line of their own color: one component,
    # and the line through them is the same curve.
    "markers on a line": sf.synthetic_connected_markers,
}

MARKER_FIGURES = {
    "discs": sf.synthetic_markers,
    "sweep": sf.synthetic_sweep_markers,
    "loop with initial curve": sf.synthetic_markers_loop_with_initial,
    "disc, boxed": lambda: sf.synthetic_marker_matrix("disc"),
    "ring, frameless": lambda: sf.synthetic_marker_matrix("ring", frame="none", ticks="none"),
    "square, gridded": lambda: sf.synthetic_marker_matrix("square", grid=True),
    "triangle, L frame": lambda: sf.synthetic_marker_matrix("triangle", frame="L"),
    # Nine rings apart and ten fused into one body: over half the ink is in the
    # fused run, and the nine that stand alone still carry the answer.
    "crowded rings": sf.synthetic_crowded_markers,
}


def _mode(make):
    out = make()
    img, calibration = out[0], out[1]
    return detect_curve_type(img, plot_roi(img, calibration))


@pytest.mark.parametrize("name", sorted(LINE_FIGURES))
def test_line_figures(name):
    mode, n = _mode(LINE_FIGURES[name])
    assert mode == "line", f"{name} read as markers ({n} blobs)"
    assert n == 0


@pytest.mark.parametrize("name", sorted(MARKER_FIGURES))
def test_marker_figures(name):
    mode, n = _mode(MARKER_FIGURES[name])
    assert mode == "markers", f"{name} read as a line"
    assert n >= 4


@pytest.mark.parametrize("on,off,width", [(9, 6, 3), (5, 6, 5), (4, 5, 5), (3, 4, 3),
                                          (12, 8, 3), (6, 10, 4), (5, 12, 5)])
def test_dashed_curves_are_lines(on, off, width):
    """A dash is a piece of a line however short, round or steep it is drawn."""
    img = sf._blank_page(sf._to_px, sf.XLIM, sf.YLIM, frame_px=2)
    sf._draw_polyline(img, sf.loop_truth(), width=width, closed=True,
                      dash_on=on, dash_off=off)
    calibration = sf._calibration(sf._to_px, [[-6000.0, -0.7], [6000.0, 0.7]])
    mode, n = detect_curve_type(img, plot_roi(img, calibration))
    assert mode == "line", f"{on}/{off} dashes at width {width} read as {n} markers"


def _blobs(centers, half=6, shape=(200, 400)):
    """A mask with a filled square at each center, and the region's own edges."""
    mask = np.zeros(shape, dtype=bool)
    for cx, cy in centers:
        mask[int(cy) - half:int(cy) + half + 1, int(cx) - half:int(cx) + half + 1] = True
    return mask, (1, shape[1], 1, shape[0])


def test_a_row_of_squares_is_a_series():
    mask, bounds = _blobs([(40 + 40 * i, 100) for i in range(8)])
    assert marker_like_count(mask, 100, bounds) == 8


def test_letters_of_a_word_stand_too_close():
    """Packed blobs are text, not a series: markers stand clear of each other."""
    mask, bounds = _blobs([(40 + 14 * i, 100) for i in range(8)])
    assert marker_like_count(mask, 100, bounds) == 0


def test_blobs_touching_the_edge_do_not_count():
    """What reaches the edge of the plot region is a tick mark, not a marker."""
    mask, bounds = _blobs([(40 + 40 * i, 6) for i in range(8)], shape=(200, 400))
    assert marker_like_count(mask, 100, bounds) == 0


def test_elongation_reads_a_diagonal_dash():
    """Bounding-box width and height cannot see a diagonal dash; moments can."""
    mask = np.zeros((60, 60), dtype=bool)
    for k in range(20):                       # a 45-degree dash, three px thick
        mask[20 + k, 20 + k] = True
        mask[20 + k, 21 + k] = True
        mask[21 + k, 20 + k] = True
    disc = np.zeros((60, 60), dtype=bool)
    yy, xx = np.mgrid[0:60, 0:60]
    disc[(yy - 30) ** 2 + (xx - 30) ** 2 <= 36] = True

    for img, elongated in ((mask, True), (disc, False)):
        labels, sizes = connected_components(img)
        stats = _shape_stats(labels, np.asarray(sizes, dtype=float).ravel())
        box = stats["box"]
        width = box[1][0] - box[0][0] + 1
        height = box[3][0] - box[2][0] + 1
        assert stats["elongation"][0] > 4 if elongated else stats["elongation"][0] < 1.1
        if elongated:
            assert abs(width - height) <= 1   # upright box says square
