"""What must not change when only irrelevant things do.

Every other test here compares a number against a number somebody recorded: a
MATLAB dump, a synthetic figure's own coordinates, a saved project. That catches
a wrong answer, but only for the inputs somebody thought to record, and each of
those took a MATLAB session or a hand-drawn figure to produce.

These check something different, and need no oracle at all. Digitizing is a
measurement of a *drawing*, so certain changes to the input cannot legitimately
change the answer:

* **Where the figure sits in the file.** Pad the image with white margins and
  move the reference points with it: the same ink, at the same data
  coordinates. Anything that reads an absolute pixel position rather than a
  relative one (a region of interest, a mask crop, a padding term, an
  edge-exclusion margin) breaks this and nothing else.
* **Which reference point was clicked first.** The calibration is two points and
  their values; neither is an origin.
* **Which way round the figure is printed.** Mirroring the image and the
  reference points with it leaves every data coordinate where it was. This one
  holds only to about a pixel, because the tie-breaking rules inherited from
  MATLAB (a column-major ``argmax`` over the Hough accumulator, the first
  maximum winning) prefer one side of a tie, and mirroring puts the other side
  there. That is the same 1-pixel effect ``test_markers_parity.py`` allows for,
  measured here from the other direction, so a real regression cannot hide
  inside it.
* **Being run twice.** The cores hold no state between calls, and the browser
  session holds one image at a time; an extraction that is not reproducible is
  the one bug a user could never report usefully.

None of these needs an expected value, so they cover inputs nobody has thought
of yet, which is the failure mode the recorded-answer tests cannot reach.
"""

import numpy as np
import pytest

from plot_digitizer.detect_markers import detect_markers
from plot_digitizer.trace_curve import trace_curve
from synthetic_figure import (
    _to_px, synthetic_loglog, synthetic_loop, synthetic_markers)

# Axis ranges, for stating an agreement as a fraction of the plot rather than in
# whatever units the figure happens to use. The log-log figure is compared in
# decades, so its "range" is the number of them.
LOOP_SCALE = (24000.0, 2.8)
LOGLOG_SCALE = (3.0, 4.0)

# What each figure is, and how to extract it.
CASES = {
    "loop": (synthetic_loop, trace_curve, LOOP_SCALE,
             {"curve_mode": "closed", "number_points": 120, "tolerance": None}),
    "loglog": (synthetic_loglog, trace_curve, LOGLOG_SCALE,
               {"curve_mode": "monovalued", "number_points": 80, "tolerance": None}),
    "markers": (synthetic_markers, detect_markers, LOOP_SCALE,
                {"curve_mode": "monovalued", "method": "template", "tolerance": 0.25}),
}


def _run(name, image, calibration, **overrides):
    _, runner, _, opts = CASES[name]
    o = dict(opts, target_color=[0.0, 0.0, 0.0])
    o.update(overrides)
    xy, _ = runner(image, calibration, o)
    return np.asarray(xy, dtype=float)


def _comparable(name, xy):
    """A log axis is only meaningfully compared in decades."""
    return np.log10(xy) if name == "loglog" else xy


def _agreement(name, a, b):
    """Largest gap between the two results, as a fraction of the axis range.

    Point by point where the ordering is meaningful, and by nearest neighbor in
    both directions otherwise: mirroring can slide the arc-length sampling along
    the curve without moving the curve, and that is not a disagreement about
    where the curve is.
    """
    scale = np.asarray(CASES[name][2], dtype=float)
    A = _comparable(name, a) / scale
    B = _comparable(name, b) / scale
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1))
    return max(d.min(axis=1).max(), d.min(axis=0).max())


def _padded(image, calibration, left, top):
    """The same figure, moved into a bigger white page."""
    h, w = image.shape[:2]
    out = np.full((h + 2 * top, w + 2 * left, 3), 255, dtype=np.uint8)
    out[top:top + h, left:left + w] = image
    px = np.asarray(calibration["px"], dtype=float) + [left, top]
    return out, dict(calibration, px=px.tolist())


def _mirrored(image, calibration, axis):
    """The same figure printed back to front (axis 0 = left-right)."""
    span = image.shape[1] if axis == 0 else image.shape[0]
    flipped = image[:, ::-1] if axis == 0 else image[::-1]
    px = np.asarray(calibration["px"], dtype=float).copy()
    px[:, axis] = span + 1 - px[:, axis]
    return np.ascontiguousarray(flipped), dict(calibration, px=px.tolist())


def _swapped(calibration):
    """The same two reference points, clicked in the other order."""
    return dict(
        calibration,
        px=np.asarray(calibration["px"], dtype=float)[::-1].tolist(),
        data=np.asarray(calibration["data"], dtype=float)[::-1].tolist(),
    )


@pytest.fixture(params=sorted(CASES))
def case(request):
    figure = CASES[request.param][0]
    image, calibration, _ = figure()
    return request.param, image, calibration


@pytest.mark.parametrize("margin", [(37, 23), (5, 91)])
def test_moving_the_figure_within_the_page_changes_nothing(case, margin):
    name, image, calibration = case
    base = _run(name, image, calibration)
    moved = _run(name, *_padded(image, calibration, *margin))
    assert moved.shape == base.shape
    # Exact but for the calibration arithmetic, which is the same affine map
    # rewritten around a different origin.
    assert _agreement(name, base, moved) < 1e-9


def test_the_reference_points_have_no_preferred_order(case):
    name, image, calibration = case
    base = _run(name, image, calibration)
    swapped = _run(name, image, _swapped(calibration))
    assert swapped.shape == base.shape
    assert _agreement(name, base, swapped) < 1e-9


@pytest.mark.parametrize("axis", [0, 1])
def test_mirroring_the_figure_recovers_the_same_curve(case, axis):
    name, image, calibration = case
    base = _run(name, image, calibration)
    mirrored = _run(name, *_mirrored(image, calibration, axis))
    assert mirrored.shape == base.shape, "a different number of points came back"
    # One percent of the axis range: several times the ~1 px the tie-breaking
    # rules can shift a center by, and far below anything that would matter to a
    # reader of the figure.
    assert _agreement(name, base, mirrored) < 0.01


def test_the_same_input_gives_the_same_answer_twice(case):
    name, image, calibration = case
    first = _run(name, image, calibration)
    second = _run(name, image, calibration)
    assert np.array_equal(first, second)


def test_extraction_leaves_the_image_alone(case):
    """A figure is an input. Nothing downstream may write into it.

    The image is handed straight from the browser's decoder into these
    functions and kept for the session, so a mask built in place would corrupt
    every later extraction from the same figure rather than the one that did it.
    """
    name, image, calibration = case
    before = image.copy()
    _run(name, image, calibration)
    assert np.array_equal(before, image)


def test_every_extracted_coordinate_is_a_real_number(case):
    """A NaN reaches the table as a blank cell and the CSV as a blank field.

    Both are silent: the row is still there and still counted, so a curve with
    a hole in it looks like a curve.
    """
    name, image, calibration = case
    xy = _run(name, image, calibration)
    assert xy.ndim == 2 and xy.shape[1] == 2 and xy.shape[0] > 0
    assert np.isfinite(xy).all()


@pytest.mark.parametrize("grow", [1.6, 2.4, 3.5])
def test_a_roomier_marker_example_changes_nothing(grow):
    """The example rectangle points at a marker; its size is not a measurement.

    Drawing it generously adds blank page and nothing else, so every marker has
    to come back exactly where it was. Were the suppression radius, the
    re-centering window and the gate window sized from the rectangle, a roomier
    example would suppress real markers with their own neighbors: on a Nyquist
    figure whose markers sit 35-40 px apart, tripling a correct example takes
    27 detections down to 18.
    """
    image, calibration, truth = synthetic_markers()
    cx, cy = _to_px(*truth[len(truth) // 2])
    half = 9.0  # a snug box round a radius-6 disc

    def run(h):
        return _run("markers", image, calibration,
                    template_px=[cx - h, cx + h, cy - h, cy + h])

    snug = run(half)
    roomy = run(half * grow)
    assert roomy.shape == snug.shape, "a different number of markers came back"
    assert _agreement("markers", snug, roomy) < 1e-9


def test_an_exclusion_over_blank_page_changes_nothing():
    """Exclusions must subtract ink, not perturb the pipeline that reads it."""
    image, calibration, _ = synthetic_loop()
    base = _run("loop", image, calibration)
    with_rect = _run("loop", image, calibration, exclude_px=[[2, 20, 2, 20]])
    assert np.array_equal(base, with_rect)
