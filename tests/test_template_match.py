"""Lewis NCC template matching.

There is no MATLAB oracle dump for template mode (the fixture dumper never
exercised it), so these check the algorithm's own contract instead:

* the FFT correlation must agree with the literal shifted-multiply-add
  definition, and that equivalence is the whole license for using the fast path;
* a perfect match must score 1;
* repeated instances must each be found, at their true centers;
* the documented guard rails (odd dimensions, zero-variance template, ROI
  restriction on peak *centers*) must actually fire.
"""

import numpy as np
import pytest

from plot_digitizer.template_match import (
    template_match, _correlate_direct, _correlate_fft, _next_fast_len,
)


def _planted(centers, size=(140, 180), radius=4):
    """Field with identical round blobs at the given 1-based ``(row, col)``."""
    field = np.zeros(size, dtype=float)
    rr, cc = np.ogrid[: size[0], : size[1]]
    for r, c in centers:
        field[(rr - (r - 1)) ** 2 + (cc - (c - 1)) ** 2 <= radius ** 2] = 1.0
    return field


def _patch(field, r, c, half):
    """Odd-sized patch centered on 1-based ``(r, c)``."""
    return field[r - 1 - half:r + half, c - 1 - half:c + half]


def test_fft_matches_direct_correlation():
    """The fast path must reproduce the literal definition."""
    rng = np.random.default_rng(7)
    for fshape, kshape in [((60, 70), (7, 7)), ((90, 55), (11, 9)), ((120, 130), (25, 25))]:
        field = rng.standard_normal(fshape)
        kernel = rng.standard_normal(kshape)
        a = _correlate_direct(field, kernel)
        b = _correlate_fft(field, kernel)
        assert a.shape == b.shape
        scale = max(np.max(np.abs(a)), 1e-12)
        assert np.max(np.abs(a - b)) / scale < 1e-11


def test_next_fast_len_is_5_smooth_and_not_smaller():
    for n in [1, 2, 7, 13, 100, 121, 1000, 1031]:
        m = _next_fast_len(n)
        assert m >= n
        rem = m
        for p in (2, 3, 5):
            while rem % p == 0:
                rem //= p
        assert rem == 1


def test_perfect_match_scores_one_and_finds_all_instances():
    centers = [(30, 40), (30, 110), (95, 40), (95, 110)]
    field = _planted(centers)
    template = _patch(field, *centers[0], half=7)

    got, scores = template_match(field, template, [1, 180, 1, 140], min_sep=9, threshold=0.5)

    assert got.shape[0] == len(centers)
    assert np.allclose(scores, 1.0, atol=1e-9), scores
    found = {tuple(map(int, row)) for row in got}
    assert found == set(centers)


def test_roi_restricts_peak_centers_only():
    centers = [(30, 40), (95, 140)]
    field = _planted(centers)
    template = _patch(field, *centers[0], half=7)

    # ROI covering only the first blob's center
    got, _ = template_match(field, template, [1, 90, 1, 140], min_sep=9, threshold=0.5)
    found = {tuple(map(int, row)) for row in got}
    assert found == {(30, 40)}


def test_rejects_even_sized_template():
    field = _planted([(30, 40)])
    with pytest.raises(ValueError, match="odd dimensions"):
        template_match(field, np.ones((4, 5)), [1, 180, 1, 140], 5, 0.5)


def test_rejects_zero_variance_template():
    field = _planted([(30, 40)])
    with pytest.raises(ValueError, match="zero variance"):
        template_match(field, np.ones((5, 5)), [1, 180, 1, 140], 5, 0.5)


def test_template_larger_than_field_returns_empty():
    got, scores = template_match(np.zeros((9, 9)), np.eye(11), [1, 9, 1, 9], 3, 0.5)
    assert got.shape == (0, 2)
    assert scores.shape == (0,)


def test_scores_are_sorted_descending():
    # a clean blob and a degraded one, so the scores genuinely differ
    field = _planted([(30, 40), (95, 110)])
    field[92:99, 107:114] *= 0.5
    template = _patch(field, 30, 40, half=7)
    _, scores = template_match(field, template, [1, 180, 1, 140], min_sep=9, threshold=0.2)
    assert scores.size >= 2
    assert np.all(np.diff(scores) <= 0)


def test_min_sep_suppresses_duplicate_peaks():
    """Two blobs closer than min_sep collapse to one detection."""
    field = _planted([(60, 80), (60, 86)])
    template = _patch(field, 60, 80, half=5)
    far, _ = template_match(field, template, [1, 180, 1, 140], min_sep=3, threshold=0.5)
    near, _ = template_match(field, template, [1, 180, 1, 140], min_sep=25, threshold=0.5)
    assert near.shape[0] < far.shape[0]
    assert near.shape[0] == 1
