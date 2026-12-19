"""Lewis fast normalized cross-correlation. Port of ``digitizer_template_match.m``.

Locates repeated instances of a template patch in a real-valued field by
normalized cross-correlation::

    gamma(u,v) = sum[(f-fbar)(t-tbar)] / sqrt(sum(f-fbar)^2 * sum(t-tbar)^2)

With the template's mean removed **once** up front, the numerator at every
placement collapses to a single unnormalized 2-D correlation (Lewis eq. 3-4).
The per-placement local mean and energy in the denominator, the expensive part
if recomputed window by window, come in O(1) per placement from summed-area
(integral) tables of the field and its square (Lewis sec. 5), built once with
``cumsum``. Peaks are then extracted by greedy non-maximum suppression.

Reference: J. P. Lewis, "Fast Template Matching", *Vision Interface*, 1995,
pp. 120-123; the author's expanded version, "Fast Normalized Cross-Correlation"
(scribblethink.org), carries the equation numbering cited above.

MATLAB-isms reproduced deliberately: ``max(A(:))`` scans **column-major**, so the
first maximum wins every NMS tie, and the final ``sort(...,'descend')`` is stable.

Numerical note: MATLAB's ``filter2``/``conv2`` correlate directly, and so does
:func:`_correlate_direct` here. But a marker template is easily 25x25, which
makes that 625 whole-array passes and dominates the runtime: around 20 s on a
typical figure, and several times worse under WebAssembly. :func:`_correlate_fft`
computes the same quantity through the convolution theorem in well under a
second, and is used whenever the template is big enough to pay for the
transform. The two agree to ~1e-12 relative (pinned by
``tests/test_template_match.py``), which is nothing next to the 0.30 acceptance
threshold and the peak separations involved.
"""

import numpy as np

from ._matlab import mround_int

__all__ = ["template_match"]

_EPS = np.finfo(float).eps


def _correlate_direct(field, kernel):
    """'valid' 2-D correlation by shifted multiply-adds, the literal definition.

    ``out[i, j]`` is the correlation with the kernel's top-left corner at
    ``field[i, j]``. The kernel is **not** flipped (correlation, not convolution).
    Exact but O(th*tw) whole-array passes; kept as the reference implementation
    and used for small templates.
    """
    th, tw = kernel.shape
    gh = field.shape[0] - th + 1
    gw = field.shape[1] - tw + 1
    out = np.zeros((gh, gw), dtype=float)
    for m in range(th):
        for n in range(tw):
            w = kernel[m, n]
            if w != 0.0:
                out += w * field[m:m + gh, n:n + gw]
    return out


def _correlate_fft(field, kernel):
    """Same result as :func:`_correlate_direct`, via the convolution theorem.

    Correlation is convolution with the kernel flipped in both axes; the 'valid'
    region of the full linear convolution starts at the kernel's last index.
    ``rfft2`` on a zero-padded array gives the linear (not circular) result.
    """
    fh, fw = field.shape
    th, tw = kernel.shape
    sh, sw = fh + th - 1, fw + tw - 1
    fshape = (_next_fast_len(sh), _next_fast_len(sw))
    spec = np.fft.rfft2(field, fshape) * np.fft.rfft2(kernel[::-1, ::-1], fshape)
    full = np.fft.irfft2(spec, fshape)[:sh, :sw]
    return full[th - 1:th - 1 + fh - th + 1, tw - 1:tw - 1 + fw - tw + 1]


def _next_fast_len(n):
    """Smallest 5-smooth integer >= n (FFT sizes numpy handles efficiently)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


# Below this many template pixels the direct correlation is cheaper than paying
# for two forward transforms and an inverse over the padded field.
_FFT_MIN_TEMPLATE_PX = 49


def _correlate_valid(field, kernel):
    """'valid' 2-D correlation, i.e. MATLAB ``filter2(kernel, field, 'valid')``."""
    if kernel.size >= _FFT_MIN_TEMPLATE_PX:
        return _correlate_fft(field, kernel)
    return _correlate_direct(field, kernel)


def _integral(a):
    """Summed-area table with a zero first row/column (MATLAB's ``Sp``)."""
    h, w = a.shape
    s = np.zeros((h + 1, w + 1), dtype=float)
    np.cumsum(np.cumsum(a, axis=0), axis=1, out=s[1:, 1:])
    return s


def _box_sums(integral, h, w, th, tw):
    """Window sums for every 'valid' placement, from a summed-area table."""
    r2 = slice(th, h + 1)
    r1 = slice(0, h - th + 1)
    c2 = slice(tw, w + 1)
    c1 = slice(0, w - tw + 1)
    return (integral[r2, c2] - integral[r1, c2]
            - integral[r2, c1] + integral[r1, c1])


def _nms(score_map, thresh, min_sep):
    """Greedy non-maximum suppression, column-major first-max like MATLAB."""
    # Fortran-ordered so ravel(order="F") is a view: this loop runs once per
    # accepted peak, and copying the whole score map each time is the difference
    # between milliseconds and seconds on a figure with dozens of markers.
    work = np.array(score_map, order="F", copy=True)
    rows, cols = [], []
    scores = []
    h, w = work.shape
    while True:
        flat = work.ravel(order="F")
        idx = int(np.argmax(flat))
        m = flat[idx]
        if not np.isfinite(m) or m < thresh:
            break
        r = idx % h
        c = idx // h
        rows.append(r)
        cols.append(c)
        scores.append(float(m))
        r0, r1 = max(0, r - min_sep), min(h, r + min_sep + 1)
        c0, c1 = max(0, c - min_sep), min(w, c + min_sep + 1)
        work[r0:r1, c0:c1] = -np.inf
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(scores)


def _energy_floor(field):
    """Largest window energy that could be pure summed-area rounding noise.

    Both summed-area tables accumulate over the whole field, so an entry near
    the far corner is of order ``area * max|f|^2`` and carries a proportional
    rounding error; a window sum is a difference of four such entries. The
    factor of 8 is slack over that bound, and the 1.0 floor keeps a field whose
    values are all below 1 (a color-likeness map, typically) from lowering it.
    """
    scale = float(np.max(np.abs(field))) if field.size else 0.0
    return 8.0 * _EPS * float(field.size) * max(1.0, scale ** 2)


def template_match(field, template, roi_px, min_sep, threshold, template_mask=None,
                   return_map=False):
    """Return ``(centers_rc, scores)``: Kx2 **1-based** ``[row, col]`` peak
    centers sorted by descending score, and their correlation scores.

    Parameters
    ----------
    field : HxW real array
        The field to search, e.g. a color-likeness map in [0, 1]. It need not
        be binary; NCC's own mean/scale normalization makes a smooth field give
        sharper, more stable peaks than thresholding first.
    template : hxw real array
        A "typical" instance cropped from the same kind of field. **Odd**
        dimensions, so the center pixel is well defined.
    roi_px : [xmin, xmax, ymin, ymax]
        Restricts where a peak's **center** may land. Normalization still reads
        the full field, so a peak at the ROI edge is computed with full context
        rather than starved of it.
    min_sep : float
        Non-maximum-suppression radius in pixels. Roughly the template's own
        half-width, so touching instances still each get a distinct peak.
    threshold : float
        Minimum score in [-1, 1] to accept a peak (1 = perfect match).
    template_mask : hxw bool array, optional
        Which template pixels take part. Where it is False the template is
        zeroed after mean removal, so background contributes nothing to the
        correlation and a marker partly covered by its neighbor still scores
        on the ink it does show. The per-window normalization still reads the
        whole window, which is conservative: it can only lower a score.
    return_map : bool, optional
        Also return ``(gamma, hh, hw)``: the whole score surface and the offsets
        that place it on the field, ``gamma[i, j]`` being the score for the
        template centered on 1-based field pixel ``(i + 1 + hh, j + 1 + hw)``.
        It is wanted for interpolating around a peak, which is how a whole-pixel
        peak becomes a sub-pixel position; see ``detect_markers._subpixel_peak``.
        Positions outside the ROI hold ``-inf``, which is how they were kept out
        of the suppression, so check for a finite neighborhood before using one.
    """
    field = np.asarray(field, dtype=float)
    template = np.asarray(template, dtype=float)
    th, tw = template.shape
    if th % 2 == 0 or tw % 2 == 0:
        raise ValueError("The match template must have odd dimensions.")
    hh = (th - 1) // 2
    hw = (tw - 1) // 2
    h, w = field.shape
    if h <= th or w <= tw:
        empty = (np.zeros((0, 2)), np.zeros((0,)))
        return empty + (np.zeros((0, 0)), hh, hw) if return_map else empty

    # With a mask, only the marker's own pixels take part: the template is
    # centered on their mean and the rest is zeroed, so background contributes
    # nothing to the correlation at any placement.
    #
    # That is what lets a partly covered marker still be found. Carrying the
    # background along means comparing whatever happens to sit around the
    # marker HERE against the blank page that sat around it in the example, so
    # a neighboring marker overlapping into that ring of background counts
    # against the match, and the more they overlap the worse it scores. The
    # marker's own ink is the part that is actually the same in both.
    if template_mask is None:
        t0 = template - template.mean()
    else:
        keep = np.asarray(template_mask, dtype=bool)
        if keep.shape != template.shape:
            raise ValueError("The template mask must have the template's shape.")
        if not keep.any():
            raise ValueError(
                "The marker example holds no pixels of the marker color. Draw "
                "it around a marker, or re-pick the color."
            )
        t0 = template - template[keep].mean()
        t0[~keep] = 0.0

    feat_norm = np.sqrt(np.sum(t0 ** 2))
    if feat_norm < _EPS:
        raise ValueError(
            "The template patch has (near) zero variance, so it cannot be "
            "normalized. Pick a more distinctive marker region."
        )

    num = _correlate_valid(field, t0)

    # Per-window mean and energy, over the pixels that actually take part.
    #
    # Unmasked that is the whole window, and summed-area tables give both in
    # O(1) per placement. Masked it is the mask's footprint instead, and the
    # tables cannot express an arbitrary shape, so the two sums come from
    # correlating the field and its square with the mask. That costs two more
    # transforms and is not optional: normalizing a masked numerator by the
    # whole window's energy compares quantities measured over different sets of
    # pixels, and the scores it produces are not correlations at all: real
    # markers can score below the accept threshold.
    if template_mask is None:
        n = th * tw
        box_sum = _box_sums(_integral(field), h, w, th, tw)
        box_sum2 = _box_sums(_integral(field ** 2), h, w, th, tw)
    else:
        footprint = keep.astype(float)
        n = float(np.count_nonzero(keep))
        box_sum = _correlate_valid(field, footprint)
        box_sum2 = _correlate_valid(field ** 2, footprint)
    local_energy = box_sum2 - (box_sum ** 2) / n  # sum[(f - fbar)^2] per window

    # A window flat enough that its energy is pure rounding noise has no
    # correlation defined, and must score 0 rather than be divided through.
    #
    # The two quantities differenced above both come out of summed-area tables
    # over the WHOLE field, so each carries an absolute error of order
    # eps * (field area) * max(f)^2, around 1e-10 on a 800x800 figure. Over
    # the blank page, where the true energy is exactly zero, that noise is what
    # survives: clamping it at `eps` would leave a denominator of ~1e-8 under a
    # numerator of comparable noise, and a ratio anywhere up to 12.
    # Scores above 1 are impossible for a normalized correlation, and they
    # sorted above every real marker, so on a figure with a white margin
    # inside the ROI, non-maximum suppression spent its first peaks on empty
    # paper. `_floor` is that noise level; below it the score is simply 0.
    floor = _energy_floor(field)
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.where(
            local_energy > floor,
            num / (np.sqrt(np.maximum(local_energy, floor)) * feat_norm),
            0.0,
        )
    gamma[~np.isfinite(gamma)] = -np.inf

    # Map score-map (i, j) to the 1-based field pixel of the window CENTER, then
    # restrict candidate centers to the ROI before suppression.
    gh, gw = gamma.shape
    row_of_i = np.arange(1, gh + 1) + hh
    col_of_j = np.arange(1, gw + 1) + hw
    roi = np.ravel(np.asarray(roi_px, dtype=float))
    gamma[~((row_of_i >= roi[2]) & (row_of_i <= roi[3])), :] = -np.inf
    gamma[:, ~((col_of_j >= roi[0]) & (col_of_j <= roi[1]))] = -np.inf

    # MATLAB's round, not numpy's half-to-even, so the suppression radius
    # matches on an exact .5 (e.g. min_sep = 0.6 * an odd template size).
    pk_r, pk_c, scores = _nms(gamma, threshold, max(1, mround_int(min_sep)))
    if pk_r.size == 0:
        empty = (np.zeros((0, 2)), np.zeros((0,)))
        return empty + (gamma, hh, hw) if return_map else empty

    centers_rc = np.column_stack([row_of_i[pk_r], col_of_j[pk_c]]).astype(float)
    order = np.argsort(-scores, kind="stable")
    out = (centers_rc[order, :], scores[order])
    return out + (gamma, hh, hw) if return_map else out
