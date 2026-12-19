"""Why ``_box_blur3`` does not chase MATLAB ``conv2`` bit-for-bit.

``digitizer_detect_circles`` smooths its Hough accumulator with
``conv2(acc, ones(3)/9, 'same')`` and then picks peaks with a column-major
``argmax``. Neighboring cells are often tied, so a **1-ULP** difference decides
which of two adjacent pixels becomes a marker center.

It is tempting to reproduce MATLAB's rounding exactly. These tests record the
measurement showing that it cannot be done with any fixed accumulation order:

* against ``conv2_probe.mat`` (three small arrays) **and** ``conv2_probe2.mat``
  (one at full image size), *reverse* column-major ordering of the nine
  ``x * (1/9)`` products is bit-exact;
* against ``dc_probe.mat`` (the real Hough accumulator from the marker fixture),
  plain column-major ordering is bit-exact and reverse column-major is not.

Two datasets, opposite orders: MATLAB's order is set by threading/SIMD
blocking, not by the algorithm, and would in any case be free to change with
MATLAB version, CPU or thread count. The port therefore computes the
*mathematically exact* value (sum the nine exact integers, divide once) and the
marker tests assert 1-pixel agreement instead of bit-equality.

Regenerate the probes with ``matlab -batch conv2_probe``, ``conv2_probe2`` and
``dc_probe`` in ``parity/matlab``.
"""

import os

import numpy as np
import pytest

from plot_digitizer.detect_circles import _box_blur3
from parity._fixtures import FIXDIR

SUPPORT = os.path.join(FIXDIR, "support")


def _load(name):
    path = os.path.join(SUPPORT, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not generated (run the MATLAB probe)")
    import scipy.io as sio
    return sio.loadmat(path)


def _blur_with_order(a, seq):
    """The nine products accumulated in a caller-chosen order."""
    h, w = a.shape
    p = np.zeros((h + 2, w + 2))
    p[1:-1, 1:-1] = a
    out = np.zeros((h, w))
    k = 1.0 / 9.0
    for dr, dc in seq:
        out += k * p[dr:dr + h, dc:dc + w]
    return out


_COLMAJOR = [(dr, dc) for dc in (0, 1, 2) for dr in (0, 1, 2)]
_REVCOLMAJOR = _COLMAJOR[::-1]


def test_no_fixed_order_reproduces_matlab_everywhere():
    """The finding that justifies not chasing bit-exactness.

    If this ever fails, MATLAB has become self-consistent and the port could
    match it exactly after all, and `_box_blur3` is worth revisiting.
    """
    small = _load("conv2_probe.mat")
    real = _load("dc_probe.mat")

    # reverse column-major reproduces the synthetic probes...
    for i in (1, 2, 3):
        a = small[f"A{i}"].astype(float)
        b = small[f"B{i}"].astype(float)
        assert np.array_equal(_blur_with_order(a, _REVCOLMAJOR), b)

    # ...but not the real accumulator, which plain column-major does reproduce.
    acc_pre = np.asarray(real["acc_pre"], dtype=float)
    acc_post = np.asarray(real["acc"], dtype=float)
    assert not np.array_equal(_blur_with_order(acc_pre, _REVCOLMAJOR), acc_post)
    assert np.array_equal(_blur_with_order(acc_pre, _COLMAJOR), acc_post)


def test_box_blur_is_mathematically_exact():
    """The blur is the correctly rounded sum/9, better than either MATLAB order."""
    from fractions import Fraction

    rng = np.random.default_rng(11)
    a = rng.integers(0, 50, size=(24, 31)).astype(float)
    got = _box_blur3(a)

    p = np.zeros((26, 33))
    p[1:-1, 1:-1] = a
    for r in range(0, 24, 7):
        for c in range(0, 31, 9):
            total = int(sum(p[r + dr, c + dc] for dr in (0, 1, 2) for dc in (0, 1, 2)))
            exact = float(Fraction(total, 9))
            assert got[r, c] == exact


def test_box_blur_stays_within_an_ulp_of_matlab():
    """Whatever order MATLAB uses, the two agree to roundoff: not more, not less."""
    real = _load("dc_probe.mat")
    acc_pre = np.asarray(real["acc_pre"], dtype=float)
    acc_post = np.asarray(real["acc"], dtype=float)
    got = _box_blur3(acc_pre)
    scale = max(np.max(np.abs(acc_post)), 1.0)
    assert np.max(np.abs(got - acc_post)) / scale < 1e-14


def test_zero_padding_at_the_border():
    """'same' with zero padding: a lone corner pixel averages over 9 cells."""
    a = np.zeros((5, 5))
    a[0, 0] = 9.0
    out = _box_blur3(a)
    assert out[0, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(1.0)
    assert out[2, 2] == 0.0
