"""The standalone tool reads PNGs with Pillow; verify that matches MATLAB imread.

Parity tests feed the dumped image array; the real tool decodes the PNG itself,
so this guards the one input path the fixtures bypass.
"""

import os

import numpy as np
import pytest
from PIL import Image

from parity._fixtures import load_fixture, fixture_paths

# The source PNGs are figures from other people's papers, so they are not in the
# repository; the fixtures carry the decoded arrays instead. Point PDIG_FIG_DIR
# at a folder holding them to run this check.
_FIGDIR = os.environ.get("PDIG_FIG_DIR")


@pytest.mark.parametrize("mat", fixture_paths(), ids=lambda p: os.path.basename(p))
def test_pillow_decode_matches_matlab(mat):
    if not _FIGDIR:
        pytest.skip("set PDIG_FIG_DIR to the folder holding the source PNGs")
    fx = load_fixture(mat)
    png = os.path.join(_FIGDIR, str(fx["name"]) + ".png")
    if not os.path.exists(png):
        pytest.skip(f"source PNG not found: {png}")
    im = np.array(Image.open(png).convert("RGB"))
    ml = np.asarray(fx["img"])
    assert im.shape == ml.shape
    assert np.array_equal(im, ml), f"{fx['name']}: Pillow decode != MATLAB imread"
