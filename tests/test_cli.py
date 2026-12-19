"""The command-line entry point, end to end.

Everything else here tests the cores directly; this runs the tool the way a
person or a batch script does, through argument parsing, image loading and CSV
writing. Two things are worth pinning: that a real extraction survives all of
that, and that an ordinary mistake comes back as a message rather than a
traceback: the CLI is a published entry point (``plot_digitizer`` on PATH), and
a stack dump is not an error report anyone can act on.
"""

import os
import tempfile

import numpy as np
import pytest

from plot_digitizer.cli import main
from synthetic_figure import synthetic_loop

pytest.importorskip("PIL", reason="the CLI reads images from disk through Pillow")


@pytest.fixture(scope="module")
def figure():
    """The synthetic loop as a PNG on disk, plus the calibration that made it."""
    from PIL import Image

    img, calibration, _ = synthetic_loop()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "loop.png")
        Image.fromarray(img).save(path)
        yield path, calibration


def _px_args(calibration):
    (x1, y1), (x2, y2) = calibration["px"]
    (dx1, dy1), (dx2, dy2) = calibration["data"]
    return ["--px", f"{x1},{y1}", f"{x2},{y2}",
            "--data", f"{dx1},{dy1}", f"{dx2},{dy2}"]


def test_a_line_extraction_writes_the_csv_it_reports(figure, capsys):
    path, calibration = figure
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "points.csv")
        code = main([path, *_px_args(calibration), "--mode", "line",
                     "--curve", "closed", "-n", "20", "-o", out,
                     "--xlabel", "H [A/m]", "--ylabel", "B [T]"])
        with open(out, encoding="utf-8") as fh:
            lines = fh.read().strip().splitlines()

    assert code == 0
    assert lines[0] == "H [A/m],B [T]"
    assert len(lines) == 21          # header + 20 points
    assert "closed=True" in capsys.readouterr().out

    xy = np.array([[float(v) for v in line.split(",")] for line in lines[1:]])
    # The loop spans the full plotted range, so an ordering or mapping mistake
    # would show up as points crowded into one corner of it.
    assert xy[:, 0].min() < -8000 and xy[:, 0].max() > 8000
    assert xy[:, 1].min() < -1.0 and xy[:, 1].max() > 1.0


def test_a_color_that_matches_nothing_is_reported_not_raised(figure, capsys):
    """The most ordinary mistake there is: the wrong color picked."""
    path, calibration = figure
    code = main([path, *_px_args(calibration), "--color", "255,0,255", "--tol", "0.02"])
    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "No pixels matched" in err
    assert "Traceback" not in err


def test_a_missing_image_is_reported_not_raised(capsys):
    code = main(["no_such_figure.png", "--px", "1,2", "3,4", "--data", "0,0", "1,1"])
    assert code == 1
    assert capsys.readouterr().err.startswith("error: ")


def test_neither_a_project_nor_a_calibration_is_a_usage_error(figure):
    """argparse handles this one, and its exit code is 2, not 1."""
    path, _ = figure
    with pytest.raises(SystemExit) as exit_info:
        main([path])
    assert exit_info.value.code == 2
