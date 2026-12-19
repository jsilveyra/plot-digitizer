"""Load MATLAB oracle dumps (parity/fixtures/*.mat) as plain dicts."""

import glob
import os

import numpy as np
import scipy.io as sio

FIXDIR = os.path.join(os.path.dirname(__file__), "fixtures")


def fixture_paths():
    """Oracle dumps, one per digitized project.

    Only the top level of fixtures/; support/ holds auxiliary captures
    (e.g. conv2_probe.mat) that are not project dumps and would otherwise be
    parametrized into every fixture-driven test.
    """
    return sorted(glob.glob(os.path.join(FIXDIR, "*.mat")))


def all_mat_paths():
    """Every MAT-file here, support captures included.

    Only the MAT-file reader wants these: the more varied the MATLAB output it
    is checked against, the better, and the support captures carry types the
    project dumps do not.
    """
    return fixture_paths() + sorted(glob.glob(os.path.join(FIXDIR, "support", "*.mat")))


def load_fixture(path):
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    return {k: v for k, v in d.items() if not k.startswith("__")}


def as_bool(a):
    return np.asarray(a) != 0


def calibration_of(fx):
    return {
        "px": np.asarray(fx["calib_px"], dtype=float).reshape(2, 2),
        "data": np.asarray(fx["calib_data"], dtype=float).reshape(2, 2),
        "log_x": bool(np.ravel(fx["calib_log_x"])[0]),
        "log_y": bool(np.ravel(fx["calib_log_y"])[0]),
    }


def line_fixtures():
    for p in fixture_paths():
        fx = load_fixture(p)
        if "Line" in str(fx["mode"]):
            yield os.path.basename(p), fx


def marker_fixtures():
    for p in fixture_paths():
        fx = load_fixture(p)
        if "Line" not in str(fx["mode"]):
            yield os.path.basename(p), fx
