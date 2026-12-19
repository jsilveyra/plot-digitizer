"""The in-house MAT-file reader, pinned against scipy.

``plot_digitizer/matfile.py`` exists so the browser build does not have to carry
a 14 MB scipy wheel for one menu item. That trade is only safe if the reader
agrees with scipy on real MATLAB files, so this compares the two variable by
variable on every parity fixture: those are genuine R2025b dumps and between
them cover the whole feature set a ``.pdig`` uses (compressed elements, images,
logicals, char, nested structs, cells, and MATLAB's habit of storing a double
array in the narrowest integer type its values fit).

The last test writes a ``.pdig`` the way the MATLAB app does and reads it back
through the real ``read_pdig`` entry point, which is the flow a user actually
takes. scipy is a test-only dependency here.
"""

import numpy as np
import pytest

from plot_digitizer.matfile import MatFileError, loadmat
from plot_digitizer.web_api import read_pdig

sio = pytest.importorskip("scipy.io", reason="scipy is only needed to check the reader")


def _plain(value):
    """Flatten scipy's mat_struct objects into dicts so the two can be compared."""
    if type(value).__name__ == "mat_struct":
        return {k: _plain(getattr(value, k)) for k in value._fieldnames}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [_plain(v) for v in value.ravel()]
    return value


def _assert_same(expected, actual, where):
    assert type(expected) is type(actual), f"{where}: {type(expected)} vs {type(actual)}"
    if isinstance(expected, dict):
        assert set(expected) == set(actual), f"{where}: field names differ"
        for key in expected:
            _assert_same(expected[key], actual[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), f"{where}: length differs"
        for i, (e, a) in enumerate(zip(expected, actual)):
            _assert_same(e, a, f"{where}[{i}]")
    elif isinstance(expected, np.ndarray):
        assert expected.shape == actual.shape, f"{where}: shape differs"
        assert expected.dtype == actual.dtype, f"{where}: dtype differs"
        assert np.array_equal(expected, actual), f"{where}: values differ"
    else:
        assert expected == actual, f"{where}: {expected!r} vs {actual!r}"


def test_matches_scipy_on_every_fixture(fixture_path):
    reference = {k: _plain(v) for k, v in
                 sio.loadmat(fixture_path, squeeze_me=True, struct_as_record=False).items()
                 if not k.startswith("__")}
    ours = {k: _plain(v) for k, v in loadmat(fixture_path).items()}

    assert set(reference) == set(ours)
    assert reference, "the fixture holds no variables, so this would pass vacuously"
    for name in reference:
        _assert_same(reference[name], ours[name], name)


def test_reads_bytes_and_file_objects_alike(fixture_path):
    with open(fixture_path, "rb") as fh:
        from_handle = loadmat(fh)
    with open(fixture_path, "rb") as fh:
        from_bytes = loadmat(fh.read())
    assert set(from_handle) == set(from_bytes) == set(loadmat(fixture_path))


def test_rejects_files_that_are_not_mat_files(tmp_path):
    junk = tmp_path / "not.pdig"
    junk.write_bytes(b"PK\x03\x04" + b"\0" * 200)
    with pytest.raises(MatFileError, match="Not a MAT-file"):
        loadmat(junk)


def test_names_v73_as_the_reason_it_cannot_be_read(tmp_path):
    # v7.3 is HDF5 under a MAT-file-looking header; scipy cannot read one
    # either, so the point is that the message says which format it is.
    head = b"MATLAB 7.3 MAT-file, Platform: PCWIN64".ljust(124, b" ")
    fake = tmp_path / "v73.pdig"
    fake.write_bytes(head + b"\x00\x02IM" + b"\0" * 64)
    with pytest.raises(MatFileError, match="v7.3"):
        loadmat(fake)


def test_round_trip_through_a_matlab_style_pdig(tmp_path):
    """A .pdig written like the MATLAB app writes one, opened by the web API."""
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    project = {
        "version": 1.0,
        "img": img,
        "img_path": "C:/figures/loop.png",
        "calibration": {
            "px": np.array([[10.0, 200.0], [300.0, 20.0]]),
            "data": np.array([[-2.0e4, -1.5], [0.0, 1.5]]),
            "log_x": False,
            "log_y": False,
        },
        "target_color": np.array([0.1, 0.2, 0.9]),
        "color_picked": True,
        "points": np.array([[-1.0, -0.5], [0.0, 0.25], [1.0, 0.5]]),
        "user_edited": False,
        "xlabel": "H [A/m]",
        "ylabel": "B [T]",
        "mode": "Line (curve)",
        "n_points": 100.0,
        "tolerance": 0.31,
        "dash_gap_factor": 3.0,
        "curve_mode": "Closed loop",
        "exclude_regions": np.array([[5.0, 15.0, 5.0, 15.0]]),
        "marker_template": np.array([[4.0, 12.0, 6.0, 14.0]]),
        "first_point": "min_x",
        "split_merged": False,
        "bridge_occluded": False,
    }
    path = tmp_path / "loop.pdig"
    sio.savemat(path, project, do_compression=True)

    out = read_pdig(path.read_bytes())

    assert out["width"] == 32 and out["height"] == 24
    assert out["calibration"]["px"] == project["calibration"]["px"].tolist()
    assert out["calibration"]["data"] == project["calibration"]["data"].tolist()
    assert out["calibration"]["log_x"] is False
    assert out["mode"] == "Line (curve)" and out["curve_mode"] == "Closed loop"
    assert out["xlabel"] == "H [A/m]" and out["ylabel"] == "B [T]"
    assert out["n_points"] == 100
    assert out["tolerance"] == pytest.approx(0.31)
    assert out["color_picked"] is True and out["user_edited"] is False
    assert out["points"] == project["points"].tolist()
    assert out["exclude_px"] == project["exclude_regions"].tolist()
    assert out["target_color"] == pytest.approx(project["target_color"].tolist())
    # The PNG the UI paints has to be the image that went in.
    assert out["img_png_base64"].startswith("iVBORw0KGgo")


def test_the_settings_with_no_visible_trace_survive_the_open(tmp_path):
    """Everything the MATLAB app saves has to arrive, not just what shows.

    These five have to arrive here as well as on the command line, or the
    same project extracts to different numbers in the two tools, and does it
    silently, because none of them leaves a mark on the figure: the marker
    example, where the sequence starts, and the three tracer switches.
    """
    project = {
        "img": np.zeros((8, 8, 3), dtype=np.uint8),
        "calibration": {"px": np.array([[1.0, 8.0], [8.0, 1.0]]),
                        "data": np.array([[0.0, 0.0], [1.0, 1.0]]),
                        "log_x": False, "log_y": False},
        "marker_template": np.array([[4.0, 12.0, 6.0, 14.0]]),
        "first_point": "max_y",
        "dash_gap_factor": 5.5,
        "split_merged": False,
        "bridge_occluded": False,
    }
    path = tmp_path / "settings.pdig"
    sio.savemat(path, project, do_compression=True)

    out = read_pdig(path.read_bytes())
    assert out["marker_template"] == [4.0, 12.0, 6.0, 14.0]
    assert out["first_point"] == "max_y"
    assert out["dash_gap_factor"] == pytest.approx(5.5)
    assert out["split_merged"] is False
    assert out["bridge_occluded"] is False


def test_a_saved_tolerance_is_honored_however_the_color_was_arrived_at(tmp_path):
    """The MATLAB app's own rule, which the two readers here now share.

    Opening a `.pdig` in MATLAB sets tolerance_user_edited unconditionally:
    honor the saved tolerance on the next Extract. The format has no flag of
    its own, and a picked color cannot stand in for one here, or a project
    whose color was auto-detected re-extracts through the connectivity ladder
    instead of at the tolerance it was saved with, and the same file gives two
    different answers in the two tools. A tolerance that reached a saved
    project is the tolerance that project extracted at.
    """
    from plot_digitizer.io_utils import load_project

    for picked in (True, False):
        path = tmp_path / f"picked_{picked}.pdig"
        sio.savemat(path, {
            "img": np.zeros((8, 8, 3), dtype=np.uint8),
            "calibration": {"px": np.array([[1.0, 8.0], [8.0, 1.0]]),
                            "data": np.array([[0.0, 0.0], [1.0, 1.0]]),
                            "log_x": False, "log_y": False},
            "color_picked": picked,
            "tolerance": 0.42,
            "mode": "Line (curve)",
        }, do_compression=True)

        proj = load_project(str(path))
        assert proj["tolerance"] == pytest.approx(0.42)
        assert proj["tolerance_user_edited"] is True, (
            f"a color that was auto-detected (color_picked={picked}) must not "
            "cost the project the tolerance it was saved with")


def test_a_project_predating_a_setting_reads_as_that_settings_own_default(tmp_path):
    """An old file means the default it was written under, not today's."""
    path = tmp_path / "old.pdig"
    sio.savemat(path, {
        "img": np.zeros((8, 8, 3), dtype=np.uint8),
        "calibration": {"px": np.array([[1.0, 8.0], [8.0, 1.0]]),
                        "data": np.array([[0.0, 0.0], [1.0, 1.0]]),
                        "log_x": False, "log_y": False},
    }, do_compression=True)

    out = read_pdig(path.read_bytes())
    assert out["marker_template"] is None
    assert out["first_point"] == "auto"
    assert out["dash_gap_factor"] == pytest.approx(3.0)
    assert out["split_merged"] is True
    assert out["bridge_occluded"] is True


def test_an_uncalibrated_project_says_so(tmp_path):
    """The MATLAB app allowed saving before calibrating; px is then empty."""
    path = tmp_path / "uncalibrated.pdig"
    sio.savemat(path, {
        "img": np.zeros((8, 8, 3), dtype=np.uint8),
        "calibration": {"px": np.zeros((0, 0)), "data": np.zeros((0, 0)),
                        "log_x": False, "log_y": False},
    }, do_compression=True)

    with pytest.raises(ValueError, match="before its axes were calibrated"):
        read_pdig(path.read_bytes())


def test_a_project_with_no_points_yet_opens(tmp_path):
    """An empty MATLAB array is 0x0 or 0x2; either must come back as no points."""
    path = tmp_path / "blank.pdig"
    sio.savemat(path, {
        "img": np.zeros((8, 8, 3), dtype=np.uint8),
        "calibration": {"px": np.array([[1.0, 8.0], [8.0, 1.0]]),
                        "data": np.array([[0.0, 0.0], [1.0, 1.0]]),
                        "log_x": False, "log_y": False},
        "points": np.zeros((0, 2)),
        "exclude_regions": np.zeros((0, 4)),
    }, do_compression=True)

    out = read_pdig(path.read_bytes())
    assert out["points"] == []
    assert out["exclude_px"] == []
