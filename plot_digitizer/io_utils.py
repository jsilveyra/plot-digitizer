"""Image / project / CSV IO for the digitizer.

Image decode is via Pillow (verified bit-identical to MATLAB ``imread`` on the
sample PNGs).

Two project formats are read, and :func:`load_project` picks between them by
content rather than by file name:

``.pdig.json``
    What the browser app writes: plain JSON with the image inlined as a data
    URL. Needs nothing but the standard library plus Pillow.
``.pdig``
    What the MATLAB edition wrote: a MAT-file with a custom extension, read by
    :mod:`~plot_digitizer.matfile`. Kept readable so no existing project is
    stranded.

Both come back as the same dict, so the CLI has one code path.
"""

import base64
import binascii
import io
import json

import numpy as np

from .matfile import loadmat

#: What a project is identified by. Two strings name this one format and both
#: open; the first is what a save writes.
PROJECT_FORMAT = "plot-digitizer"
PROJECT_FORMATS = (PROJECT_FORMAT, "maganalyst-plot-digitizer")


def load_image(path):
    """Load an image as an ``HxWx3`` uint8 RGB array (matches MATLAB imread)."""
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))


def _decode_data_url(url):
    """Decode a ``data:image/...;base64,...`` URL into an ``HxWx3`` uint8 array."""
    from PIL import Image

    marker = "base64,"
    at = url.find(marker)
    if at < 0:
        raise ValueError("Project image is not a base64 data URL.")
    try:
        raw = base64.b64decode(url[at + len(marker):])
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Project image could not be decoded: {exc}") from exc
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))


def load_project(path):
    """Load a project file into a plain dict, JSON or MAT-file alike.

    Returns the fields the app stores: ``img``, ``calibration`` (with ``px``,
    ``data``, ``log_x``, ``log_y``), ``target_color``, ``color_picked``,
    ``tolerance``, ``tolerance_user_edited``, ``mode``, ``curve_mode``,
    ``method``, ``n_points``, ``dash_gap_factor``, ``split_merged``,
    ``exclude_px``, ``xlabel``, ``ylabel``.

    Pixel positions (``calibration["px"]``, ``exclude_px``, ``template_px``)
    are 1-based ``[column, row]``, as in MATLAB: the pixel numpy reads as
    ``img[r, c]`` sits at ``[c + 1, r + 1]``. Subtract 1 before indexing an
    array. Points are in data units and need no conversion.
    """
    with open(path, "rb") as fh:
        head = fh.read(1)
    # A JSON project starts with '{'; a MAT-file starts with its text header.
    if head == b"{":
        return _load_project_json(path)
    return _load_project_mat(path)


def _load_project_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        p = json.load(fh)
    if p.get("format") not in PROJECT_FORMATS:
        raise ValueError(f"{path} is not a Plot Digitizer project file.")
    if not p.get("image"):
        raise ValueError(f"{path} has no image in it.")

    calib = p["calibration"]
    return {
        "img": _decode_data_url(p["image"]),
        "calibration": {
            "px": np.asarray(calib["px"], dtype=float).reshape(-1, 2),
            "data": np.asarray(calib["data"], dtype=float).reshape(-1, 2),
            "log_x": bool(calib.get("log_x", False)),
            "log_y": bool(calib.get("log_y", False)),
        },
        "target_color": np.asarray(p.get("targetColor") or [0, 0, 0], dtype=float).ravel(),
        "color_picked": bool(p.get("colorPicked", False)),
        "tolerance": float(p.get("tolerance", 0.25)),
        # Whether the tolerance above was typed in rather than auto-suggested.
        # In line mode that is the difference between using it verbatim and
        # letting the tracer search its own ladder, so a project that records it
        # only reproduces here if this is carried across too.
        "tolerance_user_edited": bool(p.get("toleranceUserEdited", False)),
        # The JSON format stores the app's own short keys; the CLI works in the
        # MATLAB labels, so they are translated here rather than in two callers.
        "mode": "Line (curve)" if p.get("mode", "line") == "line" else "Discrete markers",
        # The fallback is the legacy default, deliberately not the current
        # one: every project the app writes carries this key, so reaching
        # it at all means a file old enough to predate the setting.
        "curve_mode": _CURVE_LABEL.get(p.get("curveMode", "closed"), "Multivalued"),
        "method": str(p.get("method", "template")),
        "n_points": int(p.get("nPoints", 100)),
        "dash_gap_factor": float(p.get("dashGapFactor", 3.0)),
        # Absent from projects written before merged-branch splitting existed;
        # on is the shipping default, and it is a no-op on a curve with no
        # merged stretch, so an old project reads back the same either way.
        "split_merged": bool(p.get("splitMerged", True)),
        "exclude_px": _as_rects(p.get("excludeRegions")),
        # The marker example rectangle, when the project has one. Without it a
        # project that only extracts thanks to a user-pointed template extracts
        # to something else entirely here.
        "template_px": _as_rects(p.get("markerTemplate")),
        "first_point": str(p.get("firstPoint", "auto")),
        "bridge_occluded": bool(p.get("bridgeOccluded", True)),
        "xlabel": str(p.get("xlabel", "X [units]")),
        "ylabel": str(p.get("ylabel", "Y [units]")),
    }


def _load_project_mat(path):
    s = loadmat(path)

    def get(name, default):
        v = s.get(name, default)
        return default if v is None else v

    # Any MAT-file can carry the .pdig extension, so say what is actually wrong
    # rather than failing on a missing key.
    calib_raw = s.get("calibration")
    if "img" not in s or not isinstance(calib_raw, dict):
        raise ValueError(
            f"{path} is a MATLAB MAT-file, but not a Plot Digitizer project: it "
            "holds no figure and no reference points."
        )
    if np.size(calib_raw.get("px", [])) not in (4, 8):
        raise ValueError(
            f"{path} was saved before its axes were calibrated, so it holds no "
            "reference points. Pass an image with --px and --data instead."
        )
    calibration = {
        "px": np.asarray(calib_raw["px"], dtype=float).reshape(-1, 2),
        "data": np.asarray(calib_raw["data"], dtype=float).reshape(-1, 2),
        "log_x": bool(calib_raw.get("log_x", False)),
        "log_y": bool(calib_raw.get("log_y", False)),
    }
    return {
        "img": np.asarray(s["img"]),
        "calibration": calibration,
        "target_color": np.asarray(get("target_color", [0, 0, 0]), dtype=float).ravel(),
        "color_picked": bool(get("color_picked", False)),
        "tolerance": float(get("tolerance", 0.25)),
        # Always honored, which is what the MATLAB app does when it opens one
        # of its own projects ("honor the saved tolerance on the next Extract").
        # The format carries no separate flag of its own. Deriving one from
        # whether the color was picked would send a project whose color was
        # auto-detected through the connectivity ladder instead of the tolerance
        # it was saved with, so the same file would give two answers in the two
        # tools. A tolerance that reached a saved project is the tolerance that
        # project extracted at, however it was arrived at.
        "tolerance_user_edited": True,
        "mode": str(get("mode", "Line (curve)")),
        # "Closed loop", not the app's current default, on purpose: a file
        # that predates the setting was written when closed was the default,
        # and reading it any other way would change what it means.
        "curve_mode": str(get("curve_mode", "Closed loop")),
        "method": "auto",  # the MATLAB format predates the method choice
        "n_points": int(get("n_points", 100)),
        "dash_gap_factor": 3.0,
        "split_merged": bool(get("split_merged", True)),
        "exclude_px": _as_rects(get("exclude_regions", None)),
        "template_px": _as_rects(get("marker_template", None)),
        # The MATLAB format predates the setting, so its files mean "auto".
        "first_point": str(get("first_point", "auto")),
        "bridge_occluded": bool(get("bridge_occluded", True)),
        "xlabel": str(get("xlabel", "H [A/m]")),
        "ylabel": str(get("ylabel", "B [T]")),
    }


_CURVE_LABEL = {
    "closed": "Closed loop",
    "closed_initial": "Closed loop + initial curve",
    "monovalued": "Monovalued curve",
    "multivalued": "Multivalued",
}


def _as_rects(value):
    """Normalize saved exclusion rectangles to an ``Nx4`` array, or ``None``."""
    if value is None:
        return None
    rects = np.atleast_2d(np.asarray(value, dtype=float))
    if rects.size == 0 or rects.shape[1] != 4:
        return None
    return rects


def curve_mode_key(curve_mode_label):
    """Map the GUI CurveMode label to the ``opts.curve_mode`` key."""
    return {
        "Closed loop": "closed",
        "Closed loop + initial curve": "closed_initial",
        "Monovalued curve": "monovalued",
    }.get(curve_mode_label, "multivalued")


def _csv_field(text):
    """Quote a header field holding a comma, a quote or a newline.

    Axis labels are free text and a comma in one ("H, applied field [A/m]")
    would otherwise split the header into three columns for a two-column file.
    Same rule as the browser app's own exporter, so both write the same file.
    """
    s = str(text)
    return '"' + s.replace('"', '""') + '"' if any(c in s for c in ',"\r\n') else s


def write_csv(path, xy, xlabel="H [A/m]", ylabel="B [T]"):
    """Write ``Nx2`` data as CSV with an ``xlabel,ylabel`` header."""
    xy = np.asarray(xy, dtype=float)
    header = f"{_csv_field(xlabel)},{_csv_field(ylabel)}"
    np.savetxt(path, xy, delimiter=",", header=header, comments="", fmt="%.10g")
