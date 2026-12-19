"""JSON-in / JSON-out bridge between the browser UI and the headless cores.

This is the **only** module the web front-end talks to. Everything crosses the
boundary as a JSON string (and, for the image, a raw RGBA byte buffer), which
keeps the Pyodide interop surface trivial: no proxy objects to destroy, no
numpy-to-JS conversion rules to get wrong, and every call is reproducible from a
plain Python REPL for debugging.

Design notes
------------
* **The image lives here, not in JS.** The browser decodes the file (its own
  PNG/JPEG decoder, so Pillow is not needed in the Pyodide build) and hands over
  one flat RGBA buffer; ``set_image`` drops the alpha channel and keeps an
  ``HxWx3`` uint8 array for the rest of the session.
* **Pixel coordinates are 1-based ``[x=column, y=row]``** everywhere in and out
  of this module, matching MATLAB and ``calibration.px``. The JS side converts
  to 0-based canvas coordinates at the very edge, in one place.
* **Points are carried in data units.** The UI converts to pixels for drawing
  via its own copy of the calibration maps, so dragging a point never needs a
  round trip through Python.
"""

import base64
import json

import numpy as np

from .axes_frame import detect_axes_frame
from .detect_markers import detect_markers
from .find_curve_colors import find_curve_colors
from .curve_type import detect_curve_type as _detect_curve_type
from .dominant_color import dominant_color
from .matfile import MatFileError, loadmat
from .plot_roi import plot_roi
from .trace_curve import trace_curve

__all__ = ["dispatch", "SESSION"]


class _Session:
    """Mutable per-tab state. One image at a time, mirroring the MATLAB app."""

    def __init__(self):
        self.img = None

    def require_image(self):
        if self.img is None:
            raise RuntimeError("Load an image first.")
        return self.img


SESSION = _Session()

# What the panels offer, which is everything the cores know how to run. A value
# from anywhere else is a typo or a project written by something that is not
# this app, and it has to be named rather than fall through to whichever branch
# happens to be last. "circle" is retired from the UI and still read here, since
# projects saved when it was on offer ask for it by name.
_CURVE_MODES = ("monovalued", "closed", "closed_initial", "multivalued")
_MARKER_METHODS = ("auto", "template", "centroid", "circle")

# The range the Number of points spinner offers, enforced here so a project or
# a script cannot ask for a resampling grid the panel would refuse.
_MIN_POINTS, _MAX_POINTS = 4, 5000

# A pixel count no figure reaches, past which the RGBA buffer alone is several
# gigabytes and the browser tab dies without saying why.
_MAX_PIXELS = 80_000_000


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _jsonable(obj):
    """Recursively convert numpy types to plain JSON-serializable Python."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "f" and not np.isfinite(obj).all():
            # Same rule as the scalar branch below, which an array would
            # otherwise slip past: json.dumps writes a bare NaN/Infinity, which
            # is not JSON, and JSON.parse in the worker rejects the whole reply.
            # One non-finite value would therefore lose the entire extraction
            # behind a parse error rather than a blank cell.
            return np.where(np.isfinite(obj), obj, None).tolist()
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        item = obj.item()
        # JSON has no NaN/Infinity; the UI treats null as "not available"
        return None if isinstance(item, float) and not np.isfinite(item) else item
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _numbers(value, complaint, count=None):
    """JSON numbers as a flat float array, or ``complaint`` if they are not.

    Numpy's own account of a bad value is accurate and useless in a status bar
    ("could not convert string to float: 'black'", "cannot reshape array of size
    2 into shape (1,1,3)"), and it arrives as a ValueError, which is
    exactly the class dispatch trusts to carry a message already written for
    the reader. Anything crossing from JS is therefore converted here, once,
    and refused in words.
    """
    try:
        arr = np.asarray(value, dtype=float).ravel()
        ok = arr.size > 0 and np.isfinite(arr).all()
    except (TypeError, ValueError):
        ok = False
    if not ok or (count is not None and arr.size != count):
        raise ValueError(complaint)
    return arr


def _calib(spec):
    """Normalize the calibration dict coming from JS.

    Two reference points each carry a value on both axes. Four carry one each,
    the X pair first, so only half of ``data`` is read and the unused half may
    be null.
    """
    shape = "A calibration needs either two reference points or four."
    px = _numbers(spec["px"], "Each calibration point needs a horizontal and a vertical value.")
    if px.size not in (4, 8):
        raise ValueError(shape)
    px = px.reshape(-1, 2)

    values = "Each reference point needs the data value its own axis is read from."
    try:
        data = np.asarray(spec["data"], dtype=float).reshape(px.shape)
    except (TypeError, ValueError):
        raise ValueError(values)
    read = (data[0:2, 0], data[2:4, 1]) if px.shape[0] == 4 else (data,)
    if not all(np.isfinite(v).all() for v in read):
        raise ValueError(values)

    return {
        "px": px,
        "data": data,
        "log_x": bool(spec.get("log_x", False)),
        "log_y": bool(spec.get("log_y", False)),
    }


def _exclude(spec):
    rects = spec.get("exclude_px") or []
    if not len(rects):
        return None
    corners = "Each excluded region needs four numbers: left, right, top and bottom."
    flat = _numbers(rects, corners)
    if flat.size % 4:
        raise ValueError(corners)
    return flat.reshape(-1, 4)


def _template(spec):
    """The marker-example rectangle from JS, or ``None`` when none was drawn."""
    rect = spec.get("template_px")
    if rect is None or not len(np.ravel(np.asarray(rect, dtype=object))):
        return None
    return _numbers(
        rect,
        "The marker example region needs four numbers: left, right, top and bottom.",
        4,
    )


def _as_bytes(buf):
    """Normalize whatever the caller passed in into real ``bytes``.

    A ``Uint8Array`` crossing the Pyodide boundary arrives as a ``JsBuffer``
    proxy whose unwrapping method has changed name across Pyodide releases, so
    both spellings are tried before falling back to the buffer protocol (which
    is what plain ``bytes``/``memoryview`` from the pure-Python tests hit).
    """
    if buf is None:
        return None
    # A JS `null`/`undefined` that slipped through arrives as a JsNull/JsProxy
    # object, which is not None and would fail obscurely in bytes() below.
    if type(buf).__name__ in ("JsNull", "JsUndefined"):
        return None
    for attr in ("to_bytes", "to_py"):
        conv = getattr(buf, attr, None)
        if callable(conv):
            return bytes(conv())
    return bytes(buf)


def _hex(rgb):
    r, g, b = (int(round(float(c) * 255)) for c in rgb)
    return "#%02x%02x%02x" % (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------

def set_image(buf, width, height):
    """Store an image from a flat RGBA byte buffer (browser-decoded).

    ``buf`` is ``width * height * 4`` bytes. Alpha is composited over white so a
    transparent-background PNG behaves like the white-page figure it represents,
    rather than leaving black pixels the color detector would latch onto.
    """
    w, h = int(width), int(height)
    if w < 1 or h < 1:
        # Checked before the buffer, whose expected length would otherwise be
        # quoted as zero or a negative number of bytes, and before the alpha
        # scan below, which on an empty array reports only that a reduction
        # operation has no identity.
        raise ValueError(f"An image of {w} by {h} pixels has nothing to digitize.")
    if w * h > _MAX_PIXELS:
        raise ValueError(
            f"An image of {w} by {h} pixels is too large to digitize; "
            f"the limit is {_MAX_PIXELS // 1_000_000} megapixels.")
    a = np.frombuffer(bytes(buf), dtype=np.uint8)
    expected = w * h * 4
    if a.size != expected:
        raise ValueError(f"RGBA buffer is {a.size} bytes, expected {expected}.")
    a = a.reshape(h, w, 4)
    alpha = a[:, :, 3]
    if alpha.min() == 255:
        # Fully opaque, which covers every JPEG and most PNGs. Compositing would
        # be the identity here, and skipping it avoids building three float64
        # copies of the image (tens of megabytes on a large figure).
        SESSION.img = np.ascontiguousarray(a[:, :, :3])
    else:
        rgb = a[:, :, :3].astype(np.float64)
        af = alpha[:, :, None].astype(np.float64) / 255.0
        SESSION.img = np.round(rgb * af + 255.0 * (1.0 - af)).astype(np.uint8)
    return {"width": int(width), "height": int(height)}


def detect_frame():
    """Green visual-aid box around the plot area, or ``None``."""
    img = SESSION.require_image()
    frame, found = detect_axes_frame(img)
    if not found or frame is None:
        return {"frame": None}
    return {"frame": [float(v) for v in np.ravel(frame)]}


# How far from the click to look for a line, in pixels. Wide enough for a click
# that missed, narrow enough that only one gridline is ever in range.
_SNAP_RADIUS = 12
# The faintest line worth snapping to, as a fraction of the window's own
# contrast. Below it the window is blank paper.
_SNAP_MIN_INK = 0.05
# A printed line is a few pixels across. Anything wider is a smear, a curve
# crossing at an angle or a label, and nothing to snap to.
_SNAP_MAX_WIDTH = 5
# Two candidate lines further apart than this are two different things, and
# which one the click meant is anyone's guess. Closer than it, they are one
# line read across its anti-aliased edge.
_SNAP_AMBIGUOUS_PX = 3.0


def _snap_lines(profile, across):
    """Index of the one line in this profile, or ``None`` if there is not one.

    Every local maximum tall enough to be ink is a candidate, and each is
    measured across its own half-height rather than against the tallest: a pale
    gridline beside a black curve has to be seen, or the ambiguity below cannot
    be noticed.
    """
    q = np.clip(profile - np.median(profile), 0.0, None)
    n = q.size
    if n < 3 or q.max() <= 0.0:
        return None
    # A line of the faintest usable contrast, running the width of the window.
    # `across` is how many pixels the profile was summed over, which is not `n`
    # at the edge of an image, where the window is clipped on one side only.
    floor = _SNAP_MIN_INK * across
    centers = []
    for i in range(n):
        if q[i] < floor:
            continue
        if (i > 0 and q[i] < q[i - 1]) or (i < n - 1 and q[i] < q[i + 1]):
            continue                      # not a local maximum
        half = 0.5 * q[i]
        a = i
        while a > 0 and q[a - 1] >= half:
            a -= 1
        b = i
        while b < n - 1 and q[b + 1] >= half:
            b += 1
        if b - a + 1 > _SNAP_MAX_WIDTH:
            continue                      # a smear, not a line
        w = q[a:b + 1]
        centers.append((float((np.arange(a, b + 1) * w).sum() / w.sum()), float(q[i])))
    if not centers:
        return None
    spread = max(c for c, _ in centers) - min(c for c, _ in centers)
    if spread > _SNAP_AMBIGUOUS_PX:
        # Two lines running the same way, a gridline and a data curve say.
        # Nothing here can tell which one was meant, and guessing wrong moves
        # the point further than the click ever was. Leave it where the person
        # put it; they can zoom in, or nudge the marker with the arrow keys.
        return None
    # Closer together than that they are one line, read as several bumps across
    # its anti-aliased edge. Take the darkest, which is the same answer for
    # every click in the window: the point of the snap is that two people
    # aiming at one gridline get one number, not two nearly equal ones.
    return max(centers, key=lambda ch: ch[1])[0]


def snap_to_gridline(x, y, axis="both"):
    """Pull a calibration click onto the gridline, tick or axis it was aiming at.

    Looks a dozen pixels around the click and reads the ink one axis at a time:
    a vertical line fixes the x, a horizontal one the y, a crossing fixes both,
    and an axis with nothing straight near it keeps the click's own value. A
    click on blank paper is left exactly where it was made.

    ``axis`` is ``"x"`` or ``"y"`` for a reference point that fixes one axis
    only, where the other coordinate carries no meaning and a line crossing it
    would move the marker for nothing.

    Reading the two axes separately is what makes it work. A centroid of
    everything dark in the window cannot: a line spanning the window has its
    centroid in the middle of the window, which is where the click already was,
    so such a snap only ever goes halfway. Darkness is measured against the
    paper rather than a fixed gray for the same reason, or a pale gridline
    scores nothing while the black data curve pulls the point onto itself.
    """
    img = SESSION.require_image()
    h, w = img.shape[0], img.shape[1]
    c0 = int(round(float(x)))
    r0 = int(round(float(y)))
    cols = np.arange(max(1, c0 - _SNAP_RADIUS), min(w, c0 + _SNAP_RADIUS) + 1)
    rows = np.arange(max(1, r0 - _SNAP_RADIUS), min(h, r0 + _SNAP_RADIUS) + 1)
    if cols.size == 0 or rows.size == 0:
        return {"px": [float(x), float(y)], "snapped": False}

    patch = img[rows[0] - 1:rows[-1], cols[0] - 1:cols[-1], :].astype(np.float64) / 255.0
    lum = patch.mean(axis=2)
    # How much darker than the paper, rather than darker than a fixed gray: the
    # paper is whatever the window is mostly made of, so a pale gridline on
    # white and a white gridline on a dark ground both read as ink.
    ink = np.clip(np.percentile(lum, 90) - lum, 0.0, None)
    if ink.max() < _SNAP_MIN_INK:
        return {"px": [float(x), float(y)], "snapped": False}

    kx = _snap_lines(ink.sum(axis=0), rows.size) if axis in ("both", "x") else None
    ky = _snap_lines(ink.sum(axis=1), cols.size) if axis in ("both", "y") else None
    sx = None if kx is None else cols[0] + kx
    sy = None if ky is None else rows[0] + ky
    return {
        "px": [float(x) if sx is None else sx, float(y) if sy is None else sy],
        "snapped": sx is not None or sy is not None,
    }


def color_at(x, y):
    """RGB in [0,1] under a pixel (used by 'Pick from image')."""
    img = SESSION.require_image()
    h, w = img.shape[0], img.shape[1]
    c = min(max(1, int(round(float(x)))), w)
    r = min(max(1, int(round(float(y)))), h)
    rgb = img[r - 1, c - 1, :].astype(np.float64) / 255.0
    return {"rgb": rgb.tolist(), "hex": _hex(rgb)}


def suggest_colors(calibration, mode="line", max_colors=6):
    """Auto-detected candidate curve colors, most likely first (swatch popup)."""
    img = SESSION.require_image()
    roi_px = plot_roi(img, _calib(calibration))
    colors, counts, tols = find_curve_colors(img, roi_px, int(max_colors), mode)
    out = []
    for i in range(np.asarray(colors).shape[0]):
        rgb = np.asarray(colors)[i, :].astype(float)
        out.append({
            "rgb": rgb.tolist(),
            "hex": _hex(rgb),
            "count": int(np.ravel(counts)[i]),
            "tolerance": float(np.ravel(tols)[i]),
        })
    return {"colors": out, "roi_px": [float(v) for v in np.ravel(roi_px)]}


def detect_curve_type(calibration):
    """Whether the plot region is drawn as a line or as discrete markers."""
    img = SESSION.require_image()
    roi_px = plot_roi(img, _calib(calibration))
    mode, n_markers = _detect_curve_type(img, roi_px)
    return {"mode": mode, "markers": int(n_markers)}


def template_color(box_px):
    """The color of the marker inside the example rectangle."""
    img = SESSION.require_image()
    box = _numbers(
        box_px,
        "The marker example region needs four numbers: left, right, top and bottom.",
        4,
    )
    color, tol = dominant_color(img, box)
    if np.asarray(color).shape[0] == 0:
        raise ValueError(
            "The marker example is all one color, so there is no marker in it to read. "
            "Draw it a little wider, so the page shows around the marker."
        )
    rgb = np.asarray(color)[0, :].astype(float)
    return {"rgb": rgb.tolist(), "hex": _hex(rgb), "tolerance": float(np.ravel(tol)[0])}


def extract(calibration, opts):
    """Run the tracer or the marker detector and return points in data units.

    Mirrors ``PlotDigitizer.extract``: in line mode an *absent* tolerance means
    "use the connectivity ladder", which is what makes a whole curve bridge into
    a single stroke; the tolerance it settles on comes back as
    ``info.tolerance_used`` so the UI can show what actually happened.
    """
    img = SESSION.require_image()
    calib = _calib(calibration)
    is_line = str(opts.get("mode", "line")).lower().startswith("line")

    tolerance = opts.get("tolerance", None)
    if tolerance is not None:
        tolerance = float(_numbers(
            tolerance, "The color tolerance has to be a single number.", 1)[0])
        if tolerance < 0:
            raise ValueError("The color tolerance has to be a number, zero or more.")

    curve_mode = str(opts.get("curve_mode", "monovalued"))
    if curve_mode not in _CURVE_MODES:
        raise ValueError(f"There is no curve mode called {curve_mode!r}.")

    common = {
        "target_color": _numbers(
            opts["target_color"],
            "The curve color has to be three numbers, one per RGB channel.", 3),
        "curve_mode": curve_mode,
        "exclude_px": _exclude(opts),
        "first_point": str(opts.get("first_point", "auto")),
    }

    if is_line:
        core_opts = dict(common)
        # None => ladder search; a number => used verbatim
        core_opts["tolerance"] = tolerance
        # numpy would otherwise refuse a bad count in terms of its own
        # resampling grid, one point shorter than what was asked for and by a
        # name nobody typed: "Number of samples, -4, must be non-negative."
        points_complaint = (
            f"The number of points has to be a whole number "
            f"from {_MIN_POINTS} to {_MAX_POINTS}.")
        n_points = int(_numbers(
            opts.get("number_points", 100), points_complaint, 1)[0])
        if not _MIN_POINTS <= n_points <= _MAX_POINTS:
            raise ValueError(points_complaint)
        core_opts["number_points"] = n_points
        dash_gap_factor = float(_numbers(
            opts.get("dash_gap_factor", 3.0),
            "The dash gap has to be a single number.", 1)[0])
        if dash_gap_factor <= 0:
            raise ValueError("The dash gap has to be a number greater than zero.")
        core_opts["dash_gap_factor"] = dash_gap_factor
        core_opts["bridge_occluded"] = bool(opts.get("bridge_occluded", True))
        core_opts["split_merged"] = bool(opts.get("split_merged", True))
        xy, info = trace_curve(img, calib, core_opts)
    else:
        core_opts = dict(common)
        core_opts["tolerance"] = 0.25 if tolerance is None else tolerance
        method = str(opts.get("method", "auto")).lower()
        if method not in _MARKER_METHODS:
            raise ValueError(f"There is no marker method called {method!r}.")
        core_opts["method"] = method
        core_opts["template_px"] = _template(opts)
        xy, info = detect_markers(img, calib, core_opts)

    xy = np.atleast_2d(np.asarray(xy, dtype=float))

    # keep only the diagnostics the UI actually shows; the tracer's internal
    # graph/skeleton dumps are large and would dominate the JSON payload
    keep = ("closed", "tolerance_used", "stroke_width_px", "mask_pixels", "roi_px",
            "method", "radius_px", "dash_bridges", "branch_split_px", "template_size",
            "template_user", "tips_extended", "tip_extend_px",
            "initial_branch_px")
    slim = {k: info[k] for k in keep if k in info}

    return {"xy": _jsonable(xy), "info": _jsonable(slim)}


def _project_image(raw):
    """The figure out of a ``.pdig``, as ``HxWx3`` uint8, or a refusal in words.

    The MAT-file reader drops trailing singleton dimensions the way MATLAB
    itself does, so a project holding an empty or one-pixel figure arrives as a
    1-D array or as a bare scalar, and every shape-based line below would then
    fail with an IndexError about a tuple. An alpha channel is dropped rather
    than carried along: the PNG written for the UI is three bytes per pixel,
    and a fourth would shift every row of the image after the first.
    """
    img = np.asarray(raw)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] < 3 or min(img.shape[:2]) < 1:
        raise ValueError(
            "The figure stored in this project is not a usable image: it has "
            "no width and height to digitize."
        )
    return np.ascontiguousarray(img[:, :, :3]).astype(np.uint8)


def read_pdig(buf):
    """Read a legacy MATLAB ``.pdig`` project (a MAT-file) into a plain dict."""
    s = loadmat(bytes(buf))

    def get(name, default):
        v = s.get(name, default)
        return default if v is None else v

    # Any MAT-file can be renamed to .pdig, and the Open dialog cannot tell them
    # apart, so say what is actually wrong instead of failing on a missing key.
    calib_raw = s.get("calibration")
    if "img" not in s or not isinstance(calib_raw, dict):
        raise ValueError(
            "This is a MATLAB MAT-file, but not a Plot Digitizer project: it "
            "holds no figure and no reference points."
        )
    if np.size(calib_raw.get("px", [])) not in (4, 8):
        # The MATLAB app let a project be saved before its axes were
        # calibrated, leaving px empty. Nothing downstream can work from that,
        # and the reshape below would only say "cannot reshape array of size 0".
        raise ValueError(
            "This project was saved before its axes were calibrated, so it "
            "holds no reference points. Load the figure and calibrate it here."
        )
    img = _project_image(s["img"])
    SESSION.img = img

    points = np.atleast_2d(np.asarray(get("points", np.zeros((0, 2))), dtype=float))
    if points.size == 0:
        points = np.zeros((0, 2))

    exclude = np.asarray(get("exclude_regions", np.zeros((0, 4))), dtype=float)
    exclude = np.atleast_2d(exclude) if exclude.size else np.zeros((0, 4))

    # The MATLAB app writes a marker example as an empty 0x4 when none was
    # drawn, and the UI wants one flat [left, right, top, bottom] or nothing.
    template = np.asarray(get("marker_template", np.zeros((0, 4))), dtype=float).ravel()
    template = template.tolist() if template.size == 4 else None

    return {
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        # A base64 PNG, so the UI can paint the figure without re-reading the
        # file. Raw pixels would be several times larger over this JSON hop.
        "img_png_base64": _png_base64(img),
        "calibration": {
            "px": np.asarray(calib_raw["px"], dtype=float).reshape(-1, 2).tolist(),
            "data": np.asarray(calib_raw["data"], dtype=float).reshape(-1, 2).tolist(),
            "log_x": bool(calib_raw.get("log_x", False)),
            "log_y": bool(calib_raw.get("log_y", False)),
        },
        "target_color": np.asarray(get("target_color", [0, 0, 0]), dtype=float).ravel().tolist(),
        "color_picked": bool(get("color_picked", False)),
        "tolerance": float(get("tolerance", 0.25)),
        "mode": str(get("mode", "Line (curve)")),
        # "Closed loop", not the app's current default, on purpose: a file
        # that predates the setting was written when closed was the default,
        # and reading it any other way would change what it means.
        "curve_mode": str(get("curve_mode", "Closed loop")),
        "n_points": int(get("n_points", 100)),
        "xlabel": str(get("xlabel", "X [units]")),
        "ylabel": str(get("ylabel", "Y [units]")),
        "points": points.tolist(),
        "user_edited": bool(get("user_edited", False)),
        "exclude_px": exclude.tolist(),
        # Everything below is written by the MATLAB app, and dropping any of
        # it would make a project re-extract to something its own tool never
        # produced, silently, these being the settings with no visible trace in
        # the figure. The command line reads the same list
        # (io_utils._load_project_mat). Each default is what a file predating
        # that setting means, not today's default, as with curve_mode.
        "marker_template": template,
        "first_point": str(get("first_point", "auto")),
        "dash_gap_factor": float(get("dash_gap_factor", 3.0)),
        "split_merged": bool(get("split_merged", True)),
        "bridge_occluded": bool(get("bridge_occluded", True)),
        # How the points are written out. Not an extraction setting, so a
        # project predating these exports the way both apps always did.
        "sig_figs": _sig_figs(get("sig_figs", 6)),
        "export_format": str(get("export_format", "csv")),
        "col_sep": str(get("col_sep", ",")),
        "dec_sep": str(get("dec_sep", ".")),
    }


def _sig_figs(value):
    """A saved digit count, or ``"full"`` for every digit a value holds."""
    if isinstance(value, str):
        return "full" if value.strip().lower() == "full" else 6
    try:
        return int(np.ravel(np.asarray(value, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        return 6


def _png_base64(img):
    """Encode an HxWx3 uint8 array as a base64 PNG, using only the stdlib.

    Pillow is deliberately not a dependency of the browser build, and this runs
    once per legacy-project open, so a minimal zlib-backed PNG writer is enough.
    """
    import struct
    import zlib

    h, w = img.shape[0], img.shape[1]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


# Exceptions raised deliberately, whose message is already a sentence written for
# whoever is using the app. Anything else reaching dispatch is a defect, and its
# type is the most useful thing a bug report can carry, so that one is kept.
_MESSAGE_ONLY = (ValueError, RuntimeError, MatFileError)

_HANDLERS = {
    "set_image": set_image,
    "detect_frame": detect_frame,
    "snap_to_gridline": snap_to_gridline,
    "color_at": color_at,
    "suggest_colors": suggest_colors,
    "detect_curve_type": detect_curve_type,
    "template_color": template_color,
    "extract": extract,
    "read_pdig": read_pdig,
}


def dispatch(action, payload_json="{}", buf=None):
    """Single entry point called by the worker.

    ``payload_json`` is a JSON string of keyword arguments; ``buf`` carries raw
    bytes for the calls that need them (``set_image``, ``read_pdig``). Returns a
    JSON string: ``{"ok": true, "result": ...}`` or ``{"ok": false, "error": ...}``.
    Errors are returned rather than raised so one bad call cannot leave the
    worker in a broken state.
    """
    try:
        fn = _HANDLERS.get(action)
        if fn is None:
            raise ValueError(f"Unknown action: {action}")
        kwargs = json.loads(payload_json or "{}")
        if buf is not None:
            kwargs["buf"] = _as_bytes(buf)
        result = fn(**kwargs)
        return json.dumps({"ok": True, "result": _jsonable(result)})
    except Exception as exc:
        # This lands in the status bar verbatim, so it has to read as a message
        # rather than as a traceback line. See _MESSAGE_ONLY.
        message = str(exc) if isinstance(exc, _MESSAGE_ONLY) else f"{type(exc).__name__}: {exc}"
        return json.dumps({"ok": False, "error": message})
