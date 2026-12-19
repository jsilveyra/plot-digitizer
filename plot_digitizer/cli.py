"""Headless CLI for the Plot Digitizer.

Exercises the cores end-to-end without a GUI. Two ways to supply inputs:

  1. Reproduce an existing app project (mirrors the app's Extract flow exactly),
     in either the browser app's ``.pdig.json`` format or the MATLAB edition's
     ``.pdig``::

       python -m plot_digitizer.cli --project fig.pdig.json -o out.csv

     A project's significant figures, column separator and decimal mark belong
     to the app's export panel. What is written here is one fixed format.

  2. Give an image + calibration directly::

       python -m plot_digitizer.cli fig.png \
           --px 100,500 900,100 --data -20000,-60 0,60 \
           --mode line --curve closed -n 100 --color 0,0,0 --tol 0.15 \
           -o out.csv

Calibration points: ``--px x1,y1 x2,y2`` are pixel coords (x=column, y=row,
1-based, as clicked in the GUI); ``--data X1,Y1 X2,Y2`` their data values.
"""

import argparse
import sys

import numpy as np

from .io_utils import load_image, load_project, curve_mode_key, write_csv
from .find_curve_colors import find_curve_colors
from .matfile import MatFileError
from .plot_roi import plot_roi
from .trace_curve import trace_curve
from .detect_markers import detect_markers


def _pair(s):
    a, b = s.split(",")
    return float(a), float(b)


def _color(s):
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("color must be r,g,b")
    if max(parts) > 1.5:  # 0-255 -> 0-1
        parts = [p / 255.0 for p in parts]
    return np.array(parts, dtype=float)


def build_parser():
    p = argparse.ArgumentParser(prog="plot_digitizer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", nargs="?", help="plot image (png/jpg/bmp/tif)")
    p.add_argument("--project", metavar="FILE",
                   help="a saved project, .pdig.json or .pdig "
                        "(supplies image, calibration and settings)")
    p.add_argument("--px", nargs=2, type=_pair, metavar=("X1,Y1", "X2,Y2"),
                   help="two calibration pixel points")
    p.add_argument("--data", nargs=2, type=_pair, metavar=("X1,Y1", "X2,Y2"),
                   help="data coords of the two calibration points")
    p.add_argument("--log-x", action="store_true", help="X axis is log10-scale")
    p.add_argument("--log-y", action="store_true", help="Y axis is log10-scale")
    p.add_argument("--mode", choices=["line", "markers"], default="line")
    p.add_argument("--curve",
                   choices=["closed", "closed_initial", "monovalued", "multivalued"],
                   default="monovalued",
                   help="point ordering (default: monovalued; use closed for a "
                        "hysteresis loop, closed_initial for one drawn together "
                        "with its initial curve)")
    p.add_argument("-n", "--number-points", type=int, default=100)
    p.add_argument("--color", type=_color, help="target color r,g,b (0-1 or 0-255); "
                   "omit to auto-detect")
    p.add_argument("--tol", type=float, help="color tolerance; omit for connectivity-driven (line)")
    # Both default to None so that "not given" stays distinguishable from a
    # value: with --project, whatever the project saved wins unless the command
    # line overrides it here.
    p.add_argument("--dash-gap", type=float, metavar="F",
                   help="dash-gap multiplier for line mode (default 3)")
    p.add_argument("--no-split-merged", dest="split_merged", action="store_false",
                   default=None,
                   help="leave both traversals on the shared centerline where two "
                        "branches fuse into one stroke, instead of separating them")
    p.add_argument("--method", choices=["template", "centroid", "auto"],
                   help="marker detection method (default template, as in the app)")
    p.add_argument("--no-bridge-occluded", dest="bridge_occluded",
                   action="store_false", default=None,
                   help="do not rejoin a stroke across places where another "
                        "curve is drawn over it")
    p.add_argument("--first-point",
                   choices=["auto", "max-x", "min-x", "max-y", "min-y", "x0", "y0"],
                   help="where the exported sequence starts. A closed loop is "
                        "rotated to begin there and keeps its direction; an open "
                        "curve is reversed if its other end is the better start. "
                        "Default auto: whatever the curve mode's own convention "
                        "gives: the upper tip for a closed loop, ascending x "
                        "for a monovalued curve, the end farthest from the "
                        "upper-right corner for an open multivalued one")
    p.add_argument("-o", "--output",
                   help="write extracted points to this CSV: comma-separated, "
                        "decimal point, 10 significant digits")
    p.add_argument("--xlabel", default="H [A/m]")
    p.add_argument("--ylabel", default="B [T]")
    p.add_argument("--plot", help="save a preview PNG (image + extracted points)")
    return p


def _resolve_project(args):
    proj = load_project(args.project)
    img = proj["img"]
    calibration = proj["calibration"]
    is_line = proj["mode"].startswith("Line")
    curve = curve_mode_key(proj["curve_mode"])
    target = proj["target_color"]
    tolerance = proj["tolerance"]
    # Mirror the app's Extract flow: auto-detect the color when it wasn't
    # picked, and in line mode leave the tolerance to the tracer's own ladder,
    # but only while the saved tolerance was itself auto-suggested. A tolerance
    # the user typed is honored whether or not they also picked a color, which
    # is what the app does; dropping it here made the same project extract
    # differently on the command line.
    honor_tolerance = proj["tolerance_user_edited"] or proj["color_picked"]
    if not proj["color_picked"]:
        roi = plot_roi(img, calibration)
        cmode = "line" if is_line else "markers"
        cand, _, tols = find_curve_colors(img, roi, 6, cmode)
        if cand.shape[0] > 0:
            target = cand[0, :]
            if not proj["tolerance_user_edited"]:
                tolerance = float(tols[0])
    if is_line and not honor_tolerance:
        tolerance = None
    return img, calibration, is_line, curve, target, tolerance, proj


# Raised deliberately, with a message written for whoever typed the command: a
# color that matched nothing, a project saved before it was calibrated, a file
# that is not there. Anything else is a defect and keeps its traceback.
_USER_ERRORS = (ValueError, RuntimeError, OSError, MatFileError)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except _USER_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(args):
    proj = None
    if args.project:
        img, calibration, is_line, curve, target, tolerance, proj = _resolve_project(args)
        n_points = proj["n_points"]
        xlabel, ylabel = proj["xlabel"], proj["ylabel"]
        # Settings the project itself carries win over the parser defaults, so
        # a project extracts here exactly as it does in the app, exclusion
        # rectangles included: without them a legend the app was told to
        # ignore would be traced.
        exclude_px = proj["exclude_px"]
        template_px = proj["template_px"]
        first_point = args.first_point or proj["first_point"]
        bridge_occluded = (args.bridge_occluded if args.bridge_occluded is not None
                           else proj["bridge_occluded"])
        dash_gap = args.dash_gap if args.dash_gap is not None else proj["dash_gap_factor"]
        split_merged = (args.split_merged if args.split_merged is not None
                        else proj["split_merged"])
        method = args.method or proj["method"]
    else:
        if not args.image or not args.px or not args.data:
            build_parser().error("give --project, or an image with --px and --data")
        img = load_image(args.image)
        calibration = {
            "px": np.array(args.px, dtype=float),
            "data": np.array(args.data, dtype=float),
            "log_x": args.log_x,
            "log_y": args.log_y,
        }
        is_line = args.mode == "line"
        curve = args.curve
        target = args.color if args.color is not None else np.array([0.0, 0.0, 0.0])
        tolerance = args.tol
        n_points = args.number_points
        xlabel, ylabel = args.xlabel, args.ylabel
        exclude_px = None
        template_px = None
        first_point = args.first_point or "auto"
        bridge_occluded = args.bridge_occluded is not False
        dash_gap = args.dash_gap if args.dash_gap is not None else 3.0
        split_merged = args.split_merged is not False
        method = args.method or "template"

    if is_line:
        opts = {"target_color": target, "tolerance": tolerance,
                "curve_mode": curve, "number_points": n_points,
                "dash_gap_factor": dash_gap, "split_merged": split_merged,
                "first_point": first_point, "bridge_occluded": bridge_occluded,
                "exclude_px": exclude_px}
        xy, info = trace_curve(img, calibration, opts)
        split_note = (f", split {info['branch_split_px']} merged px"
                      if info.get("branch_split_px") else "")
        split_note += (f", extended {info['tips_extended']} tips "
                       f"{info['tip_extend_px']:.1f} px"
                       if info.get("tips_extended") else "")
        print(f"Traced {xy.shape[0]} points (closed={info['closed']}, "
              f"tol_used={info['tolerance_used']}, "
              f"stroke_px={info['stroke_width_px']:.1f}{split_note}).")
    else:
        opts = {"target_color": target, "tolerance": (tolerance if tolerance is not None else 0.25),
                "curve_mode": curve, "method": method, "exclude_px": exclude_px,
                "template_px": template_px, "first_point": first_point}
        xy, info = detect_markers(img, calibration, opts)
        print(f"Detected {xy.shape[0]} markers (method={info['method']}).")

    if args.output:
        write_csv(args.output, xy, xlabel, ylabel)
        print(f"Wrote {args.output}")
    else:
        for row in xy:
            print(f"{row[0]:.10g},{row[1]:.10g}")

    if args.plot:
        _save_preview(args.plot, img, xy, calibration)
        print(f"Wrote preview {args.plot}")

    return 0


def _save_preview(path, img, xy, calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .calibration import calibration_maps

    _, _, inv_x, inv_y = calibration_maps(calibration)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img)
    # inv_x/inv_y return 1-based pixel coordinates, the convention throughout
    # this package, while imshow puts the first pixel's center at 0. Without the
    # shift the overlay sits a pixel down and to the right of the curve it is
    # tracing, which reads as a slightly bad extraction rather than as an
    # off-by-one in the preview.
    px = inv_x(xy[:, 0]) - 1.0
    py = inv_y(xy[:, 1]) - 1.0
    ax.plot(px, py, "r.-", ms=3, lw=0.8)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
