"""Plot Digitizer: the image-processing core, in pure numpy.

Each module here mirrors one function of the reference MATLAB implementation,
and ``parity/`` pins their output against dumps taken from it. The pixel
convention is the same throughout: positions are ``[x, y]`` = ``[column, row]``
with **1-based** coordinates, so ``path_px`` and ``calibration.px`` are directly
comparable with the reference.
"""

from .calibration import calibration_maps
from .color_mask import color_mask
from .connected_components import connected_components
from .skeletonize import skeletonize
from .resample import interparc_linear
from .find_curve_colors import find_curve_colors
from .curve_type import detect_curve_type
from .dominant_color import dominant_color
from .axes_frame import detect_axes_frame
from .plot_roi import plot_roi
from .trace_skeleton_path import trace_skeleton_path
from .trace_curve import trace_curve
from .detect_circles import detect_circles
from .detect_markers import detect_markers

__all__ = [
    "calibration_maps",
    "color_mask",
    "connected_components",
    "skeletonize",
    "interparc_linear",
    "find_curve_colors",
    "detect_curve_type",
    "dominant_color",
    "detect_axes_frame",
    "plot_roi",
    "trace_skeleton_path",
    "trace_curve",
    "detect_circles",
    "detect_markers",
    "__version__",
]

__version__ = "1.2.0"
