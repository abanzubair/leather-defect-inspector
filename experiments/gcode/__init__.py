"""Plotter coordinate calibration and G-code export for leather defect marking."""

from .calibration import (
    DEFAULT_GUI_CALIBRATION_DIR,
    PlotterCalibration,
    camera_mm_to_plotter_mm,
    compute_homography_from_points,
    load_plotter_calibration,
    pixels_to_camera_mm,
    pixels_to_plotter_mm,
    save_plotter_calibration,
)
from .generator import (
    VALID_MARK_STYLES,
    VALID_PEN_MODES,
    GcodeResult,
    GcodeSettings,
    generate_gcode,
)

__all__ = [
    "DEFAULT_GUI_CALIBRATION_DIR",
    "PlotterCalibration",
    "GcodeSettings",
    "GcodeResult",
    "VALID_PEN_MODES",
    "VALID_MARK_STYLES",
    "compute_homography_from_points",
    "pixels_to_camera_mm",
    "camera_mm_to_plotter_mm",
    "pixels_to_plotter_mm",
    "save_plotter_calibration",
    "load_plotter_calibration",
    "generate_gcode",
]
