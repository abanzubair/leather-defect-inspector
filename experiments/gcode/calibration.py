"""Coordinate calibration from camera pixels to an out-of-view G-code plotter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEFAULT_GUI_CALIBRATION_DIR = (
    Path(__file__).resolve().parent.parent / "gui" / "calibration_profile"
)


@dataclass
class PlotterCalibration:
    """Calibration mapping camera pixels -> camera mm -> downstream plotter mm.

    Attributes:
        px_per_mm: Top-down camera resolution in pixels per millimetre.
        homography_px_to_mm: Optional 3x3 matrix mapping ``(px, py)`` directly
            into camera-zone millimetres ``(x_cam_mm, y_cam_mm)``.
        homography_image_points: Optional 4 clicked pixel corners ``[[x, y], ...]``.
        homography_width_mm: Real width in mm used to compute ``homography_px_to_mm``.
        homography_height_mm: Real height in mm used to compute ``homography_px_to_mm``.
        belt_travel_mm: ``(dx, dy)`` conveyor advance distance in mm from the
            camera stop origin to the out-of-view plotter stop origin.
        plotter_offset_mm: ``(ox, oy)`` fine plotter bed origin adjustment in mm.
        swap_xy: Swap X and Y axes when mapping camera frame to plotter frame.
        flip_x: Negate camera-frame X before adding belt travel and plotter offset.
        flip_y: Negate camera-frame Y before adding belt travel and plotter offset.
        bed_width_mm: Plotter usable X bed limit in millimetres.
        bed_height_mm: Plotter usable Y bed limit in millimetres.
        belt_roi_points: Optional polygon vertices ``[[x, y], ...]`` for belt ROI.
        bg_color: Optional RGB colour of a uniform conveyor mat.
        bg_tol: CIE Lab colour tolerance for ``bg_color``.
        empty_belt_path: Optional filename of a captured empty-belt reference image.
        empty_belt_tol: Weighted Lab tolerance for empty-belt differencing.
    """

    px_per_mm: float = 2.0
    homography_px_to_mm: list[list[float]] | None = None
    homography_image_points: list[list[float]] | None = None
    homography_width_mm: float | None = None
    homography_height_mm: float | None = None
    belt_travel_mm: tuple[float, float] = (0.0, 0.0)
    plotter_offset_mm: tuple[float, float] = (0.0, 0.0)
    swap_xy: bool = False
    flip_x: bool = False
    flip_y: bool = False
    bed_width_mm: float = 600.0
    bed_height_mm: float = 600.0
    belt_roi_points: list[list[float]] | None = None
    bg_color: tuple[int, int, int] | None = None
    bg_tol: float = 30.0
    empty_belt_path: str | None = None
    empty_belt_tol: float = 18.0


def compute_homography_from_points(
    image_points: list[list[float]] | list[tuple[float, float]],
    width_mm: float,
    height_mm: float,
) -> list[list[float]]:
    """Compute a 3x3 pixel-to-mm homography from 4 clockwise corners."""
    if len(image_points) != 4:
        raise ValueError(f"Expected 4 calibration corners, got {len(image_points)}.")
    if width_mm <= 0 or height_mm <= 0:
        raise ValueError(f"Physical width and height must be > 0, got {width_mm}x{height_mm}.")

    src = np.asarray(image_points, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [
            [0.0, 0.0],
            [float(width_mm), 0.0],
            [float(width_mm), float(height_mm)],
            [0.0, float(height_mm)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return [[float(v) for v in row] for row in matrix.tolist()]


def pixels_to_camera_mm(
    px: float,
    py: float,
    calibration: PlotterCalibration,
) -> tuple[float, float]:
    """Map an image pixel coordinate ``(px, py)`` into camera-zone mm."""
    if calibration.homography_px_to_mm is not None:
        matrix = np.asarray(calibration.homography_px_to_mm, dtype=np.float64)
        point = np.array([[[float(px), float(py)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(point, matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    px_per_mm = float(calibration.px_per_mm)
    if px_per_mm <= 0:
        raise ValueError(f"px_per_mm must be > 0, got {px_per_mm}.")
    return float(px) / px_per_mm, float(py) / px_per_mm


def camera_mm_to_plotter_mm(
    x_cam_mm: float,
    y_cam_mm: float,
    calibration: PlotterCalibration,
) -> tuple[float, float]:
    """Transform camera-zone mm into out-of-view plotter bed mm."""
    x = float(x_cam_mm)
    y = float(y_cam_mm)
    if calibration.swap_xy:
        x, y = y, x
    if calibration.flip_x:
        x = -x
    if calibration.flip_y:
        y = -y

    dx_belt, dy_belt = calibration.belt_travel_mm
    ox_plot, oy_plot = calibration.plotter_offset_mm
    return (
        round(x + float(dx_belt) + float(ox_plot), 3),
        round(y + float(dy_belt) + float(oy_plot), 3),
    )


def pixels_to_plotter_mm(
    px: float,
    py: float,
    calibration: PlotterCalibration,
) -> tuple[float, float]:
    """Convenience helper converting ``(px, py)`` directly to plotter bed mm."""
    x_cam, y_cam = pixels_to_camera_mm(px, py, calibration)
    return camera_mm_to_plotter_mm(x_cam, y_cam, calibration)


def _normalize_calibration_dict(raw: dict[str, Any]) -> PlotterCalibration:
    def _pair(val: Any, default: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            return (float(val[0]), float(val[1]))
        return default

    bg_color = raw.get("bg_color")
    if isinstance(bg_color, (list, tuple)) and len(bg_color) == 3:
        bg_color_norm: tuple[int, int, int] | None = (
            int(bg_color[0]),
            int(bg_color[1]),
            int(bg_color[2]),
        )
    else:
        bg_color_norm = None

    homog = raw.get("homography_px_to_mm")
    homog_norm = (
        [[float(v) for v in row] for row in homog]
        if isinstance(homog, list) and len(homog) == 3
        else None
    )

    homog_pts = raw.get("homography_image_points")
    homog_pts_norm = (
        [[float(p[0]), float(p[1])] for p in homog_pts]
        if isinstance(homog_pts, list) and len(homog_pts) == 4
        else None
    )

    roi = raw.get("belt_roi_points")
    roi_norm = (
        [[float(p[0]), float(p[1])] for p in roi]
        if isinstance(roi, list) and len(roi) >= 3
        else None
    )

    w_mm = raw.get("homography_width_mm")
    h_mm = raw.get("homography_height_mm")
    return PlotterCalibration(
        px_per_mm=max(0.01, float(raw.get("px_per_mm", 2.0))),
        homography_px_to_mm=homog_norm,
        homography_image_points=homog_pts_norm,
        homography_width_mm=float(w_mm) if w_mm is not None else None,
        homography_height_mm=float(h_mm) if h_mm is not None else None,
        belt_travel_mm=_pair(raw.get("belt_travel_mm")),
        plotter_offset_mm=_pair(raw.get("plotter_offset_mm")),
        swap_xy=bool(raw.get("swap_xy", False)),
        flip_x=bool(raw.get("flip_x", False)),
        flip_y=bool(raw.get("flip_y", False)),
        bed_width_mm=max(10.0, float(raw.get("bed_width_mm", 600.0))),
        bed_height_mm=max(10.0, float(raw.get("bed_height_mm", 600.0))),
        belt_roi_points=roi_norm,
        bg_color=bg_color_norm,
        bg_tol=float(raw.get("bg_tol", 30.0)),
        empty_belt_path=raw.get("empty_belt_path"),
        empty_belt_tol=float(raw.get("empty_belt_tol", 18.0)),
    )


def save_plotter_calibration(
    calibration: PlotterCalibration,
    directory: str | Path | None = None,
    empty_belt_rgb: np.ndarray | None = None,
) -> Path:
    """Persist plotter calibration JSON (and optional empty-belt PNG)."""
    target_dir = Path(directory) if directory is not None else DEFAULT_GUI_CALIBRATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    data = asdict(calibration)
    if empty_belt_rgb is not None:
        belt_name = "empty_belt.png"
        Image.fromarray(np.asarray(empty_belt_rgb, dtype=np.uint8)).save(target_dir / belt_name)
        data["empty_belt_path"] = belt_name

    data["belt_travel_mm"] = [float(v) for v in calibration.belt_travel_mm]
    data["plotter_offset_mm"] = [float(v) for v in calibration.plotter_offset_mm]
    if calibration.bg_color is not None:
        data["bg_color"] = [int(c) for c in calibration.bg_color]

    profile_path = target_dir / "profile.json"
    with profile_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return profile_path


def load_plotter_calibration(
    directory: str | Path | None = None,
) -> tuple[PlotterCalibration, np.ndarray | None]:
    """Load saved plotter calibration JSON and optional empty-belt reference."""
    target_dir = Path(directory) if directory is not None else DEFAULT_GUI_CALIBRATION_DIR
    profile_path = target_dir / "profile.json"
    if not profile_path.is_file():
        return PlotterCalibration(), None

    with profile_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    cal = _normalize_calibration_dict(raw)

    empty_belt_rgb: np.ndarray | None = None
    if cal.empty_belt_path:
        belt_file = Path(cal.empty_belt_path)
        if not belt_file.is_absolute():
            belt_file = target_dir / belt_file
        if belt_file.is_file():
            with Image.open(belt_file) as img:
                empty_belt_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        else:
            cal.empty_belt_path = None
    return cal, empty_belt_rgb
