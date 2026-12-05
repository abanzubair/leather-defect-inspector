"""GRBL / Marlin compatible G-code generator for out-of-view leather plotters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from experiments.core.schema import RefinedDefect

from .calibration import (
    PlotterCalibration,
    camera_mm_to_plotter_mm,
    pixels_to_camera_mm,
)

VALID_PEN_MODES = ("z_axis", "servo_m3", "laser_m3")
VALID_MARK_STYLES = ("outline", "crosshair", "circle", "outline_and_centroid")


@dataclass
class GcodeSettings:
    """Toolpath and plotter dialect parameters."""

    pen_mode: str = "z_axis"
    mark_style: str = "outline"
    margin_mm: float = 2.0
    crosshair_size_mm: float = 12.0
    circle_radius_mm: float = 10.0
    travel_feed_mm_min: float = 3000.0
    mark_feed_mm_min: float = 1200.0
    z_up_mm: float = 5.0
    z_down_mm: float = 0.0
    spindle_up: int = 0
    spindle_down: int = 255
    dwell_ms: int = 50
    optimize_order: bool = True
    clamp_to_bed: bool = True
    return_home: bool = True

    def validate(self) -> None:
        if self.pen_mode not in VALID_PEN_MODES:
            raise ValueError(f"pen_mode must be one of {VALID_PEN_MODES}, got '{self.pen_mode}'.")
        if self.mark_style not in VALID_MARK_STYLES:
            raise ValueError(
                f"mark_style must be one of {VALID_MARK_STYLES}, got '{self.mark_style}'."
            )
        if self.travel_feed_mm_min <= 0 or self.mark_feed_mm_min <= 0:
            raise ValueError("Feed rates must be > 0.")


@dataclass
class GcodeResult:
    """Generated G-code program, 2D plotter toolpath segments, and telemetry."""

    gcode_text: str
    toolpath_segments: list[dict[str, Any]] = field(default_factory=list)
    mapped_defects: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _polygon_area_mm2(pts: Sequence[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _expand_polygon_mm(
    pts: Sequence[tuple[float, float]],
    margin_mm: float,
) -> list[tuple[float, float]]:
    """Expand a closed polygon outward from its centroid by ``margin_mm``."""
    if not pts or abs(margin_mm) < 1e-6:
        return [(float(p[0]), float(p[1])) for p in pts]

    arr = np.asarray(pts, dtype=np.float64)
    cx = float(arr[:, 0].mean())
    cy = float(arr[:, 1].mean())
    out: list[tuple[float, float]] = []
    for px, py in arr:
        dx = float(px) - cx
        dy = float(py) - cy
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            scale = max(0.1, (norm + margin_mm) / norm)
            out.append((cx + dx * scale, cy + dy * scale))
        else:
            out.append((float(px), float(py)))
    return out


def _clamp_point(
    pt: tuple[float, float],
    calibration: PlotterCalibration,
    clamp: bool,
) -> tuple[tuple[float, float], bool]:
    x, y = pt
    out_of_bounds = (
        x < 0.0
        or y < 0.0
        or x > float(calibration.bed_width_mm)
        or y > float(calibration.bed_height_mm)
    )
    if clamp:
        x = min(max(x, 0.0), float(calibration.bed_width_mm))
        y = min(max(y, 0.0), float(calibration.bed_height_mm))
    return (round(x, 3), round(y, 3)), out_of_bounds


def _order_nearest_neighbor(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    remaining = list(items)
    ordered: list[dict[str, Any]] = []
    cursor = (0.0, 0.0)
    while remaining:
        best_idx = min(
            range(len(remaining)),
            key=lambda i: _dist(cursor, remaining[i]["plotter_centroid_mm"]),
        )
        chosen = remaining.pop(best_idx)
        ordered.append(chosen)
        cursor = chosen["plotter_centroid_mm"]
    return ordered


def _pen_up_lines(settings: GcodeSettings) -> list[str]:
    if settings.pen_mode == "z_axis":
        return [f"G0 Z{settings.z_up_mm:.3f} ; Pen up"]
    return [f"M5 ; Pen/Tool off (S{settings.spindle_up})"]


def _pen_down_lines(settings: GcodeSettings) -> list[str]:
    if settings.pen_mode == "z_axis":
        lines = [f"G1 Z{settings.z_down_mm:.3f} F{settings.mark_feed_mm_min:.0f} ; Pen down"]
    else:
        lines = [f"M3 S{int(settings.spindle_down)} ; Pen/Tool on"]
    if settings.dwell_ms > 0:
        lines.append(f"G4 P{settings.dwell_ms / 1000.0:.3f} ; Dwell")
    return lines


def _build_paths_for_defect(
    centroid: tuple[float, float],
    polygon: list[tuple[float, float]],
    settings: GcodeSettings,
) -> list[list[tuple[float, float]]]:
    """Return a list of open/closed polylines to draw for one defect."""
    paths: list[list[tuple[float, float]]] = []
    if settings.mark_style in {"outline", "outline_and_centroid"}:
        if len(polygon) >= 3:
            expanded = _expand_polygon_mm(polygon, settings.margin_mm)
            paths.append(expanded + [expanded[0]])
        else:
            r = max(2.0, float(settings.circle_radius_mm))
            paths.append(_circle_polyline(centroid, r))

    if settings.mark_style in {"crosshair", "outline_and_centroid"}:
        half = max(2.0, float(settings.crosshair_size_mm) * 0.5)
        cx, cy = centroid
        paths.append([(cx - half, cy - half), (cx + half, cy + half)])
        paths.append([(cx - half, cy + half), (cx + half, cy - half)])

    if settings.mark_style == "circle":
        r = max(2.0, float(settings.circle_radius_mm))
        paths.append(_circle_polyline(centroid, r))

    return paths


def _circle_polyline(
    center: tuple[float, float],
    radius_mm: float,
    segments: int = 24,
) -> list[tuple[float, float]]:
    cx, cy = center
    pts = [
        (
            cx + radius_mm * math.cos(2.0 * math.pi * k / segments),
            cy + radius_mm * math.sin(2.0 * math.pi * k / segments),
        )
        for k in range(segments)
    ]
    pts.append(pts[0])
    return pts


def generate_gcode(
    defects: Sequence[RefinedDefect],
    image_shape: tuple[int, int],
    calibration: PlotterCalibration,
    settings: GcodeSettings | None = None,
    *,
    preset_name: str = "ungated",
    image_name: str = "frame",
) -> GcodeResult:
    """Convert refined leather defects into out-of-view plotter G-code."""
    cfg = settings if settings is not None else GcodeSettings()
    cfg.validate()

    mapped_items: list[dict[str, Any]] = []
    for d in defects:
        cx_px, cy_px = float(d.centroid_px[0]), float(d.centroid_px[1])
        cx_cam, cy_cam = pixels_to_camera_mm(cx_px, cy_px, calibration)
        cx_plot, cy_plot = camera_mm_to_plotter_mm(cx_cam, cy_cam, calibration)

        raw_wpts = d.waypoints_px
        if not raw_wpts:
            x1, y1, x2, y2 = d.box_xyxy
            raw_wpts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        cam_poly: list[tuple[float, float]] = []
        plot_poly: list[tuple[float, float]] = []
        for pt in raw_wpts:
            px, py = float(pt[0]), float(pt[1])
            xc, yc = pixels_to_camera_mm(px, py, calibration)
            xp, yp = camera_mm_to_plotter_mm(xc, yc, calibration)
            cam_poly.append((round(xc, 2), round(yc, 2)))
            plot_poly.append((round(xp, 2), round(yp, 2)))

        area_mm2 = _polygon_area_mm2(cam_poly)
        if area_mm2 <= 0.0 and d.area_px > 0:
            area_mm2 = float(d.area_px) / max(1e-4, float(calibration.px_per_mm) ** 2)

        mapped_items.append(
            {
                "defect_id": int(d.defect_id),
                "label": str(d.label),
                "confidence": round(float(d.confidence), 3),
                "sources": list(d.sources),
                "centroid_px": [round(cx_px, 1), round(cy_px, 1)],
                "camera_centroid_mm": (round(cx_cam, 2), round(cy_cam, 2)),
                "plotter_centroid_mm": (round(cx_plot, 2), round(cy_plot, 2)),
                "waypoints_plotter_mm": [[p[0], p[1]] for p in plot_poly],
                "area_px": int(d.area_px),
                "area_mm2": round(area_mm2, 2),
                "_raw_plot_poly": plot_poly,
            }
        )

    if cfg.optimize_order and len(mapped_items) > 1:
        mapped_items = _order_nearest_neighbor(mapped_items)

    lines: list[str] = [
        f"; Leather Defect Plotter G-code ({preset_name})",
        f"; Source: {image_name} ({image_shape[1]}x{image_shape[0]} px)",
        f"; Defects: {len(mapped_items)} | Mark style: {cfg.mark_style} | Pen mode: {cfg.pen_mode}",
        (
            f"; Belt travel dx={calibration.belt_travel_mm[0]:.2f}mm dy={calibration.belt_travel_mm[1]:.2f}mm | "
            f"Offset ox={calibration.plotter_offset_mm[0]:.2f}mm oy={calibration.plotter_offset_mm[1]:.2f}mm"
        ),
        f"; Plotter bed: {calibration.bed_width_mm:.1f} x {calibration.bed_height_mm:.1f} mm",
        "G21 ; Millimetres",
        "G90 ; Absolute positioning",
        *_pen_up_lines(cfg),
        f"G0 F{cfg.travel_feed_mm_min:.0f}",
    ]

    segments: list[dict[str, Any]] = []
    cursor = (0.0, 0.0)
    rapid_dist = 0.0
    mark_dist = 0.0
    oob_points = 0
    clamped_points = 0
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")

    for order_idx, item in enumerate(mapped_items, start=1):
        centroid_pt = item["plotter_centroid_mm"]
        polylines = _build_paths_for_defect(centroid_pt, item["_raw_plot_poly"], cfg)
        defect_oob = False

        lines.append(
            f"; --- Defect #{item['defect_id']} ({item['label']} conf={item['confidence']:.2f}) order={order_idx} ---"
        )
        for poly in polylines:
            if len(poly) < 2:
                continue
            start_pt, was_oob = _clamp_point(poly[0], calibration, cfg.clamp_to_bed)
            if was_oob:
                oob_points += 1
                defect_oob = True
                if cfg.clamp_to_bed:
                    clamped_points += 1

            rapid_dist += _dist(cursor, start_pt)
            segments.append(
                {
                    "type": "rapid",
                    "x1": cursor[0],
                    "y1": cursor[1],
                    "x2": start_pt[0],
                    "y2": start_pt[1],
                    "defect_id": item["defect_id"],
                    "label": item["label"],
                }
            )
            lines.append(f"G0 X{start_pt[0]:.3f} Y{start_pt[1]:.3f}")
            lines.extend(_pen_down_lines(cfg))
            cursor = start_pt

            min_x, min_y = min(min_x, start_pt[0]), min(min_y, start_pt[1])
            max_x, max_y = max(max_x, start_pt[0]), max(max_y, start_pt[1])

            for next_raw in poly[1:]:
                next_pt, was_oob = _clamp_point(next_raw, calibration, cfg.clamp_to_bed)
                if was_oob:
                    oob_points += 1
                    defect_oob = True
                    if cfg.clamp_to_bed:
                        clamped_points += 1

                mark_dist += _dist(cursor, next_pt)
                segments.append(
                    {
                        "type": "mark",
                        "x1": cursor[0],
                        "y1": cursor[1],
                        "x2": next_pt[0],
                        "y2": next_pt[1],
                        "defect_id": item["defect_id"],
                        "label": item["label"],
                    }
                )
                lines.append(
                    f"G1 X{next_pt[0]:.3f} Y{next_pt[1]:.3f} F{cfg.mark_feed_mm_min:.0f}"
                )
                cursor = next_pt
                min_x, min_y = min(min_x, next_pt[0]), min(min_y, next_pt[1])
                max_x, max_y = max(max_x, next_pt[0]), max(max_y, next_pt[1])

            lines.extend(_pen_up_lines(cfg))

        item["out_of_bounds"] = defect_oob
        item.pop("_raw_plot_poly", None)

    if cfg.return_home:
        rapid_dist += _dist(cursor, (0.0, 0.0))
        segments.append(
            {
                "type": "rapid",
                "x1": cursor[0],
                "y1": cursor[1],
                "x2": 0.0,
                "y2": 0.0,
                "defect_id": None,
                "label": "home",
            }
        )
        lines.append("G0 X0.000 Y0.000 ; Return home")

    lines.append("M2 ; End program")
    gcode_text = "\n".join(lines) + "\n"

    bounds_mm = (
        {
            "min_x": round(min_x, 2),
            "min_y": round(min_y, 2),
            "max_x": round(max_x, 2),
            "max_y": round(max_y, 2),
        }
        if min_x != float("inf")
        else None
    )

    stats = {
        "defects_marked": len(mapped_items),
        "mark_distance_mm": round(mark_dist, 2),
        "rapid_distance_mm": round(rapid_dist, 2),
        "total_distance_mm": round(mark_dist + rapid_dist, 2),
        "out_of_bounds_points": oob_points,
        "clamped_points": clamped_points,
        "bed_width_mm": float(calibration.bed_width_mm),
        "bed_height_mm": float(calibration.bed_height_mm),
        "line_count": len(lines),
        "bounds_mm": bounds_mm,
        "settings": asdict(cfg),
    }
    return GcodeResult(
        gcode_text=gcode_text,
        toolpath_segments=segments,
        mapped_defects=mapped_items,
        stats=stats,
    )
