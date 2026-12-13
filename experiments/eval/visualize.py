"""Side-by-side comparison and anomaly overlay visualizers for benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from experiments.core.schema import InspectionResult
from experiments.eval.metrics import canonicalize_label

_LABEL_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "hole": (255, 0, 255),
    "cut": (255, 45, 45),
    "scratch": (255, 165, 0),
    "crack": (255, 60, 60),
    "crazing": (255, 110, 40),
    "color": (255, 225, 0),
    "glue": (0, 220, 255),
    "fold": (110, 255, 110),
    "surface_anomaly": (255, 105, 180),
}


def _color_for_label(label: str) -> tuple[int, int, int]:
    return _LABEL_COLORS_RGB.get(canonicalize_label(label), (255, 80, 80))


def _draw_text_pill(
    canvas: np.ndarray,
    text: str,
    x: float,
    y: float,
    text_color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
    bg_color: tuple[int, int, int] = (15, 15, 18),
) -> None:
    """Draw clamped text inside a compact dark pill box."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    cx = int(min(max(x, 6), max(6, w - tw - 10)))
    cy = int(min(max(y, th + 10), max(th + 10, h - baseline - 8)))

    cv2.rectangle(
        canvas,
        (cx - 4, cy - th - 4),
        (cx + tw + 4, cy + baseline + 4),
        bg_color,
        -1,
    )
    cv2.putText(
        canvas,
        text,
        (cx, cy),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_inspection_hud(
    image_rgb: np.ndarray,
    result: InspectionResult,
    title_prefix: str = "",
) -> np.ndarray:
    """Render hide silhouette boundary, defect masks/boxes, and summary banner."""
    canvas = np.ascontiguousarray(image_rgb, dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    scale = max(0.65, max(h, w) / 1000.0)
    line_w = max(2, int(round(2.4 * scale)))
    txt_thick = max(1, int(round(1.2 * scale)))
    font_scale = 0.48 * scale
    marker_sz = max(8, int(round(14.0 * scale)))

    sil = getattr(result.hide, "silhouette_mask", None)
    if sil is None or sil.size == 0:
        sil = result.hide.hide_mask
    sil_u8 = (np.asarray(sil) > 0).astype(np.uint8)
    if sil_u8.shape != (h, w):
        sil_u8 = cv2.resize(sil_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    # Slightly dim pixels outside the segmented hide so mask quality is immediately obvious.
    outside = sil_u8 == 0
    if np.any(outside) and not bool(result.hide.is_full_frame):
        canvas[outside] = (canvas[outside].astype(np.float32) * 0.45).astype(np.uint8)

    contours, _ = cv2.findContours(sil_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 255, 90), line_w)

    for defect in result.defects:
        color = _color_for_label(defect.label)
        dmask = np.asarray(defect.mask) > 0 if defect.mask is not None else None
        if dmask is not None and dmask.shape == (h, w) and np.any(dmask):
            tinted = canvas[dmask].astype(np.float32) * 0.60 + np.array(color, dtype=np.float32) * 0.40
            canvas[dmask] = np.clip(tinted, 0, 255).astype(np.uint8)
            d_cnts, _ = cv2.findContours(dmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, d_cnts, -1, color, line_w)
        else:
            x1, y1, x2, y2 = (int(round(v)) for v in defect.box_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line_w)

        if defect.waypoints_px and len(defect.waypoints_px) >= 2:
            pts = np.round(np.asarray(defect.waypoints_px, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, color, max(1, line_w - 1))

        cx, cy = (int(round(float(v))) for v in defect.centroid_px)
        cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, marker_sz, line_w)

        src_tag = "+".join(defect.sources[:2]) if defect.sources else "unknown"
        label_txt = f"#{defect.defect_id} {defect.label.upper()} {defect.confidence:.2f} [{src_tag}]"
        _draw_text_pill(
            canvas,
            label_txt,
            x=defect.box_xyxy[0],
            y=max(18.0, defect.box_xyxy[1] - 4.0),
            text_color=color,
            font_scale=font_scale,
            thickness=txt_thick,
        )

    hide_pct = float(np.count_nonzero(sil_u8)) / float(max(1, h * w)) * 100.0
    prefix = f"{title_prefix} | " if title_prefix else ""
    banner = (
        f"{prefix}Defects:{len(result.defects)} | Hide:{hide_pct:.1f}% "
        f"({'FULL' if result.hide.is_full_frame else result.hide.method}) | "
        f"{result.total_latency_ms:.0f}ms"
    )
    _draw_text_pill(
        canvas,
        banner,
        x=8.0,
        y=24.0 * scale,
        text_color=(240, 250, 255),
        font_scale=font_scale,
        thickness=txt_thick,
    )
    return canvas


def render_anomaly_overlay(
    image_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    hide_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a DINOv2 anomaly heatmap blended over the RGB image."""
    base = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    h, w = base.shape[:2]
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.shape != (h, w):
        amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

    amap = np.nan_to_num(amap, nan=0.0, posinf=1.0, neginf=0.0)
    amap = np.clip(amap, 0.0, 1.0)

    if hide_mask is not None and hide_mask.size > 0:
        hm = (np.asarray(hide_mask) > 0).astype(np.float32)
        if hm.shape != (h, w):
            hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_NEAREST)
        amap = amap * hm

    heat_u8 = np.clip(amap * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    blended = (base.astype(np.float32) * 0.52 + heat_rgb.astype(np.float32) * 0.48)
    out = np.clip(blended, 0, 255).astype(np.uint8)
    scale = max(0.45, max(h, w) / 1000.0)
    _draw_text_pill(
        out,
        f"DINOv2 Anomaly (max={float(amap.max()):.2f})",
        x=8.0,
        y=24.0 * scale,
        text_color=(255, 220, 120),
        font_scale=0.48 * scale,
        thickness=max(1, int(round(1.2 * scale))),
    )
    return out


def _resize_to_height(img_rgb: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if h == target_h:
        return img_rgb
    new_w = max(1, int(round(w * (target_h / float(max(1, h))))))
    interp = cv2.INTER_AREA if target_h < h else cv2.INTER_LINEAR
    return cv2.resize(img_rgb, (new_w, target_h), interpolation=interp)


def _add_column_header(panel_rgb: np.ndarray, title: str, header_h: int = 38) -> np.ndarray:
    h, w = panel_rgb.shape[:2]
    canvas = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    canvas[:header_h, :] = (24, 26, 32)
    canvas[header_h:, :] = panel_rgb
    cv2.putText(
        canvas,
        title,
        (10, int(header_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (235, 240, 245),
        2,
        cv2.LINE_AA,
    )
    return canvas


def render_comparison_panel(
    image_rgb: np.ndarray,
    panels: Sequence[tuple[str, np.ndarray]],
    output_path: str | Path,
    panel_height: int = 520,
) -> Path:
    """Save a horizontal multi-column comparison PNG (Original | Mode(s) | Optional Heatmap)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cols: list[np.ndarray] = []
    orig_resized = _resize_to_height(image_rgb, panel_height)
    cols.append(_add_column_header(orig_resized, "Original"))

    sep = np.full((panel_height + 38, 6, 3), 50, dtype=np.uint8)
    for title, panel_img in panels:
        cols.append(sep)
        resized = _resize_to_height(panel_img, panel_height)
        cols.append(_add_column_header(resized, title))

    grid = np.concatenate(cols, axis=1)
    Image.fromarray(grid).save(dest)
    return dest


def render_gallery_sheet(
    tiles: Sequence[tuple[str, np.ndarray, bool]],
    output_path: str | Path,
    cols: int = 4,
    tile_w: int = 420,
    tile_h: int = 320,
) -> Path:
    """Render a multi-row contact sheet PNG summarizing all benchmark images."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not tiles:
        blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        Image.fromarray(blank).save(dest)
        return dest

    n_cols = max(1, cols)
    n_rows = int(math.ceil(len(tiles) / float(n_cols)))
    pad = 10
    header_h = 30
    cell_h = tile_h + header_h

    sheet_h = n_rows * cell_h + (n_rows + 1) * pad
    sheet_w = n_cols * tile_w + (n_cols + 1) * pad
    sheet = np.full((sheet_h, sheet_w, 3), 18, dtype=np.uint8)

    for idx, (caption, img_rgb, passed) in enumerate(tiles):
        r = idx // n_cols
        c = idx % n_cols
        y0 = pad + r * (cell_h + pad)
        x0 = pad + c * (tile_w + pad)

        status_color = (40, 175, 85) if passed else (205, 55, 55)
        cv2.rectangle(sheet, (x0, y0), (x0 + tile_w, y0 + header_h), status_color, -1)
        status_txt = f"{'PASS' if passed else 'FAIL'} | {caption}"
        cv2.putText(
            sheet,
            status_txt[:48],
            (x0 + 8, y0 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        ih, iw = img_rgb.shape[:2]
        scale = min(tile_w / float(max(1, iw)), tile_h / float(max(1, ih)))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)

        oy = y0 + header_h + (tile_h - nh) // 2
        ox = x0 + (tile_w - nw) // 2
        sheet[oy : oy + nh, ox : ox + nw] = resized

    Image.fromarray(sheet).save(dest)
    return dest
