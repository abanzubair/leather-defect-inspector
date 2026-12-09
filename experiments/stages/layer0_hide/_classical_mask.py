"""Self-contained CIE Lab + GrabCut hide mask and ROI helpers."""

from __future__ import annotations

import cv2
import numpy as np


def build_roi_mask(
    image_shape: tuple[int, ...],
    belt_roi_points: list[list[float]] | None,
) -> np.ndarray:
    """Build a binary ``uint8`` mask (``1`` inside belt ROI, ``0`` outside)."""
    height, width = int(image_shape[0]), int(image_shape[1])
    if not belt_roi_points or len(belt_roi_points) < 3:
        return np.ones((height, width), dtype=np.uint8)

    polygon = np.round(np.asarray(belt_roi_points, dtype=np.float64)).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], 1)
    return mask


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the single largest foreground region in a binary mask."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest_label).astype(np.uint8)


def fill_outer_contour(mask: np.ndarray) -> np.ndarray:
    """Fill every interior gap inside the outer boundary of a binary mask."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    silhouette = np.zeros_like(binary)
    cv2.drawContours(silhouette, contours, -1, 1, thickness=cv2.FILLED)
    return silhouette


def _resize_and_smooth(image_rgb: np.ndarray, work_size: int) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    scale = min(1.0, work_size / max(height, width))
    if scale < 1.0:
        resized = cv2.resize(
            image_rgb,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_rgb.copy()
    return cv2.GaussianBlur(resized, (5, 5), 0)


def _keep_significant_components(
    mask: np.ndarray,
    min_rel_to_largest: float = 0.12,
    min_area_frac: float = 0.005,
) -> np.ndarray:
    """Keep the largest component plus any additional significant pieces."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 2:
        return binary if num_labels == 2 else np.zeros_like(binary)
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = float(areas.max())
    min_area = max(max_area * min_rel_to_largest, binary.size * min_area_frac)
    keep = np.zeros_like(binary, dtype=bool)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            keep |= (labels == lbl)
    return keep.astype(np.uint8)


def _segment_known_background(
    smoothed_rgb: np.ndarray,
    bg_color: tuple[int, int, int],
    bg_tol: float,
    roi_mask_small: np.ndarray | None = None,
    allow_multi_component: bool = False,
) -> np.ndarray:
    lab_image = cv2.cvtColor(smoothed_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    bg_pixel = np.array([[bg_color]], dtype=np.float32) / 255.0
    bg_lab = cv2.cvtColor(bg_pixel, cv2.COLOR_RGB2LAB)[0, 0]

    delta = lab_image - bg_lab
    color_dist = np.sqrt(0.5 * delta[..., 0] ** 2 + delta[..., 1] ** 2 + delta[..., 2] ** 2)

    fg = (color_dist > bg_tol).astype(np.uint8)
    if roi_mask_small is not None:
        fg &= roi_mask_small
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = _keep_significant_components(fg) if allow_multi_component else largest_connected_component(fg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if roi_mask_small is not None:
        fg &= roi_mask_small
    return fg


def _segment_empty_belt_diff(
    smoothed_rgb: np.ndarray,
    empty_belt_rgb: np.ndarray,
    empty_belt_tol: float,
    roi_mask_small: np.ndarray | None = None,
    allow_multi_component: bool = False,
) -> np.ndarray:
    work_h, work_w = smoothed_rgb.shape[:2]
    belt_resized = cv2.resize(empty_belt_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    belt_smoothed = cv2.GaussianBlur(belt_resized, (5, 5), 0)

    frame_lab = cv2.cvtColor(smoothed_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    belt_lab = cv2.cvtColor(belt_smoothed.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    delta = frame_lab - belt_lab
    dist = np.sqrt(0.45 * delta[..., 0] ** 2 + delta[..., 1] ** 2 + delta[..., 2] ** 2)

    fg = (dist > empty_belt_tol).astype(np.uint8)
    if roi_mask_small is not None:
        fg &= roi_mask_small
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = _keep_significant_components(fg) if allow_multi_component else largest_connected_component(fg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if roi_mask_small is not None:
        fg &= roi_mask_small
    return fg


def _estimate_warm_leather_foreground(
    smoothed_rgb: np.ndarray,
    min_gap: float,
    min_bg_fraction: float,
    roi_mask_small: np.ndarray | None = None,
) -> np.ndarray | None:
    work_h, work_w = smoothed_rgb.shape[:2]
    active = roi_mask_small > 0 if roi_mask_small is not None else np.ones((work_h, work_w), dtype=bool)
    active_area = int(active.sum())
    if active_area == 0:
        return None

    lab = cv2.cvtColor(smoothed_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_axis = lab[..., 1] - 128.0
    b_axis = lab[..., 2] - 128.0
    warm_chroma = np.where((a_axis > 0) & (b_axis > 0), np.sqrt(a_axis * a_axis + b_axis * b_axis), 0).astype(
        np.float32
    )

    score_u8 = np.clip(warm_chroma * (255.0 / 80.0), 0, 255).astype(np.uint8)
    otsu_input = score_u8[active].reshape(-1, 1) if roi_mask_small is not None else score_u8
    otsu_thresh, _ = cv2.threshold(otsu_input, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    split_fg = (score_u8 > otsu_thresh) & active
    split_bg = (~split_fg) & active

    if not split_fg.any() or not split_bg.any():
        return None

    chroma_gap = float(warm_chroma[split_fg].mean() - warm_chroma[split_bg].mean())
    bg_kernel_size = max(3, int(0.02 * max(work_h, work_w)) | 1)
    bg_open = cv2.morphologyEx(
        split_bg.astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_kernel_size, bg_kernel_size)),
    )
    num_bg, _, bg_stats, _ = cv2.connectedComponentsWithStats(bg_open, connectivity=8)
    largest_bg_frac = bg_stats[1:, cv2.CC_STAT_AREA].max() / float(active_area) if num_bg > 1 else 0.0

    if chroma_gap < min_gap or largest_bg_frac < min_bg_fraction:
        return None

    initial_fg = largest_connected_component(
        cv2.morphologyEx(
            split_fg.astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
    )
    if initial_fg.sum() < 0.01 * active_area:
        return None
    return initial_fg


def _refine_with_grabcut(
    smoothed_rgb: np.ndarray,
    initial_fg: np.ndarray,
    grabcut_iters: int,
    roi_mask_small: np.ndarray | None = None,
) -> np.ndarray:
    work_h, work_w = smoothed_rgb.shape[:2]
    erode_size = max(3, int(0.012 * max(work_h, work_w)) | 1)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))

    contours, _ = cv2.findContours(initial_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_fg = np.zeros_like(initial_fg)
    cv2.fillConvexPoly(hull_fg, cv2.convexHull(np.vstack(contours)), 1)

    margin_size = max(3, int(0.03 * max(work_h, work_w))) | 1
    margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_size, margin_size))

    gc_mask = np.full((work_h, work_w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[hull_fg > 0] = cv2.GC_PR_FGD
    gc_mask[cv2.erode(initial_fg, erode_kernel, iterations=2) > 0] = cv2.GC_FGD
    gc_mask[cv2.dilate(hull_fg, margin_kernel) == 0] = cv2.GC_BGD
    if roi_mask_small is not None:
        gc_mask[roi_mask_small == 0] = cv2.GC_BGD

    cv2.setRNGSeed(0)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(smoothed_rgb, gc_mask, None, bgd_model, fgd_model, grabcut_iters, cv2.GC_INIT_WITH_MASK)

    fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    if roi_mask_small is not None:
        fg &= roi_mask_small
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = largest_connected_component(fg)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if roi_mask_small is not None:
        fg &= roi_mask_small
    return fg


def _finalize_and_upscale(
    fg_small: np.ndarray,
    target_height: int,
    target_width: int,
    fill_holes: bool,
    allow_multi_component: bool = False,
) -> np.ndarray:
    cleaned = (
        _keep_significant_components(fg_small)
        if allow_multi_component
        else largest_connected_component(fg_small)
    )
    if fill_holes:
        cleaned = fill_outer_contour(cleaned)
    soft = cv2.GaussianBlur(cleaned.astype(np.float32), (0, 0), 1.0)
    upscaled = cv2.resize(soft, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    return (upscaled > 0.5).astype(np.uint8)


def create_leather_mask(
    image_rgb: np.ndarray,
    work_size: int = 900,
    fill_holes: bool = True,
    grabcut_iters: int = 5,
    min_gap: float = 12.0,
    min_bg_fraction: float = 0.03,
    bg_color: tuple[int, int, int] | None = None,
    bg_tol: float = 30.0,
    belt_roi_points: list[list[float]] | None = None,
    empty_belt_rgb: np.ndarray | None = None,
    empty_belt_tol: float = 18.0,
    min_hide_area_frac: float = 0.02,
    allow_multi_component: bool = False,
) -> np.ndarray:
    """Extract the leather hide mask from an RGB image."""
    height, width = image_rgb.shape[:2]
    smoothed_rgb = _resize_and_smooth(image_rgb, work_size)
    work_h, work_w = smoothed_rgb.shape[:2]

    has_roi = bool(belt_roi_points and len(belt_roi_points) >= 3)
    has_belt_constraint = (empty_belt_rgb is not None) or (bg_color is not None) or has_roi

    roi_mask_full: np.ndarray | None = None
    roi_mask_small: np.ndarray | None = None
    if has_roi:
        roi_mask_full = build_roi_mask((height, width), belt_roi_points)
        roi_mask_small = cv2.resize(roi_mask_full, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

    if empty_belt_rgb is not None:
        fg_small = _segment_empty_belt_diff(
            smoothed_rgb,
            empty_belt_rgb,
            empty_belt_tol,
            roi_mask_small=roi_mask_small,
            allow_multi_component=allow_multi_component,
        )
    elif bg_color is not None:
        fg_small = _segment_known_background(
            smoothed_rgb,
            bg_color,
            bg_tol,
            roi_mask_small=roi_mask_small,
            allow_multi_component=allow_multi_component,
        )
    else:
        initial_fg = _estimate_warm_leather_foreground(
            smoothed_rgb, min_gap, min_bg_fraction, roi_mask_small=roi_mask_small
        )
        if initial_fg is None:
            if has_belt_constraint:
                return np.zeros((height, width), dtype=np.uint8)
            return np.ones((height, width), dtype=np.uint8)
        fg_small = _refine_with_grabcut(
            smoothed_rgb, initial_fg, grabcut_iters, roi_mask_small=roi_mask_small
        )

    region_area = int(roi_mask_small.sum()) if roi_mask_small is not None else (work_h * work_w)
    if has_belt_constraint:
        if region_area == 0 or int(fg_small.sum()) < min_hide_area_frac * region_area:
            return np.zeros((height, width), dtype=np.uint8)
    elif int(fg_small.sum()) == 0:
        return np.ones((height, width), dtype=np.uint8)

    mask = _finalize_and_upscale(
        fg_small,
        height,
        width,
        fill_holes,
        allow_multi_component=allow_multi_component,
    )
    if roi_mask_full is not None:
        mask &= roi_mask_full
    return mask
