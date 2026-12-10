"""Export HybridPipeline detections as CVAT/Roboflow-ready COCO instance segmentation pre-labels.

Processes images in fresh subprocesses (max 4 images per subprocess) so XPU memory
arenas and host RSS are reclaimed cleanly between batches on 15 GiB RAM systems.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import cv2
import numpy as np

from experiments.core.device import load_rgb_image
from experiments.training import (
    CATEGORY_ID_TO_NAME,
    CATEGORY_NAME_TO_ID,
    FACTORY_CATEGORIES,
    FACTORY_CLASSES,
)

DEFAULT_IMAGES_DIR = Path("/home/aban/Aban/Leather/images")
DEFAULT_OUTPUT_DIR = Path("experiments/training/prelabels_coco")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
MAX_WORKER_BATCH_SIZE = 4
PINHOLE_MAX_AREA_PX = 1500
WRINKLE_EXCL_CATEGORIES: tuple[str, ...] = (
    "hole",
    "cut_tear",
    "scratch_crack",
    "stain",
    "peeling_flaking",
)
REPO_ROOT = Path(__file__).resolve().parents[2]


def list_source_images(images_dir: Path) -> list[Path]:
    """Return sorted image files inside ``images_dir``."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    paths = [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise FileNotFoundError(f"No supported image files found in {images_dir}")
    return paths


def map_pipeline_label_to_factory(
    raw_label: str,
    *,
    raw_labels: Sequence[str] = (),
    area_px: int = 0,
    pinhole_max_area_px: int = PINHOLE_MAX_AREA_PX,
) -> tuple[int, str]:
    """Map a pipeline defect label to the 8-class factory taxonomy (IDs 1..8).

    Mapping rules (evaluated in priority order):
      1. ``pinhole`` (5): explicit ``pinhole`` label, ``pinhole`` in contributing
         ``raw_labels`` with area < 4000 px, or ``hole`` with area < ``pinhole_max_area_px`` (1500 px).
      2. ``hole`` (1): remaining ``hole`` / ``puncture`` / ``poke`` / ``perforation`` detections.
      3. ``cut_tear`` (2): ``cut``, ``tear``, ``slash``, ``slit``, ``rip``.
      4. ``peeling_flaking`` (4): ``peeling``, ``flaking``, ``delamination``, ``peel``, ``flake``.
      5. ``wrinkle_crazing`` (7): ``crazing``, ``fold``, ``crease``, ``wrinkle``, ``rumple``.
      6. ``scuff_abrasion`` (6): ``scuff``, ``abrasion``, ``scuf`` (or ``scratch``/``scrape``
         whose contributing raw labels mention only scuff/abrasion without scratch/crack).
      7. ``scratch_crack`` (3): ``scratch``, ``scrape``, ``crack``, ``ease_crack``.
      8. ``stain`` (8): ``color``, ``stain``, ``discoloration``, ``spot``, ``bleach``, ``dye``,
         ``glue``, ``adhesive``, ``residue``, ``surface_anomaly``, and any unrecognized fallback.
    """
    lbl = str(raw_label or "").strip().lower()
    raw_set = {str(item).strip().lower() for item in raw_labels if str(item).strip()}

    if "pinhole" in lbl:
        return CATEGORY_NAME_TO_ID["pinhole"], "pinhole"

    if any(tok in lbl for tok in ("hole", "puncture", "poke", "perforation")):
        has_pinhole_cue = any("pinhole" in r for r in raw_set)
        if (has_pinhole_cue and area_px < 4000) or (0 < area_px < pinhole_max_area_px):
            return CATEGORY_NAME_TO_ID["pinhole"], "pinhole"
        return CATEGORY_NAME_TO_ID["hole"], "hole"

    if any(tok in lbl for tok in ("cut", "tear", "slash", "slit", "rip")):
        return CATEGORY_NAME_TO_ID["cut_tear"], "cut_tear"

    if any(tok in lbl for tok in ("peeling", "flaking", "delamination", "peel", "flake")):
        return CATEGORY_NAME_TO_ID["peeling_flaking"], "peeling_flaking"

    if any(tok in lbl for tok in ("crazing", "fold", "crease", "wrinkle", "rumple")):
        return CATEGORY_NAME_TO_ID["wrinkle_crazing"], "wrinkle_crazing"

    if any(tok in lbl for tok in ("scuff", "abrasion", "scuf")):
        return CATEGORY_NAME_TO_ID["scuff_abrasion"], "scuff_abrasion"

    if lbl in {"scratch", "scrape"}:
        has_scuff_cue = any(("scuff" in r or "abrasion" in r) for r in raw_set)
        has_scratch_cue = any(("scratch" in r or "crack" in r) for r in raw_set)
        if has_scuff_cue and not has_scratch_cue:
            return CATEGORY_NAME_TO_ID["scuff_abrasion"], "scuff_abrasion"

    if any(tok in lbl for tok in ("scratch", "scrape", "crack")):
        return CATEGORY_NAME_TO_ID["scratch_crack"], "scratch_crack"

    return CATEGORY_NAME_TO_ID["stain"], "stain"


def mask_to_coco_polygons(
    mask: np.ndarray,
    *,
    min_contour_area_px: float = 10.0,
    epsilon_ratio: float = 0.004,
    max_epsilon_px: float = 2.0,
    fixed_epsilon_px: float | None = None,
) -> tuple[list[list[float]], list[float], float]:
    """Convert a binary defect mask to simplified COCO polygons, bbox, and area.

    Skips degenerate contours with fewer than 3 vertices or area below
    ``min_contour_area_px``.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2 or int(np.count_nonzero(binary)) == 0:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0

    polygons: list[list[float]] = []
    kept_points: list[np.ndarray] = []
    total_area = 0.0

    for cnt in contours:
        if len(cnt) < 3:
            continue
        raw_area = float(cv2.contourArea(cnt))
        if raw_area < min_contour_area_px:
            continue

        peri = float(cv2.arcLength(cnt, True))
        if fixed_epsilon_px is not None:
            eps = max(0.0, float(fixed_epsilon_px))
        else:
            eps = min(float(max_epsilon_px), max(0.5, float(epsilon_ratio) * peri))

        approx = cv2.approxPolyDP(cnt, eps, True) if eps > 0.0 else cnt
        if len(approx) < 3:
            approx = cnt
        if len(approx) < 3:
            continue

        poly_area = float(cv2.contourArea(approx))
        if poly_area < min_contour_area_px:
            continue

        pts = approx.reshape(-1, 2)
        flat = [round(float(coord), 2) for xy in pts for coord in xy]
        if len(flat) < 6:
            continue

        polygons.append(flat)
        kept_points.append(pts)
        total_area += poly_area

    if not polygons:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0

    all_pts = np.vstack(kept_points)
    x_min = float(np.min(all_pts[:, 0]))
    y_min = float(np.min(all_pts[:, 1]))
    x_max = float(np.max(all_pts[:, 0]))
    y_max = float(np.max(all_pts[:, 1]))
    bbox = [
        round(x_min, 2),
        round(y_min, 2),
        round(max(1.0, x_max - x_min), 2),
        round(max(1.0, y_max - y_min), 2),
    ]
    return polygons, bbox, round(float(total_area), 2)


def _annotation_centroid(ann: dict[str, Any]) -> tuple[float, float]:
    """Return an approximate (cx, cy) centroid for a COCO annotation dict."""
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        return float(bbox[0]) + 0.5 * float(bbox[2]), float(bbox[1]) + 0.5 * float(bbox[3])
    seg = ann.get("segmentation") or []
    pts = [np.asarray(poly, dtype=np.float32).reshape(-1, 2) for poly in seg if len(poly) >= 6]
    if pts:
        all_pts = np.vstack(pts)
        return float(np.mean(all_pts[:, 0])), float(np.mean(all_pts[:, 1]))
    return 0.0, 0.0


def _rasterize_coco_annotation(ann: dict[str, Any], image_shape: tuple[int, int]) -> np.ndarray:
    """Rasterize a COCO polygon (or bbox fallback) annotation onto a uint8 (0/1) mask."""
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    seg = ann.get("segmentation") or []
    drawn = False
    for poly in seg:
        if isinstance(poly, list) and len(poly) >= 6:
            pts = np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
            drawn = True
    if not drawn:
        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, bw, bh = [float(v) for v in bbox]
            x0 = max(0, min(w, int(round(x))))
            y0 = max(0, min(h, int(round(y))))
            x1 = max(0, min(w, int(round(x + bw))))
            y1 = max(0, min(h, int(round(y + bh))))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 1
    return mask


def _mask_pair_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.count_nonzero((mask_a > 0) & (mask_b > 0)))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero((mask_a > 0) | (mask_b > 0)))
    return float(inter / max(1, union))


def detect_pinholes_blackhat(
    image_rgb: np.ndarray,
    *,
    hide_mask: np.ndarray | None = None,
    existing_annotations: Sequence[dict[str, Any]] = (),
    kernel_size: int = 21,
    border_margin_px: int = 40,
    excl_dilate_px: int = 12,
    min_area_px: int = 8,
    max_area_px: int = 500,
    max_aspect_ratio: float = 2.4,
    min_solidity: float = 0.60,
    min_circularity: float = 0.45,
    mad_k: float = 6.0,
    min_bh_thresh: float = 10.0,
    min_bh_peak: float = 35.0,
    min_ring_drop_med: float = 18.0,
    min_ring_drop_min: float = 45.0,
    min_ring_z: float = 7.5,
    dilate_pad_radius_px: int = 5,
    dedup_centroid_dist_px: float = 16.0,
    dedup_iou_thresh: float = 0.10,
    max_pinholes: int = 250,
) -> list[dict[str, Any]]:
    """Detect small dark leather pinholes using CIE L* Black-Hat morphology.

    Applies a ``kernel_size``x``kernel_size`` elliptical morphological Black-Hat
    filter on CIE L*, thresholds relative to the valid hide interior MAD, checks
    local ring luminance contrast to reject rough/pebbled leather grain, enforces
    compact geometric filters, dilates kept masks by ``dilate_pad_radius_px`` so
    polygons survive 4K->2048 scaling + 640x640 tiling, and deduplicates against
    existing ``hole``/``pinhole`` annotations.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb.shape}.")
    h, w = rgb.shape[:2]
    if h < 16 or w < 16 or max_pinholes <= 0:
        return []

    ksize = max(3, int(kernel_size) | 1)
    lab_L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bh = cv2.morphologyEx(lab_L, cv2.MORPH_BLACKHAT, bh_kernel)

    margin = min(int(border_margin_px), max(0, (min(h, w) - 16) // 2))
    valid = np.zeros((h, w), dtype=np.uint8)
    valid[margin : h - margin, margin : w - margin] = 1

    if hide_mask is not None:
        hm = (np.asarray(hide_mask) > 0).astype(np.uint8)
        if hm.shape[:2] != (h, w):
            hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_NEAREST)
        erode_sz = max(3, min(ksize, (min(h, w) // 10) | 1))
        hm_inner = cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_sz, erode_sz)))
        valid &= hm_inner

    pinhole_cat_id = CATEGORY_NAME_TO_ID["pinhole"]
    hole_cat_id = CATEGORY_NAME_TO_ID["hole"]

    excl = np.zeros((h, w), dtype=np.uint8)
    existing_hole_refs: list[tuple[float, float, np.ndarray]] = []
    for ann in existing_annotations:
        cat_id = int(ann.get("category_id", 0))
        ann_mask = _rasterize_coco_annotation(ann, (h, w))
        if cat_id in (hole_cat_id, pinhole_cat_id):
            existing_hole_refs.append((*_annotation_centroid(ann), ann_mask))
        else:
            excl |= ann_mask

    if excl.any() and excl_dilate_px > 0:
        d_sz = 2 * int(excl_dilate_px) + 1
        excl = cv2.dilate(excl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_sz, d_sz)))
    if excl.any():
        valid &= (1 - excl)

    valid_vals = bh[valid > 0]
    if valid_vals.size < 256:
        return []

    bh_med = float(np.median(valid_vals))
    bh_mad = float(np.median(np.abs(valid_vals - bh_med)))
    thresh = max(float(min_bh_thresh), bh_med + float(mad_k) * bh_mad)

    cand_mask = ((bh >= thresh) & (valid > 0)).astype(np.uint8)
    n_lbl, comp_map, stats, centroids = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    if n_lbl <= 1:
        return []

    ring_outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    ring_inner_k = np.ones((5, 5), dtype=np.uint8)

    scored: list[dict[str, Any]] = []
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh_box = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw <= 0 or bh_box <= 0:
            continue

        crop = (comp_map[y : y + bh_box, x : x + bw] == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        perim = float(cv2.arcLength(cnt, True))
        circularity = float(4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
        if circularity < min_circularity:
            continue

        _, (rw, rh), _ = cv2.minAreaRect(cnt)
        aspect_ratio = float(max(rw, rh) / max(1.0, min(rw, rh)))
        if aspect_ratio > max_aspect_ratio:
            continue

        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = float(area / max(1.0, hull_area))
        if solidity < min_solidity:
            continue

        pad = 12
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh_box + pad)

        c_patch = (comp_map[y0:y1, x0:x1] == lbl).astype(np.uint8)
        bh_peak = float(bh[y0:y1, x0:x1][c_patch > 0].max())
        if bh_peak < min_bh_peak:
            continue

        outer = cv2.dilate(c_patch, ring_outer_k)
        inner_d = cv2.dilate(c_patch, ring_inner_k)
        ring = (outer > 0) & (inner_d == 0) & (valid[y0:y1, x0:x1] > 0)
        if int(np.count_nonzero(ring)) < 15:
            continue

        ring_L = lab_L[y0:y1, x0:x1][ring]
        ring_med = float(np.median(ring_L))
        ring_mad = max(1.0, float(np.median(np.abs(ring_L - ring_med))))
        core_L = lab_L[y0:y1, x0:x1][c_patch > 0]
        drop_med = ring_med - float(np.median(core_L))
        drop_min = ring_med - float(np.min(core_L))
        ring_z = drop_med / ring_mad

        if drop_med < min_ring_drop_med or drop_min < min_ring_drop_min or ring_z < min_ring_z:
            continue

        scored.append(
            {
                "lbl": lbl,
                "box": (x, y, bw, bh_box),
                "centroid": (float(centroids[lbl][0]), float(centroids[lbl][1])),
                "area": area,
                "bh_peak": bh_peak,
                "drop_med": drop_med,
                "drop_min": drop_min,
                "ring_z": ring_z,
                "circularity": circularity,
                "solidity": solidity,
            }
        )

    scored.sort(key=lambda item: (item["bh_peak"], item["drop_min"], item["ring_z"]), reverse=True)

    pad_sz = 2 * max(0, int(dilate_pad_radius_px)) + 1
    pad_kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_sz, pad_sz))
        if dilate_pad_radius_px > 0
        else None
    )

    accepted: list[dict[str, Any]] = []
    accepted_refs: list[tuple[float, float, np.ndarray]] = list(existing_hole_refs)

    for item in scored:
        if len(accepted) >= max_pinholes:
            break

        cx, cy = item["centroid"]
        x, y, bw, bh_box = item["box"]
        margin_pad = max(2, int(dilate_pad_radius_px) + 2)
        px0 = max(0, x - margin_pad)
        py0 = max(0, y - margin_pad)
        px1 = min(w, x + bw + margin_pad)
        py1 = min(h, y + bh_box + margin_pad)

        local_mask = (comp_map[py0:py1, px0:px1] == item["lbl"]).astype(np.uint8)
        if pad_kernel is not None:
            local_mask = cv2.dilate(local_mask, pad_kernel)

        # Deduplicate against existing hole/pinhole annotations and accepted Black-Hat pinholes.
        duplicate = False
        for ex_cx, ex_cy, ex_mask in accepted_refs:
            if float(np.hypot(cx - ex_cx, cy - ex_cy)) < dedup_centroid_dist_px:
                duplicate = True
                break
            ex_crop = ex_mask[py0:py1, px0:px1]
            if ex_crop.any() and _mask_pair_iou(local_mask, ex_crop) > dedup_iou_thresh:
                duplicate = True
                break
        if duplicate:
            continue

        full_padded = np.zeros((h, w), dtype=np.uint8)
        full_padded[py0:py1, px0:px1] = local_mask
        polygons, bbox, poly_area = mask_to_coco_polygons(
            full_padded,
            min_contour_area_px=10.0,
            epsilon_ratio=0.01,
            max_epsilon_px=1.5,
        )
        if not polygons:
            continue

        conf = min(
            0.95,
            max(0.35, 0.35 + 0.004 * item["bh_peak"] + 0.012 * min(item["ring_z"], 20.0)),
        )
        accepted.append(
            {
                "category_id": int(pinhole_cat_id),
                "category_name": "pinhole",
                "segmentation": polygons,
                "area": float(poly_area),
                "bbox": bbox,
                "iscrowd": 0,
                "attributes": {
                    "raw_label": "pinhole",
                    "raw_labels": ["blackhat_pinhole"],
                    "confidence": round(float(conf), 4),
                    "sources": ["blackhat_pinhole"],
                    "source": "blackhat_pinhole",
                    "mask_area_px": int(item["area"]),
                    "padded_area_px": int(np.count_nonzero(local_mask)),
                    "bh_peak": round(float(item["bh_peak"]), 2),
                    "ring_drop_med": round(float(item["drop_med"]), 2),
                    "ring_drop_min": round(float(item["drop_min"]), 2),
                    "ring_z": round(float(item["ring_z"]), 2),
                    "gate_reason": "blackhat_pinhole_ring_verified",
                },
            }
        )
        accepted_refs.append((cx, cy, full_padded))

    return accepted


def _rasterize_scaled_annotations(
    annotations: Sequence[dict[str, Any]],
    orig_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Rasterize COCO annotations onto a downscaled uint8 (0/1) mask."""
    oh, ow = orig_shape
    th, tw = target_shape
    sx = tw / float(max(1, ow))
    sy = th / float(max(1, oh))
    mask = np.zeros((th, tw), dtype=np.uint8)
    for ann in annotations:
        seg = ann.get("segmentation") or []
        drawn = False
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 6:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
                drawn = True
        if not drawn:
            bbox = ann.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                x, y, bw, bh = [float(v) for v in bbox]
                x0 = max(0, min(tw, int(round(x * sx))))
                y0 = max(0, min(th, int(round(y * sy))))
                x1 = max(0, min(tw, int(round((x + bw) * sx))))
                y1 = max(0, min(th, int(round((y + bh) * sy))))
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = 1
    return mask


def detect_wrinkle_zones(
    image_rgb: np.ndarray,
    *,
    hide_mask: np.ndarray | None = None,
    existing_annotations: Sequence[dict[str, Any]] = (),
    target_long_edge: int = 1024,
    pre_smooth_sigma: float = 1.8,
    highpass_sigma: float = 12.0,
    energy_smooth_sigma: float = 14.0,
    border_margin_px: int = 24,
    excl_dilate_px: int = 16,
    pinhole_excl_dilate_px: int = 5,
    clip_percentile: float = 98.0,
    mad_k: float = 3.0,
    min_med_ratio: float = 1.40,
    min_smooth_thresh: float = 1.0,
    min_peak_ratio: float = 1.95,
    min_coherence: float = 0.22,
    min_area_px: int = 25000,
    max_hide_fraction: float = 0.45,
    max_zones: int = 4,
    dedup_iou_thresh: float = 0.15,
) -> list[dict[str, Any]]:
    """Detect neck-wrinkle / vein crazing zones via high-pass Scharr ridge energy.

    Downscales the RGB image to ``target_long_edge`` (~1024 px) for speed,
    computes CIE L* high-pass Scharr gradients, masks out dilated non-wrinkle
    defects and non-hide/border margins before smoothing, clips extreme gradient
    spikes, smooths ridge energy and structure-tensor coherence, thresholds
    relative to the hide interior median + MAD, filters by 4K area bounds and
    orientation coherence, and deduplicates against existing ``wrinkle_crazing``.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb.shape}.")
    h, w = rgb.shape[:2]
    if h < 16 or w < 16 or max_zones <= 0:
        return []

    long_edge = max(h, w)
    if target_long_edge > 0 and long_edge > target_long_edge:
        scale = float(target_long_edge) / float(long_edge)
        ws_w = max(16, int(round(w * scale)))
        ws_h = max(16, int(round(h * scale)))
        rgb_ws = cv2.resize(rgb, (ws_w, ws_h), interpolation=cv2.INTER_AREA)
    else:
        ws_w, ws_h = w, h
        rgb_ws = rgb

    inv_scale_x = float(w) / float(ws_w)
    inv_scale_y = float(h) / float(ws_h)
    inv_area_scale = inv_scale_x * inv_scale_y

    lab_L = cv2.cvtColor(rgb_ws, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    if pre_smooth_sigma > 0.0:
        lab_L = cv2.GaussianBlur(
            lab_L, (0, 0), sigmaX=float(pre_smooth_sigma), sigmaY=float(pre_smooth_sigma)
        )

    hp = lab_L - cv2.GaussianBlur(
        lab_L, (0, 0), sigmaX=float(highpass_sigma), sigmaY=float(highpass_sigma)
    )
    gx = cv2.Scharr(hp, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(hp, cv2.CV_32F, 0, 1)
    grad_mag = cv2.magnitude(gx, gy)

    margin = min(int(border_margin_px), max(0, (min(ws_h, ws_w) - 16) // 4))
    valid = np.zeros((ws_h, ws_w), dtype=np.uint8)
    valid[margin : ws_h - margin, margin : ws_w - margin] = 1

    if hide_mask is not None:
        hm = (np.asarray(hide_mask) > 0).astype(np.uint8)
        if hm.shape[:2] != (ws_h, ws_w):
            hm = cv2.resize(hm, (ws_w, ws_h), interpolation=cv2.INTER_NEAREST)
        hide_area_orig = float(np.count_nonzero(hm)) * inv_area_scale
        erode_r = min(int(border_margin_px), max(1, (min(ws_h, ws_w) - 16) // 4))
        erode_sz = 2 * erode_r + 1
        hm_inner = cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_sz, erode_sz)))
        valid &= hm_inner
    else:
        hide_area_orig = float(h * w)

    if hide_area_orig <= 0.0:
        return []

    wrinkle_cat_id = CATEGORY_NAME_TO_ID["wrinkle_crazing"]
    pinhole_cat_id = CATEGORY_NAME_TO_ID["pinhole"]
    excl_cat_ids = {CATEGORY_NAME_TO_ID[name] for name in WRINKLE_EXCL_CATEGORIES}

    excl_anns: list[dict[str, Any]] = []
    pinhole_anns: list[dict[str, Any]] = []
    existing_wrinkle_masks: list[np.ndarray] = []

    for ann in existing_annotations:
        cat_id = int(ann.get("category_id", 0))
        if cat_id == wrinkle_cat_id:
            existing_wrinkle_masks.append(_rasterize_scaled_annotations([ann], (h, w), (ws_h, ws_w)))
        elif cat_id in excl_cat_ids:
            excl_anns.append(ann)
        elif cat_id == pinhole_cat_id:
            pinhole_anns.append(ann)

    if excl_anns and excl_dilate_px > 0:
        excl_mask = _rasterize_scaled_annotations(excl_anns, (h, w), (ws_h, ws_w))
        if excl_mask.any():
            d_sz = 2 * int(excl_dilate_px) + 1
            excl_mask = cv2.dilate(excl_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_sz, d_sz)))
            valid &= (1 - excl_mask)

    if pinhole_anns and pinhole_excl_dilate_px > 0:
        pin_mask = _rasterize_scaled_annotations(pinhole_anns, (h, w), (ws_h, ws_w))
        if pin_mask.any():
            p_sz = 2 * int(pinhole_excl_dilate_px) + 1
            pin_mask = cv2.dilate(pin_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p_sz, p_sz)))
            valid &= (1 - pin_mask)

    valid_bool = valid > 0
    valid_grads = grad_mag[valid_bool]
    if valid_grads.size < 256:
        return []

    clip_val = float(np.percentile(valid_grads, float(clip_percentile)))
    scale_g = np.where(
        valid_bool,
        np.minimum(grad_mag, clip_val) / np.maximum(grad_mag, 1e-6),
        0.0,
    ).astype(np.float32)
    gx_c = gx * scale_g
    gy_c = gy * scale_g
    grad_clean = grad_mag * scale_g

    s_sigma = float(energy_smooth_sigma)
    smooth = cv2.GaussianBlur(grad_clean, (0, 0), sigmaX=s_sigma, sigmaY=s_sigma)
    jxx = cv2.GaussianBlur(gx_c * gx_c, (0, 0), sigmaX=s_sigma, sigmaY=s_sigma)
    jyy = cv2.GaussianBlur(gy_c * gy_c, (0, 0), sigmaX=s_sigma, sigmaY=s_sigma)
    jxy = cv2.GaussianBlur(gx_c * gy_c, (0, 0), sigmaX=s_sigma, sigmaY=s_sigma)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2)) / np.maximum(jxx + jyy, 1e-6)

    smooth_vals = smooth[valid_bool]
    s_med = float(np.median(smooth_vals))
    s_mad = float(np.median(np.abs(smooth_vals - s_med)))
    thresh = max(
        s_med + float(mad_k) * s_mad,
        s_med * float(min_med_ratio),
        float(min_smooth_thresh),
    )

    cand = ((smooth >= thresh) & valid_bool).astype(np.uint8)
    n_lbl, comp_map, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n_lbl <= 1:
        return []

    max_area_orig = float(max_hide_fraction) * hide_area_orig
    candidates: list[dict[str, Any]] = []
    for lbl in range(1, n_lbl):
        ws_area = int(stats[lbl, cv2.CC_STAT_AREA])
        orig_area = float(ws_area) * inv_area_scale
        if orig_area < float(min_area_px) or orig_area > max_area_orig:
            continue
        comp_mask = comp_map == lbl
        s_max = float(smooth[comp_mask].max())
        s_mean = float(smooth[comp_mask].mean())
        peak_ratio = s_max / max(s_med, float(min_smooth_thresh))
        coh_mean = float(coherence[comp_mask].mean())
        if peak_ratio < float(min_peak_ratio) or coh_mean < float(min_coherence):
            continue
        candidates.append(
            {
                "lbl": lbl,
                "orig_area": orig_area,
                "s_mean": s_mean,
                "s_max": s_max,
                "peak_ratio": peak_ratio,
                "coh_mean": coh_mean,
            }
        )

    candidates.sort(key=lambda item: item["orig_area"], reverse=True)

    accepted: list[dict[str, Any]] = []
    accepted_ws_masks: list[np.ndarray] = list(existing_wrinkle_masks)

    for item in candidates:
        if len(accepted) >= max_zones:
            break

        zone_ws = (comp_map == item["lbl"]).astype(np.uint8)
        if any(_mask_pair_iou(zone_ws, ex_m) > float(dedup_iou_thresh) for ex_m in accepted_ws_masks):
            continue

        ws_polys, _, _ = mask_to_coco_polygons(
            zone_ws,
            min_contour_area_px=10.0,
            epsilon_ratio=0.004,
            max_epsilon_px=2.0,
        )
        if not ws_polys:
            continue

        scaled_polys: list[list[float]] = []
        kept_pts: list[np.ndarray] = []
        poly_area_total = 0.0
        for poly in ws_polys:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] = np.clip(pts[:, 0] * inv_scale_x, 0.0, float(w) - 0.01)
            pts[:, 1] = np.clip(pts[:, 1] * inv_scale_y, 0.0, float(h) - 0.01)
            p_area = float(cv2.contourArea(pts))
            if p_area < 10.0:
                continue
            flat = [round(float(coord), 2) for xy in pts for coord in xy]
            if len(flat) < 6:
                continue
            scaled_polys.append(flat)
            kept_pts.append(pts)
            poly_area_total += p_area

        if not scaled_polys:
            continue

        all_pts = np.vstack(kept_pts)
        x_min = float(np.min(all_pts[:, 0]))
        y_min = float(np.min(all_pts[:, 1]))
        x_max = float(np.max(all_pts[:, 0]))
        y_max = float(np.max(all_pts[:, 1]))
        bbox = [
            round(x_min, 2),
            round(y_min, 2),
            round(min(float(w) - x_min, max(1.0, x_max - x_min)), 2),
            round(min(float(h) - y_min, max(1.0, y_max - y_min)), 2),
        ]

        conf = min(
            0.90,
            max(0.40, 0.35 + 0.12 * min(item["peak_ratio"] - 1.0, 3.0) + 0.25 * item["coh_mean"]),
        )
        accepted.append(
            {
                "category_id": int(wrinkle_cat_id),
                "category_name": "wrinkle_crazing",
                "segmentation": scaled_polys,
                "area": round(float(poly_area_total), 2),
                "bbox": bbox,
                "iscrowd": 0,
                "attributes": {
                    "raw_label": "wrinkle",
                    "raw_labels": ["ridge_wrinkle"],
                    "confidence": round(float(conf), 4),
                    "sources": ["ridge_wrinkle"],
                    "source": "ridge_wrinkle",
                    "mask_area_px": int(round(item["orig_area"])),
                    "smooth_mean": round(float(item["s_mean"]), 2),
                    "smooth_max": round(float(item["s_max"]), 2),
                    "peak_ratio": round(float(item["peak_ratio"]), 3),
                    "coherence": round(float(item["coh_mean"]), 3),
                    "gate_reason": "ridge_energy_wrinkle_zone",
                },
            }
        )
        accepted_ws_masks.append(zone_ws)

    return accepted


def inspection_result_to_coco_records(
    result: Any,
    *,
    min_contour_area_px: float = 10.0,
    epsilon_ratio: float = 0.004,
    max_epsilon_px: float = 2.0,
    fixed_epsilon_px: float | None = None,
    pinhole_max_area_px: int = PINHOLE_MAX_AREA_PX,
    include_pinholes: bool = True,
    include_wrinkles: bool = True,
    max_wrinkles: int = 4,
) -> dict[str, Any]:
    """Convert one ``InspectionResult`` into serializable image + annotation records."""
    img_path = Path(result.image_path)
    height, width = int(result.image_shape[0]), int(result.image_shape[1])

    annotations: list[dict[str, Any]] = []
    skipped_degenerate = 0
    for defect in result.defects:
        if defect.mask is None:
            skipped_degenerate += 1
            continue
        polygons, bbox, poly_area = mask_to_coco_polygons(
            defect.mask,
            min_contour_area_px=min_contour_area_px,
            epsilon_ratio=epsilon_ratio,
            max_epsilon_px=max_epsilon_px,
            fixed_epsilon_px=fixed_epsilon_px,
        )
        if not polygons:
            skipped_degenerate += 1
            continue

        raw_labels = list(defect.metadata.get("raw_labels", []))
        cat_id, cat_name = map_pipeline_label_to_factory(
            defect.label,
            raw_labels=raw_labels,
            area_px=int(defect.area_px),
            pinhole_max_area_px=pinhole_max_area_px,
        )
        annotations.append(
            {
                "category_id": int(cat_id),
                "category_name": cat_name,
                "segmentation": polygons,
                "area": float(poly_area),
                "bbox": bbox,
                "iscrowd": 0,
                "attributes": {
                    "raw_label": str(defect.label),
                    "raw_labels": [str(lbl) for lbl in raw_labels],
                    "confidence": round(float(defect.confidence), 4),
                    "sources": [str(src) for src in defect.sources],
                    "mask_area_px": int(defect.area_px),
                    "gate_reason": str(defect.metadata.get("gate_reason", "")),
                },
            }
        )

    blackhat_added = 0
    wrinkle_added = 0
    if (include_pinholes or include_wrinkles) and img_path.is_file():
        rgb = load_rgb_image(img_path)
        hm = None if bool(result.hide.is_full_frame) else result.hide.hide_mask
        if include_pinholes:
            bh_pinholes = detect_pinholes_blackhat(
                rgb,
                hide_mask=hm,
                existing_annotations=annotations,
            )
            blackhat_added = len(bh_pinholes)
            annotations.extend(bh_pinholes)
        if include_wrinkles:
            wrinkle_zones = detect_wrinkle_zones(
                rgb,
                hide_mask=hm,
                existing_annotations=annotations,
                max_zones=max_wrinkles,
            )
            wrinkle_added = len(wrinkle_zones)
            annotations.extend(wrinkle_zones)

    return {
        "file_name": img_path.name,
        "source_path": str(img_path.resolve()),
        "width": width,
        "height": height,
        "raw_defect_count": len(result.defects),
        "blackhat_pinhole_added": blackhat_added,
        "ridge_wrinkle_added": wrinkle_added,
        "skipped_degenerate_count": skipped_degenerate,
        "usable_leather_pct": round(float(result.usable_leather_pct), 2),
        "total_latency_ms": round(float(result.total_latency_ms), 2),
        "hide_method": str(result.hide.method),
        "is_full_frame": bool(result.hide.is_full_frame),
        "closeup_rescue_triggered": bool(
            result.hide.metadata.get("closeup_rescue_triggered", False)
        ),
        "annotations": annotations,
    }


def run_worker_batch(
    image_paths: Sequence[Path],
    worker_output: Path,
    *,
    preset: str = "ungated",
    device: str | None = None,
    local_files_only: bool = True,
    min_contour_area_px: float = 10.0,
    epsilon_ratio: float = 0.004,
    max_epsilon_px: float = 2.0,
    fixed_epsilon_px: float | None = None,
    pinhole_max_area_px: int = PINHOLE_MAX_AREA_PX,
    include_pinholes: bool = True,
    include_wrinkles: bool = True,
    max_wrinkles: int = 4,
) -> None:
    """Run ``HybridPipeline`` on <= 4 images in this process and save batch JSON."""
    if not image_paths:
        raise ValueError("Worker batch received zero image paths.")
    if len(image_paths) > MAX_WORKER_BATCH_SIZE:
        raise ValueError(
            f"Worker batch exceeds OOM-safe limit ({len(image_paths)} > {MAX_WORKER_BATCH_SIZE})."
        )

    # Import lazily so parent orchestrator and CPU helpers never touch XPU/torch.
    from experiments.pipelines.run_hybrid import HybridPipeline

    pipeline = HybridPipeline(
        preset=preset,
        device=device,
        unload_between_stages=True,
        local_files_only=local_files_only,
    )
    try:
        results = pipeline.run(image_paths, stage_batching=True)
    finally:
        pipeline.unload()

    records = [
        inspection_result_to_coco_records(
            res,
            min_contour_area_px=min_contour_area_px,
            epsilon_ratio=epsilon_ratio,
            max_epsilon_px=max_epsilon_px,
            fixed_epsilon_px=fixed_epsilon_px,
            pinhole_max_area_px=pinhole_max_area_px,
            include_pinholes=include_pinholes,
            include_wrinkles=include_wrinkles,
            max_wrinkles=max_wrinkles,
        )
        for res in results
    ]

    worker_output.parent.mkdir(parents=True, exist_ok=True)
    worker_output.write_text(
        json.dumps({"records": records}, indent=2),
        encoding="utf-8",
    )


def validate_coco_prelabels(coco_data: dict[str, Any]) -> dict[str, Any]:
    """Validate COCO instance segmentation schema, polygon integrity, and category IDs."""
    for key in ("images", "annotations", "categories"):
        if key not in coco_data or not isinstance(coco_data[key], list):
            raise ValueError(f"COCO JSON missing list field '{key}'.")

    cat_ids = {int(c["id"]) for c in coco_data["categories"]}
    expected_cat_ids = set(range(1, len(FACTORY_CLASSES) + 1))
    if cat_ids != expected_cat_ids:
        raise ValueError(f"Unexpected category IDs {sorted(cat_ids)}, expected {sorted(expected_cat_ids)}.")

    images_by_id: dict[int, dict[str, Any]] = {}
    for img in coco_data["images"]:
        img_id = int(img["id"])
        if img_id in images_by_id:
            raise ValueError(f"Duplicate image id {img_id}.")
        if int(img["width"]) <= 0 or int(img["height"]) <= 0:
            raise ValueError(f"Invalid image dimensions for {img}.")
        images_by_id[img_id] = img

    seen_ann_ids: set[int] = set()
    class_counts: Counter[str] = Counter()
    id_to_name = {int(c["id"]): str(c["name"]) for c in coco_data["categories"]}

    for ann in coco_data["annotations"]:
        ann_id = int(ann["id"])
        if ann_id in seen_ann_ids:
            raise ValueError(f"Duplicate annotation id {ann_id}.")
        seen_ann_ids.add(ann_id)

        img_id = int(ann["image_id"])
        if img_id not in images_by_id:
            raise ValueError(f"Annotation {ann_id} references unknown image_id {img_id}.")

        cat_id = int(ann["category_id"])
        if cat_id not in cat_ids:
            raise ValueError(f"Annotation {ann_id} references unknown category_id {cat_id}.")

        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            raise ValueError(f"Annotation {ann_id} has empty segmentation.")

        img_w = float(images_by_id[img_id]["width"])
        img_h = float(images_by_id[img_id]["height"])
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                raise ValueError(f"Annotation {ann_id} has invalid polygon of len {len(poly) if isinstance(poly, list) else 'N/A'}.")
            xs = poly[0::2]
            ys = poly[1::2]
            if any(x < 0 or x >= img_w for x in xs) or any(y < 0 or y >= img_h for y in ys):
                raise ValueError(f"Annotation {ann_id} polygon coordinates exceed image bounds ({img_w}x{img_h}).")

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError(f"Annotation {ann_id} has invalid bbox {bbox}.")
        if float(ann.get("area", 0.0)) <= 0.0:
            raise ValueError(f"Annotation {ann_id} has non-positive area {ann.get('area')}.")

        class_counts[id_to_name[cat_id]] += 1

    return {
        "image_count": len(images_by_id),
        "annotation_count": len(seen_ann_ids),
        "class_counts": {name: int(class_counts.get(name, 0)) for name in FACTORY_CLASSES},
    }


def build_readme_markdown(
    *,
    image_count: int,
    annotation_count: int,
    class_counts: dict[str, int],
    preset: str,
    images_dir: Path,
) -> str:
    """Generate concise CVAT & Roboflow import and review instructions."""
    lines = [
        "# Leather Defect COCO Pre-Labels",
        "",
        f"Generated from `HybridPipeline(preset=\"{preset}\", unload_between_stages=True)` across **{image_count}** images in `{images_dir}`.",
        "",
        f"- **Images:** {image_count}",
        f"- **Polygon annotations:** {annotation_count}",
        "- **Files:**",
        "  - `annotations.json` — standard COCO 1.0 instance segmentation annotations (with per-instance `attributes`: `raw_label`, `raw_labels`, `confidence`, `sources`, `mask_area_px`, `gate_reason`)",
        "  - `images_manifest.json` — source image paths, dimensions, and per-image defect counts",
        "  - `pinhole_preview_172803.jpg` — visual overlay of Black-Hat + pipeline pinholes and other defects on `IMG_20261209_172803.jpg`",
        "  - `wrinkle_preview_172840.jpg` — visual overlay of ridge-energy wrinkle zones and other defects on `IMG_20261209_172840.jpg`",
        "  - `wrinkle_preview_172920.jpg` — visual overlay of ridge-energy wrinkle zones and other defects on `IMG_20261209_172920.jpg`",
        "",
        "## 8-Class Factory Taxonomy & Mapping",
        "",
        "| ID | Factory Class | Mapped Pipeline Labels / Rules | Pre-label Count |",
        "|---:|---|---|---:|",
        f"| 1 | `hole` | `hole`, `puncture`, `poke`, `perforation` (with `area_px >= {PINHOLE_MAX_AREA_PX}` and not small `pinhole`) | {class_counts.get('hole', 0)} |",
        f"| 2 | `cut_tear` | `cut`, `tear`, `slash`, `slit`, `rip` | {class_counts.get('cut_tear', 0)} |",
        f"| 3 | `scratch_crack` | `scratch`, `scrape`, `crack`, `ease_crack` | {class_counts.get('scratch_crack', 0)} |",
        f"| 4 | `peeling_flaking` | `peeling`, `flaking`, `delamination` | {class_counts.get('peeling_flaking', 0)} |",
        f"| 5 | `pinhole` | explicit `pinhole` (or `hole` with `area_px < {PINHOLE_MAX_AREA_PX}`) | {class_counts.get('pinhole', 0)} |",
        f"| 6 | `scuff_abrasion` | `scuff`, `abrasion` (including `scratch` backed purely by scuff/abrasion proposals) | {class_counts.get('scuff_abrasion', 0)} |",
        f"| 7 | `wrinkle_crazing` | `fold`, `crease`, `wrinkle`, `crazing` | {class_counts.get('wrinkle_crazing', 0)} |",
        f"| 8 | `stain` | `color`, `stain`, `discoloration`, `glue`, `adhesive`, `residue`, `surface_anomaly` | {class_counts.get('stain', 0)} |",
        "",
        "## Import into CVAT",
        "",
        "1. Create a new CVAT task and upload the 44 source images from `/home/aban/Aban/Leather/images`.",
        "2. Define the 8 labels above (`hole`, `cut_tear`, `scratch_crack`, `peeling_flaking`, `pinhole`, `scuff_abrasion`, `wrinkle_crazing`, `stain`) as polygon shapes.",
        "3. Open **Actions -> Upload annotations**, select **COCO 1.0**, and upload `annotations.json`.",
        "",
        "## Import into Roboflow",
        "",
        "1. Create a new **Instance Segmentation** project in Roboflow.",
        "2. In **Upload Data**, drag-and-drop all 44 images together with `annotations.json`.",
        "3. Confirm the 8 class names match and import annotations as polygons.",
        "",
        "## Review & Re-labeling Checklist",
        "",
        "- **Check `stain` instances with `raw_label: glue` or `surface_anomaly`:** reclassify if the mark is actually peeling, scuffing, or a crease.",
        "- **Verify `pinhole` vs `hole`:** pre-labels split at `1500 px` mask area; adjust border cases by physical diameter.",
        "- **Verify `scuff_abrasion` vs `scratch_crack`:** broad surface rubs should be `scuff_abrasion`, linear cuts/lines should be `scratch_crack` or `cut_tear`.",
        "- **Add missed subtle defects & tighten loose SAM2 masks** before exporting final reviewed COCO JSON back to `annotations.json`.",
        "",
        "## Next Step: Tile for RF-DETR-Seg Training",
        "",
        "```bash",
        ".venv/bin/python -m experiments.training.prepare_tiled_dataset \\",
        "  --coco-json experiments/training/prelabels_coco/annotations.json \\",
        "  --images-dir /home/aban/Aban/Leather/images \\",
        "  --output-dir experiments/training/tiled_dataset",
        "```",
        "",
    ]
    return "\n".join(lines)


def render_pinhole_preview(
    image_path: Path,
    annotations: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render an annotated preview highlighting Black-Hat pinholes, pipeline pinholes, and other defects."""
    rgb = load_rgb_image(image_path)
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    pinhole_id = CATEGORY_NAME_TO_ID["pinhole"]
    bh_count = 0
    pipe_pinhole_count = 0
    other_count = 0

    for ann in annotations:
        cat_id = int(ann.get("category_id", 0))
        attrs = ann.get("attributes") or {}
        src = str(attrs.get("source", ""))
        sources = [str(s) for s in (attrs.get("sources") or [])]
        is_bh = (src == "blackhat_pinhole") or ("blackhat_pinhole" in sources)

        if cat_id == pinhole_id:
            if is_bh:
                color = (255, 255, 0)  # bright cyan in BGR
                bh_count += 1
            else:
                color = (0, 235, 255)  # bright yellow in BGR
                pipe_pinhole_count += 1
        else:
            color = (0, 140, 255)  # bright orange in BGR
            other_count += 1

        for poly in ann.get("segmentation") or []:
            if len(poly) < 6:
                continue
            pts = np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=3, lineType=cv2.LINE_AA)

        if cat_id == pinhole_id:
            cx, cy = _annotation_centroid(ann)
            cv2.circle(
                vis,
                (int(round(cx)), int(round(cy))),
                18,
                color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        else:
            bbox = ann.get("bbox") or [0, 0, 0, 0]
            bx, by = int(round(bbox[0])), max(32, int(round(bbox[1])) - 8)
            lbl = CATEGORY_ID_TO_NAME.get(cat_id, str(cat_id))
            cv2.putText(
                vis,
                lbl,
                (bx, by),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )

    # Top banner with concise legend
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 76), (18, 18, 18), thickness=-1)
    summary_text = (
        f"{image_path.name} | Total pinholes: {bh_count + pipe_pinhole_count} "
        f"(cyan=blackhat:{bh_count}, yellow=pipeline:{pipe_pinhole_count}) | "
        f"orange=other defects:{other_count}"
    )
    cv2.putText(
        vis,
        summary_text,
        (24, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return output_path


def _has_source(ann: dict[str, Any], target_source: str) -> bool:
    attrs = ann.get("attributes") or {}
    src = str(attrs.get("source", ""))
    sources = [str(s) for s in (attrs.get("sources") or [])]
    return src == target_source or target_source in sources


def render_wrinkle_preview(
    image_path: Path,
    annotations: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render an annotated preview highlighting ridge-energy wrinkle zones and other defects."""
    rgb = load_rgb_image(image_path)
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = vis.copy()

    wrinkle_id = CATEGORY_NAME_TO_ID["wrinkle_crazing"]
    rw_count = 0
    pipe_wrinkle_count = 0
    other_count = 0

    for ann in annotations:
        cat_id = int(ann.get("category_id", 0))
        is_rw = _has_source(ann, "ridge_wrinkle")
        if cat_id == wrinkle_id:
            if is_rw:
                color = (0, 235, 0)  # bright green in BGR
                rw_count += 1
            else:
                color = (0, 235, 255)  # bright yellow in BGR
                pipe_wrinkle_count += 1
        else:
            color = (0, 140, 255)  # bright orange in BGR
            other_count += 1

        for poly in ann.get("segmentation") or []:
            if len(poly) < 6:
                continue
            pts = np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
            if cat_id == wrinkle_id:
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=5, lineType=cv2.LINE_AA)
            else:
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=3, lineType=cv2.LINE_AA)

        bbox = ann.get("bbox") or [0, 0, 0, 0]
        bx = int(round(bbox[0]))
        by = max(110, int(round(bbox[1])) - 10)
        lbl = CATEGORY_ID_TO_NAME.get(cat_id, str(cat_id))
        if cat_id == wrinkle_id and is_rw:
            lbl = "wrinkle_crazing (ridge)"
        cv2.putText(
            vis,
            lbl,
            (bx, by),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.22, vis, 0.78, 0.0, dst=vis)

    # Top banner with concise legend
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 80), (18, 18, 18), thickness=-1)
    summary_text = (
        f"{image_path.name} | Wrinkles: {rw_count + pipe_wrinkle_count} "
        f"(green=ridge:{rw_count}, yellow=pipeline:{pipe_wrinkle_count}) | "
        f"orange=other:{other_count}"
    )
    cv2.putText(
        vis,
        summary_text,
        (24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return output_path


def run_augment_existing(
    *,
    output_dir: Path,
    images_dir: Path | None = None,
    device: str | None = None,
    local_files_only: bool = True,
    use_sam2_hide: bool = True,
    include_pinholes: bool = True,
    include_wrinkles: bool = True,
    max_pinholes: int = 250,
    max_wrinkles: int = 4,
    preview_image: str = "IMG_20261209_172803.jpg",
    wrinkle_preview_images: Sequence[str] = ("IMG_20261209_172840.jpg", "IMG_20261209_172920.jpg"),
) -> dict[str, Any]:
    """Augment existing COCO pre-labels with Black-Hat pinholes and/or ridge-energy wrinkle zones without re-running HybridPipeline."""
    annotations_path = output_dir / "annotations.json"
    manifest_path = output_dir / "images_manifest.json"
    readme_path = output_dir / "README.md"

    if not annotations_path.is_file():
        raise FileNotFoundError(f"Missing existing annotations.json at {annotations_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing existing images_manifest.json at {manifest_path}")

    coco_data = json.loads(annotations_path.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    resolved_images_dir = (
        images_dir
        if images_dir is not None
        else Path(manifest_data.get("images_dir", DEFAULT_IMAGES_DIR))
    )
    manifest_by_id = {
        int(im["image_id"]): im for im in manifest_data.get("images", [])
    }

    # Strip prior augmented annotations for enabled detectors so augmentation is idempotent.
    base_anns_by_img: dict[int, list[dict[str, Any]]] = {
        int(im["id"]): [] for im in coco_data["images"]
    }
    for ann in coco_data.get("annotations", []):
        if include_pinholes and _has_source(ann, "blackhat_pinhole"):
            continue
        if include_wrinkles and _has_source(ann, "ridge_wrinkle"):
            continue
        base_anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    # Compute Sam2HideSegmenter masks ONLY for non-full-frame images.
    non_ff_imgs = [
        im
        for im in coco_data["images"]
        if not bool(manifest_by_id.get(int(im["id"]), {}).get("is_full_frame", True))
    ]
    hide_masks: dict[int, np.ndarray] = {}
    if (include_pinholes or include_wrinkles) and non_ff_imgs and use_sam2_hide:
        from experiments.core.device import clear_device_cache, select_device
        from experiments.stages.layer0_hide import Sam2HideSegmenter

        dev = select_device(device or "xpu")
        seg = Sam2HideSegmenter(device=dev, local_files_only=local_files_only)
        try:
            for im in non_ff_imgs:
                img_id = int(im["id"])
                m_entry = manifest_by_id.get(img_id, {})
                src_path = Path(m_entry.get("source_path") or (resolved_images_dir / im["file_name"]))
                rgb = load_rgb_image(src_path)
                hide_res = seg.segment(rgb)
                hide_masks[img_id] = hide_res.hide_mask
        finally:
            seg.unload()
            clear_device_cache(dev)

    new_annotations: list[dict[str, Any]] = []
    next_ann_id = 1
    bh_added_per_image: dict[str, int] = {}
    wrinkle_added_per_image: dict[str, int] = {}
    total_bh_added = 0
    total_wrinkle_added = 0
    id_to_name = {int(c["id"]): str(c["name"]) for c in FACTORY_CATEGORIES}

    for im in coco_data["images"]:
        img_id = int(im["id"])
        m_entry = manifest_by_id.get(img_id, {})
        src_path = Path(m_entry.get("source_path") or (resolved_images_dir / im["file_name"]))
        base_anns = list(base_anns_by_img.get(img_id, []))
        combined = list(base_anns)

        if include_pinholes or include_wrinkles:
            rgb = load_rgb_image(src_path)
            hm = hide_masks.get(img_id)
            if include_pinholes:
                bh_pinholes = detect_pinholes_blackhat(
                    rgb,
                    hide_mask=hm,
                    existing_annotations=combined,
                    max_pinholes=max_pinholes,
                )
                combined.extend(bh_pinholes)
            if include_wrinkles:
                wrinkle_zones = detect_wrinkle_zones(
                    rgb,
                    hide_mask=hm,
                    existing_annotations=combined,
                    max_zones=max_wrinkles,
                )
                combined.extend(wrinkle_zones)

        bh_count_img = sum(1 for a in combined if _has_source(a, "blackhat_pinhole"))
        rw_count_img = sum(1 for a in combined if _has_source(a, "ridge_wrinkle"))
        bh_added_per_image[im["file_name"]] = bh_count_img
        wrinkle_added_per_image[im["file_name"]] = rw_count_img
        total_bh_added += bh_count_img
        total_wrinkle_added += rw_count_img

        img_class_counts: Counter[str] = Counter()
        for ann in combined:
            cat_id = int(ann["category_id"])
            img_class_counts[id_to_name[cat_id]] += 1
            new_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "segmentation": ann["segmentation"],
                    "area": float(ann["area"]),
                    "bbox": ann["bbox"],
                    "iscrowd": int(ann.get("iscrowd", 0)),
                    "attributes": ann.get("attributes", {}),
                }
            )
            next_ann_id += 1

        if m_entry:
            non_aug_count = sum(
                1
                for a in combined
                if not _has_source(a, "blackhat_pinhole") and not _has_source(a, "ridge_wrinkle")
            )
            base_defect_count = int(m_entry.get("base_defect_count", non_aug_count))
            m_entry["base_defect_count"] = base_defect_count
            m_entry["blackhat_pinhole_added"] = bh_count_img
            m_entry["ridge_wrinkle_added"] = rw_count_img
            m_entry["defect_count"] = base_defect_count + bh_count_img + rw_count_img
            m_entry["annotation_count"] = len(combined)
            m_entry["class_counts"] = dict(sorted(img_class_counts.items()))

    coco_data["annotations"] = new_annotations
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    info = coco_data.setdefault("info", {})
    if include_pinholes:
        info["date_augmented_pinholes"] = now_iso
    if include_wrinkles:
        info["date_augmented_wrinkles"] = now_iso

    summary = validate_coco_prelabels(coco_data)
    annotations_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")

    manifest_data["total_annotations"] = summary["annotation_count"]
    manifest_data["blackhat_pinhole_added"] = total_bh_added
    manifest_data["ridge_wrinkle_added"] = total_wrinkle_added
    manifest_data["class_counts"] = summary["class_counts"]
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    readme_text = build_readme_markdown(
        image_count=summary["image_count"],
        annotation_count=summary["annotation_count"],
        class_counts=summary["class_counts"],
        preset=str(manifest_data.get("preset", "ungated")),
        images_dir=resolved_images_dir,
    )
    readme_path.write_text(readme_text, encoding="utf-8")

    preview_path_str: str | None = None
    if preview_image and include_pinholes:
        target_im = next(
            (im for im in coco_data["images"] if im["file_name"] == preview_image),
            None,
        )
        if target_im is not None:
            t_id = int(target_im["id"])
            t_entry = manifest_by_id.get(t_id, {})
            t_src = Path(t_entry.get("source_path") or (resolved_images_dir / preview_image))
            t_anns = [a for a in new_annotations if int(a["image_id"]) == t_id]
            stem_tag = preview_image.rsplit(".", 1)[0].split("_")[-1]
            out_preview = output_dir / f"pinhole_preview_{stem_tag}.jpg"
            render_pinhole_preview(t_src, t_anns, out_preview)
            preview_path_str = str(out_preview)

    wrinkle_preview_paths: list[str] = []
    if include_wrinkles:
        for wp_name in wrinkle_preview_images:
            if not wp_name:
                continue
            target_im = next(
                (im for im in coco_data["images"] if im["file_name"] == wp_name),
                None,
            )
            if target_im is not None:
                t_id = int(target_im["id"])
                t_entry = manifest_by_id.get(t_id, {})
                t_src = Path(t_entry.get("source_path") or (resolved_images_dir / wp_name))
                t_anns = [a for a in new_annotations if int(a["image_id"]) == t_id]
                stem_tag = wp_name.rsplit(".", 1)[0].split("_")[-1]
                out_w_preview = output_dir / f"wrinkle_preview_{stem_tag}.jpg"
                render_wrinkle_preview(t_src, t_anns, out_w_preview)
                wrinkle_preview_paths.append(str(out_w_preview))

    return {
        **summary,
        "blackhat_pinhole_added": total_bh_added,
        "ridge_wrinkle_added": total_wrinkle_added,
        "added_per_image": bh_added_per_image,
        "wrinkle_added_per_image": wrinkle_added_per_image,
        "annotations_path": str(annotations_path),
        "manifest_path": str(manifest_path),
        "readme_path": str(readme_path),
        "preview_path": preview_path_str,
        "wrinkle_preview_paths": wrinkle_preview_paths,
    }


def run_export_orchestrator(
    *,
    images_dir: Path,
    output_dir: Path,
    preset: str = "ungated",
    device: str | None = None,
    batch_size: int = MAX_WORKER_BATCH_SIZE,
    local_files_only: bool = True,
    limit: int | None = None,
    min_contour_area_px: float = 10.0,
    epsilon_ratio: float = 0.004,
    max_epsilon_px: float = 2.0,
    fixed_epsilon_px: float | None = None,
    pinhole_max_area_px: int = PINHOLE_MAX_AREA_PX,
    include_pinholes: bool = True,
    include_wrinkles: bool = True,
    max_wrinkles: int = 4,
    preview_image: str = "IMG_20261209_172803.jpg",
    wrinkle_preview_images: Sequence[str] = ("IMG_20261209_172840.jpg", "IMG_20261209_172920.jpg"),
) -> dict[str, Any]:
    """Run worker batches in fresh subprocesses and assemble COCO outputs."""
    if batch_size < 1 or batch_size > MAX_WORKER_BATCH_SIZE:
        raise ValueError(
            f"batch_size must be between 1 and {MAX_WORKER_BATCH_SIZE} for OOM safety (got {batch_size})."
        )

    image_paths = list_source_images(images_dir)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1 (got {limit}).")
        image_paths = image_paths[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    batches = [
        image_paths[i : i + batch_size]
        for i in range(0, len(image_paths), batch_size)
    ]

    all_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="prelabel_batches_", dir=str(output_dir)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        for batch_idx, batch_paths in enumerate(batches, start=1):
            batch_out = tmp_path / f"batch_{batch_idx:03d}.json"
            cmd: list[str] = [
                sys.executable,
                "-m",
                "experiments.training.export_prelabels",
                "--worker-batch",
                "--worker-output",
                str(batch_out),
                "--preset",
                preset,
                "--min-contour-area",
                str(min_contour_area_px),
                "--epsilon-ratio",
                str(epsilon_ratio),
                "--max-epsilon-px",
                str(max_epsilon_px),
                "--pinhole-max-area",
                str(pinhole_max_area_px),
                "--max-wrinkles",
                str(max_wrinkles),
            ]
            if device is not None:
                cmd.extend(["--device", device])
            if not local_files_only:
                cmd.append("--allow-download")
            if fixed_epsilon_px is not None:
                cmd.extend(["--epsilon-px", str(fixed_epsilon_px)])
            if not include_pinholes:
                cmd.append("--no-include-pinholes")
            if not include_wrinkles:
                cmd.append("--no-include-wrinkles")
            cmd.append("--worker-images")
            cmd.extend(str(p) for p in batch_paths)

            print(
                f"[export_prelabels] Batch {batch_idx}/{len(batches)} "
                f"({len(batch_paths)} images): {[p.name for p in batch_paths]}",
                flush=True,
            )
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            payload = json.loads(batch_out.read_text(encoding="utf-8"))
            all_records.extend(payload["records"])

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    manifest_images: list[dict[str, Any]] = []
    next_ann_id = 1

    for img_id, rec in enumerate(all_records, start=1):
        coco_images.append(
            {
                "id": img_id,
                "file_name": rec["file_name"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
            }
        )
        img_class_counts: Counter[str] = Counter()
        for ann in rec["annotations"]:
            cat_name = ann["category_name"]
            img_class_counts[cat_name] += 1
            coco_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": img_id,
                    "category_id": int(ann["category_id"]),
                    "segmentation": ann["segmentation"],
                    "area": float(ann["area"]),
                    "bbox": ann["bbox"],
                    "iscrowd": int(ann.get("iscrowd", 0)),
                    "attributes": ann["attributes"],
                }
            )
            next_ann_id += 1

        manifest_images.append(
            {
                "image_id": img_id,
                "file_name": rec["file_name"],
                "source_path": rec["source_path"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
                "defect_count": (
                    int(rec["raw_defect_count"])
                    + int(rec.get("blackhat_pinhole_added", 0))
                    + int(rec.get("ridge_wrinkle_added", 0))
                ),
                "base_defect_count": int(rec["raw_defect_count"]),
                "blackhat_pinhole_added": int(rec.get("blackhat_pinhole_added", 0)),
                "ridge_wrinkle_added": int(rec.get("ridge_wrinkle_added", 0)),
                "annotation_count": len(rec["annotations"]),
                "skipped_degenerate_count": int(rec["skipped_degenerate_count"]),
                "usable_leather_pct": float(rec["usable_leather_pct"]),
                "total_latency_ms": float(rec["total_latency_ms"]),
                "hide_method": rec["hide_method"],
                "is_full_frame": bool(rec["is_full_frame"]),
                "closeup_rescue_triggered": bool(rec["closeup_rescue_triggered"]),
                "class_counts": dict(sorted(img_class_counts.items())),
            }
        )

    coco_data: dict[str, Any] = {
        "info": {
            "description": f"Leather defect COCO pre-labels exported from HybridPipeline ({preset})",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "licenses": [],
        "categories": FACTORY_CATEGORIES,
        "images": coco_images,
        "annotations": coco_annotations,
    }

    summary = validate_coco_prelabels(coco_data)

    annotations_path = output_dir / "annotations.json"
    manifest_path = output_dir / "images_manifest.json"
    readme_path = output_dir / "README.md"

    annotations_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")

    manifest_payload = {
        "images_dir": str(images_dir.resolve()),
        "preset": preset,
        "batch_size": batch_size,
        "image_count": summary["image_count"],
        "total_annotations": summary["annotation_count"],
        "blackhat_pinhole_added": sum(int(m["blackhat_pinhole_added"]) for m in manifest_images),
        "ridge_wrinkle_added": sum(int(m["ridge_wrinkle_added"]) for m in manifest_images),
        "class_counts": summary["class_counts"],
        "images": manifest_images,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    readme_text = build_readme_markdown(
        image_count=summary["image_count"],
        annotation_count=summary["annotation_count"],
        class_counts=summary["class_counts"],
        preset=preset,
        images_dir=images_dir,
    )
    readme_path.write_text(readme_text, encoding="utf-8")

    # Clean up any leftover temp directory if something outside TemporaryDirectory existed.
    for leftover in output_dir.glob("prelabel_batches_*"):
        if leftover.is_dir():
            shutil.rmtree(leftover, ignore_errors=True)

    preview_path_str: str | None = None
    if preview_image and include_pinholes:
        target_im = next((im for im in coco_images if im["file_name"] == preview_image), None)
        if target_im is not None:
            t_id = int(target_im["id"])
            t_anns = [a for a in coco_annotations if int(a["image_id"]) == t_id]
            stem_tag = preview_image.rsplit(".", 1)[0].split("_")[-1]
            out_preview = output_dir / f"pinhole_preview_{stem_tag}.jpg"
            render_pinhole_preview(images_dir / preview_image, t_anns, out_preview)
            preview_path_str = str(out_preview)

    wrinkle_preview_paths: list[str] = []
    if include_wrinkles:
        for wp_name in wrinkle_preview_images:
            if not wp_name:
                continue
            target_im = next((im for im in coco_images if im["file_name"] == wp_name), None)
            if target_im is not None:
                t_id = int(target_im["id"])
                t_anns = [a for a in coco_annotations if int(a["image_id"]) == t_id]
                stem_tag = wp_name.rsplit(".", 1)[0].split("_")[-1]
                out_w_preview = output_dir / f"wrinkle_preview_{stem_tag}.jpg"
                render_wrinkle_preview(images_dir / wp_name, t_anns, out_w_preview)
                wrinkle_preview_paths.append(str(out_w_preview))

    return {
        **summary,
        "annotations_path": str(annotations_path),
        "manifest_path": str(manifest_path),
        "readme_path": str(readme_path),
        "preview_path": preview_path_str,
        "wrinkle_preview_paths": wrinkle_preview_paths,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for both orchestrator and worker-batch modes."""
    parser = argparse.ArgumentParser(
        description="Export HybridPipeline detections as CVAT/Roboflow COCO pre-labels."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Directory containing source leather images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for annotations.json, images_manifest.json, and README.md.",
    )
    parser.add_argument(
        "--preset",
        default="ungated",
        help="HybridPipeline preset (default: ungated).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (e.g. xpu, cuda, cpu). Defaults to config preferred device.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=MAX_WORKER_BATCH_SIZE,
        help=f"Images per fresh worker subprocess (1..{MAX_WORKER_BATCH_SIZE}, default: {MAX_WORKER_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of images to process.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading HF models if not already cached locally.",
    )
    parser.add_argument(
        "--min-contour-area",
        type=float,
        default=10.0,
        help="Minimum polygon contour area in pixels (default: 10.0).",
    )
    parser.add_argument(
        "--epsilon-ratio",
        type=float,
        default=0.004,
        help="approxPolyDP epsilon as fraction of contour perimeter (default: 0.004).",
    )
    parser.add_argument(
        "--max-epsilon-px",
        type=float,
        default=2.0,
        help="Maximum adaptive approxPolyDP epsilon in pixels (default: 2.0).",
    )
    parser.add_argument(
        "--epsilon-px",
        type=float,
        default=None,
        help="Optional fixed approxPolyDP epsilon in pixels (overrides adaptive ratio).",
    )
    parser.add_argument(
        "--pinhole-max-area",
        type=int,
        default=PINHOLE_MAX_AREA_PX,
        help=f"Area threshold below which 'hole' maps to 'pinhole' (default: {PINHOLE_MAX_AREA_PX}).",
    )
    parser.add_argument(
        "--include-pinholes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run classical Black-Hat morphological pinhole detector (default: enabled).",
    )
    parser.add_argument(
        "--include-wrinkles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run classical ridge-energy wrinkle/vein zone detector (default: enabled).",
    )
    parser.add_argument(
        "--augment-existing",
        action="store_true",
        help="Fast mode: run Black-Hat pinhole and ridge-energy wrinkle detectors onto existing annotations.json without re-running HybridPipeline.",
    )
    parser.add_argument(
        "--no-sam2-hide",
        action="store_true",
        help="Skip Sam2HideSegmenter on non-full-frame images during --augment-existing.",
    )
    parser.add_argument(
        "--max-pinholes",
        type=int,
        default=250,
        help="Maximum Black-Hat pinholes added per image (default: 250).",
    )
    parser.add_argument(
        "--max-wrinkles",
        type=int,
        default=4,
        help="Maximum ridge-energy wrinkle zones added per image (default: 4).",
    )
    parser.add_argument(
        "--preview-image",
        default="IMG_20261209_172803.jpg",
        help="Filename for visual pinhole overlay preview (default: IMG_20261209_172803.jpg).",
    )
    parser.add_argument(
        "--wrinkle-preview-images",
        nargs="*",
        default=["IMG_20261209_172840.jpg", "IMG_20261209_172920.jpg"],
        help="Filenames for visual wrinkle overlay previews.",
    )

    # Internal subprocess worker flags
    parser.add_argument(
        "--worker-batch",
        action="store_true",
        help="Run a single OOM-isolated worker batch (internal mode).",
    )
    parser.add_argument(
        "--worker-images",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit image paths for --worker-batch mode (max 4).",
    )
    parser.add_argument(
        "--worker-output",
        type=Path,
        default=None,
        help="Output JSON path for --worker-batch mode.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_batch:
        if not args.worker_images or args.worker_output is None:
            raise SystemExit("--worker-batch requires --worker-images and --worker-output.")
        run_worker_batch(
            args.worker_images,
            args.worker_output,
            preset=args.preset,
            device=args.device,
            local_files_only=not args.allow_download,
            min_contour_area_px=args.min_contour_area,
            epsilon_ratio=args.epsilon_ratio,
            max_epsilon_px=args.max_epsilon_px,
            fixed_epsilon_px=args.epsilon_px,
            pinhole_max_area_px=args.pinhole_max_area,
            include_pinholes=args.include_pinholes,
            include_wrinkles=args.include_wrinkles,
            max_wrinkles=args.max_wrinkles,
        )
        return 0

    if args.augment_existing:
        summary = run_augment_existing(
            output_dir=args.output_dir,
            images_dir=args.images_dir,
            device=args.device,
            local_files_only=not args.allow_download,
            use_sam2_hide=not args.no_sam2_hide,
            include_pinholes=args.include_pinholes,
            include_wrinkles=args.include_wrinkles,
            max_pinholes=args.max_pinholes,
            max_wrinkles=args.max_wrinkles,
            preview_image=args.preview_image,
            wrinkle_preview_images=args.wrinkle_preview_images,
        )
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    summary = run_export_orchestrator(
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        preset=args.preset,
        device=args.device,
        batch_size=args.batch_size,
        local_files_only=not args.allow_download,
        limit=args.limit,
        min_contour_area_px=args.min_contour_area,
        epsilon_ratio=args.epsilon_ratio,
        max_epsilon_px=args.max_epsilon_px,
        fixed_epsilon_px=args.epsilon_px,
        pinhole_max_area_px=args.pinhole_max_area,
        include_pinholes=args.include_pinholes,
        include_wrinkles=args.include_wrinkles,
        max_wrinkles=args.max_wrinkles,
        preview_image=args.preview_image,
        wrinkle_preview_images=args.wrinkle_preview_images,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
