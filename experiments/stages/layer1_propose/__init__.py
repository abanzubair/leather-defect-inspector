"""Layer-1 high-recall defect proposers and shared geometric/mask utilities."""

from __future__ import annotations

import re

import cv2
import numpy as np

from experiments.core.schema import HideSegmentationResult

_CANONICAL_LABEL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hole", ("hole", "puncture", "poke", "perforation")),
    ("cut", ("cut", "tear", "slash", "slit", "rip")),
    ("scratch", ("scratch", "scuff", "scuf", "scrape", "abrasion")),
    ("glue", ("glue", "adhesive", "resin", "residue")),
    ("stain", ("stain", "discoloration", "color", "spot", "blemish", "mark")),
    ("fold", ("fold", "wrinkle", "crease", "rumple")),
)

LARGE_EXEMPT_LABELS: frozenset[str] = frozenset({"color", "stain", "discoloration"})


def canonicalize_defect_label(raw_label: str, *, preserve_rfdetr: bool = False) -> str:
    """Normalize raw detector/text-prompt strings into canonical defect labels."""
    cleaned = re.sub(r"[^a-z0-9\s_]+", " ", str(raw_label).lower()).strip()
    if not cleaned:
        return "surface_anomaly"

    if preserve_rfdetr:
        return cleaned

    tokens = set(cleaned.split())
    for canonical, keywords in _CANONICAL_LABEL_RULES:
        if any(kw in tokens or kw in cleaned for kw in keywords):
            return canonical
    return cleaned.replace(" ", "_")


def is_large_defect_exempt(label: str) -> bool:
    """Return True if ``label`` is allowed to span a large portion of the hide."""
    norm = str(label).strip().lower()
    return any(exempt in norm for exempt in LARGE_EXEMPT_LABELS)


def prepare_hide_masked_image(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
) -> np.ndarray:
    """Neutralize non-hide background pixels with median border hide RGB.

    When ``hide.is_full_frame`` is True or the silhouette covers >= 98% of the
    frame, returns ``image_rgb`` unmodified. Otherwise replaces outside pixels
    using the median RGB of the hide perimeter so cluttered tables, rulers, or
    tags do not trigger false defect proposals.
    """
    if hide.is_full_frame:
        return image_rgb

    sil = np.asarray(hide.silhouette_mask) > 0
    total_px = int(image_rgb.shape[0] * image_rgb.shape[1])
    fg_px = int(np.count_nonzero(sil))
    if fg_px == 0 or fg_px >= int(0.98 * total_px):
        return image_rgb

    sil_u8 = sil.astype(np.uint8)
    eroded = cv2.erode(sil_u8, np.ones((11, 11), dtype=np.uint8))
    ring = sil & (eroded == 0)
    sample = image_rgb[ring] if np.any(ring) else image_rgb[sil]
    if sample.size == 0:
        return image_rgb

    fill_rgb = np.median(sample, axis=0).astype(np.uint8)
    masked = image_rgb.copy()
    masked[~sil] = fill_rgb
    return masked


def interior_prompt_point(
    mask: np.ndarray | None,
    box_xyxy: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Pick an interior ``(x, y)`` prompt point via distance transform (or box center)."""
    if mask is not None:
        m = (np.asarray(mask) > 0).astype(np.uint8)
        if np.any(m):
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            max_idx = int(np.argmax(dist))
            py, px = np.unravel_index(max_idx, dist.shape)
            return (float(px), float(py))

    x1, y1, x2, y2 = box_xyxy
    return (0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2)))


def clip_mask_and_box(
    mask: np.ndarray | None,
    box_xyxy: tuple[float, float, float, float],
    silhouette_mask: np.ndarray,
    *,
    min_inside_frac: float = 0.30,
    min_area_px: int = 16,
) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None, float]:
    """Clip a proposal mask/box to ``silhouette_mask`` and check inside fraction."""
    sil = np.asarray(silhouette_mask) > 0
    h, w = sil.shape[:2]

    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    cx1 = max(0.0, min(float(w), x1))
    cy1 = max(0.0, min(float(h), y1))
    cx2 = max(0.0, min(float(w), x2))
    cy2 = max(0.0, min(float(h), y2))
    if cx2 <= cx1 + 1.0 or cy2 <= cy1 + 1.0:
        return None, None, 0.0

    if mask is not None:
        m = np.asarray(mask) > 0
        raw_area = int(np.count_nonzero(m))
        if raw_area < min_area_px:
            return None, None, 0.0
        clipped = np.logical_and(m, sil)
        inside_area = int(np.count_nonzero(clipped))
        inside_frac = float(inside_area / raw_area)
        if inside_area < min_area_px or inside_frac < min_inside_frac:
            return None, None, inside_frac

        ys, xs = np.nonzero(clipped)
        tight_box = (
            float(xs.min()),
            float(ys.min()),
            float(xs.max() + 1),
            float(ys.max() + 1),
        )
        return clipped.astype(np.uint8), tight_box, inside_frac

    ix1, iy1 = int(np.floor(cx1)), int(np.floor(cy1))
    ix2, iy2 = int(np.ceil(cx2)), int(np.ceil(cy2))
    roi = sil[iy1:iy2, ix1:ix2]
    if roi.size < min_area_px:
        return None, None, 0.0
    inside_frac = float(np.count_nonzero(roi) / roi.size)
    if inside_frac < min_inside_frac:
        return None, None, inside_frac
    return None, (cx1, cy1, cx2, cy2), inside_frac


from .dinov2_anomaly import DINOv2AnomalyProposer
from .grounding_dino import GroundingDINOProposer
from .rfdetr_proposer import RFDETRProposer
from .sam3_proposer import Sam3Proposer

__all__ = [
    "DINOv2AnomalyProposer",
    "GroundingDINOProposer",
    "LARGE_EXEMPT_LABELS",
    "RFDETRProposer",
    "Sam3Proposer",
    "canonicalize_defect_label",
    "clip_mask_and_box",
    "interior_prompt_point",
    "is_large_defect_exempt",
    "prepare_hide_masked_image",
]
