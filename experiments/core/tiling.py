"""Hide-aware tiling, IoU metrics, and cross-tile proposal merging utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from experiments.core.schema import DefectProposal


@dataclass(frozen=True)
class TileBox:
    """Axis-aligned crop window ``[x1, y1, x2, y2)`` in full-image pixel space."""

    x1: int
    y1: int
    x2: int
    y2: int
    is_global: bool = False

    @property
    def width(self) -> int:
        return max(0, int(self.x2 - self.x1))

    @property
    def height(self) -> int:
        return max(0, int(self.y2 - self.y1))

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def as_tuple(self) -> tuple[int, int, int, int]:
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))


def _axis_windows(start: int, end: int, tile_size: int, stride: int) -> list[tuple[int, int]]:
    """Generate 1D ``[a, b)`` windows covering ``[start, end)`` without out-of-bounds."""
    span = end - start
    if span <= 0:
        return []
    if span <= tile_size:
        return [(start, end)]

    windows: list[tuple[int, int]] = []
    pos = start
    while True:
        w_end = min(pos + tile_size, end)
        w_start = max(start, w_end - tile_size)
        pair = (int(w_start), int(w_end))
        if not windows or windows[-1] != pair:
            windows.append(pair)
        if w_end >= end:
            break
        pos += stride
    return windows


def generate_hide_tiles(
    image_shape: tuple[int, ...],
    hide_mask: np.ndarray | None = None,
    tile_size: int = 768,
    overlap: float = 0.25,
    include_global: bool = True,
) -> list[TileBox]:
    """Generate overlapping square tiles covering the hide bounding box.

    Args:
        image_shape: Image shape ``(H, W)`` or ``(H, W, C)``.
        hide_mask: Optional binary/uint8 mask restricting tiling to the hide ROI.
            When provided and empty (all zeros), returns ``[]``.
        tile_size: Target tile width/height in pixels.
        overlap: Fractional overlap between adjacent tiles in ``[0.0, 1.0)``.
        include_global: If True, prepend a global ROI tile covering the full hide
            (or full image when ``hide_mask`` is None).
    """
    if len(image_shape) < 2:
        raise ValueError(f"Expected image_shape of at least 2 dims, got {image_shape}")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image_shape dimensions: {image_shape}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}")

    if hide_mask is not None:
        mask_arr = np.asarray(hide_mask)
        if mask_arr.shape[:2] != (height, width):
            raise ValueError(
                f"hide_mask shape {mask_arr.shape[:2]} does not match image_shape {(height, width)}"
            )
        ys, xs = np.nonzero(mask_arr > 0)
        if ys.size == 0:
            return []
        rx1 = int(xs.min())
        ry1 = int(ys.min())
        rx2 = int(xs.max()) + 1
        ry2 = int(ys.max()) + 1
    else:
        mask_arr = None
        rx1, ry1, rx2, ry2 = 0, 0, width, height

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    x_wins = _axis_windows(rx1, rx2, tile_size, stride)
    y_wins = _axis_windows(ry1, ry2, tile_size, stride)

    tiles: list[TileBox] = []
    seen_coords: set[tuple[int, int, int, int]] = set()

    if include_global:
        global_coords = (rx1, ry1, rx2, ry2)
        tiles.append(TileBox(*global_coords, is_global=True))
        seen_coords.add(global_coords)

    for ty1, ty2 in y_wins:
        for tx1, tx2 in x_wins:
            coords = (tx1, ty1, tx2, ty2)
            if coords in seen_coords:
                continue
            if mask_arr is not None and not np.any(mask_arr[ty1:ty2, tx1:tx2] > 0):
                continue
            tiles.append(TileBox(*coords, is_global=False))
            seen_coords.add(coords)

    return tiles


def compute_box_iou(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_box_containment(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Return ``intersection / min(area_a, area_b)`` for two ``xyxy`` boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 0.0 else 0.0


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute pixel-wise Intersection-over-Union between two binary masks."""
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes must match, got {a.shape} vs {b.shape}")
    inter = int(np.count_nonzero(np.logical_and(a, b)))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(np.logical_or(a, b)))
    return float(inter / union) if union > 0 else 0.0


def compute_mask_containment(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Return ``intersection / min(area_a, area_b)`` between two binary masks."""
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes must match, got {a.shape} vs {b.shape}")
    inter = int(np.count_nonzero(np.logical_and(a, b)))
    if inter == 0:
        return 0.0
    min_area = min(int(np.count_nonzero(a)), int(np.count_nonzero(b)))
    return float(inter / min_area) if min_area > 0 else 0.0


def _proposals_overlap(
    cand: DefectProposal,
    kept: DefectProposal,
    iou_thresh: float,
    containment_thresh: float,
) -> bool:
    box_iou = compute_box_iou(cand.box_xyxy, kept.box_xyxy)
    box_contain = compute_box_containment(cand.box_xyxy, kept.box_xyxy)

    if (
        cand.mask is not None
        and kept.mask is not None
        and cand.mask.shape == kept.mask.shape
    ):
        mask_iou = compute_mask_iou(cand.mask, kept.mask)
        mask_contain = compute_mask_containment(cand.mask, kept.mask)
        return (
            max(box_iou, mask_iou) >= iou_thresh
            or max(box_contain, mask_contain) >= containment_thresh
        )

    return box_iou >= iou_thresh or box_contain >= containment_thresh


def merge_tile_proposals(
    proposals: list[DefectProposal],
    iou_thresh: float = 0.55,
    containment_thresh: float = 0.70,
    class_agnostic: bool = False,
) -> list[DefectProposal]:
    """Deduplicate overlapping tile/global proposals via score-ordered NMS + containment.

    Args:
        proposals: Candidate proposals in full-image coordinates.
        iou_thresh: IoU threshold above which lower-scoring duplicates are dropped.
        containment_thresh: Containment threshold (``inter / min_area``) above which
            nested/clipped tile duplicates are dropped.
        class_agnostic: If False (default), only merge proposals with matching
            normalized labels.
    """
    if not proposals:
        return []

    ordered = sorted(proposals, key=lambda p: float(p.score), reverse=True)
    kept: list[DefectProposal] = []

    for cand in ordered:
        cand_label = cand.label.strip().lower()
        suppressed = False
        for existing in kept:
            if not class_agnostic and existing.label.strip().lower() != cand_label:
                continue
            if _proposals_overlap(cand, existing, iou_thresh, containment_thresh):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)

    return kept
