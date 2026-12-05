"""Classical CIE Lab + GrabCut hide segmentation baseline wrapper."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from experiments.core.schema import HideSegmentationResult
from experiments.stages.layer0_hide._classical_mask import (
    create_leather_mask,
    fill_outer_contour,
)


class LabBaselineHideSegmenter:
    """Wrap the classical CIE Lab + GrabCut ``create_leather_mask`` baseline."""

    method_name = "lab_baseline"

    def __init__(
        self,
        work_size: int = 900,
        grabcut_iters: int = 5,
        min_gap: float = 12.0,
        min_bg_fraction: float = 0.03,
        bg_color: tuple[int, int, int] | None = None,
        bg_tol: float = 30.0,
        belt_roi_points: list[list[float]] | None = None,
        empty_belt_rgb: np.ndarray | None = None,
        empty_belt_tol: float = 18.0,
        min_hide_area_frac: float = 0.02,
    ) -> None:
        self.work_size = work_size
        self.grabcut_iters = grabcut_iters
        self.min_gap = min_gap
        self.min_bg_fraction = min_bg_fraction
        self.bg_color = bg_color
        self.bg_tol = bg_tol
        self.belt_roi_points = belt_roi_points
        self.empty_belt_rgb = empty_belt_rgb
        self.empty_belt_tol = empty_belt_tol
        self.min_hide_area_frac = min_hide_area_frac

    def segment(self, image_rgb: np.ndarray) -> HideSegmentationResult:
        """Segment the leather hide using the classical Lab chroma + GrabCut baseline."""
        t0 = time.perf_counter()
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        total_px = max(1, height * width)

        raw_mask = create_leather_mask(
            rgb,
            work_size=self.work_size,
            fill_holes=False,
            grabcut_iters=self.grabcut_iters,
            min_gap=self.min_gap,
            min_bg_fraction=self.min_bg_fraction,
            bg_color=self.bg_color,
            bg_tol=self.bg_tol,
            belt_roi_points=self.belt_roi_points,
            empty_belt_rgb=self.empty_belt_rgb,
            empty_belt_tol=self.empty_belt_tol,
            min_hide_area_frac=self.min_hide_area_frac,
        )
        hide_mask = (np.asarray(raw_mask) > 0).astype(np.uint8)
        silhouette_mask = (fill_outer_contour(hide_mask) > 0).astype(np.uint8)
        hole_candidates_mask = ((silhouette_mask > 0) & (hide_mask == 0)).astype(np.uint8)

        silhouette_frac = float(silhouette_mask.sum()) / float(total_px)
        is_full_frame = bool(silhouette_mask.all()) or silhouette_frac >= 0.995
        latency_ms = (time.perf_counter() - t0) * 1000.0

        metadata: dict[str, Any] = {
            "hide_area_frac": float(hide_mask.sum()) / float(total_px),
            "silhouette_area_frac": silhouette_frac,
            "hole_candidate_px": int(hole_candidates_mask.sum()),
        }
        return HideSegmentationResult(
            hide_mask=hide_mask,
            silhouette_mask=silhouette_mask,
            hole_candidates_mask=hole_candidates_mask,
            is_full_frame=is_full_frame,
            method=self.method_name,
            confidence=1.0 if hide_mask.any() else 0.0,
            latency_ms=latency_ms,
            metadata=metadata,
        )

    def unload(self) -> None:
        """Release resources (no-op for CPU OpenCV baseline)."""
        return None
