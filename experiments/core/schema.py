"""Shared data contracts for the multi-layer leather defect inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/path values into JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return str(value)


def _summarize_mask(mask: np.ndarray | None) -> dict[str, Any] | None:
    """Return compact JSON-safe summary statistics for a binary/integer mask."""
    if mask is None:
        return None
    arr = np.asarray(mask)
    return {
        "shape": [int(dim) for dim in arr.shape],
        "area_px": int(np.count_nonzero(arr > 0)),
    }


@dataclass
class HideSegmentationResult:
    """Output of Layer-0 hide and through-hole isolation.

    Attributes:
        hide_mask: Boolean or uint8 mask of the usable hide surface excluding holes.
        silhouette_mask: Solid outer hide silhouette with interior holes filled.
        hole_candidates_mask: Binary mask of interior cutouts / candidate holes.
        is_full_frame: True when the leather hide fills the entire camera frame.
        method: Identifier of the Layer-0 method used (e.g. ``"sam2_hide"``).
        confidence: Overall confidence score in ``[0.0, 1.0]``.
        latency_ms: Execution time of the Layer-0 stage in milliseconds.
        metadata: Auxiliary stage details (must remain JSON-friendly or summarizable).
    """

    hide_mask: np.ndarray
    silhouette_mask: np.ndarray
    hole_candidates_mask: np.ndarray
    is_full_frame: bool
    method: str
    confidence: float = 1.0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize hide segmentation summary without raw mask arrays."""
        return {
            "is_full_frame": bool(self.is_full_frame),
            "method": str(self.method),
            "confidence": float(self.confidence),
            "latency_ms": float(self.latency_ms),
            "hide_mask": _summarize_mask(self.hide_mask),
            "silhouette_mask": _summarize_mask(self.silhouette_mask),
            "hole_candidates_mask": _summarize_mask(self.hole_candidates_mask),
            "metadata": _to_json_safe(self.metadata),
        }


@dataclass
class DefectProposal:
    """Candidate defect emitted by a Layer-0 topological or Layer-1 proposer.

    Attributes:
        box_xyxy: Bounding box ``(x1, y1, x2, y2)`` in full-image pixel coordinates.
        score: Raw or calibrated proposal score in ``[0.0, 1.0]``.
        label: Proposed defect class/concept name.
        source: Proposer identifier (e.g. ``"rfdetr"``, ``"dinov2_anomaly"``).
        mask: Optional full-image boolean/uint8 proposal mask.
        prompt_point_xy: Optional interior ``(x, y)`` prompt point for SAM2 refinement.
        metadata: Optional auxiliary proposal metadata.
    """

    box_xyxy: tuple[float, float, float, float]
    score: float
    label: str
    source: str
    mask: np.ndarray | None = None
    prompt_point_xy: tuple[float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize proposal without raw mask array."""
        return {
            "box_xyxy": [float(v) for v in self.box_xyxy],
            "score": float(self.score),
            "label": str(self.label),
            "source": str(self.source),
            "mask": _summarize_mask(self.mask),
            "prompt_point_xy": (
                [float(v) for v in self.prompt_point_xy]
                if self.prompt_point_xy is not None
                else None
            ),
            "metadata": _to_json_safe(self.metadata),
        }


@dataclass
class RefinedDefect:
    """Final fused and mask-refined defect produced by Layer-2.

    Attributes:
        defect_id: 1-based or 0-based unique defect index within an inspection.
        label: Arbitrated final defect label.
        confidence: Fused calibrated confidence in ``[0.0, 1.0]``.
        box_xyxy: Tight bounding box ``(x1, y1, x2, y2)`` in pixel coordinates.
        mask: Full-image refined binary defect mask.
        area_px: Exact pixel area inside ``mask``.
        centroid_px: Interior-safe ``(x, y)`` centroid in pixel coordinates.
        sources: Contributing proposer names that supported this defect.
        waypoints_px: Simplified contour polygon points ``[[x, y], ...]``.
        metadata: Optional auxiliary defect metadata.
    """

    defect_id: int
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    mask: np.ndarray
    area_px: int
    centroid_px: tuple[float, float]
    sources: list[str]
    waypoints_px: list[list[float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize refined defect without raw mask array."""
        return {
            "defect_id": int(self.defect_id),
            "label": str(self.label),
            "confidence": float(self.confidence),
            "box_xyxy": [float(v) for v in self.box_xyxy],
            "mask": _summarize_mask(self.mask),
            "area_px": int(self.area_px),
            "centroid_px": [float(v) for v in self.centroid_px],
            "sources": [str(s) for s in self.sources],
            "waypoints_px": [
                [float(coord) for coord in pt] for pt in self.waypoints_px
            ],
            "metadata": _to_json_safe(self.metadata),
        }


@dataclass
class InspectionResult:
    """Complete end-to-end inspection output for a single leather image."""

    image_path: str
    image_shape: tuple[int, int]
    hide: HideSegmentationResult
    proposals: list[DefectProposal]
    defects: list[RefinedDefect]
    usable_leather_pct: float
    total_latency_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    anomaly_map: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary summarizing the inspection result.

        Large dense arrays (hide masks, defect masks, anomaly heatmaps) are
        omitted and replaced with compact shape/area/range summaries.
        """
        anomaly_summary: dict[str, Any] | None = None
        if self.anomaly_map is not None:
            amap = np.asarray(self.anomaly_map, dtype=np.float32)
            anomaly_summary = {
                "shape": [int(dim) for dim in amap.shape],
                "min": float(np.min(amap)) if amap.size else 0.0,
                "max": float(np.max(amap)) if amap.size else 0.0,
                "mean": float(np.mean(amap)) if amap.size else 0.0,
            }

        return {
            "image_path": str(self.image_path),
            "image_shape": [int(dim) for dim in self.image_shape],
            "hide": self.hide.to_dict(),
            "proposal_count": len(self.proposals),
            "proposals": [p.to_dict() for p in self.proposals],
            "defect_count": len(self.defects),
            "defects": [d.to_dict() for d in self.defects],
            "usable_leather_pct": float(self.usable_leather_pct),
            "total_latency_ms": float(self.total_latency_ms),
            "stage_timings_ms": {
                str(k): float(v) for k, v in self.stage_timings_ms.items()
            },
            "peak_memory_mb": float(self.peak_memory_mb),
            "anomaly_map": anomaly_summary,
        }
