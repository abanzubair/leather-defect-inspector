"""Order-aware 4-level severity classification and usable-area assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from experiments.core.schema import HideSegmentationResult, RefinedDefect

from .profiles import OrderGradeProfile

SEVERITY_LEVELS: tuple[str, ...] = ("acceptable", "minor", "major", "critical")
SEVERITY_TO_CODE: dict[str, int] = {
    "clean": 0,
    "acceptable": 1,
    "minor": 2,
    "major": 3,
    "critical": 4,
}


@dataclass
class DefectSeverityInstance:
    """Severity assessment for a single defect instance under an active order profile."""

    defect_id: int
    label: str
    severity: str
    area_px: int
    mean_confidence: float
    mean_variance: float
    max_variance: float
    boundary_distance_px: float
    local_density: float
    box_xyxy: tuple[float, float, float, float]
    centroid_px: tuple[float, float]
    mask: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Serialize severity instance without raw mask arrays."""
        return {
            "defect_id": int(self.defect_id),
            "label": str(self.label),
            "severity": str(self.severity),
            "area_px": int(self.area_px),
            "mean_confidence": round(float(self.mean_confidence), 4),
            "mean_variance": round(float(self.mean_variance), 6),
            "max_variance": round(float(self.max_variance), 6),
            "boundary_distance_px": round(float(self.boundary_distance_px), 1),
            "local_density": round(float(self.local_density), 4),
            "box_xyxy": [round(float(v), 1) for v in self.box_xyxy],
            "centroid_px": [round(float(v), 1) for v in self.centroid_px],
        }


@dataclass
class SeverityAssessment:
    """Full-hide severity maps and area breakdown under a specific order profile."""

    profile: OrderGradeProfile
    instances: list[DefectSeverityInstance]
    severity_map: np.ndarray
    severity_penalty_map: np.ndarray
    hard_exclusion_mask: np.ndarray
    usable_mask: np.ndarray
    total_hide_px: int
    excluded_area_px: int
    usable_area_px: int
    usable_pct: float
    severity_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe summary of severity grading and usable area."""
        return {
            "order_id": self.profile.order_id,
            "profile_key": self.profile.profile_key,
            "grade_name": self.profile.grade_name,
            "total_hide_px": int(self.total_hide_px),
            "excluded_area_px": int(self.excluded_area_px),
            "usable_area_px": int(self.usable_area_px),
            "usable_pct": round(float(self.usable_pct), 2),
            "severity_counts": dict(self.severity_counts),
            "instances": [inst.to_dict() for inst in self.instances],
        }


def _dilate_mask(mask_u8: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0 or not np.any(mask_u8):
        return (mask_u8 > 0).astype(np.uint8)
    k = max(3, int(2 * radius_px + 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return (cv2.dilate((mask_u8 > 0).astype(np.uint8), kernel) > 0).astype(np.uint8)


def classify_defect_severity(
    defects: list[RefinedDefect],
    hide: HideSegmentationResult,
    profile: OrderGradeProfile,
    *,
    variance_map: np.ndarray | None = None,
    neighborhood_radius_px: int = 96,
) -> SeverityAssessment:
    """Assign one of four severity levels to each defect instance for ``profile``.

    Implements the order-keyed recalibration rules of IDF-B §§ 10–12:
    - Area thresholds: ``critical >= Ac``, ``major >= 0.40 * Ac``, ``minor >= 0.10 * Ac``,
      else ``acceptable``.
    - Local defect density above ``profile.max_defect_density`` or membership in
      ``profile.strict_classes`` escalates severity by one tier (or forces critical for
      large through-holes).
    - Builds a hard exclusion mask (critical with ring ``c``, major with ring ``c/2``)
      and a continuous per-pixel ``severity_penalty_map`` consumed by the optimizer.
    """
    sil_u8 = (np.asarray(hide.silhouette_mask) > 0).astype(np.uint8)
    h, w = sil_u8.shape[:2]
    total_hide_px = int(np.count_nonzero(sil_u8))

    # Distance from each interior pixel to the outer hide boundary.
    if total_hide_px > 0 and np.any(sil_u8 == 0):
        boundary_dist_map = cv2.distanceTransform(sil_u8, cv2.DIST_L2, 5)
    else:
        boundary_dist_map = np.full((h, w), float(min(h, w)) * 0.5, dtype=np.float32)

    combined_defect_u8 = np.zeros((h, w), dtype=np.uint8)
    for d in defects:
        if d.mask is not None:
            combined_defect_u8 |= ((np.asarray(d.mask) > 0) & (sil_u8 > 0)).astype(np.uint8)

    win = max(15, int(2 * neighborhood_radius_px + 1))
    local_density_map = cv2.boxFilter(
        combined_defect_u8.astype(np.float32),
        ddepth=-1,
        ksize=(win, win),
        normalize=True,
    )

    ac = max(1.0, float(profile.critical_area_px))
    major_thresh = float(profile.major_ratio) * ac
    minor_thresh = float(profile.minor_ratio) * ac

    severity_map = np.zeros((h, w), dtype=np.uint8)
    severity_penalty_map = np.zeros((h, w), dtype=np.float32)
    critical_mask = np.zeros((h, w), dtype=np.uint8)
    major_mask = np.zeros((h, w), dtype=np.uint8)
    minor_dense_mask = np.zeros((h, w), dtype=np.uint8)

    counts: dict[str, int] = {lvl: 0 for lvl in SEVERITY_LEVELS}
    assessed: list[DefectSeverityInstance] = []

    strict_set = {c.strip().lower() for c in profile.strict_classes}

    for det in defects:
        dmask = (np.asarray(det.mask) > 0) & (sil_u8 > 0)
        area = int(np.count_nonzero(dmask))
        if area == 0:
            continue

        lbl = det.label.strip().lower()
        mean_conf = float(det.confidence)
        if variance_map is not None:
            v_slice = variance_map[dmask]
            mean_var = float(v_slice.mean()) if v_slice.size else 0.0
            max_var = float(v_slice.max()) if v_slice.size else 0.0
        else:
            mean_var = float(det.metadata.get("mean_variance", 0.0))
            max_var = float(det.metadata.get("max_variance", 0.0))

        b_dist = float(boundary_dist_map[dmask].min())
        loc_dens = float(local_density_map[dmask].mean())

        if area >= ac:
            tier_idx = 3  # critical
        elif area >= major_thresh:
            tier_idx = 2  # major
        elif area >= minor_thresh:
            tier_idx = 1  # minor
        else:
            tier_idx = 0  # acceptable

        # Escalate if local density exceeds profile tolerance or class is critical for grade.
        if loc_dens > float(profile.max_defect_density):
            tier_idx = min(3, tier_idx + 1)
        if lbl in strict_set and lbl == "hole":
            # Physical through-holes cannot be cut cleanly in strict grades; escalate at least to major/critical.
            tier_idx = max(tier_idx, 2 if profile.profile_key == "footwear_lining" else 3)
        elif lbl in strict_set and mean_conf >= 0.45:
            tier_idx = min(3, tier_idx + 1)

        sev_name = SEVERITY_LEVELS[tier_idx]
        counts[sev_name] += 1

        sev_code = SEVERITY_TO_CODE[sev_name]
        severity_map[dmask] = np.maximum(severity_map[dmask], sev_code)

        pen_weight = float(profile.severity_penalties.get(sev_name, 0.0))
        severity_penalty_map[dmask] = np.maximum(severity_penalty_map[dmask], pen_weight)

        if sev_name == "critical":
            critical_mask[dmask] = 1
        elif sev_name == "major":
            major_mask[dmask] = 1
        elif sev_name == "minor" and loc_dens > float(profile.max_defect_density):
            minor_dense_mask[dmask] = 1

        assessed.append(
            DefectSeverityInstance(
                defect_id=int(det.defect_id),
                label=det.label,
                severity=sev_name,
                area_px=area,
                mean_confidence=mean_conf,
                mean_variance=mean_var,
                max_variance=max_var,
                boundary_distance_px=b_dist,
                local_density=loc_dens,
                box_xyxy=det.box_xyxy,
                centroid_px=det.centroid_px,
                mask=dmask.astype(np.uint8),
            )
        )

    c_ring = max(0, int(profile.edge_clearance_px))
    crit_excl = _dilate_mask(critical_mask, c_ring)
    maj_excl = _dilate_mask(major_mask, max(0, c_ring // 2))
    hard_exclusion_mask = ((crit_excl > 0) | (maj_excl > 0) | (minor_dense_mask > 0)) & (sil_u8 > 0)

    usable_mask = (sil_u8 > 0) & (~hard_exclusion_mask)
    usable_area_px = int(np.count_nonzero(usable_mask))
    excluded_area_px = max(0, total_hide_px - usable_area_px)
    usable_pct = (100.0 * usable_area_px / total_hide_px) if total_hide_px > 0 else 0.0

    return SeverityAssessment(
        profile=profile,
        instances=assessed,
        severity_map=severity_map,
        severity_penalty_map=severity_penalty_map,
        hard_exclusion_mask=hard_exclusion_mask.astype(np.uint8),
        usable_mask=usable_mask.astype(np.uint8),
        total_hide_px=total_hide_px,
        excluded_area_px=excluded_area_px,
        usable_area_px=usable_area_px,
        usable_pct=float(usable_pct),
        severity_counts=counts,
    )
