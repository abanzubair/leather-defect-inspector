"""Uncertainty-propagated cutting pattern placement optimizer (IDF-B § 13)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import cv2
import numpy as np

from experiments.core.schema import HideSegmentationResult

from .profiles import OrderGradeProfile, OrderProfileStore
from .severity import SeverityAssessment, classify_defect_severity
from .uncertainty import MCDropoutResult


@dataclass(frozen=True)
class CuttingPattern:
    """User-defined cutting pattern geometry (rectangle or arbitrary polygon)."""

    name: str
    width_px: int
    height_px: int
    angles_deg: tuple[float, ...] = (0.0, 90.0)
    shape: str = "rectangle"
    polygon_xy: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def from_shape(
        cls,
        shape: str,
        width_px: int,
        height_px: int,
        *,
        name: str | None = None,
        angles_deg: tuple[float, ...] | None = None,
        angle_step_deg: float | None = None,
    ) -> CuttingPattern:
        """Create a pattern from a built-in polygon shape preset."""
        from .polygon_patterns import PolygonPattern

        return PolygonPattern.from_shape(
            shape,
            width_px,
            height_px,
            name=name,
            angles_deg=angles_deg,
            angle_step_deg=angle_step_deg,
        ).to_cutting_pattern()

    @classmethod
    def from_mm(
        cls,
        name: str,
        width_mm: float,
        height_mm: float,
        px_per_mm: float,
        angles_deg: tuple[float, ...] | None = (0.0, 90.0),
        shape: str = "rectangle",
        angle_step_deg: float | None = None,
    ) -> CuttingPattern:
        """Create a pattern sized from physical millimetre dimensions."""
        w_px = max(12, int(round(width_mm * px_per_mm)))
        h_px = max(12, int(round(height_mm * px_per_mm)))
        if shape != "rectangle" or angle_step_deg is not None:
            return cls.from_shape(
                shape,
                w_px,
                h_px,
                name=name,
                angles_deg=angles_deg if angle_step_deg is None else None,
                angle_step_deg=angle_step_deg,
            )
        return cls(
            name=name,
            width_px=w_px,
            height_px=h_px,
            angles_deg=angles_deg or (0.0, 90.0),
        )

    @classmethod
    def from_hide_fraction(
        cls,
        hide: HideSegmentationResult,
        *,
        name: str = "Leather Panel",
        width_frac: float = 0.20,
        height_frac: float = 0.14,
        angles_deg: tuple[float, ...] | None = (0.0, 90.0),
        shape: str = "rectangle",
        angle_step_deg: float | None = None,
    ) -> CuttingPattern:
        """Size a default pattern proportionally to the segmented hide bounding box."""
        sil = np.asarray(hide.silhouette_mask) > 0
        ys, xs = np.nonzero(sil)
        if ys.size == 0:
            w_px, h_px = 120, 80
        else:
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            w_px = max(24, int(round(bw * width_frac)))
            h_px = max(24, int(round(bh * height_frac)))

        if shape != "rectangle" or angle_step_deg is not None:
            return cls.from_shape(
                shape,
                w_px,
                h_px,
                name=name,
                angles_deg=angles_deg if angle_step_deg is None else None,
                angle_step_deg=angle_step_deg,
            )
        return cls(
            name=name,
            width_px=w_px,
            height_px=h_px,
            angles_deg=angles_deg or (0.0, 90.0),
        )

    def to_dict(self) -> dict[str, Any]:
        area = int(self.width_px * self.height_px)
        if self.polygon_xy and len(self.polygon_xy) >= 3:
            pts = np.asarray(self.polygon_xy, dtype=np.float32)
            x, y = pts[:, 0], pts[:, 1]
            area = max(
                1,
                int(round(0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))),
            )
        out: dict[str, Any] = {
            "name": self.name,
            "shape": self.shape,
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
            "area_px": area,
            "angles_deg": [float(a) for a in self.angles_deg],
        }
        if self.polygon_xy is not None:
            out["polygon_xy"] = [[float(px), float(py)] for px, py in self.polygon_xy]
        return out


@dataclass
class PlacementCandidate:
    """Single evaluated candidate placement with full 3-term cost decomposition."""

    candidate_id: str
    center_xy: tuple[float, float]
    angle_deg: float
    box_xyxy: tuple[int, int, int, int]
    polygon_xy: list[list[float]]
    feasible: bool
    feasibility_cost: float
    severity_cost: float
    uncertainty_cost: float
    packing_cost: float
    total_cost: float
    quality_score: float
    compliant: bool
    mean_variance: float
    max_variance: float
    saturated_fraction: float
    defect_overlap_px: int
    region_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "center_xy": [round(float(self.center_xy[0]), 1), round(float(self.center_xy[1]), 1)],
            "angle_deg": float(self.angle_deg),
            "box_xyxy": [int(v) for v in self.box_xyxy],
            "polygon_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in self.polygon_xy],
            "feasible": bool(self.feasible),
            "feasibility_cost": (
                None if not math.isfinite(self.feasibility_cost) else round(self.feasibility_cost, 4)
            ),
            "severity_cost": round(float(self.severity_cost), 4),
            "uncertainty_cost": round(float(self.uncertainty_cost), 4),
            "packing_cost": round(float(self.packing_cost), 4),
            "total_cost": None if not math.isfinite(self.total_cost) else round(self.total_cost, 4),
            "quality_score": round(float(self.quality_score), 4),
            "compliant": bool(self.compliant),
            "mean_variance": round(float(self.mean_variance), 6),
            "max_variance": round(float(self.max_variance), 6),
            "saturated_fraction": round(float(self.saturated_fraction), 4),
            "defect_overlap_px": int(self.defect_overlap_px),
            "region_note": self.region_note,
        }


@dataclass
class NestingPlan:
    """Optimization outcome for one cutting pattern and one production order grade."""

    profile: OrderGradeProfile
    pattern: CuttingPattern
    severity: SeverityAssessment
    best_placement: PlacementCandidate | None
    packed_placements: list[PlacementCandidate]
    evaluated_candidates: list[PlacementCandidate]
    material_utilization_pct: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "pattern": self.pattern.to_dict(),
            "severity": self.severity.to_dict(),
            "best_placement": self.best_placement.to_dict() if self.best_placement else None,
            "packed_count": len(self.packed_placements),
            "packed_placements": [p.to_dict() for p in self.packed_placements],
            "evaluated_candidates": [c.to_dict() for c in self.evaluated_candidates],
            "material_utilization_pct": round(float(self.material_utilization_pct), 2),
            "latency_ms": round(float(self.latency_ms), 2),
        }


@dataclass
class NestingComparison:
    """Side-by-side comparison of two order profiles on an identical hide & variance map."""

    strict_plan: NestingPlan
    permissive_plan: NestingPlan
    shared_candidate_table: list[dict[str, Any]]
    center_shift_px: float
    panel_count_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strict_plan": self.strict_plan.to_dict(),
            "permissive_plan": self.permissive_plan.to_dict(),
            "shared_candidate_table": self.shared_candidate_table,
            "center_shift_px": round(float(self.center_shift_px), 2),
            "panel_count_delta": int(self.panel_count_delta),
        }


def _box_sum(integral: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    return float(
        integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    )


def _oriented_dims(pattern: CuttingPattern, angle_deg: float) -> tuple[int, int]:
    ang = abs(angle_deg) % 180.0
    if abs(ang - 90.0) < 1e-3:
        return int(pattern.height_px), int(pattern.width_px)
    return int(pattern.width_px), int(pattern.height_px)


def _rotated_rect_polygon(cx: float, cy: float, w: float, h: float, angle_deg: float) -> list[list[float]]:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = w * 0.5, h * 0.5
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    return [[cx + lx * ca - ly * sa, cy + lx * sa + ly * ca] for lx, ly in corners]


def evaluate_candidate(
    *,
    candidate_id: str,
    x1: int,
    y1: int,
    pw: int,
    ph: int,
    angle_deg: float,
    profile: OrderGradeProfile,
    severity: SeverityAssessment,
    variance_map: np.ndarray,
    hide_bbox: tuple[int, int, int, int],
    occupied_mask: np.ndarray | None = None,
    packing_weight: float = 0.35,
    region_note: str = "",
) -> PlacementCandidate:
    """Evaluate a single placement against the 3-term IDF-B cost function."""
    h, w = severity.severity_map.shape[:2]
    x2 = x1 + pw
    y2 = y1 + ph
    cx = x1 + pw * 0.5
    cy = y1 + ph * 0.5
    poly = _rotated_rect_polygon(cx, cy, float(pw), float(ph), 0.0)

    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or pw <= 0 or ph <= 0:
        return PlacementCandidate(
            candidate_id=candidate_id,
            center_xy=(cx, cy),
            angle_deg=angle_deg,
            box_xyxy=(x1, y1, x2, y2),
            polygon_xy=poly,
            feasible=False,
            feasibility_cost=math.inf,
            severity_cost=0.0,
            uncertainty_cost=0.0,
            packing_cost=0.0,
            total_cost=math.inf,
            quality_score=0.0,
            compliant=False,
            mean_variance=0.0,
            max_variance=0.0,
            saturated_fraction=0.0,
            defect_overlap_px=0,
            region_note=region_note or "Out of image bounds",
        )

    sil_patch = severity.usable_mask[y1:y2, x1:x2]
    # Check outer hide silhouette feasibility (outside hide = infeasible)
    # Using severity_map + hard_exclusion_mask + usable_mask:
    hard_excl_patch = severity.hard_exclusion_mask[y1:y2, x1:x2]
    # Hide silhouette is where either usable_mask or hard_exclusion_mask is > 0.
    in_hide = (sil_patch > 0) | (hard_excl_patch > 0)
    outside_px = int(pw * ph - np.count_nonzero(in_hide))
    hard_excl_px = int(np.count_nonzero(hard_excl_patch))
    overlap_placed = (
        int(np.count_nonzero(occupied_mask[y1:y2, x1:x2]))
        if occupied_mask is not None
        else 0
    )

    area = float(max(1, pw * ph))
    sev_patch = severity.severity_penalty_map[y1:y2, x1:x2]
    var_patch = variance_map[y1:y2, x1:x2]

    # Continuous bounded monotonically increasing uncertainty penalty: w_u = min(1, var / tau)
    tau = max(1e-6, float(profile.variance_tolerance))
    wu_patch = np.minimum(1.0, var_patch / tau)

    severity_cost = 100.0 * float(sev_patch.mean())
    uncertainty_cost = float(profile.uncertainty_weight) * 100.0 * float(wu_patch.mean())

    hx1, hy1, hx2, hy2 = hide_bbox
    hw_span = max(1.0, float(hx2 - hx1))
    hh_span = max(1.0, float(hy2 - hy1))
    packing_cost = float(packing_weight) * (
        0.5 * ((cx - hx1) / hw_span + (cy - hy1) / hh_span)
    )

    defect_px = int(np.count_nonzero(severity.severity_map[y1:y2, x1:x2] > 0))
    mean_var = float(var_patch.mean())
    max_var = float(var_patch.max())
    sat_frac = float(np.count_nonzero(var_patch >= tau) / area)

    feasible = (outside_px == 0) and (hard_excl_px == 0) and (overlap_placed == 0)
    feas_cost = 0.0 if feasible else math.inf
    total_cost = (severity_cost + uncertainty_cost + packing_cost) if feasible else math.inf
    quality_score = max(0.0, 1.0 - (severity_cost + uncertainty_cost) / 100.0) if feasible else 0.0
    compliant = bool(feasible and quality_score >= float(profile.min_quality_score))

    note = region_note
    if not note:
        if not feasible:
            if outside_px > 0:
                note = "Outside hide boundary"
            elif hard_excl_px > 0:
                note = "Violates critical/major clearance ring"
            else:
                note = "Overlaps placed panel"
        elif sat_frac > 0.01:
            note = "Overlaps high-uncertainty region (variance saturated)"
        elif mean_var > 1e-4:
            note = "Overlaps moderate-uncertainty region"
        elif defect_px > 0:
            note = "Overlaps minor/acceptable defect"
        else:
            note = "Clean hide region"

    return PlacementCandidate(
        candidate_id=candidate_id,
        center_xy=(cx, cy),
        angle_deg=float(angle_deg),
        box_xyxy=(x1, y1, x2, y2),
        polygon_xy=poly,
        feasible=feasible,
        feasibility_cost=feas_cost,
        severity_cost=severity_cost,
        uncertainty_cost=uncertainty_cost,
        packing_cost=packing_cost,
        total_cost=total_cost,
        quality_score=quality_score,
        compliant=compliant,
        mean_variance=mean_var,
        max_variance=max_var,
        saturated_fraction=sat_frac,
        defect_overlap_px=defect_px,
        region_note=note,
    )


def _search_candidates_integral(
    pattern: CuttingPattern,
    profile: OrderGradeProfile,
    severity: SeverityAssessment,
    variance_map: np.ndarray,
    hide_bbox: tuple[int, int, int, int],
    *,
    occupied_mask: np.ndarray | None = None,
    packing_weight: float = 0.35,
    stride_px: int | None = None,
    top_k: int = 8,
) -> list[PlacementCandidate]:
    """Fast integral-image scan + local refinement across candidate orientations."""
    sil_u8 = ((severity.usable_mask > 0) | (severity.hard_exclusion_mask > 0)).astype(np.uint8)
    h, w = sil_u8.shape[:2]

    infeasible = (~(sil_u8 > 0)) | (severity.hard_exclusion_mask > 0)
    if occupied_mask is not None:
        infeasible |= occupied_mask > 0

    tau = max(1e-6, float(profile.variance_tolerance))
    wu_map = np.minimum(1.0, variance_map.astype(np.float32) / tau)

    int_inf = cv2.integral(infeasible.astype(np.uint8))
    int_sev = cv2.integral(severity.severity_penalty_map.astype(np.float32))
    int_wu = cv2.integral(wu_map)

    hx1, hy1, hx2, hy2 = hide_bbox
    hw_span = max(1.0, float(hx2 - hx1))
    hh_span = max(1.0, float(hy2 - hy1))

    if stride_px is None:
        stride_px = max(4, min(pattern.width_px, pattern.height_px) // 10)

    raw_scored: list[tuple[float, int, int, int, int, float]] = []
    seen_dims: set[tuple[int, int]] = set()

    for angle in pattern.angles_deg:
        pw, ph = _oriented_dims(pattern, angle)
        if (pw, ph) in seen_dims or pw > w or ph > h:
            continue
        seen_dims.add((pw, ph))
        area = float(pw * ph)

        x_start = max(0, hx1)
        x_end = min(w - pw, hx2 - pw)
        y_start = max(0, hy1)
        y_end = min(h - ph, hy2 - ph)
        if x_end < x_start or y_end < y_start:
            continue

        for y1 in range(y_start, y_end + 1, stride_px):
            y2 = y1 + ph
            cy = y1 + ph * 0.5
            for x1 in range(x_start, x_end + 1, stride_px):
                x2 = x1 + pw
                if _box_sum(int_inf, x1, y1, x2, y2) > 0:
                    continue
                sev_c = 100.0 * (_box_sum(int_sev, x1, y1, x2, y2) / area)
                unc_c = float(profile.uncertainty_weight) * 100.0 * (_box_sum(int_wu, x1, y1, x2, y2) / area)
                cx = x1 + pw * 0.5
                pack_c = float(packing_weight) * (
                    0.5 * ((cx - hx1) / hw_span + (cy - hy1) / hh_span)
                )
                raw_scored.append((sev_c + unc_c + pack_c, x1, y1, pw, ph, angle))

    if not raw_scored:
        return []

    raw_scored.sort(key=lambda t: t[0])

    # Local simulated-annealing / hill-climb refinement around the best coarse seeds.
    refined_coords: list[tuple[int, int, int, int, float]] = []
    used_boxes: set[tuple[int, int, int, int]] = set()
    rng = np.random.default_rng(42)

    for _, sx, sy, pw, ph, angle in raw_scored[: min(6, len(raw_scored))]:
        best_x, best_y = sx, sy
        area = float(pw * ph)

        def _fast_cost(bx: int, by: int) -> float:
            if bx < 0 or by < 0 or bx + pw > w or by + ph > h:
                return math.inf
            if _box_sum(int_inf, bx, by, bx + pw, by + ph) > 0:
                return math.inf
            sc = 100.0 * (_box_sum(int_sev, bx, by, bx + pw, by + ph) / area)
            uc = float(profile.uncertainty_weight) * 100.0 * (_box_sum(int_wu, bx, by, bx + pw, by + ph) / area)
            pc = float(packing_weight) * (
                0.5 * (((bx + pw * 0.5) - hx1) / hw_span + ((by + ph * 0.5) - hy1) / hh_span)
            )
            return sc + uc + pc

        cur_cost = _fast_cost(best_x, best_y)
        temp = 0.25
        for step in range(40):
            rad = max(2, stride_px // (1 + step // 15))
            nx = int(best_x + rng.integers(-rad, rad + 1))
            ny = int(best_y + rng.integers(-rad, rad + 1))
            nc = _fast_cost(nx, ny)
            if math.isfinite(nc) and (
                nc < cur_cost or rng.random() < math.exp((cur_cost - nc) / max(1e-4, temp))
            ):
                best_x, best_y, cur_cost = nx, ny, nc
            temp *= 0.94

        key = (best_x, best_y, pw, ph)
        if key not in used_boxes:
            used_boxes.add(key)
            refined_coords.append((best_x, best_y, pw, ph, angle))

    # Also keep spatially diverse coarse candidates so the table displays non-redundant regions.
    for _, cx1, cy1, pw, ph, angle in raw_scored:
        if len(refined_coords) >= top_k * 2:
            break
        too_close = any(
            abs(cx1 - rx) < pw * 0.45 and abs(cy1 - ry) < ph * 0.45
            for rx, ry, _, _, _ in refined_coords
        )
        if not too_close:
            refined_coords.append((cx1, cy1, pw, ph, angle))

    candidates: list[PlacementCandidate] = []
    for idx, (bx1, by1, pw, ph, angle) in enumerate(refined_coords, start=1):
        cand = evaluate_candidate(
            candidate_id=f"P{idx}",
            x1=bx1,
            y1=by1,
            pw=pw,
            ph=ph,
            angle_deg=angle,
            profile=profile,
            severity=severity,
            variance_map=variance_map,
            hide_bbox=hide_bbox,
            occupied_mask=occupied_mask,
            packing_weight=packing_weight,
        )
        candidates.append(cand)

    candidates.sort(key=lambda c: c.total_cost)
    return candidates[:top_k]


def _uses_polygon_optimizer(pattern: Any) -> bool:
    """Return True when placement requires arbitrary polygon / non-orthogonal rotation."""
    if not isinstance(pattern, CuttingPattern):
        return True
    if pattern.shape != "rectangle" or pattern.polygon_xy is not None:
        return True
    return any(abs((float(a) % 90.0)) > 1e-3 and abs((float(a) % 90.0) - 90.0) > 1e-3 for a in pattern.angles_deg)


def optimize_pattern_placement(
    hide: HideSegmentationResult,
    mc_result: MCDropoutResult,
    profile: OrderGradeProfile,
    pattern: CuttingPattern | Any,
    *,
    severity: SeverityAssessment | None = None,
    max_panels: int = 24,
    packing_weight: float = 0.35,
    stride_px: int | None = None,
) -> NestingPlan:
    """Find the optimal single placement and greedy multi-panel yield for ``profile``."""
    if _uses_polygon_optimizer(pattern):
        from .polygon_patterns import optimize_polygon_placement

        return optimize_polygon_placement(
            hide,
            mc_result,
            profile,
            pattern,
            severity=severity,
            max_panels=max_panels,
            packing_weight=packing_weight,
        )

    t0 = time.perf_counter()
    if severity is None:
        severity = classify_defect_severity(
            mc_result.defects,
            hide,
            profile,
            variance_map=mc_result.variance_map,
        )

    sil = np.asarray(hide.silhouette_mask) > 0
    ys, xs = np.nonzero(sil)
    if ys.size == 0:
        return NestingPlan(
            profile=profile,
            pattern=pattern,
            severity=severity,
            best_placement=None,
            packed_placements=[],
            evaluated_candidates=[],
            material_utilization_pct=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    hide_bbox = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))

    candidates = _search_candidates_integral(
        pattern,
        profile,
        severity,
        mc_result.variance_map,
        hide_bbox,
        packing_weight=packing_weight,
        stride_px=stride_px,
        top_k=8,
    )
    best = candidates[0] if candidates else None

    # Greedy multi-panel packing respecting quality compliance & non-overlap.
    packed: list[PlacementCandidate] = []
    occupied = np.zeros(sil.shape[:2], dtype=np.uint8)
    for step in range(max_panels):
        step_cands = _search_candidates_integral(
            pattern,
            profile,
            severity,
            mc_result.variance_map,
            hide_bbox,
            occupied_mask=occupied,
            packing_weight=packing_weight,
            stride_px=stride_px,
            top_k=3,
        )
        compliant_cands = [c for c in step_cands if c.compliant]
        if not compliant_cands:
            break
        chosen = compliant_cands[0]
        chosen.candidate_id = f"K{step + 1}"
        packed.append(chosen)
        bx1, by1, bx2, by2 = chosen.box_xyxy
        occupied[by1:by2, bx1:bx2] = 1

    hide_area = max(1, int(np.count_nonzero(sil)))
    placed_area = sum(
        (p.box_xyxy[2] - p.box_xyxy[0]) * (p.box_xyxy[3] - p.box_xyxy[1]) for p in packed
    )
    util_pct = min(100.0, 100.0 * placed_area / hide_area)

    return NestingPlan(
        profile=profile,
        pattern=pattern,
        severity=severity,
        best_placement=best,
        packed_placements=packed,
        evaluated_candidates=candidates,
        material_utilization_pct=float(util_pct),
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def compare_orders_on_hide(
    hide: HideSegmentationResult,
    mc_result: MCDropoutResult,
    *,
    strict_order_id: str = "ORD-AUTO-001",
    permissive_order_id: str = "ORD-FOOT-004",
    pattern: CuttingPattern | None = None,
    profile_store: OrderProfileStore | None = None,
    packing_weight: float = 0.35,
) -> NestingComparison:
    """Compare two production order profiles on the exact same hide & variance map."""
    store = profile_store if profile_store is not None else OrderProfileStore()
    strict_profile = store.get(strict_order_id)
    permissive_profile = store.get(permissive_order_id)

    if pattern is None:
        pattern = CuttingPattern.from_hide_fraction(hide)

    strict_plan = optimize_pattern_placement(
        hide,
        mc_result,
        strict_profile,
        pattern,
        packing_weight=packing_weight,
    )
    permissive_plan = optimize_pattern_placement(
        hide,
        mc_result,
        permissive_profile,
        pattern,
        packing_weight=packing_weight,
    )

    sil = np.asarray(hide.silhouette_mask) > 0
    ys, xs = np.nonzero(sil)
    hide_bbox = (
        (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
        if ys.size > 0
        else (0, 0, sil.shape[1], sil.shape[0])
    )

    # Build a shared candidate comparison table covering:
    # 1) Permissive winner, 2) Strict winner, 3) Highest-variance feasible spot on hide,
    # and 4) Additional distinct candidates from both searches.
    seed_boxes: list[tuple[str, PlacementCandidate]] = []
    if permissive_plan.best_placement is not None:
        seed_boxes.append(("Permissive Best", permissive_plan.best_placement))
    if strict_plan.best_placement is not None:
        seed_boxes.append(("Strict Best", strict_plan.best_placement))

    # Also probe the highest-variance spot that still fits inside the hide silhouette
    # to make uncertain-region scoring directly inspectable even when clean space exists.
    use_poly = _uses_polygon_optimizer(pattern)
    if use_poly:
        from .polygon_patterns import (
            PolygonPattern,
            evaluate_polygon_candidate,
            probe_peak_uncertainty_polygon,
            rasterize_polygon_mask,
        )

        probe = probe_peak_uncertainty_polygon(
            hide,
            mc_result,
            permissive_profile,
            permissive_plan.severity,
            pattern,
            hide_bbox,
            packing_weight=packing_weight,
        )
        if probe is not None:
            seed_boxes.append(("Uncertain Probe", probe))
    else:
        pw, ph = _oriented_dims(pattern, pattern.angles_deg[0])
        h, w = sil.shape[:2]
        if pw <= w and ph <= h and np.any(mc_result.variance_map > 1e-5):
            int_out = cv2.integral((~sil).astype(np.uint8))
            int_var = cv2.integral(mc_result.variance_map.astype(np.float32))
            stride = max(6, min(pw, ph) // 8)
            best_var = -1.0
            best_vbox: tuple[int, int] | None = None
            for y1 in range(max(0, hide_bbox[1]), min(h - ph, hide_bbox[3] - ph) + 1, stride):
                for x1 in range(max(0, hide_bbox[0]), min(w - pw, hide_bbox[2] - pw) + 1, stride):
                    if _box_sum(int_out, x1, y1, x1 + pw, y1 + ph) > 0:
                        continue
                    v_sum = _box_sum(int_var, x1, y1, x1 + pw, y1 + ph)
                    if v_sum > best_var:
                        best_var = v_sum
                        best_vbox = (x1, y1)
            if best_vbox is not None and best_var > 0:
                vx, vy = best_vbox
                probe = evaluate_candidate(
                    candidate_id="U1",
                    x1=vx,
                    y1=vy,
                    pw=pw,
                    ph=ph,
                    angle_deg=pattern.angles_deg[0],
                    profile=permissive_profile,
                    severity=permissive_plan.severity,
                    variance_map=mc_result.variance_map,
                    hide_bbox=hide_bbox,
                    packing_weight=packing_weight,
                    region_note="Peak-uncertainty probe inside hide",
                )
                seed_boxes.append(("Uncertain Probe", probe))

    for idx, c in enumerate(strict_plan.evaluated_candidates[:3] + permissive_plan.evaluated_candidates[:3]):
        seed_boxes.append((f"Alt {idx + 1}", c))

    unique_boxes: list[tuple[str, PlacementCandidate]] = []
    for tag, cand in seed_boxes:
        bx1, by1, bx2, by2 = cand.box_xyxy
        duplicate = any(
            abs(bx1 - u.box_xyxy[0]) < 12
            and abs(by1 - u.box_xyxy[1]) < 12
            and (bx2 - bx1) == (u.box_xyxy[2] - u.box_xyxy[0])
            and abs(float(cand.angle_deg) - float(u.angle_deg)) < 5.0
            for _, u in unique_boxes
        )
        if not duplicate:
            unique_boxes.append((tag, cand))

    shared_table: list[dict[str, Any]] = []
    poly_pat_obj = PolygonPattern.from_cutting_pattern(pattern) if use_poly else None
    rot_cache: dict[float, Any] = {}
    for idx, (tag, cand) in enumerate(unique_boxes[:8], start=1):
        bx1, by1, bx2, by2 = cand.box_xyxy
        cw, ch = bx2 - bx1, by2 - by1
        note_arg = cand.region_note if tag == "Uncertain Probe" else ""
        if use_poly and poly_pat_obj is not None:
            ang_key = round(float(cand.angle_deg) % 360.0, 2)
            if ang_key not in rot_cache:
                rot_cache[ang_key] = rasterize_polygon_mask(poly_pat_obj.vertices_px, ang_key)
            rot = rot_cache[ang_key]
            s_eval = evaluate_polygon_candidate(
                candidate_id=f"C{idx}",
                x1=bx1,
                y1=by1,
                rot=rot,
                profile=strict_profile,
                severity=strict_plan.severity,
                variance_map=mc_result.variance_map,
                hide_bbox=hide_bbox,
                packing_weight=packing_weight,
                region_note=note_arg,
            )
            p_eval = evaluate_polygon_candidate(
                candidate_id=f"C{idx}",
                x1=bx1,
                y1=by1,
                rot=rot,
                profile=permissive_profile,
                severity=permissive_plan.severity,
                variance_map=mc_result.variance_map,
                hide_bbox=hide_bbox,
                packing_weight=packing_weight,
                region_note=note_arg,
            )
        else:
            s_eval = evaluate_candidate(
                candidate_id=f"C{idx}",
                x1=bx1,
                y1=by1,
                pw=cw,
                ph=ch,
                angle_deg=cand.angle_deg,
                profile=strict_profile,
                severity=strict_plan.severity,
                variance_map=mc_result.variance_map,
                hide_bbox=hide_bbox,
                packing_weight=packing_weight,
                region_note=note_arg,
            )
            p_eval = evaluate_candidate(
                candidate_id=f"C{idx}",
                x1=bx1,
                y1=by1,
                pw=cw,
                ph=ch,
                angle_deg=cand.angle_deg,
                profile=permissive_profile,
                severity=permissive_plan.severity,
                variance_map=mc_result.variance_map,
                hide_bbox=hide_bbox,
                packing_weight=packing_weight,
                region_note=note_arg,
            )
        shared_table.append(
            {
                "candidate_id": f"C{idx}",
                "label": tag,
                "box_xyxy": [bx1, by1, bx2, by2],
                "angle_deg": float(cand.angle_deg),
                "mean_variance": round(float(s_eval.mean_variance), 6),
                "strict": s_eval.to_dict(),
                "permissive": p_eval.to_dict(),
            }
        )

    shift_px = 0.0
    if strict_plan.best_placement and permissive_plan.best_placement:
        scx, scy = strict_plan.best_placement.center_xy
        pcx, pcy = permissive_plan.best_placement.center_xy
        shift_px = math.hypot(scx - pcx, scy - pcy)

    delta_panels = len(permissive_plan.packed_placements) - len(strict_plan.packed_placements)

    return NestingComparison(
        strict_plan=strict_plan,
        permissive_plan=permissive_plan,
        shared_candidate_table=shared_table,
        center_shift_px=float(shift_px),
        panel_count_delta=int(delta_panels),
    )
