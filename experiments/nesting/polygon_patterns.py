"""Non-rectangular polygon cutting templates and multi-angle nesting optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np

from experiments.core.schema import HideSegmentationResult

from .profiles import OrderGradeProfile
from .severity import SeverityAssessment, classify_defect_severity
from .uncertainty import MCDropoutResult


@dataclass(frozen=True)
class PolygonShapePreset:
    """Normalized [0, 1]^2 polygon template for a leather cutting die shape."""

    key: str
    label: str
    description: str
    symmetric_180: bool
    default_angle_step_deg: float
    norm_vertices: tuple[tuple[float, float], ...]


POLYGON_SHAPE_PRESETS: dict[str, PolygonShapePreset] = {
    "rectangle": PolygonShapePreset(
        key="rectangle",
        label="Rectangle (Standard Panel)",
        description="Axis-aligned rectangular cutting panel.",
        symmetric_180=True,
        default_angle_step_deg=90.0,
        norm_vertices=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    ),
    "shoe_vamp": PolygonShapePreset(
        key="shoe_vamp",
        label="Shoe Vamp (Curved Upper)",
        description="Asymmetric tapered footwear vamp with curved toe and throat cutout.",
        symmetric_180=False,
        default_angle_step_deg=30.0,
        norm_vertices=(
            (0.06, 0.50),
            (0.14, 0.24),
            (0.36, 0.10),
            (0.68, 0.06),
            (0.95, 0.16),
            (0.84, 0.36),
            (0.74, 0.50),
            (0.84, 0.64),
            (0.95, 0.84),
            (0.68, 0.94),
            (0.36, 0.90),
            (0.14, 0.76),
        ),
    ),
    "seat_bolster": PolygonShapePreset(
        key="seat_bolster",
        label="Seat Bolster (Tapered Wing)",
        description="Automotive seat side-bolster polygon with angled flare for interlocking.",
        symmetric_180=False,
        default_angle_step_deg=30.0,
        norm_vertices=(
            (0.08, 0.12),
            (0.74, 0.04),
            (0.98, 0.28),
            (0.88, 0.74),
            (0.56, 0.96),
            (0.16, 0.86),
            (0.02, 0.48),
        ),
    ),
    "l_gusset": PolygonShapePreset(
        key="l_gusset",
        label="L-Gusset (Interlocking Corner)",
        description="Non-convex L-shaped bag/upholstery gusset that interlocks across rotations.",
        symmetric_180=False,
        default_angle_step_deg=30.0,
        norm_vertices=(
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 0.42),
            (0.44, 0.42),
            (0.44, 1.0),
            (0.0, 1.0),
        ),
    ),
    "trapezoid": PolygonShapePreset(
        key="trapezoid",
        label="Trapezoid (Tapered Strap)",
        description="Tapered leather trim panel that packs tightly via 180-degree alternating flips.",
        symmetric_180=False,
        default_angle_step_deg=30.0,
        norm_vertices=(
            (0.16, 0.0),
            (0.84, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
        ),
    ),
    "hexagon": PolygonShapePreset(
        key="hexagon",
        label="Hexagon (Chamfered Patch)",
        description="Chamfered hexagonal leather piece for honeycomb-style packing.",
        symmetric_180=True,
        default_angle_step_deg=30.0,
        norm_vertices=(
            (0.24, 0.0),
            (0.76, 0.0),
            (1.0, 0.50),
            (0.76, 1.0),
            (0.24, 1.0),
            (0.0, 0.50),
        ),
    ),
}


def list_polygon_presets() -> list[dict[str, Any]]:
    """Return metadata for all built-in cutting pattern shapes."""
    return [
        {
            "key": p.key,
            "label": p.label,
            "description": p.description,
            "symmetric_180": p.symmetric_180,
            "default_angle_step_deg": p.default_angle_step_deg,
            "vertex_count": len(p.norm_vertices),
        }
        for p in POLYGON_SHAPE_PRESETS.values()
    ]


def multi_angles(
    step_deg: float = 30.0,
    *,
    symmetric_180: bool = False,
) -> tuple[float, ...]:
    """Generate unique candidate rotation angles in degrees for multi-angle nesting."""
    step = max(5.0, min(180.0, float(step_deg)))
    span = 180.0 if symmetric_180 else 360.0
    angles: list[float] = []
    cur = 0.0
    while cur < span - 1e-6:
        angles.append(round(cur, 3))
        cur += step
    return tuple(angles) if angles else (0.0,)


def _polygon_area(vertices_xy: np.ndarray) -> float:
    if len(vertices_xy) < 3:
        return 0.0
    x = vertices_xy[:, 0]
    y = vertices_xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def scale_normalized_polygon(
    norm_vertices: tuple[tuple[float, float], ...] | list[list[float]],
    width_px: int,
    height_px: int,
) -> tuple[tuple[float, float], ...]:
    """Scale normalized [0, 1]^2 polygon coordinates into pixel coordinates."""
    w = max(8.0, float(width_px))
    h = max(8.0, float(height_px))
    return tuple((round(float(vx) * w, 2), round(float(vy) * h, 2)) for vx, vy in norm_vertices)


@dataclass(frozen=True)
class RotatedPolygonMask:
    """Pre-rasterized polygon mask and local coordinates for one rotation angle."""

    angle_deg: float
    pw: int
    ph: int
    area_px: int
    mask_u8: np.ndarray
    mask_f32: np.ndarray
    local_polygon_xy: np.ndarray


def rotate_polygon_vertices(
    vertices_xy: np.ndarray | list[list[float]] | tuple[tuple[float, float], ...],
    angle_deg: float,
) -> tuple[np.ndarray, int, int]:
    """Rotate polygon vertices around their centroid and shift to a tight (0, 0) box."""
    pts = np.asarray(vertices_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        raise ValueError("Polygon requires at least 3 (x, y) vertices.")

    cx, cy = pts.mean(axis=0)
    rad = math.radians(float(angle_deg))
    ca, sa = math.cos(rad), math.sin(rad)
    rel = pts - np.array([cx, cy], dtype=np.float32)
    rot = np.empty_like(rel)
    rot[:, 0] = rel[:, 0] * ca - rel[:, 1] * sa
    rot[:, 1] = rel[:, 0] * sa + rel[:, 1] * ca

    min_xy = rot.min(axis=0)
    shifted = rot - min_xy
    max_xy = shifted.max(axis=0)
    pw = max(1, int(math.ceil(float(max_xy[0]))))
    ph = max(1, int(math.ceil(float(max_xy[1]))))
    return shifted, pw, ph


def rasterize_polygon_mask(
    vertices_xy: np.ndarray | list[list[float]] | tuple[tuple[float, float], ...],
    angle_deg: float,
) -> RotatedPolygonMask:
    """Rasterize a polygon at ``angle_deg`` into a tight binary mask."""
    shifted, pw, ph = rotate_polygon_vertices(vertices_xy, angle_deg)
    mask_u8 = np.zeros((ph, pw), dtype=np.uint8)
    poly_i32 = np.round(shifted).astype(np.int32)
    poly_i32[:, 0] = np.clip(poly_i32[:, 0], 0, max(0, pw - 1))
    poly_i32[:, 1] = np.clip(poly_i32[:, 1], 0, max(0, ph - 1))
    cv2.fillPoly(mask_u8, [poly_i32], 1)
    area_px = int(np.count_nonzero(mask_u8))
    if area_px == 0:
        mask_u8[:, :] = 1
        area_px = pw * ph

    return RotatedPolygonMask(
        angle_deg=float(angle_deg) % 360.0,
        pw=pw,
        ph=ph,
        area_px=area_px,
        mask_u8=mask_u8,
        mask_f32=mask_u8.astype(np.float32),
        local_polygon_xy=shifted,
    )


@dataclass(frozen=True)
class PolygonPattern:
    """Arbitrary 2D polygon cutting pattern with multi-angle rotation support."""

    name: str
    shape: str
    width_px: int
    height_px: int
    vertices_px: tuple[tuple[float, float], ...]
    angles_deg: tuple[float, ...]
    area_px: int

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
    ) -> PolygonPattern:
        """Build a polygon pattern from a named shape preset and bounding size."""
        key = str(shape or "rectangle").strip().lower()
        if key not in POLYGON_SHAPE_PRESETS:
            valid = ", ".join(POLYGON_SHAPE_PRESETS.keys())
            raise ValueError(f"Unknown pattern shape '{shape}'. Available: {valid}")
        preset = POLYGON_SHAPE_PRESETS[key]
        w = max(12, int(width_px))
        h = max(12, int(height_px))
        verts = scale_normalized_polygon(preset.norm_vertices, w, h)
        if angles_deg is None:
            step = preset.default_angle_step_deg if angle_step_deg is None else float(angle_step_deg)
            angles_deg = multi_angles(step, symmetric_180=preset.symmetric_180)
        area = max(1, int(round(_polygon_area(np.asarray(verts, dtype=np.float32)))))
        return cls(
            name=name or preset.label,
            shape=key,
            width_px=w,
            height_px=h,
            vertices_px=verts,
            angles_deg=tuple(float(a) for a in angles_deg),
            area_px=area,
        )

    @classmethod
    def from_hide_fraction(
        cls,
        hide: HideSegmentationResult,
        *,
        shape: str = "shoe_vamp",
        name: str | None = None,
        width_frac: float = 0.22,
        height_frac: float = 0.16,
        angles_deg: tuple[float, ...] | None = None,
        angle_step_deg: float | None = None,
    ) -> PolygonPattern:
        """Size a polygon pattern proportionally to the segmented hide bounding box."""
        sil = np.asarray(hide.silhouette_mask) > 0
        ys, xs = np.nonzero(sil)
        if ys.size == 0:
            bw, bh = 600, 500
        else:
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
        return cls.from_shape(
            shape,
            max(24, int(round(bw * width_frac))),
            max(24, int(round(bh * height_frac))),
            name=name,
            angles_deg=angles_deg,
            angle_step_deg=angle_step_deg,
        )

    @classmethod
    def from_mm(
        cls,
        shape: str,
        width_mm: float,
        height_mm: float,
        px_per_mm: float,
        *,
        name: str | None = None,
        angles_deg: tuple[float, ...] | None = None,
        angle_step_deg: float | None = None,
    ) -> PolygonPattern:
        """Create a polygon pattern sized from physical millimetre dimensions."""
        return cls.from_shape(
            shape,
            max(12, int(round(width_mm * px_per_mm))),
            max(12, int(round(height_mm * px_per_mm))),
            name=name,
            angles_deg=angles_deg,
            angle_step_deg=angle_step_deg,
        )

    @classmethod
    def from_vertices(
        cls,
        name: str,
        vertices_px: list[list[float]] | tuple[tuple[float, float], ...],
        *,
        angles_deg: tuple[float, ...] = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0),
        shape: str = "custom",
    ) -> PolygonPattern:
        """Create a custom polygon pattern directly from pixel vertices."""
        pts = np.asarray(vertices_px, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            raise ValueError("Custom polygon requires at least 3 (x, y) vertices.")
        shifted = pts - pts.min(axis=0)
        pw = max(12, int(math.ceil(float(shifted[:, 0].max()))))
        ph = max(12, int(math.ceil(float(shifted[:, 1].max()))))
        verts = tuple((round(float(x), 2), round(float(y), 2)) for x, y in shifted)
        area = max(1, int(round(_polygon_area(shifted))))
        return cls(
            name=name,
            shape=shape,
            width_px=pw,
            height_px=ph,
            vertices_px=verts,
            angles_deg=tuple(float(a) for a in angles_deg),
            area_px=area,
        )

    @classmethod
    def from_cutting_pattern(cls, pattern: Any) -> PolygonPattern:
        """Convert a :class:`CuttingPattern` into a :class:`PolygonPattern`."""
        custom_verts = getattr(pattern, "polygon_xy", None)
        shape = str(getattr(pattern, "shape", "rectangle") or "rectangle").strip().lower()
        angles = tuple(float(a) for a in getattr(pattern, "angles_deg", (0.0, 90.0)))
        if custom_verts:
            return cls.from_vertices(
                name=pattern.name,
                vertices_px=custom_verts,
                angles_deg=angles,
                shape=shape if shape != "rectangle" else "custom",
            )
        return cls.from_shape(
            shape,
            int(pattern.width_px),
            int(pattern.height_px),
            name=pattern.name,
            angles_deg=angles,
        )

    def to_cutting_pattern(self) -> Any:
        """Convert back to :class:`CuttingPattern` for unified serialization."""
        from .optimizer import CuttingPattern

        return CuttingPattern(
            name=self.name,
            width_px=int(self.width_px),
            height_px=int(self.height_px),
            angles_deg=self.angles_deg,
            shape=self.shape,
            polygon_xy=self.vertices_px,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape,
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
            "area_px": int(self.area_px),
            "angles_deg": [float(a) for a in self.angles_deg],
            "polygon_xy": [[float(x), float(y)] for x, y in self.vertices_px],
        }


def _polygon_interior_centroid(rot: RotatedPolygonMask, x1: int, y1: int) -> tuple[float, float]:
    """Compute a representative center inside the placed polygon."""
    pts = rot.local_polygon_xy
    cx_local = float(pts[:, 0].mean())
    cy_local = float(pts[:, 1].mean())
    return (x1 + cx_local, y1 + cy_local)


def evaluate_polygon_candidate(
    *,
    candidate_id: str,
    x1: int,
    y1: int,
    rot: RotatedPolygonMask,
    profile: OrderGradeProfile,
    severity: SeverityAssessment,
    variance_map: np.ndarray,
    hide_bbox: tuple[int, int, int, int],
    occupied_mask: np.ndarray | None = None,
    packing_weight: float = 0.35,
    region_note: str = "",
) -> Any:
    """Evaluate a rotated polygon placement against the 3-term IDF-B cost function."""
    from .optimizer import PlacementCandidate

    h, w = severity.severity_map.shape[:2]
    x2 = x1 + rot.pw
    y2 = y1 + rot.ph
    cx, cy = _polygon_interior_centroid(rot, x1, y1)
    poly = [[float(x1 + vx), float(y1 + vy)] for vx, vy in rot.local_polygon_xy]

    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or rot.pw <= 0 or rot.ph <= 0:
        return PlacementCandidate(
            candidate_id=candidate_id,
            center_xy=(cx, cy),
            angle_deg=float(rot.angle_deg),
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

    m = rot.mask_u8 > 0
    area = float(max(1, rot.area_px))

    sil_patch = severity.usable_mask[y1:y2, x1:x2]
    hard_excl_patch = severity.hard_exclusion_mask[y1:y2, x1:x2]
    in_hide = ((sil_patch > 0) | (hard_excl_patch > 0)) & m
    outside_px = int(rot.area_px - np.count_nonzero(in_hide))
    hard_excl_px = int(np.count_nonzero(hard_excl_patch & m))
    overlap_placed = (
        int(np.count_nonzero((occupied_mask[y1:y2, x1:x2] > 0) & m))
        if occupied_mask is not None
        else 0
    )

    sev_vals = severity.severity_penalty_map[y1:y2, x1:x2][m]
    var_vals = variance_map[y1:y2, x1:x2][m]

    tau = max(1e-6, float(profile.variance_tolerance))
    wu_vals = np.minimum(1.0, var_vals / tau)

    severity_cost = 100.0 * float(sev_vals.mean())
    uncertainty_cost = float(profile.uncertainty_weight) * 100.0 * float(wu_vals.mean())

    hx1, hy1, hx2, hy2 = hide_bbox
    hw_span = max(1.0, float(hx2 - hx1))
    hh_span = max(1.0, float(hy2 - hy1))
    packing_cost = float(packing_weight) * (
        0.5 * ((cx - hx1) / hw_span + (cy - hy1) / hh_span)
    )

    defect_px = int(np.count_nonzero((severity.severity_map[y1:y2, x1:x2] > 0) & m))
    mean_var = float(var_vals.mean())
    max_var = float(var_vals.max())
    sat_frac = float(np.count_nonzero(var_vals >= tau) / area)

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
        angle_deg=float(rot.angle_deg),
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


@dataclass
class _PrecomputedAngleGrid:
    rot: RotatedPolygonMask
    rot_ds_mask_f32: np.ndarray
    static_valid: np.ndarray
    static_cost: np.ndarray


class _PolygonSearchEngine:
    """Precomputed FFT-correlation multi-angle search engine for polygon nesting."""

    def __init__(
        self,
        poly_pattern: PolygonPattern,
        profile: OrderGradeProfile,
        severity: SeverityAssessment,
        variance_map: np.ndarray,
        hide_bbox: tuple[int, int, int, int],
        *,
        packing_weight: float = 0.35,
    ) -> None:
        self.pattern = poly_pattern
        self.profile = profile
        self.severity = severity
        self.variance_map = variance_map.astype(np.float32)
        self.hide_bbox = hide_bbox
        self.packing_weight = float(packing_weight)

        sil_u8 = ((severity.usable_mask > 0) | (severity.hard_exclusion_mask > 0)).astype(np.uint8)
        self.h, self.w = sil_u8.shape[:2]
        self.static_infeasible = (~(sil_u8 > 0)) | (severity.hard_exclusion_mask > 0)
        self.sev_map = severity.severity_penalty_map.astype(np.float32)
        tau = max(1e-6, float(profile.variance_tolerance))
        self.wu_map = np.minimum(1.0, self.variance_map / tau).astype(np.float32)

        # Deduplicate angles and pre-rasterize rotated polygon masks.
        self.rotations: list[RotatedPolygonMask] = []
        seen_angles: set[float] = set()
        for ang in poly_pattern.angles_deg:
            norm_ang = round(float(ang) % 360.0, 2)
            if norm_ang in seen_angles:
                continue
            seen_angles.add(norm_ang)
            rot = rasterize_polygon_mask(poly_pattern.vertices_px, norm_ang)
            if rot.pw <= self.w and rot.ph <= self.h:
                self.rotations.append(rot)

        max_dim = max(self.h, self.w)
        if max_dim <= 360 or not self.rotations:
            self.ds = 1
        else:
            min_side = min(min(r.pw, r.ph) for r in self.rotations)
            max_ds = max(1, min_side // 5)
            self.ds = min(max_ds, max(2, int(round(max_dim / 320.0))))

        if self.ds > 1:
            self.w_ds = max(8, self.w // self.ds)
            self.h_ds = max(8, self.h // self.ds)
            self.static_inf_ds = cv2.resize(
                self.static_infeasible.astype(np.float32),
                (self.w_ds, self.h_ds),
                interpolation=cv2.INTER_AREA,
            )
            self.sev_ds = cv2.resize(
                self.sev_map, (self.w_ds, self.h_ds), interpolation=cv2.INTER_AREA
            )
            self.wu_ds = cv2.resize(
                self.wu_map, (self.w_ds, self.h_ds), interpolation=cv2.INTER_AREA
            )
        else:
            self.w_ds, self.h_ds = self.w, self.h
            self.static_inf_ds = self.static_infeasible.astype(np.float32)
            self.sev_ds = self.sev_map
            self.wu_ds = self.wu_map

        hx1, hy1, hx2, hy2 = hide_bbox
        hw_span = max(1.0, float(hx2 - hx1))
        hh_span = max(1.0, float(hy2 - hy1))
        unc_w = float(profile.uncertainty_weight)

        self.angle_grids: list[_PrecomputedAngleGrid] = []
        for rot in self.rotations:
            if self.ds > 1:
                pw_ds = max(2, int(round(rot.pw / self.ds)))
                ph_ds = max(2, int(round(rot.ph / self.ds)))
                if pw_ds > self.w_ds or ph_ds > self.h_ds:
                    continue
                m_ds = (
                    cv2.resize(
                        rot.mask_f32, (pw_ds, ph_ds), interpolation=cv2.INTER_AREA
                    )
                    >= 0.25
                ).astype(np.float32)
                if m_ds.sum() < 1.0:
                    m_ds = np.ones((ph_ds, pw_ds), dtype=np.float32)
            else:
                pw_ds, ph_ds = rot.pw, rot.ph
                m_ds = rot.mask_f32

            area_ds = float(max(1.0, m_ds.sum()))
            inf_sum = cv2.matchTemplate(self.static_inf_ds, m_ds, cv2.TM_CCORR)
            sev_sum = cv2.matchTemplate(self.sev_ds, m_ds, cv2.TM_CCORR)
            wu_sum = cv2.matchTemplate(self.wu_ds, m_ds, cv2.TM_CCORR)

            gh, gw = inf_sum.shape[:2]
            ys_g = (np.arange(gh, dtype=np.float32) * self.ds) + rot.ph * 0.5
            xs_g = (np.arange(gw, dtype=np.float32) * self.ds) + rot.pw * 0.5
            pack_y = ((ys_g - hy1) / hh_span)[:, None]
            pack_x = ((xs_g - hx1) / hw_span)[None, :]
            pack_grid = self.packing_weight * 0.5 * (pack_x + pack_y)

            static_cost = (
                100.0 * (sev_sum / area_ds)
                + unc_w * 100.0 * (wu_sum / area_ds)
                + pack_grid
            )
            # Allow slight sub-cell margin at coarse scale; full-res check is exact.
            tol = 0.0 if self.ds == 1 else max(0.35, 0.03 * area_ds)
            static_valid = inf_sum <= tol
            if np.any(static_valid):
                self.angle_grids.append(
                    _PrecomputedAngleGrid(
                        rot=rot,
                        rot_ds_mask_f32=m_ds,
                        static_valid=static_valid,
                        static_cost=static_cost,
                    )
                )

    def _full_res_cost(
        self,
        bx: int,
        by: int,
        rot: RotatedPolygonMask,
        infeasible_full: np.ndarray,
    ) -> float:
        if bx < 0 or by < 0 or bx + rot.pw > self.w or by + rot.ph > self.h:
            return math.inf
        m = rot.mask_u8 > 0
        if np.any(infeasible_full[by : by + rot.ph, bx : bx + rot.pw] & rot.mask_u8):
            return math.inf
        sc = 100.0 * float(self.sev_map[by : by + rot.ph, bx : bx + rot.pw][m].mean())
        uc = (
            float(self.profile.uncertainty_weight)
            * 100.0
            * float(self.wu_map[by : by + rot.ph, bx : bx + rot.pw][m].mean())
        )
        cx, cy = _polygon_interior_centroid(rot, bx, by)
        hx1, hy1, hx2, hy2 = self.hide_bbox
        pc = self.packing_weight * 0.5 * (
            (cx - hx1) / max(1.0, float(hx2 - hx1))
            + (cy - hy1) / max(1.0, float(hy2 - hy1))
        )
        return sc + uc + pc

    def _refine_seed(
        self,
        sx: int,
        sy: int,
        rot: RotatedPolygonMask,
        infeasible_full: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, int, int, RotatedPolygonMask] | None:
        best_x = max(0, min(self.w - rot.pw, sx))
        best_y = max(0, min(self.h - rot.ph, sy))
        cur_cost = self._full_res_cost(best_x, best_y, rot, infeasible_full)

        # If coarse seed landed just inside an edge/obstacle, search local ring to snap clear.
        if not math.isfinite(cur_cost):
            snap_rad = max(4, self.ds * 2)
            step = max(1, snap_rad // 4)
            best_snap: tuple[float, int, int] | None = None
            for dy in range(-snap_rad, snap_rad + 1, step):
                for dx in range(-snap_rad, snap_rad + 1, step):
                    c = self._full_res_cost(best_x + dx, best_y + dy, rot, infeasible_full)
                    if math.isfinite(c) and (best_snap is None or c < best_snap[0]):
                        best_snap = (c, best_x + dx, best_y + dy)
            if best_snap is None:
                return None
            cur_cost, best_x, best_y = best_snap

        # Local simulated-annealing / hill-climb refinement at full resolution.
        init_rad = max(3, self.ds * 2)
        temp = 0.20
        for step in range(36):
            rad = max(1, init_rad // (1 + step // 12))
            nx = int(best_x + rng.integers(-rad, rad + 1))
            ny = int(best_y + rng.integers(-rad, rad + 1))
            nc = self._full_res_cost(nx, ny, rot, infeasible_full)
            if math.isfinite(nc) and (
                nc < cur_cost or rng.random() < math.exp((cur_cost - nc) / max(1e-4, temp))
            ):
                best_x, best_y, cur_cost = nx, ny, nc
            temp *= 0.92

        # Final 1-pixel deterministic cardinal polish to tuck tight into corners/edges.
        for dx, dy in ((-1, 0), (0, -1), (1, 0), (0, 1), (-2, 0), (0, -2)):
            nc = self._full_res_cost(best_x + dx, best_y + dy, rot, infeasible_full)
            if nc < cur_cost:
                best_x, best_y, cur_cost = best_x + dx, best_y + dy, nc

        return (cur_cost, best_x, best_y, rot)

    def search(
        self,
        *,
        occupied_mask: np.ndarray | None = None,
        top_k: int = 8,
        max_seeds: int = 18,
    ) -> list[Any]:
        """Find top-k lowest-cost feasible polygon placements across all angles."""
        if not self.angle_grids:
            return []

        has_occ = occupied_mask is not None and bool(np.any(occupied_mask))
        if has_occ and occupied_mask is not None:
            infeasible_full = self.static_infeasible | (occupied_mask > 0)
            if self.ds > 1:
                occ_ds = (
                    cv2.resize(
                        (occupied_mask > 0).astype(np.float32),
                        (self.w_ds, self.h_ds),
                        interpolation=cv2.INTER_AREA,
                    )
                    > 0.15
                ).astype(np.float32)
            else:
                occ_ds = (occupied_mask > 0).astype(np.float32)
        else:
            infeasible_full = self.static_infeasible
            occ_ds = None

        # Collect spatially diverse coarse seeds per angle.
        coarse_seeds: list[tuple[float, int, int, RotatedPolygonMask]] = []
        for grid in self.angle_grids:
            valid = grid.static_valid
            if occ_ds is not None:
                occ_sum = cv2.matchTemplate(occ_ds, grid.rot_ds_mask_f32, cv2.TM_CCORR)
                tol = 0.0 if self.ds == 1 else max(0.35, 0.02 * float(grid.rot_ds_mask_f32.sum()))
                valid = valid & (occ_sum <= tol)
            ys, xs = np.nonzero(valid)
            if ys.size == 0:
                continue

            costs = grid.static_cost[ys, xs]
            order = np.argsort(costs)
            bin_x = max(2, grid.rot_ds_mask_f32.shape[1] // 2)
            bin_y = max(2, grid.rot_ds_mask_f32.shape[0] // 2)
            seen_bins: set[tuple[int, int]] = set()
            picked = 0
            for idx in order:
                gx = int(xs[idx])
                gy = int(ys[idx])
                bkey = (gx // bin_x, gy // bin_y)
                if bkey in seen_bins:
                    continue
                seen_bins.add(bkey)
                coarse_seeds.append(
                    (float(costs[idx]), gx * self.ds, gy * self.ds, grid.rot)
                )
                picked += 1
                if picked >= 5:
                    break

        if not coarse_seeds:
            return []

        coarse_seeds.sort(key=lambda item: item[0])
        rng = np.random.default_rng(42)

        refined: list[tuple[float, int, int, RotatedPolygonMask]] = []
        for _, sx, sy, rot in coarse_seeds[:max_seeds]:
            res = self._refine_seed(sx, sy, rot, infeasible_full, rng)
            if res is not None:
                refined.append(res)

        # Fallback: if top coarse seeds all failed full-res snapping, probe remaining seeds.
        if not refined and len(coarse_seeds) > max_seeds:
            for _, sx, sy, rot in coarse_seeds[max_seeds : max_seeds * 3]:
                res = self._refine_seed(sx, sy, rot, infeasible_full, rng)
                if res is not None:
                    refined.append(res)
                    if len(refined) >= top_k:
                        break

        if not refined:
            return []

        refined.sort(key=lambda item: item[0])

        # Keep spatially diverse candidates for reporting.
        selected: list[tuple[float, int, int, RotatedPolygonMask]] = []
        seen_exact: set[tuple[int, int, float]] = set()
        for item in refined:
            _, rx, ry, rot = item
            ekey = (rx, ry, rot.angle_deg)
            if ekey in seen_exact:
                continue
            seen_exact.add(ekey)
            if len(selected) == 0:
                selected.append(item)
                continue
            too_close = any(
                abs(rx - sx) < rot.pw * 0.40 and abs(ry - sy) < rot.ph * 0.40
                for _, sx, sy, _ in selected
            )
            if not too_close or len(selected) < min(3, top_k):
                selected.append(item)
            if len(selected) >= top_k:
                break

        candidates = []
        for idx, (_, bx, by, rot) in enumerate(selected, start=1):
            candidates.append(
                evaluate_polygon_candidate(
                    candidate_id=f"P{idx}",
                    x1=bx,
                    y1=by,
                    rot=rot,
                    profile=self.profile,
                    severity=self.severity,
                    variance_map=self.variance_map,
                    hide_bbox=self.hide_bbox,
                    occupied_mask=occupied_mask,
                    packing_weight=self.packing_weight,
                )
            )
        candidates.sort(key=lambda c: c.total_cost)
        return candidates[:top_k]


def optimize_polygon_placement(
    hide: HideSegmentationResult,
    mc_result: MCDropoutResult,
    profile: OrderGradeProfile,
    pattern: Any,
    *,
    severity: SeverityAssessment | None = None,
    max_panels: int = 24,
    packing_weight: float = 0.35,
) -> Any:
    """Optimize placement and greedy multi-angle packing of a polygon cutting pattern."""
    from .optimizer import NestingPlan

    t0 = time.perf_counter()
    poly_pattern = (
        pattern
        if isinstance(pattern, PolygonPattern)
        else PolygonPattern.from_cutting_pattern(pattern)
    )
    cutting_pat = poly_pattern.to_cutting_pattern()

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
            pattern=cutting_pat,
            severity=severity,
            best_placement=None,
            packed_placements=[],
            evaluated_candidates=[],
            material_utilization_pct=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    hide_bbox = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
    engine = _PolygonSearchEngine(
        poly_pattern,
        profile,
        severity,
        mc_result.variance_map,
        hide_bbox,
        packing_weight=packing_weight,
    )

    candidates = engine.search(occupied_mask=None, top_k=8)
    best = candidates[0] if candidates else None

    rot_by_angle = {round(r.angle_deg, 2): r for r in engine.rotations}
    packed = []
    occupied = np.zeros(sil.shape[:2], dtype=np.uint8)

    for step in range(max_panels):
        step_cands = engine.search(occupied_mask=occupied, top_k=3)
        compliant_cands = [c for c in step_cands if c.compliant]
        if not compliant_cands:
            break
        chosen = compliant_cands[0]
        chosen.candidate_id = f"K{step + 1}"
        packed.append(chosen)

        bx1, by1, bx2, by2 = chosen.box_xyxy
        rot = rot_by_angle.get(round(float(chosen.angle_deg) % 360.0, 2))
        if rot is not None and (by2 - by1) == rot.ph and (bx2 - bx1) == rot.pw:
            occupied[by1:by2, bx1:bx2] |= rot.mask_u8
        else:
            pts = np.round(np.asarray(chosen.polygon_xy, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(occupied, [pts], 1)

    hide_area = max(1, int(np.count_nonzero(sil)))
    placed_area = int(np.count_nonzero(occupied))
    util_pct = min(100.0, 100.0 * placed_area / hide_area)

    return NestingPlan(
        profile=profile,
        pattern=cutting_pat,
        severity=severity,
        best_placement=best,
        packed_placements=packed,
        evaluated_candidates=candidates,
        material_utilization_pct=float(util_pct),
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def probe_peak_uncertainty_polygon(
    hide: HideSegmentationResult,
    mc_result: MCDropoutResult,
    permissive_profile: OrderGradeProfile,
    permissive_severity: SeverityAssessment,
    pattern: Any,
    hide_bbox: tuple[int, int, int, int],
    *,
    packing_weight: float = 0.35,
) -> Any | None:
    """Locate the highest-variance hide-interior placement for a polygon pattern."""
    poly_pattern = (
        pattern
        if isinstance(pattern, PolygonPattern)
        else PolygonPattern.from_cutting_pattern(pattern)
    )
    sil = np.asarray(hide.silhouette_mask) > 0
    h, w = sil.shape[:2]
    rot = rasterize_polygon_mask(poly_pattern.vertices_px, poly_pattern.angles_deg[0])
    if rot.pw > w or rot.ph > h or not np.any(mc_result.variance_map > 1e-5):
        return None

    ds = 1 if max(h, w) <= 360 else max(2, int(round(max(h, w) / 280.0)))
    if ds > 1:
        w_ds, h_ds = max(8, w // ds), max(8, h // ds)
        pw_ds, ph_ds = max(2, int(round(rot.pw / ds))), max(2, int(round(rot.ph / ds)))
        if pw_ds > w_ds or ph_ds > h_ds:
            return None
        out_ds = cv2.resize((~sil).astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA)
        var_ds = cv2.resize(mc_result.variance_map.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA)
        m_ds = (cv2.resize(rot.mask_f32, (pw_ds, ph_ds), interpolation=cv2.INTER_AREA) >= 0.25).astype(np.float32)
        if m_ds.sum() < 1.0:
            m_ds = np.ones((ph_ds, pw_ds), dtype=np.float32)
    else:
        out_ds = (~sil).astype(np.float32)
        var_ds = mc_result.variance_map.astype(np.float32)
        m_ds = rot.mask_f32

    out_sum = cv2.matchTemplate(out_ds, m_ds, cv2.TM_CCORR)
    var_sum = cv2.matchTemplate(var_ds, m_ds, cv2.TM_CCORR)
    tol = 0.0 if ds == 1 else max(0.35, 0.03 * float(m_ds.sum()))
    valid = (out_sum <= tol) & (var_sum > 0)
    if not np.any(valid):
        return None

    masked_var = np.where(valid, var_sum, -1.0)
    gy, gx = np.unravel_index(int(np.argmax(masked_var)), masked_var.shape)
    vx = max(0, min(w - rot.pw, int(gx * ds)))
    vy = max(0, min(h - rot.ph, int(gy * ds)))
    return evaluate_polygon_candidate(
        candidate_id="U1",
        x1=vx,
        y1=vy,
        rot=rot,
        profile=permissive_profile,
        severity=permissive_severity,
        variance_map=mc_result.variance_map,
        hide_bbox=hide_bbox,
        packing_weight=packing_weight,
        region_note="Peak-uncertainty probe inside hide",
    )
