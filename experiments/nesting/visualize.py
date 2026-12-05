"""4-panel visual comparison renderer for Step 1 uncertainty & order-keyed nesting."""

from __future__ import annotations

import cv2
import numpy as np

from experiments.core.schema import HideSegmentationResult

from .optimizer import NestingComparison, NestingPlan, PlacementCandidate
from .uncertainty import MCDropoutResult

_SEVERITY_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "critical": (239, 68, 68),
    "major": (249, 115, 22),
    "minor": (234, 179, 8),
    "acceptable": (56, 189, 248),
}


def _put_header(panel: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    h, w = panel.shape[:2]
    bar_h = max(48, int(round(h * 0.08)))
    bar = np.full((bar_h, w, 3), (18, 22, 30), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    s1 = max(0.50, min(0.95, w / 950.0))
    s2 = s1 * 0.72
    cv2.putText(bar, title, (12, int(bar_h * 0.46)), font, s1, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(bar, subtitle, (12, int(bar_h * 0.84)), font, s2, (186, 198, 214), 1, cv2.LINE_AA)
    return np.vstack([bar, panel])


def _draw_placement(
    canvas: np.ndarray,
    placement: PlacementCandidate,
    color: tuple[int, int, int],
    label: str,
    thickness: int,
) -> None:
    x1, y1, x2, y2 = placement.box_xyxy
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    canvas[:] = cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0.0)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.45, min(0.85, canvas.shape[1] / 1100.0))
    (tw, th), _ = cv2.getTextSize(label, font, fs, 2)
    tx = max(6, min(x1 + 6, canvas.shape[1] - tw - 10))
    ty = max(th + 8, min(y1 + th + 8, canvas.shape[0] - 8))
    cv2.rectangle(canvas, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 6), (15, 23, 42), -1)
    cv2.putText(canvas, label, (tx, ty), font, fs, color, 2, cv2.LINE_AA)


def _render_plan_panel(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
    plan: NestingPlan,
    title: str,
) -> np.ndarray:
    canvas = np.ascontiguousarray(image_rgb, dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    line_w = max(2, int(round(max(h, w) / 480.0)))

    sil = (np.asarray(hide.silhouette_mask) > 0).astype(np.uint8)
    outside = sil == 0
    if np.any(outside) and not bool(hide.is_full_frame):
        canvas[outside] = (canvas[outside].astype(np.float32) * 0.38).astype(np.uint8)
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, (34, 197, 94), line_w)

    # Tint exclusion ring lightly in crimson
    excl = plan.severity.hard_exclusion_mask > 0
    if np.any(excl):
        tint = canvas[excl].astype(np.float32) * 0.65 + np.array([220, 38, 38], dtype=np.float32) * 0.35
        canvas[excl] = np.clip(tint, 0, 255).astype(np.uint8)

    for inst in plan.severity.instances:
        col = _SEVERITY_COLORS_RGB.get(inst.severity, (255, 255, 255))
        imask = inst.mask > 0
        if np.any(imask):
            icnts, _ = cv2.findContours(imask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, icnts, -1, col, line_w)

    # Draw packed multi-panel placements subtly, then highlight best primary placement
    for p in plan.packed_placements[1:]:
        _draw_placement(canvas, p, (56, 189, 248), f"{p.candidate_id}", max(1, line_w - 1))

    if plan.best_placement is not None:
        bp = plan.best_placement
        _draw_placement(
            canvas,
            bp,
            (16, 185, 129) if bp.compliant else (245, 158, 11),
            f"BEST ({bp.total_cost:.2f})",
            line_w + 1,
        )

    best_str = (
        f"Best cost={plan.best_placement.total_cost:.2f} | Panels={len(plan.packed_placements)} ({plan.material_utilization_pct:.1f}%)"
        if plan.best_placement is not None
        else "No feasible placement"
    )
    subtitle = (
        f"{plan.profile.order_id} | tau={plan.profile.variance_tolerance:.4f} | "
        f"Usable={plan.severity.usable_pct:.1f}% | {best_str}"
    )
    return _put_header(canvas, title, subtitle)


def render_single_order_nesting(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
    plan: NestingPlan,
    *,
    title: str | None = None,
    max_width: int = 1600,
) -> np.ndarray:
    """Render a full-resolution single-order nesting layout panel."""
    panel = _render_plan_panel(
        image_rgb,
        hide,
        plan,
        title or f"{plan.profile.grade_name}",
    )
    if panel.shape[1] > max_width:
        scale = max_width / float(panel.shape[1])
        panel = cv2.resize(
            panel,
            (max_width, max(1, int(round(panel.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return panel


def render_nesting_comparison(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
    mc_result: MCDropoutResult,
    comparison: NestingComparison,
) -> np.ndarray:
    """Render a 2x2 grid: Defects, MC-Dropout Variance Map, Strict Order, Permissive Order."""
    h, w = image_rgb.shape[:2]
    line_w = max(2, int(round(max(h, w) / 480.0)))

    # Panel 1: Mean detections + hide boundary
    p1 = np.ascontiguousarray(image_rgb, dtype=np.uint8).copy()
    sil = (np.asarray(hide.silhouette_mask) > 0).astype(np.uint8)
    if np.any(sil == 0) and not bool(hide.is_full_frame):
        p1[sil == 0] = (p1[sil == 0].astype(np.float32) * 0.38).astype(np.uint8)
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p1, cnts, -1, (34, 197, 94), line_w)
    for d in mc_result.defects:
        dmask = (np.asarray(d.mask) > 0) & (sil > 0)
        if np.any(dmask):
            p1[dmask] = np.clip(
                p1[dmask].astype(np.float32) * 0.55 + np.array([255, 80, 80], dtype=np.float32) * 0.45,
                0,
                255,
            ).astype(np.uint8)
    p1 = _put_header(
        p1,
        "1. Defect Map (MC-Dropout Mean + Holes)",
        f"{len(mc_result.defects)} instances | N={mc_result.n_passes} passes (p={mc_result.dropout_p:.2f})",
    )

    # Panel 2: Per-pixel predictive variance heatmap
    vmap = mc_result.variance_map.astype(np.float32)
    vmax = max(1e-4, float(np.percentile(vmap[sil > 0], 99.5)) if np.any(sil > 0) else float(vmap.max()))
    vnorm = np.clip((vmap / max(vmax, 1e-4)) * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(vnorm, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    p2 = cv2.addWeighted(image_rgb, 0.42, heat_rgb, 0.58, 0.0)
    cv2.drawContours(p2, cnts, -1, (34, 197, 94), line_w)
    p2 = _put_header(
        p2,
        "2. MC-Dropout Predictive Variance Map",
        f"max var={float(vmap.max()):.4f} | OOD={mc_result.ood_warning} ({mc_result.ood_fraction*100:.1f}%)",
    )

    # Panel 3: Strict order placement
    p3 = _render_plan_panel(
        image_rgb,
        hide,
        comparison.strict_plan,
        f"3. Strict: {comparison.strict_plan.profile.grade_name}",
    )

    # Panel 4: Permissive order placement
    p4 = _render_plan_panel(
        image_rgb,
        hide,
        comparison.permissive_plan,
        f"4. Permissive: {comparison.permissive_plan.profile.grade_name}",
    )

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    grid = np.vstack([top, bot])

    # Cap output width if gigantic (e.g. 3000px * 2) so GUI/preview stays snappy
    max_w = 1800
    if grid.shape[1] > max_w:
        scale = max_w / float(grid.shape[1])
        grid = cv2.resize(
            grid,
            (max_w, max(1, int(round(grid.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return grid
