"""Layer-0 topological and appearance-validated through-hole detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from experiments.core.schema import DefectProposal, HideSegmentationResult
from experiments.stages.layer0_hide._classical_mask import fill_outer_contour


def _ellipse_kernel(diameter_px: float) -> np.ndarray:
    size = max(3, int(diameter_px) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _lab_dist(c1: np.ndarray, c2: np.ndarray) -> float:
    d = c1 - c2
    return float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))


def _interior_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Return an interior point (via distance transform) inside ``mask``."""
    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return 0.0, 0.0
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(px), float(py)


@dataclass
class _HoleCandidate:
    area: int
    box: tuple[int, int, int, int]  # x, y, w, h
    mask: np.ndarray
    score: float
    circularity: float
    aspect_ratio: float
    solidity: float
    centroid: tuple[float, float]
    from_topology: bool
    delta_ring_lab: float
    edge_ratio: float


def _component_geometry(comp_crop: np.ndarray, area: int) -> tuple[float, float, float]:
    """Return (circularity, aspect_ratio, solidity) for a binary component crop."""
    cnts, _ = cv2.findContours(comp_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 1.0, 0.0
    cnt = max(cnts, key=cv2.contourArea)
    perim = float(cv2.arcLength(cnt, True))
    circularity = float(4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0

    rect = cv2.minAreaRect(cnt)
    rw, rh = rect[1]
    aspect_ratio = float(max(rw, rh) / max(1.0, min(rw, rh)))

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(1.0, hull_area))
    return circularity, aspect_ratio, solidity


def _validate_candidate(
    comp_full: np.ndarray,
    box: tuple[int, int, int, int],
    area: int,
    *,
    from_topology: bool,
    lab: np.ndarray,
    grad: np.ndarray,
    silhouette: np.ndarray,
    topo_union: np.ndarray,
    hide_size: int,
    leather_lab: np.ndarray,
    bg_quantiles: np.ndarray | None,
    bg_med: np.ndarray | None,
    is_full_frame: bool,
) -> _HoleCandidate | None:
    """Validate whether a candidate component is a genuine through-hole."""
    x, y, w, h = box
    img_h, img_w = silhouette.shape[:2]

    pad = max(12, int(0.025 * hide_size))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_w, x + w + pad)
    y1 = min(img_h, y + h + pad)

    comp_patch = (comp_full[y0:y1, x0:x1] > 0).astype(np.uint8)
    comp_tight = comp_full[y : y + h, x : x + w]
    circularity, aspect_ratio, solidity = _component_geometry(comp_tight, area)

    ring_outer = cv2.dilate(comp_patch, _ellipse_kernel(max(9, int(0.022 * hide_size))))
    ring_inner = cv2.dilate(comp_patch, np.ones((5, 5), dtype=np.uint8))
    sil_patch = silhouette[y0:y1, x0:x1] > 0
    topo_patch = topo_union[y0:y1, x0:x1] > 0
    ring_mask = (ring_outer > 0) & (ring_inner == 0) & sil_patch & (~topo_patch)

    lab_patch = lab[y0:y1, x0:x1]
    grad_patch = grad[y0:y1, x0:x1]

    comp_pixels = lab_patch[comp_patch > 0]
    if comp_pixels.size == 0:
        return None
    comp_lab = np.median(comp_pixels, axis=0)

    if int(ring_mask.sum()) >= 15:
        ring_lab = np.median(lab_patch[ring_mask], axis=0)
        ring_grad_med = float(np.median(grad_patch[ring_mask]))
    else:
        ring_lab = leather_lab
        ring_grad_med = float(np.median(grad_patch[sil_patch])) if sil_patch.any() else 5.0

    delta_ring_lab = _lab_dist(comp_lab, ring_lab)
    delta_ring_l = float(comp_lab[0] - ring_lab[0])

    rim_mask = (
        (cv2.dilate(comp_patch, np.ones((3, 3), dtype=np.uint8)) > 0)
        & (cv2.erode(comp_patch, np.ones((3, 3), dtype=np.uint8)) == 0)
    )
    rim_grad_p75 = (
        float(np.percentile(grad_patch[rim_mask], 75)) if rim_mask.any() else 0.0
    )
    edge_ratio = rim_grad_p75 / max(3.0, ring_grad_med)

    if bg_quantiles is not None and bg_med is not None and not is_full_frame:
        dists_bg = [
            float(np.sqrt(0.5 * (comp_lab[0] - q[0]) ** 2 + (comp_lab[1] - q[1]) ** 2 + (comp_lab[2] - q[2]) ** 2))
            for q in bg_quantiles
        ]
        dist_bg = min(dists_bg)

        # Reject shallow texture variance / soft lighting sheen (e.g. test4.png, buckle shadows).
        min_delta_ring = 16.0 if from_topology else 18.0
        if delta_ring_lab < min_delta_ring:
            return None

        if rim_grad_p75 < 10.0 or edge_ratio < (1.15 if from_topology else 1.45):
            return None

        # Appearance-discovered holes must be compact and non-watermark/non-hardware.
        if not from_topology:
            if hide_size >= 1000 and area < 120:
                return None
            if solidity < 0.52 or aspect_ratio > 2.6 or circularity < 0.35:
                return None
            # Reject top/bottom camera HUD or watermark text overlays.
            if (y + h > 0.90 * img_h or y < 0.07 * img_h) and (
                area < 1200 or edge_ratio > 20.0 or aspect_ratio > 2.0
            ):
                return None
            # Reject metallic snaps/rivets/zippers (bright specular ring + dark center stud).
            comp_l_std = float(np.std(comp_pixels[:, 0]))
            comp_l_p90 = float(np.percentile(comp_pixels[:, 0], 90))
            if comp_l_std > 11.0 and comp_l_p90 > 69.0:
                return None

        # Reject subtle bright glare on dark leather when background is much brighter.
        if bg_med[0] > ring_lab[0] + 12.0 and comp_lab[0] > ring_lab[0]:
            expected_jump = 0.25 if from_topology else 0.35
            if comp_lab[0] < ring_lab[0] + expected_jump * (bg_med[0] - ring_lab[0]):
                return None

        # Require candidate to either match background appearance OR show strong cutout contrast.
        if dist_bg > delta_ring_lab * 1.25 and delta_ring_lab < 22.0:
            return None

        bg_match_bonus = max(0.0, 1.0 - dist_bg / 40.0)
        contrast_bonus = min(1.0, delta_ring_lab / 45.0)
        score = 0.45 + 0.20 * float(from_topology) + 0.20 * contrast_bonus + 0.15 * bg_match_bonus
    else:
        # Full-frame hide: only accept crisp, compact deep cavities (or bright backlit holes),
        # rejecting elongated cuts and smooth fold shadows.
        if area < 180 or aspect_ratio > 2.6 or solidity < 0.58:
            return None
        is_deep_dark = comp_lab[0] < 8.5 and delta_ring_l <= -18.0
        is_bright_backlit = comp_lab[0] > 90.0 and delta_ring_l >= 25.0
        if not (is_deep_dark or is_bright_backlit):
            return None
        if rim_grad_p75 < 30.0 or edge_ratio < 1.30:
            return None
        score = min(0.95, 0.58 + 0.008 * abs(delta_ring_l) + 0.05 * min(edge_ratio, 3.0))

    cx, cy = _interior_centroid(comp_tight)
    return _HoleCandidate(
        area=area,
        box=box,
        mask=comp_full,
        score=float(np.clip(score, 0.0, 0.98)),
        circularity=circularity,
        aspect_ratio=aspect_ratio,
        solidity=solidity,
        centroid=(float(x + cx), float(y + cy)),
        from_topology=from_topology,
        delta_ring_lab=delta_ring_lab,
        edge_ratio=edge_ratio,
    )


def _filter_decorative_candidates(
    candidates: list[_HoleCandidate],
    silhouette: np.ndarray,
    edge_clear_px: int,
) -> list[_HoleCandidate]:
    """Filter regular belt buckle holes and border stitch-hole rows."""
    if not candidates:
        return candidates

    remove_indices: set[int] = set()

    # Compactness check tolerating jagged SAM2 cutout boundaries (circ >= 0.30).
    compact_idxs = [
        idx
        for idx, c in enumerate(candidates)
        if c.circularity >= 0.30 and c.aspect_ratio <= 2.4 and c.solidity >= 0.50
    ]

    # 1. Detect linear belt/strap buckle hole patterns (3+ collinear regularly-spaced holes).
    if len(compact_idxs) >= 3:
        pts = np.array([candidates[i].centroid for i in compact_idxs], dtype=np.float32)
        areas = np.array([candidates[i].area for i in compact_idxs], dtype=np.float32)
        if areas.max() / max(1.0, areas.min()) <= 12.0:
            mean_pt = pts.mean(axis=0)
            _, _, vt = np.linalg.svd(pts - mean_pt)
            axis = vt[0]
            perp = np.array([-axis[1], axis[0]])
            residuals = np.abs((pts - mean_pt) @ perp)
            med_diam = float(np.sqrt(4.0 * np.median(areas) / np.pi))
            if float(residuals.max()) <= max(12.0, 0.75 * med_diam):
                proj = np.sort((pts - mean_pt) @ axis)
                gaps = np.diff(proj)
                if len(gaps) >= 2 and float(gaps.mean()) > 0:
                    cv_gap = float(gaps.std() / gaps.mean())
                    if cv_gap <= 0.45:
                        remove_indices.update(compact_idxs)

    # 2. Detect buckle holes centered along an elongated narrow strap/belt.
    if len(compact_idxs) >= 1:
        sil_cnts, _ = cv2.findContours(
            silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if sil_cnts:
            main_cnt = max(sil_cnts, key=cv2.contourArea)
            rect = cv2.minAreaRect(main_cnt)
            rw, rh = rect[1]
            strap_ar = max(rw, rh) / max(1.0, min(rw, rh))
            strap_w = min(rw, rh)
            strap_area = float(max(1, int(silhouette.sum())))
            if strap_ar >= 2.0 and strap_w > 0:
                center = np.array(rect[0], dtype=np.float32)
                angle_rad = np.deg2rad(rect[2])
                if rw >= rh:
                    major = np.array([np.cos(angle_rad), np.sin(angle_rad)])
                else:
                    major = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
                minor = np.array([-major[1], major[0]])
                aligned = [
                    i
                    for i in compact_idxs
                    if abs(float((np.array(candidates[i].centroid) - center) @ minor))
                    <= 0.25 * strap_w
                ]
                if len(aligned) >= 2:
                    aligned_areas = [candidates[i].area for i in aligned]
                    if max(aligned_areas) / max(1.0, min(aligned_areas)) <= 12.0:
                        remove_indices.update(aligned)
                elif len(aligned) == 1 and strap_ar >= 2.5:
                    c_idx = aligned[0]
                    c = candidates[c_idx]
                    if c.circularity >= 0.75 and c.area < 0.015 * strap_area:
                        remove_indices.add(c_idx)

    # 3. Detect tiny edge-hugging stitch hole lines.
    sil_area = float(max(1, int(silhouette.sum())))
    stitch_band = silhouette & (~(cv2.erode(silhouette, _ellipse_kernel(max(5, 6 * edge_clear_px))) > 0))
    tiny_edge_idxs = []
    for idx, c in enumerate(candidates):
        if c.area < 0.0012 * sil_area and c.circularity >= 0.45:
            cx, cy = int(round(c.centroid[0])), int(round(c.centroid[1]))
            if 0 <= cy < stitch_band.shape[0] and 0 <= cx < stitch_band.shape[1]:
                if stitch_band[cy, cx]:
                    tiny_edge_idxs.append(idx)
    if len(tiny_edge_idxs) >= 4:
        remove_indices.update(tiny_edge_idxs)

    return [c for idx, c in enumerate(candidates) if idx not in remove_indices]


def detect_topological_holes(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
    *,
    min_area_px: int | None = None,
    edge_clear_px: int | None = None,
    max_area_frac: float = 0.20,
    max_holes: int = 30,
    filter_decorative_holes: bool = True,
    allow_edge_notches: bool = False,
    enable_appearance_search: bool = True,
    enable_full_frame_cavity: bool = True,
) -> list[DefectProposal]:
    """Detect genuine through-holes inside a Layer-0 hide mask.

    Combines topological interior cutouts (``silhouette_mask - hide_mask``) with
    appearance-validated backing / deep-cavity search while rejecting shallow
    specular glare, texture noise, edge notches, and decorative belt/stitch holes.
    """
    rgb = np.asarray(image_rgb, dtype=np.uint8)
    img_h, img_w = rgb.shape[:2]

    hide_mask = (np.asarray(hide.hide_mask) > 0).astype(np.uint8)
    silhouette = (fill_outer_contour(hide.silhouette_mask) > 0).astype(np.uint8)
    if silhouette.sum() == 0:
        return []

    ys, xs = np.where(silhouette)
    hide_size = max(int(xs.max() - xs.min()), int(ys.max() - ys.min()), 1)

    if min_area_px is None:
        min_area_px = max(24, int(np.pi / 4.0 * (0.004 * hide_size) ** 2))
    if edge_clear_px is None:
        edge_clear_px = max(4, int(0.015 * hide_size))

    if hide.is_full_frame:
        margin = max(4, int(0.01 * min(img_h, img_w)))
        safe_interior = np.zeros((img_h, img_w), dtype=bool)
        safe_interior[margin : img_h - margin, margin : img_w - margin] = True
    else:
        safe_interior = (
            cv2.erode(silhouette, _ellipse_kernel(2 * edge_clear_px + 1)) > 0
        )

    if not safe_interior.any():
        return []

    blurred = cv2.GaussianBlur(rgb, (3, 3), 0)
    lab = cv2.cvtColor(blurred.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )

    inner_mask = cv2.erode(silhouette, _ellipse_kernel(0.03 * hide_size)) > 0
    if int(inner_mask.sum()) < 100:
        inner_mask = silhouette > 0
    leather_lab = np.median(lab[inner_mask], axis=0).astype(np.float32)

    bg_quantiles: np.ndarray | None = None
    bg_med: np.ndarray | None = None
    if not hide.is_full_frame:
        outside_mask = (
            cv2.dilate(silhouette, _ellipse_kernel(max(5, 0.02 * hide_size))) == 0
        )
        if int(outside_mask.sum()) >= 500:
            bg_all = lab[outside_mask]
            if len(bg_all) > 4096:
                step = max(1, len(bg_all) // 4096)
                bg_all = bg_all[::step]
            bg_med = np.median(bg_all, axis=0).astype(np.float32)
            # Sample 5 luminance-sorted quantiles to handle mottled/wrinkled sheets.
            order = np.argsort(bg_all[:, 0])
            q_idxs = np.linspace(0, len(order) - 1, num=5, dtype=int)
            bg_quantiles = bg_all[order[q_idxs]].astype(np.float32)

    max_area_px = max_area_frac * float(silhouette.sum())
    outside_ring = (~safe_interior).astype(np.uint8)
    pad_kernel = np.ones((3, 3), dtype=np.uint8)

    topo_raw = ((silhouette > 0) & (hide_mask == 0)).astype(np.uint8)
    if hide.hole_candidates_mask is not None:
        topo_raw |= (np.asarray(hide.hole_candidates_mask) > 0).astype(np.uint8)
    topo_union = topo_raw.copy()

    def _collect_from_mask(
        binary_mask: np.ndarray,
        from_topology: bool,
        occupied: np.ndarray,
    ) -> list[_HoleCandidate]:
        masked = (binary_mask & safe_interior & (~occupied)).astype(np.uint8)
        n_lbl, comp_map, stats, _ = cv2.connectedComponentsWithStats(masked, connectivity=8)
        found: list[_HoleCandidate] = []
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_crop = (comp_map[y : y + h, x : x + w] == lbl).astype(np.uint8)
            if not allow_edge_notches:
                touching = cv2.dilate(np.pad(comp_crop, 1), pad_kernel)[1:-1, 1:-1]
                if (touching & outside_ring[y : y + h, x : x + w]).any():
                    continue
            comp_full = (comp_map == lbl).astype(np.uint8)
            cand = _validate_candidate(
                comp_full,
                (x, y, w, h),
                area,
                from_topology=from_topology,
                lab=lab,
                grad=grad,
                silhouette=silhouette,
                topo_union=topo_union,
                hide_size=hide_size,
                leather_lab=leather_lab,
                bg_quantiles=bg_quantiles,
                bg_med=bg_med,
                is_full_frame=hide.is_full_frame,
            )
            if cand is not None:
                found.append(cand)
        return found

    occupied = np.zeros((img_h, img_w), dtype=bool)
    candidates = _collect_from_mask(topo_raw > 0, from_topology=True, occupied=occupied)
    occ_kernel = _ellipse_kernel(max(7, int(0.012 * hide_size)))
    for c in candidates:
        occupied |= cv2.dilate(c.mask, occ_kernel) > 0

    if enable_appearance_search:
        if bg_quantiles is not None and bg_med is not None and not hide.is_full_frame:
            # Find interior regions whose Lab closely matches the backing surface.
            dist_lea = np.sqrt(
                0.5 * (lab[..., 0] - leather_lab[0]) ** 2
                + (lab[..., 1] - leather_lab[1]) ** 2
                + (lab[..., 2] - leather_lab[2]) ** 2
            )
            dist_bg = np.min(
                np.stack(
                    [
                        np.sqrt(
                            0.5 * (lab[..., 0] - q[0]) ** 2
                            + (lab[..., 1] - q[1]) ** 2
                            + (lab[..., 2] - q[2]) ** 2
                        )
                        for q in bg_quantiles
                    ],
                    axis=0,
                ),
                axis=0,
            )
            appear_mask = (dist_bg < dist_lea * 0.85) & (dist_bg < 28.0)
            if bg_med[0] > leather_lab[0] + 10.0:
                appear_mask &= lab[..., 0] >= (
                    leather_lab[0] + 0.35 * (bg_med[0] - leather_lab[0])
                )
            appear_closed = cv2.morphologyEx(
                appear_mask.astype(np.uint8),
                cv2.MORPH_CLOSE,
                _ellipse_kernel(max(3, int(0.003 * hide_size))),
            )
            candidates.extend(
                _collect_from_mask(
                    appear_closed > 0, from_topology=False, occupied=occupied
                )
            )
        elif enable_full_frame_cavity:
            deep_dark = (lab[..., 0] < 9.5).astype(np.uint8)
            deep_dark = cv2.morphologyEx(deep_dark, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
            deep_dark = cv2.morphologyEx(deep_dark, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
            candidates.extend(
                _collect_from_mask(deep_dark > 0, from_topology=False, occupied=occupied)
            )

    if filter_decorative_holes and candidates:
        candidates = _filter_decorative_candidates(candidates, silhouette, edge_clear_px)

    candidates.sort(key=lambda c: (c.score, c.area), reverse=True)

    proposals: list[DefectProposal] = []
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for cand in candidates[:max_holes]:
        x, y, w, h = cand.box
        cnts, _ = cv2.findContours(cand.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hole_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        if cnts:
            cv2.fillConvexPoly(hole_mask, cv2.convexHull(np.vstack(cnts)), 1)
            hole_mask = cv2.dilate(hole_mask, dilate_kernel)
        else:
            hole_mask = cand.mask.copy()
        if not hide.is_full_frame:
            hole_mask &= silhouette

        proposals.append(
            DefectProposal(
                box_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                score=cand.score,
                label="hole",
                source="topology_hole",
                mask=hole_mask,
                prompt_point_xy=cand.centroid,
                metadata={
                    "area_px": int(cand.area),
                    "from_topology": cand.from_topology,
                    "delta_ring_lab": round(cand.delta_ring_lab, 2),
                    "edge_ratio": round(cand.edge_ratio, 2),
                    "circularity": round(cand.circularity, 3),
                },
            )
        )

    return proposals
