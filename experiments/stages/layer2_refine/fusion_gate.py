"""Multi-source defect proposal clustering, label arbitration, and FP suppression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from experiments.core import load_config
from experiments.core.schema import DefectProposal, HideSegmentationResult, RefinedDefect
from experiments.core.tiling import (
    compute_box_containment,
    compute_box_iou,
    compute_mask_containment,
    compute_mask_iou,
)

# Canonical defect label mapping across heterogeneous Layer-0/Layer-1 sources.
_CANONICAL_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("hole", ("hole", "puncture", "poke", "through_hole", "perforation")),
    ("cut", ("cut", "tear", "slash", "slit", "rip")),
    ("scratch", ("scratch", "scuff", "scrape", "abrasion")),
    ("crazing", ("wrinkle_crazing", "crazing", "crack_cluster")),
    ("crack", ("crack",)),
    ("peeling", ("peeling", "flaking", "delamination")),
    ("glue", ("glue", "adhesive", "residue")),
    ("color", ("color", "stain", "discoloration", "spot", "bleach", "dye")),
    ("fold", ("fold", "crease", "wrinkle")),
    ("surface_anomaly", ("surface_anomaly", "anomaly", "defect")),
]

# Source reliability priors per canonical class (higher = stronger authority).
_SOURCE_CLASS_WEIGHT: dict[str, dict[str, float]] = {
    "topology_hole": {"hole": 2.4},
    "sam3": {
        "hole": 1.85,
        "cut": 1.75,
        "scratch": 1.75,
        "crazing": 1.65,
        "crack": 1.65,
        "glue": 1.65,
        "color": 1.65,
        "fold": 1.55,
    },
    "grounding_dino": {
        "hole": 1.35,
        "cut": 1.35,
        "scratch": 1.40,
        "crazing": 1.30,
        "crack": 1.35,
        "glue": 1.25,
        "color": 1.25,
        "fold": 1.15,
    },
    "rfdetr": {
        "color": 1.25,
        "crazing": 1.45,
        "crack": 1.20,
        "cut": 1.15,
        "hole": 1.05,  # mapped from 'poke'
        "glue": 0.85,  # frequently over-predicted on holes/cuts
        "fold": 0.75,  # frequently over-predicted on cuts/scratches/glue
    },
    "dinov2_anomaly": {"surface_anomaly": 0.50},
}


def normalize_defect_label(raw_label: str) -> str:
    """Normalize heterogeneous proposer labels into canonical defect names."""
    text = str(raw_label or "").strip().lower()
    if not text:
        return "surface_anomaly"

    for canonical, keywords in _CANONICAL_RULES:
        for kw in keywords:
            if kw in text:
                return canonical
    return text


def _is_large_exempt(label: str, large_ok_labels: tuple[str, ...]) -> bool:
    norm = label.lower()
    return any(tok.lower() in norm for tok in large_ok_labels)


def _rasterize_proposal_mask(
    proposal: DefectProposal,
    image_shape: tuple[int, int],
    silhouette_bool: np.ndarray,
) -> np.ndarray:
    """Return a uint8 (0/1) mask clipped strictly to ``silhouette_bool``."""
    h, w = image_shape
    if proposal.mask is not None:
        arr = np.asarray(proposal.mask)
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(
                arr.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
        mask = (arr > 0) & silhouette_bool
        return mask.astype(np.uint8)

    x1, y1, x2, y2 = (int(round(v)) for v in proposal.box_xyxy)
    x1 = max(0, min(w, x1))
    y1 = max(0, min(h, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
        mask &= silhouette_bool.astype(np.uint8)
    return mask


def _tight_box_from_mask(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask > 0)
    if ys.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    )


@dataclass
class _PreparedProposal:
    proposal: DefectProposal
    norm_label: str
    mask: np.ndarray
    box_xyxy: tuple[float, float, float, float]
    area_px: int


def _should_cluster(
    a: _PreparedProposal,
    b: _PreparedProposal,
    iou_thresh: float,
    containment_thresh: float,
) -> bool:
    """Decide whether two prepared proposals belong to the same physical defect."""
    box_iou = compute_box_iou(a.box_xyxy, b.box_xyxy)
    if box_iou >= iou_thresh:
        return True

    mask_iou = compute_mask_iou(a.mask, b.mask)
    if mask_iou >= max(0.20, iou_thresh * 0.75):
        return True

    mask_contain = compute_mask_containment(a.mask, b.mask)
    if mask_contain >= containment_thresh:
        return True

    box_contain = compute_box_containment(a.box_xyxy, b.box_xyxy)
    if box_contain >= max(0.75, containment_thresh):
        # Prevent a huge sloppy box from absorbing tiny distant speckles unless
        # the masks actually touch/overlap meaningfully.
        area_ratio = min(a.area_px, b.area_px) / max(1, max(a.area_px, b.area_px))
        if area_ratio >= 0.12 or mask_contain >= 0.35:
            return True

    # Allow regional crazing zones to absorb contained crack/scratch/anomaly detections.
    if (a.norm_label == "crazing" and a.area_px >= 1500 and b.norm_label in {"crack", "crazing", "scratch", "surface_anomaly"}) or (
        b.norm_label == "crazing" and b.area_px >= 1500 and a.norm_label in {"crack", "crazing", "scratch", "surface_anomaly"}
    ):
        if box_contain >= 0.55 and mask_contain >= 0.15:
            return True

    # Attach adjacent DINOv2 anomaly blobs (e.g. slit tip peaks) to localized semantic detections.
    if (
        (a.proposal.source == "dinov2_anomaly") != (b.proposal.source == "dinov2_anomaly")
        and max(a.area_px, b.area_px) <= 2500
    ):
        pad = 10.0
        pa = (a.box_xyxy[0] - pad, a.box_xyxy[1] - pad, a.box_xyxy[2] + pad, a.box_xyxy[3] + pad)
        pb = (b.box_xyxy[0] - pad, b.box_xyxy[1] - pad, b.box_xyxy[2] + pad, b.box_xyxy[3] + pad)
        if compute_box_containment(pa, pb) >= 0.45 and compute_box_iou(pa, pb) >= 0.12:
            return True

    return False


def _is_crisp_anchor(item: _PreparedProposal) -> bool:
    """Return True for crisp geometric/refined masks that must not be transitively merged."""
    return item.proposal.source == "topology_hole" or bool(
        item.proposal.metadata.get("sam2_refined")
    )


def _components_have_disjoint_anchors(
    comp_a: list[int],
    comp_b: list[int],
    items: list[_PreparedProposal],
) -> bool:
    """Prevent transitive merging of two disjoint topology_hole or sam2_refined masks."""
    anchors_a = [items[idx] for idx in comp_a if _is_crisp_anchor(items[idx])]
    anchors_b = [items[idx] for idx in comp_b if _is_crisp_anchor(items[idx])]
    if not anchors_a or not anchors_b:
        return False
    has_crazing_zone = any(
        items[idx].norm_label == "crazing" and items[idx].area_px >= 1500
        for idx in (*comp_a, *comp_b)
    )
    for a in anchors_a:
        for b in anchors_b:
            both_holes = (
                a.proposal.source == "topology_hole"
                and b.proposal.source == "topology_hole"
            )
            if both_holes:
                if (
                    compute_mask_iou(a.mask, b.mask) < 0.20
                    and compute_box_iou(a.box_xyxy, b.box_xyxy) < 0.20
                ):
                    return True
            elif (
                not has_crazing_zone
                and bool(a.proposal.metadata.get("sam2_refined"))
                and bool(b.proposal.metadata.get("sam2_refined"))
            ):
                if (
                    compute_mask_iou(a.mask, b.mask) < 0.20
                    and compute_box_iou(a.box_xyxy, b.box_xyxy) < 0.20
                ):
                    return True
    return False


def _cluster_proposals(
    items: list[_PreparedProposal],
    iou_thresh: float,
    containment_thresh: float,
) -> list[list[_PreparedProposal]]:
    """Group overlapping proposals without transitively bridging disjoint crisp masks."""
    n = len(items)
    if n == 0:
        return []

    semantic_idxs = [i for i, it in enumerate(items) if it.proposal.source != "dinov2_anomaly"]
    anomaly_idxs = [i for i, it in enumerate(items) if it.proposal.source == "dinov2_anomaly"]

    parent = list(range(n))
    comp_members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        if _components_have_disjoint_anchors(comp_members[rx], comp_members[ry], items):
            return
        parent[ry] = rx
        comp_members[rx].extend(comp_members.pop(ry))

    # Phase 1: cluster semantic + topology_hole proposals safely.
    for pos_i in range(len(semantic_idxs)):
        i = semantic_idxs[pos_i]
        for pos_j in range(pos_i + 1, len(semantic_idxs)):
            j = semantic_idxs[pos_j]
            if _should_cluster(items[i], items[j], iou_thresh, containment_thresh):
                union(i, j)

    groups: dict[int, list[_PreparedProposal]] = {}
    for i in semantic_idxs:
        groups.setdefault(find(i), []).append(items[i])

    # Phase 2: attach each dinov2_anomaly blob to its single best-matching cluster
    # (or cluster standalone anomaly proposals together) so it never bridges two holes.
    if anomaly_idxs:
        cluster_list = list(groups.values())
        standalone_anom: list[_PreparedProposal] = []
        for idx in anomaly_idxs:
            anom = items[idx]
            best_c_idx = -1
            best_overlap = 0.0
            for c_idx, cluster in enumerate(cluster_list):
                for member in cluster:
                    if _should_cluster(anom, member, iou_thresh, containment_thresh):
                        overlap = max(
                            compute_mask_iou(anom.mask, member.mask),
                            compute_mask_containment(anom.mask, member.mask),
                            compute_box_iou(anom.box_xyxy, member.box_xyxy),
                        )
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_c_idx = c_idx
            if best_c_idx >= 0:
                cluster_list[best_c_idx].append(anom)
            else:
                standalone_anom.append(anom)

        if standalone_anom:
            # Cluster standalone anomaly proposals among themselves
            m = len(standalone_anom)
            aparent = list(range(m))

            def afind(x: int) -> int:
                while aparent[x] != x:
                    aparent[x] = aparent[aparent[x]]
                    x = aparent[x]
                return x

            for i in range(m):
                for j in range(i + 1, m):
                    if _should_cluster(
                        standalone_anom[i], standalone_anom[j], iou_thresh, containment_thresh
                    ):
                        ri, rj = afind(i), afind(j)
                        if ri != rj:
                            aparent[rj] = ri
            agroups: dict[int, list[_PreparedProposal]] = {}
            for i in range(m):
                agroups.setdefault(afind(i), []).append(standalone_anom[i])
            cluster_list.extend(agroups.values())

        return cluster_list

    return list(groups.values())


def _cluster_union_box_and_mask(
    cluster: list[_PreparedProposal],
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """Return combined bounding box and binary union mask for a proposal cluster."""
    mask = (cluster[0].mask > 0).copy()
    x1, y1, x2, y2 = cluster[0].box_xyxy
    for item in cluster[1:]:
        mask |= (item.mask > 0)
        bx1, by1, bx2, by2 = item.box_xyxy
        x1 = min(x1, bx1)
        y1 = min(y1, by1)
        x2 = max(x2, bx2)
        y2 = max(y2, by2)
    return (x1, y1, x2, y2), mask.astype(np.uint8)


def _masks_within_gap(
    box_a: tuple[float, float, float, float],
    mask_a: np.ndarray,
    box_b: tuple[float, float, float, float],
    mask_b: np.ndarray,
    gap_px: int,
) -> bool:
    """Return True if two binary masks lie within ``gap_px`` Euclidean pixels."""
    if (
        box_a[0] - gap_px > box_b[2]
        or box_b[0] - gap_px > box_a[2]
        or box_a[1] - gap_px > box_b[3]
        or box_b[1] - gap_px > box_a[3]
    ):
        return False

    h, w = mask_a.shape[:2]
    rx1 = max(0, int(np.floor(min(box_a[0], box_b[0]) - gap_px - 2)))
    ry1 = max(0, int(np.floor(min(box_a[1], box_b[1]) - gap_px - 2)))
    rx2 = min(w, int(np.ceil(max(box_a[2], box_b[2]) + gap_px + 2)))
    ry2 = min(h, int(np.ceil(max(box_a[3], box_b[3]) + gap_px + 2)))
    if rx2 <= rx1 or ry2 <= ry1:
        return False

    roi_a = mask_a[ry1:ry2, rx1:rx2]
    roi_b = mask_b[ry1:ry2, rx1:rx2]
    if np.any((roi_a > 0) & (roi_b > 0)):
        return True

    inv_a = (roi_a == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv_a, cv2.DIST_L2, 3)
    b_vals = dist[roi_b > 0]
    return bool(b_vals.size > 0 and float(b_vals.min()) <= float(gap_px))


def _merge_spatial_defect_clusters(
    clusters: list[list[_PreparedProposal]],
    *,
    gap_px: int,
    min_members: int = 2,
) -> tuple[list[list[_PreparedProposal]], set[int]]:
    """Merge nearby crack/crazing (and adjacent scratch) clusters into complete defect clusters.

    Returns ``(merged_clusters, spatial_cluster_indices)`` where ``spatial_cluster_indices``
    marks indices of clusters formed by spatial bridging or explicit ``crazing`` zones.
    """
    if len(clusters) <= 1 or gap_px <= 0:
        spatial = {
            idx
            for idx, cl in enumerate(clusters)
            if any(it.norm_label == "crazing" for it in cl)
        }
        return clusters, spatial

    forbidden_labels = {"hole", "color", "glue", "cut", "fold"}
    n = len(clusters)
    roles: list[str] = []
    boxes: list[tuple[float, float, float, float]] = []
    masks: list[np.ndarray] = []

    for cl in clusters:
        lbls = {it.norm_label for it in cl if it.norm_label != "surface_anomaly"}
        if lbls & forbidden_labels:
            roles.append("forbidden")
        elif "crazing" in lbls:
            roles.append("crazing")
        elif "crack" in lbls:
            roles.append("crack")
        elif "scratch" in lbls:
            roles.append("scratch")
        else:
            roles.append("other")
        box, mask = _cluster_union_box_and_mask(cl)
        boxes.append(box)
        masks.append(mask)

    seed_idxs = [i for i, r in enumerate(roles) if r in {"crazing", "crack"}]
    if not seed_idxs:
        return clusters, set()

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    # Step 1: Bridge nearby crazing and crack clusters within gap_px.
    for pos_i in range(len(seed_idxs)):
        i = seed_idxs[pos_i]
        for pos_j in range(pos_i + 1, len(seed_idxs)):
            j = seed_idxs[pos_j]
            if _masks_within_gap(boxes[i], masks[i], boxes[j], masks[j], gap_px):
                union(i, j)

    # Identify active multi-member or crazing-anchored groups before attaching adjacent scratches.
    comp_counts: dict[int, int] = {}
    comp_has_crazing: dict[int, bool] = {}
    for i in seed_idxs:
        r = find(i)
        comp_counts[r] = comp_counts.get(r, 0) + 1
        if roles[i] == "crazing":
            comp_has_crazing[r] = True

    active_seeds = [
        i
        for i in seed_idxs
        if comp_has_crazing.get(find(i), False) or comp_counts.get(find(i), 0) >= min_members
    ]

    # Step 2: Attach nearby scratch-only detections (e.g. inside/bordering a crack cluster)
    # without ever bridging standalone scratches to each other.
    scratch_gap = max(12, int(round(0.65 * gap_px)))
    scratch_idxs = [i for i, r in enumerate(roles) if r == "scratch"]
    for s_idx in scratch_idxs:
        best_seed = -1
        for a_idx in active_seeds:
            if _masks_within_gap(boxes[s_idx], masks[s_idx], boxes[a_idx], masks[a_idx], scratch_gap):
                best_seed = a_idx
                break
        if best_seed >= 0:
            union(best_seed, s_idx)

    grouped_indices: dict[int, list[int]] = {}
    for i in range(n):
        grouped_indices.setdefault(find(i), []).append(i)

    merged_clusters: list[list[_PreparedProposal]] = []
    spatial_indices: set[int] = set()
    for idxs in grouped_indices.values():
        combined: list[_PreparedProposal] = []
        for idx in idxs:
            combined.extend(clusters[idx])
        out_idx = len(merged_clusters)
        merged_clusters.append(combined)
        has_crazing = any(it.norm_label == "crazing" for it in combined)
        if len(idxs) >= min_members or has_crazing:
            spatial_indices.add(out_idx)

    return merged_clusters, spatial_indices


def _fill_external_holes(binary_u8: np.ndarray) -> np.ndarray:
    """Fill interior holes in a uint8 (0/1) mask."""
    out = (binary_u8 > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out


def _connect_mask_components(mask_u8: np.ndarray, bridge_thickness: int) -> np.ndarray:
    """Connect disconnected components of ``mask_u8`` via shortest boundary MST corridors."""
    out = (mask_u8 > 0).astype(np.uint8)
    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if num_lbl <= 2:
        return out

    comp_pts: dict[int, np.ndarray] = {}
    for lbl in range(1, num_lbl):
        comp_bin = (labels == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            ys, xs = np.nonzero(comp_bin)
            pts = np.stack([xs, ys], axis=1)
        else:
            pts = np.vstack([c.reshape(-1, 2) for c in cnts])
        # Subsample dense contours for O(1) distance queries.
        if len(pts) > 120:
            step = max(1, len(pts) // 120)
            pts = pts[::step]
        comp_pts[lbl] = pts.astype(np.float32)

    connected = {1}
    remaining = set(range(2, num_lbl))
    thick = max(3, int(bridge_thickness))
    while remaining:
        best_dist = float("inf")
        best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
        best_target = -1
        for c_id in connected:
            pts_c = comp_pts[c_id]
            for r_id in remaining:
                pts_r = comp_pts[r_id]
                diff = pts_c[:, None, :] - pts_r[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                flat_idx = int(np.argmin(d2))
                min_d2 = float(d2.reshape(-1)[flat_idx])
                if min_d2 < best_dist:
                    best_dist = min_d2
                    ic, ir = divmod(flat_idx, pts_r.shape[0])
                    best_pair = (
                        (int(pts_c[ic, 0]), int(pts_c[ic, 1])),
                        (int(pts_r[ir, 0]), int(pts_r[ir, 1])),
                    )
                    best_target = r_id
        if best_pair is None or best_target < 0:
            break
        cv2.line(out, best_pair[0], best_pair[1], 1, thickness=thick)
        connected.add(best_target)
        remaining.remove(best_target)

    return _fill_external_holes(out)


def _build_cluster_area_mask(
    cluster: list[_PreparedProposal],
    silhouette_bool: np.ndarray,
    *,
    gap_px: int,
    pad_px: int,
) -> np.ndarray:
    """Build a single connected area mask enclosing all defects in a crack/crazing cluster."""
    h, w = silhouette_bool.shape[:2]
    sil_u8 = silhouette_bool.astype(np.uint8)
    preferred = [
        item
        for item in cluster
        if item.proposal.mask is not None and item.proposal.source != "grounding_dino"
    ]
    source_items = preferred if preferred else cluster

    union_mask = np.zeros((h, w), dtype=np.uint8)
    for item in source_items:
        union_mask |= (item.mask > 0).astype(np.uint8)
    union_mask &= sil_u8
    if not np.any(union_mask):
        return union_mask

    ys, xs = np.nonzero(union_mask)
    bridge_r = max(pad_px + 2, int(round(gap_px * 0.55)))
    margin = bridge_r + pad_px + 8
    ry1 = max(0, int(ys.min()) - margin)
    ry2 = min(h, int(ys.max()) + 1 + margin)
    rx1 = max(0, int(xs.min()) - margin)
    rx2 = min(w, int(xs.max()) + 1 + margin)

    roi = union_mask[ry1:ry2, rx1:rx2]
    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
    base = cv2.dilate(roi, k_pad)

    k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bridge_r + 1, 2 * bridge_r + 1))
    closed = _fill_external_holes(cv2.dilate(roi, k_bridge))
    erode_r = max(1, bridge_r - pad_px)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
    envelope = ((cv2.erode(closed, k_erode) > 0) | (base > 0)).astype(np.uint8)
    envelope = _fill_external_holes(envelope)
    envelope = _connect_mask_components(envelope, bridge_thickness=max(4, 2 * pad_px))

    out = np.zeros((h, w), dtype=np.uint8)
    out[ry1:ry2, rx1:rx2] = envelope
    out &= sil_u8
    return out


def _shape_metrics(mask: np.ndarray) -> dict[str, float]:
    """Compute elongation, solidity, and circularity from the primary contour."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"elongation": 1.0, "solidity": 1.0, "circularity": 0.0}

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perim = float(cv2.arcLength(largest, True))
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0.0 else 1.0
    circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 0.0 else 0.0

    elongation = 1.0
    if len(largest) >= 5:
        _, (rw, rh), _ = cv2.minAreaRect(largest)
        short_side = max(1.0, min(rw, rh))
        long_side = max(rw, rh)
        elongation = long_side / short_side
    else:
        x, y, bw, bh = cv2.boundingRect(largest)
        elongation = max(bw, bh) / max(1.0, float(min(bw, bh)))

    return {
        "elongation": float(elongation),
        "solidity": float(solidity),
        "circularity": float(circularity),
    }


def _select_cluster_mask(
    cluster: list[_PreparedProposal],
    chosen_label: str,
    silhouette_bool: np.ndarray,
    hide_area: int,
    max_defect_hide_frac: float,
    large_ok_labels: tuple[str, ...],
) -> np.ndarray:
    """Pick the cleanest mask representing the clustered defect."""
    def priority_key(item: _PreparedProposal) -> tuple[int, float]:
        src = item.proposal.source
        is_refined = bool(item.proposal.metadata.get("sam2_refined"))
        if chosen_label == "hole" and src == "topology_hole":
            tier = 6
        elif is_refined and src != "dinov2_anomaly":
            tier = 5
        elif is_refined:
            tier = 4
        elif src == "sam3":
            tier = 3
        elif item.proposal.mask is not None and src != "grounding_dino":
            tier = 2
        else:
            tier = 1
        # Slightly penalize unrefined generic anomaly blobs if a semantic SAM2/SAM3 mask exists.
        if src == "dinov2_anomaly" and not is_refined:
            tier = min(tier, 2)
        return (tier, float(item.proposal.score))

    allow_large = _is_large_exempt(chosen_label, large_ok_labels)
    ordered = sorted(cluster, key=priority_key, reverse=True)
    for cand in ordered:
        if allow_large or (cand.area_px / max(1, hide_area)) <= max_defect_hide_frac:
            return (cand.mask > 0).astype(np.uint8) & silhouette_bool.astype(np.uint8)

    # Fallback: smallest non-empty mask in cluster
    smallest = min(cluster, key=lambda c: c.area_px)
    return (smallest.mask > 0).astype(np.uint8) & silhouette_bool.astype(np.uint8)


def _arbitrate_label(
    cluster: list[_PreparedProposal],
    shape_hint: dict[str, float],
    stats_hint: dict[str, float] | None = None,
    *,
    is_spatial_cluster: bool = False,
) -> tuple[str, float, dict[str, float]]:
    """Arbitrate the canonical label and fused confidence across cluster proposals."""
    sources = {item.proposal.source for item in cluster}
    class_votes: dict[str, float] = {}
    has_semantic = any(item.norm_label != "surface_anomaly" for item in cluster)
    has_topo_hole = "topology_hole" in sources
    has_sam3_hole = any(
        item.proposal.source == "sam3" and item.norm_label == "hole"
        for item in cluster
    )
    has_gdino_or_sam3_linear = any(
        item.proposal.source in {"sam3", "grounding_dino"}
        and item.norm_label in {"scratch", "cut"}
        for item in cluster
    )
    has_rfdetr_glue = any(
        item.proposal.source == "rfdetr" and item.norm_label == "glue"
        for item in cluster
    )

    for item in cluster:
        src = item.proposal.source
        lbl = item.norm_label
        score = float(np.clip(item.proposal.score, 0.0, 1.0))

        if lbl == "surface_anomaly" and has_semantic:
            continue

        src_weights = _SOURCE_CLASS_WEIGHT.get(src, {})
        weight = src_weights.get(lbl, 1.0)

        # Geometric & visual cues for smart label disambiguation:
        # 1. Thin elongated marks (elongation >= 3.0) are scratches/cuts, not folds or holes.
        if shape_hint["elongation"] >= 3.0 and lbl in {"scratch", "cut"}:
            weight *= 1.30
        elif (
            shape_hint["elongation"] >= 3.0
            and lbl == "fold"
            and src == "rfdetr"
            and has_gdino_or_sam3_linear
        ):
            weight *= 0.65
        elif shape_hint["elongation"] >= 4.0 and lbl == "fold" and len(sources) > 1:
            weight *= 0.80

        # Dark-interior elongated slits (e.g. gptALL diagonal cut) favor 'cut' over 'fold'.
        if (
            stats_hint is not None
            and shape_hint["elongation"] >= 3.0
            and stats_hint.get("signed_delta_L", 0.0) < -6.0
        ):
            if lbl == "cut":
                weight *= 2.0
            elif lbl == "fold":
                weight *= 0.40

        if (
            lbl == "hole"
            and not has_topo_hole
            and (shape_hint["elongation"] >= 3.2 or shape_hint["circularity"] < 0.35)
        ):
            # Slits/cuts (e.g. gptALL cut) should not be mislabeled as holes.
            weight *= 0.35

        # 2. Translucent/low-contrast glue blobs should not be mislabeled as holes by GDINO.
        if (
            stats_hint is not None
            and lbl == "hole"
            and not has_topo_hole
            and not has_sam3_hole
            and stats_hint["delta_E"] < 8.0
            and stats_hint["delta_L"] < 6.0
        ):
            weight *= 0.35

        # 3. Blobby adhesive/glue regions where RF-DETR predicts glue should beat noisy scratch/fold.
        if shape_hint["elongation"] < 2.6 and has_rfdetr_glue:
            if lbl == "glue" and src == "rfdetr":
                weight *= 1.50
                if stats_hint is not None and stats_hint.get("signed_delta_L", 0.0) > 4.0:
                    weight *= 1.35
            elif lbl == "scratch" and src == "grounding_dino":
                weight *= 0.70
            elif (
                lbl == "fold"
                and stats_hint is not None
                and stats_hint.get("signed_delta_L", 0.0) > 4.0
            ):
                weight *= 0.55

        if shape_hint["circularity"] >= 0.55 and lbl == "hole":
            weight *= 1.15

        # Keep strongest contribution per (source, label) so tiled duplicates do not double-vote.
        vote_key = (src, lbl)
        # Aggregate via max per (source, label) below.
        class_votes[f"{vote_key[0]}::{vote_key[1]}"] = max(
            class_votes.get(f"{vote_key[0]}::{vote_key[1]}", 0.0),
            score * weight,
        )

    label_scores: dict[str, float] = {}
    for key, val in class_votes.items():
        _, lbl = key.split("::", 1)
        label_scores[lbl] = label_scores.get(lbl, 0.0) + val

    if not label_scores:
        best_label = "surface_anomaly"
    else:
        best_label = max(label_scores.items(), key=lambda kv: kv[1])[0]

    if (
        best_label == "hole"
        and not has_topo_hole
        and not has_sam3_hole
        and shape_hint["elongation"] >= 3.5
        and shape_hint["circularity"] < 0.45
    ):
        best_label = "cut"

    has_crazing_zone = any(
        item.norm_label == "crazing" and item.area_px >= 1500
        for item in cluster
    )
    crack_crazing_count = sum(
        1 for item in cluster if item.norm_label in {"crack", "crazing"}
    )
    if best_label in {"crack", "scratch", "surface_anomaly", "fold"} and (
        has_crazing_zone or (is_spatial_cluster and crack_crazing_count >= 3)
    ):
        best_label = "crazing"

    # Calibrated fused confidence: noisy-OR across distinct sources + agreement bonus.
    per_source_max: dict[str, float] = {}
    for item in cluster:
        src = item.proposal.source
        s = float(np.clip(item.proposal.score, 0.0, 1.0))
        per_source_max[src] = max(per_source_max.get(src, 0.0), s)

    miss_prob = 1.0
    for s in per_source_max.values():
        miss_prob *= (1.0 - min(0.95, s * 0.90))
    noisy_or = 1.0 - miss_prob

    if len(per_source_max) >= 2:
        agreement_boost = min(0.12, 0.05 * (len(per_source_max) - 1))
        fused_conf = float(np.clip(noisy_or + agreement_boost, 0.0, 0.99))
    else:
        only_score = next(iter(per_source_max.values()))
        fused_conf = float(np.clip(only_score, 0.0, 0.99))

    return best_label, fused_conf, label_scores


def _compute_local_contrast_stats(
    lab_image: np.ndarray,
    grad_mag: np.ndarray,
    mask: np.ndarray,
    silhouette_bool: np.ndarray,
    dist_to_edge: np.ndarray | None,
    anomaly_map: np.ndarray | None,
) -> dict[str, float]:
    """Measure Lab color contrast, boundary edge strength, and anomaly lift vs local ring."""
    m_bool = mask > 0
    area = int(np.count_nonzero(m_bool))
    if area == 0:
        return {
            "delta_E": 0.0,
            "delta_L": 0.0,
            "signed_delta_L": 0.0,
            "z_contrast": 0.0,
            "edge_ratio": 0.0,
            "anom_peak": 0.0,
            "anom_mean": 0.0,
            "anom_lift": 0.0,
            "median_edge_dist": 0.0,
            "center_L": 0.0,
            "outer_p85_L": 0.0,
            "p90_L": 0.0,
            "L_std": 0.0,
            "chroma_med": 0.0,
            "cy_norm": 0.0,
            "interior_grad_mean_ratio": 0.0,
            "interior_grad_p90_ratio": 0.0,
        }

    # Restrict work to a tight bounding ROI around the defect for fast local stats.
    h, w = m_bool.shape
    ys, xs = np.nonzero(m_bool)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    pad = max(16, min(48, int(round(0.25 * max(y_max - y_min + 1, x_max - x_min + 1)))))
    ry1 = max(0, y_min - pad)
    ry2 = min(h, y_max + 1 + pad)
    rx1 = max(0, x_min - pad)
    rx2 = min(w, x_max + 1 + pad)

    m_roi = m_bool[ry1:ry2, rx1:rx2].astype(np.uint8)
    sil_roi = silhouette_bool[ry1:ry2, rx1:rx2]
    lab_roi = lab_image[ry1:ry2, rx1:rx2]
    grad_roi = grad_mag[ry1:ry2, rx1:rx2]

    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    dil_inner = cv2.dilate(m_roi, k_inner) > 0
    dil_outer = cv2.dilate(m_roi, k_outer) > 0

    ring = dil_outer & (~dil_inner) & sil_roi
    if int(np.count_nonzero(ring)) < 25:
        ring = sil_roi & (~(m_roi > 0))

    m_px = m_roi > 0
    in_lab = lab_roi[m_px]
    in_mean = np.mean(in_lab, axis=0)

    if np.any(ring):
        ring_lab = lab_roi[ring]
        ring_med = np.median(ring_lab, axis=0)
        in_p90_L = float(np.percentile(np.abs(in_lab[:, 0] - ring_med[0]), 85))
        ring_mad = np.median(np.abs(ring_lab - ring_med), axis=0) * 1.4826
        ring_std = float(np.linalg.norm(np.maximum(ring_mad, 1.5)))
        delta_vec = in_mean - ring_med
        delta_E = float(np.linalg.norm(delta_vec))
        signed_delta_L = float(delta_vec[0])
        delta_L = float(abs(signed_delta_L))
        z_contrast = max(delta_E, in_p90_L) / max(ring_std, 2.5)
    else:
        delta_E = 0.0
        signed_delta_L = 0.0
        delta_L = 0.0
        z_contrast = 0.0

    # Radial lightness & chroma inside the tight defect box (for metallic snap / hardware checks).
    box_lab = lab_image[y_min:y_max + 1, x_min:x_max + 1]
    bh, bw = box_lab.shape[:2]
    cy_loc, cx_loc = bh // 2, bw // 2
    rc = max(1, min(bh, bw) // 8)
    center_patch = box_lab[
        max(0, cy_loc - rc):min(bh, cy_loc + rc + 1),
        max(0, cx_loc - rc):min(bw, cx_loc + rc + 1),
        0,
    ]
    center_L = float(np.median(center_patch)) if center_patch.size else float(np.median(in_lab[:, 0]))
    outer_p85_L = float(np.percentile(in_lab[:, 0], 85))
    p90_L = float(np.percentile(in_lab[:, 0], 90))
    L_std = float(np.std(in_lab[:, 0]))
    chroma_med = float(np.median(np.hypot(in_lab[:, 1], in_lab[:, 2])))
    cy_norm = float(np.mean(ys)) / max(1.0, float(h))

    # Boundary sharpness vs local leather texture gradient.
    boundary = (cv2.dilate(m_roi, np.ones((3, 3), np.uint8)) > 0) & (
        cv2.erode(m_roi, np.ones((3, 3), np.uint8)) == 0
    )
    edge_mean = float(np.mean(grad_roi[boundary])) if np.any(boundary) else 0.0
    ring_grad = float(np.median(grad_roi[ring])) if np.any(ring) else 1.0
    edge_ratio = edge_mean / max(ring_grad, 1.5)
    in_grad = grad_roi[m_px]
    interior_grad_mean_ratio = (
        float(np.mean(in_grad)) / max(ring_grad, 1.5) if in_grad.size else 0.0
    )
    interior_grad_p90_ratio = (
        float(np.percentile(in_grad, 90)) / max(ring_grad, 1.5) if in_grad.size else 0.0
    )

    anom_peak = 0.0
    anom_mean = 0.0
    anom_lift = 0.0
    if anomaly_map is not None:
        amap_roi = anomaly_map[ry1:ry2, rx1:rx2]
        anom_vals = amap_roi[m_px]
        anom_peak = float(np.max(anom_vals))
        anom_mean = float(np.mean(anom_vals))
        ring_anom = float(np.median(amap_roi[ring])) if np.any(ring) else 0.0
        anom_lift = anom_peak - ring_anom

    if dist_to_edge is not None:
        med_edge_dist = float(np.median(dist_to_edge[m_bool]))
    else:
        med_edge_dist = float(min(h, w))

    return {
        "delta_E": delta_E,
        "delta_L": delta_L,
        "signed_delta_L": signed_delta_L,
        "z_contrast": float(z_contrast),
        "edge_ratio": float(edge_ratio),
        "anom_peak": anom_peak,
        "anom_mean": anom_mean,
        "anom_lift": float(anom_lift),
        "median_edge_dist": med_edge_dist,
        "center_L": center_L,
        "outer_p85_L": outer_p85_L,
        "p90_L": p90_L,
        "L_std": L_std,
        "chroma_med": chroma_med,
        "cy_norm": cy_norm,
        "interior_grad_mean_ratio": interior_grad_mean_ratio,
        "interior_grad_p90_ratio": interior_grad_p90_ratio,
    }


def _is_metallic_snap_hardware(
    label: str,
    stats: dict[str, float],
    shape: dict[str, float],
    is_flat_hide: bool,
) -> bool:
    """Detect shiny metallic snap buttons, rivets, and zipper/buckle pulls on 3D products."""
    if is_flat_hide:
        return False

    # Metallic zipper/buckle pulls: neutral grey/silver with sharp bright specular highlights.
    if (
        label != "hole"
        and stats["chroma_med"] < 14.0
        and stats["p90_L"] >= 55.0
        and (stats["chroma_med"] < 6.5 or stats["signed_delta_L"] >= 6.0 or stats["p90_L"] >= 68.0)
        and (stats["L_std"] >= 12.0 or (stats["p90_L"] - stats["center_L"]) >= 24.0)
    ):
        return True

    if label not in {"hole", "surface_anomaly", "glue"}:
        return False
    if shape["circularity"] < 0.78 or shape["solidity"] < 0.90:
        return False
    if stats["chroma_med"] > 10.5:
        return False
    # Snap buttons have a bright silver outer ring surrounding a darker center rivet.
    if (
        stats["center_L"] >= 30.0
        and stats["outer_p85_L"] >= 62.0
        and (stats["outer_p85_L"] - stats["center_L"]) >= 18.0
    ):
        return True
    return False


def _passes_false_positive_gate(
    label: str,
    fused_conf: float,
    sources: list[str],
    cluster: list[_PreparedProposal],
    area_px: int,
    hide_area: int,
    stats: dict[str, float],
    shape: dict[str, float],
    is_flat_hide: bool,
    has_anomaly_map: bool,
    cfg: dict[str, Any],
    image_area: int | None = None,
    is_spatial_cluster: bool = False,
) -> tuple[bool, str]:
    """Validate defect evidence against local contrast, anomaly lift, hardware, and edge rules."""
    single_min = float(cfg.get("single_source_min_conf", 0.45))
    multi_min = float(cfg.get("multi_source_min_conf", 0.25))
    edge_margin_px = float(cfg.get("edge_stitch_margin_px", 20.0))
    hide_frac = area_px / max(1, hide_area)
    has_crazing_texture = (
        stats.get("interior_grad_mean_ratio", 0.0) >= 1.40
        and stats.get("interior_grad_p90_ratio", 0.0) >= 2.75
    )
    is_crazing_cluster = (label == "crazing") or bool(is_spatial_cluster)

    # Reject bottom-edge phone watermarks on non-flat product photos.
    if (
        not is_flat_hide
        and stats["cy_norm"] >= 0.88
        and area_px < 1500
        and stats["p90_L"] >= 82.0
        and stats["chroma_med"] < 12.0
    ):
        return False, "bottom_watermark_text"

    # Reject metallic snap buttons / rivets misread as holes.
    if _is_metallic_snap_hardware(label, stats, shape, is_flat_hide):
        return False, "metallic_snap_hardware"

    # Reject oversized regions (>10% non-color, >5% hole, >12% non-flat-hide color)
    # and large bloated boxes (>40k px or >4% of hide) that lack dense visual/anomaly support.
    if label == "hole" and hide_frac > 0.05:
        return False, "oversized_hole"
    if not is_flat_hide and hide_frac > 0.12:
        return False, "oversized_product_region"
    eff_image_area = max(1, int(image_area) if image_area is not None else hide_area)
    bloated_area_px = max(40000, int(0.025 * eff_image_area)) if is_flat_hide else 40000
    if area_px > bloated_area_px or hide_frac > 0.04:
        has_dense_anom = has_anomaly_map and stats["anom_mean"] >= 0.10
        has_strong_visual = (
            stats["delta_E"] >= 10.0
            and stats["z_contrast"] >= 2.0
            and stats["edge_ratio"] >= 1.50
        )
        has_crazing_support = is_crazing_cluster and (
            has_crazing_texture or len(sources) >= 2
        )
        if not (has_dense_anom or has_strong_visual or has_crazing_support):
            return False, "bloated_low_density_region"

    # Reject near-edge stitching lines & unconfirmed edge shadows on 3D products/panels.
    if not is_flat_hide and stats["median_edge_dist"] < edge_margin_px:
        if label == "hole" and "topology_hole" not in sources and stats["anom_mean"] < 0.15:
            return False, "near_edge_unconfirmed_hole"
        if label not in {"hole", "cut"}:
            if len(sources) < 2 and stats["anom_lift"] < 0.20 and fused_conf < 0.72:
                return False, "near_edge_stitch_single"
            if shape["elongation"] >= 3.2 and stats["delta_E"] < 14.0 and fused_conf < 0.65:
                return False, "near_edge_stitch_elongated"

    # Reject gentle embossing/lighting shading on 3D products/belts.
    if (
        not is_flat_hide
        and label == "fold"
        and stats["edge_ratio"] < 1.20
        and stats["z_contrast"] < 1.45
        and stats["anom_mean"] < 0.20
    ):
        return False, "low_edge_product_shading"

    # Reject subtle whole-surface lighting gradients with flat boundary contrast.
    if (
        len(sources) == 1
        and stats["z_contrast"] < 1.15
        and stats["edge_ratio"] < 1.25
        and stats["anom_peak"] < 0.55
        and fused_conf < 0.65
        and not (is_crazing_cluster and has_crazing_texture)
    ):
        return False, "low_contrast_gradient"

    if len(sources) >= 2:
        if fused_conf < multi_min:
            return False, "multi_source_low_conf"
        if "topology_hole" in sources:
            if (
                not is_flat_hide
                and area_px < 1000
                and has_anomaly_map
                and stats["anom_peak"] < 0.05
            ):
                return False, "topology_hole_zero_anomaly"
            return True, "multi_source_topology_hole"
        # Require at least minimal visual or anomaly confirmation so two weak false
        # boxes on clean leather don't reinforce each other.
        if (
            has_anomaly_map
            and stats["anom_peak"] < 0.18
            and stats["edge_ratio"] < 1.35
            and not (is_crazing_cluster and has_crazing_texture)
        ):
            return False, "multi_source_unconfirmed_noise"
        has_visual = (
            stats["delta_E"] >= 4.5
            or stats["z_contrast"] >= 1.25
            or stats["edge_ratio"] >= 1.35
            or (has_anomaly_map and stats["anom_peak"] >= 0.42)
            or (is_crazing_cluster and has_crazing_texture)
        )
        if not has_visual and fused_conf < 0.55:
            return False, "multi_source_no_visual_evidence"
        return True, "multi_source_confirmed"

    # Single-source gate: stricter to prevent clean-hide false alarms.
    only_src = sources[0]
    best_raw = max(float(p.proposal.score) for p in cluster)

    if only_src == "topology_hole":
        if best_raw >= 0.48:
            if (
                not is_flat_hide
                and area_px < 1000
                and has_anomaly_map
                and stats["anom_peak"] < 0.05
            ):
                return False, "topology_hole_zero_anomaly"
            return True, "single_topology_hole"
        return False, "topology_hole_low_conf"

    if only_src == "sam3":
        if best_raw < single_min:
            return False, "sam3_low_conf"
        if stats["delta_E"] >= 5.5 or stats["z_contrast"] >= 1.35 or stats["anom_peak"] >= 0.45:
            return True, "single_sam3_verified"
        if is_crazing_cluster and has_crazing_texture:
            return True, "single_sam3_crazing_texture"
        if best_raw >= 0.65:
            return True, "single_sam3_high_conf"
        return False, "sam3_low_contrast"

    if only_src == "rfdetr":
        if label == "crazing" and best_raw >= 0.35 and has_crazing_texture:
            return True, "single_rfdetr_crazing_texture"
        req = max(0.50, single_min)
        if best_raw < req:
            return False, "rfdetr_low_conf"
        if has_anomaly_map:
            if (
                (stats["anom_peak"] >= 0.42 and (stats["anom_mean"] >= 0.10 or area_px < 15000))
                or (best_raw >= 0.65 and stats["z_contrast"] >= 1.40)
            ):
                return True, "single_rfdetr_verified"
            return False, "rfdetr_unconfirmed_by_anomaly"
        if stats["z_contrast"] >= 1.50 or (best_raw >= 0.65 and stats["delta_E"] >= 6.0):
            return True, "single_rfdetr_contrast"
        return False, "rfdetr_low_contrast"

    if only_src == "grounding_dino":
        if (
            best_raw >= 0.18
            and has_anomaly_map
            and (is_flat_hide or stats["median_edge_dist"] >= 18.0)
            and stats["anom_peak"] >= 0.55
            and stats["anom_lift"] >= 0.25
            and stats["edge_ratio"] >= 2.0
            and stats["z_contrast"] >= 1.60
        ):
            return True, "single_gdino_strong_anomaly_edge_verified"
        if (
            is_flat_hide
            and best_raw >= 0.30
            and has_anomaly_map
            and stats["anom_peak"] >= 0.45
            and stats["anom_lift"] >= 0.25
            and stats["z_contrast"] >= 2.20
            and stats["edge_ratio"] >= 1.50
            and stats["delta_E"] >= 6.0
        ):
            return True, "single_gdino_flat_anomaly_contrast_verified"
        if best_raw < max(0.42, single_min):
            return False, "gdino_low_conf"
        if has_anomaly_map and stats["anom_peak"] >= 0.48 and stats["z_contrast"] >= 1.40:
            return True, "single_gdino_anomaly_verified"
        if not has_anomaly_map and best_raw >= 0.52 and stats["z_contrast"] >= 2.0:
            return True, "single_gdino_high_contrast"
        return False, "gdino_unconfirmed"

    if only_src == "dinov2_anomaly":
        if best_raw < max(0.55, single_min):
            return False, "dinov2_low_conf"
        if not is_flat_hide:
            # 3D leather products (bags/belts) have natural lighting & hardware curvature;
            # require very strong unconfirmed anomaly + sharp edge + color jump.
            if (
                best_raw >= 0.85
                and stats["edge_ratio"] >= 3.0
                and stats["delta_E"] >= 15.0
                and stats["anom_lift"] >= 0.25
            ):
                return True, "single_dinov2_product_strong"
            return False, "dinov2_product_unconfirmed"
        # Single-source DINOv2 anomaly on flat hides must visibly stand out from
        # surrounding grain so clean pebbled hides (test4, mvtec_good, test1) stay at 0 FPs.
        if (stats["z_contrast"] >= 1.65 or stats["delta_E"] >= 8.0) and stats["anom_lift"] >= 0.14:
            return True, "single_dinov2_strong_contrast"
        if best_raw >= 0.72 and stats["edge_ratio"] >= 1.45 and stats["anom_lift"] >= 0.12:
            return True, "single_dinov2_strong_peak"
        return False, "dinov2_clean_texture_suppressed"

    # Generic fallback for any custom source.
    if best_raw >= single_min and stats["z_contrast"] >= 1.5:
        return True, "single_generic_verified"
    return False, "single_generic_rejected"


def _extract_interior_geometry(
    mask: np.ndarray,
    waypoint_epsilon_px: float = 3.0,
) -> tuple[int, tuple[float, float], tuple[float, float, float, float], list[list[float]]]:
    """Compute exact area, interior distance-transform-safe centroid, box, and waypoints."""
    binary = (mask > 0).astype(np.uint8)
    area_px = int(np.count_nonzero(binary))
    box_xyxy = _tight_box_from_mask(binary)

    if area_px == 0:
        return 0, (0.0, 0.0), box_xyxy, []

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        ys, xs = np.nonzero(binary)
        return area_px, (float(np.mean(xs)), float(np.mean(ys))), box_xyxy, []

    largest = max(contours, key=cv2.contourArea)
    moments = cv2.moments(largest)
    if moments["m00"] > 0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
        cy = 0.5 * (box_xyxy[1] + box_xyxy[3])

    h, w = binary.shape
    ix = int(np.clip(round(cx), 0, w - 1))
    iy = int(np.clip(round(cy), 0, h - 1))
    inside_polygon = cv2.pointPolygonTest(largest, (cx, cy), False) >= 0
    inside_mask = binary[iy, ix] > 0

    if not (inside_polygon and inside_mask):
        # C-shaped, ring-shaped, or multi-lobe defects: snap to deepest interior pixel.
        dist_map = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        peak_y, peak_x = np.unravel_index(np.argmax(dist_map), dist_map.shape)
        cx, cy = float(peak_x), float(peak_y)

    arc = float(cv2.arcLength(largest, True))
    eps = max(1.0, min(float(waypoint_epsilon_px), 0.02 * arc)) if arc > 0.0 else 1.0
    approx = cv2.approxPolyDP(largest, eps, True)
    waypoints_px = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]

    return area_px, (cx, cy), box_xyxy, waypoints_px


def _silhouette_elongation(silhouette_bool: np.ndarray) -> float:
    """Estimate major/minor axis ratio of the hide silhouette (e.g. >= 2.3 for belt straps)."""
    h, w = silhouette_bool.shape[:2]
    scale = 256.0 / max(1, max(h, w))
    if scale < 1.0:
        small = cv2.resize(
            silhouette_bool.astype(np.uint8),
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        small = silhouette_bool.astype(np.uint8)
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:
        return 1.0
    _, (rw, rh), _ = cv2.minAreaRect(largest)
    return float(max(rw, rh) / max(1.0, min(rw, rh)))


def _suppress_collinear_belt_holes(
    defects: list[RefinedDefect],
    silhouette_bool: np.ndarray,
    image_shape: tuple[int, int],
    hide_area: int,
    is_flat_hide: bool,
) -> list[RefinedDefect]:
    """Suppress collinear belt/punch holes across hole/glue/poke/surface_anomaly candidates."""
    if is_flat_hide or not defects:
        return defects

    h, w = image_shape
    line_tol = max(24.0, 0.025 * float(min(h, w)))
    hide_elong = _silhouette_elongation(silhouette_bool)
    is_strap = hide_elong >= 2.3

    belt_labels = {"hole", "glue", "poke", "surface_anomaly"}
    cand_indices: list[int] = []
    for idx, d in enumerate(defects):
        shape = d.metadata.get("shape", {})
        raw_lbls = {str(lbl).lower() for lbl in d.metadata.get("raw_labels", [])}
        has_hole_cue = (d.label in {"hole", "poke"}) or ("hole" in raw_lbls) or ("poke" in raw_lbls)
        if (
            d.label in belt_labels
            and (is_strap or has_hole_cue)
            and (d.area_px / max(1, hide_area)) <= 0.030
            and float(shape.get("circularity", 0.0)) >= 0.55
            and float(shape.get("solidity", 0.0)) >= 0.85
        ):
            cand_indices.append(idx)

    if not cand_indices:
        return defects

    suppress_idx: set[int] = set()
    if is_strap:
        # On narrow strap hides (belts), circular punch holes with hole cues or
        # >=2 circular candidates along the strap are decorative belt holes.
        if len(cand_indices) >= 2:
            suppress_idx.update(cand_indices)
        else:
            for idx in cand_indices:
                d = defects[idx]
                shape = d.metadata.get("shape", {})
                raw_lbls = {str(lbl).lower() for lbl in d.metadata.get("raw_labels", [])}
                if (
                    (d.label == "hole" or "hole" in raw_lbls)
                    and float(shape.get("circularity", 0.0)) >= 0.65
                    and float(shape.get("solidity", 0.0)) >= 0.90
                ):
                    suppress_idx.add(idx)

    if len(cand_indices) >= 3:
        pts = np.array([defects[i].centroid_px for i in cand_indices], dtype=np.float64)
        m = len(cand_indices)
        for a in range(m):
            for b in range(a + 1, m):
                vec = pts[b] - pts[a]
                norm = float(np.hypot(vec[0], vec[1]))
                if norm < 10.0:
                    continue
                unit = vec / norm
                rel = pts - pts[a]
                perp = np.abs(rel[:, 0] * (-unit[1]) + rel[:, 1] * unit[0])
                inliers = [k for k in range(m) if perp[k] <= line_tol]
                if len(inliers) >= 3:
                    proj = rel[inliers] @ unit
                    span = float(proj.max() - proj.min())
                    med_r = float(
                        np.median(
                            [np.sqrt(defects[cand_indices[k]].area_px / np.pi) for k in inliers]
                        )
                    )
                    if span >= max(40.0, 4.0 * med_r):
                        for k in inliers:
                            suppress_idx.add(cand_indices[k])

    if not suppress_idx:
        return defects
    return [d for idx, d in enumerate(defects) if idx not in suppress_idx]


def fuse_and_filter(
    image_rgb: np.ndarray,
    proposals: list[DefectProposal],
    hide: HideSegmentationResult,
    anomaly_map: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> list[RefinedDefect]:
    """Cluster multi-source proposals, arbitrate labels, and suppress false positives."""
    if not proposals:
        return []

    cfg = dict(load_config().get("layer2_refine", {}))
    if config:
        cfg.update(config)

    silhouette_bool = np.asarray(hide.silhouette_mask) > 0
    hide_area = int(np.count_nonzero(silhouette_bool))
    if hide_area == 0:
        return []

    h, w = image_rgb.shape[:2]
    sil_frac = float(hide_area) / float(max(1, h * w))
    # Rescued close-up hides and >=85%-frame hides are flat leather sheets, not 3D bags/belts.
    is_flat_hide = bool(
        hide.is_full_frame
        or (hide.metadata or {}).get("closeup_rescue_triggered")
        or sil_frac >= 0.85
    )
    max_defect_hide_frac = min(float(cfg.get("max_defect_hide_frac", 0.35)), 0.10)
    max_exempt_hide_frac = min(float(cfg.get("max_defect_hide_frac", 0.35)), 0.40)
    large_ok_labels = tuple(
        cfg.get(
            "large_ok_labels",
            ("color", "stain", "discoloration", "crazing", "wrinkle_crazing", "crack_cluster"),
        )
    )
    min_area_px = int(cfg.get("min_defect_area_px", 20))
    cluster_iou = float(cfg.get("cluster_iou_thresh", 0.35))
    cluster_contain = float(cfg.get("cluster_containment_thresh", 0.60))
    merge_crack_clusters = bool(cfg.get("merge_crack_clusters", True))
    cfg_gap_px = int(cfg.get("crack_cluster_gap_px", 48))
    cfg_pad_px = int(cfg.get("crack_cluster_pad_px", 10))
    cluster_min_members = int(cfg.get("crack_cluster_min_members", 2))
    eff_gap_px = max(24, min(max(cfg_gap_px, 24), max(cfg_gap_px, int(round(0.075 * min(h, w))))))
    eff_pad_px = max(6, min(max(cfg_pad_px, 6), int(round(0.016 * min(h, w)))))
    waypoint_epsilon_px = float(cfg.get("waypoint_epsilon_px", 3.0))

    prepared: list[_PreparedProposal] = []
    for prop in proposals:
        norm_lbl = normalize_defect_label(prop.label)
        mask = _rasterize_proposal_mask(prop, (h, w), silhouette_bool)
        area = int(np.count_nonzero(mask))
        if area < min_area_px:
            continue
        is_exempt = _is_large_exempt(norm_lbl, large_ok_labels)
        is_crazing = norm_lbl == "crazing"
        if is_crazing:
            eff_max_frac = max_exempt_hide_frac if is_flat_hide else 0.15
        elif is_exempt:
            eff_max_frac = 0.25 if is_flat_hide else 0.12
        elif norm_lbl == "hole":
            eff_max_frac = 0.05
        else:
            eff_max_frac = max_defect_hide_frac
        if (area / hide_area) > eff_max_frac:
            continue
        prepared.append(
            _PreparedProposal(
                proposal=prop,
                norm_label=norm_lbl,
                mask=mask,
                box_xyxy=_tight_box_from_mask(mask),
                area_px=area,
            )
        )

    if not prepared:
        return []

    clusters = _cluster_proposals(prepared, cluster_iou, cluster_contain)
    spatial_cluster_indices: set[int] = set()
    if merge_crack_clusters:
        clusters, spatial_cluster_indices = _merge_spatial_defect_clusters(
            clusters,
            gap_px=eff_gap_px,
            min_members=cluster_min_members,
        )

    # Precompute image-wide true CIE Lab, gradient magnitude, and hide edge distance map once.
    lab_image = cv2.cvtColor(image_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    dist_to_edge = (
        cv2.distanceTransform(silhouette_bool.astype(np.uint8), cv2.DIST_L2, 3)
        if np.any(~silhouette_bool)
        else None
    )

    amap_norm: np.ndarray | None = None
    if anomaly_map is not None:
        amap_arr = np.asarray(anomaly_map, dtype=np.float32)
        if amap_arr.shape[:2] != (h, w):
            amap_arr = cv2.resize(amap_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        amap_norm = amap_arr

    accepted: list[RefinedDefect] = []
    for c_idx, cluster in enumerate(clusters):
        sources = sorted({item.proposal.source for item in cluster})
        is_spatial = c_idx in spatial_cluster_indices
        # Preliminary shape estimate from highest-priority mask (or cluster area mask).
        if is_spatial:
            prelim_mask = _build_cluster_area_mask(
                cluster,
                silhouette_bool=silhouette_bool,
                gap_px=eff_gap_px,
                pad_px=eff_pad_px,
            )
        else:
            prelim_mask = _select_cluster_mask(
                cluster,
                chosen_label=cluster[0].norm_label,
                silhouette_bool=silhouette_bool,
                hide_area=hide_area,
                max_defect_hide_frac=max_defect_hide_frac,
                large_ok_labels=large_ok_labels,
            )
        shape = _shape_metrics(prelim_mask)
        prelim_stats = _compute_local_contrast_stats(
            lab_image=lab_image,
            grad_mag=grad_mag,
            mask=prelim_mask,
            silhouette_bool=silhouette_bool,
            dist_to_edge=dist_to_edge,
            anomaly_map=amap_norm,
        )
        chosen_label, fused_conf, vote_breakdown = _arbitrate_label(
            cluster, shape, stats_hint=prelim_stats, is_spatial_cluster=is_spatial
        )
        use_cluster_area = is_spatial or (chosen_label == "crazing")
        if use_cluster_area:
            final_mask = (
                prelim_mask
                if is_spatial
                else _build_cluster_area_mask(
                    cluster,
                    silhouette_bool=silhouette_bool,
                    gap_px=eff_gap_px,
                    pad_px=eff_pad_px,
                )
            )
        else:
            final_mask = _select_cluster_mask(
                cluster,
                chosen_label=chosen_label,
                silhouette_bool=silhouette_bool,
                hide_area=hide_area,
                max_defect_hide_frac=max_defect_hide_frac,
                large_ok_labels=large_ok_labels,
            )
        if np.array_equal(final_mask, prelim_mask):
            stats = prelim_stats
        else:
            shape = _shape_metrics(final_mask)
            stats = _compute_local_contrast_stats(
                lab_image=lab_image,
                grad_mag=grad_mag,
                mask=final_mask,
                silhouette_bool=silhouette_bool,
                dist_to_edge=dist_to_edge,
                anomaly_map=amap_norm,
            )

        area_px, centroid_px, box_xyxy, waypoints_px = _extract_interior_geometry(
            final_mask, waypoint_epsilon_px=waypoint_epsilon_px
        )
        if area_px < min_area_px:
            continue

        passed, gate_reason = _passes_false_positive_gate(
            label=chosen_label,
            fused_conf=fused_conf,
            sources=sources,
            cluster=cluster,
            area_px=area_px,
            hide_area=hide_area,
            stats=stats,
            shape=shape,
            is_flat_hide=is_flat_hide,
            has_anomaly_map=(amap_norm is not None),
            cfg=cfg,
            image_area=h * w,
            is_spatial_cluster=use_cluster_area,
        )
        if not passed:
            continue

        accepted.append(
            RefinedDefect(
                defect_id=0,  # renumbered after confidence sort
                label=chosen_label,
                confidence=round(float(fused_conf), 4),
                box_xyxy=box_xyxy,
                mask=final_mask,
                area_px=area_px,
                centroid_px=centroid_px,
                sources=sources,
                waypoints_px=waypoints_px,
                metadata={
                    "gate_reason": gate_reason,
                    "is_cluster_area": bool(use_cluster_area),
                    "cluster_member_count": len(cluster),
                    "vote_breakdown": {k: round(float(v), 4) for k, v in vote_breakdown.items()},
                    "raw_labels": sorted({item.proposal.label for item in cluster}),
                    "contrast": {k: round(float(v), 3) for k, v in stats.items()},
                    "shape": {k: round(float(v), 3) for k, v in shape.items()},
                },
            )
        )

    # Final spatial deduplication if two distinct clusters ended up overlapping after
    # mask selection (keep higher confidence).
    accepted.sort(key=lambda d: d.confidence, reverse=True)
    deduped: list[RefinedDefect] = []
    for cand in accepted:
        duplicate = False
        for kept in deduped:
            if (
                compute_mask_iou(cand.mask, kept.mask) >= 0.55
                or compute_mask_containment(cand.mask, kept.mask) >= 0.80
            ):
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)

    final_defects = _suppress_collinear_belt_holes(
        deduped,
        silhouette_bool=silhouette_bool,
        image_shape=(h, w),
        hide_area=hide_area,
        is_flat_hide=is_flat_hide,
    )
    for idx, defect in enumerate(final_defects, start=1):
        defect.defect_id = idx

    return final_defects
