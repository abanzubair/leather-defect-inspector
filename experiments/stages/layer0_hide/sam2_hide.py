"""Universal Layer-0 hide segmentation using GroundingDINO-tiny + SAM 2.1 tiny."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import HideSegmentationResult
from experiments.stages.layer0_hide._classical_mask import (
    fill_outer_contour,
    largest_connected_component,
)

DEFAULT_GDINO_PROMPT = (
    "leather hide. leather sheet. leather bag. leather belt. leather panel."
)


def detect_full_frame_hide(
    image_rgb: np.ndarray,
    max_band_dist: float = 12.0,
    max_perim_diff: float = 0.16,
) -> tuple[bool, dict[str, float]]:
    """Detect full-frame macro leather crops with no distinct outer background.

    Compares four inset perimeter strips (skipping 1-4% HUD/border overlays)
    against the central core in CIE Lab space, plus pairwise differences across
    strips so off-center leather straps/items on a sheet are not misclassified
    as full-frame leather.
    """
    small = cv2.resize(
        np.asarray(image_rgb, dtype=np.uint8),
        (256, 256),
        interpolation=cv2.INTER_AREA,
    )
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    center = lab[76:180, 76:180].reshape(-1, 3)
    center_med = np.median(center, axis=0)

    bands = [
        lab[10:24, 16:240].reshape(-1, 3),    # top (inset past HUD)
        lab[232:246, 16:240].reshape(-1, 3),  # bottom
        lab[16:240, 10:24].reshape(-1, 3),    # left
        lab[16:240, 232:246].reshape(-1, 3),  # right
    ]
    band_meds = [np.median(b, axis=0) for b in bands]

    def _lab_dist(p1: np.ndarray, p2: np.ndarray) -> float:
        d = p1 - p2
        return float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))

    center_dists = [_lab_dist(bm, center_med) for bm in band_meds]
    pairwise_dists = [
        _lab_dist(band_meds[i], band_meds[j])
        for i in range(len(band_meds))
        for j in range(i + 1, len(band_meds))
    ]
    max_center_dist = max(center_dists)
    max_pairwise_dist = max(pairwise_dists) if pairwise_dists else 0.0

    perim_mask = np.ones((256, 256), dtype=bool)
    perim_mask[28:228, 28:228] = False
    perim_mask[:10, :] = False
    perim_mask[-10:, :] = False
    perim_mask[:, :10] = False
    perim_mask[:, -10:] = False

    perim_px = lab[perim_mask]
    perim_dist = np.sqrt(
        0.5 * (perim_px[:, 0] - center_med[0]) ** 2
        + (perim_px[:, 1] - center_med[1]) ** 2
        + (perim_px[:, 2] - center_med[2]) ** 2
    )
    perim_diff_frac = float((perim_dist > 14.0).mean())

    is_full = (
        max_center_dist < max_band_dist
        and max_pairwise_dist < (max_band_dist + 4.0)
        and perim_diff_frac < max_perim_diff
    )
    stats = {
        "max_band_dist": float(max_center_dist),
        "max_pairwise_band_dist": float(max_pairwise_dist),
        "perim_diff_frac": float(perim_diff_frac),
    }
    return is_full, stats


def _analyze_closeup_leather(
    image_rgb: np.ndarray,
) -> tuple[bool, np.ndarray, list[list[float]], list[list[float]], dict[str, float]]:
    """Detect whether the central 60% is uniform leather and propose fg/bg anchor points.

    Used as a sanity rescue when ``detect_full_frame_hide`` returns False due to
    a small border table strip, shadow gradient, folded edge, or hand, causing
    SAM 2.1 to lock onto the tiny border object instead of the leather sheet.
    """
    h, w = image_rgb.shape[:2]
    small = cv2.resize(
        np.asarray(image_rgb, dtype=np.uint8),
        (256, 256),
        interpolation=cv2.INTER_AREA,
    )
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    core = lab[51:205, 51:205].reshape(-1, 3)
    center_med = np.median(core, axis=0)

    core_dist = np.sqrt(
        0.5 * (core[:, 0] - center_med[0]) ** 2
        + (core[:, 1] - center_med[1]) ** 2
        + (core[:, 2] - center_med[2]) ** 2
    )
    core_l_std = float(np.std(core[:, 0]))
    core_p90_dist = float(np.percentile(core_dist, 90))
    core_far_frac = float((core_dist > 14.0).mean())

    full_dist = np.sqrt(
        0.5 * (lab[..., 0] - center_med[0]) ** 2
        + (lab[..., 1] - center_med[1]) ** 2
        + (lab[..., 2] - center_med[2]) ** 2
    )
    full_match_frac = float((full_dist <= 16.0).mean())

    is_uniform = bool(
        core_l_std <= 10.5
        and core_p90_dist <= 12.0
        and core_far_frac <= 0.06
        and full_match_frac >= 0.55
    )

    fg_points: list[list[float]] = []
    for fx_n, fy_n in ((0.50, 0.50), (0.35, 0.35), (0.65, 0.35), (0.35, 0.65), (0.65, 0.65)):
        px_s = int(round(fx_n * 255))
        py_s = int(round(fy_n * 255))
        if float(full_dist[py_s, px_s]) <= 12.0:
            fg_points.append([fx_n * w, fy_n * h])
    if not fg_points:
        fg_points = [[0.50 * w, 0.50 * h]]

    # Sample up to 4 well-separated outlier border points as negative anchors.
    border_mask = np.ones((256, 256), dtype=bool)
    border_mask[32:224, 32:224] = False
    by, bx = np.where(border_mask & (full_dist >= 18.0))
    neg_points: list[list[float]] = []
    if by.size > 0:
        order = np.argsort(full_dist[by, bx])[::-1]
        for idx in order:
            px = float((bx[idx] + 0.5) * w / 256.0)
            py = float((by[idx] + 0.5) * h / 256.0)
            if all(abs(px - ox) + abs(py - oy) > 0.18 * min(h, w) for ox, oy in neg_points):
                neg_points.append([px, py])
                if len(neg_points) >= 4:
                    break

    stats = {
        "closeup_core_l_std": round(core_l_std, 3),
        "closeup_core_p90_dist": round(core_p90_dist, 3),
        "closeup_core_far_frac": round(core_far_frac, 4),
        "closeup_full_match_frac": round(full_match_frac, 4),
    }
    return is_uniform, center_med, fg_points, neg_points, stats


def build_full_frame_result(
    image_shape: tuple[int, int],
    method: str,
    latency_ms: float,
    stats: dict[str, Any] | None = None,
) -> HideSegmentationResult:
    """Construct a full-frame ``HideSegmentationResult`` with all-ones hide mask."""
    h, w = image_shape[:2]
    ones = np.ones((h, w), dtype=np.uint8)
    zeros = np.zeros((h, w), dtype=np.uint8)
    meta: dict[str, Any] = {"full_frame_guard": stats or {}}
    return HideSegmentationResult(
        hide_mask=ones,
        silhouette_mask=ones.copy(),
        hole_candidates_mask=zeros,
        is_full_frame=True,
        method=method,
        confidence=1.0,
        latency_ms=latency_ms,
        metadata=meta,
    )


def _estimate_salient_foreground_point(image_rgb: np.ndarray) -> tuple[float, float]:
    """Estimate a foreground point by comparing pixels against corner medians."""
    h, w = image_rgb.shape[:2]
    small = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    # Sample slightly inset corners to avoid 1-4% HUD/watermark strips.
    corners = np.concatenate(
        [
            lab[6:16, 6:16].reshape(-1, 3),
            lab[6:16, 112:122].reshape(-1, 3),
            lab[112:122, 6:16].reshape(-1, 3),
            lab[112:122, 112:122].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(corners, axis=0)
    dist = np.sqrt(
        0.5 * (lab[..., 0] - bg_med[0]) ** 2
        + (lab[..., 1] - bg_med[1]) ** 2
        + (lab[..., 2] - bg_med[2]) ** 2
    )
    # Weight slightly toward the image center.
    yy, xx = np.mgrid[0:128, 0:128]
    center_prior = np.exp(-(((xx - 64.0) / 48.0) ** 2 + ((yy - 64.0) / 48.0) ** 2))
    score = dist * center_prior
    peak_y, peak_x = np.unravel_index(int(np.argmax(score)), score.shape)
    return float((peak_x + 0.5) * w / 128.0), float((peak_y + 0.5) * h / 128.0)


def _sample_patch_lab(lab: np.ndarray, cx: float, cy: float, radius: int = 8) -> np.ndarray:
    h, w = lab.shape[:2]
    x0 = max(0, int(round(cx)) - radius)
    x1 = min(w, int(round(cx)) + radius + 1)
    y0 = max(0, int(round(cy)) - radius)
    y1 = min(h, int(round(cy)) + radius + 1)
    patch = lab[y0:y1, x0:x1].reshape(-1, 3)
    return np.median(patch, axis=0) if len(patch) else lab[min(h - 1, max(0, int(cy))), min(w - 1, max(0, int(cx)))]


def _build_fg_bg_points(
    image_rgb: np.ndarray,
) -> tuple[tuple[float, float], list[list[float]], np.ndarray]:
    """Return salient foreground point, background-contrasting corner points, and small Lab."""
    h, w = image_rgb.shape[:2]
    fx, fy = _estimate_salient_foreground_point(image_rgb)
    small = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    lab_small = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    fg_lab = _sample_patch_lab(lab_small, fx * 128.0 / max(1, w), fy * 128.0 / max(1, h), radius=5)

    raw_corners = [
        [0.04 * w, 0.06 * h],
        [0.96 * w, 0.06 * h],
        [0.04 * w, 0.94 * h],
        [0.96 * w, 0.94 * h],
    ]
    neg_corners: list[list[float]] = []
    for cx, cy in raw_corners:
        c_lab = _sample_patch_lab(lab_small, cx * 128.0 / max(1, w), cy * 128.0 / max(1, h), radius=4)
        d = c_lab - fg_lab
        dist = float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))
        if dist >= 14.0:
            neg_corners.append([cx, cy])

    return (fx, fy), neg_corners, lab_small


def _cast_inputs(inputs: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device)
            if torch.is_floating_point(v):
                v = v.to(dtype)
        moved[k] = v
    return moved


class Sam2HideSegmenter:
    """Isolate any-color leather hides/items using GroundingDINO-tiny + SAM 2.1."""

    method_name = "sam2_hide"

    def __init__(
        self,
        sam2_model_id: str = "facebook/sam2.1-hiera-tiny",
        grounding_dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
        prompt: str = DEFAULT_GDINO_PROMPT,
        box_threshold: float = 0.22,
        text_threshold: float = 0.20,
        device: str | torch.device | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.sam2_model_id = sam2_model_id
        self.grounding_dino_model_id = grounding_dino_model_id
        self.prompt = prompt
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.local_files_only = local_files_only

        self._gdino_processor: Any | None = None
        self._gdino_model: Any | None = None
        self._sam2_processor: Any | None = None
        self._sam2_model: Any | None = None

    def _ensure_gdino_loaded(self) -> None:
        if self._gdino_model is not None:
            return
        self._gdino_processor = AutoProcessor.from_pretrained(
            self.grounding_dino_model_id,
            local_files_only=self.local_files_only,
        )
        self._gdino_model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                self.grounding_dino_model_id,
                dtype=self.dtype,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    def _ensure_sam2_loaded(self) -> None:
        if self._sam2_model is not None:
            return
        self._sam2_processor = Sam2Processor.from_pretrained(
            self.sam2_model_id,
            local_files_only=self.local_files_only,
        )
        self._sam2_model = (
            Sam2Model.from_pretrained(
                self.sam2_model_id,
                dtype=self.dtype,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    @staticmethod
    def _is_enclosing_background_box(
        outer_box: list[float],
        inner_boxes: list[list[float]],
        lab_small: np.ndarray,
        height: int,
        width: int,
    ) -> bool:
        """Return True if ``outer_box`` wraps a uniform belt/table around smaller hide box(es)."""
        ox1, oy1, ox2, oy2 = outer_box
        outer_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
        img_area = float(max(1, height * width))
        if outer_area / img_area < 0.30 or not inner_boxes:
            return False

        sh, sw = lab_small.shape[:2]
        sx, sy = sw / float(max(1, width)), sh / float(max(1, height))
        outer_mask = np.zeros((sh, sw), dtype=bool)
        ix1_o = max(0, int(round(ox1 * sx)))
        iy1_o = max(0, int(round(oy1 * sy)))
        ix2_o = min(sw, int(round(ox2 * sx)))
        iy2_o = min(sh, int(round(oy2 * sy)))
        outer_mask[iy1_o:iy2_o, ix1_o:ix2_o] = True

        inner_mask = np.zeros((sh, sw), dtype=bool)
        for bx1, by1, bx2, by2 in inner_boxes:
            inner_mask[
                max(0, int(round(by1 * sy))) : min(sh, int(round(by2 * sy))),
                max(0, int(round(bx1 * sx))) : min(sw, int(round(bx2 * sx))),
            ] = True

        ring_mask = outer_mask & (~inner_mask)
        if int(ring_mask.sum()) < 0.35 * max(1, int(outer_mask.sum())) or int(inner_mask.sum()) < 16:
            return False

        inner_med = np.median(lab_small[inner_mask], axis=0)
        ring_px = lab_small[ring_mask]
        ring_med = np.median(ring_px, axis=0)
        ring_l_std = float(np.std(ring_px[:, 0]))
        d = inner_med - ring_med
        lab_diff = float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))

        # Check the immediate border around inner_boxes inside outer_box so a sub-crop
        # inside a single large hide (e.g. test4, onBed) is not mistaken for a belt.
        imm_outer = cv2.dilate(inner_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        imm_ring = imm_outer & (~inner_mask) & outer_mask
        if int(imm_ring.sum()) >= 16:
            imm_med = np.median(lab_small[imm_ring], axis=0)
            di = inner_med - imm_med
            imm_diff = float(np.sqrt(0.5 * di[0] ** 2 + di[1] ** 2 + di[2] ** 2))
            if imm_diff < 3.2:
                return False

        border_touches = sum(
            [
                ox1 <= 0.08 * width,
                ox2 >= 0.92 * width,
                oy1 <= 0.08 * height,
                oy2 >= 0.92 * height,
            ]
        )
        spans_opposite_axes = (
            (ox1 <= 0.08 * width and ox2 >= 0.92 * width)
            or (oy1 <= 0.08 * height and oy2 >= 0.92 * height)
        )
        return (
            ring_l_std <= 12.0
            and ((spans_opposite_axes and lab_diff >= 3.5) or (border_touches >= 3 and lab_diff >= 5.0))
        )

    def _detect_hide_boxes(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        height: int,
        width: int,
    ) -> tuple[list[list[float]], float, str]:
        """Run GroundingDINO-tiny to locate leather hide/item bounding box(es)."""
        self._ensure_gdino_loaded()
        assert self._gdino_processor is not None and self._gdino_model is not None

        inputs = self._gdino_processor(images=pil_img, text=self.prompt, return_tensors="pt")
        inputs = _cast_inputs(dict(inputs), self.device, self.dtype)
        with torch.no_grad():
            outputs = self._gdino_model(**inputs)

        results = self._gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.get("input_ids"),
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )[0]

        scores = results["scores"].detach().cpu().tolist()
        boxes = results["boxes"].detach().cpu().tolist()
        labels = results.get("text_labels", results.get("labels", [""] * len(scores)))

        img_area = float(height * width)
        candidates: list[tuple[float, list[float], str]] = []
        for score, box, label in zip(scores, boxes, labels):
            x1, y1, x2, y2 = [float(v) for v in box]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_frac = box_area / max(1.0, img_area)
            # Reject tiny specks and near-full-frame boxes (table+hide or tarp+hide).
            if area_frac < 0.03 or area_frac > 0.88:
                continue
            candidates.append((float(score), [x1, y1, x2, y2], f"{label}:{score:.2f}"))

        if not candidates:
            return [], 0.0, "fallback_point"

        candidates.sort(key=lambda item: item[0], reverse=True)
        small = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
        lab_small = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

        def _box_contain(outer: list[float], inner: list[float]) -> float:
            ix1 = max(outer[0], inner[0])
            iy1 = max(outer[1], inner[1])
            ix2 = min(outer[2], inner[2])
            iy2 = min(outer[3], inner[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            in_area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
            return inter / in_area

        def _box_iou(a: list[float], b: list[float]) -> float:
            ix1 = max(a[0], b[0])
            iy1 = max(a[1], b[1])
            ix2 = min(a[2], b[2])
            iy2 = min(a[3], b[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                return 0.0
            aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
            ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            return inter / max(1.0, aa + ab - inter)

        # Reject large conveyor-belt / table enclosures that strictly contain smaller leather items.
        filtered = list(candidates)
        for cand_score, cand_box, cand_desc in candidates:
            outer_area = (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1])
            if outer_area / max(1.0, img_area) < 0.30:
                continue
            contained_inner = [
                ib
                for sc, ib, _ in candidates
                if ib is not cand_box
                and sc >= max(0.20, cand_score - 0.22)
                and _box_contain(cand_box, ib) >= 0.80
                and ((ib[2] - ib[0]) * (ib[3] - ib[1])) <= 0.42 * outer_area
            ]
            if contained_inner and self._is_enclosing_background_box(
                cand_box, contained_inner, lab_small, height, width
            ):
                filtered = [c for c in filtered if c[1] is not cand_box]

        if not filtered:
            filtered = candidates

        best_score, best_box, best_desc = filtered[0]
        selected_boxes = [best_box]
        best_area = max(1.0, (best_box[2] - best_box[0]) * (best_box[3] - best_box[1]))

        # Collect additional disjoint leather pieces of comparable appearance on the same surface.
        sx, sy = 128.0 / float(max(1, width)), 128.0 / float(max(1, height))
        best_patch = lab_small[
            max(0, int(round(best_box[1] * sy))) : min(128, int(round(best_box[3] * sy))),
            max(0, int(round(best_box[0] * sx))) : min(128, int(round(best_box[2] * sx))),
        ]
        best_med = np.median(best_patch.reshape(-1, 3), axis=0) if best_patch.size else None

        for cand_score, cand_box, _ in filtered[1:]:
            if cand_score < max(0.22, best_score - 0.20):
                continue
            cand_area = (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1])
            if cand_area < 0.25 * best_area:
                continue
            if any(_box_iou(cand_box, sb) >= 0.15 or _box_contain(sb, cand_box) >= 0.40 for sb in selected_boxes):
                continue
            if best_med is not None:
                c_patch = lab_small[
                    max(0, int(round(cand_box[1] * sy))) : min(128, int(round(cand_box[3] * sy))),
                    max(0, int(round(cand_box[0] * sx))) : min(128, int(round(cand_box[2] * sx))),
                ]
                if c_patch.size:
                    c_med = np.median(c_patch.reshape(-1, 3), axis=0)
                    d = c_med - best_med
                    if float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2)) > 20.0:
                        continue
            selected_boxes.append(cand_box)

        return selected_boxes, best_score, best_desc

    def _run_sam2_prompt(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        box_xyxy: list[float] | None,
        fg_point: tuple[float, float],
        neg_points: list[list[float]],
    ) -> tuple[np.ndarray, float]:
        """Run a single SAM 2.1 forward pass with combined box + foreground/negative points."""
        self._ensure_sam2_loaded()
        assert self._sam2_processor is not None and self._sam2_model is not None

        h, w = image_rgb.shape[:2]
        pts = [[fg_point[0], fg_point[1]], *neg_points]
        lbls = [1] + [0] * len(neg_points)

        if box_xyxy is not None:
            proc_inputs = self._sam2_processor(
                images=pil_img,
                input_boxes=[[box_xyxy]],
                input_points=[[pts]],
                input_labels=[[lbls]],
                return_tensors="pt",
            )
            box_area = max(
                1.0,
                (box_xyxy[2] - box_xyxy[0]) * (box_xyxy[3] - box_xyxy[1]),
            )
        else:
            proc_inputs = self._sam2_processor(
                images=pil_img,
                input_points=[[pts]],
                input_labels=[[lbls]],
                return_tensors="pt",
            )
            box_area = float(h * w) * 0.5

        orig_sizes = proc_inputs["original_sizes"]
        model_inputs = _cast_inputs(dict(proc_inputs), self.device, self.dtype)
        with torch.no_grad():
            out = self._sam2_model(**model_inputs, multimask_output=True)

        masks = self._sam2_processor.post_process_masks(
            out.pred_masks.detach().cpu(),
            orig_sizes,
        )[0]  # shape: (1, 3, H, W)
        iou_scores = out.iou_scores.detach().float().cpu()[0, 0]  # shape: (3,)

        best_idx = int(torch.argmax(iou_scores))
        best_score = float(iou_scores[best_idx])
        best_mask = masks[0, best_idx].numpy().astype(np.uint8)

        for k in range(masks.shape[1]):
            cand_score = float(iou_scores[k])
            if cand_score >= best_score - 0.06:
                cand_mask = masks[0, k].numpy().astype(np.uint8)
                cand_area = float(cand_mask.sum())
                best_area = float(best_mask.sum())
                if best_area < 0.35 * box_area and cand_area >= 0.45 * box_area:
                    best_idx = k
                    best_mask = cand_mask
                    best_score = cand_score

        return best_mask, best_score

    def _run_sam2_multi_points(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        fg_points: list[list[float]],
        neg_points: list[list[float]],
    ) -> tuple[np.ndarray, float]:
        """Run SAM 2.1 with explicit multi-point foreground and negative anchors."""
        self._ensure_sam2_loaded()
        assert self._sam2_processor is not None and self._sam2_model is not None

        pts = [*fg_points, *neg_points]
        lbls = [1] * len(fg_points) + [0] * len(neg_points)
        proc_inputs = self._sam2_processor(
            images=pil_img,
            input_points=[[pts]],
            input_labels=[[lbls]],
            return_tensors="pt",
        )
        orig_sizes = proc_inputs["original_sizes"]
        model_inputs = _cast_inputs(dict(proc_inputs), self.device, self.dtype)
        with torch.no_grad():
            out = self._sam2_model(**model_inputs, multimask_output=True)

        masks = self._sam2_processor.post_process_masks(
            out.pred_masks.detach().cpu(),
            orig_sizes,
        )[0]
        iou_scores = out.iou_scores.detach().float().cpu()[0, 0]
        # Prefer the largest valid mask among high-scoring candidates for full-sheet close-ups.
        best_score = float(torch.max(iou_scores))
        best_idx = int(torch.argmax(iou_scores))
        best_mask = masks[0, best_idx].numpy().astype(np.uint8)
        best_area = float(best_mask.sum())
        for k in range(masks.shape[1]):
            cand_score = float(iou_scores[k])
            if cand_score >= best_score - 0.12:
                cand_mask = masks[0, k].numpy().astype(np.uint8)
                cand_area = float(cand_mask.sum())
                if cand_area > best_area:
                    best_idx = k
                    best_mask = cand_mask
                    best_score = cand_score
                    best_area = cand_area
        return best_mask, best_score

    @staticmethod
    def _validate_fg_mask(
        mask: np.ndarray,
        lab_small: np.ndarray,
        fg_point: tuple[float, float],
        neg_corners: list[list[float]],
    ) -> tuple[bool, list[list[float]]]:
        """Verify SAM2 mask captures foreground around ``fg_point`` without tarp/belt leak."""
        h, w = mask.shape[:2]
        fx_i = min(w - 1, max(0, int(round(fg_point[0]))))
        fy_i = min(h - 1, max(0, int(round(fg_point[1]))))
        r = max(4, min(h, w) // 40)
        fg_hit = bool(
            mask[max(0, fy_i - r) : min(h, fy_i + r + 1), max(0, fx_i - r) : min(w, fx_i + r + 1)].any()
        )
        if not fg_hit:
            return False, []

        if neg_corners:
            neg_hits = sum(
                1
                for cx, cy in neg_corners
                if mask[min(h - 1, max(0, int(round(cy)))), min(w - 1, max(0, int(round(cx))))] > 0
            )
            if neg_hits >= max(2, len(neg_corners)):
                return False, []

        # Guard against translucent tarp/sheet or conveyor belt leakage:
        # check rim vs fg_point Lab when mask > 55%, OR > 35% and spanning opposite borders.
        area_frac = float(mask.mean())
        ys, xs = np.nonzero(mask)
        spans_opposite_edges = False
        if ys.size > 0:
            spans_opposite_edges = (
                (int(ys.min()) <= int(0.05 * h) and int(ys.max()) >= int(0.95 * h))
                or (int(xs.min()) <= int(0.05 * w) and int(xs.max()) >= int(0.95 * w))
            )
        if area_frac > 0.55 or (area_frac > 0.35 and spans_opposite_edges):
            m_small = cv2.resize(mask.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0
            eroded = cv2.erode(m_small.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            rim = m_small & (~eroded)
            if int(rim.sum()) >= 50 and int(eroded.sum()) >= 50:
                fg_med = _sample_patch_lab(lab_small, fg_point[0] * 128.0 / max(1, w), fg_point[1] * 128.0 / max(1, h), radius=5)
                rim_px = lab_small[rim]
                rim_med = np.median(rim_px, axis=0)
                rim_l_std = float(np.std(rim_px[:, 0]))
                d = rim_med - fg_med
                rim_fg_dist = float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))
                if spans_opposite_edges and rim_l_std <= 10.0:
                    rim_thresh = 4.5
                elif spans_opposite_edges:
                    rim_thresh = 14.0
                else:
                    rim_thresh = 22.0
                if rim_fg_dist > rim_thresh:
                    # Sample up to 4 outer-rim points furthest from fg_med as extra negative points.
                    dists = np.sqrt(
                        0.5 * (lab_small[..., 0] - fg_med[0]) ** 2
                        + (lab_small[..., 1] - fg_med[1]) ** 2
                        + (lab_small[..., 2] - fg_med[2]) ** 2
                    )
                    rim_ys, rim_xs = np.where(rim)
                    order = np.argsort(dists[rim_ys, rim_xs])[::-1]
                    extra_neg: list[list[float]] = []
                    for idx in order:
                        px = float((rim_xs[idx] + 0.5) * w / 128.0)
                        py = float((rim_ys[idx] + 0.5) * h / 128.0)
                        if all(abs(px - ox) + abs(py - oy) > 0.18 * min(h, w) for ox, oy in extra_neg):
                            extra_neg.append([px, py])
                            if len(extra_neg) >= 4:
                                break
                    return False, extra_neg

        return True, []

    @staticmethod
    def _keep_leather_components(mask: np.ndarray, image_rgb: np.ndarray) -> np.ndarray:
        """Keep the primary hide and any co-located similar-appearance leather pieces."""
        binary = (np.asarray(mask) > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 2:
            return binary if num_labels == 2 else np.zeros_like(binary)

        h, w = binary.shape[:2]
        total_px = float(max(1, h * w))
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = 1 + int(np.argmax(areas))
        best_area = float(stats[best_idx, cv2.CC_STAT_AREA])
        if best_area == 0:
            return np.zeros_like(binary)

        small_rgb = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
        lab_small = cv2.cvtColor(small_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        lbl_small = cv2.resize(labels.astype(np.int32), (128, 128), interpolation=cv2.INTER_NEAREST)

        best_px = lab_small[lbl_small == best_idx]
        if best_px.size == 0:
            return (labels == best_idx).astype(np.uint8)
        best_med = np.median(best_px, axis=0)

        keep = (labels == best_idx)
        min_comp_area = max(0.015 * total_px, 0.18 * best_area)
        for lbl_id in range(1, num_labels):
            if lbl_id == best_idx:
                continue
            area = float(stats[lbl_id, cv2.CC_STAT_AREA])
            if area < min_comp_area:
                continue
            comp_mask_s = lbl_small == lbl_id
            if not np.any(comp_mask_s):
                continue
            rgb_px = small_rgb[comp_mask_s].astype(np.int16)
            # Exclude bright green tags / rulers.
            if float(np.median(rgb_px[:, 1] - rgb_px[:, 0])) > 20.0:
                continue
            comp_med = np.median(lab_small[comp_mask_s], axis=0)
            d = comp_med - best_med
            if float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2)) <= 20.0:
                keep |= (labels == lbl_id)

        return keep.astype(np.uint8)

    def _segment_with_sam2(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        box_xyxy: list[float] | None,
    ) -> tuple[np.ndarray, float]:
        """Prompt SAM 2.1 with box + foreground/corner points and validate against bg grab."""
        fg_point, neg_corners, lab_small = _build_fg_bg_points(image_rgb)
        if box_xyxy is not None:
            bx1, by1, bx2, by2 = box_xyxy
            if not (bx1 <= fg_point[0] <= bx2 and by1 <= fg_point[1] <= by2):
                fg_point = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
        best_mask, best_score = self._run_sam2_prompt(
            pil_img, image_rgb, box_xyxy, fg_point, neg_corners
        )
        comp = largest_connected_component(best_mask)
        valid, extra_neg = self._validate_fg_mask(comp, lab_small, fg_point, neg_corners)

        if not valid:
            # Retry with salient foreground + negative points (dropping any loose box).
            retry_mask, retry_score = self._run_sam2_prompt(
                pil_img, image_rgb, None, fg_point, neg_corners + extra_neg
            )
            retry_comp = largest_connected_component(retry_mask)
            retry_valid, _ = self._validate_fg_mask(retry_comp, lab_small, fg_point, neg_corners)
            if retry_valid or retry_comp.sum() > 0:
                return retry_mask, retry_score

        return best_mask, best_score

    def segment(self, image_rgb: np.ndarray) -> HideSegmentationResult:
        """Segment the leather hide from ``image_rgb`` using GroundingDINO + SAM 2.1."""
        t0 = time.perf_counter()
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        total_px = max(1, h * w)

        is_full, ff_stats = detect_full_frame_hide(rgb)
        if is_full:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats=ff_stats,
            )

        pil_img = Image.fromarray(rgb)
        boxes_xyxy, gdino_score, gdino_desc = self._detect_hide_boxes(pil_img, rgb, h, w)
        primary_box = boxes_xyxy[0] if boxes_xyxy else None

        if boxes_xyxy:
            union_mask = np.zeros((h, w), dtype=np.uint8)
            scores: list[float] = []
            for box in boxes_xyxy:
                m, s = self._segment_with_sam2(pil_img, rgb, box)
                union_mask |= (m > 0).astype(np.uint8)
                scores.append(float(s))
            raw_mask = union_mask
            sam2_iou = float(np.mean(scores)) if scores else 0.0
        else:
            raw_mask, sam2_iou = self._segment_with_sam2(pil_img, rgb, None)

        hide_mask = self._keep_leather_components(raw_mask, rgb)
        if hide_mask.sum() < 0.01 * total_px and primary_box is not None:
            # Retry with salient foreground/negative corner points if box prompt failed.
            raw_mask, sam2_iou = self._segment_with_sam2(pil_img, rgb, None)
            hide_mask = self._keep_leather_components(raw_mask, rgb)

        silhouette_mask = (fill_outer_contour(hide_mask) > 0).astype(np.uint8)
        hole_candidates_mask = ((silhouette_mask > 0) & (hide_mask == 0)).astype(np.uint8)

        silhouette_frac = float(silhouette_mask.sum()) / float(total_px)

        # Close-up hide rescue: if SAM 2 locked onto a tiny border strip/hand/flap
        # while the central 60% is uniform low-variance leather, re-prompt in center
        # or fall back to full-frame so the hide itself is never masked out.
        rescue_meta: dict[str, Any] = {}
        if silhouette_frac < 0.25:
            is_closeup, _, cu_fg, cu_neg, cu_stats = _analyze_closeup_leather(rgb)
            if is_closeup:
                rescue_raw, rescue_iou = self._run_sam2_multi_points(
                    pil_img, rgb, cu_fg, cu_neg
                )
                rescue_hide = self._keep_leather_components(rescue_raw, rgb)
                rescue_sil = (fill_outer_contour(rescue_hide) > 0).astype(np.uint8)
                rescue_frac = float(rescue_sil.sum()) / float(total_px)
                rescue_meta = {
                    **cu_stats,
                    "closeup_rescue_triggered": True,
                    "closeup_rescue_orig_frac": round(silhouette_frac, 4),
                    "closeup_rescue_new_frac": round(rescue_frac, 4),
                }
                if rescue_frac < 0.35 or (rescue_frac >= 0.94 and not cu_neg):
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    return build_full_frame_result(
                        (h, w),
                        method=self.method_name,
                        latency_ms=latency_ms,
                        stats={**ff_stats, **rescue_meta, "closeup_full_frame_fallback": True},
                    )
                hide_mask = rescue_hide
                silhouette_mask = rescue_sil
                hole_candidates_mask = ((silhouette_mask > 0) & (hide_mask == 0)).astype(np.uint8)
                silhouette_frac = rescue_frac
                sam2_iou = float(rescue_iou)

        # Post-segmentation full-frame guard: if SAM2 covers >= 96% and border diff is small.
        if silhouette_frac >= 0.96 and ff_stats["perim_diff_frac"] < 0.20:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats={**ff_stats, "post_full_frame": True},
            )

        if silhouette_mask.sum() == 0:
            # Last-resort fallback: full-frame mask so downstream stages still run.
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats={**ff_stats, "empty_fallback": True},
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = float(np.clip(0.5 * sam2_iou + 0.5 * (gdino_score if primary_box else sam2_iou), 0.0, 1.0))
        return HideSegmentationResult(
            hide_mask=hide_mask,
            silhouette_mask=silhouette_mask,
            hole_candidates_mask=hole_candidates_mask,
            is_full_frame=False,
            method=self.method_name,
            confidence=conf,
            latency_ms=latency_ms,
            metadata={
                "gdino_box": primary_box,
                "gdino_boxes": boxes_xyxy,
                "gdino_desc": gdino_desc,
                "sam2_iou": float(sam2_iou),
                "hide_area_frac": float(hide_mask.sum()) / float(total_px),
                "silhouette_area_frac": silhouette_frac,
                "hole_candidate_px": int(hole_candidates_mask.sum()),
                "full_frame_guard": ff_stats,
                **rescue_meta,
            },
        )

    def unload(self) -> None:
        """Unload GroundingDINO and SAM 2.1 weights and clear accelerator cache."""
        self._gdino_model = None
        self._gdino_processor = None
        self._sam2_model = None
        self._sam2_processor = None
        clear_device_cache(self.device)
