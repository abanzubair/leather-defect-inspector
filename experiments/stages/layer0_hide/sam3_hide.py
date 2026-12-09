"""Universal Layer-0 hide segmentation using Meta SAM 3 text-prompted concepts."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import HideSegmentationResult
from experiments.stages.layer0_hide.sam2_hide import (
    Sam2HideSegmenter,
    _cast_inputs,
    build_full_frame_result,
    detect_full_frame_hide,
)
from experiments.stages.layer0_hide._classical_mask import (
    fill_outer_contour,
)

DEFAULT_SAM3_HIDE_PROMPTS: tuple[str, ...] = (
    "leather hide",
    "leather sheet",
    "leather bag",
    "leather belt",
    "leather panel",
)


class Sam3HideSegmenter:
    """Text-prompted Layer-0 leather hide segmenter powered by ``facebook/sam3``."""

    method_name = "sam3_hide"

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        prompts: tuple[str, ...] | list[str] = DEFAULT_SAM3_HIDE_PROMPTS,
        threshold: float = 0.18,
        mask_threshold: float = 0.50,
        device: str | torch.device | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.prompts = tuple(prompts)
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.local_files_only = local_files_only

        self._processor: Any | None = None
        self._model: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._processor = Sam3Processor.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        self._model = (
            Sam3Model.from_pretrained(
                self.model_id,
                dtype=self.dtype,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    @staticmethod
    def _is_enclosing_background_mask(
        outer_mask: np.ndarray,
        inner_masks: list[np.ndarray],
        lab_small: np.ndarray,
    ) -> bool:
        """Return True if ``outer_mask`` wraps a uniform belt/table around smaller hide mask(s)."""
        h, w = outer_mask.shape[:2]
        outer_area = int(np.count_nonzero(outer_mask))
        if outer_area < 0.30 * float(max(1, h * w)) or not inner_masks:
            return False

        om_s = cv2.resize(outer_mask.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0
        im_s = np.zeros((128, 128), dtype=bool)
        for im in inner_masks:
            im_s |= cv2.resize(im.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0

        ring_s = om_s & (~im_s)
        if int(ring_s.sum()) < 0.35 * max(1, int(om_s.sum())) or int(im_s.sum()) < 16:
            return False

        inner_med = np.median(lab_small[im_s], axis=0)
        ring_px = lab_small[ring_s]
        ring_med = np.median(ring_px, axis=0)
        ring_l_std = float(np.std(ring_px[:, 0]))
        d = inner_med - ring_med
        lab_diff = float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))

        imm_outer = cv2.dilate(im_s.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        imm_ring = imm_outer & (~im_s) & om_s
        if int(imm_ring.sum()) >= 16:
            imm_med = np.median(lab_small[imm_ring], axis=0)
            di = inner_med - imm_med
            if float(np.sqrt(0.5 * di[0] ** 2 + di[1] ** 2 + di[2] ** 2)) < 3.2:
                return False

        ys, xs = np.nonzero(om_s)
        if ys.size == 0:
            return False
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        border_touches = sum([x0 <= 10, x1 >= 117, y0 <= 10, y1 >= 117])
        spans_opposite = (x0 <= 10 and x1 >= 117) or (y0 <= 10 and y1 >= 117)
        return (
            ring_l_std <= 12.0
            and ((spans_opposite and lab_diff >= 3.5) or (border_touches >= 3 and lab_diff >= 5.0))
        )

    def _query_prompts(
        self,
        pil_img: Image.Image,
        image_rgb: np.ndarray,
        height: int,
        width: int,
    ) -> tuple[np.ndarray | None, float, str]:
        """Run SAM 3 across candidate leather concept prompts, reusing vision embeds."""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        img_area = float(max(1, height * width))
        vision_embeds = None
        candidates: list[tuple[float, np.ndarray, str, int]] = []

        for prompt in self.prompts:
            if vision_embeds is None:
                inputs = self._processor(images=pil_img, text=prompt, return_tensors="pt")
                inputs = _cast_inputs(dict(inputs), self.device, self.dtype)
                with torch.no_grad():
                    try:
                        vision_embeds = self._model.get_vision_features(
                            pixel_values=inputs["pixel_values"]
                        )
                        out = self._model(
                            vision_embeds=vision_embeds,
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs.get("attention_mask"),
                        )
                    except Exception:
                        vision_embeds = None
                        out = self._model(**inputs)
            else:
                text_inputs = self._processor(text=prompt, return_tensors="pt")
                text_inputs = _cast_inputs(dict(text_inputs), self.device, self.dtype)
                with torch.no_grad():
                    out = self._model(
                        vision_embeds=vision_embeds,
                        input_ids=text_inputs["input_ids"],
                        attention_mask=text_inputs.get("attention_mask"),
                    )

            res = self._processor.post_process_instance_segmentation(
                out,
                threshold=self.threshold,
                mask_threshold=self.mask_threshold,
                target_sizes=[(height, width)],
            )[0]

            scores = res["scores"].detach().cpu().tolist()
            masks = res["masks"].detach().cpu().numpy()

            for idx, score in enumerate(scores):
                cand_mask = (masks[idx] > 0).astype(np.uint8)
                area_px = int(np.count_nonzero(cand_mask))
                area_frac = float(area_px) / img_area
                if area_frac < 0.02 or area_frac > 0.90:
                    continue
                candidates.append((float(score), cand_mask, prompt, area_px))

        if not candidates:
            return None, 0.0, ""

        candidates.sort(key=lambda c: c[0], reverse=True)
        small_rgb = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
        lab_small = cv2.cvtColor(small_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

        def _mask_contain(outer_m: np.ndarray, inner_m: np.ndarray, inner_area: int) -> float:
            if inner_area <= 0:
                return 0.0
            inter = int(np.count_nonzero((outer_m > 0) & (inner_m > 0)))
            return float(inter) / float(inner_area)

        def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
            inter = int(np.count_nonzero((a > 0) & (b > 0)))
            if inter == 0:
                return 0.0
            union = int(np.count_nonzero((a > 0) | (b > 0)))
            return float(inter) / float(max(1, union))

        # Reject large enclosing belt/table masks (including masks with cutout holes)
        # that wrap smaller leather pieces.
        filtered = list(candidates)
        for cand_score, cand_mask, _, _ in candidates:
            filled_outer = fill_outer_contour(cand_mask)
            filled_area = int(np.count_nonzero(filled_outer))
            if filled_area / img_area < 0.30:
                continue
            contained_inner = [
                im
                for sc, im, _, in_area in candidates
                if im is not cand_mask
                and sc >= max(0.18, cand_score - 0.40)
                and in_area <= 0.42 * filled_area
                and _mask_contain(filled_outer, im, in_area) >= 0.80
            ]
            if contained_inner and self._is_enclosing_background_mask(
                filled_outer, contained_inner, lab_small
            ):
                filtered = [c for c in filtered if c[1] is not cand_mask]

        if not filtered:
            filtered = candidates

        best_score, best_mask, best_prompt, best_area = filtered[0]
        combined_mask = best_mask.copy()

        best_s = cv2.resize(best_mask, (128, 128), interpolation=cv2.INTER_NEAREST) > 0
        best_med = np.median(lab_small[best_s], axis=0) if np.any(best_s) else None

        # Union additional disjoint leather pieces of comparable appearance.
        for sc, cand_mask, cand_prompt, area_px in filtered[1:]:
            if sc < max(0.18, best_score - 0.15):
                continue
            if cand_prompt != best_prompt:
                continue
            if area_px < max(0.015 * img_area, 0.20 * best_area):
                continue
            if _mask_iou(combined_mask, cand_mask) >= 0.20 or _mask_contain(combined_mask, cand_mask, area_px) >= 0.40:
                continue
            c_s = cv2.resize(cand_mask, (128, 128), interpolation=cv2.INTER_NEAREST) > 0
            if not np.any(c_s):
                continue
            rgb_px = small_rgb[c_s].astype(np.int16)
            if float(np.median(rgb_px[:, 1] - rgb_px[:, 0])) > 20.0:
                continue
            if best_med is not None:
                c_med = np.median(lab_small[c_s], axis=0)
                d = c_med - best_med
                if float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2)) > 10.0:
                    continue
            combined_mask |= cand_mask

        return combined_mask, best_score, best_prompt

    def segment(self, image_rgb: np.ndarray) -> HideSegmentationResult:
        """Segment the leather hide from ``image_rgb`` using SAM 3."""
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
        raw_mask, score, prompt_used = self._query_prompts(pil_img, rgb, h, w)

        if raw_mask is None or raw_mask.sum() < 0.01 * total_px:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats={**ff_stats, "empty_fallback": True},
            )

        hide_mask = Sam2HideSegmenter._keep_leather_components(raw_mask, rgb)
        silhouette_mask = (fill_outer_contour(hide_mask) > 0).astype(np.uint8)
        hole_candidates_mask = ((silhouette_mask > 0) & (hide_mask == 0)).astype(np.uint8)

        silhouette_frac = float(silhouette_mask.sum()) / float(total_px)
        if silhouette_frac >= 0.96 and ff_stats["perim_diff_frac"] < 0.20:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats={**ff_stats, "post_full_frame": True},
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return HideSegmentationResult(
            hide_mask=hide_mask,
            silhouette_mask=silhouette_mask,
            hole_candidates_mask=hole_candidates_mask,
            is_full_frame=False,
            method=self.method_name,
            confidence=float(np.clip(score, 0.0, 1.0)),
            latency_ms=latency_ms,
            metadata={
                "sam3_prompt": prompt_used,
                "sam3_score": float(score),
                "hide_area_frac": float(hide_mask.sum()) / float(total_px),
                "silhouette_area_frac": silhouette_frac,
                "hole_candidate_px": int(hole_candidates_mask.sum()),
                "full_frame_guard": ff_stats,
            },
        )

    def unload(self) -> None:
        """Unload SAM 3 weights and release accelerator memory."""
        self._model = None
        self._processor = None
        clear_device_cache(self.device)
