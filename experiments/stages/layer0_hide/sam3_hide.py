"""Universal Layer-0 hide segmentation using Meta SAM 3 text-prompted concepts."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import HideSegmentationResult
from experiments.stages.layer0_hide.sam2_hide import (
    _cast_inputs,
    build_full_frame_result,
    detect_full_frame_hide,
)
from experiments.stages.layer0_hide._classical_mask import (
    fill_outer_contour,
    largest_connected_component,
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
        threshold: float = 0.25,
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

    def _query_prompts(
        self,
        pil_img: Image.Image,
        height: int,
        width: int,
    ) -> tuple[np.ndarray | None, float, str]:
        """Run SAM 3 across candidate leather concept prompts, reusing vision embeds."""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        img_area = float(max(1, height * width))
        vision_embeds = None
        best_mask: np.ndarray | None = None
        best_rank = -1.0
        best_score = 0.0
        best_prompt = ""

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
                area_frac = float(cand_mask.sum()) / img_area
                if area_frac < 0.02 or area_frac > 0.90:
                    continue
                rank = float(score)
                if rank > best_rank:
                    best_rank = rank
                    best_mask = cand_mask
                    best_score = float(score)
                    best_prompt = prompt

            # Stop early when we already have a strong confident hide mask.
            if best_score >= 0.70 and best_mask is not None:
                break

        return best_mask, best_score, best_prompt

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
        raw_mask, score, prompt_used = self._query_prompts(pil_img, h, w)

        if raw_mask is None or raw_mask.sum() < 0.01 * total_px:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return build_full_frame_result(
                (h, w),
                method=self.method_name,
                latency_ms=latency_ms,
                stats={**ff_stats, "empty_fallback": True},
            )

        hide_mask = largest_connected_component(raw_mask)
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
