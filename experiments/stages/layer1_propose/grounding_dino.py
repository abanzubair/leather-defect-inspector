"""Ungated tiled GroundingDINO-tiny zero-shot leather defect proposer."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any
import warnings

import numpy as np
from PIL import Image
import torch

from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import DefectProposal, HideSegmentationResult
from experiments.core.tiling import generate_hide_tiles, merge_tile_proposals
from experiments.stages.layer1_propose import (
    canonicalize_defect_label,
    clip_mask_and_box,
    interior_prompt_point,
    is_large_defect_exempt,
    rescale_box_and_mask,
    standardize_large_hide_inputs,
)

DEFAULT_PROMPT_GROUPS: tuple[str, ...] = (
    "scratch. cut. tear. hole. pinhole. peeling.",
    "stain. glue. crease. fold. flaking. crack. crazing. abrasion.",
)


class GroundingDINOProposer:
    """Tiled open-vocabulary detector using ``IDEA-Research/grounding-dino-tiny``."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str | torch.device | None = None,
        prompt_groups: Sequence[str] | None = None,
        box_threshold: float = 0.20,
        text_threshold: float = 0.18,
        tile_size: int = 768,
        overlap: float = 0.25,
        include_global: bool = True,
        min_inside_frac: float = 0.45,
        max_box_frac: float = 0.14,
        min_box_area_px: int = 48,
        nms_iou_thresh: float = 0.50,
        containment_thresh: float = 0.70,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.prompt_groups = tuple(prompt_groups) if prompt_groups else DEFAULT_PROMPT_GROUPS
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.tile_size = int(tile_size)
        self.overlap = float(overlap)
        self.include_global = bool(include_global)
        self.min_inside_frac = float(min_inside_frac)
        self.max_box_frac = float(max_box_frac)
        self.min_box_area_px = int(min_box_area_px)
        self.nms_iou_thresh = float(nms_iou_thresh)
        self.containment_thresh = float(containment_thresh)
        self.local_files_only = bool(local_files_only)

        self._processor: Any | None = None
        self._model: Any | None = None

    def load(self) -> None:
        """Load GroundingDINO processor and model onto the target device."""
        if self._model is not None and self._processor is not None:
            return

        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        try:
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
            )
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            if self.device.type != "cpu":
                warnings.warn(
                    f"GroundingDINO failed on {self.device} ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.device = torch.device("cpu")
                self.dtype = torch.float32
                self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    local_files_only=self.local_files_only,
                ).to(self.device)
                self._model.eval()
            else:
                raise

    def _run_tile_prompt(
        self,
        pil_tile: Image.Image,
        prompt: str,
        tile_hw: tuple[int, int],
    ) -> list[tuple[tuple[float, float, float, float], float, str]]:
        assert self._processor is not None and self._model is not None

        inputs = self._processor(images=pil_tile, text=prompt, return_tensors="pt")
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        try:
            with torch.inference_mode():
                if self.device.type in {"xpu", "cuda"} and self.dtype == torch.float16:
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                        outputs = self._model(**inputs)
                else:
                    outputs = self._model(**inputs)
        except Exception as exc:
            if self.dtype != torch.float32:
                warnings.warn(
                    f"GroundingDINO fp16 forward failed ({exc}); switching to float32.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.dtype = torch.float32
                self._model.to(dtype=torch.float32)
                with torch.inference_mode():
                    outputs = self._model(**inputs)
            else:
                raise

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[tile_hw],
        )
        if not results:
            return []

        res = results[0]
        boxes = res["boxes"].detach().float().cpu().numpy()
        scores = res["scores"].detach().float().cpu().numpy()
        raw_labels = res.get("text_labels")
        if raw_labels is None:
            raw_labels = res.get("labels", [])

        detections: list[tuple[tuple[float, float, float, float], float, str]] = []
        for idx in range(len(boxes)):
            raw_lbl = str(raw_labels[idx]) if idx < len(raw_labels) else "defect"
            box = tuple(float(v) for v in boxes[idx])
            detections.append((box, float(scores[idx]), raw_lbl))
        return detections

    def propose(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        """Detect leather defects across hide tiles using text prompts."""
        self.load()

        orig_sil = np.asarray(hide.silhouette_mask) > 0
        if int(np.count_nonzero(orig_sil)) == 0:
            return []

        work_rgb, sil, orig_hw, was_resized = standardize_large_hide_inputs(image_rgb, hide)
        h, w = work_rgb.shape[:2]
        hide_area = int(np.count_nonzero(sil))
        if hide_area == 0:
            return []

        ys, xs = np.nonzero(sil)
        roi_span = max(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
        if was_resized:
            # Standardized ~2048 px hides use compact 640 px tiles (<= 9 tiles on 4K).
            eff_tile_size = min(self.tile_size, 640)
            eff_overlap = max(0.20, min(self.overlap, 0.25))
            area_scale = float(h * w) / float(max(1, orig_hw[0] * orig_hw[1]))
        else:
            eff_tile_size = (
                min(1024, max(self.tile_size, int(math.ceil(roi_span / 1.8))))
                if roi_span > int(1.5 * self.tile_size)
                else self.tile_size
            )
            eff_overlap = self.overlap
            area_scale = 1.0
        eff_min_box_area = max(12, int(round(self.min_box_area_px * area_scale)))

        tiles = generate_hide_tiles(
            (h, w),
            hide_mask=sil.astype(np.uint8),
            tile_size=eff_tile_size,
            overlap=eff_overlap,
            include_global=self.include_global,
        )

        raw_proposals: list[DefectProposal] = []
        for tile in tiles:
            tile_rgb = np.ascontiguousarray(work_rgb[tile.y1 : tile.y2, tile.x1 : tile.x2])
            if tile_rgb.size == 0:
                continue
            pil_tile = Image.fromarray(tile_rgb)
            tile_hw = (tile.height, tile.width)
            tile_area = max(1, tile.area)

            for prompt in self.prompt_groups:
                for local_box, score, raw_lbl in self._run_tile_prompt(pil_tile, prompt, tile_hw):
                    label = canonicalize_defect_label(raw_lbl)
                    full_box = (
                        local_box[0] + tile.x1,
                        local_box[1] + tile.y1,
                        local_box[2] + tile.x1,
                        local_box[3] + tile.y1,
                    )
                    _, clipped_box, inside_frac = clip_mask_and_box(
                        None,
                        full_box,
                        sil,
                        min_inside_frac=self.min_inside_frac,
                        min_area_px=eff_min_box_area,
                    )
                    if clipped_box is None:
                        continue

                    bw = max(0.0, clipped_box[2] - clipped_box[0])
                    bh = max(0.0, clipped_box[3] - clipped_box[1])
                    box_area = bw * bh
                    # Reject boxes that simply wrap the entire tile crop.
                    if not tile.is_global and (
                        (box_area / tile_area) >= 0.70
                        or (bw >= 0.88 * tile.width and bh >= 0.88 * tile.height)
                    ):
                        continue

                    area_frac = float(box_area / hide_area)
                    max_allowed = 0.24 if is_large_defect_exempt(label) else self.max_box_frac
                    if area_frac > max_allowed:
                        continue
                    if not is_large_defect_exempt(label):
                        if area_frac > 0.10 and score < 0.42:
                            continue
                        if area_frac > 0.06 and score < max(self.box_threshold, 0.34):
                            continue

                    out_box, _ = rescale_box_and_mask(clipped_box, None, (h, w), orig_hw)
                    raw_proposals.append(
                        DefectProposal(
                            box_xyxy=out_box,
                            score=score,
                            label=label,
                            source="grounding_dino",
                            mask=None,
                            prompt_point_xy=interior_prompt_point(None, out_box),
                            metadata={
                                "raw_label": raw_lbl,
                                "prompt": prompt,
                                "tile": tile.as_tuple,
                                "is_global_tile": tile.is_global,
                                "inside_frac": inside_frac,
                                "area_frac": area_frac,
                                "standardized_hw": (h, w) if was_resized else None,
                            },
                        )
                    )

        return merge_tile_proposals(
            raw_proposals,
            iou_thresh=self.nms_iou_thresh,
            containment_thresh=self.containment_thresh,
            class_agnostic=False,
        )

    def unload(self) -> None:
        """Release model weights and clear accelerator cache."""
        dev = self.device
        self._model = None
        self._processor = None
        clear_device_cache(dev)
