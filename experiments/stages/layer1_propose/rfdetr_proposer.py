"""Tiled high-recall RF-DETR defect proposer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import warnings

import cv2
import numpy as np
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

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


def _resolve_checkpoint_path(checkpoint_path: str | Path | None) -> Path:
    if checkpoint_path is not None:
        candidate = Path(checkpoint_path)
        if candidate.is_file():
            return candidate.resolve()
        ws_candidate = _WORKSPACE_ROOT / candidate
        if ws_candidate.is_file():
            return ws_candidate.resolve()
        raise FileNotFoundError(f"RF-DETR checkpoint not found: {checkpoint_path}")

    default_ckpt = _WORKSPACE_ROOT / "checkpoint_best_total-2.pth"
    if default_ckpt.is_file():
        return default_ckpt.resolve()
    raise FileNotFoundError(
        "Default RF-DETR checkpoint 'checkpoint_best_total-2.pth' not found in workspace."
    )


def _rfdetr_device_str(device: torch.device) -> str:
    if device.type == "xpu":
        return "xpu" if device.index in (None, 0) else f"xpu:{device.index}"
    if device.type == "cuda":
        return "cuda" if device.index in (None, 0) else f"cuda:{device.index}"
    return "cpu"


def _resize_probability_mask(raw_mask: Any, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = target_hw
    arr = np.asarray(raw_mask)
    if arr.ndim == 3 and 1 in arr.shape:
        arr = np.squeeze(arr)
    if arr.shape != (h, w):
        arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return (arr > 0.5).astype(np.uint8)


class RFDETRProposer:
    """High-recall tiled wrapper around ``RFDETRSegMedium``."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | torch.device | None = None,
        min_conf: float = 0.20,
        tile_size: int = 768,
        overlap: float = 0.25,
        include_global: bool = True,
        min_inside_frac: float = 0.30,
        max_defect_frac: float = 0.16,
        min_area_px: int = 24,
        nms_iou_thresh: float = 0.55,
        containment_thresh: float = 0.70,
        optimize: bool = True,
        compile_model: bool = False,
    ) -> None:
        self.checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.min_conf = float(min_conf)
        self.tile_size = int(tile_size)
        self.overlap = float(overlap)
        self.include_global = bool(include_global)
        self.min_inside_frac = float(min_inside_frac)
        self.max_defect_frac = float(max_defect_frac)
        self.min_area_px = int(min_area_px)
        self.nms_iou_thresh = float(nms_iou_thresh)
        self.containment_thresh = float(containment_thresh)
        self.optimize = bool(optimize)
        self.compile_model = bool(compile_model)

        self._model: Any | None = None
        self.class_names: Any = None

    def load(self) -> None:
        """Load the RF-DETR checkpoint onto the target device if not already loaded."""
        if self._model is not None:
            return

        from rfdetr import RFDETRSegMedium

        dev_str = _rfdetr_device_str(self.device)
        try:
            self._model = RFDETRSegMedium.from_checkpoint(
                str(self.checkpoint_path),
                device=dev_str,
            )
        except Exception as exc:
            if dev_str != "cpu":
                warnings.warn(
                    f"RFDETRSegMedium failed to load on {dev_str} ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.device = torch.device("cpu")
                self.dtype = torch.float32
                self._model = RFDETRSegMedium.from_checkpoint(
                    str(self.checkpoint_path),
                    device="cpu",
                )
            else:
                raise

        self.class_names = getattr(self._model, "class_names", {})
        if self.optimize:
            self._optimize_model()

    def _optimize_model(self) -> None:
        if self._model is None:
            return
        optimize_fn = getattr(self._model, "inference", None)
        if not callable(optimize_fn):
            optimize_fn = getattr(self._model, "optimize_for_inference", None)
        if not callable(optimize_fn):
            return

        attempts: list[tuple[bool, torch.dtype]] = []
        if self.compile_model:
            attempts.append((True, self.dtype))
        attempts.append((False, self.dtype))
        if self.dtype != torch.float32:
            attempts.append((False, torch.float32))

        for use_compile, attempt_dtype in attempts:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    optimize_fn(compile=use_compile, batch_size=1, dtype=attempt_dtype)
                self.dtype = attempt_dtype
                return
            except Exception:
                continue

    def _resolve_label(self, class_id: int) -> str:
        if isinstance(self.class_names, dict):
            raw = str(self.class_names.get(class_id, class_id))
        elif isinstance(self.class_names, (list, tuple)) and 0 <= class_id < len(self.class_names):
            raw = str(self.class_names[class_id])
        else:
            raw = str(class_id)
        return canonicalize_defect_label(raw, preserve_rfdetr=True)

    def propose(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        """Run tiled RF-DETR inference masked to ``hide.silhouette_mask``."""
        self.load()
        assert self._model is not None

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
        eff_min_area = max(4, int(round(self.min_area_px * area_scale)))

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
            tile_area = max(1, tile.area)

            det = self._model.predict(tile_rgb, threshold=self.min_conf)
            boxes = getattr(det, "xyxy", None)
            if boxes is None or len(boxes) == 0:
                continue

            boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
            confs_arr = np.asarray(det.confidence, dtype=np.float64).reshape(-1)
            cls_arr = np.asarray(det.class_id, dtype=np.int64).reshape(-1)
            masks = getattr(det, "mask", None)

            for idx in range(len(boxes_arr)):
                score = float(confs_arr[idx])
                if score < self.min_conf:
                    continue

                label = self._resolve_label(int(cls_arr[idx]))
                bx1, by1, bx2, by2 = boxes_arr[idx]
                full_box = (
                    float(bx1 + tile.x1),
                    float(by1 + tile.y1),
                    float(bx2 + tile.x1),
                    float(by2 + tile.y1),
                )

                full_mask: np.ndarray | None = None
                if masks is not None and idx < len(masks) and masks[idx] is not None:
                    local_mask = _resize_probability_mask(masks[idx], (tile.height, tile.width))
                    full_mask = np.zeros((h, w), dtype=np.uint8)
                    full_mask[tile.y1 : tile.y2, tile.x1 : tile.x2] = local_mask

                clipped_mask, clipped_box, inside_frac = clip_mask_and_box(
                    full_mask,
                    full_box,
                    sil,
                    min_inside_frac=self.min_inside_frac,
                    min_area_px=eff_min_area,
                )
                if clipped_box is None:
                    continue

                bw = max(0.0, clipped_box[2] - clipped_box[0])
                bh = max(0.0, clipped_box[3] - clipped_box[1])
                box_area = bw * bh
                if not tile.is_global and not is_large_defect_exempt(label):
                    if (box_area / tile_area) >= 0.72 and score < 0.75:
                        continue

                if clipped_mask is not None:
                    area_frac = float(np.count_nonzero(clipped_mask) / hide_area)
                else:
                    area_frac = float(box_area / hide_area)

                max_allowed = 0.30 if is_large_defect_exempt(label) else self.max_defect_frac
                if area_frac > max_allowed:
                    continue
                if area_frac > 0.06 and score < 0.35 and not is_large_defect_exempt(label):
                    continue

                out_box, out_mask = rescale_box_and_mask(
                    clipped_box, clipped_mask, (h, w), orig_hw
                )
                raw_proposals.append(
                    DefectProposal(
                        box_xyxy=out_box,
                        score=score,
                        label=label,
                        source="rfdetr",
                        mask=out_mask,
                        prompt_point_xy=interior_prompt_point(out_mask, out_box),
                        metadata={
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
        self.class_names = None
        clear_device_cache(dev)
