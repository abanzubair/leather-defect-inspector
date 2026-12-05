"""Tiled SAM 3 (facebook/sam3) text-prompted concept segmentation proposer."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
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
    prepare_hide_masked_image,
)

DEFAULT_SAM3_CONCEPTS: tuple[str, ...] = (
    "cut or tear",
    "scratch or scuff",
    "hole or puncture",
    "glue or adhesive residue",
    "stain or discoloration",
    "fold or wrinkle",
)


def _hf_hub_cache_dir() -> Path:
    import os

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache)
    return Path.home() / ".cache" / "huggingface" / "hub"


def _has_complete_local_snapshot(repo_dir: Path) -> bool:
    """Return True if at least one HF snapshot has resolved config + weights on disk."""
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    for snap in snapshots_dir.iterdir():
        if not snap.is_dir():
            continue
        has_cfg = (snap / "config.json").is_file()
        has_weights = (snap / "model.safetensors").is_file() or (
            snap / "model.safetensors.index.json"
        ).is_file()
        if has_cfg and has_weights:
            return True
    return False


def is_sam3_download_in_progress(model_id: str = "facebook/sam3") -> bool:
    """Return True only if ``model_id`` has active ``*.incomplete`` blobs without a complete snapshot."""
    repo_dir_name = f"models--{model_id.replace('/', '--')}"
    repo_dir = _hf_hub_cache_dir() / repo_dir_name
    if _has_complete_local_snapshot(repo_dir):
        return False
    blobs_dir = repo_dir / "blobs"
    if blobs_dir.is_dir() and any(blobs_dir.glob("*.incomplete")):
        return True
    return False


class Sam3Proposer:
    """Text-prompted SAM 3 instance proposer across leather defect concepts."""

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        device: str | torch.device | None = None,
        concepts: Sequence[str] | None = None,
        threshold: float = 0.30,
        mask_threshold: float = 0.50,
        tile_size: int = 768,
        overlap: float = 0.25,
        include_global: bool = True,
        min_inside_frac: float = 0.35,
        max_defect_frac: float = 0.16,
        min_area_px: int = 24,
        nms_iou_thresh: float = 0.55,
        containment_thresh: float = 0.70,
        allow_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.concepts = tuple(concepts) if concepts else DEFAULT_SAM3_CONCEPTS
        self.threshold = float(threshold)
        self.mask_threshold = float(mask_threshold)
        self.tile_size = int(tile_size)
        self.overlap = float(overlap)
        self.include_global = bool(include_global)
        self.min_inside_frac = float(min_inside_frac)
        self.max_defect_frac = float(max_defect_frac)
        self.min_area_px = int(min_area_px)
        self.nms_iou_thresh = float(nms_iou_thresh)
        self.containment_thresh = float(containment_thresh)
        self.allow_download = bool(allow_download)

        self._processor: Any | None = None
        self._model: Any | None = None

    def load(self) -> None:
        """Load SAM 3 from local cache first; never start a competing download."""
        if self._model is not None and self._processor is not None:
            return

        from transformers import Sam3Model, Sam3Processor

        # Always try local cache first without contacting the hub.
        try:
            self._processor = Sam3Processor.from_pretrained(
                self.model_id,
                local_files_only=True,
            )
            self._model = self._load_model_with_fallback(
                Sam3Model,
                local_files_only=True,
            )
            return
        except Exception as local_exc:
            if is_sam3_download_in_progress(self.model_id):
                raise RuntimeError(
                    f"{self.model_id} download is still in progress in HF cache "
                    "(*.incomplete blobs present). Refusing to start a competing download."
                ) from local_exc
            if not self.allow_download:
                raise RuntimeError(
                    f"{self.model_id} is not fully cached locally and allow_download=False."
                ) from local_exc

        self._processor = Sam3Processor.from_pretrained(
            self.model_id,
            local_files_only=False,
        )
        self._model = self._load_model_with_fallback(
            Sam3Model,
            local_files_only=False,
        )

    def _load_model_with_fallback(self, model_cls: Any, *, local_files_only: bool) -> Any:
        try:
            model = model_cls.from_pretrained(
                self.model_id,
                local_files_only=local_files_only,
                torch_dtype=self.dtype,
            )
            model.to(self.device)
            model.eval()
            return model
        except Exception as exc:
            if self.dtype != torch.float32:
                warnings.warn(
                    f"Sam3Model failed with dtype={self.dtype} on {self.device} ({exc}); "
                    "retrying float32.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                try:
                    self.dtype = torch.float32
                    model = model_cls.from_pretrained(
                        self.model_id,
                        local_files_only=local_files_only,
                        torch_dtype=torch.float32,
                    )
                    model.to(self.device)
                    model.eval()
                    return model
                except Exception:
                    pass
            if self.device.type != "cpu":
                warnings.warn(
                    f"Sam3Model failed on {self.device} ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.device = torch.device("cpu")
                self.dtype = torch.float32
                model = model_cls.from_pretrained(
                    self.model_id,
                    local_files_only=local_files_only,
                    torch_dtype=torch.float32,
                )
                model.to(self.device)
                model.eval()
                return model
            raise

    def _encode_concepts(self) -> list[tuple[str, Any, torch.Tensor | None, torch.Tensor | None]]:
        assert self._processor is not None and self._model is not None
        encoded: list[tuple[str, Any, torch.Tensor | None, torch.Tensor | None]] = []
        tok_fn = getattr(self._processor, "tokenizer", None)
        for concept in self.concepts:
            if tok_fn is not None:
                tok_out = tok_fn(text=concept, return_tensors="pt", padding=True)
            else:
                tok_out = self._processor(text=concept, return_tensors="pt")
            input_ids = tok_out["input_ids"].to(self.device)
            attention_mask = tok_out.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            with torch.inference_mode():
                text_embeds = self._model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
            encoded.append((concept, text_embeds, input_ids, attention_mask))
        return encoded

    def propose(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        """Run text-prompted SAM 3 instance segmentation across hide tiles."""
        self.load()
        assert self._processor is not None and self._model is not None

        h, w = image_rgb.shape[:2]
        sil = np.asarray(hide.silhouette_mask) > 0
        hide_area = int(np.count_nonzero(sil))
        if hide_area == 0:
            return []

        work_rgb = prepare_hide_masked_image(image_rgb, hide)
        ys, xs = np.nonzero(sil)
        roi_span = max(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
        eff_tile_size = (
            max(self.tile_size, int(math.ceil(roi_span / 1.8)))
            if roi_span > int(1.5 * self.tile_size)
            else self.tile_size
        )
        tiles = generate_hide_tiles(
            (h, w),
            hide_mask=sil.astype(np.uint8),
            tile_size=eff_tile_size,
            overlap=self.overlap,
            include_global=self.include_global,
        )

        encoded_concepts = self._encode_concepts()
        raw_proposals: list[DefectProposal] = []

        for tile in tiles:
            tile_rgb = np.ascontiguousarray(work_rgb[tile.y1 : tile.y2, tile.x1 : tile.x2])
            if tile_rgb.size == 0:
                continue
            pil_tile = Image.fromarray(tile_rgb)
            tile_hw = (tile.height, tile.width)

            img_inputs = self._processor(images=pil_tile, return_tensors="pt")
            pixel_values = img_inputs["pixel_values"].to(
                device=self.device,
                dtype=self.dtype,
            )

            with torch.inference_mode():
                vision_embeds = self._model.get_vision_features(pixel_values=pixel_values)

            for concept, text_embeds, input_ids, attention_mask in encoded_concepts:
                label = canonicalize_defect_label(concept)
                with torch.inference_mode():
                    try:
                        outputs = self._model(
                            vision_embeds=vision_embeds,
                            text_embeds=text_embeds,
                            attention_mask=attention_mask,
                        )
                    except Exception:
                        outputs = self._model(
                            pixel_values=pixel_values,
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )

                results = self._processor.post_process_instance_segmentation(
                    outputs,
                    threshold=self.threshold,
                    mask_threshold=self.mask_threshold,
                    target_sizes=[tile_hw],
                )
                if not results:
                    continue

                res = results[0]
                scores = res["scores"].detach().float().cpu().numpy()
                boxes = res["boxes"].detach().float().cpu().numpy()
                masks = res["masks"].detach().cpu().numpy()

                for idx in range(len(scores)):
                    score = float(scores[idx])
                    if score < self.threshold:
                        continue

                    bx1, by1, bx2, by2 = (float(v) for v in boxes[idx])
                    full_box = (
                        bx1 + tile.x1,
                        by1 + tile.y1,
                        bx2 + tile.x1,
                        by2 + tile.y1,
                    )
                    local_mask = (masks[idx] > 0).astype(np.uint8)
                    full_mask = np.zeros((h, w), dtype=np.uint8)
                    full_mask[tile.y1 : tile.y2, tile.x1 : tile.x2] = local_mask

                    clipped_mask, clipped_box, inside_frac = clip_mask_and_box(
                        full_mask,
                        full_box,
                        sil,
                        min_inside_frac=self.min_inside_frac,
                        min_area_px=self.min_area_px,
                    )
                    if clipped_box is None or clipped_mask is None:
                        continue

                    area_frac = float(np.count_nonzero(clipped_mask) / hide_area)
                    max_allowed = 0.30 if is_large_defect_exempt(label) else self.max_defect_frac
                    if area_frac > max_allowed:
                        continue

                    raw_proposals.append(
                        DefectProposal(
                            box_xyxy=clipped_box,
                            score=score,
                            label=label,
                            source="sam3",
                            mask=clipped_mask,
                            prompt_point_xy=interior_prompt_point(clipped_mask, clipped_box),
                            metadata={
                                "concept": concept,
                                "tile": tile.as_tuple,
                                "is_global_tile": tile.is_global,
                                "inside_frac": inside_frac,
                                "area_frac": area_frac,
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
