"""SAM 2.1 pixel-level defect mask refiner constrained to the hide silhouette."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import Sam2Model, Sam2Processor

from experiments.core import load_config
from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import DefectProposal, HideSegmentationResult
from experiments.core.tiling import compute_box_iou


class Sam2DefectRefiner:
    """Refine Layer-0/Layer-1 defect proposals into crisp masks using ``facebook/sam2.1-hiera-tiny``."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        max_defect_hide_frac: float | None = None,
        large_ok_labels: tuple[str, ...] | None = None,
        min_inside_frac: float = 0.45,
        min_mask_area_px: int = 16,
    ) -> None:
        cfg = load_config().get("layer2_refine", {})
        self.model_id = model_id or str(cfg.get("sam2_model_id", "facebook/sam2.1-hiera-tiny"))
        self.device_pref = device
        self.device = select_device(device)
        self.dtype = dtype if dtype is not None else preferred_dtype(self.device)
        self.max_defect_hide_frac = float(
            max_defect_hide_frac
            if max_defect_hide_frac is not None
            else cfg.get("max_defect_hide_frac", 0.35)
        )
        self.large_ok_labels = tuple(
            large_ok_labels
            if large_ok_labels is not None
            else cfg.get(
                "large_ok_labels",
                ("color", "stain", "discoloration", "crazing", "wrinkle_crazing", "crack_cluster"),
            )
        )
        self.min_inside_frac = float(min_inside_frac)
        self.min_mask_area_px = int(min_mask_area_px)

        self._processor: Sam2Processor | None = None
        self._model: Sam2Model | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        self.device = select_device(self.device_pref)
        if self.dtype is None:
            self.dtype = preferred_dtype(self.device)

        try:
            self._processor = Sam2Processor.from_pretrained(
                self.model_id, local_files_only=True
            )
            self._model = Sam2Model.from_pretrained(
                self.model_id, dtype=self.dtype, local_files_only=True
            ).to(self.device)
        except Exception:
            self._processor = Sam2Processor.from_pretrained(self.model_id)
            self._model = Sam2Model.from_pretrained(
                self.model_id, dtype=self.dtype
            ).to(self.device)
        self._model.eval()

    def _is_large_exempt(self, label: str) -> bool:
        norm = str(label or "").lower()
        return any(tok.lower() in norm for tok in self.large_ok_labels)

    def _validate_candidate_mask(
        self,
        raw_mask: np.ndarray,
        silhouette_bool: np.ndarray,
        hide_area: int,
        allow_large: bool,
        label: str = "",
        is_full_frame: bool = True,
    ) -> tuple[np.ndarray | None, float]:
        """Clip mask to hide silhouette and reject background leaks or whole-hide collapses."""
        raw_bool = np.asarray(raw_mask) > 0
        raw_area = int(np.count_nonzero(raw_bool))
        if raw_area < self.min_mask_area_px:
            return None, 0.0

        clipped = raw_bool & silhouette_bool
        inside_area = int(np.count_nonzero(clipped))
        if inside_area < self.min_mask_area_px:
            return None, 0.0

        inside_frac = inside_area / raw_area
        if inside_frac < self.min_inside_frac:
            return None, 0.0

        hide_frac = inside_area / max(1, hide_area)
        norm_lbl = str(label or "").strip().lower()
        if norm_lbl in {"hole", "poke", "puncture", "through_hole"}:
            max_frac = min(self.max_defect_hide_frac, 0.05)
        elif not allow_large:
            non_exempt_cap = 0.10 if is_full_frame else 0.06
            max_frac = min(self.max_defect_hide_frac, non_exempt_cap)
        elif "crazing" in norm_lbl or "cluster" in norm_lbl:
            max_frac = self.max_defect_hide_frac if is_full_frame else min(self.max_defect_hide_frac, 0.25)
        else:
            max_frac = min(self.max_defect_hide_frac, 0.25) if is_full_frame else min(self.max_defect_hide_frac, 0.12)

        if hide_frac > max_frac:
            return None, 0.0

        return clipped.astype(np.uint8), float(inside_frac)

    @staticmethod
    def _mask_box(mask: np.ndarray) -> tuple[float, float, float, float]:
        ys, xs = np.nonzero(mask > 0)
        if ys.size == 0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            float(xs.min()),
            float(ys.min()),
            float(xs.max() + 1),
            float(ys.max() + 1),
        )

    @staticmethod
    def _is_zone_mask_proposal(prop: DefectProposal) -> bool:
        """Return True for regional cluster/crazing masks that SAM2 box prompting would shrink."""
        if prop.mask is None:
            return False
        norm = str(prop.label or "").strip().lower()
        return ("crazing" in norm) or ("cluster" in norm)

    def refine(
        self,
        image_rgb: np.ndarray,
        proposals: list[DefectProposal],
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        """Refine proposal masks with SAM 2.1 and reject leaked or collapsed masks."""
        if not proposals:
            return []

        silhouette_bool = np.asarray(hide.silhouette_mask) > 0
        hide_area = int(np.count_nonzero(silhouette_bool))
        if hide_area == 0:
            return []

        h, w = image_rgb.shape[:2]
        needs_sam2 = [
            p
            for p in proposals
            if not (
                (p.source == "topology_hole" or self._is_zone_mask_proposal(p))
                and p.mask is not None
            )
        ]

        image_embeddings: Any = None
        if needs_sam2:
            self._ensure_loaded()
            assert self._processor is not None and self._model is not None
            pil_img = Image.fromarray(np.ascontiguousarray(image_rgb))
            img_inputs = self._processor(images=pil_img, return_tensors="pt")
            pixel_values = img_inputs["pixel_values"].to(self.device, dtype=self.dtype)
            with torch.no_grad():
                image_embeddings = self._model.get_image_embeddings(pixel_values)

        refined: list[DefectProposal] = []
        for prop in proposals:
            allow_large = self._is_large_exempt(prop.label)

            is_full = bool(hide.is_full_frame)
            # Topological hole masks and regional crazing/cluster masks are preserved directly.
            if (prop.source == "topology_hole" or self._is_zone_mask_proposal(prop)) and prop.mask is not None:
                valid_mask, inside_frac = self._validate_candidate_mask(
                    prop.mask, silhouette_bool, hide_area, allow_large, prop.label, is_full_frame=is_full
                )
                if valid_mask is None:
                    continue
                meta = dict(prop.metadata)
                meta.update({"sam2_refined": False, "inside_frac": round(inside_frac, 4)})
                refined.append(
                    DefectProposal(
                        box_xyxy=self._mask_box(valid_mask),
                        score=float(prop.score),
                        label=prop.label,
                        source=prop.source,
                        mask=valid_mask,
                        prompt_point_xy=prop.prompt_point_xy,
                        metadata=meta,
                    )
                )
                continue

            x1, y1, x2, y2 = (float(v) for v in prop.box_xyxy)
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(x1 + 1.0, min(float(w), x2))
            y2 = max(y1 + 1.0, min(float(h), y2))
            clamped_box = (x1, y1, x2, y2)

            prompt_kwargs: dict[str, Any] = {
                "original_sizes": [[h, w]],
                "input_boxes": [[[x1, y1, x2, y2]]],
                "return_tensors": "pt",
            }
            if prop.prompt_point_xy is not None:
                px = float(np.clip(prop.prompt_point_xy[0], 0.0, float(w - 1)))
                py = float(np.clip(prop.prompt_point_xy[1], 0.0, float(h - 1)))
                prompt_kwargs["input_points"] = [[[[px, py]]]]
                prompt_kwargs["input_labels"] = [[[1]]]

            assert self._processor is not None and self._model is not None
            p_inputs = self._processor(**prompt_kwargs)
            model_kwargs: dict[str, Any] = {
                "image_embeddings": image_embeddings,
                "input_boxes": p_inputs["input_boxes"].to(self.device, dtype=self.dtype),
                "multimask_output": True,
            }
            if "input_points" in p_inputs and "input_labels" in p_inputs:
                model_kwargs["input_points"] = p_inputs["input_points"].to(
                    self.device, dtype=self.dtype
                )
                model_kwargs["input_labels"] = p_inputs["input_labels"].to(self.device)

            with torch.no_grad():
                outputs = self._model(**model_kwargs)

            post_masks = self._processor.post_process_masks(
                outputs.pred_masks.detach().cpu(),
                p_inputs["original_sizes"],
            )
            cand_masks = post_masks[0][0].numpy()  # (3, H, W) bool
            iou_scores = outputs.iou_scores[0, 0].detach().float().cpu().numpy()

            best_mask: np.ndarray | None = None
            best_rank = -1.0
            best_sam_iou = 0.0
            best_inside_frac = 0.0

            for k in range(cand_masks.shape[0]):
                valid_mask, inside_frac = self._validate_candidate_mask(
                    cand_masks[k], silhouette_bool, hide_area, allow_large, prop.label, is_full_frame=is_full
                )
                if valid_mask is None:
                    continue
                cand_box = self._mask_box(valid_mask)
                box_iou = compute_box_iou(cand_box, clamped_box)
                # Combine SAM2 predicted quality with alignment to the prompt box so
                # background/whole-hide masks with inflated IoU scores are disfavored.
                rank_score = float(iou_scores[k]) * 0.55 + box_iou * 0.45
                if rank_score > best_rank:
                    best_rank = rank_score
                    best_mask = valid_mask
                    best_sam_iou = float(iou_scores[k])
                    best_inside_frac = inside_frac

            if best_mask is not None:
                meta = dict(prop.metadata)
                meta.update(
                    {
                        "sam2_refined": True,
                        "sam2_iou_score": round(best_sam_iou, 4),
                        "inside_frac": round(best_inside_frac, 4),
                    }
                )
                refined.append(
                    DefectProposal(
                        box_xyxy=self._mask_box(best_mask),
                        score=float(prop.score),
                        label=prop.label,
                        source=prop.source,
                        mask=best_mask,
                        prompt_point_xy=prop.prompt_point_xy,
                        metadata=meta,
                    )
                )
                continue

            # Fallback to original proposal mask if it was valid inside the hide.
            if prop.mask is not None:
                valid_orig, inside_frac = self._validate_candidate_mask(
                    prop.mask, silhouette_bool, hide_area, allow_large, prop.label, is_full_frame=is_full
                )
                if valid_orig is not None:
                    meta = dict(prop.metadata)
                    meta.update(
                        {
                            "sam2_refined": False,
                            "inside_frac": round(inside_frac, 4),
                        }
                    )
                    refined.append(
                        DefectProposal(
                            box_xyxy=self._mask_box(valid_orig),
                            score=float(prop.score),
                            label=prop.label,
                            source=prop.source,
                            mask=valid_orig,
                            prompt_point_xy=prop.prompt_point_xy,
                            metadata=meta,
                        )
                    )

        return refined

    def unload(self) -> None:
        """Release SAM 2.1 weights and clear accelerator/CPU caches."""
        self._model = None
        self._processor = None
        clear_device_cache(self.device)
