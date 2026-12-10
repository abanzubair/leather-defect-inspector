"""DINOv2 patch-token anomaly proposer (reference coreset + zero-shot intra-hide)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import warnings

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from experiments.core.device import clear_device_cache, preferred_dtype, select_device
from experiments.core.schema import DefectProposal, HideSegmentationResult
from experiments.core.tiling import TileBox, generate_hide_tiles
from experiments.stages.layer1_propose import prepare_hide_masked_image


class DINOv2AnomalyProposer:
    """Dense ``facebook/dinov2-small`` patch-token surface anomaly detector.

    Supports two complementary operating modes:
    1. **Reference bank mode** via :meth:`fit_reference`: stores a coreset of
       clean leather patch tokens and scores test patches by k-NN cosine
       distance to the bank (automatically falling back to intra-hide mode when
       no matching reference bank is loaded or when the hide appearance differs
       strongly from the reference hides).
    2. **Zero-shot intra-hide self-similarity mode** (default): extracts dense
       DINOv2 patch tokens inside ``erode(hide.silhouette_mask)`` across a
       global hide crop and overlapping high-res tiles, compares each patch to
       its non-local k-nearest neighbors *within the same hide*, and maps
       calibrated excess distances to a smooth ``(H, W)`` float32 ``[0..1]``
       anomaly heatmap + connected peak :class:`DefectProposal` blobs.
    """

    def __init__(
        self,
        model_id: str = "facebook/dinov2-small",
        device: str | torch.device | None = None,
        input_size: int = 518,
        k_neighbors: int = 5,
        exclude_radius: int = 2,
        anomaly_thresh: float = 0.55,
        hysteresis_low_frac: float = 0.65,
        min_blob_area_px: int = 100,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        tile_trigger_px: int = 720,
        max_reference_tokens: int = 4096,
        reference_color_tol: float = 28.0,
        baseline_dist: float = 0.16,
        excess_scale: float = 0.17,
        zscore_offset: float = 1.6,
        zscore_scale: float = 3.8,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.dtype = preferred_dtype(self.device)
        self.input_size = int(input_size)
        self.k_neighbors = int(k_neighbors)
        self.exclude_radius = int(exclude_radius)
        self.anomaly_thresh = float(anomaly_thresh)
        self.hysteresis_low_frac = float(hysteresis_low_frac)
        self.min_blob_area_px = int(min_blob_area_px)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.tile_trigger_px = int(tile_trigger_px)
        self.max_reference_tokens = int(max_reference_tokens)
        self.reference_color_tol = float(reference_color_tol)
        self.baseline_dist = float(baseline_dist)
        self.excess_scale = float(excess_scale)
        self.zscore_offset = float(zscore_offset)
        self.zscore_scale = float(zscore_scale)
        self.local_files_only = bool(local_files_only)

        self._processor: Any | None = None
        self._model: Any | None = None
        self._patch_size: int = 14
        self._num_register_tokens: int = 0
        self._reference_bank: torch.Tensor | None = None
        self._reference_lab_mean: np.ndarray | None = None

    def load(self) -> None:
        """Load ``facebook/dinov2-small`` onto the target device."""
        if self._model is not None and self._processor is not None:
            return

        from transformers import AutoImageProcessor, Dinov2Model

        self._processor = AutoImageProcessor.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        try:
            self._model = Dinov2Model.from_pretrained(
                self.model_id,
                local_files_only=self.local_files_only,
                torch_dtype=self.dtype,
            )
            self._model.to(self.device)
            self._model.eval()
        except Exception as exc:
            if self.dtype != torch.float32:
                try:
                    self.dtype = torch.float32
                    self._model = Dinov2Model.from_pretrained(
                        self.model_id,
                        local_files_only=self.local_files_only,
                        torch_dtype=torch.float32,
                    ).to(self.device)
                    self._model.eval()
                except Exception:
                    self._model = None
            if self._model is None and self.device.type != "cpu":
                warnings.warn(
                    f"Dinov2Model failed on {self.device} ({exc}); falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.device = torch.device("cpu")
                self.dtype = torch.float32
                self._model = Dinov2Model.from_pretrained(
                    self.model_id,
                    local_files_only=self.local_files_only,
                    torch_dtype=torch.float32,
                ).to(self.device)
                self._model.eval()
            elif self._model is None:
                raise

        cfg = self._model.config
        self._patch_size = int(getattr(cfg, "patch_size", 14))
        self._num_register_tokens = int(getattr(cfg, "num_register_tokens", 0))

    def _effective_input_size(self) -> int:
        p = self._patch_size
        return max(p, int(round(self.input_size / p)) * p)

    @staticmethod
    def _hide_mean_lab(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        fg = np.asarray(mask) > 0
        if not np.any(fg):
            fg = np.ones(image_rgb.shape[:2], dtype=bool)
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        return np.median(lab[fg], axis=0)

    def _extract_patch_grid(self, crop_rgb: np.ndarray) -> torch.Tensor:
        """Return L2-normalized patch embeddings of shape ``(gh, gw, D)`` on device."""
        assert self._processor is not None and self._model is not None
        size = self._effective_input_size()
        pil_crop = Image.fromarray(crop_rgb)
        inputs = self._processor(
            images=pil_crop,
            size={"height": size, "width": size},
            do_center_crop=False,
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            outputs = self._model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states and len(hidden_states) >= 9:
            # Concatenate mid-level (layer 6) and mid-high (layer 8) L2-normalized patch
            # tokens: empirically gives the sharpest cut/scratch/stain separation without
            # final-layer register/norm artifacts.
            skip = 1 + self._num_register_tokens
            f_mid = F.normalize(hidden_states[6][0, skip:, :].float(), p=2, dim=-1)
            f_high = F.normalize(hidden_states[8][0, skip:, :].float(), p=2, dim=-1)
            patch_tokens = torch.cat([f_mid, f_high], dim=-1)
        else:
            skip = 1 + self._num_register_tokens
            patch_tokens = outputs.last_hidden_state[0, skip:, :].float()

        gh = size // self._patch_size
        gw = size // self._patch_size
        if patch_tokens.shape[0] != gh * gw:
            side = int(round(np.sqrt(patch_tokens.shape[0])))
            gh, gw = side, side

        patch_tokens = F.normalize(patch_tokens, p=2, dim=-1)
        return patch_tokens.view(gh, gw, -1)

    @staticmethod
    def _erode_hide_mask(hide: HideSegmentationResult) -> np.ndarray:
        sil = (np.asarray(hide.silhouette_mask) > 0).astype(np.uint8)
        if not np.any(sil):
            return sil
        if hide.is_full_frame:
            return sil

        ys, xs = np.nonzero(sil)
        minor_dim = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
        erode_px = max(12, min(36, int(round(0.052 * minor_dim))))
        k = erode_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(sil, kernel)
        # Safety guard for narrow hides: keep at least 45% of original silhouette.
        if int(np.count_nonzero(eroded)) < int(0.45 * np.count_nonzero(sil)):
            k_small = max(5, (erode_px // 2) * 2 + 1)
            eroded = cv2.erode(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small)))
        return eroded if np.any(eroded) else sil

    def _greedy_coreset(self, tokens: torch.Tensor, target_n: int) -> torch.Tensor:
        """Select ``target_n`` diverse L2-normalized prototype vectors."""
        n = tokens.shape[0]
        if n <= target_n:
            return tokens

        # Pre-filter uniformly if very large to keep greedy selection fast.
        if n > target_n * 4:
            step = torch.linspace(0, n - 1, steps=target_n * 4, dtype=torch.long)
            tokens = tokens[step]
            n = tokens.shape[0]

        selected = [0]
        min_dists = 1.0 - torch.mv(tokens, tokens[0])
        for _ in range(1, target_n):
            next_idx = int(torch.argmax(min_dists).item())
            selected.append(next_idx)
            dists = 1.0 - torch.mv(tokens, tokens[next_idx])
            min_dists = torch.minimum(min_dists, dists)
        return tokens[selected]

    def fit_reference(
        self,
        clean_images_rgb: Sequence[np.ndarray],
        hide_masks: Sequence[np.ndarray | None] | None = None,
    ) -> int:
        """Build a PatchCore-style k-NN reference memory bank from clean leather images."""
        if not clean_images_rgb:
            raise ValueError("clean_images_rgb must contain at least one clean image.")
        self.load()

        collected: list[torch.Tensor] = []
        lab_samples: list[np.ndarray] = []

        for idx, img in enumerate(clean_images_rgb):
            mask = None
            if hide_masks is not None and idx < len(hide_masks):
                mask = hide_masks[idx]
            if mask is None:
                mask = np.ones(img.shape[:2], dtype=np.uint8)
            else:
                mask = (np.asarray(mask) > 0).astype(np.uint8)

            lab_samples.append(self._hide_mean_lab(img, mask))
            patch_grid = self._extract_patch_grid(img)
            gh, gw, dim = patch_grid.shape
            patch_mask = cv2.resize(mask, (gw, gh), interpolation=cv2.INTER_AREA) > 0.75
            valid_idx = torch.from_numpy(patch_mask.reshape(-1)).to(patch_grid.device)
            feats = patch_grid.reshape(-1, dim)[valid_idx]
            if feats.numel() > 0:
                collected.append(feats.detach().cpu())

        if not collected:
            raise ValueError("No valid foreground patches extracted during fit_reference().")

        all_tokens = torch.cat(collected, dim=0)
        self._reference_bank = self._greedy_coreset(all_tokens, self.max_reference_tokens).to(
            self.device
        )
        self._reference_lab_mean = np.median(np.stack(lab_samples, axis=0), axis=0)
        return int(self._reference_bank.shape[0])

    def clear_reference(self) -> None:
        """Clear any fitted reference patch bank and revert to zero-shot mode."""
        self._reference_bank = None
        self._reference_lab_mean = None

    def _can_use_reference(self, image_rgb: np.ndarray, valid_mask: np.ndarray) -> bool:
        if self._reference_bank is None or self._reference_lab_mean is None:
            return False
        test_lab = self._hide_mean_lab(image_rgb, valid_mask)
        # Compare chromaticity + lightness shift (a, b weighted more than L).
        diff = test_lab - self._reference_lab_mean
        lab_dist = float(np.sqrt(0.35 * diff[0] ** 2 + diff[1] ** 2 + diff[2] ** 2))
        return lab_dist <= self.reference_color_tol

    def _score_crop(
        self,
        crop_rgb: np.ndarray,
        crop_valid_mask: np.ndarray,
        *,
        use_reference: bool,
    ) -> np.ndarray:
        """Compute calibrated ``[0..1]`` float32 anomaly map at ``crop_rgb`` size."""
        ch, cw = crop_rgb.shape[:2]
        patch_grid = self._extract_patch_grid(crop_rgb)
        gh, gw, dim = patch_grid.shape

        mask_grid = cv2.resize(
            (crop_valid_mask > 0).astype(np.float32),
            (gw, gh),
            interpolation=cv2.INTER_AREA,
        )
        valid_2d = mask_grid >= 0.70
        # Suppress 1-patch outermost crop border to avoid ViT edge positional bias.
        if gh > 4 and gw > 4:
            valid_2d[0, :] = False
            valid_2d[-1, :] = False
            valid_2d[:, 0] = False
            valid_2d[:, -1] = False
        if int(np.count_nonzero(valid_2d)) < max(8, self.k_neighbors + 2):
            return np.zeros((ch, cw), dtype=np.float32)

        ys_np, xs_np = np.nonzero(valid_2d)
        flat_idx = torch.from_numpy((ys_np * gw + xs_np).astype(np.int64)).to(self.device)
        feats = patch_grid.reshape(gh * gw, dim)[flat_idx]  # (N, D)
        n = feats.shape[0]
        k = min(self.k_neighbors, max(1, n - 1))

        if use_reference and self._reference_bank is not None:
            sim = torch.matmul(feats, self._reference_bank.t())
            dists = 1.0 - sim
            topk_dists, _ = torch.topk(dists, k=k, dim=1, largest=False)
            raw_scores = topk_dists.mean(dim=1).detach().cpu().numpy()
            # Reference bank distances have slightly lower baseline on clean matches.
            excess = np.maximum(0.0, raw_scores - (self.baseline_dist * 0.85))
            calibrated = excess / max(self.excess_scale, 1e-5)
        else:
            sim = torch.matmul(feats, feats.t())
            dists = 1.0 - sim
            coords = torch.stack(
                [
                    torch.from_numpy(ys_np.astype(np.int64)),
                    torch.from_numpy(xs_np.astype(np.int64)),
                ],
                dim=1,
            ).to(self.device)
            dr = (coords[:, 0:1] - coords[:, 0:1].t()).abs()
            dc = (coords[:, 1:2] - coords[:, 1:2].t()).abs()
            local_mask = (dr <= self.exclude_radius) & (dc <= self.exclude_radius)
            # Fall back to excluding only self if nearly all patches were masked.
            if torch.all(local_mask.sum(dim=1) >= n - 1):
                local_mask = torch.eye(n, dtype=torch.bool, device=self.device)

            dists = dists.masked_fill(local_mask, float("inf"))
            topk_dists, _ = torch.topk(dists, k=k, dim=1, largest=False)
            finite_mask = torch.isfinite(topk_dists)
            safe_dists = torch.where(finite_mask, topk_dists, torch.zeros_like(topk_dists))
            denom = finite_mask.sum(dim=1).clamp(min=1)
            raw_scores = (safe_dists.sum(dim=1) / denom).detach().cpu().numpy()

            baseline = float(np.percentile(raw_scores, 35))
            med = float(np.median(raw_scores))
            mad = float(np.median(np.abs(raw_scores - med)))
            robust_std = max(1.4826 * mad, 0.025)
            z = np.maximum(0.0, (raw_scores - baseline) / robust_std - self.zscore_offset)
            z_norm = z / max(self.zscore_scale, 1e-5)

            abs_excess = np.maximum(0.0, raw_scores - max(baseline + 0.03, self.baseline_dist))
            abs_norm = abs_excess / max(self.excess_scale, 1e-5)

            # Require both statistical outlierness and meaningful absolute cosine separation.
            calibrated = np.sqrt(np.clip(z_norm, 0.0, 1.5) * np.clip(abs_norm, 0.0, 1.5))

        grid_scores = np.zeros((gh, gw), dtype=np.float32)
        grid_scores[ys_np, xs_np] = np.clip(calibrated, 0.0, 1.0).astype(np.float32)

        # Lightly smooth on the patch grid inside valid support to avoid blocky seams.
        blurred = cv2.GaussianBlur(grid_scores, (3, 3), sigmaX=0.85, sigmaY=0.85)
        grid_scores = np.where(valid_2d, np.maximum(grid_scores * 0.65, blurred), 0.0)

        full_crop_map = cv2.resize(grid_scores, (cw, ch), interpolation=cv2.INTER_LINEAR)
        full_crop_map *= (crop_valid_mask > 0).astype(np.float32)
        return np.clip(full_crop_map, 0.0, 1.0).astype(np.float32)

    def score_map(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> tuple[np.ndarray, list[DefectProposal]]:
        """Return ``(anomaly_map_float32_HW, connected_proposals)``."""
        self.load()

        h, w = image_rgb.shape[:2]
        valid_mask = self._erode_hide_mask(hide)
        if not np.any(valid_mask):
            return np.zeros((h, w), dtype=np.float32), []

        work_rgb = prepare_hide_masked_image(image_rgb, hide)
        use_ref = self._can_use_reference(work_rgb, valid_mask)

        ys, xs = np.nonzero(valid_mask)
        ry1, ry2 = int(ys.min()), int(ys.max()) + 1
        rx1, rx2 = int(xs.min()), int(xs.max()) + 1
        roi_w, roi_h = rx2 - rx1, ry2 - ry1

        global_map = np.zeros((h, w), dtype=np.float32)
        global_crop_rgb = np.ascontiguousarray(work_rgb[ry1:ry2, rx1:rx2])
        global_crop_mask = valid_mask[ry1:ry2, rx1:rx2]
        global_map[ry1:ry2, rx1:rx2] = self._score_crop(
            global_crop_rgb,
            global_crop_mask,
            use_reference=use_ref,
        )

        combined_map = global_map.copy()
        if max(roi_w, roi_h) > self.tile_trigger_px:
            tiles: list[TileBox] = generate_hide_tiles(
                (h, w),
                hide_mask=valid_mask,
                tile_size=self.tile_size,
                overlap=self.tile_overlap,
                include_global=False,
            )
            tile_accum = np.zeros((h, w), dtype=np.float32)
            tile_max = np.zeros((h, w), dtype=np.float32)
            tile_weight = np.zeros((h, w), dtype=np.float32)

            for tile in tiles:
                crop_mask = valid_mask[tile.y1 : tile.y2, tile.x1 : tile.x2]
                if int(np.count_nonzero(crop_mask)) < 64:
                    continue
                crop_rgb = np.ascontiguousarray(work_rgb[tile.y1 : tile.y2, tile.x1 : tile.x2])
                t_score = self._score_crop(crop_rgb, crop_mask, use_reference=use_ref)
                tile_accum[tile.y1 : tile.y2, tile.x1 : tile.x2] += t_score
                tile_weight[tile.y1 : tile.y2, tile.x1 : tile.x2] += 1.0
                tile_max[tile.y1 : tile.y2, tile.x1 : tile.x2] = np.maximum(
                    tile_max[tile.y1 : tile.y2, tile.x1 : tile.x2],
                    t_score,
                )

            has_tiles = tile_weight > 0
            tile_blend = np.zeros((h, w), dtype=np.float32)
            tile_blend[has_tiles] = 0.55 * tile_max[has_tiles] + 0.45 * (
                tile_accum[has_tiles] / tile_weight[has_tiles]
            )
            # Combine global context with high-res tiles while damping single-tile noise spikes.
            combined_map = np.where(
                global_map >= 0.22,
                np.maximum(global_map, tile_blend),
                0.70 * tile_blend + 0.30 * global_map,
            )

        combined_map = np.clip(combined_map, 0.0, 1.0).astype(np.float32)
        combined_map *= (valid_mask > 0).astype(np.float32)

        proposals = self._extract_proposals(combined_map, valid_mask, use_reference=use_ref)
        return combined_map, proposals

    def _extract_proposals(
        self,
        anomaly_map: np.ndarray,
        valid_mask: np.ndarray,
        *,
        use_reference: bool,
    ) -> list[DefectProposal]:
        hide_area = max(1, int(np.count_nonzero(valid_mask)))
        min_area = max(self.min_blob_area_px, int(round(0.00005 * hide_area)))

        high_mask = anomaly_map >= self.anomaly_thresh
        if not np.any(high_mask):
            return []

        low_thresh = self.anomaly_thresh * self.hysteresis_low_frac
        low_mask = (anomaly_map >= low_thresh).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_mask, connectivity=8)

        proposals: list[DefectProposal] = []
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            comp_mask = labels == comp_id
            comp_scores = anomaly_map[comp_mask]
            peak_score = float(np.max(comp_scores))
            if peak_score < self.anomaly_thresh:
                continue

            # Reject diffuse global illumination drifts that cover >35% of the hide.
            if area > int(0.35 * hide_area):
                continue

            p90_score = float(np.percentile(comp_scores, 90))
            mean_score = float(np.mean(comp_scores))
            score = float(np.clip(0.55 * peak_score + 0.45 * p90_score, 0.0, 1.0))

            masked_scores = np.where(comp_mask, anomaly_map, -1.0)
            py, px = np.unravel_index(int(np.argmax(masked_scores)), anomaly_map.shape)
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

            proposals.append(
                DefectProposal(
                    box_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                    score=score,
                    label="surface_anomaly",
                    source="dinov2_anomaly",
                    mask=comp_mask.astype(np.uint8),
                    prompt_point_xy=(float(px), float(py)),
                    metadata={
                        "mode": "reference_knn" if use_reference else "intra_hide_self_sim",
                        "peak_score": peak_score,
                        "p90_score": p90_score,
                        "mean_score": mean_score,
                        "area_px": area,
                    },
                )
            )

        proposals.sort(key=lambda p: p.score, reverse=True)
        return proposals

    def propose(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        """Return anomaly blob :class:`DefectProposal` objects for ``image_rgb``."""
        _, proposals = self.score_map(image_rgb, hide)
        return proposals

    def unload(self) -> None:
        """Release model weights and clear accelerator cache (preserves reference bank on CPU)."""
        dev = self.device
        if self._reference_bank is not None:
            self._reference_bank = self._reference_bank.detach().cpu()
        self._model = None
        self._processor = None
        clear_device_cache(dev)
