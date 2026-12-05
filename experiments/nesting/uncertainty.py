"""Monte Carlo Dropout stochastic inference for per-pixel predictive variance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from experiments.core.schema import HideSegmentationResult, RefinedDefect
from experiments.stages.layer1_propose import (
    canonicalize_defect_label,
    interior_prompt_point,
    prepare_hide_masked_image,
)

CANONICAL_CLASSES: tuple[str, ...] = (
    "background",
    "color",
    "cut",
    "fold",
    "glue",
    "hole",
    "poke",
    "scratch",
    "surface_anomaly",
)
_CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}


@dataclass
class MCDropoutResult:
    """Outputs of N-pass Monte Carlo Dropout segmentation inference.

    Attributes:
        mean_prob_map: ``(H, W)`` float32 mean predicted defect probability in ``[0, 1]``.
        variance_map: ``(H, W)`` float32 per-pixel predictive variance across ``N`` passes.
        class_map: ``(H, W)`` uint8 dominant predicted class ID (``0`` = background).
        class_names: Ordered class names corresponding to IDs in ``class_map``.
        defects: Aggregated :class:`RefinedDefect` instances extracted from ``mean_prob_map``
            (augmented with per-instance mean/max predictive variance in ``metadata``).
        n_passes: Number of stochastic forward passes executed.
        dropout_p: Active dropout probability used during MC inference.
        ood_warning: True when elevated predictive variance spans an abnormal hide fraction.
        ood_fraction: Fraction of hide pixels with ``variance >= ood_var_thresh``.
        pass_detection_counts: Number of detections returned on each stochastic pass.
        latency_ms: Total MC inference time in milliseconds.
    """

    mean_prob_map: np.ndarray
    variance_map: np.ndarray
    class_map: np.ndarray
    class_names: list[str]
    defects: list[RefinedDefect]
    n_passes: int
    dropout_p: float
    ood_warning: bool = False
    ood_fraction: float = 0.0
    pass_detection_counts: list[int] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary without dense pixel arrays."""
        h, w = self.mean_prob_map.shape[:2]
        nz = self.variance_map > 1e-5
        return {
            "shape": [int(h), int(w)],
            "n_passes": int(self.n_passes),
            "dropout_p": float(self.dropout_p),
            "max_variance": float(self.variance_map.max()) if self.variance_map.size else 0.0,
            "mean_nonzero_variance": float(self.variance_map[nz].mean()) if np.any(nz) else 0.0,
            "nonzero_variance_px": int(np.count_nonzero(nz)),
            "ood_warning": bool(self.ood_warning),
            "ood_fraction": float(self.ood_fraction),
            "pass_detection_counts": [int(c) for c in self.pass_detection_counts],
            "defect_count": len(self.defects),
            "latency_ms": float(self.latency_ms),
        }


def _resolve_rfdetr_label(class_names: Any, class_id: int) -> str:
    if isinstance(class_names, dict):
        raw = str(class_names.get(class_id, class_id))
    elif isinstance(class_names, (list, tuple)) and 0 <= class_id < len(class_names):
        raw = str(class_names[class_id])
    else:
        raw = str(class_id)
    return canonicalize_defect_label(raw, preserve_rfdetr=True)


def _extract_contours_waypoints(mask_u8: np.ndarray, epsilon_px: float = 3.0) -> list[list[float]]:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    largest = max(cnts, key=cv2.contourArea)
    approx = cv2.approxPolyDP(largest, epsilon_px, True)
    return [[float(pt[0][0]), float(pt[0][1])] for pt in approx]


def _build_instances_from_maps(
    mean_prob_map: np.ndarray,
    variance_map: np.ndarray,
    class_map: np.ndarray,
    silhouette_bool: np.ndarray,
    *,
    prob_threshold: float = 0.18,
    min_area_px: int = 36,
    deterministic_defects: list[RefinedDefect] | None = None,
) -> list[RefinedDefect]:
    """Extract contiguous defect instances and attach per-instance uncertainty stats."""
    fg_mask = ((mean_prob_map >= prob_threshold) & silhouette_bool).astype(np.uint8)
    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)

    instances: list[RefinedDefect] = []
    next_id = 1

    # Preserve deterministic Layer-0 topological holes first so physical cutouts are always tracked.
    occupied = np.zeros_like(fg_mask, dtype=bool)
    if deterministic_defects:
        for det in deterministic_defects:
            dmask = (np.asarray(det.mask) > 0) & silhouette_bool
            area = int(np.count_nonzero(dmask))
            if area < min_area_px:
                continue
            ys, xs = np.nonzero(dmask)
            box = (
                float(xs.min()),
                float(ys.min()),
                float(xs.max() + 1),
                float(ys.max() + 1),
            )
            var_vals = variance_map[dmask]
            mean_var = float(var_vals.mean()) if var_vals.size else 0.0
            max_var = float(var_vals.max()) if var_vals.size else 0.0
            meta = dict(det.metadata)
            meta.update({"mean_variance": mean_var, "max_variance": max_var})
            instances.append(
                RefinedDefect(
                    defect_id=next_id,
                    label=det.label,
                    confidence=float(det.confidence),
                    box_xyxy=box,
                    mask=dmask.astype(np.uint8),
                    area_px=area,
                    centroid_px=det.centroid_px,
                    sources=list(det.sources),
                    waypoints_px=list(det.waypoints_px),
                    metadata=meta,
                )
            )
            occupied |= dmask
            next_id += 1

    for comp_idx in range(1, num_labels):
        comp_area = int(stats[comp_idx, cv2.CC_STAT_AREA])
        if comp_area < min_area_px:
            continue
        comp_mask = (cc_labels == comp_idx) & (~occupied)
        area = int(np.count_nonzero(comp_mask))
        if area < min_area_px:
            continue

        ys, xs = np.nonzero(comp_mask)
        box = (
            float(xs.min()),
            float(ys.min()),
            float(xs.max() + 1),
            float(ys.max() + 1),
        )
        cls_vals = class_map[comp_mask]
        cls_vals = cls_vals[cls_vals > 0]
        if cls_vals.size > 0:
            counts = np.bincount(cls_vals, minlength=len(CANONICAL_CLASSES))
            dominant_id = int(np.argmax(counts))
            label = CANONICAL_CLASSES[dominant_id]
        else:
            label = "surface_anomaly"

        probs = mean_prob_map[comp_mask]
        vars_ = variance_map[comp_mask]
        mean_conf = float(probs.mean())
        peak_conf = float(probs.max())
        mean_var = float(vars_.mean())
        max_var = float(vars_.max())

        mask_u8 = comp_mask.astype(np.uint8)
        cx, cy = interior_prompt_point(mask_u8, box)
        waypoints = _extract_contours_waypoints(mask_u8)

        instances.append(
            RefinedDefect(
                defect_id=next_id,
                label=label,
                confidence=mean_conf,
                box_xyxy=box,
                mask=mask_u8,
                area_px=area,
                centroid_px=(float(cx), float(cy)),
                sources=["rfdetr_mc_dropout"],
                waypoints_px=waypoints,
                metadata={
                    "peak_confidence": peak_conf,
                    "mean_variance": mean_var,
                    "max_variance": max_var,
                },
            )
        )
        next_id += 1

    return instances


class _MCDropoutContext:
    """Temporarily activates PyTorch Dropout modules during ``predict()``."""

    def __init__(
        self,
        torch_model: nn.Module | None,
        dropout_p: float,
        target_substrings: tuple[str, ...] = ("decoder",),
    ) -> None:
        self.torch_model = torch_model
        self.dropout_p = float(dropout_p)
        self.target_substrings = target_substrings
        self._saved: list[tuple[nn.Dropout, float, bool]] = []
        self._hooks: list[Any] = []

    def __enter__(self) -> _MCDropoutContext:
        if self.torch_model is None or self.dropout_p <= 0.0:
            return self

        def _force_train(mod: nn.Module, _inp: Any) -> None:
            mod.train()
            return None

        for name, mod in self.torch_model.named_modules():
            if isinstance(mod, nn.Dropout) and any(
                sub in name for sub in self.target_substrings
            ):
                self._saved.append((mod, float(mod.p), bool(mod.training)))
                mod.p = self.dropout_p
                self._hooks.append(mod.register_forward_pre_hook(_force_train))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for hk in self._hooks:
            try:
                hk.remove()
            except Exception:
                pass
        self._hooks.clear()
        for mod, orig_p, orig_train in self._saved:
            mod.p = orig_p
            mod.train(orig_train)
        self._saved.clear()


def _resolve_inner_nn_module(rfdetr_model: Any) -> nn.Module | None:
    """Walk RF-DETR wrapper attributes to locate the underlying ``nn.Module``."""
    cur = getattr(rfdetr_model, "_model", rfdetr_model)
    for _ in range(4):
        if isinstance(cur, nn.Module):
            return cur
        nxt = getattr(cur, "model", None)
        if nxt is None:
            break
        cur = nxt
    return cur if isinstance(cur, nn.Module) else None


def run_mc_dropout_segmentation(
    image_rgb: np.ndarray,
    hide: HideSegmentationResult,
    *,
    rfdetr_model: Any | None = None,
    predict_fn: Callable[[np.ndarray, float], Any] | None = None,
    class_names: Any = None,
    n_passes: int = 6,
    dropout_p: float = 0.06,
    min_conf: float = 0.18,
    prob_threshold: float = 0.18,
    min_area_px: int = 36,
    ood_var_thresh: float = 0.015,
    ood_area_frac: float = 0.15,
    deterministic_defects: list[RefinedDefect] | None = None,
    dropout_targets: tuple[str, ...] = ("decoder",),
) -> MCDropoutResult:
    """Execute ``n_passes`` stochastic forward passes and aggregate variance maps.

    Args:
        image_rgb: Input RGB ``uint8`` image ``(H, W, 3)``.
        hide: Layer-0 hide segmentation result restricting predictions to the hide.
        rfdetr_model: Loaded ``RFDETRSegMedium`` (or ``RFDETRProposer._model``).
        predict_fn: Optional custom ``(image_rgb, threshold) -> Detections`` callable
            used instead of ``rfdetr_model.predict`` (useful for testing/stubs).
        class_names: Optional class-ID mapping when ``predict_fn`` is supplied.
        n_passes: Number of stochastic MC-Dropout forward passes ``N >= 1``.
        dropout_p: Dropout probability applied to target layers during MC passes.
        min_conf: Low confidence threshold passed to the detector per pass so ambiguous
            candidates are retained for variance estimation rather than prematurely pruned.
        prob_threshold: Threshold on ``mean_prob_map`` for instance extraction.
        min_area_px: Minimum contiguous instance area in pixels.
        ood_var_thresh: Pixel variance level counted as elevated uncertainty for OOD checks.
        ood_area_frac: Hide fraction above which ``ood_warning`` is raised.
        deterministic_defects: Optional deterministic Layer-0 defects (e.g., topological holes)
            to merge into the returned defect instance inventory.
        dropout_targets: Module name substrings whose ``nn.Dropout`` layers are activated.
    """
    t0 = time.perf_counter()
    h, w = image_rgb.shape[:2]
    sil = np.asarray(hide.silhouette_mask) > 0
    hide_area = max(1, int(np.count_nonzero(sil)))

    if predict_fn is None:
        if rfdetr_model is None:
            raise ValueError("Provide either 'rfdetr_model' or 'predict_fn'.")
        predict_fn = rfdetr_model.predict
        if class_names is None:
            class_names = getattr(rfdetr_model, "class_names", {})

    work_rgb = prepare_hide_masked_image(image_rgb, hide)
    inner_nn = _resolve_inner_nn_module(rfdetr_model) if rfdetr_model is not None else None

    n_passes = max(1, int(n_passes))
    acc_prob = np.zeros((h, w), dtype=np.float32)
    acc_prob_sq = np.zeros((h, w), dtype=np.float32)
    class_votes = np.zeros((len(CANONICAL_CLASSES), h, w), dtype=np.float32)
    det_counts: list[int] = []

    with _MCDropoutContext(inner_nn, dropout_p=dropout_p, target_substrings=dropout_targets):
        for _ in range(n_passes):
            det = predict_fn(work_rgb, float(min_conf))
            boxes = getattr(det, "xyxy", None)
            if boxes is None or len(boxes) == 0:
                det_counts.append(0)
                continue

            confs = np.asarray(det.confidence, dtype=np.float32).reshape(-1)
            cls_ids = np.asarray(det.class_id, dtype=np.int64).reshape(-1)
            masks = getattr(det, "mask", None)
            det_counts.append(len(confs))

            pass_prob = np.zeros((h, w), dtype=np.float32)
            for idx in range(len(confs)):
                conf = float(np.clip(confs[idx], 0.0, 1.0))
                if conf < min_conf:
                    continue

                label = _resolve_rfdetr_label(class_names, int(cls_ids[idx]))
                if masks is not None and idx < len(masks) and masks[idx] is not None:
                    mk = np.asarray(masks[idx], dtype=np.float32)
                    if mk.shape[:2] != (h, w):
                        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_LINEAR)
                    if mk.max() > 1.0:
                        mk = mk / 255.0
                    # Preserve soft boundaries if raw logits/probs provided; otherwise binary * conf
                    region = np.clip(mk, 0.0, 1.0)
                else:
                    bx1, by1, bx2, by2 = (int(round(v)) for v in boxes[idx])
                    region = np.zeros((h, w), dtype=np.float32)
                    region[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)] = 1.0

                area_frac = float(np.count_nonzero((region > 0.5) & sil)) / float(hide_area)
                if area_frac > 0.25 and label not in {"color", "stain", "discoloration"}:
                    continue

                contrib = (region * conf) * sil
                pass_prob = np.maximum(pass_prob, contrib)

                cid = _CLASS_TO_ID.get(label, _CLASS_TO_ID["surface_anomaly"])
                class_votes[cid] += contrib

            acc_prob += pass_prob
            acc_prob_sq += pass_prob * pass_prob

    mean_prob_map = (acc_prob / float(n_passes)) * sil
    variance_map = np.maximum(0.0, (acc_prob_sq / float(n_passes)) - (mean_prob_map ** 2)) * sil

    best_fg_id = np.argmax(class_votes[1:], axis=0) + 1
    class_map = np.where((mean_prob_map >= prob_threshold) & sil, best_fg_id, 0).astype(np.uint8)

    # Stamp deterministic/upstream defects into mean/class maps using their actual class IDs.
    if deterministic_defects:
        for det in deterministic_defects:
            dmask = (np.asarray(det.mask) > 0) & sil
            if np.any(dmask):
                norm_lbl = canonicalize_defect_label(det.label, preserve_rfdetr=True)
                cid = _CLASS_TO_ID.get(norm_lbl, _CLASS_TO_ID["surface_anomaly"])
                mean_prob_map[dmask] = np.maximum(mean_prob_map[dmask], float(det.confidence))
                class_map[dmask] = cid

    instances = _build_instances_from_maps(
        mean_prob_map,
        variance_map,
        class_map,
        sil,
        prob_threshold=prob_threshold,
        min_area_px=min_area_px,
        deterministic_defects=deterministic_defects,
    )

    elevated = (variance_map >= float(ood_var_thresh)) & sil
    ood_fraction = float(np.count_nonzero(elevated) / hide_area)
    ood_warning = bool(ood_fraction >= float(ood_area_frac))

    return MCDropoutResult(
        mean_prob_map=mean_prob_map.astype(np.float32),
        variance_map=variance_map.astype(np.float32),
        class_map=class_map,
        class_names=list(CANONICAL_CLASSES),
        defects=instances,
        n_passes=n_passes,
        dropout_p=float(dropout_p),
        ood_warning=ood_warning,
        ood_fraction=ood_fraction,
        pass_detection_counts=det_counts,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
