"""Self-contained RF-DETR + CIE Lab baseline runner for comparison benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from experiments.core.device import (
    clear_device_cache,
    get_memory_stats_mb,
    load_rgb_image,
    preferred_dtype,
    reset_peak_memory_stats,
    select_device,
)
from experiments.core.schema import (
    DefectProposal,
    HideSegmentationResult,
    InspectionResult,
    RefinedDefect,
)
from experiments.stages.layer0_hide._classical_mask import (
    create_leather_mask,
    fill_outer_contour,
)

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


class _StandaloneBaselineInspector:
    """Minimal standalone equivalent of the baseline RF-DETR + Lab hide inspector."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        min_conf: float = 0.40,
    ) -> None:
        from rfdetr import RFDETRSegMedium

        ckpt = Path(model_path) if model_path is not None else (_WORKSPACE_ROOT / "checkpoint_best_total-2.pth")
        if not ckpt.is_file():
            raise FileNotFoundError(f"RF-DETR checkpoint not found: {ckpt}")

        dev = select_device(device)
        self.device = "xpu" if dev.type == "xpu" else ("cuda" if dev.type == "cuda" else "cpu")
        self.default_min_conf = float(min_conf)
        self._model = RFDETRSegMedium.from_checkpoint(str(ckpt.resolve()), device=self.device)
        self.class_names = getattr(self._model, "class_names", {})

    def _resolve_name(self, cid: int) -> str:
        if isinstance(self.class_names, dict):
            return str(self.class_names.get(cid, cid))
        if isinstance(self.class_names, (list, tuple)) and 0 <= cid < len(self.class_names):
            return str(self.class_names[cid])
        return str(cid)

    def inspect(self, image_rgb: np.ndarray, min_conf: float | None = None) -> dict[str, Any]:
        h, w = image_rgb.shape[:2]
        thresh = self.default_min_conf if min_conf is None else float(min_conf)
        raw_mask = create_leather_mask(image_rgb, fill_holes=True)
        silhouette = fill_outer_contour(raw_mask)
        hide_area = max(1, int(np.count_nonzero(silhouette)))

        det = self._model.predict(image_rgb, threshold=thresh)
        boxes = getattr(det, "xyxy", None)
        confs = getattr(det, "confidence", None)
        cids = getattr(det, "class_id", None)
        masks = getattr(det, "mask", None)

        targets: list[dict[str, Any]] = []
        defect_mask = np.zeros((h, w), dtype=np.uint8)
        if boxes is not None and len(boxes) > 0:
            order = np.argsort(-np.asarray(confs, dtype=np.float64))
            for idx in order:
                box = np.asarray(boxes[idx], dtype=np.float64)
                conf = float(confs[idx])
                label = self._resolve_name(int(cids[idx]))
                seg = None
                if masks is not None and idx < len(masks) and masks[idx] is not None:
                    m = np.asarray(masks[idx], dtype=np.float32)
                    if m.shape != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                    seg = (m > 0.5).astype(np.uint8)
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                if seg is not None:
                    total_a = int(np.count_nonzero(seg))
                    inside_a = int(np.count_nonzero(seg & silhouette))
                else:
                    roi = silhouette[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                    total_a = int(roi.size)
                    inside_a = int(np.count_nonzero(roi))
                if total_a == 0 or (inside_a / float(total_a)) < 0.5:
                    continue
                if "color" not in label.lower() and (total_a / float(hide_area)) > 0.25:
                    continue

                if seg is not None and np.any(seg):
                    defect_mask |= seg
                    cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cnt = max(cnts, key=cv2.contourArea)
                    eps = 0.015 * cv2.arcLength(cnt, True)
                    wpts = [[int(pt[0][0]), int(pt[0][1])] for pt in cv2.approxPolyDP(cnt, eps, True)]
                    mom = cv2.moments(cnt)
                    cx = int(mom["m10"] / mom["m00"]) if mom["m00"] > 0 else (x1 + x2) // 2
                    cy = int(mom["m01"] / mom["m00"]) if mom["m00"] > 0 else (y1 + y2) // 2
                    area_px = int(cv2.contourArea(cnt))
                else:
                    wpts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                    defect_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 1
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    area_px = max(0, x2 - x1) * max(0, y2 - y1)

                targets.append(
                    {
                        "id": len(targets) + 1,
                        "class": label,
                        "confidence": conf,
                        "bbox_px": [x1, y1, x2, y2],
                        "centroid_px": [cx, cy],
                        "waypoints_px": wpts,
                        "area_px": area_px,
                        "area_mm2": float(area_px) / 4.0,
                    }
                )

        defect_inside = int(np.count_nonzero(defect_mask & silhouette))
        usable_pct = max(0.0, 100.0 * (1.0 - defect_inside / float(hide_area)))
        return {
            "leather_mask": silhouette,
            "defect_mask": defect_mask,
            "targets": targets,
            "leather_area_px": hide_area,
            "usable_pct": usable_pct,
            "hide_present": True,
        }


def _target_to_mask(
    target: dict[str, Any],
    image_shape: tuple[int, int],
    union_defect_mask: np.ndarray,
) -> np.ndarray:
    h, w = image_shape
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    waypoints = target.get("waypoints_px") or []
    if len(waypoints) >= 3:
        pts = np.round(np.asarray(waypoints, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(poly_mask, [pts.reshape(-1, 1, 2)], 1)
    else:
        x1, y1, x2, y2 = (int(round(v)) for v in target.get("bbox_px", [0, 0, 0, 0]))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            poly_mask[y1:y2, x1:x2] = 1

    intersected = poly_mask & (union_defect_mask > 0).astype(np.uint8)
    return intersected if int(np.count_nonzero(intersected)) > 0 else poly_mask


class BaselineRunner:
    """Runs standalone RF-DETR + CIE Lab baseline and returns ``InspectionResult``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        min_conf: float | None = None,
        optimize: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device_pref = device
        self.min_conf = min_conf
        self.optimize = optimize
        self._inspector: _StandaloneBaselineInspector | None = None

    def _ensure_loaded(self) -> _StandaloneBaselineInspector:
        if self._inspector is None:
            self._inspector = _StandaloneBaselineInspector(
                model_path=self.model_path,
                device=self.device_pref,
                min_conf=self.min_conf if self.min_conf is not None else 0.40,
            )
        return self._inspector

    def inspect_image(self, image_path: str | Path) -> InspectionResult:
        path_str = str(image_path)
        image_rgb = load_rgb_image(path_str)
        return self.inspect_rgb(image_rgb, source_name=path_str)

    def inspect_rgb(
        self,
        image_rgb: np.ndarray,
        source_name: str = "camera_frame",
        min_conf: float | None = None,
    ) -> InspectionResult:
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]

        reset_peak_memory_stats(self.device_pref)
        t0 = time.perf_counter()
        inspector = self._ensure_loaded()
        conf = self.min_conf if min_conf is None else min_conf
        raw = inspector.inspect(rgb, min_conf=conf)
        total_ms = (time.perf_counter() - t0) * 1000.0
        mem_stats = get_memory_stats_mb(getattr(inspector, "device", self.device_pref))

        silhouette_mask = (np.asarray(raw["leather_mask"]) > 0).astype(np.uint8)
        union_defect_mask = (np.asarray(raw["defect_mask"]) > 0).astype(np.uint8)
        is_full_frame = bool(int(np.count_nonzero(silhouette_mask)) >= int(0.95 * h * w))

        hole_candidates = np.zeros((h, w), dtype=np.uint8)
        proposals: list[DefectProposal] = []
        defects: list[RefinedDefect] = []

        for idx, target in enumerate(raw.get("targets", []), start=1):
            label = str(target.get("class", "unknown"))
            conf_val = float(target.get("confidence", 0.0))
            bbox = target.get("bbox_px", [0.0, 0.0, 0.0, 0.0])
            box_xyxy = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            centroid = target.get("centroid_px", [0.0, 0.0])
            centroid_px = (float(centroid[0]), float(centroid[1]))
            waypoints_px = [
                [float(pt[0]), float(pt[1])] for pt in (target.get("waypoints_px") or [])
            ]

            mask = _target_to_mask(target, (h, w), union_defect_mask)
            area_px = int(target.get("area_px") or np.count_nonzero(mask))
            source = "baseline_rfdetr"

            proposals.append(
                DefectProposal(
                    box_xyxy=box_xyxy,
                    score=conf_val,
                    label=label,
                    source=source,
                    mask=mask,
                    prompt_point_xy=centroid_px,
                )
            )
            defects.append(
                RefinedDefect(
                    defect_id=int(target.get("id", idx)),
                    label=label,
                    confidence=conf_val,
                    box_xyxy=box_xyxy,
                    mask=mask,
                    area_px=area_px,
                    centroid_px=centroid_px,
                    sources=[source],
                    waypoints_px=waypoints_px,
                    metadata={"area_mm2": float(target.get("area_mm2", 0.0))},
                )
            )

        hide_mask = (silhouette_mask & (~(hole_candidates > 0))).astype(np.uint8)
        hide_res = HideSegmentationResult(
            hide_mask=hide_mask,
            silhouette_mask=silhouette_mask,
            hole_candidates_mask=hole_candidates,
            is_full_frame=is_full_frame,
            method="baseline_lab_grabcut",
            confidence=1.0,
            latency_ms=0.0,
        )

        return InspectionResult(
            image_path=source_name,
            image_shape=(h, w),
            hide=hide_res,
            proposals=proposals,
            defects=defects,
            usable_leather_pct=float(raw.get("usable_pct", 0.0)),
            total_latency_ms=float(total_ms),
            stage_timings_ms={"baseline_total": float(total_ms)},
            peak_memory_mb=float(mem_stats.get("peak_memory_mb", 0.0)),
            anomaly_map=None,
        )

    def inspect(self, image_path: str | Path) -> InspectionResult:
        return self.inspect_image(image_path)

    def run(self, image_paths: Sequence[str | Path]) -> list[InspectionResult]:
        return [self.inspect_image(path) for path in image_paths]

    def unload(self) -> None:
        device = getattr(self._inspector, "device", self.device_pref) if self._inspector else self.device_pref
        self._inspector = None
        clear_device_cache(device)


def run_baseline(
    image_paths: Sequence[str | Path],
    model_path: str | Path | None = None,
    device: str | None = None,
    min_conf: float | None = None,
    optimize: bool = True,
    unload_after: bool = True,
) -> list[InspectionResult]:
    runner = BaselineRunner(
        model_path=model_path,
        device=device,
        min_conf=min_conf,
        optimize=optimize,
    )
    try:
        return runner.run(image_paths)
    finally:
        if unload_after:
            runner.unload()
