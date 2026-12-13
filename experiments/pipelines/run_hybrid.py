"""Configurable multi-layer hybrid leather inspection pipeline runner."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments.core import load_config
from experiments.core.device import (
    clear_device_cache,
    get_memory_stats_mb,
    load_rgb_image,
    reset_peak_memory_stats,
    select_device,
)
from experiments.core.schema import (
    DefectProposal,
    HideSegmentationResult,
    InspectionResult,
)
from experiments.stages.layer0_hide import (
    LabBaselineHideSegmenter,
    Sam2HideSegmenter,
    Sam3HideSegmenter,
    detect_topological_holes,
)
from experiments.stages.layer1_propose import (
    DINOv2AnomalyProposer,
    GroundingDINOProposer,
    RFDETRProposer,
    Sam3Proposer,
)
from experiments.stages.layer1_propose.sam3_proposer import is_sam3_download_in_progress
from experiments.stages.layer2_refine import Sam2DefectRefiner, fuse_and_filter

VALID_PRESETS = ("ungated", "sam2_sam3", "sam3_hybrid", "fast_anomaly")


def _compute_usable_pct(
    hide: HideSegmentationResult,
    defects: list[Any],
) -> float:
    sil = np.asarray(hide.silhouette_mask) > 0
    sil_area = int(np.count_nonzero(sil))
    if sil_area == 0:
        return 0.0
    if not defects:
        return 100.0
    union = np.zeros_like(sil, dtype=bool)
    for d in defects:
        if d.mask is not None:
            union |= (np.asarray(d.mask) > 0) & sil
    defect_area = int(np.count_nonzero(union))
    return float(max(0.0, 100.0 * (1.0 - defect_area / sil_area)))


class HybridPipeline:
    """Memory-safe sequential multi-layer leather defect inspection pipeline.

    Presets:
        - ``"ungated"``: SAM2 hide + topological holes + DINOv2 + GroundingDINO
          + RF-DETR + SAM2 mask refinement + Layer-2 fusion gate.
        - ``"sam2_sam3"``: SAM2 hide + topological holes + SAM3 concept
          proposer + DINOv2 + RF-DETR + SAM2 mask refinement + Layer-2 fusion gate.
        - ``"sam3_hybrid"``: SAM3 hide + topological holes + SAM3 concept
          proposer + DINOv2 + RF-DETR + SAM2 mask refinement + Layer-2 fusion gate.
        - ``"fast_anomaly"``: Lab (or SAM2) hide + topological holes + DINOv2 +
          RF-DETR + Layer-2 fusion gate (skips GroundingDINO/SAM3/SAM2 refiner).
    """

    def __init__(
        self,
        preset: str = "ungated",
        device: str | None = None,
        config_path: str | Path | None = None,
        hide_method: str | None = None,
        use_sam2_refine: bool | None = None,
        unload_between_stages: bool | None = None,
        reference_images_rgb: Sequence[np.ndarray] | None = None,
        local_files_only: bool = True,
        rfdetr_min_conf: float | None = None,
        dinov2_anomaly_thresh: float | None = None,
        sam3_threshold: float | None = None,
        single_source_min_conf: float | None = None,
        shared_stages: dict[str, Any] | None = None,
    ) -> None:
        if preset not in VALID_PRESETS:
            raise ValueError(
                f"Unknown preset '{preset}'. Expected one of {VALID_PRESETS}."
            )
        self.preset = preset
        self.cfg = load_config(config_path)
        if rfdetr_min_conf is not None:
            self.cfg.setdefault("layer1_propose", {})["rfdetr_min_conf"] = float(rfdetr_min_conf)
        if dinov2_anomaly_thresh is not None:
            self.cfg.setdefault("layer1_propose", {})["dinov2_anomaly_thresh"] = float(dinov2_anomaly_thresh)
        if sam3_threshold is not None:
            self.cfg.setdefault("layer1_propose", {})["sam3_threshold"] = float(sam3_threshold)
        if single_source_min_conf is not None:
            self.cfg.setdefault("layer2_refine", {})["single_source_min_conf"] = float(single_source_min_conf)

        dev_cfg = self.cfg.get("device", {})
        self.device_pref = device if device is not None else dev_cfg.get("preferred", "xpu")
        self.device = select_device(self.device_pref)

        if unload_between_stages is None:
            self.unload_between_stages = bool(dev_cfg.get("unload_between_stages", True))
        else:
            self.unload_between_stages = bool(unload_between_stages)

        if hide_method is not None and hide_method != "auto":
            self.hide_method = hide_method
        elif preset == "sam3_hybrid":
            self.hide_method = "sam3"
        elif preset in {"ungated", "sam2_sam3"}:
            self.hide_method = "sam2"
        else:
            self.hide_method = "lab"

        if use_sam2_refine is not None:
            self.use_sam2_refine = bool(use_sam2_refine)
        else:
            self.use_sam2_refine = preset in {"ungated", "sam2_sam3", "sam3_hybrid"}

        self.reference_images_rgb = (
            list(reference_images_rgb) if reference_images_rgb is not None else None
        )
        self.local_files_only = bool(local_files_only)
        self._stages: dict[str, Any] = shared_stages if shared_stages is not None else {}
        self._sync_cached_stage_thresholds()

    def _sync_cached_stage_thresholds(self) -> None:
        l1_cfg = self.cfg.get("layer1_propose", {})
        if "rfdetr" in self._stages and "rfdetr_min_conf" in l1_cfg:
            self._stages["rfdetr"].min_conf = float(l1_cfg["rfdetr_min_conf"])
        if "dinov2" in self._stages and "dinov2_anomaly_thresh" in l1_cfg:
            self._stages["dinov2"].anomaly_thresh = float(l1_cfg["dinov2_anomaly_thresh"])
        if "sam3" in self._stages and "sam3_threshold" in l1_cfg:
            self._stages["sam3"].threshold = float(l1_cfg["sam3_threshold"])

    def _get_stage(self, key: str, factory: Any) -> Any:
        if not self.unload_between_stages and key in self._stages:
            return self._stages[key]
        stage = factory()
        if not self.unload_between_stages:
            self._stages[key] = stage
        return stage

    def loaded_stage_names(self) -> list[str]:
        """Return names of currently cached model stages held in memory."""
        return sorted(self._stages.keys())

    def update_runtime_options(
        self,
        *,
        rfdetr_min_conf: float | None = None,
        dinov2_anomaly_thresh: float | None = None,
        sam3_threshold: float | None = None,
        single_source_min_conf: float | None = None,
        reference_images_rgb: Sequence[np.ndarray] | None = None,
        clear_reference: bool = False,
    ) -> None:
        """Update thresholds or reference bank on an already-loaded pipeline."""
        if rfdetr_min_conf is not None:
            val = float(rfdetr_min_conf)
            self.cfg.setdefault("layer1_propose", {})["rfdetr_min_conf"] = val
            if "rfdetr" in self._stages:
                self._stages["rfdetr"].min_conf = val
        if dinov2_anomaly_thresh is not None:
            val = float(dinov2_anomaly_thresh)
            self.cfg.setdefault("layer1_propose", {})["dinov2_anomaly_thresh"] = val
            if "dinov2" in self._stages:
                self._stages["dinov2"].anomaly_thresh = val
        if sam3_threshold is not None:
            val = float(sam3_threshold)
            self.cfg.setdefault("layer1_propose", {})["sam3_threshold"] = val
            if "sam3" in self._stages:
                self._stages["sam3"].threshold = val
        if single_source_min_conf is not None:
            self.cfg.setdefault("layer2_refine", {})["single_source_min_conf"] = float(
                single_source_min_conf
            )
        if clear_reference:
            self.reference_images_rgb = None
            if "dinov2" in self._stages and hasattr(self._stages["dinov2"], "clear_reference"):
                self._stages["dinov2"].clear_reference()
        elif reference_images_rgb is not None:
            self.reference_images_rgb = list(reference_images_rgb)
            if "dinov2" in self._stages:
                self._stages["dinov2"].fit_reference(self.reference_images_rgb)

    def _make_hide_segmenter(self) -> Any:
        l0_cfg = self.cfg.get("layer0_hide", {})
        if self.hide_method == "sam3":
            sam3_id = str(l0_cfg.get("sam3_model_id", "facebook/sam3"))
            if is_sam3_download_in_progress(sam3_id):
                raise RuntimeError(
                    f"{sam3_id} download is currently in progress; wait before running sam3_hybrid."
                )
            return Sam3HideSegmenter(
                model_id=sam3_id,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        if self.hide_method == "sam2":
            return Sam2HideSegmenter(
                sam2_model_id=str(l0_cfg.get("sam2_model_id", "facebook/sam2.1-hiera-tiny")),
                grounding_dino_model_id=str(
                    l0_cfg.get("grounding_dino_model_id", "IDEA-Research/grounding-dino-tiny")
                ),
                device=self.device,
                local_files_only=self.local_files_only,
            )
        return LabBaselineHideSegmenter(
            work_size=int(l0_cfg.get("work_size", 900)),
            min_bg_fraction=float(l0_cfg.get("min_bg_fraction", 0.03)),
        )

    def _make_dinov2(self) -> DINOv2AnomalyProposer:
        l1_cfg = self.cfg.get("layer1_propose", {})
        proposer = DINOv2AnomalyProposer(
            model_id=str(l1_cfg.get("dinov2_model_id", "facebook/dinov2-small")),
            device=self.device,
            input_size=int(l1_cfg.get("dinov2_input_size", 518)),
            k_neighbors=int(l1_cfg.get("dinov2_k_neighbors", 5)),
            exclude_radius=int(l1_cfg.get("dinov2_exclude_radius", 2)),
            anomaly_thresh=float(l1_cfg.get("dinov2_anomaly_thresh", 0.55)),
            min_blob_area_px=int(l1_cfg.get("dinov2_min_blob_area_px", 100)),
            local_files_only=self.local_files_only,
        )
        if self.reference_images_rgb:
            proposer.fit_reference(self.reference_images_rgb)
        return proposer

    def _make_rfdetr(self) -> RFDETRProposer:
        l1_cfg = self.cfg.get("layer1_propose", {})
        tile_cfg = self.cfg.get("tiling", {})
        return RFDETRProposer(
            checkpoint_path=l1_cfg.get("rfdetr_checkpoint", "checkpoint_best_total-2.pth"),
            device=self.device,
            min_conf=float(l1_cfg.get("rfdetr_min_conf", 0.20)),
            tile_size=int(tile_cfg.get("tile_size", 768)),
            overlap=float(tile_cfg.get("overlap", 0.25)),
            include_global=bool(tile_cfg.get("include_global", True)),
            nms_iou_thresh=float(tile_cfg.get("nms_iou_thresh", 0.55)),
            containment_thresh=float(tile_cfg.get("containment_thresh", 0.70)),
        )

    def _make_grounding_dino(self) -> GroundingDINOProposer:
        l1_cfg = self.cfg.get("layer1_propose", {})
        tile_cfg = self.cfg.get("tiling", {})
        prompt_groups = l1_cfg.get("grounding_dino_prompt_groups")
        if not prompt_groups and l1_cfg.get("grounding_dino_prompts"):
            terms = [str(t).strip() for t in l1_cfg["grounding_dino_prompts"] if str(t).strip()]
            if terms:
                mid = max(1, (len(terms) + 1) // 2)
                prompt_groups = [
                    ". ".join(terms[:mid]) + ".",
                    *( [". ".join(terms[mid:]) + "."] if terms[mid:] else [] ),
                ]
        return GroundingDINOProposer(
            model_id=str(
                l1_cfg.get("grounding_dino_model_id", "IDEA-Research/grounding-dino-tiny")
            ),
            device=self.device,
            prompt_groups=prompt_groups,
            box_threshold=float(l1_cfg.get("grounding_dino_box_thresh", 0.22)),
            text_threshold=float(l1_cfg.get("grounding_dino_text_thresh", 0.20)),
            tile_size=int(tile_cfg.get("tile_size", 768)),
            overlap=float(tile_cfg.get("overlap", 0.25)),
            include_global=bool(tile_cfg.get("include_global", True)),
            nms_iou_thresh=float(tile_cfg.get("nms_iou_thresh", 0.50)),
            containment_thresh=float(tile_cfg.get("containment_thresh", 0.70)),
            local_files_only=self.local_files_only,
        )

    def _make_sam3_proposer(self) -> Sam3Proposer:
        l1_cfg = self.cfg.get("layer1_propose", {})
        tile_cfg = self.cfg.get("tiling", {})
        sam3_id = str(l1_cfg.get("sam3_model_id", "facebook/sam3"))
        if is_sam3_download_in_progress(sam3_id):
            raise RuntimeError(
                f"{sam3_id} download is currently in progress; wait before running sam3_hybrid."
            )
        return Sam3Proposer(
            model_id=sam3_id,
            device=self.device,
            concepts=l1_cfg.get("sam3_concepts"),
            threshold=float(l1_cfg.get("sam3_threshold", 0.30)),
            tile_size=int(tile_cfg.get("tile_size", 768)),
            overlap=float(tile_cfg.get("overlap", 0.25)),
            include_global=bool(tile_cfg.get("include_global", True)),
            nms_iou_thresh=float(tile_cfg.get("nms_iou_thresh", 0.55)),
            containment_thresh=float(tile_cfg.get("containment_thresh", 0.70)),
            allow_download=not self.local_files_only,
        )

    def _make_sam2_refiner(self) -> Sam2DefectRefiner:
        l2_cfg = self.cfg.get("layer2_refine", {})
        return Sam2DefectRefiner(
            model_id=str(l2_cfg.get("sam2_model_id", "facebook/sam2.1-hiera-tiny")),
            device=self.device,
            max_defect_hide_frac=float(l2_cfg.get("max_defect_hide_frac", 0.35)),
            large_ok_labels=tuple(
                l2_cfg.get(
                    "large_ok_labels",
                    ("color", "stain", "discoloration", "crazing", "wrinkle_crazing", "crack_cluster"),
                )
            ),
        )

    @staticmethod
    def _unload_stage(stage_obj: Any, device: Any) -> None:
        if stage_obj is not None and hasattr(stage_obj, "unload"):
            stage_obj.unload()
        clear_device_cache(device)

    def _run_topology_holes(
        self,
        image_rgb: np.ndarray,
        hide: HideSegmentationResult,
    ) -> list[DefectProposal]:
        l0_cfg = self.cfg.get("layer0_hide", {})
        return detect_topological_holes(
            image_rgb,
            hide,
            min_area_px=l0_cfg.get("hole_min_area_px"),
            edge_clear_px=l0_cfg.get("hole_edge_clear_px"),
            max_area_frac=float(l0_cfg.get("hole_max_area_frac", 0.20)),
        )

    def inspect(self, image_input: str | Path) -> InspectionResult:
        """Run the full multi-layer pipeline sequentially on a single image path."""
        return self.run([image_input], stage_batching=False)[0]

    def inspect_rgb(
        self,
        image_rgb: np.ndarray,
        source_name: str = "camera_frame",
        *,
        hide_override: HideSegmentationResult | None = None,
    ) -> InspectionResult:
        """Run the configured pipeline on an in-memory RGB ``(H, W, 3)`` array."""
        return self.run_images(
            [np.asarray(image_rgb, dtype=np.uint8)],
            names=[source_name],
            hide_overrides=[hide_override] if hide_override is not None else None,
            stage_batching=False,
        )[0]

    def run(
        self,
        image_paths: Sequence[str | Path],
        *,
        stage_batching: bool = True,
    ) -> list[InspectionResult]:
        """Run the configured hybrid preset across ``image_paths``."""
        paths = [str(p) for p in image_paths]
        if not paths:
            return []
        if not stage_batching and len(paths) > 1:
            return [self.run([p], stage_batching=False)[0] for p in paths]
        images = [load_rgb_image(p) for p in paths]
        return self.run_images(images, names=paths, stage_batching=stage_batching)

    def run_images(
        self,
        images_rgb: Sequence[np.ndarray],
        names: Sequence[str] | None = None,
        *,
        hide_overrides: Sequence[HideSegmentationResult | None] | None = None,
        stage_batching: bool = True,
    ) -> list[InspectionResult]:
        """Run the configured hybrid preset across pre-loaded RGB arrays.

        When ``stage_batching`` is True and multiple images are passed, each heavy
        model stage runs across the batch before unloading and clearing XPU cache,
        avoiding repeated model reloads while keeping peak XPU memory bounded to
        a single active stage at a time.
        """
        images = [np.asarray(img, dtype=np.uint8) for img in images_rgb]
        if not images:
            return []
        paths = (
            [str(n) for n in names]
            if names is not None
            else [f"image_{i}" for i in range(len(images))]
        )

        if not stage_batching and len(images) > 1:
            overrides = hide_overrides if hide_overrides is not None else [None] * len(images)
            return [
                self.run_images(
                    [img],
                    names=[name],
                    hide_overrides=[ovr] if ovr is not None else None,
                    stage_batching=False,
                )[0]
                for img, name, ovr in zip(images, paths, overrides)
            ]

        n = len(images)
        timings: list[dict[str, float]] = [{} for _ in range(n)]
        peak_mem_per_img: list[float] = [0.0 for _ in range(n)]

        reset_peak_memory_stats(self.device)

        def _record_mem(idx: int) -> None:
            stats = get_memory_stats_mb(self.device)
            peak_mem_per_img[idx] = max(
                peak_mem_per_img[idx], float(stats.get("peak_memory_mb", 0.0))
            )

        # Stage 0: Hide segmentation (uses override if e.g. calibrated belt mask supplied)
        hides: list[HideSegmentationResult] = [None] * n  # type: ignore[list-item]
        need_stage0 = False
        for i in range(n):
            ovr = hide_overrides[i] if hide_overrides is not None and i < len(hide_overrides) else None
            if ovr is not None:
                hides[i] = ovr
                timings[i]["layer0_hide"] = float(ovr.latency_ms)
            else:
                need_stage0 = True

        if need_stage0:
            hide_seg = self._get_stage(f"hide:{self.hide_method}", self._make_hide_segmenter)
            try:
                for i, rgb in enumerate(images):
                    if hides[i] is not None:
                        continue
                    t0 = time.perf_counter()
                    hide_res = hide_seg.segment(rgb)
                    timings[i]["layer0_hide"] = (time.perf_counter() - t0) * 1000.0
                    hides[i] = hide_res
                    _record_mem(i)
            finally:
                if self.unload_between_stages:
                    self._unload_stage(hide_seg, self.device)

        # Stage 0b: Topological through-holes (lightweight CPU geometry)
        proposals_per_img: list[list[DefectProposal]] = [[] for _ in range(n)]
        for i, (rgb, hide_res) in enumerate(zip(images, hides)):
            t0 = time.perf_counter()
            hole_props = self._run_topology_holes(rgb, hide_res)
            timings[i]["layer0_holes"] = (time.perf_counter() - t0) * 1000.0
            proposals_per_img[i].extend(hole_props)

        # Stage 1a: DINOv2 surface anomaly heatmap + peak proposals
        anomaly_maps: list[np.ndarray | None] = [None] * n
        dinov2 = self._get_stage("dinov2", self._make_dinov2)
        try:
            for i, (rgb, hide_res) in enumerate(zip(images, hides)):
                t0 = time.perf_counter()
                amap, anom_props = dinov2.score_map(rgb, hide_res)
                timings[i]["layer1_dinov2"] = (time.perf_counter() - t0) * 1000.0
                anomaly_maps[i] = amap
                proposals_per_img[i].extend(anom_props)
                _record_mem(i)
        finally:
            if self.unload_between_stages:
                self._unload_stage(dinov2, self.device)

        # Stage 1b: RF-DETR tiled high-recall proposals
        rfdetr = self._get_stage("rfdetr", self._make_rfdetr)
        try:
            for i, (rgb, hide_res) in enumerate(zip(images, hides)):
                t0 = time.perf_counter()
                rf_props = rfdetr.propose(rgb, hide_res)
                timings[i]["layer1_rfdetr"] = (time.perf_counter() - t0) * 1000.0
                proposals_per_img[i].extend(rf_props)
                _record_mem(i)
        finally:
            if self.unload_between_stages:
                self._unload_stage(rfdetr, self.device)

        # Stage 1c: Open-vocabulary / concept proposer by preset
        if self.preset == "ungated":
            gdino = self._get_stage("grounding_dino", self._make_grounding_dino)
            try:
                for i, (rgb, hide_res) in enumerate(zip(images, hides)):
                    t0 = time.perf_counter()
                    gd_props = gdino.propose(rgb, hide_res)
                    timings[i]["layer1_grounding_dino"] = (time.perf_counter() - t0) * 1000.0
                    proposals_per_img[i].extend(gd_props)
                    _record_mem(i)
            finally:
                if self.unload_between_stages:
                    self._unload_stage(gdino, self.device)
        elif self.preset in {"sam3_hybrid", "sam2_sam3"}:
            sam3_prop = self._get_stage("sam3", self._make_sam3_proposer)
            try:
                for i, (rgb, hide_res) in enumerate(zip(images, hides)):
                    t0 = time.perf_counter()
                    s3_props = sam3_prop.propose(rgb, hide_res)
                    timings[i]["layer1_sam3"] = (time.perf_counter() - t0) * 1000.0
                    proposals_per_img[i].extend(s3_props)
                    _record_mem(i)
            finally:
                if self.unload_between_stages:
                    self._unload_stage(sam3_prop, self.device)

        # Stage 2a: SAM 2.1 pixel mask refinement
        refined_per_img: list[list[DefectProposal]] = list(proposals_per_img)
        if self.use_sam2_refine:
            refiner = self._get_stage("sam2_refine", self._make_sam2_refiner)
            try:
                for i, (rgb, props, hide_res) in enumerate(
                    zip(images, proposals_per_img, hides)
                ):
                    t0 = time.perf_counter()
                    refined_per_img[i] = refiner.refine(rgb, props, hide_res)
                    timings[i]["layer2_sam2_refine"] = (time.perf_counter() - t0) * 1000.0
                    _record_mem(i)
            finally:
                if self.unload_between_stages:
                    self._unload_stage(refiner, self.device)

        # Stage 2b: Multi-source clustering, label arbitration, and false-positive gate
        l2_cfg = self.cfg.get("layer2_refine", {})
        results: list[InspectionResult] = []
        for i, (path_str, rgb, hide_res, raw_props, ref_props, amap) in enumerate(
            zip(paths, images, hides, proposals_per_img, refined_per_img, anomaly_maps)
        ):
            t0 = time.perf_counter()
            defects = fuse_and_filter(
                rgb,
                ref_props,
                hide_res,
                anomaly_map=amap,
                config=l2_cfg,
            )
            timings[i]["layer2_fusion_gate"] = (time.perf_counter() - t0) * 1000.0
            _record_mem(i)

            h, w = rgb.shape[:2]
            usable_pct = _compute_usable_pct(hide_res, defects)
            total_ms = float(sum(timings[i].values()))

            results.append(
                InspectionResult(
                    image_path=path_str,
                    image_shape=(h, w),
                    hide=hide_res,
                    proposals=raw_props,
                    defects=defects,
                    usable_leather_pct=usable_pct,
                    total_latency_ms=total_ms,
                    stage_timings_ms=timings[i],
                    peak_memory_mb=peak_mem_per_img[i],
                    anomaly_map=amap,
                )
            )

        return results

    def unload(self) -> None:
        """Unload all cached stage models and clear device caches."""
        for stage_obj in list(self._stages.values()):
            try:
                if hasattr(stage_obj, "unload"):
                    stage_obj.unload()
            except Exception:
                pass
        self._stages.clear()
        clear_device_cache(self.device)


def run_hybrid(
    image_paths: Sequence[str | Path],
    preset: str = "ungated",
    device: str | None = None,
    config_path: str | Path | None = None,
    hide_method: str | None = None,
    use_sam2_refine: bool | None = None,
    stage_batching: bool = True,
    local_files_only: bool = True,
) -> list[InspectionResult]:
    """Run a configurable multi-layer hybrid preset across ``image_paths``."""
    pipeline = HybridPipeline(
        preset=preset,
        device=device,
        config_path=config_path,
        hide_method=hide_method,
        use_sam2_refine=use_sam2_refine,
        local_files_only=local_files_only,
    )
    try:
        return pipeline.run(image_paths, stage_batching=stage_batching)
    finally:
        pipeline.unload()
