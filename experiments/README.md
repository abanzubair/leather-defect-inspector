# Leather Defect Detection — Experimental Multi-Layer Pipeline

Experimental architecture designed to evaluate and outperform the baseline `leather_defect_detector/` pipeline across dark leather hides, busy backgrounds, full-frame hides, and zero-shot defect categories on Intel Arc XPU (`14.2 GB` device memory, `16.3 GB` system RAM).

`leather_defect_detector/` is treated as an unmodified baseline reference.

## Architecture

1. **Core Contracts (`experiments/core/`)**
   - `schema.py`: Shared dataclasses (`HideSegmentationResult`, `DefectProposal`, `RefinedDefect`, `InspectionResult`) with JSON-safe `to_dict()` serialization.
   - `device.py`: Intel Arc XPU device selection (`select_device`), dtype selection (`preferred_dtype` -> `float16` on XPU/CUDA), cache clearing (`clear_device_cache`), memory stats (`get_memory_stats_mb`), and EXIF-aware RGB image loading (`load_rgb_image`).
   - `tiling.py`: Hide-ROI tile generation (`generate_hide_tiles`), box/mask IoU & containment metrics, and score-ordered tile NMS merging (`merge_tile_proposals`).
   - `configs/default.yaml`: Default model IDs, tiling parameters, XPU fp16 defaults, and thresholds.

2. **Layer 0 — Universal Hide & Hole Isolation (`experiments/stages/layer0_hide/`)**
   - `lab_baseline.py`: Baseline Lab/GrabCut wrapper (`leather_defect_detector`).
   - `sam2_hide.py`: Open-vocabulary GroundingDINO + SAM 2.1 hide segmentation (handles black/quilted leather and busy scenes).
   - `sam3_hide.py`: Concept-prompted SAM 3 hide segmentation.
   - `hole_topology.py`: Interior cutout & contrast-validated topological through-hole detector.

3. **Layer 1 — High-Recall Defect Proposals (`experiments/stages/layer1_propose/`)**
   - `rfdetr_proposer.py`: Tiled low-threshold `RFDETRSegMedium` wrapper (`checkpoint_best_total-2.pth`).
   - `grounding_dino.py`: Tiled `IDEA-Research/grounding-dino-tiny` zero-shot defect proposer.
   - `sam3_proposer.py`: Tiled `facebook/sam3` concept segmentation proposer.
   - `dinov2_anomaly.py`: `facebook/dinov2-small` patch-token anomaly detector supporting few-shot reference banks and zero-shot intra-hide self-similarity.

4. **Layer 2 — Mask Refinement & Fusion Gate (`experiments/stages/layer2_refine/`, `experiments/pipelines/`)**
   - `sam2_refiner.py`: `facebook/sam2.1-hiera-tiny` box/point-prompted defect mask refiner.
   - `fusion_gate.py`: Multi-source clustering, label/confidence arbitration, false-positive suppression, interior-safe centroids, and contour waypoints.
   - `run_baseline.py`: Runs unmodified `LeatherInspector` and adapts results to `InspectionResult`.
   - `run_hybrid.py`: Memory-safe sequential runner (`ungated`, `sam3_hybrid`, `fast_anomaly` presets) calling `clear_device_cache()` between heavy stages.

5. **Evaluation & Visualization (`experiments/eval/`)**
   - `manifest.py`: Ground-truth expectations for the 19 images in `sample_images/`.
   - `metrics.py`: Clean pass rate, defective recall, hide health, latency, and peak memory aggregation.
   - `visualize.py`: Side-by-side comparison grids and anomaly overlays under `experiments/eval/results/`.
   - `benchmark.py`: End-to-end CLI benchmark runner.

## Running Tests & Benchmarks

Run core unit tests:

```bash
.venv/bin/python -m unittest experiments/tests/test_core.py -v
```

Run end-to-end pipeline tests:

```bash
.venv/bin/python -m unittest experiments/tests/test_pipeline_e2e.py -v
```

Run benchmarks across `sample_images/`:

```bash
.venv/bin/python -m experiments.eval.benchmark --mode baseline
.venv/bin/python -m experiments.eval.benchmark --mode ungated
.venv/bin/python -m experiments.eval.benchmark --mode sam3_hybrid
.venv/bin/python -m experiments.eval.benchmark --mode all
```

Scorecards (`<mode>_scorecard.json`) and visual comparison sheets are saved under `experiments/eval/results/`.
