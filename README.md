# Leather Defect Plotter (Standalone)

Self-contained multi-layer leather defect segmentation, anomaly detection, and out-of-view G-code plotter Web GUI. Completely independent from `RF-DETR Seg/` and `leather_defect_detector/`, with its own `.venv` and minimal `requirements.txt`.

## Folder Layout

- `.venv/` — Dedicated Python virtual environment with only required runtime dependencies.
- `requirements.txt` — Minimal required dependencies (`torch`, `transformers`, `rfdetr`, `opencv-python`, `fastapi`, `uvicorn`, `PyYAML`, `psutil`, etc.).
- `checkpoint_best_total.pth` — Local RF-DETR segmentation weights.
- `sample_images/` — Sample leather hides and test images.
- `experiments/` — Multi-layer detector (`layer0_hide`, `layer1_propose`, `layer2_refine`), `gcode/` exporter, `gui/` web studio, `eval/` benchmark suite, and `tests/`.

## Quick Start

### 1. Launch the Stop-Inspect-Plotter Web GUI
```bash
.venv/bin/python experiments/run_gui.py --port 8001
```
Open `http://127.0.0.1:8001`.

### 2. Run Unit & GUI Tests
```bash
.venv/bin/python -m unittest \
  experiments/tests/test_core.py \
  experiments/tests/test_pipeline_e2e.py \
  experiments/tests/test_gcode_and_gui.py -v
```

### 3. Run Benchmark Evaluation
```bash
.venv/bin/python -m experiments.eval.benchmark --mode ungated
```
