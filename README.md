# Leather Defect Inspector

Multi-layer leather hide defect segmentation, DINOv2 anomaly detection, Monte Carlo Dropout predictive variance estimation, order-keyed cutting nesting optimization, and out-of-view CNC/G-code plotter export with a FastAPI Web GUI.

## Documentation

- **[GUI_GUIDE.md](GUI_GUIDE.md)** — Complete walkthrough of all Web GUI tabs, presets, calibration controls, G-code options, and the **Order Nesting** mode.
- **[GPU_SETUP.md](GPU_SETUP.md)** — Setup instructions for **Intel Arc XPU**, **NVIDIA CUDA**, **Apple Silicon GPU (MPS)**, and **CPU**.
- **[experiments/README.md](experiments/README.md)** — Architecture details for the multi-layer pipeline.

## Folder Layout

- `experiments/core/` — Shared dataclasses (`schema.py`), device/memory helpers (`device.py`), and hide-ROI tiling (`tiling.py`).
- `experiments/stages/` — Layer 0 hide & topological hole isolation (`layer0_hide`), Layer 1 defect proposers (`layer1_propose`: RF-DETR, GroundingDINO, SAM 3, DINOv2), and Layer 2 mask refinement & fusion gate (`layer2_refine`).
- `experiments/nesting/` — Order-keyed grade profiles (`profiles.py`), N-pass MC-Dropout variance (`uncertainty.py`), 4-level severity grading (`severity.py`), 3-term nesting optimizer (`optimizer.py`), and CLI demo (`demo.py`).
- `experiments/gcode/` — 4-point homography / belt calibration (`calibration.py`) and GRBL/Marlin G-code generator (`generator.py`).
- `experiments/gui/` — Stop-Inspect-Plotter & Order Nesting Web Studio (`app.py`, `templates/`, `static/`).
- `experiments/eval/` & `experiments/tests/` — Benchmark suite and unit/API tests.
- `sample_images/` — Sample leather hides and test images.

## Prerequisites

1. **Install dependencies** for your hardware following **[GPU_SETUP.md](GPU_SETUP.md)** (Intel Arc XPU, NVIDIA CUDA, Apple Silicon MPS, or CPU).
2. **Place `checkpoint_best_total-2.pth`** (`137 MB`, excluded from git) in the repository root.
3. *(Optional)* For `sam2_sam3` / `sam3_hybrid` presets, log in with a Hugging Face account that has access to `facebook/sam3`:
   ```bash
   .venv/bin/hf auth login
   ```

## Quick Start

### 1. Launch the Web GUI
```bash
.venv/bin/python experiments/run_gui.py --port 8001
```
Open `http://127.0.0.1:8001`.

### 2. Run the Order-Keyed Uncertainty Nesting CLI Demo
```bash
# Compare two production orders (Strict Automotive vs. Permissive Footwear)
.venv/bin/python -m experiments.nesting.demo --image sample_images/gptALL.png --passes 6 --dropout-p 0.06

# Or run a single production order only
.venv/bin/python -m experiments.nesting.demo --image sample_images/gptALL.png --order ORD-AUTO-001
```

### 3. Run Unit & GUI Tests
```bash
.venv/bin/python -m unittest \
  experiments/tests/test_core.py \
  experiments/tests/test_pipeline_e2e.py \
  experiments/tests/test_gcode_and_gui.py \
  experiments/tests/test_nesting_uncertainty.py -v
```

### 4. Run Benchmark Evaluation
```bash
.venv/bin/python -m experiments.eval.benchmark --mode ungated
```
